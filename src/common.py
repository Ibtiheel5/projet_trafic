"""
Fonctions communes du projet « Prédiction du trafic urbain et détection de la congestion ».

- création de la SparkSession
- schéma du jeu de données UCI 492 (Metro Interstate Traffic Volume)
- chargement, nettoyage et construction des variables
"""
import json
import os
import sys

from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (StructType, StructField, StringType, DoubleType,
                               IntegerType)

# --------------------------------------------------------------------------
# Chemins du projet
# --------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
MET_DIR = os.path.join(OUT_DIR, "metrics")
MODEL_DIR = os.path.join(ROOT, "models")

RAW_CSV = os.environ.get(
    "TRAFFIC_CSV", os.path.join(DATA_DIR, "Metro_Interstate_Traffic_Volume.csv"))
CLEAN_PARQUET = os.path.join(DATA_DIR, "traffic_clean.parquet")
FEATURES_PARQUET = os.path.join(DATA_DIR, "traffic_features.parquet")

# Découpage chronologique (aucune fuite d'information du futur vers le passé)
TRAIN_END = "2017-10-01 00:00:00"   # train : oct. 2012 -> sept. 2017
VALID_START = "2017-04-01 00:00:00"  # validation (réglage) : 6 derniers mois du train
# test : oct. 2017 -> sept. 2018 (dernière année, rejouée aussi en continu)

for d in (DATA_DIR, OUT_DIR, FIG_DIR, MET_DIR, MODEL_DIR):
    os.makedirs(d, exist_ok=True)

# Sortie console en UTF-8 (accents, symboles) même sous Windows / redirection
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _setup_windows_hadoop():
    """Sous Windows, Spark (Hadoop) a besoin de winutils.exe et hadoop.dll pour
    écrire des fichiers (Parquet, points de reprise du traitement en continu). On utilise
    HADOOP_HOME s'il est défini, sinon le dossier hadoop/ du projet rempli
    par setup_windows.ps1."""
    if os.name != "nt":
        return
    home = os.environ.get("HADOOP_HOME")
    if not (home and os.path.exists(os.path.join(home, "bin", "winutils.exe"))):
        local = os.path.join(ROOT, "hadoop")
        if os.path.exists(os.path.join(local, "bin", "winutils.exe")):
            home = local
        else:
            sys.exit("\n[ERREUR] Windows : winutils.exe introuvable (HADOOP_HOME non défini).\n"
                     "Spark ne peut pas écrire de fichiers sans lui. Solution :\n"
                     "    powershell -ExecutionPolicy Bypass -File setup_windows.ps1\n"
                     "puis relancer. (Voir la section Windows du README.)\n")
    os.environ["HADOOP_HOME"] = home
    bin_dir = os.path.join(home, "bin")
    # hadoop.dll doit être trouvable par la JVM (java.library.path = PATH sous Windows)
    if bin_dir.lower() not in os.environ.get("PATH", "").lower():
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

# --------------------------------------------------------------------------
# Schéma explicite (évite l'inférence, coûteuse et parfois fausse)
# --------------------------------------------------------------------------
RAW_SCHEMA = StructType([
    StructField("holiday", StringType()),
    StructField("temp", DoubleType()),            # Kelvin
    StructField("rain_1h", DoubleType()),         # mm sur l'heure
    StructField("snow_1h", DoubleType()),         # mm sur l'heure
    StructField("clouds_all", IntegerType()),     # % de couverture nuageuse
    StructField("weather_main", StringType()),
    StructField("weather_description", StringType()),
    StructField("date_time", StringType()),
    StructField("traffic_volume", IntegerType()),  # véhicules / heure (sens ouest)
])

WEATHER_CATEGORIES = ["Clouds", "Clear", "Mist", "Rain", "Snow", "Drizzle",
                      "Haze", "Thunderstorm", "Fog", "Smoke", "Squall"]

# Ordre des niveaux de congestion
LEVEL_NAMES = ["Fluide", "Modéré", "Dense", "Congestionné"]


def get_spark(app_name="TrafficPrediction", shuffle_partitions=8):
    """SparkSession locale (mode local[*]) ; fonctionne aussi sur un cluster
    via spark-submit en changeant le master."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    _setup_windows_hadoop()
    spark = (SparkSession.builder
             .appName(app_name)
             .master(os.environ.get("SPARK_MASTER", "local[*]"))
             .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "4g"))
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_raw(spark) -> DataFrame:
    if not os.path.exists(RAW_CSV):
        sys.exit(f"\n[ERREUR] Fichier de données introuvable :\n    {RAW_CSV}\n"
                 "Télécharger le jeu de données UCI 492 "
                 "(https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume),\n"
                 "décompresser Metro_Interstate_Traffic_Volume.csv.gz et placer le fichier .csv "
                 f"dans le dossier :\n    {DATA_DIR}\n")
    return (spark.read.option("header", True).schema(RAW_SCHEMA).csv(RAW_CSV)
            .withColumn("ts", F.to_timestamp("date_time", "yyyy-MM-dd HH:mm:ss")))


def clean(df: DataFrame) -> DataFrame:
    """Nettoyage justifié dans le rapport (section Préparation) :

    1. Doublons d'horodatage : une même heure peut apparaître plusieurs fois
       (une ligne par condition météo observée). On garde une ligne par heure
       (la condition la plus « sévère » : pluie/neige avant nuages/ciel clair).
    2. Température à 0 K : erreur de capteur -> valeur manquante, imputée par
       la moyenne du même mois.
    3. rain_1h > 100 mm/h : valeur physiquement impossible (record ~9 831 mm)
       -> mise à 0 (aberrant isolé).
    4. holiday : l'indicateur n'est renseigné qu'à minuit ; on le propage
       à toute la journée. Les valeurs « None »/NULL -> pas de férié.
    """
    severity = (F.when(F.col("weather_main").isin("Thunderstorm", "Squall"), 6)
                .when(F.col("weather_main") == "Snow", 5)
                .when(F.col("weather_main").isin("Rain", "Drizzle"), 4)
                .when(F.col("weather_main").isin("Fog", "Mist", "Haze", "Smoke"), 3)
                .when(F.col("weather_main") == "Clouds", 2)
                .otherwise(1))
    w_dup = Window.partitionBy("ts").orderBy(F.desc("_sev"))
    df = (df.filter(F.col("ts").isNotNull() & F.col("traffic_volume").isNotNull())
            .withColumn("_sev", severity)
            .withColumn("_rn", F.row_number().over(w_dup))
            .filter("_rn = 1").drop("_rn", "_sev"))

    # Températures aberrantes -> NULL puis imputation par moyenne mensuelle
    df = df.withColumn("temp", F.when(F.col("temp") < 200, None).otherwise(F.col("temp")))
    df = df.withColumn("month", F.month("ts"))
    month_mean = df.groupBy("month").agg(F.avg("temp").alias("_tm"))
    df = (df.join(month_mean, "month", "left")
            .withColumn("temp", F.coalesce("temp", "_tm")).drop("_tm"))

    df = df.withColumn("rain_1h", F.when(F.col("rain_1h") > 100, 0.0)
                       .otherwise(F.col("rain_1h")))

    # Jours fériés propagés à la journée entière
    df = df.withColumn("date", F.to_date("ts"))
    df = df.withColumn("_hol", F.when(
        F.col("holiday").isNull() | (F.col("holiday") == "None"), None
    ).otherwise(F.col("holiday")))
    day_hol = (df.groupBy("date").agg(F.max("_hol").alias("holiday_name")))
    df = (df.drop("holiday").join(day_hol, "date", "left").drop("_hol")
            .withColumn("is_holiday", F.col("holiday_name").isNotNull().cast("int")))

    # Unités lisibles
    df = df.withColumn("temp_c", F.round(F.col("temp") - 273.15, 2))
    return df.select("ts", "date", "traffic_volume", "temp_c", "rain_1h", "snow_1h",
                     "clouds_all", "weather_main", "weather_description",
                     "is_holiday", "holiday_name").orderBy("ts")


def add_calendar_features(df: DataFrame) -> DataFrame:
    """Variables calendaires (utilisables en traitement par lots et en continu)."""
    import math
    two_pi = 2 * math.pi
    return (df
            .withColumn("hour", F.hour("ts"))
            .withColumn("dayofweek", F.dayofweek("ts"))          # 1=dimanche ... 7=samedi
            .withColumn("month", F.month("ts"))
            .withColumn("year", F.year("ts"))
            .withColumn("is_weekend", F.col("dayofweek").isin(1, 7).cast("int"))
            .withColumn("hour_sin", F.sin(two_pi * F.col("hour") / 24))
            .withColumn("hour_cos", F.cos(two_pi * F.col("hour") / 24))
            .withColumn("month_sin", F.sin(two_pi * F.col("month") / 12))
            .withColumn("month_cos", F.cos(two_pi * F.col("month") / 12))
            # Heures de pointe (observées dans l'EDA) en semaine
            .withColumn("is_rush", (((F.col("hour").between(6, 8)) | (F.col("hour").between(15, 17)))
                                    & (F.col("is_weekend") == 0)
                                    & (F.col("is_holiday") == 0)).cast("int"))
            .withColumn("weather_main", F.coalesce("weather_main", F.lit("Clouds"))))


LAGS = {"lag_1h": 1, "lag_24h": 24, "lag_168h": 168}


def add_lag_features(df: DataFrame) -> DataFrame:
    """Volumes passés (h-1, h-24, h-168) obtenus par auto-jointure sur
    l'horodatage décalé. Contrairement à F.lag(), la jointure respecte les
    trous de la série (heures manquantes, grande lacune 2014-2015) : un
    retard n'est renseigné que si l'heure exacte existe."""
    base = df.select(F.col("ts").alias("_ts"), F.col("traffic_volume").alias("_v"))
    for name, h in LAGS.items():
        shifted = base.select((F.col("_ts") + F.expr(f"INTERVAL {h} HOURS")).alias("ts"),
                              F.col("_v").alias(name))
        df = df.join(shifted, "ts", "left")
    # moyenne glissante des 3 dernières heures disponibles via h-1, h-2, h-3
    for h in (2, 3):
        shifted = base.select((F.col("_ts") + F.expr(f"INTERVAL {h} HOURS")).alias("ts"),
                              F.col("_v").alias(f"_l{h}"))
        df = df.join(shifted, "ts", "left")
    df = (df.withColumn("roll3_mean", (F.col("lag_1h") + F.col("_l2") + F.col("_l3")) / 3)
            .withColumn("delta_1h", F.col("lag_1h") - F.col("_l2"))
            .drop("_l2", "_l3"))
    return df


LAG_COLS = list(LAGS) + ["roll3_mean", "delta_1h"]
NUM_BASE = ["temp_c", "rain_1h", "snow_1h", "clouds_all", "hour", "dayofweek",
            "month", "is_weekend", "is_holiday", "is_rush",
            "hour_sin", "hour_cos", "month_sin", "month_cos"]


def require(path, step):
    """Arrêt avec un message clair si une étape précédente n'a pas été exécutée."""
    if not os.path.exists(path):
        sys.exit(f"\n[ERREUR] {path} est introuvable.\n"
                 f"Exécuter d'abord : python src/{step} (et vérifier qu'il se termine sans erreur).\n")


def save_json(obj, name):
    path = os.path.join(MET_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    return path


def load_json(name):
    with open(os.path.join(MET_DIR, name), encoding="utf-8") as f:
        return json.load(f)
