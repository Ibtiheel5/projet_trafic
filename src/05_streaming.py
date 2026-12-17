"""
Étape 4 (optionnelle) : traitement en continu avec Spark Structured Streaming.

Deux requêtes tournent sur le même flux (source fichiers stream/input/) :

Q1. « Surveillance » (foreachBatch) — pour chaque micro-lot :
    - nettoyage identique au batch (doublons, valeurs aberrantes, fériés) ;
    - calcul des volumes passés grâce à un historique glissant de 7 jours
      conservé entre les lots (état applicatif) ;
    - prévision du volume (modèle B si l'historique est complet, sinon A) ;
    - niveau de congestion observé (seuils) et prédit (classifieur RF) ;
    - z-score vs profil habituel et génération d'alertes ;
    - écriture en append dans stream/output/surveillance (Parquet).

Q2. « Agrégats glissants » (API native de traitement en continu, avec état) :
    fenêtres de 3 h glissant toutes les heures sur le temps de l'événement,
    filigrane temporel de 6 h pour borner l'état ;
    sortie stream/output/fenetres (Parquet, mode append).

À la fin : évaluation de la qualité au fil de l'eau (MAE cumulée, exactitude
des niveaux, alertes) -> outputs/metrics/streaming_metrics.json + figures.

Usage :
    python src/05_streaming.py --days 60 --interval 2      # lance aussi le simulateur
    python src/05_streaming.py --no-simulator               # écoute seulement stream/input
"""
import argparse
import json
import os
import shutil
import threading
import time

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from common import (get_spark, RAW_SCHEMA, clean, add_calendar_features, add_lag_features,
                    FEATURES_PARQUET, MODEL_DIR, DATA_DIR, MET_DIR, LAG_COLS, LEVEL_NAMES, save_json, require)
import importlib
sim = importlib.import_module("04_stream_simulator")
from viz import plt, save, SERIES, LEVEL_COLORS, INK2

OUT = os.path.join(sim.STREAM_DIR, "output")
CKPT = os.path.join(sim.STREAM_DIR, "checkpoints")
HISTORY_HOURS = 170


def level_expr(col, th):
    return (F.when(F.col(col) < th[0], 0).when(F.col(col) < th[1], 1)
            .when(F.col(col) < th[2], 2).otherwise(3)).cast("double")


def main():
    ap = argparse.ArgumentParser(description="Traite en continu les données simulées des capteurs routiers.")
    ap.add_argument("--start", default="2017-10-01", help="date de début du rejeu (AAAA-MM-JJ)")
    ap.add_argument("--days", type=int, default=60, help="nombre de jours à rejouer")
    ap.add_argument("--interval", type=float, default=2.0, help="secondes entre deux fichiers simulés")
    ap.add_argument("--trigger", default="3 seconds", help="intervalle de déclenchement des micro-lots Spark")
    ap.add_argument("--no-simulator", action="store_true", help="écouter les fichiers sans lancer le simulateur")
    ap.add_argument("--timeout", type=int, default=0,
                    help="arrêter après ce nombre de secondes (mode --no-simulator)")
    a = ap.parse_args()

    require(os.path.join(MODEL_DIR, "pred_B"), "02_prediction.py")
    require(os.path.join(MODEL_DIR, "congestion_clf"), "03_congestion.py")
    for d in (OUT, CKPT):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(sim.INPUT_DIR, exist_ok=True)

    spark = get_spark("05-Streaming", shuffle_partitions=4)
    model_A = PipelineModel.load(os.path.join(MODEL_DIR, "pred_A"))
    model_B = PipelineModel.load(os.path.join(MODEL_DIR, "pred_B"))
    clf = PipelineModel.load(os.path.join(MODEL_DIR, "congestion_clf"))
    cfg = json.load(open(os.path.join(MET_DIR, "congestion_config.json"), encoding="utf-8"))
    th, zth = cfg["thresholds"], cfg["z_threshold"]
    profile = spark.read.parquet(os.path.join(DATA_DIR, "profil_habituel.parquet")).cache()

    # État applicatif : historique des 7 derniers jours (initialisé avec les
    # données nettoyées précédant le début du flux)
    hist_cols = ["ts", "date", "traffic_volume", "temp_c", "rain_1h", "snow_1h", "clouds_all",
                 "weather_main", "weather_description", "is_holiday", "holiday_name"]
    state = {"history": (spark.read.parquet(FEATURES_PARQUET).select(*hist_cols)
                         .filter((F.col("ts") < a.start) &
                                 (F.col("ts") >= F.lit(a.start).cast("timestamp") - F.expr(f"INTERVAL {HISTORY_HOURS} HOURS")))
                         .localCheckpoint()),
             "batches": []}

    stream = (spark.readStream.schema(RAW_SCHEMA).option("header", True)
              .option("maxFilesPerTrigger", 1).csv(sim.INPUT_DIR)
              .withColumn("ts", F.to_timestamp("date_time", "yyyy-MM-dd HH:mm:ss")))

    # ---------------- Q1 : surveillance par micro-lot ----------------
    def process(batch_df, batch_id):
        t0 = time.time()
        if batch_df.isEmpty():
            return
        new = clean(batch_df).select(*hist_cols).localCheckpoint()
        hist = state["history"]
        combined = hist.unionByName(new)
        feat = add_lag_features(add_calendar_features(combined))
        cur = feat.join(new.select("ts"), "ts", "inner")

        full = cur.dropna(subset=LAG_COLS)
        any_null = " OR ".join(f"{c} IS NULL" for c in LAG_COLS)
        partial = cur.filter(any_null)
        parts = [model_B.transform(full).withColumn("modele", F.lit("B"))]
        if not partial.isEmpty():
            parts.append(model_A.transform(partial).withColumn("modele", F.lit("A")))
        pred = parts[0]
        for p in parts[1:]:
            pred = pred.unionByName(p, allowMissingColumns=True)
        pred = pred.withColumnRenamed("prediction", "pred_volume").drop("features", "weather_idx", "weather_ohe",
                                                                        "features_raw")
        # niveau prédit par le classifieur (si historique disponible)
        lvl = clf.transform(full).select("ts", "pred_level")
        res = (pred.join(lvl, "ts", "left")
               .withColumn("level", level_expr("traffic_volume", th))
               .withColumn("pred_level", F.coalesce("pred_level", level_expr("pred_volume", th)))
               .join(profile, ["dayofweek", "hour", "is_holiday"], "left")
               .withColumn("z", (F.col("traffic_volume") - F.col("mu")) / F.greatest(F.col("sigma"), F.lit(1.0)))
               .withColumn("alerte", F.when(F.col("z") <= -zth, "CHUTE_ANORMALE")
                           .when(F.col("level") == 3, "CONGESTION")
                           .when(F.col("z") >= zth, "PIC_ANORMAL"))
               .withColumn("abs_err", F.abs(F.col("pred_volume") - F.col("traffic_volume")))
               .withColumn("batch_id", F.lit(batch_id))
               .select("batch_id", "ts", "traffic_volume", F.round("pred_volume", 1).alias("pred_volume"),
                       "modele", "abs_err", "level", "pred_level", F.round("z", 2).alias("z"),
                       "alerte", "weather_main", "holiday_name"))
        res = res.localCheckpoint()
        res.write.mode("append").parquet(os.path.join(OUT, "surveillance"))

        s = res.agg(F.count("*").alias("n"), F.avg("abs_err").alias("mae"),
                    F.avg((F.col("level") == F.col("pred_level")).cast("int")).alias("acc"),
                    F.sum(F.col("alerte").isNotNull().cast("int")).alias("alertes"),
                    F.min("ts").alias("debut")).first()
        state["batches"].append({"batch": batch_id, "debut": str(s["debut"]), "n": s["n"],
                                 "mae": s["mae"], "acc_niveau": s["acc"], "alertes": s["alertes"],
                                 "latence_s": round(time.time() - t0, 2)})
        print(f"[lot {batch_id:>3}] {s['debut']} : {s['n']} relevés | erreur absolue moyenne "
              f"{s['mae']:.0f} | niveaux corrects {s['acc']:.0%} | alertes {s['alertes']} | "
              f"{time.time() - t0:.1f} s")
        alertes_fr = {"CHUTE_ANORMALE": "Baisse anormale", "PIC_ANORMAL": "Pic anormal"}
        for r in res.filter("alerte IS NOT NULL AND alerte != 'CONGESTION'").collect():
            print(f"    ⚠ {alertes_fr.get(r['alerte'], r['alerte'])} {r['ts']} : "
                  f"{r['traffic_volume']} véh/h (z={r['z']})")

        # mise à jour de l'état : on ne garde que les 170 dernières heures
        h = hist.unionByName(new)
        mx = h.agg(F.max("ts")).first()[0]
        state["history"] = h.filter(F.col("ts") > F.lit(mx) - F.expr(f"INTERVAL {HISTORY_HOURS} HOURS")).localCheckpoint()

    q1 = (stream.writeStream.foreachBatch(process).trigger(processingTime=a.trigger)
          .option("checkpointLocation", os.path.join(CKPT, "surveillance")).queryName("surveillance").start())

    # ---------------- Q2 : fenêtres glissantes natives ----------------
    windows = (stream.withWatermark("ts", "6 hours")
               .groupBy(F.window("ts", "3 hours", "1 hour"))
               .agg(F.avg("traffic_volume").alias("volume_moyen_3h"),
                    F.max("traffic_volume").alias("volume_max_3h"),
                    F.count("*").alias("n_releves"))
               .select(F.col("window.start").alias("debut"), F.col("window.end").alias("fin"),
                       "volume_moyen_3h", "volume_max_3h", "n_releves"))
    q2 = (windows.writeStream.outputMode("append").format("parquet")
          .option("path", os.path.join(OUT, "fenetres"))
          .option("checkpointLocation", os.path.join(CKPT, "fenetres"))
          .trigger(processingTime=a.trigger).queryName("fenetres").start())

    # ---------------- Simulateur + attente ----------------
    if not a.no_simulator:
        th_sim = threading.Thread(target=sim.run, kwargs=dict(start=a.start, days=a.days, interval=a.interval),
                                  daemon=True)
        th_sim.start()
        th_sim.join()
        # attendre que tous les fichiers aient été traités
        n_files = len([f for f in os.listdir(sim.INPUT_DIR) if f.endswith(".csv")])
        while len(state["batches"]) < n_files:
            time.sleep(2)
        time.sleep(8)
    else:
        q1.awaitTermination(a.timeout or None)
    q1.stop(); q2.stop()

    # ---------------- Évaluation du traitement continu ----------------
    res = spark.read.parquet(os.path.join(OUT, "surveillance")).orderBy("ts").toPandas()
    win = spark.read.parquet(os.path.join(OUT, "fenetres")).orderBy("debut").toPandas()
    res["cum_mae"] = res["abs_err"].expanding().mean()
    res["date"] = res["ts"].dt.date
    daily = res.groupby("date").agg(mae=("abs_err", "mean"),
                                    acc=("level", lambda s: (s == res.loc[s.index, "pred_level"]).mean()),
                                    alertes=("alerte", lambda s: s.notna().sum())).reset_index()
    metrics = {
        "n_lots": len(state["batches"]), "n_releves": int(len(res)),
        "periode": [str(res.ts.min()), str(res.ts.max())],
        "mae_globale": round(float(res.abs_err.mean()), 2),
        "rmse_globale": round(float((res.abs_err ** 2).mean() ** 0.5), 2),
        "exactitude_niveaux": round(float((res.level == res.pred_level).mean()), 4),
        "part_modele_B": round(float((res.modele == "B").mean()), 4),
        "alertes": {str(k): int(v) for k, v in res.alerte.value_counts().items()},
        "latence_moyenne_lot_s": round(sum(b["latence_s"] for b in state["batches"]) / max(len(state["batches"]), 1), 2),
        "n_fenetres_3h": int(len(win)),
        "lots": state["batches"],
    }
    save_json(metrics, "streaming_metrics.json")
    print("Bilan du traitement en continu :")
    resume = [
        ("Micro-lots traités", "n_lots"),
        ("Relevés traités", "n_releves"),
        ("Période", "periode"),
        ("Erreur absolue moyenne globale (véh/h)", "mae_globale"),
        ("Erreur quadratique moyenne globale (véh/h)", "rmse_globale"),
        ("Exactitude des niveaux", "exactitude_niveaux"),
        ("Part des relevés traités par le modèle B", "part_modele_B"),
        ("Alertes", "alertes"),
        ("Latence moyenne par micro-lot (s)", "latence_moyenne_lot_s"),
        ("Fenêtres de 3 h produites", "n_fenetres_3h"),
    ]
    for label, key in resume:
        print(f"  {label} : {metrics[key]}")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax = axes[0]
    ax.plot(res.ts, res.traffic_volume, color="#191919", linewidth=0.7, label="Réel")
    ax.plot(res.ts, res.pred_volume, color=SERIES[1], linewidth=0.7, label="Prévu (h+1)")
    if len(win):
        ax.plot(win.fin, win.volume_moyen_3h, color=SERIES[0], linewidth=1.2, label="Moyenne glissante 3 h (Q2)")
    al = res[res.alerte.isin(["CHUTE_ANORMALE", "PIC_ANORMAL"])]
    ax.scatter(al.ts, al.traffic_volume, color=LEVEL_COLORS[3], s=16, zorder=3, label="Alerte anomalie")
    ax.set(ylabel="Véhicules / heure")
    ax.set_title("Flux simulé : volume réel, prévu et alertes", pad=28)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.08), fontsize=8)
    ax = axes[1]
    ax.plot(res.ts, res.cum_mae, color=SERIES[1], label="MAE cumulée")
    ax.set(title="Qualité de la prévision au fil de l'arrivée des données", ylabel="MAE cumulée (véh/h)")
    fig.subplots_adjust(hspace=0.3)
    save(fig, "stream_suivi.png")

    fig, ax = plt.subplots(figsize=(11, 2.6))
    for i in range(4):
        sub = res[res.level == i]
        ax.scatter(sub.ts, [0] * len(sub), color=LEVEL_COLORS[i], s=14, marker="|", label=LEVEL_NAMES[i])
    ax.set_yticks([]); ax.grid(False)
    ax.set(title="Niveau de congestion observé dans le flux")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    save(fig, "stream_niveaux.png")
    spark.stop()


if __name__ == "__main__":
    main()
