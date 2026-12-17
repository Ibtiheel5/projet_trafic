"""
Étape 1 : découverte du jeu de données, analyse exploratoire (EDA) et préparation.

Entrée  : data/Metro_Interstate_Traffic_Volume.csv
Sorties : data/traffic_clean.parquet, data/traffic_features.parquet,
          outputs/figures/eda_*.png, outputs/metrics/eda_stats.json
"""
from pyspark.sql import functions as F, Window

from common import (get_spark, load_raw, clean, add_calendar_features, add_lag_features,
                    CLEAN_PARQUET, FEATURES_PARQUET, save_json)
from viz import plt, save, SERIES, SEQ, INK2

JOURS = ["Dim", "Lun", "Mar", "Mer", "Jeu", "Ven", "Sam"]


def main():
    spark = get_spark("01-EDA")
    raw = load_raw(spark).cache()

    # ------------------------------------------------------------------ #
    # 1. Qualité des données brutes
    # ------------------------------------------------------------------ #
    n_raw = raw.count()
    n_ts = raw.select("ts").distinct().count()
    nulls = raw.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in raw.columns]).first().asDict()
    period = raw.agg(F.min("ts").alias("debut"), F.max("ts").alias("fin")).first()
    stats = {
        "n_lignes_brutes": n_raw,
        "n_horodatages_distincts": n_ts,
        "n_doublons_horodatage": n_raw - n_ts,
        "periode": [str(period["debut"]), str(period["fin"])],
        "valeurs_nulles": nulls,
        "temp_0K": raw.filter("temp < 200").count(),
        "rain_sup_100mm": raw.filter("rain_1h > 100").count(),
        "max_rain_1h": raw.agg(F.max("rain_1h")).first()[0],
        "traffic_volume_zero": raw.filter("traffic_volume = 0").count(),
    }
    desc = raw.select("traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all").summary(
        "count", "mean", "stddev", "min", "25%", "50%", "75%", "max").toPandas()
    stats["describe_brut"] = desc.set_index("summary").to_dict()
    stats["weather_main_counts"] = {r[0]: r[1] for r in raw.groupBy("weather_main").count()
                                    .orderBy(F.desc("count")).collect()}
    stats["holiday_counts"] = {r[0]: r[1] for r in raw.filter("holiday IS NOT NULL AND holiday != 'None'")
                               .groupBy("holiday").count().collect()}

    # ------------------------------------------------------------------ #
    # 2. Nettoyage + variables
    # ------------------------------------------------------------------ #
    df = clean(raw)
    df.write.mode("overwrite").parquet(CLEAN_PARQUET)
    df = spark.read.parquet(CLEAN_PARQUET)
    n_clean = df.count()

    # Couverture temporelle : heures attendues vs présentes, plus longue lacune
    ts_bounds = df.agg(F.min("ts"), F.max("ts")).first()
    expected_hours = int((ts_bounds[1] - ts_bounds[0]).total_seconds() // 3600) + 1
    gaps = (df.select("ts").withColumn("prev", F.lag("ts").over(Window.orderBy("ts")))
        .withColumn("gap_h", (F.col("ts").cast("long") - F.col("prev").cast("long")) / 3600)
        .filter("gap_h > 1"))
    biggest = gaps.orderBy(F.desc("gap_h")).limit(3).collect()
    stats.update({
        "n_lignes_nettoyees": n_clean,
        "heures_attendues": expected_hours,
        "taux_couverture": round(n_clean / expected_hours, 4),
        "n_trous": gaps.count(),
        "plus_grandes_lacunes": [{"de": str(r["prev"]), "a": str(r["ts"]), "heures": r["gap_h"]} for r in biggest],
        "n_jours_feries": df.filter("is_holiday = 1").select("date").distinct().count(),
    })

    feat = add_lag_features(add_calendar_features(df))
    feat.write.mode("overwrite").parquet(FEATURES_PARQUET)
    feat = spark.read.parquet(FEATURES_PARQUET).cache()
    stats["n_lignes_avec_tous_retards"] = feat.dropna(subset=["lag_1h", "lag_24h", "lag_168h", "roll3_mean"]).count()

    # Corrélations (Spark) entre volume et variables numériques
    corr_cols = ["temp_c", "rain_1h", "snow_1h", "clouds_all", "hour", "is_weekend",
                 "is_holiday", "is_rush", "hour_sin", "hour_cos", "lag_1h", "lag_24h", "lag_168h"]
    stats["correlation_avec_volume"] = {
        c: round(feat.stat.corr("traffic_volume", c), 4)
        for c in corr_cols if feat.filter(F.col(c).isNotNull()).count() > 0}

    # ------------------------------------------------------------------ #
    # 3. Figures (agrégations faites par Spark, seul le petit résultat
    #    est rapatrié en pandas pour le tracé)
    # ------------------------------------------------------------------ #
    # 3a. Distribution du volume
    pdf_vol = feat.select("traffic_volume").toPandas()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(pdf_vol.traffic_volume, bins=60, color=SERIES[0], edgecolor="white", linewidth=0.5)
    ax.set(title="Distribution du volume horaire de trafic", xlabel="Véhicules / heure", ylabel="Nombre d'heures")
    save(fig, "eda_distribution_volume.png")

    # 3b. Profil horaire semaine vs week-end/férié
    prof = (feat.withColumn("type_jour", F.when((F.col("is_weekend") == 1) | (F.col("is_holiday") == 1),
                                                 "Week-end / férié").otherwise("Jour ouvré"))
            .groupBy("type_jour", "hour").agg(F.avg("traffic_volume").alias("m"),
                                               F.expr("percentile_approx(traffic_volume, 0.1)").alias("p10"),
                                               F.expr("percentile_approx(traffic_volume, 0.9)").alias("p90"))
            .orderBy("hour").toPandas())
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, t in enumerate(["Jour ouvré", "Week-end / jour férié"]):
        p = prof[prof.type_jour == t]
        ax.fill_between(p.hour, p.p10, p.p90, color=SERIES[i], alpha=0.15, linewidth=0)
        ax.plot(p.hour, p.m, color=SERIES[i], label=t)
    ax.set(title="Profil horaire moyen (bande : déciles 10 à 90 %)", xlabel="Heure", ylabel="Véhicules / heure",
           xticks=range(0, 24, 2), xlim=(0, 23))
    ax.legend(loc="upper left")
    stats["profil_horaire"] = prof.round(1).to_dict(orient="records")
    save(fig, "eda_profil_horaire.png")

    # 3c. Carte de chaleur jour x heure
    hm = feat.groupBy("dayofweek", "hour").agg(F.avg("traffic_volume").alias("m")).toPandas()
    mat = hm.pivot(index="dayofweek", columns="hour", values="m").sort_index()
    order = [2, 3, 4, 5, 6, 7, 1]
    mat = mat.loc[order]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    im = ax.imshow(mat.values, aspect="auto", cmap=cmap)
    ax.set_yticks(range(7), [JOURS[d - 1] for d in order]); ax.set_xticks(range(0, 24, 2))
    ax.grid(False); ax.set(title="Volume moyen par jour de la semaine et heure", xlabel="Heure")
    fig.colorbar(im, ax=ax, label="Véhicules / heure", shrink=0.9)
    save(fig, "eda_heatmap_jour_heure.png")

    # 3d. Série temporelle journalière (met en évidence la lacune 2014-2015).
    # Volume horaire moyen par jour, uniquement pour les jours quasi complets
    # (>= 20 h) ; les jours absents restent vides (pas de ligne tracée à travers).
    import pandas as pd
    daily = (feat.groupBy("date").agg(F.avg("traffic_volume").alias("v"), F.count("*").alias("n"))
             .filter("n >= 20").orderBy("date").toPandas())
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.set_index("date").reindex(pd.date_range(daily.date.min(), daily.date.max(), freq="D"))
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(daily.index, daily.v, color=SERIES[0], linewidth=0.7)
    ax.set(title="Volume horaire moyen par jour (jours avec au moins 20 relevés)", ylabel="Véhicules / heure")
    stats["n_jours_complets"] = int(daily.v.notna().sum())
    save(fig, "eda_serie_journaliere.png")

    # 3e. Météo : volume moyen par condition (heures 6h-19h jours ouvrés pour neutraliser l'effet horaire)
    wm = (feat.filter("is_weekend = 0 AND is_holiday = 0 AND hour BETWEEN 6 AND 19")
          .groupBy("weather_main").agg(F.avg("traffic_volume").alias("m"), F.count("*").alias("n"))
          .filter("n >= 30").orderBy("m").toPandas())
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(wm.weather_main, wm.m, color=SERIES[0], height=0.6)
    for y, (m, n) in enumerate(zip(wm.m, wm.n)):
        ax.text(m + 40, y, f"{m:,.0f}  (n={n})".replace(",", " "), va="center", fontsize=8, color=INK2)
    ax.set(title="Volume moyen selon la météo\n(jours ouvrés, 6h-19h)", xlabel="Véhicules / heure",
           xlim=(0, wm.m.max() * 1.25))
    stats["volume_par_meteo_jours_ouvres"] = wm.round(1).to_dict(orient="records")
    save(fig, "eda_meteo.png")

    # 3f. Effet des jours fériés et mois
    mon = feat.groupBy("month").agg(F.avg("traffic_volume").alias("m")).orderBy("month").toPandas()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(mon.month, mon.m, color=SERIES[0], width=0.6)
    ax.set(title="Volume moyen par mois", xlabel="Mois", ylabel="Véhicules / heure", xticks=range(1, 13))
    save(fig, "eda_mois.png")

    hol = (feat.filter("is_weekend = 0").groupBy("is_holiday")
           .agg(F.avg("traffic_volume").alias("m")).toPandas())
    stats["volume_moyen_ferie_vs_ouvre"] = hol.round(1).to_dict(orient="records")

    # 3g. Température vs volume (nuage échantillonné)
    smp = feat.select("temp_c", "traffic_volume", "hour").sample(False, 0.15, seed=1).toPandas()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.scatter(smp.temp_c, smp.traffic_volume, s=4, alpha=0.25, color=SERIES[0], linewidths=0)
    ax.set(title="Température et volume (échantillon 15 %)", xlabel="Température (°C)", ylabel="Véhicules / heure")
    save(fig, "eda_temperature.png")

    # 3h. Autocorrélation aux retards clés
    ac = stats["correlation_avec_volume"]
    lags = [k for k in ("lag_1h", "lag_24h", "lag_168h") if k in ac]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(["h-1", "h-24", "h-168"][:len(lags)], [ac[k] for k in lags], color=SERIES[0], width=0.5)
    for i, k in enumerate(lags):
        ax.text(i, ac[k] + 0.02, f"{ac[k]:.2f}", ha="center", fontsize=9, color=INK2)
    ax.set(title="Corrélation du volume avec son passé", ylim=(0, 1.1))
    save(fig, "eda_autocorrelation.png")

    path = save_json(stats, "eda_stats.json")
    print(f"Lignes brutes : {n_raw}, nettoyées : {n_clean}, doublons : {n_raw - n_ts}. "
          f"Statistiques enregistrées : {path}")
    spark.stop()


if __name__ == "__main__":
    main()
