"""
Étape 2 : prédiction du volume de trafic (régression Spark ML).

Deux scénarios :
  A. « Prévision calendaire » : uniquement calendrier + météo. Peut prédire
     n'importe quelle heure future (si la météo est prévue), sans historique.
  B. « Prévision à court terme (h+1) » : A + volumes passés (h-1, h-24, h-168,
     moyenne 3h, variation). Nécessite le flux récent des capteurs.

Modèles : régression linéaire (référence), forêt aléatoire, arbres à gradient renforcé.
Bases naïves : profil moyen (jour, heure) appris sur le train ; persistance h-168.
Découpage strictement chronologique ; réglage des hyperparamètres sur les
6 derniers mois du train (validation), puis réentraînement sur tout le train.

Sorties : models/pred_A, models/pred_B (PipelineModel), outputs/metrics/prediction_*.json,
          data/test_predictions.parquet, outputs/figures/pred_*.png
"""
import itertools
import os
import time

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.sql import functions as F

from common import (get_spark, FEATURES_PARQUET, TRAIN_END, VALID_START, NUM_BASE, LAG_COLS,
                    MODEL_DIR, DATA_DIR, save_json, require)
from viz import plt, save, SERIES, INK2

LABEL = "traffic_volume"
MODEL_LABELS_FR = {
    "LinearRegression": "Régression linéaire",
    "RandomForest": "Forêt aléatoire",
    "GBT": "Arbres à gradient renforcé",
}


def metrics(pred_df, col="prediction"):
    ev = RegressionEvaluator(labelCol=LABEL, predictionCol=col)
    out = {m: round(ev.setMetricName(m).evaluate(pred_df), 4) for m in ("rmse", "mae", "r2")}
    # MAPE calculée sur les heures à volume significatif (> 500 véh/h) pour éviter
    # l'explosion due aux petits dénominateurs la nuit
    out["mape_pct_vol>500"] = round(pred_df.filter(F.col(LABEL) > 500).agg(
        F.avg(F.abs(F.col(col) - F.col(LABEL)) / F.col(LABEL))).first()[0] * 100, 2)
    return out


def metrics_for_display(values):
    return {
        "RMSE": values["rmse"],
        "MAE": values["mae"],
        "R²": values["r2"],
        "MAPE (volume > 500, %)": values["mape_pct_vol>500"],
    }


def build_pipeline(num_cols, estimator, scale=False):
    stages = [StringIndexer(inputCol="weather_main", outputCol="weather_idx", handleInvalid="keep"),
              OneHotEncoder(inputCols=["weather_idx"], outputCols=["weather_ohe"], handleInvalid="keep"),
              VectorAssembler(inputCols=num_cols + ["weather_ohe"],
                              outputCol="features_raw" if scale else "features", handleInvalid="keep")]
    if scale:
        stages.append(StandardScaler(inputCol="features_raw", outputCol="features", withMean=True))
    stages.append(estimator)
    return Pipeline(stages=stages)


def candidates():
    """Espace de recherche volontairement compact (temps de calcul local)."""
    yield "LinearRegression", {"regParam": 0.1, "elasticNetParam": 0.0}, True
    for d, n in itertools.product([8, 12], [60]):
        yield "RandomForest", {"maxDepth": d, "numTrees": n, "subsamplingRate": 0.8}, False
    for d, it in itertools.product([5, 8], [80]):
        yield "GBT", {"maxDepth": d, "maxIter": it, "stepSize": 0.1}, False


def make_estimator(name, params):
    common = dict(featuresCol="features", labelCol=LABEL, seed=42) if name != "LinearRegression" \
        else dict(featuresCol="features", labelCol=LABEL)
    cls = {"LinearRegression": LinearRegression, "RandomForest": RandomForestRegressor,
           "GBT": GBTRegressor}[name]
    return cls(**common, **params)


def run_scenario(tag, num_cols, train, test):
    print(f"\n=== Scénario {tag} : {len(num_cols)} variables numériques ===")
    fit_part = train.filter(F.col("ts") < VALID_START).cache()
    val_part = train.filter(F.col("ts") >= VALID_START).cache()
    results, best_per_family = [], {}
    for name, params, scale in candidates():
        t0 = time.time()
        model = build_pipeline(num_cols, make_estimator(name, params), scale).fit(fit_part)
        m = metrics(model.transform(val_part))
        dt = round(time.time() - t0, 1)
        print(f"  [validation] {MODEL_LABELS_FR[name]} {params} -> "
              f"RMSE {m['rmse']}  ({dt} s)")
        results.append({"modele": name, "params": params, "validation": m, "duree_s": dt})
        if name not in best_per_family or m["rmse"] < best_per_family[name][1]["rmse"]:
            best_per_family[name] = (params, m, scale)

    # Réentraînement de la meilleure config. de chaque famille sur tout le train, test final
    final, fitted = {}, {}
    for name, (params, _, scale) in best_per_family.items():
        t0 = time.time()
        model = build_pipeline(num_cols, make_estimator(name, params), scale).fit(train)
        pred = model.transform(test).cache()
        final[name] = {"params": params, "test": metrics(pred), "duree_entrainement_s": round(time.time() - t0, 1)}
        fitted[name] = (model, pred)
        print(f"  [test final] {MODEL_LABELS_FR[name]} : "
              f"{metrics_for_display(final[name]['test'])}")
    best = min(final, key=lambda k: final[k]["test"]["rmse"])
    print(f"  -> meilleur modèle scénario {tag} : {MODEL_LABELS_FR[best]}")
    return results, final, best, fitted


def feature_importance(model, num_cols):
    est = model.stages[-1]
    if not hasattr(est, "featureImportances"):
        return {}
    n_weather = len(model.stages[0].labels) + 1  # + catégorie « inconnue » (handleInvalid=keep)
    names = num_cols + [f"weather={w}" for w in model.stages[0].labels] + ["weather=?"]
    imp = est.featureImportances.toArray()
    d = dict(zip(names[:len(imp)], imp))
    # regroupe la météo en une seule ligne pour la lisibilité
    w = sum(v for k, v in d.items() if k.startswith("weather="))
    d = {k: v for k, v in d.items() if not k.startswith("weather=")}
    d["weather_main (toutes catégories)"] = w
    _ = n_weather
    return dict(sorted(((k, round(float(v), 4)) for k, v in d.items()), key=lambda kv: -kv[1]))


def main():
    require(FEATURES_PARQUET, "01_eda_preparation.py")
    spark = get_spark("02-Prediction")
    df = spark.read.parquet(FEATURES_PARQUET)
    train_all = df.filter(F.col("ts") < TRAIN_END)
    test_all = df.filter(F.col("ts") >= TRAIN_END)

    # Pour comparer A et B sur exactement les mêmes heures, on garde les
    # lignes où tous les retards existent (perte faible, documentée)
    train = train_all.dropna(subset=LAG_COLS).cache()
    test = test_all.dropna(subset=LAG_COLS).cache()
    split_info = {"train": train.count(), "test": test.count(),
                  "train_periode": [str(x) for x in train.agg(F.min("ts"), F.max("ts")).first()],
                  "test_periode": [str(x) for x in test.agg(F.min("ts"), F.max("ts")).first()],
                  "lignes_ecartees_sans_retards": train_all.count() + test_all.count() - train.count() - test.count()}
    print("Découpage des données :")
    print(f"  Apprentissage : {split_info['train']} lignes, du {split_info['train_periode'][0]} au "
          f"{split_info['train_periode'][1]}")
    print(f"  Test final : {split_info['test']} lignes, du {split_info['test_periode'][0]} au "
          f"{split_info['test_periode'][1]}")
    print(f"  Lignes écartées faute d'historique complet : {split_info['lignes_ecartees_sans_retards']}")

    # ---------------- Bases naïves ----------------
    profile = (train.groupBy("dayofweek", "hour", "is_holiday")
               .agg(F.avg(LABEL).alias("pred_profil")))
    base = test.join(profile, ["dayofweek", "hour", "is_holiday"], "left") \
        .withColumn("pred_profil", F.coalesce("pred_profil", F.lit(train.agg(F.avg(LABEL)).first()[0]))) \
        .withColumn("pred_h168", F.col("lag_168h").cast("double")) \
        .withColumn("pred_h1", F.col("lag_1h").cast("double"))
    baselines = {"Profil moyen (jour, heure, férié)": metrics(base, "pred_profil"),
                 "Persistance semaine précédente (h-168)": metrics(base, "pred_h168"),
                 "Persistance heure précédente (h-1)": metrics(base, "pred_h1")}
    for k, v in baselines.items():
        print(f"  [référence] {k} : {metrics_for_display(v)}")

    num_A = NUM_BASE
    num_B = NUM_BASE + LAG_COLS
    resA, finA, bestA, fitA = run_scenario("A (calendrier + météo)", num_A, train, test)
    resB, finB, bestB, fitB = run_scenario("B (+ historique récent)", num_B, train, test)

    # Sauvegarde des meilleurs modèles (réutilisés pour le traitement en continu et la congestion)
    fitA[bestA][0].write().overwrite().save(os.path.join(MODEL_DIR, "pred_A"))
    fitB[bestB][0].write().overwrite().save(os.path.join(MODEL_DIR, "pred_B"))

    impA = feature_importance(fitA[bestA][0], num_A)
    impB = feature_importance(fitB[bestB][0], num_B)

    predA = fitA[bestA][1].select("ts", F.col("prediction").alias("pred_A"))
    predB = fitB[bestB][1].select("ts", F.col("prediction").alias("pred_B"))
    test_pred = (base.select("ts", "date", "hour", "dayofweek", "is_weekend", "is_holiday", "weather_main",
                             LABEL, "pred_profil", "lag_1h", "lag_168h")
                 .join(predA, "ts").join(predB, "ts").orderBy("ts"))
    test_pred.write.mode("overwrite").parquet(os.path.join(DATA_DIR, "test_predictions.parquet"))

    # Erreur par heure de la journée (meilleur modèle de chaque scénario)
    by_hour = (test_pred.groupBy("hour").agg(
        F.avg(F.abs(F.col("pred_A") - F.col(LABEL))).alias("mae_A"),
        F.avg(F.abs(F.col("pred_B") - F.col(LABEL))).alias("mae_B"),
        F.avg(F.abs(F.col("pred_profil") - F.col(LABEL))).alias("mae_profil")).orderBy("hour").toPandas())

    save_json({"decoupage": split_info, "bases_naives": baselines,
               "scenario_A": {"variables": num_A + ["weather_main"], "recherche": resA, "final": finA,
                              "meilleur": bestA, "importance": impA},
               "scenario_B": {"variables": num_B + ["weather_main"], "recherche": resB, "final": finB,
                              "meilleur": bestB, "importance": impB},
               "mae_par_heure": by_hour.round(1).to_dict(orient="records")}, "prediction_metrics.json")

    # ---------------- Figures ----------------
    # 1. Comparaison RMSE (test)
    rows = [(k, v["rmse"]) for k, v in baselines.items()] + \
           [(f"A · {k}", v["test"]["rmse"]) for k, v in finA.items()] + \
           [(f"B · {k}", v["test"]["rmse"]) for k, v in finB.items()]
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [SERIES[1] if r[0].startswith("B") else SERIES[0] if r[0].startswith("A") else "#bdbdbd" for r in rows]
    display_rows = [
        (f"{name[:1]} · {MODEL_LABELS_FR[name[4:]]}", score)
        if name.startswith(("A · ", "B · ")) else (name, score)
        for name, score in rows
    ]
    ax.barh([r[0] for r in display_rows], [r[1] for r in display_rows], color=colors, height=0.6)
    for y, r in enumerate(display_rows):
        ax.text(r[1] + 10, y, f"{r[1]:.0f}", va="center", fontsize=8, color=INK2)
    ax.set(title="RMSE sur l'année de test (plus bas = meilleur)", xlabel="RMSE (véhicules / heure)")
    save(fig, "pred_comparaison_rmse.png")

    # 2. Semaine type : réel vs prédit
    week = test_pred.filter((F.col("ts") >= "2018-03-05") & (F.col("ts") < "2018-03-12")).toPandas()
    if len(week) == 0:
        week = test_pred.limit(168).toPandas()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(week.ts, week[LABEL], color="#191919", linewidth=1.4, label="Réel")
    ax.plot(week.ts, week.pred_A, color=SERIES[0], linewidth=1.4,
            label=f"A · {MODEL_LABELS_FR[bestA]}")
    ax.plot(week.ts, week.pred_B, color=SERIES[1], linewidth=1.4,
            label=f"B · {MODEL_LABELS_FR[bestB]}")
    ax.set(title="Une semaine de test : volume réel et prédit", ylabel="Véhicules / heure")
    ax.legend(ncol=3, loc="upper right")
    save(fig, "pred_semaine_test.png")

    # 3. MAE par heure
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(by_hour.hour, by_hour.mae_profil, color="#9c9c9c", label="Profil moyen")
    ax.plot(by_hour.hour, by_hour.mae_A, color=SERIES[0], label=f"A · {MODEL_LABELS_FR[bestA]}")
    ax.plot(by_hour.hour, by_hour.mae_B, color=SERIES[1], label=f"B · {MODEL_LABELS_FR[bestB]}")
    ax.set(title="Erreur absolue moyenne selon l'heure", xlabel="Heure", ylabel="MAE (véh/h)", xticks=range(0, 24, 2))
    ax.legend()
    save(fig, "pred_mae_par_heure.png")

    # 4. Réel vs prédit (B)
    smp = test_pred.select(LABEL, "pred_B").sample(False, 0.3, seed=3).toPandas()
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.scatter(smp[LABEL], smp.pred_B, s=4, alpha=0.3, color=SERIES[1], linewidths=0)
    lim = max(smp[LABEL].max(), smp.pred_B.max())
    ax.plot([0, lim], [0, lim], color=INK2, linewidth=1, linestyle="--")
    ax.set(title=f"Réel vs prédit (B · {MODEL_LABELS_FR[bestB]})", xlabel="Réel", ylabel="Prédit")
    save(fig, "pred_reel_vs_predit.png")

    # 5. Importance des variables
    for tag, imp in (("A", impA), ("B", impB)):
        if not imp:
            continue
        items = list(imp.items())[:12][::-1]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        labels_fr = {
            "temp_c": "Température (°C)",
            "rain_1h": "Pluie (mm/h)",
            "snow_1h": "Neige (mm/h)",
            "clouds_all": "Couverture nuageuse (%)",
            "hour": "Heure",
            "dayofweek": "Jour de la semaine",
            "month": "Mois",
            "is_weekend": "Jour de week-end",
            "is_holiday": "Jour férié",
            "is_rush": "Heure de pointe",
            "hour_sin": "Heure (sinus)",
            "hour_cos": "Heure (cosinus)",
            "month_sin": "Mois (sinus)",
            "month_cos": "Mois (cosinus)",
            "lag_1h": "Volume à h-1",
            "lag_24h": "Volume à h-24",
            "lag_168h": "Volume à h-168",
            "roll3_mean": "Moyenne des 3 dernières heures",
            "delta_1h": "Variation depuis h-2",
            "weather_main (toutes catégories)": "Météo (toutes catégories)",
        }
        ax.barh([labels_fr.get(k, k) for k, _ in items], [v for _, v in items],
                color=SERIES[0 if tag == "A" else 1], height=0.6)
        ax.set(title=f"Importance des variables (scénario {tag})", xlabel="Importance (impureté)")
        save(fig, f"pred_importance_{tag}.png")

    spark.stop()


if __name__ == "__main__":
    main()
