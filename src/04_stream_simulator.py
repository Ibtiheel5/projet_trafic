"""
Simulateur de capteurs : rejoue la période de test comme un flux temps réel.

Chaque fichier CSV écrit dans stream/input/ contient les observations brutes
(même format que le jeu de données UCI) d'une « tranche » de temps (par défaut 1 jour
= 24 relevés horaires). Un fichier est déposé toutes les --interval secondes,
ce qui simule l'arrivée continue des données. Spark Structured Streaming
surveille ce répertoire (source « file »).

Écriture atomique : le fichier est d'abord écrit sous un nom caché (.tmp) puis
renommé, pour que Spark ne lise jamais un fichier incomplet.

Usage autonome :
    python src/04_stream_simulator.py --start 2017-10-01 --days 60 --interval 2
"""
import argparse
import os
import shutil
import time

import pandas as pd

from common import ROOT, RAW_CSV

STREAM_DIR = os.path.join(ROOT, "stream")
INPUT_DIR = os.path.join(STREAM_DIR, "input")


def load_replay(start, days):
    if not os.path.exists(RAW_CSV):
        raise SystemExit(f"[ERREUR] Fichier de données introuvable : {RAW_CSV}")
    raw = pd.read_csv(RAW_CSV)
    raw["_ts"] = pd.to_datetime(raw["date_time"])
    t0 = pd.Timestamp(start)
    t1 = t0 + pd.Timedelta(days=days) if days else raw["_ts"].max() + pd.Timedelta(hours=1)
    return raw[(raw["_ts"] >= t0) & (raw["_ts"] < t1)].sort_values("_ts")


def run(start="2017-10-01", days=60, interval=2.0, hours_per_file=24, reset=True, log=print):
    if reset and os.path.exists(INPUT_DIR):
        shutil.rmtree(INPUT_DIR)
    os.makedirs(INPUT_DIR, exist_ok=True)
    data = load_replay(start, days)
    data["_slot"] = ((data["_ts"] - data["_ts"].min()).dt.total_seconds() // (3600 * hours_per_file)).astype(int)
    n = 0
    for slot, chunk in data.groupby("_slot"):
        name = f"traffic_{chunk['_ts'].min():%Y%m%d_%H%M}.csv"
        tmp = os.path.join(INPUT_DIR, "." + name + ".tmp")
        chunk.drop(columns=["_ts", "_slot"]).to_csv(tmp, index=False)
        os.replace(tmp, os.path.join(INPUT_DIR, name))
        n += 1
        if n % 10 == 0:
            log(f"[simulateur] {n} fichiers émis (dernier : {name}, {len(chunk)} relevés)")
        time.sleep(interval)
    log(f"[simulateur] terminé : {n} fichiers, {len(data)} relevés")
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Rejoue les données de circulation sous forme de flux de capteurs.")
    ap.add_argument("--start", default="2017-10-01", help="date de début du rejeu (AAAA-MM-JJ)")
    ap.add_argument("--days", type=int, default=60, help="0 = toute la période restante")
    ap.add_argument("--interval", type=float, default=2.0, help="secondes entre deux fichiers")
    ap.add_argument("--hours-per-file", type=int, default=24, help="nombre d'heures de données par fichier")
    a = ap.parse_args()
    run(a.start, a.days, a.interval, a.hours_per_file)
