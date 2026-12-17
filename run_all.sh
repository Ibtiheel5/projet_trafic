#!/usr/bin/env bash
# Exécute tout le projet dans l'ordre. Usage : ./run_all.sh [jours_streaming]
set -euo pipefail
cd "$(dirname "$0")"
[ -f data/Metro_Interstate_Traffic_Volume.csv ] || { echo "Placer Metro_Interstate_Traffic_Volume.csv dans data/"; exit 1; }
PY=${PYTHON:-python3}
DAYS=${1:-30}
$PY src/01_eda_preparation.py
$PY src/02_prediction.py
$PY src/03_congestion.py
$PY src/05_streaming.py --days "$DAYS" --interval 1
