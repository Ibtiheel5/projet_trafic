# Prédiction du trafic urbain et détection de la congestion (PySpark)

Projet de données massives : jeu de données UCI « Metro Interstate Traffic Volume » (ID 492),
48 204 relevés horaires sur l'autoroute I-94 (Minneapolis–Saint Paul), d'oct. 2012 à sept. 2018.

## Contenu

| Fichier | Rôle |
|---|---|
| `Traffic_Project.ipynb` | Notebook autonome en français : analyse, prévisions à plusieurs horizons, congestion et démonstration du traitement en continu |
| `src/common.py` | SparkSession, schéma, nettoyage, construction des variables (calendrier, météo, retards) |
| `src/viz.py` | Style des graphiques |
| `src/01_eda_preparation.py` | Analyse exploratoire, qualité des données, nettoyage -> `data/*.parquet`, figures `eda_*` |
| `src/02_prediction.py` | Régression Spark ML (linéaire, forêt aléatoire, GBT), 2 scénarios, références simples -> `models/pred_A`, `models/pred_B` |
| `src/03_congestion.py` | Niveaux de congestion (quantiles + KMeans), classifieur forêt aléatoire, détection d'anomalies (score z) |
| `src/04_stream_simulator.py` | Simulateur de capteurs : rejoue l'année de test fichier par fichier |
| `src/05_streaming.py` | Spark Structured Streaming : surveillance en continu (foreachBatch) + fenêtres glissantes avec filigrane |
| `dashboard.py` | Tableau de bord Streamlit en français : résultats, prévisions, congestion, rejeu, flux et assistant hors ligne |
| `run_all.sh` / `run_all.ps1` | Exécutent toutes les étapes dans l'ordre (Linux-macOS / Windows) |
| `setup_windows.ps1` | Windows : télécharge winutils.exe et hadoop.dll |
| `outputs/metrics/*.json` | Tous les résultats chiffrés |
| `outputs/figures/*.png` | Toutes les figures du rapport |
| `rapport/` | Rapport détaillé |

## Prérequis

- Java 17 ou 21 (requis par Spark 4), avec `JAVA_HOME` défini
- Python 3.10 à 3.12 recommandé (PySpark 4.0.1 n'est pas officiellement testé avec Python 3.13/3.14)
- Windows : voir la section « Windows » ci-dessous (winutils obligatoire)

```bash
python -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## Windows (PowerShell)

`run_all.sh` est un script Bash : sous PowerShell il ne fait rien. Utiliser `run_all.ps1`.

Sous Windows, Spark a besoin de **winutils.exe** et **hadoop.dll** pour écrire des fichiers
(Parquet, checkpoints). Sans eux, l'étape 1 échoue avec
`HADOOP_HOME and hadoop.home.dir are unset` et toutes les étapes suivantes échouent en cascade.

```powershell
cd C:\chemin\vers\projet_trafic
py -3.12 -m venv venv                 # ou : python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File setup_windows.ps1   # télécharge winutils.exe + hadoop.dll dans hadoop\bin
# copier Metro_Interstate_Traffic_Volume.csv dans data\
powershell -ExecutionPolicy Bypass -File run_all.ps1          # ou : .\run_all.ps1 -Days 10
```

`setup_windows.ps1` place les deux fichiers dans `hadoop\bin` du projet ; le code Python
définit alors `HADOOP_HOME` et le `PATH` tout seul. Si vous avez déjà un `HADOOP_HOME`
valide (contenant `bin\winutils.exe`), il est utilisé en priorité.
Installation manuelle possible : télécharger `winutils.exe` et `hadoop.dll` depuis
https://github.com/kontext-tech/winutils/tree/master/hadoop-3.4.0-win10-x64/bin
dans `C:\hadoop\bin`, puis `setx HADOOP_HOME C:\hadoop` et ajouter `C:\hadoop\bin` au PATH
(rouvrir le terminal ensuite).

Les avertissements `WARN NativeCodeLoader` et `incubator modules` sont normaux.

## Données

Télécharger le jeu de données sur https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume,
décompresser `Metro_Interstate_Traffic_Volume.csv.gz` et placer le CSV dans `data/`
(ou indiquer son chemin dans la variable d'environnement `TRAFFIC_CSV`).

## Exécution

```bash
./run_all.sh 30          # 30 = nombre de jours rejoués en continu
```

ou étape par étape :

```bash
python src/01_eda_preparation.py
python src/02_prediction.py        # ~10 min en local (4 cœurs)
python src/03_congestion.py
python src/05_streaming.py --days 30 --interval 1
```

Chaque étape vérifie que la précédente a bien produit ses fichiers et s'arrête sinon avec un message clair.

Le traitement en continu peut aussi tourner dans deux terminaux :
`python src/05_streaming.py --no-simulator --timeout 300` puis
`python src/04_stream_simulator.py --days 30 --interval 2`.

Pour un cluster, définir `SPARK_MASTER` (ex. `yarn`, `spark://hote:7077`) ; la mémoire du driver se règle avec `SPARK_DRIVER_MEMORY`.

## Tableau de bord interactif

Après avoir exécuté le pipeline, installez les dépendances facultatives du tableau de bord et lancez-le depuis la racine du projet :

```powershell
pip install streamlit plotly
streamlit run dashboard.py
```

Le tableau de bord présente les résultats déjà produits. Les pages de résultats, de congestion, de relecture et de traitement en continu sont consultables sans réentraîner les modèles. La prévision interactive charge le modèle Spark A et nécessite donc Java ainsi que les dépendances du projet.

## Générer le rapport Word

Après l'exécution du projet, installer la dépendance Node.js (Node.js 18 ou plus récent requis), puis générer le rapport :

```powershell
npm install
npm run build:report
```

Le fichier `rapport/Rapport_Prediction_Trafic.docx` est construit à partir des métriques et figures générées.
