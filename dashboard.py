"""
Tableau de bord Streamlit du projet de prédiction du trafic et de détection
de la congestion sur l'I-94 (PySpark).

Le tableau de bord lit les résultats déjà produits par les scripts Spark :
  outputs/metrics/*.json            -> indicateurs, modèles, congestion, anomalies
  outputs/figures/*.png             -> galerie de figures
  data/test_predictions.parquet     -> valeurs réelles et prédites, rejeu en direct
  data/profil_habituel.parquet      -> profil habituel pour les scores z
  stream/output/surveillance        -> surveillance Spark en continu
  stream/output/fenetres            -> fenêtres glissantes de 3 heures
  models/pred_A                     -> prévisions par scénario, chargées avec PySpark
                                       (les autres pages fonctionnent sans Spark)

Depuis la racine du projet (dossier contenant src/, data/ et outputs/) :
    pip install streamlit plotly pandas pyarrow
    streamlit run dashboard.py
"""
import json
import re
import sys
from datetime import date as _date, timedelta as _td
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# --------------------------------------------------------------------------
# Chemins (même organisation que dans src/common.py)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MET_DIR = ROOT / "outputs" / "metrics"
FIG_DIR = ROOT / "outputs" / "figures"
TEST_PRED = ROOT / "data" / "test_predictions.parquet"
PROFILE = ROOT / "data" / "profil_habituel.parquet"
MODEL_A = ROOT / "models" / "pred_A"
SRC_DIR = ROOT / "src"
STREAM_OUT = ROOT / "stream" / "output"
SURV_DIR = STREAM_OUT / "surveillance"
WIN_DIR = STREAM_OUT / "fenetres"

# --------------------------------------------------------------------------
# Couleurs des graphiques, harmonisées avec celles du rapport.
# --------------------------------------------------------------------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LEVEL_COLORS = ["#0aac23", "#fbb315", "#f18a59", "#dc3c3d"]
NAVY, INK, INK2, MUTED, LINE, BG = "#0f1b2d", "#0f172a", "#475569", "#94a3b8", "#e6eaf0", "#f4f6fa"
ACTUAL = "#334155"
LEVELS_EN = ["Fluide", "Modéré", "Dense", "Congestionné"]
LEVEL_ICONS = ["🟢", "🟡", "🟠", "🔴"]
FR2EN_LEVEL = {"Free-flow": "Fluide", "Moderate": "Modéré", "Dense": "Dense", "Congested": "Congestionné"}
FR2EN = {
    "Average profile (day, hour, holiday)": "Profil moyen (jour, heure, férié)",
    "Same hour last week (h-168)": "Persistance semaine précédente (h-168)",
    "Previous hour (h-1)": "Persistance heure précédente (h-1)",
    "Abnormal drop (incident / severe congestion)": "Chute anormale (incident / congestion sévère)",
    "Abnormal drop": "Chute anormale",
    "Abnormal peak": "Pic anormal",
    "Working day": "Jour ouvré",
    "Weekend / holiday": "Week-end / jour férié",
    "weather (all categories)": "Météo (toutes catégories)",
    "CHUTE_ANORMALE": "Chute anormale",
    "PIC_ANORMAL": "Pic anormal",
    "CONGESTION": "Congestion",
    "Free-flow": "Fluide",
    "Moderate": "Modéré",
    "Congested": "Congestionné",
    "Linear regression": "Régression linéaire",
    "Random forest": "Forêt aléatoire",
    "Random forest classifier": "Classifieur forêt aléatoire",
    "Gradient-boosted trees": "Arbres à gradient renforcé",
    "Regression B → thresholds": "Régression B → seuils",
    "Regression A → thresholds": "Régression A → seuils",
    "Average profile → thresholds": "Profil moyen → seuils",
    "Actual": "Réel",
    "Predicted": "Prévu",
    "Usual": "Habituel",
    "Forecast": "Prévision",
    "Weather": "Météo",
    "Level": "Niveau",
    "Model": "Modèle",
    "Group": "Groupe",
    "Metric": "Indicateur",
    "Value": "Valeur",
}
MODEL_EN = {"LinearRegression": "Régression linéaire", "RandomForest": "Forêt aléatoire",
            "GBT": "Arbres à gradient renforcé"}
WEATHERS = ["Clear", "Clouds", "Mist", "Rain", "Drizzle", "Snow", "Haze", "Fog", "Thunderstorm", "Smoke", "Squall"]
WEATHER_FR = {
    "Clear": "Ciel dégagé", "Clouds": "Nuageux", "Mist": "Brume", "Rain": "Pluie", "Drizzle": "Bruine",
    "Snow": "Neige", "Haze": "Voile de brume", "Fog": "Brouillard", "Thunderstorm": "Orage",
    "Smoke": "Fumée", "Squall": "Rafales",
}

try:  # Conserver le thème clair pour uniformiser l'affichage.
    st._config.set_option("theme.base", "light")
    st._config.set_option("theme.primaryColor", SERIES[0])
except Exception:
    pass
st.set_page_config(page_title="Trafic I-94", page_icon="🚦", layout="wide",
                   initial_sidebar_state="expanded")

# Modèle Plotly commun à tous les graphiques.
pio.templates["traffic"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, 'Source Sans Pro', 'Segoe UI', sans-serif", color=INK2, size=12),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=SERIES,
    xaxis=dict(gridcolor=LINE, linecolor="#d5dbe5", zeroline=False, showgrid=False, ticks="outside",
               tickcolor="#d5dbe5", title_font=dict(size=12, color=MUTED)),
    yaxis=dict(gridcolor=LINE, linecolor="rgba(0,0,0,0)", zeroline=False, title_font=dict(size=12, color=MUTED)),
    hoverlabel=dict(bgcolor="white", bordercolor="#d5dbe5", font=dict(color=INK, size=12)),
    legend=dict(font=dict(size=12, color=INK2)),
))
pio.templates.default = "plotly_white+traffic"

# --------------------------------------------------------------------------
# Styles CSS
# --------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, select, textarea {{
  font-family: 'Inter', 'Source Sans Pro', 'Segoe UI', sans-serif; }}
.stApp {{ background: {BG}; color: {INK}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stDecoration"], footer, #MainMenu {{
  display: none !important; }}
/* Garder la flèche d’ouverture de la barre latérale bien visible. */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {{
  display: flex !important; visibility: visible !important; background: {NAVY}; border-radius: 10px; }}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] * {{ color: #fff !important; }}
/* Navigation supérieure */
div[class*="st-key-nav_top"] {{ margin: -6px 0 14px 0; }}
div[class*="st-key-nav_top"] button {{ border-radius: 999px !important; }}
.block-container {{ padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1500px; }}
h1, h2, h3, h4 {{ color: {INK}; letter-spacing: -0.01em; }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, #14243b 100%); }}
[data-testid="stSidebar"] * {{ color: #cbd5e1; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.08); }}
.brand {{ display:flex; align-items:center; gap:12px; padding: 4px 4px 18px 4px; }}
.brand-logo {{ width:42px; height:42px; border-radius:12px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg, {SERIES[0]} 0%, #6a4ce2 100%); font-size:22px; box-shadow: 0 6px 18px rgba(37,125,224,.35); }}
.brand-name {{ color:#fff !important; font-weight:700; font-size:1.05rem; line-height:1.1; }}
.brand-sub {{ color:#8ea0b8 !important; font-size:.75rem; }}
.side-label {{ color:#6f819b !important; font-size:.68rem; font-weight:600; letter-spacing:.09em;
  text-transform:uppercase; margin: 6px 4px 6px 4px; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 9px 12px; border-radius: 10px; margin: 0;
  width: 100%; transition: background .15s; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,0.06); }}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {{ display:none; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
  background: rgba(37,125,224,0.18); box-shadow: inset 3px 0 0 {SERIES[0]}; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color:#fff !important; font-weight:600; }}
[data-testid="stSidebar"] [role="radiogroup"] p {{ font-size: .93rem; }}
.src-row {{ display:flex; align-items:center; gap:8px; font-size:.8rem; padding:3px 4px; color:#a9b7ca !important; }}
.dot {{ width:8px; height:8px; border-radius:50%; display:inline-block; flex:none; }}
[data-testid="stSidebar"] .stButton button {{ background: rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.12);
  color:#e2e8f0; border-radius:10px; width:100%; }}
[data-testid="stSidebar"] .stButton button:hover {{ background: rgba(255,255,255,0.12); border-color: rgba(255,255,255,0.25); }}
.side-foot {{ font-size:.72rem; color:#6f819b !important; padding: 8px 4px; line-height:1.5; }}

/* ---------- header ---------- */
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #1d3557 55%, #25467a 100%); border-radius: 18px;
  padding: 26px 30px; color: #fff; margin-bottom: 18px; position: relative; overflow: hidden;
  box-shadow: 0 10px 30px rgba(15,27,45,0.18); }}
.hero:after {{ content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px; border-radius:50%;
  background: radial-gradient(circle, rgba(37,125,224,.45) 0%, rgba(37,125,224,0) 70%); }}
.hero .eyebrow {{ font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color:#8fb4ea; font-weight:600; }}
.hero h1 {{ color:#fff; font-size:1.75rem; font-weight:800; margin:4px 0 6px 0; padding:0; }}
.hero p {{ color:#c4d2e6; margin:0; font-size:.95rem; max-width: 900px; }}
.chips {{ margin-top: 14px; display:flex; flex-wrap:wrap; gap:8px; position:relative; z-index:1; }}
.chip {{ font-size:.75rem; padding:4px 10px; border-radius:999px; background: rgba(255,255,255,0.10);
  border:1px solid rgba(255,255,255,0.16); color:#e6eefa; }}

/* ---------- KPI cards ---------- */
.kpi-grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 4px 0 18px 0; }}
.kpi {{ background:#fff; border:1px solid {LINE}; border-radius:14px; padding:16px 18px;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 4px 14px rgba(15,23,42,.04); }}
.kpi-top {{ display:flex; align-items:center; gap:10px; }}
.kpi-icon {{ width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-size:17px; }}
.kpi-label {{ font-size:.8rem; color:{INK2}; font-weight:500; }}
.kpi-value {{ font-size:1.65rem; font-weight:700; color:{INK}; margin-top:10px; letter-spacing:-0.02em; }}
.kpi-value small {{ font-size:.85rem; color:{MUTED}; font-weight:500; margin-left:3px; }}
.kpi-foot {{ display:flex; align-items:center; gap:8px; margin-top:6px; font-size:.76rem; color:{MUTED}; }}
.delta {{ font-weight:600; padding:2px 8px; border-radius:999px; font-size:.74rem; }}
.delta.good {{ background:#e7f7ec; color:#0a7d1f; }} .delta.bad {{ background:#fdecec; color:#b42324; }}
.delta.neutral {{ background:#eef2f7; color:{INK2}; }}

/* ---------- section titles & cards ---------- */
.sec {{ display:flex; align-items:baseline; justify-content:space-between; margin: 8px 0 2px 0; }}
.sec .sec-t {{ font-size:1.05rem !important; font-weight:700; color:{INK} !important; letter-spacing:-0.01em; }}
.sec .sec-h {{ font-size:.78rem; color:{MUTED}; }}
div[class*="st-key-card"] {{
  background:#fff; border-radius:16px !important; border:1px solid {LINE} !important;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 6px 20px rgba(15,23,42,.04); }}
.status {{ border-radius:16px; padding:18px 22px; background:#fff; border:1px solid {LINE};
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 6px 20px rgba(15,23,42,.05); position:relative; overflow:hidden; }}
.status:before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:6px; background: var(--lvl); }}
.status .meta {{ font-size:.8rem; color:{MUTED}; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
.status .big {{ font-size:1.8rem; font-weight:800; color:{INK}; margin:6px 0 4px 0; letter-spacing:-0.02em; }}
.status .sub {{ font-size:.9rem; color:{INK2}; }}
.pill {{ display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; font-size:.75rem;
  font-weight:600; background: color-mix(in srgb, var(--c) 14%, white); color: color-mix(in srgb, var(--c) 75%, black); }}
.live {{ width:8px; height:8px; border-radius:50%; background:#dc3c3d; box-shadow:0 0 0 0 rgba(220,60,61,.6);
  animation: pulse 1.4s infinite; display:inline-block; }}
@keyframes pulse {{ 0% {{ box-shadow:0 0 0 0 rgba(220,60,61,.55); }} 70% {{ box-shadow:0 0 0 9px rgba(220,60,61,0); }}
  100% {{ box-shadow:0 0 0 0 rgba(220,60,61,0); }} }}
.empty {{ background:#fff; border:1px dashed #cfd6e1; border-radius:16px; padding:28px; text-align:center; color:{INK2}; }}
.empty .ic {{ font-size:30px; }} .empty b {{ display:block; color:{INK}; margin:6px 0 4px 0; font-size:1rem; }}
.empty code {{ background:#eef2f7; padding:2px 6px; border-radius:6px; color:{INK}; }}
.note {{ font-size:.8rem; color:{MUTED}; margin-top:-4px; }}
.alert-item {{ display:flex; gap:10px; align-items:center; padding:8px 0; border-bottom:1px solid {LINE}; font-size:.85rem; }}
.alert-item:last-child {{ border-bottom:none; }}
.alert-item .t {{ color:{MUTED}; font-variant-numeric: tabular-nums; min-width:92px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ background:#fff; border:1px solid {LINE}; border-radius:10px; padding: 6px 14px; }}
.stTabs [aria-selected="true"] {{ background:{NAVY}; color:#fff; }}
.stButton button[kind="primary"] {{ background:{SERIES[0]}; border-color:{SERIES[0]}; }}
[data-testid="stDataFrame"] {{ border-radius: 12px; overflow:hidden; }}
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{ background: {BG} !important; }}
[data-testid="stChatInput"] {{ border-radius: 14px; box-shadow: 0 4px 16px rgba(15,23,42,.06); }}
div[class*="st-key-assist_side"] .stButton button {{ text-align:left; justify-content:flex-start; border-radius:10px; }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------
def tr(s):
    return FR2EN.get(s, FR2EN_LEVEL.get(s, s))


def fmt_int(x):
    return f"{x:,.0f}" if x is not None else "–"


JOURS_FR = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
           "octobre", "novembre", "décembre"]


def date_fr(value, weekday=False, year=True):
    day = pd.Timestamp(value)
    parts = [JOURS_FR[day.weekday()]] if weekday else []
    parts.append(f"{day.day} {MOIS_FR[day.month - 1]}")
    if year:
        parts.append(str(day.year))
    return " ".join(parts)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def hero(eyebrow, title, text, chips=()):
    c = "".join(f"<span class='chip'>{x}</span>" for x in chips)
    html(f"<div class='hero'><div class='eyebrow'>{eyebrow}</div><h1>{title}</h1><p>{text}</p>"
         f"{'<div class=chips>' + c + '</div>' if chips else ''}</div>")


def kpis(items):
    """Affiche des indicateurs avec libellé, valeur, unité et précision facultative."""
    cards = []
    for it in items:
        tint = it.get("tint", SERIES[0])
        delta = ""
        if it.get("delta"):
            cls = {True: "good", False: "bad", None: "neutral"}[it.get("good")]
            delta = f"<span class='delta {cls}'>{it['delta']}</span>"
        foot = f"<div class='kpi-foot'>{delta}<span>{it.get('foot', '')}</span></div>" if (delta or it.get("foot")) else ""
        unit = f"<small>{it['unit']}</small>" if it.get("unit") else ""
        cards.append(
            f"<div class='kpi'><div class='kpi-top'><div class='kpi-icon' style='background:{tint}1f;color:{tint}'>"
            f"{it['icon']}</div><div class='kpi-label'>{it['label']}</div></div>"
            f"<div class='kpi-value'>{it['value']}{unit}</div>{foot}</div>")
    html("<div class='kpi-grid'>" + "".join(cards) + "</div>")


def section(title, hint=""):
    html(f"<div class='sec'><div class='sec-t'>{title}</div><div class='sec-h'>{hint}</div></div>")


def empty(icon, title, text):
    html(f"<div class='empty'><div class='ic'>{icon}</div><b>{title}</b>{text}</div>")


def status_card(color, meta, big, sub):
    html(f"<div class='status' style='--lvl:{color}'><div class='meta'>{meta}</div>"
         f"<div class='big'>{big}</div><div class='sub'>{sub}</div></div>")


def level_pill(i):
    return f"<span class='pill' style='--c:{LEVEL_COLORS[i]}'>{LEVEL_ICONS[i]} {LEVELS_EN[i]}</span>"


def chart(fig, height=360, key=None, legend=True, hover="x unified", right=8):
    fig.update_layout(height=height, margin=dict(l=8, r=right, t=36 if legend else 10, b=8), hovermode=hover,
                      showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False, "displaylogo": False})


def card(key):
    return st.container(border=True, key=f"card_{key}")


# --------------------------------------------------------------------------
# Loading (cached; the file time is part of the key, so a new run of the
# Spark scripts is picked up without restarting the dashboard)
# --------------------------------------------------------------------------
def _mtime(p: Path):
    return p.stat().st_mtime if p.exists() else 0


@st.cache_data
def _load_json(path: str, mtime: float):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_json(name):
    p = MET_DIR / name
    return _load_json(str(p), _mtime(p)) if p.exists() else None


@st.cache_data
def _load_parquet(path: str, mtime: float):
    df = pd.read_parquet(path)
    if "ts" in df:
        df["ts"] = pd.to_datetime(df["ts"])
        df = df.sort_values("ts").reset_index(drop=True)
    return df


def load_test_pred():
    return _load_parquet(str(TEST_PRED), _mtime(TEST_PRED)) if TEST_PRED.exists() else None


def load_profile():
    return _load_parquet(str(PROFILE), _mtime(PROFILE)) if PROFILE.exists() else None


def read_spark_dir(folder: Path):
    """Reads a Parquet folder written by Spark file by file, so that a file
    still being written by the running stream does not break the page."""
    if not folder.exists():
        return None
    parts = []
    for f in sorted(folder.glob("*.parquet")):
        try:
            parts.append(pd.read_parquet(f))
        except Exception:
            pass  # still being written: read on the next refresh
    return pd.concat(parts, ignore_index=True) if parts else None


def level_of(v, th):
    return 0 if v < th[0] else 1 if v < th[1] else 2 if v < th[2] else 3


eda = load_json("eda_stats.json")
pred = load_json("prediction_metrics.json")
cong = load_json("congestion_metrics.json")
cfg = load_json("congestion_config.json")
strm = load_json("streaming_metrics.json")
TH = cfg["thresholds"] if cfg else None


def need(obj, script, what="résultats"):
    if obj is None:
        empty("🗂️", f"Aucun {what} pour le moment",
              f"Lancez <code>python {script}</code> depuis le dossier du projet, puis cliquez sur "
              "<i>Recharger les données</i> dans le menu latéral.")
        st.stop()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
PAGES = {"Overview": "📊  Vue d’ensemble", "Live replay": "▶️  Relecture en direct",
         "What-if prediction": "🔮  Prévision par scénario", "Assistant": "💬  Assistant",
         "Prediction": "📈  Prévisions", "Congestion": "🚦  Congestion",
         "Streaming (Spark)": "⚡  Flux Spark", "Figures": "🖼️  Figures du rapport"}
# Le menu latéral et les boutons de navigation restent synchronisés.
_ss = st.session_state
_ss.setdefault("page", "Overview")
_ss.setdefault("nav_side", _ss.page)
_ss.setdefault("nav_top", _ss.page)


def _from_side():
    _ss.page = _ss.nav_top = _ss.nav_side


def _from_top():
    if _ss.nav_top:
        _ss.page = _ss.nav_side = _ss.nav_top
    else:  # Un nouveau clic sur la page sélectionnée ne change pas la sélection.
        _ss.nav_top = _ss.page


with st.sidebar:
    html("<div class='brand'><div class='brand-logo'>🚦</div><div><div class='brand-name'>Trafic I-94<br>Analyse"
         "</div><div class='brand-sub'>Minneapolis – Saint Paul</div></div></div>")
    html("<div class='side-label'>Navigation</div>")
    st.radio("Navigation", list(PAGES), format_func=PAGES.get, label_visibility="collapsed", key="nav_side",
             on_change=_from_side)
    st.divider()
    html("<div class='side-label'>Sources des données</div>")
    for label, p in [("Métriques", MET_DIR), ("Prévisions de test", TEST_PRED), ("Profil habituel", PROFILE),
                     ("Modèle A (scénario)", MODEL_A), ("Flux Spark", SURV_DIR), ("Figures", FIG_DIR)]:
        col = "#22c55e" if p.exists() else "#64748b"
        html(f"<div class='src-row'><span class='dot' style='background:{col}'></span>{label}"
             f"<span style='margin-left:auto;opacity:.7'>{'disponible' if p.exists() else 'absent'}</span></div>")
    st.write("")
    if st.button("↻  Recharger les données"):
        st.cache_data.clear()
        st.rerun()
    html("<div class='side-foot'>Jeu de données UCI 492 · Metro Interstate Traffic Volume<br>"
         "Apache Spark 4 · Spark ML · traitement en continu</div>")


# ==========================================================================
# Overview
# ==========================================================================
def page_overview():
    period = f"{eda['periode'][0][:7]} → {eda['periode'][1][:7]}" if eda else ""
    hero("Projet de données massives · Apache Spark", "Prévision du trafic et détection de la congestion",
         "Trafic horaire vers l’ouest sur l’autoroute I-94, entre Minneapolis et Saint Paul. Spark ML prévoit le volume, "
         "classe la congestion en quatre niveaux, repère les situations anormales et traite les données en continu.",
         ["PySpark", "Spark ML", "Structured Streaming", f"Données {period}" if period else "UCI 492"])
    need(pred, "src/02_prediction.py")

    bB = pred["scenario_B"]["meilleur"]; bA = pred["scenario_A"]["meilleur"]
    tB = pred["scenario_B"]["final"][bB]["test"]; tA = pred["scenario_A"]["final"][bA]["test"]
    best_naive = min(pred["bases_naives"].items(), key=lambda kv: kv[1]["rmse"])
    gain = 1 - tB["rmse"] / best_naive[1]["rmse"]
    items = []
    if eda:
        items.append(dict(icon="🗃️", label="Relevés horaires nettoyés", value=fmt_int(eda["n_lignes_nettoyees"]),
                          tint=SERIES[6], foot=f"sur {fmt_int(eda['n_lignes_brutes'])} relevés bruts"))
    items += [
        dict(icon="🎯", label="Meilleure RMSE (scénario B)", value=f"{tB['rmse']:.0f}", unit="véh/h", tint=SERIES[1],
             delta=f"−{gain:.0%}", good=True, foot="par rapport à la meilleure référence simple"),
        dict(icon="📐", label="R² du scénario B", value=f"{tB['r2']:.3f}", tint=SERIES[0],
             foot=MODEL_EN.get(bB, bB)),
        dict(icon="🌦️", label="R² du scénario A", value=f"{tA['r2']:.3f}", tint=SERIES[2],
             foot="calendrier et météo uniquement"),
    ]
    if cong:
        items.append(dict(icon="🚦", label="Exactitude des niveaux", value=f"{cong['classifieur_rf']['accuracy']:.1%}",
                          tint=LEVEL_COLORS[3], foot="classifieur forêt aléatoire"))
    kpis(items)

    left, right = st.columns([1.05, 1])
    with left, card("c1"):
        section("Comparaison des modèles", "année de test · plus la RMSE est faible, meilleur est le modèle")
        rows = [{"Modèle": tr(k), "Catégorie": "Référence simple", "RMSE": v["rmse"]}
                for k, v in pred["bases_naives"].items()]
        for sc, grp in [("scenario_A", "Scénario A"), ("scenario_B", "Scénario B")]:
            for m, v in pred[sc]["final"].items():
                rows.append({"Modèle": f"{grp} · {MODEL_EN.get(m, m)}", "Catégorie": grp,
                             "RMSE": v["test"]["rmse"]})
        df = pd.DataFrame(rows).sort_values("RMSE")
        fig = px.bar(df, x="RMSE", y="Modèle", color="Catégorie", orientation="h", text_auto=".0f",
                     color_discrete_map={"Référence simple": "#cbd5e1", "Scénario A": SERIES[0], "Scénario B": SERIES[1]},
                     labels={"Modèle": "Modèle", "Catégorie": "Catégorie"})
        fig.update_traces(marker_line_width=0, textfont_size=11)
        fig.update_yaxes(categoryorder="total descending", title=None)
        fig.update_xaxes(title="Véhicules par heure")
        chart(fig, 390, hover="closest")
    with right, card("c2"):
        section("Journée type", "moyenne et intervalle entre les 10e et 90e centiles")
        if eda and eda.get("profil_horaire"):
            prof = pd.DataFrame(eda["profil_horaire"])
            fig = go.Figure()
            for i, (day, g) in enumerate(prof.groupby("type_jour", sort=False)):
                col = SERIES[i]
                fig.add_trace(go.Scatter(x=g.hour, y=g.p90, line=dict(width=0), showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=g.hour, y=g.p10, fill="tonexty", line=dict(width=0),
                                         fillcolor=col + "26", showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=g.hour, y=g.m, name=tr(day), line=dict(color=col, width=2.5),
                                         hovertemplate="%{y:,.0f} véh/h"))
            fig.update_xaxes(title="Heure de la journée", dtick=3)
            fig.update_yaxes(title="Véhicules par heure")
            chart(fig, 390)

    if strm:
        section("Bilan du traitement en continu", "rejeu de la période de test avec Spark Structured Streaming")
        kpis([
            dict(icon="📡", label="Relevés traités", value=fmt_int(strm["n_releves"]), tint=SERIES[0],
                 foot=f"{strm['n_lots']} micro-lots"),
            dict(icon="📏", label="MAE en continu", value=f"{strm['mae_globale']:.0f}", unit="véh/h", tint=SERIES[1]),
            dict(icon="✅", label="Exactitude des niveaux", value=f"{strm['exactitude_niveaux']:.1%}", tint=SERIES[5]),
            dict(icon="⏱️", label="Latence moyenne par lot", value=f"{strm['latence_moyenne_lot_s']:.1f}", unit="s",
                 tint=SERIES[6]),
        ])


# ==========================================================================
# Relecture en direct (sans Spark)
# ==========================================================================
ALERT_STYLE = {"Congestion": ("circle", LEVEL_COLORS[3], "🔴"), "Abnormal drop": ("triangle-down", LEVEL_COLORS[3], "🔻"),
               "Abnormal peak": ("triangle-up", SERIES[6], "🔺")}


@st.cache_data
def replay_table(tp_mtime: float, prof_mtime: float):
    tp = load_test_pred().copy()
    prof = load_profile()
    zth = cfg["z_threshold"] if cfg else 2.5
    if prof is not None:
        tp = tp.merge(prof, on=["dayofweek", "hour", "is_holiday"], how="left")
        tp["z"] = (tp.traffic_volume - tp.mu) / tp.sigma.clip(lower=1.0)
    else:
        tp["mu"] = tp["pred_profil"]; tp["z"] = float("nan")
    tp["level"] = tp.traffic_volume.apply(lambda v: level_of(v, TH))
    tp["pred_level"] = tp.pred_B.apply(lambda v: level_of(v, TH))
    tp["alert"] = None
    tp.loc[tp.z >= zth, "alert"] = "Abnormal peak"
    tp.loc[tp.level == 3, "alert"] = "Congestion"
    tp.loc[tp.z <= -zth, "alert"] = "Abnormal drop"
    return tp.sort_values("ts").reset_index(drop=True)


def page_replay():
    hero("Simulation", "Relecture en direct",
         "L’année de test est rejouée heure par heure, comme si les capteurs routiers transmettaient un relevé horaire : "
         "volume réel, prévision à une heure, niveau de congestion et alertes.")
    if not TEST_PRED.exists():
        need(None, "src/02_prediction.py", "prévisions de test")
    need(cfg, "src/03_congestion.py", "seuils de congestion")
    tp = replay_table(_mtime(TEST_PRED), _mtime(PROFILE))
    ss = st.session_state
    ss.setdefault("rp_pos", 0); ss.setdefault("rp_start", 0); ss.setdefault("rp_play", False)

    with card("c3"):
        c = st.columns([1.3, 0.8, 0.7, 0.7, 1.4, 1.2], vertical_alignment="bottom")
        start = c[0].date_input("Date de début", value=tp.ts.iloc[ss.rp_start].date(),
                                min_value=tp.ts.min().date(), max_value=tp.ts.max().date())
        if c[1].button("⏸  Pause" if ss.rp_play else "▶  Lire", type="primary", width="stretch"):
            ss.rp_play = not ss.rp_play
            st.rerun()
        if c[2].button("⏭  +1 h", width="stretch"):
            ss.rp_pos = min(ss.rp_pos + 1, len(tp) - 1)
        if c[3].button("⟲  Recommencer", width="stretch"):
            i = int(tp.ts.searchsorted(pd.Timestamp(start)))
            ss.rp_pos = ss.rp_start = min(i, len(tp) - 1); ss.rp_play = False
        speed = c[4].select_slider("Vitesse", options=[1, 2, 3, 6, 12, 24], value=ss.get("rp_speed", 1),
                                   format_func=lambda h: f"{h} h/s", key="rp_speed")
        win_h = c[5].select_slider("Fenêtre", options=[24, 48, 72, 168], value=48, key="rp_win",
                                   format_func=lambda h: f"{h} h" if h < 168 else "1 semaine")
    if pd.Timestamp(start).date() != tp.ts.iloc[ss.rp_start].date():
        i = int(tp.ts.searchsorted(pd.Timestamp(start)))
        ss.rp_pos = ss.rp_start = min(i, len(tp) - 1)

    @st.fragment(run_every=1.0 if ss.rp_play else None)
    def tick():
        if ss.rp_play:
            ss.rp_pos = min(ss.rp_pos + speed, len(tp) - 1)
            if ss.rp_pos >= len(tp) - 1:
                ss.rp_play = False
        pos, st0 = ss.rp_pos, min(ss.rp_start, ss.rp_pos)
        now = tp.iloc[pos]
        lvl, plvl = int(now.level), int(now.pred_level)
        state = "<span class='live'></span> EN DIRECT" if ss.rp_play else "⏸ EN PAUSE"
        alert = (f" &nbsp;<span class='pill' style='--c:{ALERT_STYLE[now.alert][1]}'>⚠ {tr(now.alert)}</span>"
                 if now.alert else "")
        status_card(LEVEL_COLORS[lvl],
                    f"{state} · {date_fr(now.ts, weekday=True)} · {now.ts:%H:00} · "
                    f"{WEATHER_FR.get(now.weather_main, now.weather_main)}",
                    f"{now.traffic_volume:,.0f} <span style='font-size:1rem;color:{MUTED};font-weight:500'>véh/h</span>"
                    f" &nbsp;{level_pill(lvl)}{alert}",
                    f"Prévision à une heure <b>{now.pred_B:,.0f}</b> véh/h {level_pill(plvl)} &nbsp;·&nbsp; "
                    f"profil habituel à cette heure <b>{now.mu:,.0f}</b> véh/h")
        st.write("")
        done = tp.iloc[st0:pos + 1]
        mae = (done.pred_B - done.traffic_volume).abs().mean()
        kpis([
            dict(icon="⏱️", label="Heures rejouées", value=fmt_int(len(done)), tint=SERIES[6],
                 foot=f"depuis le {date_fr(tp.ts.iloc[st0])}"),
            dict(icon="📏", label="MAE jusqu’ici", value=f"{mae:.0f}", unit="véh/h", tint=SERIES[1], foot="scénario B"),
            dict(icon="✅", label="Exactitude des niveaux jusqu’ici", value=f"{(done.level == done.pred_level).mean():.1%}",
                 tint=SERIES[5]),
            dict(icon="🚨", label="Alertes jusqu’ici", value=fmt_int(done.alert.notna().sum()), tint=LEVEL_COLORS[3],
                 foot=f"{(done.alert == 'Congestion').sum()} congestion(s)"),
        ])
        left, right = st.columns([3, 1.15])
        with left, card("c4"):
            section("Flux de trafic", f"{win_h} dernières heures")
            view = tp[(tp.ts > now.ts - pd.Timedelta(hours=win_h)) & (tp.ts <= now.ts)]
            fig = go.Figure()
            fig.add_hrect(y0=TH[2], y1=8000, fillcolor=LEVEL_COLORS[3], opacity=0.06, line_width=0)
            fig.add_trace(go.Scatter(x=view.ts, y=view.mu, name="Profil habituel", line=dict(color=MUTED, width=1.5, dash="dot"),
                                     hovertemplate="%{y:,.0f}"))
            fig.add_trace(go.Scatter(x=view.ts, y=view.traffic_volume, name="Volume réel", line=dict(color=ACTUAL, width=2.5),
                                     hovertemplate="%{y:,.0f}"))
            fig.add_trace(go.Scatter(x=view.ts, y=view.pred_B, name="Volume prévu", line=dict(color=SERIES[1], width=2.5),
                                     hovertemplate="%{y:,.0f}"))
            for name, (sym, col, _) in ALERT_STYLE.items():
                sub = view[view.alert == name]
                if len(sub):
                    fig.add_trace(go.Scatter(x=sub.ts, y=sub.traffic_volume, mode="markers", name=tr(name),
                                             marker=dict(symbol=sym, size=11, color=col, line=dict(color="white", width=2)),
                                             hovertemplate="%{y:,.0f}"))
            fig.add_trace(go.Scatter(x=[now.ts], y=[now.traffic_volume], mode="markers", showlegend=False,
                                     hoverinfo="skip", marker=dict(size=17, color=LEVEL_COLORS[lvl],
                                                                   line=dict(color="white", width=3))))
            fig.update_yaxes(title="Véhicules par heure", range=[0, max(7600, float(view.traffic_volume.max()) * 1.05)])
            fig.update_xaxes(range=[now.ts - pd.Timedelta(hours=win_h), now.ts + pd.Timedelta(hours=1)])
            chart(fig, 400, key="rp_chart")
        with right, card("c5"):
            section("Heures par niveau")
            cnt = done.level.value_counts().reindex(range(4), fill_value=0)
            fig = go.Figure(go.Bar(x=cnt.values, y=LEVELS_EN, orientation="h", marker_color=LEVEL_COLORS,
                                   text=cnt.values, textposition="auto", hovertemplate="%{x} h<extra></extra>"))
            fig.update_yaxes(autorange="reversed"); fig.update_xaxes(showticklabels=False, showgrid=False)
            chart(fig, 170, key="rp_levels", legend=False, hover="closest")
            section("Fil des alertes")
            al = done[done.alert.notna()].tail(6).iloc[::-1]
            if al.empty:
                html("<div class='note' style='margin-top:6px'>Aucune alerte pour le moment.</div>")
            else:
                html("".join(f"<div class='alert-item'><span>{ALERT_STYLE[r.alert][2]}</span><span class='t'>"
                             f"{date_fr(r.ts, year=False)} · {r.ts:%H:00}</span><span>{tr(r.alert)}<br><span style='color:{MUTED}'>"
                             f"{r.traffic_volume:,.0f} véh/h</span></span></div>" for _, r in al.iterrows()))

    tick()


# ==========================================================================
# Prévision par scénario (modèle A chargé avec PySpark)
# ==========================================================================
def _prepare_spark_env():
    """Configure Spark comme dans les scripts du projet, quel que soit le terminal utilisé."""
    import glob
    import os
    def ok_jdk(path):
        name = os.path.basename(os.path.normpath(path or "")).lower()
        exe = "java.exe" if os.name == "nt" else "java"
        return bool(path) and os.path.exists(os.path.join(path, "bin", exe)) and bool(re.search(r"(^|[^0-9])(17|21)([^0-9]|$)", name))
    if not ok_jdk(os.environ.get("JAVA_HOME")):
        pats = ([r"C:\Program Files\Eclipse Adoptium\jdk-17*", r"C:\Program Files\Eclipse Adoptium\jdk-21*",
                 r"C:\Program Files\Java\jdk-17*", r"C:\Program Files\Java\jdk-21*",
                 r"C:\Program Files\Microsoft\jdk-17*", r"C:\Program Files\Microsoft\jdk-21*",
                 r"C:\Program Files\Zulu\zulu-17*", r"C:\Program Files\Zulu\zulu-21*",
                 r"C:\Program Files\Amazon Corretto\jdk17*", r"C:\Program Files\Amazon Corretto\jdk21*"]
                if os.name == "nt" else ["/usr/lib/jvm/*17*", "/usr/lib/jvm/*21*",
                                         "/Library/Java/JavaVirtualMachines/*17*/Contents/Home",
                                         "/Library/Java/JavaVirtualMachines/*21*/Contents/Home"])
        found = [d for pat in pats for d in sorted(glob.glob(pat), reverse=True) if ok_jdk(d)]
        if found:
            os.environ["JAVA_HOME"] = found[0]
            os.environ["PATH"] = os.path.join(found[0], "bin") + os.pathsep + os.environ.get("PATH", "")
    if os.name == "nt" and not os.environ.get("HADOOP_HOME"):
        local = ROOT / "hadoop"
        if (local / "bin" / "winutils.exe").exists():
            os.environ["HADOOP_HOME"] = str(local)
            os.environ["PATH"] = str(local / "bin") + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


@st.cache_resource(show_spinner="Démarrage du moteur de prévision (première fois, environ 20 s)…")
def load_model_a():
    _prepare_spark_env()
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    from common import get_spark, add_calendar_features
    from pyspark.ml import PipelineModel
    spark = get_spark("Dashboard-WhatIf", shuffle_partitions=1)
    return spark, PipelineModel.load(str(MODEL_A)), add_calendar_features


def _err_text(e):
    """Retourne le texte complet et les lignes utiles d'une erreur Java/PySpark."""
    full = f"{type(e).__name__}: {e}"
    lines = [l.strip() for l in str(e).splitlines() if l.strip() and not l.strip().startswith("at ")]
    key = [l for l in lines if re.search(r"(Exception|Error)\b", l) and not l.startswith("An error occurred")]
    short = (key[0] if key else (lines[0] if lines else type(e).__name__))[:300]
    return short, full


def model_a_status():
    if not MODEL_A.exists():
        return None, "missing"
    try:
        return load_model_a(), None
    except BaseException as e:  # SystemExit from common.py (winutils) included
        return None, _err_text(e)


@st.cache_data(show_spinner=False)
def predict_rows(rows: tuple, model_mtime: float):
    """Envoie les lignes à Spark sous forme de table SQL VALUES, sans processus Python supplémentaire."""
    from pyspark.sql import functions as F
    (spark, model, add_cal), _ = model_a_status()

    def q(x):
        return "'" + str(x).replace("'", "") + "'"
    values = ", ".join(f"({i}, {q(r[0])}, {q(r[1])}, CAST({float(r[2])} AS DOUBLE), CAST({float(r[3])} AS DOUBLE), "
                       f"CAST({float(r[4])} AS DOUBLE), {int(r[5])}, {int(r[6])})" for i, r in enumerate(rows))
    sdf = spark.sql(f"SELECT * FROM VALUES {values} AS t(rid, ts_str, weather_main, temp_c, rain_1h, snow_1h, "
                    f"clouds_all, is_holiday)")
    sdf = add_cal(sdf.withColumn("ts", F.to_timestamp("ts_str")))  # parsed in Spark (UTC session, as in training)
    out = [(r["rid"], r["prediction"]) for r in model.transform(sdf).select("rid", "prediction").collect()]
    return [max(float(v), 0.0) for _, v in sorted(out)]


def _weather_factor():
    """Rapport entre le volume moyen par météo et le volume moyen global en semaine."""
    if not (eda and eda.get("volume_par_meteo_jours_ouvres")):
        return {}
    w = pd.DataFrame(eda["volume_par_meteo_jours_ouvres"])
    ref = (w.m * w.n).sum() / w.n.sum()
    return {r.weather_main: r.m / ref for r in w.itertuples()}


def forecast(rows):
    """Prévoit avec le modèle A Spark, ou ajuste le profil habituel selon la météo."""
    err = None
    if MODEL_A.exists():
        res, err = model_a_status()
        if res is not None:
            try:
                return predict_rows(rows, _mtime(MODEL_A)), "Modèle A Spark ML", None
            except BaseException as e:
                err = _err_text(e)
    else:
        err = ("Modèle models/pred_A absent : exécutez src/02_prediction.py", "Modèle models/pred_A absent")
    prof = load_profile()
    if prof is None:
        return None, "", err
    p = prof.set_index(["dayofweek", "hour", "is_holiday"]).mu
    wf = _weather_factor()
    vals = []
    for ts, weather, *_rest, hol in rows:
        t = pd.Timestamp(ts)
        mu = p.get((spark_dayofweek(t), t.hour, int(hol)), p.get((spark_dayofweek(t), t.hour, 0), 0.0))
        vals.append(max(float(mu) * wf.get(weather, 1.0), 0.0))
    return vals, "Profil habituel × facteur météo (Spark indisponible)", err


def show_engine_error(err, where="page"):
    if err is None:
        return
    html(f"<div class='note' style='margin:6px 0'>⚠️ Le modèle Spark n’a pas pu être utilisé. Cette prévision provient "
         f"du profil habituel ajusté selon la météo. Cause : <code>{err[0]}</code></div>")
    with st.expander("Détails techniques"):
        st.code(err[1][-4000:])


def spark_dayofweek(d):
    return (pd.Timestamp(d).dayofweek + 1) % 7 + 1  # Spark: 1 = Sunday … 7 = Saturday


def page_whatif():
    hero("Planification par scénario", "Prévoir le trafic selon des conditions",
         "Choisissez un jour, une heure et une météo : le modèle A (calendrier et météo, entraîné avec Spark ML) prévoit "
         "le volume du trafic et le niveau de congestion. La prévision est actualisée à chaque changement.")
    need(cfg, "src/03_congestion.py", "seuils de congestion")
    left, right = st.columns([1, 2.4])
    with left, card("c6"):
        section("Conditions")
        day = st.date_input("Jour", value=pd.Timestamp("2018-03-14").date())
        hour = st.slider("Heure", 0, 23, 8, format="%d:00")
        holiday = st.toggle("Jour férié", value=False)
        weather = st.selectbox("Météo", WEATHERS, index=1, format_func=lambda w: WEATHER_FR.get(w, w))
        temp = st.slider("Température (°C)", -30, 40, 5)
        rain = st.slider("Pluie (mm par heure)", 0.0, 20.0, 0.0, 0.5)
        snow = st.slider("Neige (mm par heure)", 0.0, 0.5, 0.0, 0.05)
        clouds = st.slider("Couverture nuageuse (%)", 0, 100, 75 if weather != "Clear" else 0)

    prof = load_profile()
    usual = None
    if prof is not None:
        p = prof[(prof.dayofweek == spark_dayofweek(day)) & (prof.is_holiday == int(holiday))].set_index("hour").sort_index()
        usual = p if len(p) else None

    with right:
        curve, pr = None, None
        ds = f"{pd.Timestamp(day):%Y-%m-%d}"
        day_rows = tuple((f"{ds} {h:02d}:00:00", weather, float(temp), rain, snow, int(clouds), int(holiday))
                         for h in range(24))
        w_rows = tuple((f"{ds} {hour:02d}:00:00", w, float(temp), rain, snow, int(clouds), int(holiday))
                       for w in WEATHERS)
        with st.spinner("Calcul de la prévision…"):
            pr, source, err = forecast(day_rows + w_rows)
        if pr is None:
            empty("🔮", "Aucune prévision disponible",
                  "Exécutez <code>python src/02_prediction.py</code> et <code>python src/03_congestion.py</code>, "
                  "puis rechargez les données.")
            if err:
                with st.expander("Détails techniques"):
                    st.code(err[1][-4000:])
            return
        curve = pd.Series(pr[:24], index=range(24))
        v = curve[hour]; lvl = level_of(v, TH)
        u = usual.mu.get(hour) if usual is not None else None
        peak_h = int(curve.idxmax())
        n_cong = int((curve.apply(lambda x: level_of(x, TH)) == 3).sum())
        status_card(LEVEL_COLORS[lvl],
                    f"PRÉVISION · {date_fr(day, weekday=True)} · {hour:02d}:00 · "
                    f"{WEATHER_FR.get(weather, weather)}, {temp} °C"
                    f"{' · jour férié' if holiday else ''}",
                    f"{v:,.0f} <span style='font-size:1rem;color:{MUTED};font-weight:500'>véh/h</span>"
                    f" &nbsp;{level_pill(lvl)}",
                    (f"{v - u:+,.0f} véh/h par rapport au profil habituel ({u:,.0f}) &nbsp;·&nbsp; " if u is not None else "")
                    + f"pic journalier {curve.max():,.0f} véh/h à {peak_h:02d}:00 &nbsp;·&nbsp; "
                    f"{n_cong} heure(s) de congestion")
        show_engine_error(err)
        st.write("")
        with card("c7"):
            section("Journée complète selon ces conditions", "les zones colorées indiquent les niveaux de congestion")
            fig = go.Figure()
            top = 7600
            for i, (lo, hi) in enumerate(zip([0] + TH, TH + [top])):
                fig.add_hrect(y0=lo, y1=hi, fillcolor=LEVEL_COLORS[i], opacity=0.07, line_width=0,
                              annotation_text=LEVELS_EN[i], annotation_position="right",
                              annotation_font=dict(size=10, color=MUTED))
            if usual is not None:
                fig.add_trace(go.Scatter(x=usual.index, y=usual.mu + usual.sigma, line=dict(width=0),
                                         showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=usual.index, y=(usual.mu - usual.sigma).clip(lower=0), fill="tonexty",
                                         fillcolor="rgba(148,163,184,0.20)", line=dict(width=0),
                                         name="Profil habituel ± 1 écart-type", hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=usual.index, y=usual.mu, name="Profil habituel (même type de journée)",
                                         line=dict(color=MUTED, width=2, dash="dot"), hovertemplate="%{y:,.0f}"))
            if curve is not None:
                fig.add_trace(go.Scatter(x=curve.index, y=curve.values, name="Prévision", mode="lines",
                                         line=dict(color=SERIES[0], width=3, shape="spline", smoothing=0.5),
                                         hovertemplate="%{y:,.0f}"))
                fig.add_trace(go.Scatter(x=[hour], y=[curve[hour]], mode="markers", showlegend=False, hoverinfo="skip",
                                         marker=dict(size=15, color=LEVEL_COLORS[level_of(curve[hour], TH)],
                                                     line=dict(color="white", width=3))))
            fig.add_vline(x=hour, line=dict(color="#cbd5e1", width=1))
            fig.update_xaxes(title="Heure de la journée", dtick=2, range=[-0.5, 23.5])
            fig.update_yaxes(title="Véhicules par heure", range=[0, top])
            chart(fig, 360, right=80)

        if curve is not None:
            with card("c8"):
                section(f"Même jour à {hour:02d}:00 selon la météo", source)
                wdf = pd.DataFrame({"Météo": [WEATHER_FR.get(w, w) for w in WEATHERS], "Volume": pr[24:]})
                wdf["Niveau"] = wdf.Volume.apply(lambda x: LEVELS_EN[level_of(x, TH)])
                fig = px.bar(wdf.sort_values("Volume"), x="Volume", y="Météo", orientation="h", color="Niveau",
                             color_discrete_map=dict(zip(LEVELS_EN, LEVEL_COLORS)), text_auto=",.0f",
                             category_orders={"Niveau": LEVELS_EN},
                             labels={"Volume": "Véhicules par heure"})
                fig.update_traces(marker_line_width=0)
                fig.update_xaxes(title="Véhicules par heure"); fig.update_yaxes(title=None)
                chart(fig, 330, hover="closest")
                html("<div class='note'>Le modèle A n’utilise pas l’historique du trafic : il isole l’effet du calendrier "
                     "et de la météo. La météo pèse peu dans le modèle, ce qui constitue aussi un résultat.</div>")


# ==========================================================================
# Prévisions
# ==========================================================================
def page_prediction():
    hero("Régression Spark ML", "Prévisions : valeurs réelles et prévues",
         "Deux scénarios sont évalués sur l’année de test (oct. 2017 – sept. 2018). Le scénario A anticipe à partir du "
         "calendrier et de la météo ; le scénario B utilise aussi l’historique récent (h-1, h-24 et h-168).")
    need(pred, "src/02_prediction.py")
    tp = load_test_pred()
    names = {"traffic_volume": "Volume réel", "pred_B": "Scénario B", "pred_A": "Scénario A",
             "pred_profil": "Profil moyen"}
    colors = {"Scénario B": SERIES[1], "Scénario A": SERIES[0], "Profil moyen": SERIES[2]}
    if tp is None:
        empty("📈", "Aucune prévision de test", "Exécutez <code>python src/02_prediction.py</code> pour afficher la série.")
    else:
        dmin, dmax = tp.ts.min().date(), tp.ts.max().date()
        with card("c9"):
            f1, f2 = st.columns([1.2, 2])
            rng = f1.date_input("Période", value=(dmin, min(dmax, dmin + pd.Timedelta(days=13))),
                                min_value=dmin, max_value=dmax)
            show = f2.multiselect("Modèles affichés", list(colors), default=["Scénario B"])
        if isinstance(rng, tuple):
            start, end = (rng[0], rng[-1]) if rng else (dmin, dmax)
        else:
            start = end = rng
        sel = tp[(tp.ts.dt.date >= start) & (tp.ts.dt.date <= end)]
        if sel.empty:
            empty("📅", "Aucune donnée sur cette période", "Choisissez des dates comprises dans l’année de test.")
            return
        items = []
        for col, tint, ic in [("pred_B", SERIES[1], "🎯"), ("pred_A", SERIES[0], "🌦️"), ("pred_profil", SERIES[2], "📅")]:
            err = sel[col] - sel.traffic_volume
            items.append(dict(icon=ic, label=f"MAE · {names[col]}", value=f"{err.abs().mean():.0f}", unit="véh/h",
                              tint=tint, foot=f"RMSE {(err ** 2).mean() ** 0.5:.0f} sur cette période"))
        items.append(dict(icon="🗓️", label="Heures dans la période", value=fmt_int(len(sel)), tint=SERIES[6],
                          foot=f"{date_fr(start, year=False)} → {date_fr(end)}"))
        kpis(items)
        with card("c10"):
            section("Volume du trafic", "les lignes pointillées indiquent les seuils de congestion")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sel.ts, y=sel.traffic_volume, name="Volume réel", line=dict(color=ACTUAL, width=2.2),
                                     hovertemplate="%{y:,.0f}"))
            for col in ("pred_B", "pred_A", "pred_profil"):
                if names[col] in show:
                    fig.add_trace(go.Scatter(x=sel.ts, y=sel[col], name=names[col],
                                             line=dict(color=colors[names[col]], width=2.2), hovertemplate="%{y:,.0f}"))
            if TH:
                for t, n in zip(TH, ["P50", "P75", "P90 · congestion"]):
                    fig.add_hline(y=t, line=dict(color="#cbd5e1", width=1, dash="dot"), annotation_text=n,
                                  annotation_position="top left", annotation_font=dict(size=10, color=MUTED))
            fig.update_yaxes(title="Véhicules par heure")
            fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06))
            chart(fig, 460)
            with st.expander("Afficher le tableau"):
                table = sel[["ts", "traffic_volume", "pred_B", "pred_A", "pred_profil", "weather_main"]].rename(
                    columns={"ts": "Date et heure", "traffic_volume": "Volume réel", "pred_B": "Scénario B",
                             "pred_A": "Scénario A", "pred_profil": "Profil moyen", "weather_main": "Météo"})
                table["Météo"] = table["Météo"].map(lambda w: WEATHER_FR.get(w, w))
                st.dataframe(table, width="stretch", hide_index=True)

    left, right = st.columns(2)
    with left, card("c11"):
        section("Erreur selon l’heure", "erreur absolue moyenne sur l’année de test")
        mh = pd.DataFrame(pred["mae_par_heure"]).rename(columns={"mae_B": "Scénario B", "mae_A": "Scénario A",
                                                                 "mae_profil": "Profil moyen"})
        long = mh.melt("hour", var_name="Modèle", value_name="MAE")
        fig = px.line(long, x="hour", y="MAE", color="Modèle", markers=True, color_discrete_map=colors,
                      labels={"hour": "Heure", "MAE": "MAE (véh/h)"})
        fig.update_traces(line_width=2.2, marker_size=6)
        fig.update_xaxes(title="Heure de la journée", dtick=3); fig.update_yaxes(title="MAE (véh/h)")
        chart(fig, 360)
    with right, card("c12"):
        section("Importance des variables", "meilleur modèle à base d’arbres de chaque scénario")
        sc = st.segmented_control("Scénario", ["B", "A"], default="B", label_visibility="collapsed",
                                  format_func=lambda s: f"Scénario {s}") or "B"
        key = f"scenario_{sc}"
        imp = pd.Series(pred[key]["importance"]).rename(index=tr).sort_values().tail(10)
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", text_auto=".2f",
                     color_discrete_sequence=[colors[f"Scénario {sc}"]])
        fig.update_traces(marker_line_width=0)
        fig.update_xaxes(title="Importance"); fig.update_yaxes(title=None)
        chart(fig, 320, legend=False, hover="closest")

    with card("c13"):
        section("Tous les modèles sur l’année de test")
        rows = []
        for sc in ("scenario_A", "scenario_B"):
            for m, v in pred[sc]["final"].items():
                t = v["test"]
                rows.append({"Scénario": f"Scénario {sc[-1]}", "Modèle": MODEL_EN.get(m, m),
                             "RMSE": t["rmse"], "MAE": t["mae"],
                             "R²": t["r2"], "MAPE % (vol>500)": t.get("mape_pct_vol>500"),
                             "Entraînement (s)": v.get("duree_entrainement_s")})
        for k, t in pred["bases_naives"].items():
            rows.append({"Scénario": "Référence simple", "Modèle": tr(k), "RMSE": t["rmse"], "MAE": t["mae"], "R²": t["r2"],
                         "MAPE % (vol>500)": t.get("mape_pct_vol>500"), "Entraînement (s)": None})
        df = pd.DataFrame(rows).sort_values("RMSE").round(3)
        st.dataframe(df, width="stretch", hide_index=True, column_config={
            "R²": st.column_config.ProgressColumn("R²", min_value=0, max_value=1, format="%.3f"),
            "RMSE": st.column_config.NumberColumn("RMSE", format="%.0f"),
            "MAE": st.column_config.NumberColumn("MAE", format="%.0f")})


# ==========================================================================
# Congestion
# ==========================================================================
def page_congestion():
    hero("Classification et détection d’anomalies", "Niveaux de congestion et anomalies",
         "Quatre niveaux de congestion définis par les quantiles du volume, un modèle forêt aléatoire Spark ML pour "
         "les prévoir et un score z par rapport au profil habituel pour repérer les heures anormales.")
    need(cong, "src/03_congestion.py")
    q = cong["seuils_quantiles"]
    kpis([
        dict(icon="🟢", label="Fluide", value=f"< {q['P50']:,.0f}", unit="véh/h", tint=LEVEL_COLORS[0], foot="sous P50"),
        dict(icon="🟡", label="Modéré", value=f"{q['P50']:,.0f}–{q['P75']:,.0f}", tint=LEVEL_COLORS[1], foot="de P50 à P75"),
        dict(icon="🟠", label="Dense", value=f"{q['P75']:,.0f}–{q['P90']:,.0f}", tint=LEVEL_COLORS[2], foot="de P75 à P90"),
        dict(icon="🔴", label="Congestionné", value=f"≥ {q['P90']:,.0f}", unit="véh/h", tint=LEVEL_COLORS[3], foot="au-dessus de P90"),
    ])

    tp = load_test_pred()
    if tp is not None and TH:
        with card("c14"):
            section("Quand survient la congestion ?", "part de chaque niveau selon l’heure · année de test")
            d = tp.assign(level=tp.traffic_volume.apply(lambda v: LEVELS_EN[level_of(v, TH)]))
            share = (d.groupby(["hour", "level"]).size() / d.groupby("hour").size()).rename("share").reset_index()
            fig = px.bar(share, x="hour", y="share", color="level", category_orders={"level": LEVELS_EN},
                         color_discrete_map=dict(zip(LEVELS_EN, LEVEL_COLORS)))
            fig.update_traces(marker_line_width=1, marker_line_color="white", hovertemplate="%{y:.0%}")
            fig.update_yaxes(tickformat=".0%", title=None); fig.update_xaxes(title="Heure de la journée", dtick=1)
            chart(fig, 340)

    left, right = st.columns(2)
    opts = {"Classifieur forêt aléatoire": cong["classifieur_rf"]}
    labels = {"pred_B": "Régression B → seuils", "pred_A": "Régression A → seuils",
              "pred_profil": "Profil moyen → seuils"}
    for kk, v in cong.get("via_regression", {}).items():
        opts[labels.get(kk, kk)] = v
    with left, card("c15"):
        section("Matrice de confusion", "année de test, en heures")
        choice = st.selectbox("Modèle", list(opts), label_visibility="collapsed")
        m = opts[choice]
        cm = pd.DataFrame(m["matrice_confusion"], index=LEVELS_EN, columns=LEVELS_EN)
        fig = px.imshow(cm, text_auto=",d", color_continuous_scale=["#f5f9ff", "#9cc3f0", SERIES[0], "#0d3d73"],
                        labels=dict(x="Niveau prévu", y="Niveau réel", color="Heures"), aspect="auto")
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, 340, legend=False, hover="closest")
    with right, card("c16"):
        section("Rappel et précision par niveau", f"Exactitude {m['accuracy']:.1%} · F1 {m['f1']:.3f}")
        pr = pd.DataFrame({"Rappel": m["recall_par_niveau"], "Précision": m["precision_par_niveau"]})
        pr.index = [tr(i) for i in pr.index]
        long = pr.reset_index(names="Niveau").melt("Niveau", var_name="Indicateur", value_name="Valeur")
        fig = px.bar(long, x="Niveau", y="Valeur", color="Indicateur", barmode="group", text_auto=".0%",
                     color_discrete_map={"Rappel": SERIES[0], "Précision": SERIES[1]})
        fig.update_traces(marker_line_width=0)
        fig.update_yaxes(tickformat=".0%", range=[0, 1.08], title=None); fig.update_xaxes(title=None)
        chart(fig, 360, hover="closest")
        html(f"<div class='note'>Erreurs de plus d’un niveau : {m['erreurs_plus_d_un_niveau_pct']} % des heures.</div>")

    an = cong["anomalies"]
    section("Anomalies", f"|z| ≥ {an['seuil_z']} par rapport à la moyenne habituelle pour le même jour, la même heure et le statut férié")
    kp = [dict(icon="🔻" if "Chute" in k else "🔺", label=tr(k).split(" (")[0], value=fmt_int(v),
               tint=LEVEL_COLORS[3] if "Chute" in k else SERIES[6], foot="heures sur l’année de test")
          for k, v in an["comptes"].items()]
    snow = next((r["count"] for r in an["meteo_des_chutes"] if r["weather_main"] == "Snow"), None)
    total_drop = sum(r["count"] for r in an["meteo_des_chutes"])
    if snow and total_drop:
        kp.append(dict(icon="❄️", label="Chutes pendant la neige", value=f"{snow / total_drop:.0%}", tint=SERIES[0],
                       foot="parmi les chutes anormales (météos principales)"))
    kpis(kp)
    l2, r2 = st.columns([1, 2])
    with l2, card("c17"):
        section("Météo lors des chutes anormales")
        mw = pd.DataFrame(an["meteo_des_chutes"])
        mw["Météo"] = mw["weather_main"].map(lambda w: WEATHER_FR.get(w, w))
        fig = px.bar(mw, x="count", y="Météo", orientation="h", text_auto=True,
                     color_discrete_sequence=[LEVEL_COLORS[3]])
        fig.update_traces(marker_line_width=0)
        fig.update_yaxes(categoryorder="total ascending", title=None); fig.update_xaxes(title="Heures")
        chart(fig, 330, legend=False, hover="closest")
    with r2, card("c18"):
        section("Anomalies les plus marquées de l’année de test")
        top = pd.DataFrame(an["top_evenements"]).rename(columns={
            "ts": "Date et heure", "traffic_volume": "Volume", "habituel": "Habituel", "weather_main": "Météo",
            "holiday_name": "Jour férié", "anomalie": "Type"})
        top["Type"] = top["Type"].map(lambda s: tr(s).split(" (")[0])
        top["Météo"] = top["Météo"].map(lambda w: WEATHER_FR.get(w, w))
        for c in ("Volume", "Habituel", "z"):
            if c in top:
                top[c] = pd.to_numeric(top[c], errors="coerce")
        st.dataframe(top, width="stretch", hide_index=True, height=330, column_config={
            "Volume": st.column_config.NumberColumn(format="%d"), "Habituel": st.column_config.NumberColumn(format="%d"),
            "z": st.column_config.NumberColumn(format="%.2f")})


# ==========================================================================
# Traitement en continu Spark (lit stream/output pendant l’exécution de 05_streaming.py)
# ==========================================================================
def page_streaming():
    hero("Spark Structured Streaming", "Surveillance en direct",
         "Cette page lit les micro-lots produits par 05_streaming.py. "
         "Lancez le script dans un second terminal et laissez cette page ouverte.")
    with card("c19"):
        c1, c2, c3 = st.columns([1, 2, 2], vertical_alignment="bottom")
        auto = c1.toggle("Actualisation automatique", value=True)
        every = c2.select_slider("Actualiser toutes les", options=[2, 5, 10, 30], value=5, format_func=lambda s: f"{s} s",
                                 disabled=not auto)
        win_h = c3.select_slider("Fenêtre", options=[24, 48, 72, 168, 336, 720], value=72, key="stream_window",
                                 format_func=lambda h: f"{h} h" if h < 168 else f"{h // 24} jours")

    @st.fragment(run_every=every if auto else None)
    def live():
        res = read_spark_dir(SURV_DIR)
        if res is None or res.empty:
            empty("📡", "En attente du flux",
                  "Lancez <code>python src/05_streaming.py</code> dans un autre terminal : les relevés apparaîtront "
                  "ici automatiquement. Pour un rejeu sans Spark, ouvrez <b>Relecture en direct</b>.")
            if strm:
                st.write("")
                with card("c20"):
                    section("Dernière exécution Spark complète", "MAE par micro-lot")
                    lots = pd.DataFrame(strm["lots"])
                    fig = px.line(lots, x="batch", y="mae", markers=True, color_discrete_sequence=[SERIES[1]])
                    fig.update_yaxes(title="véh/h"); fig.update_xaxes(title="Micro-lot")
                    chart(fig, 300, legend=False)
            return
        res["ts"] = pd.to_datetime(res["ts"])
        res = res.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
        last = res.iloc[-1]
        lvl = int(last["level"]) if pd.notna(last["level"]) else 0
        plvl = int(last["pred_level"]) if pd.notna(last["pred_level"]) else lvl
        status_card(LEVEL_COLORS[lvl],
                    f"<span class='live'></span> DERNIER RELEVÉ · {date_fr(last['ts'], weekday=True)} · "
                    f"{last['ts']:%H:00}",
                    f"{last['traffic_volume']:,.0f} <span style='font-size:1rem;color:{MUTED};font-weight:500'>véh/h</span>"
                    f" &nbsp;{level_pill(lvl)}",
                    f"Prévision <b>{last['pred_volume']:,.0f}</b> véh/h (modèle {last['modele']}) {level_pill(plvl)}")
        st.write("")
        kpis([
            dict(icon="📡", label="Relevés", value=fmt_int(len(res)), tint=SERIES[0],
                 foot=f"{res['batch_id'].nunique()} micro-lots"),
            dict(icon="📏", label="MAE jusqu’ici", value=f"{res.abs_err.mean():.0f}", unit="véh/h", tint=SERIES[1]),
            dict(icon="✅", label="Exactitude des niveaux", value=f"{(res.level == res.pred_level).mean():.1%}", tint=SERIES[5]),
            dict(icon="🚨", label="Alertes", value=fmt_int(res.alerte.notna().sum()), tint=LEVEL_COLORS[3]),
        ])
        view = res[res.ts > res.ts.max() - pd.Timedelta(hours=win_h)]
        with card("c21"):
            section("Flux de trafic", f"{win_h} dernières heures du flux")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=view.ts, y=view.traffic_volume, name="Volume réel", line=dict(color=ACTUAL, width=2.2),
                                     hovertemplate="%{y:,.0f}"))
            fig.add_trace(go.Scatter(x=view.ts, y=view.pred_volume, name="Volume prévu", line=dict(color=SERIES[1], width=2.2),
                                     hovertemplate="%{y:,.0f}"))
            al = view[view.alerte.notna()]
            for code, sym in [("CONGESTION", "circle"), ("CHUTE_ANORMALE", "triangle-down"), ("PIC_ANORMAL", "triangle-up")]:
                sub = al[al.alerte == code]
                if len(sub):
                    fig.add_trace(go.Scatter(x=sub.ts, y=sub.traffic_volume, mode="markers", name=tr(code),
                                             marker=dict(symbol=sym, size=10,
                                                         color=LEVEL_COLORS[3] if code != "PIC_ANORMAL" else SERIES[6],
                                                         line=dict(color="white", width=2)), hovertemplate="%{y:,.0f}"))
            if TH:
                fig.add_hline(y=TH[2], line=dict(color=LEVEL_COLORS[3], width=1, dash="dot"),
                              annotation_text="Seuil de congestion", annotation_position="top left",
                              annotation_font=dict(size=10, color=MUTED))
            fig.update_yaxes(title="Véhicules par heure")
            chart(fig, 380)
        left, right = st.columns(2)
        with left, card("c22"):
            section("Niveau de congestion")
            lv = view.assign(Level=view.level.fillna(0).astype(int).map(lambda i: LEVELS_EN[i]))
            fig = px.scatter(lv, x="ts", y="Level", color="Level", category_orders={"Level": LEVELS_EN[::-1]},
                             color_discrete_map=dict(zip(LEVELS_EN, LEVEL_COLORS)))
            fig.update_traces(marker=dict(size=9, symbol="square", line=dict(color="white", width=1)))
            fig.update_yaxes(title=None); fig.update_xaxes(title=None)
            chart(fig, 280, legend=False, hover="closest")
        with right, card("c23"):
            section("Fenêtres glissantes", "fenêtres de 3 h, actualisées chaque heure · filigrane de 6 h")
            win = read_spark_dir(WIN_DIR)
            if win is not None and not win.empty:
                win["debut"] = pd.to_datetime(win["debut"])
                win = win.sort_values("debut").drop_duplicates("debut", keep="last")
                win = win[win.debut > win.debut.max() - pd.Timedelta(hours=win_h)]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=win.debut, y=win.volume_max_3h, name="Maximum sur 3 h",
                                         line=dict(color=SERIES[0], width=1.5, dash="dot")))
                fig.add_trace(go.Scatter(x=win.debut, y=win.volume_moyen_3h, name="Moyenne sur 3 h", fill="tozeroy",
                                         fillcolor=SERIES[0] + "1a", line=dict(color=SERIES[0], width=2.2)))
                fig.update_yaxes(title="Véhicules par heure")
                chart(fig, 280)
            else:
                html("<div class='note' style='padding:30px 0'>Les fenêtres seront écrites une fois le filigrane atteint.</div>")
        alerts = res[res.alerte.notna()].sort_values("ts", ascending=False).head(30)
        if not alerts.empty:
            with card("c24"):
                section("Dernières alertes")
                t = alerts[["ts", "alerte", "traffic_volume", "pred_volume", "z", "weather_main"]].copy()
                t["alerte"] = t["alerte"].map(tr)
                t = t.rename(columns={"ts": "Date et heure", "alerte": "Alerte", "traffic_volume": "Volume",
                                      "pred_volume": "Volume prévu", "weather_main": "Météo"})
                t["Météo"] = t["Météo"].map(lambda w: WEATHER_FR.get(w, w))
                st.dataframe(t, width="stretch", hide_index=True)

    live()


# ==========================================================================
# Assistant : agent conversationnel hors ligne, sans IA externe
# ==========================================================================

WEEKDAYS = [
    ("lundi", "monday", "mon"), ("mardi", "tuesday", "tue"), ("mercredi", "wednesday", "wed"),
    ("jeudi", "thursday", "thu"), ("vendredi", "friday", "fri"), ("samedi", "saturday", "sat"),
    ("dimanche", "sunday", "sun"),
]
MONTHS = {
    "jan": 1, "january": 1, "janvier": 1, "feb": 2, "february": 2, "février": 2, "fevrier": 2,
    "mar": 3, "march": 3, "mars": 3, "apr": 4, "april": 4, "avril": 4, "may": 5, "mai": 5,
    "jun": 6, "june": 6, "juin": 6, "jul": 7, "july": 7, "juillet": 7, "aug": 8, "august": 8,
    "août": 8, "aout": 8, "sep": 9, "september": 9, "septembre": 9, "oct": 10, "october": 10,
    "octobre": 10, "nov": 11, "november": 11, "novembre": 11, "dec": 12, "december": 12,
    "décembre": 12, "decembre": 12,
}
MONTH_PATTERN = "|".join(sorted(MONTHS, key=len, reverse=True))
WEATHER_WORDS = [
    (r"orage|tempête|tempete|thunder|storm", "Thunderstorm", 18, 2.0, 0.0),
    (r"neige|snow|blizzard", "Snow", -6, 0.0, 0.1),
    (r"bruine|drizzl", "Drizzle", 8, 0.3, 0.0), (r"pluie|rain", "Rain", 10, 1.5, 0.0),
    (r"\bbrouillard|fog", "Fog", 5, 0.0, 0.0), (r"\bbrume|mist", "Mist", 5, 0.0, 0.0),
    (r"\bvoile|haze", "Haze", 15, 0.0, 0.0), (r"fumée|fumee|smoke", "Smoke", 15, 0.0, 0.0),
    (r"ensoleill|soleil|dégagé|degage|beau temps|sunny|\bclear|\bsun\b|nice weather|good weather",
     "Clear", 18, 0.0, 0.0),
    (r"nuage|couvert|gris|cloud|overcast|grey|gray", "Clouds", 8, 0.0, 0.0),
]
SUGGESTIONS = [
    "Quel trafic demain à 8 h s’il pleut ?",
    "Y aura-t-il de la congestion vendredi à 17 h ?",
    "Prévision pour lundi prochain avec de la neige",
    "Quel est le meilleur modèle ?",
    "Quels sont les niveaux de congestion ?",
    "Quelle est l’heure la plus chargée ?",
    "La météo a-t-elle un effet ?",
    "Combien d’anomalies ont été détectées ?",
    "Comment fonctionne le traitement en continu ?",
    "Explique-moi le projet",
]


def _parse_when(text):
    """Extrait la date, l’heure et la température d’une question."""
    t = text.lower()
    today = _date.today()
    day = None
    m = re.search(r"\b(20\d\d)-(\d{1,2})-(\d{1,2})\b", t) or None
    if m:
        day = _date(int(m.group(1)), int(m.group(2)), int(m.group(3))); t = t.replace(m.group(0), " ")
    if day is None:
        m = re.search(r"\b(\d{1,2})/(\d{1,2})/(20\d\d)\b", t)
        if m:
            day = _date(int(m.group(3)), int(m.group(2)), int(m.group(1))); t = t.replace(m.group(0), " ")
    if day is None:
        m = (re.search(rf"\b(\d{{1,2}})(?:er|e|st|nd|rd|th)?\s+({MONTH_PATTERN})\.?(?:\s+(20\d\d))?", t)
             or re.search(rf"\b({MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:er|e|st|nd|rd|th)?(?:,?\s+(20\d\d))?", t))
        if m:
            g = m.groups()
            d_, mo = (int(g[0]), MONTHS[g[1]]) if g[0].isdigit() else (int(g[1]), MONTHS[g[0]])
            y = int(g[2]) if g[2] else today.year
            try:
                day = _date(y, mo, d_)
                if not g[2] and day < today:
                    day = _date(y + 1, mo, d_)
            except ValueError:
                day = None
            t = t.replace(m.group(0), " ")
    if day is None:
        if "après-demain" in t or "apres-demain" in t or "day after tomorrow" in t:
            day = today + _td(days=2)
        elif "demain" in t or "tomorrow" in t:
            day = today + _td(days=1)
        elif "aujourd'hui" in t or "aujourd’hui" in t or "ce soir" in t or "today" in t or "tonight" in t or "now" in t.split():
            day = today
        else:
            for i, aliases in enumerate(WEEKDAYS):
                if re.search(r"\b(?:" + "|".join(map(re.escape, aliases)) + r")s?\b", t):
                    ahead = (i - today.weekday()) % 7
                    if ahead == 0 or any(f"next {w}" in t or f"prochain {w}" in t or f"prochaine {w}" in t
                                         for w in aliases):
                        ahead = ahead or 7
                    day = today + _td(days=ahead)
                    break
    # La température est retirée avant l’extraction de l’heure.
    temp = None
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:°\s*c?|degrés?|degrees?|deg\b|celsius)", t)
    if m:
        temp = float(m.group(1)); t = t.replace(m.group(0), " ")
    hour = None
    m = re.search(r"\b(\d{1,2})(?::(\d{2})|h(\d{2})?)?\s*(am|pm)\b", t)
    if m:
        h = int(m.group(1)) % 12 + (12 if m.group(4) == "pm" else 0)
        hour = h if 0 <= h <= 23 else None
    if hour is None:
        m = re.search(r"\b(\d{1,2})\s*(?:[:h]\s*(?:\d{2})?|heures?|hours?)\b", t) or re.search(
            r"\b(?:at|around|for|à|vers)\s+(\d{1,2})\b(?!\s*(?:days?|hours?|jours?|heures?|%))", t)
        if m and 0 <= int(m.group(1)) <= 23:
            hour = int(m.group(1))
    if hour is None:
        for pat, h in [(r"\bmidi\b|noon|midday|déjeuner|lunch", 12), (r"minuit|midnight", 0),
                       (r"pointe du matin|heure de pointe|morning (rush|peak)|rush hour|peak hour", 8),
                       (r"pointe du soir|après le travail|after work", 17), (r"\bsoirée|evening", 19),
                       (r"\bnuit|night", 23), (r"après-midi|afternoon", 15), (r"\bmatin|morning", 8)]:
            if re.search(pat, t):
                hour = h; break
    return day, hour, temp


def _parse_weather(text):
    t = text.lower()
    for pat, w, temp, rain, snow in WEATHER_WORDS:
        if re.search(pat, t):
            return w, temp, rain, snow, True
    return "Clouds", 8, 0.0, 0.0, False


def _forecast_answer(text):
    day, hour, temp = _parse_when(text)
    weather, t_def, rain, snow, w_said = _parse_weather(text)
    holiday = bool(re.search(r"jour férié|férié|noël|nouvel an|holiday|christmas|new year|thanksgiving|"
                             r"independence day|labor day", text.lower()))
    day = day or (_date.today() + _td(days=1))
    temp = t_def if temp is None else temp
    clouds = 0 if weather == "Clear" else 90 if weather != "Clouds" else 75
    prof = load_profile()
    usual = None
    if prof is not None:
        p = prof[(prof.dayofweek == spark_dayofweek(day)) & (prof.is_holiday == int(holiday))].set_index("hour").sort_index()
        usual = p if len(p) else None
    cond = f"{WEATHER_FR.get(weather, weather).lower()}, {temp:.0f} °C" + (", jour férié" if holiday else "")
    ds = f"{pd.Timestamp(day):%Y-%m-%d}"
    rows = tuple((f"{ds} {h:02d}:00:00", weather, float(temp), rain, snow, clouds, int(holiday)) for h in range(24))
    vals, source, err = forecast(rows)
    if vals is None or not TH:
        return ("Je ne peux pas établir de prévision pour le moment : ni le modèle Spark A ni le profil habituel "
                "ne sont disponibles (exécutez `src/02_prediction.py` et `src/03_congestion.py`)."
                + (f"\n\nCause : `{err[0]}`" if err else ""), None)
    curve = pd.Series(vals, index=range(24))
    lv = curve.apply(lambda x: level_of(x, TH))
    peak_h = int(curve.idxmax())
    cong_h = [h for h in range(24) if lv[h] == 3]
    when = f"**{date_fr(day, weekday=True)}**"
    if hour is not None:
        v, l_ = curve[hour], int(lv[hour])
        u = usual.mu.get(hour) if usual is not None else None
        msg = (f"{when} à **{hour:02d}:00** ({cond}) : environ **{v:,.0f} véhicules/heure**, "
               f"niveau {LEVEL_ICONS[l_]} **{LEVELS_EN[l_]}**.")
        if u is not None:
            msg += f" Cela représente {v - u:+,.0f} véh/h par rapport au volume habituel de {JOURS_FR[pd.Timestamp(day).weekday()]} à cette heure ({u:,.0f})."
        if l_ == 3:
            msg += " Une congestion est probable : partir une ou deux heures plus tôt ou plus tard peut éviter la pointe."
    else:
        msg = (f"{when} ({cond}) : l’heure la plus chargée est **{peak_h:02d}:00**, avec environ "
               f"**{curve.max():,.0f} véh/h**. "
               + (f"Heures de congestion : {', '.join(f'{h:02d}:00' for h in cong_h)}." if cong_h
                  else "Aucune heure de congestion n’est prévue."))
        msg += " Précisez une heure (par exemple *à 8 h*) pour obtenir une réponse détaillée."
    if not w_said:
        msg += "\n\n_Aucune météo indiquée : une journée nuageuse a été supposée. Vous pouvez préciser *pluie*, *neige* ou *soleil*._"
    msg += f"\n\n<small>Source : {source}.</small>"
    if err:
        msg += f"\n\n<small>⚠️ Spark n’a pas pu être utilisé : <code>{err[0]}</code></small>"
    fig = go.Figure()
    for i, (lo, hi) in enumerate(zip([0] + TH, TH + [7600])):
        fig.add_hrect(y0=lo, y1=hi, fillcolor=LEVEL_COLORS[i], opacity=0.07, line_width=0)
    if usual is not None:
        fig.add_trace(go.Scatter(x=usual.index, y=usual.mu, name="Profil habituel", line=dict(color=MUTED, width=1.5, dash="dot"),
                                 hovertemplate="%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=curve.index, y=curve.values, name="Prévision", line=dict(color=SERIES[0], width=2.5),
                             hovertemplate="%{y:,.0f}"))
    if hour is not None:
        fig.add_trace(go.Scatter(x=[hour], y=[curve[hour]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=13, color=LEVEL_COLORS[int(lv[hour])], line=dict(color="white", width=2))))
    fig.update_xaxes(title="Heure de la journée", dtick=3, range=[-0.5, 23.5])
    fig.update_yaxes(title="Véhicules par heure", range=[0, 7600])
    return msg, fig


def _best_model_answer():
    if not pred:
        return "Les résultats de prévision manquent (exécutez `src/02_prediction.py`).", None
    bB, bA = pred["scenario_B"]["meilleur"], pred["scenario_A"]["meilleur"]
    tB, tA = pred["scenario_B"]["final"][bB]["test"], pred["scenario_A"]["final"][bA]["test"]
    nv = min(pred["bases_naives"].items(), key=lambda kv: kv[1]["rmse"])
    msg = (f"Le meilleur modèle est **{MODEL_EN.get(bB, bB)} du scénario B** (avec l’historique du trafic) : "
           f"RMSE **{tB['rmse']:.0f} véh/h**, MAE {tB['mae']:.0f}, R² **{tB['r2']:.3f}** sur l’année de test. "
           f"La RMSE est **{1 - tB['rmse'] / nv[1]['rmse']:.0%} plus faible** que celle de la meilleure référence "
           f"simple ({tr(nv[0]).lower()}, RMSE {nv[1]['rmse']:.0f}).\n\n"
           f"Sans historique (scénario A, calendrier et météo uniquement), le meilleur modèle est "
           f"{MODEL_EN.get(bA, bA)} : RMSE {tA['rmse']:.0f}, R² {tA['r2']:.3f}.")
    rows = [{"Modèle": f"{s[-1]} · {MODEL_EN.get(m, m)}", "RMSE": v["test"]["rmse"]}
            for s in ("scenario_A", "scenario_B") for m, v in pred[s]["final"].items()]
    rows += [{"Modèle": tr(k), "RMSE": v["rmse"]} for k, v in pred["bases_naives"].items()]
    df = pd.DataFrame(rows).sort_values("RMSE")
    fig = px.bar(df, x="RMSE", y="Modèle", orientation="h", text_auto=".0f",
                 color=df.Modèle.str.startswith("B").map({True: "Scénario B", False: "Autres"}),
                 color_discrete_map={"Scénario B": SERIES[1], "Autres": "#cbd5e1"})
    fig.update_yaxes(categoryorder="total descending", title=None); fig.update_xaxes(title="RMSE (véh/h)")
    return msg, fig


def _scenarios_answer():
    if not pred:
        return "Les résultats de prévision manquent (exécutez `src/02_prediction.py`).", None
    bB, bA = pred["scenario_B"]["meilleur"], pred["scenario_A"]["meilleur"]
    return (f"Deux scénarios ont été entraînés avec Spark ML (régression linéaire, forêt aléatoire et arbres à gradient renforcé) :\n\n"
            f"- **Scénario A** : calendrier et météo uniquement, pour planifier à l’avance. Meilleur modèle : {MODEL_EN.get(bA, bA)}, "
            f"R² {pred['scenario_A']['final'][bA]['test']['r2']:.3f}.\n"
            f"- **Scénario B** : ajoute le trafic récent (volumes à h-1, h-24 et h-168, moyenne sur 3 h), "
            f"pour une utilisation en temps réel. Meilleur modèle : {MODEL_EN.get(bB, bB)}, "
            f"R² {pred['scenario_B']['final'][bB]['test']['r2']:.3f}.\n\n"
            "L’entraînement porte sur oct. 2012 à sept. 2017 et le test sur la dernière année, dans l’ordre chronologique : "
            "le modèle ne voit donc jamais le futur."), None


def _levels_answer():
    if not cong:
        return "Les résultats de congestion manquent (exécutez `src/03_congestion.py`).", None
    q = cong["seuils_quantiles"]
    rf = cong["classifieur_rf"]
    return (f"Quatre niveaux sont définis à partir des quantiles du volume d’apprentissage :\n\n"
            f"- {LEVEL_ICONS[0]} **Fluide** : moins de {q['P50']:,.0f} véh/h (P50)\n"
            f"- {LEVEL_ICONS[1]} **Modéré** : de {q['P50']:,.0f} à {q['P75']:,.0f} véh/h (P50 à P75)\n"
            f"- {LEVEL_ICONS[2]} **Dense** : de {q['P75']:,.0f} à {q['P90']:,.0f} véh/h (P75 à P90)\n"
            f"- {LEVEL_ICONS[3]} **Congestionné** : plus de {q['P90']:,.0f} véh/h (10 % des heures les plus chargées)\n\n"
            f"Une forêt aléatoire Spark ML prédit le niveau avec une **exactitude de {rf['accuracy']:.1%}** sur l’année de test ; "
            f"seulement {rf['erreurs_plus_d_un_niveau_pct']} % des heures sont décalées de plus d’un niveau. "
            f"KMeans (k=4) a aussi été testé et concorde avec les niveaux par quantiles pour "
            f"{cong['kmeans']['concordance_avec_quantiles']:.0%} des heures. Les quantiles sont conservés car ils sont plus faciles à expliquer."), None


def _classifier_answer():
    if not cong:
        return "Les résultats de congestion manquent (exécutez `src/03_congestion.py`).", None
    rf = cong["classifieur_rf"]
    rec = ", ".join(f"{tr(k)} {v:.0%}" for k, v in rf["recall_par_niveau"].items())
    msg = (f"Le classifieur forêt aléatoire atteint une **exactitude de {rf['accuracy']:.1%}** (F1 {rf['f1']:.3f}). "
           f"Rappel par niveau : {rec}. La plupart des erreurs concernent deux niveaux voisins (modéré et dense), "
           f"ce qui est attendu près d’un seuil.")
    cm = pd.DataFrame(rf["matrice_confusion"], index=LEVELS_EN, columns=LEVELS_EN)
    fig = px.imshow(cm, text_auto=",d", color_continuous_scale=["#f5f9ff", "#9cc3f0", SERIES[0], "#0d3d73"],
                    labels=dict(x="Niveau prévu", y="Niveau réel"), aspect="auto")
    fig.update_layout(coloraxis_showscale=False)
    return msg, fig


def _anomalies_answer():
    if not cong:
        return "Les résultats de congestion manquent (exécutez `src/03_congestion.py`).", None
    an = cong["anomalies"]
    counts = " ; ".join(f"**{tr(k).split(' (')[0]} : {v}**" for k, v in an["comptes"].items())
    weather = ", ".join(f"{WEATHER_FR.get(r['weather_main'], r['weather_main'])} : {r['count']}"
                        for r in an["meteo_des_chutes"][:3])
    top = an["top_evenements"][0] if an["top_evenements"] else None
    msg = (f"Une heure est considérée comme anormale lorsque son volume s’écarte de plus de {an['seuil_z']} écarts-types "
           f"du volume habituel pour le même jour, la même heure et le même statut férié (score z). "
           f"Alertes détectées sur l’année de test : {counts}.\n\n"
           f"Météo lors des chutes anormales : {weather}. La neige en explique la majorité.")
    if top:
        msg += (f"\n\nLa plus marquée : **{top['ts']}**, {float(top['traffic_volume']):,.0f} véh/h au lieu de "
                f"{float(top['habituel']):,.0f} (z = {top['z']}, {WEATHER_FR.get(top['weather_main'], top['weather_main'])}).")
    return msg, None


def _busiest_answer():
    prof = pd.DataFrame(eda["profil_horaire"]) if eda and eda.get("profil_horaire") else None
    if prof is None:
        return "Les statistiques exploratoires manquent (exécutez `src/01_eda_preparation.py`).", None
    parts = []
    for day, g in prof.groupby("type_jour", sort=False):
        g = g.set_index("hour")
        am, pm = g.m.loc[0:11].idxmax(), g.m.loc[12:23].idxmax()
        parts.append(f"- **{tr(day)}** : pointes à **{am:02d}:00** ({g.m[am]:,.0f} véh/h) et **{pm:02d}:00** "
                     f"({g.m[pm]:,.0f} véh/h) ; heure la plus calme à {g.m.idxmin():02d}:00 ({g.m.min():,.0f} véh/h).")
    msg = "Volume moyen du trafic par heure :\n\n" + "\n".join(parts)
    if TH:
        msg += f"\n\nEn semaine, les heures de pointe dépassent régulièrement le seuil de congestion ({TH[2]:,.0f} véh/h)."
    fig = go.Figure()
    for i, (day, g) in enumerate(prof.groupby("type_jour", sort=False)):
        fig.add_trace(go.Scatter(x=g.hour, y=g.m, name=tr(day), line=dict(color=SERIES[i], width=2.5),
                                 hovertemplate="%{y:,.0f}"))
    if TH:
        fig.add_hline(y=TH[2], line=dict(color=LEVEL_COLORS[3], width=1, dash="dot"))
    fig.update_xaxes(title="Heure de la journée", dtick=3); fig.update_yaxes(title="Véhicules par heure")
    return msg, fig


def _weather_answer():
    msg = ""
    if eda and eda.get("volume_par_meteo_jours_ouvres"):
        w = pd.DataFrame(eda["volume_par_meteo_jours_ouvres"]).sort_values("m")
        lo, hi = w.iloc[0], w.iloc[-1]
        msg += (f"En semaine, le volume moyen va de **{lo.m:,.0f} véh/h** "
                f"({WEATHER_FR.get(lo.weather_main, lo.weather_main)}) à **{hi.m:,.0f} véh/h** "
                f"({WEATHER_FR.get(hi.weather_main, hi.weather_main)}). ")
        c = eda.get("correlation_avec_volume", {})
        if c:
            msg += (f"Les corrélations avec le volume sont faibles : température {c.get('temp_c', 0):+.2f}, "
                    f"pluie {c.get('rain_1h', 0):+.2f}, neige {c.get('snow_1h', 0):+.2f}, "
                    f"contre {c.get('hour_cos', 0):+.2f} pour l’heure de la journée. ")
    if pred:
        wA = pred["scenario_A"]["importance"]
        wsum = sum(v for k, v in wA.items() if k in ("weather_main (toutes catégories)", "temp_c", "rain_1h", "snow_1h",
                                                      "clouds_all"))
        msg += (f"\n\nDans le modèle A, toutes les variables météorologiques réunies ne représentent que "
                f"**{wsum:.0%}** de l’importance ; le calendrier (heure, jour, jour férié) explique l’essentiel. ")
    if cong:
        msg += "La météo intervient surtout dans les **anomalies** : la plupart des chutes anormales surviennent sous la neige."
    return (msg or "Les statistiques manquent (exécutez d’abord les scripts Spark)."), None


def _data_answer():
    if not eda:
        return "Les statistiques exploratoires manquent (exécutez `src/01_eda_preparation.py`).", None
    return (f"Jeu de données : **UCI 492, Metro Interstate Traffic Volume**, trafic horaire vers l’ouest sur l’I-94 "
            f"(Minneapolis–Saint Paul), du {eda['periode'][0][:10]} au {eda['periode'][1][:10]}.\n\n"
            f"- {eda['n_lignes_brutes']:,} relevés bruts, {eda['n_doublons_horodatage']:,} horodatages en double "
            f"(météo différente) → **{eda['n_lignes_nettoyees']:,} relevés horaires nettoyés**\n"
            f"- {eda['temp_0K']} températures à 0 K et {eda['rain_sup_100mm']} valeur(s) de pluie impossible(s) corrigée(s)\n"
            f"- couverture de {eda['taux_couverture']:.0%} des heures (plus grande lacune : environ 10 mois en 2014–2015)\n"
            f"- jours fériés étendus à la journée entière ({eda['n_jours_feries']} jours fériés)"), None


def _streaming_answer():
    msg = ("Traitement en temps réel avec **Spark Structured Streaming** :\n\n"
           "1. un simulateur (`04_stream_simulator.py`) dépose un fichier CSV par jour de test dans `stream/input` ;\n"
           "2. `05_streaming.py` lit les fichiers en continu ; pour chaque micro-lot (**foreachBatch**), il calcule les "
           "variables de retard à partir d’un historique glissant, prévoit avec le modèle B (modèle A si l’historique "
           "est trop court), classe le niveau et déclenche les alertes (congestion, chute ou pic anormal) ;\n"
           "3. une seconde requête calcule des **fenêtres glissantes de 3 heures** avec un **filigrane de 6 heures**.")
    if strm:
        msg += (f"\n\nDernière exécution : {strm['n_releves']} relevés en {strm['n_lots']} micro-lots, MAE "
                f"**{strm['mae_globale']:.0f} véh/h**, exactitude des niveaux **{strm['exactitude_niveaux']:.1%}**, "
                f"latence moyenne de {strm['latence_moyenne_lot_s']:.1f} s par lot.")
    msg += "\n\nDans ce tableau de bord, **Relecture en direct** montre la simulation sans Spark et **Flux Spark** lit les résultats réels."
    return msg, None


def _features_answer():
    if not pred:
        return "Les résultats de prévision manquent (exécutez `src/02_prediction.py`).", None
    out = []
    for sc in ("B", "A"):
        imp = list(pred[f"scenario_{sc}"]["importance"].items())[:4]
        out.append(f"- **Scénario {sc}** : " + ", ".join(f"{tr(k)} ({v:.2f})" for k, v in imp))
    return ("Variables les plus importantes (modèles à base d’arbres) :\n\n" + "\n".join(out) +
            "\n\nAvec l’historique, les volumes observés une heure et une semaine auparavant dominent. Sans historique, "
            "l’heure de la journée (sinus/cosinus, donc 23 h et 0 h sont proches) joue le rôle principal."), None


def _project_answer():
    return ("**Objectif** : prévoir le trafic horaire sur l’I-94 et détecter la congestion avec Apache Spark.\n\n"
            "1. **Préparation** (`01`) : nettoyage, calendrier, météo et retards, enregistrés au format Parquet.\n"
            "2. **Prévision** (`02`) : régressions Spark ML selon deux scénarios, comparées à des références simples.\n"
            "3. **Congestion** (`03`) : quatre niveaux par quantiles, classifieur forêt aléatoire et anomalies par score z.\n"
            "4. **Traitement en continu** (`04`, `05`) : rejeu de l’année de test et surveillance avec Structured Streaming.\n\n"
            "Posez-moi une question sur une étape ou demandez une prévision, par exemple *trafic vendredi à 17 h avec de la neige*."), None


def _spark_answer():
    return ("Pourquoi Spark ? Le même code fonctionne sur un ordinateur (`local[*]`) ou sur un cluster. Les données "
            "sont traitées en parallèle avec les DataFrames ; **Spark ML** fournit des pipelines (indexation, encodage "
            "one-hot, assemblage et modèles) qui peuvent être sauvegardés puis rechargés ; **Structured Streaming** "
            "réutilise ces modèles sur les nouvelles données. Le projet utilise PySpark 4, Spark ML, Parquet, "
            "foreachBatch et des agrégations par fenêtres avec filigrane."), None


def _help_answer():
    return ("Je réponds hors ligne à partir des résultats réels du projet et du modèle Spark. Vous pouvez demander :\n\n"
            "- **Prévisions** : *trafic demain à 8 h s’il pleut*, *vendredi à 17 h avec de la neige*, *14 mars à midi, soleil, 20 degrés*\n"
            "- **Modèles** : *quel est le meilleur modèle ?*, *quel est le R² ?*, *scénario A ou B ?*, *variables importantes*\n"
            "- **Congestion** : *niveaux de congestion*, *exactitude du classifieur*, *anomalies*\n"
            "- **Trafic** : *heure la plus chargée*, *la météo a-t-elle un effet ?*\n"
            "- **Projet** : *explique le projet*, *quelles sont les données ?*, *comment fonctionne le flux ?*, *pourquoi Spark ?*"), None


INTENTS = [  # Intentions reconnues dans les questions.
    ("clf", r"classif|confusion|précision|precision|rappel|recall|f1", _classifier_answer),
    ("best", r"meilleur|quel modèle|rmse|\br2\b|r²|exactitude|performance|erreur|mae\b|compar|référence|best|which model|accuracy", _best_model_answer),
    ("scen", r"scénario|scenario|\bretards?\b|différence|a ou b|a vs b", _scenarios_answer),
    ("levels", r"niveau|seuil|quantile|congestion|kmeans|catégor", _levels_answer),
    ("anom", r"anomal|incident|inhabituel|valeur aberrante|score z|chute|pic", _anomalies_answer),
    ("busy", r"chargée|chargé|pointe|heure|calme|profil horaire|busiest|rush", _busiest_answer),
    ("weather", r"météo|pluie|neige|température|froid|climat|weather|rain|snow", _weather_answer),
    ("data", r"données|jeu de données|lignes|relevés|nettoy|doublon|manquant|uci|dataset", _data_answer),
    ("stream", r"flux|continu|temps réel|micro-lot|filigrane|fenêtre|stream|watermark|live", _streaming_answer),
    ("feat", r"variable|importance|entrée|feature|input", _features_answer),
    ("spark", r"pourquoi spark|spark ml|pyspark|\bspark\b|cluster|technolog|outil", _spark_answer),
    ("project", r"projet|explique|résumé|objectif|but|qu’est-ce|c’est quoi|présentation", _project_answer),
    ("help", r"^\s*(bonjour|salut|aide|que peux-tu)|\baide\b", _help_answer),
]
FORECAST_WORDS = (r"prévoi|prévision|trafic (sur|à|pour|demain|aujourd’hui|aujourd'hui|vendredi|lundi)|"
                  r"y aura-t-il|va-t-il|embouteillage|congestion (demain|aujourd’hui|aujourd'hui)|"
                  r"predict|forecast|traffic (on|at|for|tomorrow)|congested")


def answer(question):
    q = question.lower().strip()
    day, hour, _ = _parse_when(q)
    _, _, _, _, w_said = _parse_weather(q)
    has_time = day is not None or hour is not None
    if re.search(FORECAST_WORDS, q) or (
        has_time and (w_said or re.search(r"trafic|circulation|volume|route|i-94|traffic|congest|busy|road", q))
    ):
        return _forecast_answer(question)
    scores = []
    for name, pat, fn in INTENTS:
        n = len(re.findall(pat, q))
        if n:
            scores.append((n, -INTENTS.index((name, pat, fn)), fn))
    best = max(scores)[2] if scores else None
    if has_time and best in (None, _project_answer, _help_answer, _levels_answer, _weather_answer):
        return _forecast_answer(question)  # Une date ou une heure indique ici une demande de prévision.
    if best:
        return best()
    msg, _ = _help_answer()
    return "Je n’ai pas bien compris. " + msg, None


def page_assistant():
    hero("Assistant hors ligne", "Posez vos questions sur le trafic",
         "Un agent conversationnel qui répond en français à partir des vrais résultats du projet et du modèle Spark, "
         "y compris pour les prévisions. Aucune IA externe ni connexion Internet n’est nécessaire.")
    ss = st.session_state
    if "chat" not in ss:
        ss.chat = [{"role": "assistant", "content": "Bonjour ! Je connais les résultats du projet et peux prévoir le trafic "
                    "sur l’I-94. Choisissez une suggestion à droite ou posez une question, par exemple "
                    "*quel trafic demain à 8 h s’il pleut ?*", "fig": None}]
    left, right = st.columns([2.3, 1])
    with right, card("assist_side"):
        section("Exemples de questions")
        for i, s in enumerate(SUGGESTIONS):
            if st.button(s, key=f"sugg_{i}", width="stretch"):
                ss.pending_q = s
        st.write("")
        if st.button("🗑  Effacer la conversation", width="stretch"):
            ss.pop("chat", None)
            st.rerun()
    typed = st.chat_input("Question sur le trafic, les modèles ou la congestion… (ex. vendredi à 17 h avec de la neige)")
    q = typed or ss.pop("pending_q", None)
    if q:
        ss.chat.append({"role": "user", "content": q, "fig": None})
        with st.spinner("Réflexion…"):
            try:
                msg, fig = answer(q)
            except Exception as e:  # Ne pas interrompre le tableau de bord en cas d’erreur.
                msg, fig = f"Une erreur est survenue pendant la réponse ({type(e).__name__}). Reformulez votre question.", None
        ss.chat.append({"role": "assistant", "content": msg, "fig": fig})
    with left, card("assist_chat"):
        for i, m in enumerate(ss.chat):
            with st.chat_message(m["role"], avatar="🚦" if m["role"] == "assistant" else "🧑"):
                st.markdown(m["content"], unsafe_allow_html=True)
                if m.get("fig") is not None:
                    chart(m["fig"], 260, key=f"chatfig_{i}")


# ==========================================================================
# Figures gallery
# ==========================================================================
def page_figures():
    hero("Rapport", "Figures", "Toutes les figures produites par les scripts Spark et utilisées dans le rapport.")
    pngs = sorted(FIG_DIR.glob("*.png")) if FIG_DIR.exists() else []
    if not pngs:
        empty("🖼️", "Aucune figure pour le moment",
              "Exécutez les scripts Spark : les figures sont enregistrées dans <code>outputs/figures</code>.")
        return
    groups = {"eda": "Analyse exploratoire", "pred": "Prévisions", "cong": "Congestion",
              "stream": "Traitement en continu"}
    tabs = st.tabs(list(groups.values()))
    for tab, prefix in zip(tabs, groups):
        with tab:
            files = [p for p in pngs if p.name.startswith(prefix + "_")]
            cols = st.columns(2)
            for i, p in enumerate(files):
                with cols[i % 2], card(f"fig_{prefix}_{i}_c25"):
                    st.image(str(p), width="stretch")
                    html(f"<div class='note' style='margin-top:4px'>{p.stem.replace('_', ' ')}</div>")


st.segmented_control("Pages", list(PAGES), format_func=PAGES.get, key="nav_top", on_change=_from_top,
                     label_visibility="collapsed")
page = _ss.page

{"Overview": page_overview, "Live replay": page_replay, "What-if prediction": page_whatif, "Assistant": page_assistant,
 "Prediction": page_prediction, "Congestion": page_congestion, "Streaming (Spark)": page_streaming,
 "Figures": page_figures}[page]()
