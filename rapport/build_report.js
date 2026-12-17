// Génère rapport/Rapport_Prediction_Trafic.docx à partir des métriques et figures produites par src/.
// Usage : node rapport/build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun, Table, TableRow,
  TableCell, WidthType, ShadingType, BorderStyle, LevelFormat, TableOfContents, PageBreak, Footer,
  PageNumber, Header,
} = require("docx");

const ROOT = path.join(__dirname, "..");
const MET = path.join(ROOT, "outputs", "metrics");
const FIG = path.join(ROOT, "outputs", "figures");
const J = (f) => JSON.parse(fs.readFileSync(path.join(MET, f), "utf8").replace(/\bNaN\b/g, "null"));
const eda = J("eda_stats.json");
const pred = J("prediction_metrics.json");
const cong = J("congestion_metrics.json");
const strm = fs.existsSync(path.join(MET, "streaming_metrics.json")) ? J("streaming_metrics.json") : null;

// ---------- helpers de format (français) ----------
const fr = (x, d = 0) => Number(x).toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d }).replace(/ /g, " ");
const pct = (x, d = 1) => fr(x * 100, d) + " %";
const FONT = "Calibri";
const ACCENT = "1F4E79";

const P = (text, opts = {}) => new Paragraph({
  spacing: { after: 120, line: 300 }, alignment: opts.align || AlignmentType.JUSTIFIED,
  children: runs(text), ...opts.p,
});
// **gras** pris en charge dans le texte
function runs(text) {
  const out = [];
  String(text).split(/(\*\*[^*]+\*\*)/).forEach((s) => {
    if (!s) return;
    if (s.startsWith("**")) out.push(new TextRun({ text: s.slice(2, -2), bold: true }));
    else out.push(new TextRun({ text: s }));
  });
  return out;
}
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const B = (t, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, spacing: { after: 60, line: 280 }, children: runs(t) });
const N = (t) => new Paragraph({ numbering: { reference: "nums", level: 0 }, spacing: { after: 60, line: 280 }, children: runs(t) });
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

let figNo = 0, tabNo = 0;
function IMG(file, caption, widthIn = 6.2) {
  const p = path.join(FIG, file);
  if (!fs.existsSync(p)) return [P(`[figure manquante : ${file}]`)];
  const buf = fs.readFileSync(p);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const wpx = widthIn * 96, hpx = (wpx * h) / w;
  figNo += 1;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: wpx, height: hpx },
        altText: { title: caption, description: caption, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: `Figure ${figNo} – ${caption}`, italics: true, size: 18, color: "555555" })] }),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function TABLE(headers, rows, widths, caption) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, head, shade) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, borders,
    shading: head ? { fill: "DCE6F1", type: ShadingType.CLEAR } : shade ? { fill: "F7F7F7", type: ShadingType.CLEAR } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(t), bold: head, size: 19 })] })],
  });
  tabNo += 1;
  return [
    new Paragraph({ spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new TextRun({ text: `Tableau ${tabNo} – ${caption}`, italics: true, size: 18, color: "555555" })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
        ...rows.map((r, k) => new TableRow({ children: r.map((t, i) => cell(t, i, false, k % 2 === 1)) }))] }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

// ---------- chiffres clés ----------
const A = pred.scenario_A, Bs = pred.scenario_B;
const bestA = A.meilleur, bestB = Bs.meilleur;
const tA = A.final[bestA].test, tB = Bs.final[bestB].test;
const base = pred.bases_naives;
const prof = base["Profil moyen (jour, heure, férié)"];
const nameFr = { LinearRegression: "Régression linéaire", RandomForest: "Forêt aléatoire", GBT: "Arbres à gradient renforcé" };
const th = cong.seuils_quantiles;
const rf = cong.classifieur_rf;
const vr = cong.via_regression;
const km = cong.kmeans;
const gap = eda.plus_grandes_lacunes[0];
const corr = eda.correlation_avec_volume;
const meteo = Object.fromEntries(eda.volume_par_meteo_jours_ouvres.map((r) => [r.weather_main, r]));
const hol = Object.fromEntries(eda.volume_moyen_ferie_vs_ouvre.map((r) => [r.is_holiday, r.m]));
const dv = eda.describe_brut.traffic_volume;
const anom = cong.anomalies;
const nChute = anom.comptes["Chute anormale (incident / congestion sévère)"] || 0;
const nPic = anom.comptes["Pic anormal"] || 0;
const snowChute = (anom.meteo_des_chutes.find((r) => r.weather_main === "Snow") || { count: 0 }).count;
const top = anom.top_evenements[0];
const gainB = 1 - tB.rmse / prof.rmse;
const gainA = 1 - tA.rmse / prof.rmse;
const impA = Object.entries(A.importance), impB = Object.entries(Bs.importance);

const children = [];
const add = (...xs) => xs.flat().forEach((x) => children.push(x));

// ---------- page de garde ----------
add(
  new Paragraph({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Projet de données massives", size: 28, color: "666666" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: [new TextRun({ text: "Prédiction du trafic urbain et détection de la congestion en temps réel", bold: true, size: 44, color: ACCENT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 },
    children: [new TextRun({ text: "PySpark · Spark ML · traitement continu Spark", size: 26, color: "444444" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 },
    children: [new TextRun({ text: "Jeu de données : Metro Interstate Traffic Volume (UCI, ID 492)", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1600 },
    children: [new TextRun({ text: "Autoroute I-94, Minneapolis–Saint Paul, octobre 2012 – septembre 2018", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 },
    children: [new TextRun({ text: "Réalisé par : [noms des membres du groupe]", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Année universitaire 2026-2027", size: 22 })] }),
  pageBreak(),
  new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: "Table des matières", bold: true, size: 32, color: ACCENT })] }),
  new TableOfContents("Table des matières", { hyperlink: true, headingStyleRange: "1-2" }),
  P("(Dans Word : clic droit sur la table puis « Mettre à jour les champs » pour afficher les numéros de page.)", { align: AlignmentType.LEFT }),
  pageBreak(),
);

// ---------- 1. Introduction ----------
add(
  H1("1. Introduction et problématique"),
  P("La gestion du trafic est un enjeu majeur pour les villes : la hausse du nombre de véhicules et la densité urbaine provoquent des embouteillages qui entraînent retards, surconsommation de carburant et dégradation de la qualité de l'air. Les données de comptage collectées en continu par des capteurs routiers permettent de mieux comprendre la circulation et d'anticiper les situations difficiles."),
  P("**Problématique.** Comment exploiter les données de trafic pour prévoir l'évolution du volume de circulation et détecter les situations de congestion, tout en tenant compte de l'arrivée continue de nouvelles observations ?"),
  P("Pour y répondre, nous avons développé une application PySpark complète qui :"),
  B("étudie les caractéristiques de la circulation sur six ans de relevés horaires (analyse exploratoire) ;"),
  B("prédit le volume horaire de trafic avec Spark ML, selon deux scénarios d'usage (prévision calendaire et prévision à court terme) ;"),
  B("catégorise le trafic en quatre niveaux de congestion, prédit ces niveaux et détecte les situations anormales ;"),
  B("traite les nouvelles observations en continu avec Spark Structured Streaming (partie optionnelle réalisée) ;"),
  B("évalue chaque approche contre des références naïves et discute ses limites."),
  P(`**Résultats principaux.** Le meilleur modèle de prévision à h+1 (${nameFr[bestB]}) atteint un R² de ${fr(tB.r2, 3)} et une erreur absolue moyenne de ${fr(tB.mae)} véhicules/heure sur l'année de test, soit une RMSE ${pct(gainB, 0)} plus faible que le profil horaire moyen. Le niveau de congestion à h+1 est correctement prédit dans ${pct(rf.accuracy)} des cas, et les confusions de plus d'un niveau sont quasi inexistantes (${fr(rf.erreurs_plus_d_un_niveau_pct, 2)} %).`),
);

// ---------- 2. Données ----------
add(
  H1("2. Description du jeu de données"),
  P(`Le jeu « Metro Interstate Traffic Volume » (UCI Machine Learning Repository, identifiant 492) contient ${fr(eda.n_lignes_brutes)} observations horaires collectées entre le ${eda.periode[0].slice(0, 10)} et le ${eda.periode[1].slice(0, 10)} par une station de comptage du Minnesota Department of Transportation, située sur l'autoroute I-94 en direction de l'ouest, entre Minneapolis et Saint Paul. Les données météorologiques proviennent d'OpenWeatherMap.`),
  ...TABLE(["Variable", "Type", "Description"], [
    ["holiday", "texte", "Jour férié américain ou régional (« None » sinon)"],
    ["temp", "réel", "Température moyenne en kelvins"],
    ["rain_1h", "réel", "Pluie tombée dans l'heure (mm)"],
    ["snow_1h", "réel", "Neige tombée dans l'heure (mm)"],
    ["clouds_all", "entier", "Couverture nuageuse (%)"],
    ["weather_main", "catégorie", "Météo résumée (11 classes : nuages, ciel dégagé, pluie…)"],
    ["weather_description", "catégorie", "Météo détaillée (38 classes)"],
    ["date_time", "horodatage", "Heure locale du relevé (CST)"],
    ["traffic_volume", "entier", "Variable cible : véhicules par heure, sens ouest"],
  ], [2300, 1400, 5660], "Variables du jeu de données"),
  P(`Le volume horaire varie de ${fr(dv.min)} à ${fr(dv.max)} véhicules, avec une moyenne de ${fr(dv.mean)} et une médiane de ${fr(dv["50%"])}. Sa distribution est nettement bimodale (Figure 1) : un mode autour de quelques centaines de véhicules correspond aux heures nocturnes, un second, large, entre 4 000 et 6 000 véhicules correspond aux heures de journée.`),
  ...IMG("eda_distribution_volume.png", "Distribution du volume horaire de trafic", 5.6),
);

// ---------- 3. Architecture ----------
add(
  H1("3. Architecture de la solution et outils"),
  P("Le projet est réalisé avec **PySpark 4.0** comme l'exige le sujet. Spark permet d'écrire un traitement unique qui fonctionne aussi bien en local sur un poste qu'en cluster sur des volumes beaucoup plus importants (plusieurs stations, plusieurs années, granularité fine). Les briques utilisées sont :"),
  B("**Spark SQL / DataFrames** : chargement avec schéma explicite, nettoyage, fenêtres analytiques, agrégations et jointures temporelles ;"),
  B("**Spark ML** : pipelines (StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler), régressions (linéaire, forêt aléatoire, GBT), classification (forêt aléatoire), regroupement non supervisé (KMeans) et évaluateurs ;"),
  B("**Spark Structured Streaming** : lecture d'un flux de fichiers, traitement par micro-lots (foreachBatch), fenêtres glissantes sur le temps de l'événement avec filigrane temporel ;"),
  B("**Outils complémentaires** : pandas et matplotlib, utilisés uniquement pour tracer les figures à partir de petits résultats déjà agrégés par Spark, et le format Parquet (colonnaire, compressé, typé) pour stocker les données intermédiaires et les sorties du traitement en continu."),
  P("Le code est organisé en étapes indépendantes et ré-exécutables, chacune lisant les sorties de la précédente :"),
  ...TABLE(["Fichier", "Rôle"], [
    ["common.py", "Session Spark, schéma, nettoyage et construction des variables (partagés entre traitement par lots et en continu)"],
    ["01_eda_preparation.py", "Qualité des données, analyse exploratoire, nettoyage, variables -> Parquet"],
    ["02_prediction.py", "Bases naïves, 3 algorithmes × 2 scénarios, réglage, évaluation, sauvegarde des modèles"],
    ["03_congestion.py", "Niveaux de congestion (quantiles, KMeans), classifieur, détection d'anomalies"],
    ["04_stream_simulator.py", "Rejoue l'année de test comme un flux de capteurs (un fichier par jour)"],
    ["05_streaming.py", "Requêtes Structured Streaming : surveillance et agrégats glissants, évaluation"],
    ["run_all.sh", "Exécution de bout en bout"],
  ], [2900, 6460], "Organisation du code source"),
);

// ---------- 4. EDA ----------
add(
  H1("4. Analyse exploratoire"),
  H2("4.1 Qualité des données"),
  P("L'analyse de qualité, réalisée avec Spark avant toute modélisation, révèle plusieurs problèmes qui conditionnent la préparation :"),
  B(`**Doublons d'horodatage** : ${fr(eda.n_doublons_horodatage)} lignes (${pct(eda.n_doublons_horodatage / eda.n_lignes_brutes)}) partagent l'heure d'une autre ligne. Le volume y est identique, seule la météo diffère : une ligne est créée par condition météo observée dans l'heure (par exemple « Rain » et « Mist »).`),
  B(`**Températures à 0 K** : ${eda.temp_0K} relevés, physiquement impossibles (erreur de capteur).`),
  B(`**Pluie aberrante** : ${eda.rain_sup_100mm} relevé à ${fr(eda.max_rain_1h, 1)} mm en une heure (le record mondial est d'environ 300 mm/h).`),
  B(`**Lacunes temporelles** : après dédoublonnage, il reste ${fr(eda.n_lignes_nettoyees)} heures sur les ${fr(eda.heures_attendues)} de la période, soit une couverture de ${pct(eda.taux_couverture)}. La plus grande lacune s'étend du ${gap.de.slice(0, 10)} au ${gap.a.slice(0, 10)} (${fr(gap.heures / 24)} jours), et ${fr(eda.n_trous)} trous plus courts sont répartis sur la période.`),
  B("**Jours fériés** : l'indicateur n'est renseigné que sur la ligne de minuit, et pas sur les 23 autres heures du jour férié."),
  B(`**Volume nul** : ${eda.traffic_volume_zero} heures seulement, conservées (valeur plausible la nuit ou lors d'une fermeture).`),
  ...IMG("eda_serie_journaliere.png", "Volume horaire moyen par jour : la lacune 2014-2015 et la période basse fin 2015 sont visibles"),
  P("La Figure 2 montre aussi une **période anormalement basse entre fin 2015 et début 2016**, où le volume moyen est nettement inférieur au reste de la série. Elle correspond probablement à des travaux ou à un dysfonctionnement du capteur. Comme elle se situe dans la période d'apprentissage, elle ajoute du bruit, mais les variables de retard permettent au modèle de s'y adapter."),

  H2("4.2 Saisonnalités"),
  P("La variable qui structure le plus le trafic est l'heure de la journée, croisée avec le type de jour (Figure 3). Les jours ouvrés présentent deux pointes nettes : le matin vers 7 h (environ 6 200 véh/h) et l'après-midi vers 16 h (environ 6 300 véh/h). Les week-ends et jours fériés suivent un profil en cloche unique, plus bas, centré sur le début d'après-midi."),
  ...IMG("eda_profil_horaire.png", "Profil horaire moyen, jours ouvrés et week-ends/fériés"),
  ...IMG("eda_heatmap_jour_heure.png", "Volume moyen par jour de la semaine et par heure"),
  P(`La carte de chaleur (Figure 4) confirme que les cinq jours ouvrés sont très semblables : les pointes du mardi au jeudi sont les plus chargées, le lundi l'est un peu moins (plusieurs jours fériés tombent un lundi) et le vendredi matin aussi. Le dimanche est le jour le plus calme. Les jours fériés ouvrés ont un volume moyen de ${fr(hol[1])} véh/h, contre ${fr(hol[0])} pour les autres jours ouvrés, soit ${pct(1 - hol[1] / hol[0], 0)} de moins. Ils se comportent donc comme des dimanches, ce qui justifie de propager l'indicateur à toute la journée. La saisonnalité mensuelle est faible (Figure 5) : le trafic est un peu plus bas en hiver (décembre, janvier) et un peu plus haut au printemps et en été.`),
  ...IMG("eda_mois.png", "Volume moyen par mois", 5.2),

  H2("4.3 Influence de la météo"),
  P(`Pour isoler l'effet de la météo de celui de l'heure, la comparaison est faite sur les jours ouvrés, entre 6 h et 19 h (Figure 6). La **neige** est la seule condition qui réduit nettement le trafic, avec ${fr(meteo.Snow.m)} véh/h contre ${fr(meteo.Clear.m)} par ciel clair (${pct(1 - meteo.Snow.m / meteo.Clear.m, 0)} de moins). La pluie et les orages ont un effet faible. Les corrélations linéaires entre le volume et la pluie (${fr(corr.rain_1h, 3)}) ou la neige en mm (${fr(corr.snow_1h, 3)}) sont quasi nulles : les quantités horaires sont très souvent nulles et peu fiables, si bien que la catégorie météo est plus informative que la mesure.`),
  ...IMG("eda_meteo.png", "Volume moyen selon la condition météo (jours ouvrés, 6 h-19 h)", 5.4),
  ...IMG("eda_temperature.png", "Température et volume (échantillon de 15 %)", 5.0),

  H2("4.4 Dépendance temporelle"),
  P(`Le volume est fortement corrélé à ses propres valeurs passées (Figure 8) : ${fr(corr.lag_1h, 2)} avec l'heure précédente, ${fr(corr.lag_24h, 2)} avec la même heure la veille et ${fr(corr.lag_168h, 2)} avec la même heure une semaine plus tôt. La corrélation la plus forte à une semaine traduit le cycle hebdomadaire. Ces retards sont donc des variables candidates de premier plan pour la prévision à court terme.`),
  ...IMG("eda_autocorrelation.png", "Corrélation du volume avec ses valeurs passées", 4.2),
);

// ---------- 5. Préparation ----------
add(
  H1("5. Préparation des données"),
  H2("5.1 Nettoyage"),
  ...TABLE(["Problème", "Traitement", "Justification"], [
    ["Doublons d'horodatage", "Une ligne par heure, en gardant la météo la plus sévère (orage > neige > pluie > brume > nuages > clair)", "Le volume est identique ; garder la condition la plus contraignante conserve l'information utile pour expliquer une baisse de trafic"],
    ["Température 0 K", "Mise à NULL puis imputation par la moyenne du mois", "Erreur de capteur ; la moyenne mensuelle respecte la saisonnalité"],
    ["Pluie 9 831 mm", "Mise à 0", "Valeur isolée physiquement impossible"],
    ["Férié seulement à minuit", "Propagation à toute la journée (agrégation par date)", "Le comportement de toute la journée est celui d'un férié (−29 % de trafic)"],
    ["Lacunes", "Aucune interpolation ; les retards sont calculés par jointure exacte", "Interpoler 10 mois de données inventerait des observations"],
  ], [2100, 3600, 3660], "Choix de nettoyage"),
  H2("5.2 Construction des variables"),
  B("**Calendaires** : heure, jour de la semaine, mois, année, indicateurs week-end et férié, indicateur « heure de pointe » (6 h-8 h et 15 h-17 h en semaine, d'après l'EDA)."),
  B("**Encodage cyclique** : sin et cos de l'heure et du mois, pour que 23 h et 0 h soient proches (le modèle linéaire en a particulièrement besoin)."),
  B("**Météo** : température en °C, pluie, neige, nuages, et la catégorie weather_main encodée en one-hot (StringIndexer puis OneHotEncoder, avec handleInvalid=keep pour accepter une catégorie inconnue lors du traitement en continu)."),
  B("**Retards (scénario B)** : volumes à h-1, h-24 et h-168, moyenne des trois dernières heures et variation sur la dernière heure. Ils sont obtenus par **auto-jointure sur l'horodatage décalé** plutôt qu'avec la fonction lag() : lag() prendrait la ligne précédente même si elle date de plusieurs jours (à cause des trous), alors que la jointure ne renseigne le retard que si l'heure exacte existe."),
  H2("5.3 Découpage chronologique"),
  P(`Pour une série temporelle, un découpage aléatoire ferait fuiter le futur dans l'apprentissage et surestimerait les performances. Nous utilisons donc un découpage **strictement chronologique** :`),
  B(`**apprentissage** : ${pred.decoupage.train_periode[0].slice(0, 10)} → ${pred.decoupage.train_periode[1].slice(0, 10)} (${fr(pred.decoupage.train)} heures), dont les 6 derniers mois servent de **validation** pour le réglage des hyperparamètres ;`),
  B(`**test** : ${pred.decoupage.test_periode[0].slice(0, 10)} → ${pred.decoupage.test_periode[1].slice(0, 10)} (${fr(pred.decoupage.test)} heures), soit une année complète jamais vue, qui couvre toutes les saisons.`),
  P(`Pour comparer équitablement les scénarios A et B sur exactement les mêmes heures, on ne garde que les heures où tous les retards sont disponibles. ${fr(pred.decoupage.lignes_ecartees_sans_retards)} heures sont ainsi écartées, principalement autour des lacunes. Les seuils de congestion et les profils de référence sont calculés **uniquement sur l'apprentissage**.`),
);

// ---------- 6. Prédiction ----------
const rowsPred = [];
Object.entries(base).forEach(([k, v]) => rowsPred.push([k, "–", fr(v.rmse), fr(v.mae), fr(v.r2, 3), fr(v["mape_pct_vol>500"], 1) + " %"]));
for (const [tag, S] of [["A", A], ["B", Bs]])
  Object.entries(S.final).forEach(([k, v]) => rowsPred.push([nameFr[k] + (k === S.meilleur ? " ★" : ""), tag, fr(v.test.rmse), fr(v.test.mae), fr(v.test.r2, 3), fr(v.test["mape_pct_vol>500"], 1) + " %"]));
const rowsTune = [];
for (const [tag, S] of [["A", A], ["B", Bs]])
  S.recherche.forEach((r) => rowsTune.push([nameFr[r.modele], tag, Object.entries(r.params).map(([k, v]) => `${k}=${v}`).join(", "), fr(r.validation.rmse), fr(r.duree_s, 1) + " s"]));

add(
  H1("6. Prédiction du volume de trafic"),
  H2("6.1 Approche"),
  P("La prédiction est formulée comme une **régression** du volume horaire. Deux scénarios correspondent à deux usages opérationnels :"),
  B("**Scénario A, prévision calendaire** : uniquement le calendrier et la météo. Il peut prévoir n'importe quelle heure future (par exemple planifier des travaux la semaine prochaine), à condition de disposer d'une prévision météo."),
  B("**Scénario B, prévision à court terme (h+1)** : les variables de A plus l'historique récent des capteurs. C'est le scénario du temps réel, où chaque nouvelle observation améliore la prévision de l'heure suivante."),
  P("Trois algorithmes de Spark ML sont comparés : la **régression linéaire** (référence interprétable, avec standardisation et régularisation L2), la **forêt aléatoire** et les **arbres à gradient renforcé (GBT)**. Les arbres capturent naturellement les interactions non linéaires, comme le fait que l'effet de l'heure dépend du type de jour. Chaque modèle est encapsulé dans un pipeline Spark ML qui contient l'encodage, l'assemblage et l'estimateur, ce qui permet de le sauvegarder et de le réutiliser tel quel lors du traitement en continu."),
  P("Pour juger si un modèle apporte réellement quelque chose, il est comparé à trois **bases naïves** : le profil moyen par (jour de semaine, heure, férié) appris sur l'apprentissage, la valeur de la semaine précédente (h-168) et la valeur de l'heure précédente (h-1)."),
  P("Les métriques sont la RMSE (pénalise les grosses erreurs), la MAE (erreur moyenne en véhicules par heure, facile à interpréter), le R² et la MAPE. La MAPE n'est calculée que sur les heures à plus de 500 véh/h, car la nuit de petits dénominateurs la font exploser."),
  H2("6.2 Réglage des hyperparamètres"),
  P("Un CrossValidator classique mélangerait les périodes. Nous avons donc implémenté une **validation temporelle** : chaque configuration est entraînée sur les données antérieures au 1er avril 2017 et évaluée sur avril-septembre 2017. La meilleure configuration de chaque famille est ensuite ré-entraînée sur tout l'apprentissage, puis évaluée une seule fois sur le test. La grille reste volontairement compacte pour tenir dans le temps de calcul d'un poste local."),
  ...TABLE(["Modèle", "Scén.", "Hyperparamètres", "RMSE valid.", "Durée"], rowsTune, [2000, 700, 4060, 1400, 1200], "Recherche d'hyperparamètres (validation temporelle)"),
  H2("6.3 Résultats sur l'année de test"),
  ...TABLE(["Modèle", "Scén.", "RMSE", "MAE", "R²", "MAPE"], rowsPred, [3500, 700, 1250, 1250, 1300, 1360], "Performances sur le test (oct. 2017 – sept. 2018), ★ = meilleur du scénario"),
  ...IMG("pred_comparaison_rmse.png", "Comparaison des RMSE sur l'année de test (gris : bases naïves, bleu : scénario A, orange : scénario B)"),
  P(`**Le profil moyen est une base exigeante** : avec un R² de ${fr(prof.r2, 3)}, il montre que l'essentiel de la variance s'explique par le calendrier. La régression linéaire du scénario A fait moins bien que lui (R² ${fr(A.final.LinearRegression.test.r2, 3)}), car elle ne peut pas représenter l'interaction entre l'heure et le type de jour avec des termes additifs.`),
  P(`**Scénario A** : le meilleur modèle (${nameFr[bestA]}) obtient une RMSE de ${fr(tA.rmse)}, soit ${pct(gainA, 0)} de mieux que le profil moyen. Le gain reste limité, car le modèle n'a accès qu'aux mêmes informations que le profil, avec en plus la météo et le mois, qui pèsent peu.`),
  P(`**Scénario B** : l'ajout de l'historique récent fait chuter l'erreur. ${nameFr[bestB]} atteint une RMSE de ${fr(tB.rmse)}, une MAE de ${fr(tB.mae)} véh/h et un R² de ${fr(tB.r2, 3)}, soit ${pct(gainB, 0)} de RMSE en moins que le profil moyen. Avec une MAPE de ${fr(tB["mape_pct_vol>500"], 1)} % en journée, la précision est exploitable pour la régulation. La régression linéaire profite elle aussi beaucoup des retards (R² ${fr(Bs.final.LinearRegression.test.r2, 3)}), ce qui confirme leur pouvoir prédictif.`),
  ...IMG("pred_semaine_test.png", "Une semaine de test : volume réel et prédictions des deux scénarios"),
  P("La semaine de la Figure 10 illustre l'intérêt du scénario B : le lundi 5 mars 2018, sous la neige, le trafic est bien inférieur à un lundi habituel. Le scénario A, qui ne connaît que le calendrier et la météo, surestime largement l'après-midi, alors que le scénario B corrige sa prévision dès les premières heures de baisse. Les autres jours, les deux scénarios suivent fidèlement le volume réel."),
  ...IMG("pred_mae_par_heure.png", "Erreur absolue moyenne selon l'heure de la journée"),
  P("La Figure 11 montre que les erreurs se concentrent aux **heures de transition et de pointe** (5 h-8 h et 14 h-18 h), quand le volume change vite et que le moindre décalage coûte cher. C'est précisément là que le scénario B apporte le plus : il « voit » qu'une pointe démarre plus tôt ou plus fort que d'habitude. La nuit, tous les modèles sont précis."),
  ...IMG("pred_reel_vs_predit.png", "Volume réel et volume prédit (scénario B), échantillon du test", 3.8),
  H2("6.4 Interprétation : importance des variables"),
  P(`Dans le scénario A, les variables horaires dominent : ${impA.slice(0, 3).map(([k, v]) => `${k} (${fr(v, 2)})`).join(", ")}. La météo, toutes catégories confondues, ne pèse que ${fr(A.importance["weather_main (toutes catégories)"], 3)}, ce qui confirme l'EDA. Dans le scénario B, les retards prennent le relais : ${impB.slice(0, 4).map(([k, v]) => `${k} (${fr(v, 2)})`).join(", ")}. Le modèle combine la dynamique immédiate (h-1) et la régularité hebdomadaire (h-168).`),
  ...IMG("pred_importance_A.png", "Importance des variables, scénario A", 5.0),
  ...IMG("pred_importance_B.png", "Importance des variables, scénario B", 5.0),
);

// ---------- 7. Congestion ----------
const recall = (m) => Object.values(m.recall_par_niveau).map((v) => pct(v, 0));
add(
  H1("7. Identification des niveaux et des situations de congestion"),
  H2("7.1 Définition des niveaux"),
  P("Le jeu de données ne fournit ni vitesse ni taux d'occupation, et ne contient donc aucune étiquette de congestion. Nous définissons quatre niveaux à partir du volume, avec deux méthodes que nous confrontons."),
  P(`**Méthode retenue : seuils par quantiles** du volume, calculés sur l'apprentissage. Le niveau est **Fluide** sous la médiane (P50 = ${fr(th.P50)} véh/h), **Modéré** jusqu'au P75 (${fr(th.P75)}), **Dense** jusqu'au P90 (${fr(th.P90)}) et **Congestionné** au-delà. Ce découpage est interprétable (« Congestionné » désigne les 10 % d'heures les plus chargées), stable dans le temps et facile à expliquer à un gestionnaire.`),
  P(`**Méthode de contrôle : KMeans** (non supervisé) sur le volume. Le score silhouette décroît de k=2 (${fr(km.silhouette_par_k["2"], 3)}) à k=6 (${fr(km.silhouette_par_k["6"], 3)}), et k=4 reste élevé (${fr(km.silhouette_par_k["4"], 3)}). Les centres pour k=4 sont ${km.centres_k4.map((c) => fr(c)).join(", ")} véh/h, et les frontières sont à ${km.frontieres_k4.map((c) => fr(c)).join(", ")}. KMeans découpe l'échelle en intervalles de volume réguliers, alors que les quantiles découpent la population d'heures. Les deux étiquetages concordent sur ${pct(km.concordance_avec_quantiles, 0)} des heures : KMeans classe beaucoup plus d'heures en « Dense » et « Congestionné » (dès environ 5 200 véh/h), ce qui produirait trop d'alertes. Nous gardons les quantiles et utilisons KMeans pour vérifier que les frontières tombent dans des zones cohérentes de la distribution (Figure 14).`),
  ...IMG("cong_seuils.png", "Seuils de congestion : quantiles (traits pleins) et frontières KMeans k=4 (tirets)"),
  ...IMG("cong_niveaux_par_heure.png", "Répartition des niveaux de congestion selon l'heure, jours ouvrés"),
  P("La Figure 15 valide la définition : les heures « Congestionné » se concentrent aux deux pointes de semaine (7 h et 15 h-17 h), la nuit est toujours fluide, et la pointe du soir est la plus critique."),
  H2("7.2 Prédiction du niveau à h+1"),
  P("Deux approches sont comparées sur l'année de test :"),
  B("**Classifieur forêt aléatoire** (Spark ML, 100 arbres, profondeur 12) entraîné directement sur les niveaux avec les variables du scénario B. Les classes rares (Dense, Congestionné) sont **pondérées** inversement à leur fréquence pour ne pas être sacrifiées au profit de « Fluide »."),
  B("**Niveau déduit de la régression** : le volume prédit est converti en niveau avec les mêmes seuils."),
  ...TABLE(["Approche", "Exactitude", "F1 pondéré", "Rappel Fluide", "Rappel Modéré", "Rappel Dense", "Rappel Congest."], [
    ["Classifieur RF (B)", pct(rf.accuracy), fr(rf.f1, 3), ...recall(rf)],
    ["Régression B → seuils", pct(vr.pred_B.accuracy), fr(vr.pred_B.f1, 3), ...recall(vr.pred_B)],
    ["Régression A → seuils", pct(vr.pred_A.accuracy), fr(vr.pred_A.f1, 3), ...recall(vr.pred_A)],
    ["Profil moyen → seuils", pct(vr.pred_profil.accuracy), fr(vr.pred_profil.f1, 3), ...recall(vr.pred_profil)],
  ], [2260, 1150, 1100, 1200, 1200, 1200, 1250], "Prédiction du niveau de congestion sur le test"),
  P(`Le classifieur et la régression B obtiennent une exactitude équivalente (${pct(rf.accuracy)} et ${pct(vr.pred_B.accuracy)}), mais avec des profils différents. Grâce à la pondération, le classifieur détecte mieux les heures **Congestionné** (rappel ${pct(rf.recall_par_niveau["Congestionné"], 0)} contre ${pct(vr.pred_B.recall_par_niveau["Congestionné"], 0)}). C'est la classe qui compte le plus pour la surveillance, puisqu'une congestion manquée coûte plus cher qu'une fausse alerte. Sa précision sur cette classe est de ${pct(rf.precision_par_niveau["Congestionné"], 0)}. Les erreurs se font presque toujours entre **niveaux voisins** (Figure 16) : seulement ${fr(rf.erreurs_plus_d_un_niveau_pct, 2)} % des prédictions se trompent de plus d'un niveau.`),
  ...IMG("cong_confusion_rf.png", "Matrice de confusion du classifieur forêt aléatoire (test, normalisée par ligne)", 4.4),
  H2("7.3 Détection de situations anormales"),
  P(`Un niveau défini par le volume a une limite physique importante : en cas de bouchon sévère, les véhicules roulent au pas et le **débit mesuré chute**. Un volume élevé signale une forte demande, mais un volume anormalement **bas** aux heures où il devrait être haut est le signe d'un incident ou d'une congestion bloquante. Nous calculons donc pour chaque heure un **z-score** par rapport au profil habituel (moyenne et écart-type par jour de semaine, heure et férié, appris sur l'apprentissage) : z = (volume − μ) / σ. Une heure est signalée si |z| ≥ ${anom.seuil_z}.`),
  P(`Sur l'année de test, la méthode détecte **${nChute} chutes anormales** et **${nPic} pics anormaux**. ${snowChute} des ${nChute} chutes (${pct(snowChute / Math.max(nChute, 1), 0)}) surviennent par temps de neige, ce qui est cohérent avec l'EDA. L'événement le plus marqué a lieu le ${top.ts.slice(0, 10)} à ${top.ts.slice(11, 13)} h : ${fr(+top.traffic_volume)} véh/h au lieu de ${fr(+top.habituel)} habituellement (z = ${String(top.z).replace(".", ",")}), sous la neige, en pleine pointe du soir. Ce type d'alerte est complémentaire du niveau de congestion, qui aurait classé cette heure en « Fluide ». Les pics les plus forts (début juillet) correspondent à l'Independence Day (mercredi 4 juillet 2018) : le profil « mercredi férié » est estimé sur très peu de jours, son écart-type est donc faible et le moindre écart donne un z-score élevé. Un profil spécifique par jour férié, ou un σ minimal plus grand, réduirait ces fausses alertes.`),
  ...IMG("cong_anomalies.png", "Écart au profil habituel (z-score) sur l'année de test : chutes en rouge, pics en bleu"),
);

// ---------- 8. Streaming ----------
add(
  H1("8. Traitement en continu avec Structured Streaming"),
  H2("8.1 Architecture"),
  P("Pour simuler l'arrivée continue des observations, un **simulateur de capteurs** (04_stream_simulator.py) rejoue l'année de test : il dépose dans un répertoire un fichier CSV par jour, au format brut du jeu de données, toutes les N secondes. L'écriture est atomique (fichier temporaire caché puis renommage) pour que Spark ne lise jamais un fichier incomplet. Spark Structured Streaming surveille ce répertoire (source « fichier », schéma explicite, maxFilesPerTrigger = 1) et déclenche un micro-lot toutes les 3 secondes. En production, cette source serait remplacée par Kafka sans changer la logique."),
  P("Deux requêtes tournent en parallèle sur le même flux :"),
  B("**Q1, surveillance (foreachBatch)**. Chaque micro-lot est nettoyé avec exactement les mêmes fonctions qu'en batch. Les retards sont calculés grâce à un **état applicatif** : un historique glissant des 170 dernières heures, conservé entre les lots. Le volume de l'heure est prévu par le modèle B (ou par le modèle A si l'historique est incomplet). Le niveau observé et le niveau prévu par le classifieur sont calculés, ainsi que le z-score. Des **alertes** sont générées (CONGESTION, CHUTE_ANORMALE, PIC_ANORMAL), et les résultats sont ajoutés à une table Parquet."),
  B("**Q2, agrégats glissants (API native de traitement en continu avec état)** : moyenne et maximum du volume sur des **fenêtres de 3 h glissant toutes les heures**, selon le temps de l'événement. Un **filigrane de 6 h** permet à Spark de finaliser les fenêtres et de purger l'état, ce qui borne la mémoire même sur un flux infini. Les résultats sont ajoutés au format Parquet."),
  P("Les modèles et les seuils sont ceux appris en batch (sauvegardés en PipelineModel), ce qui garantit la cohérence entre l'analyse historique et la surveillance. Les répertoires de checkpoint assurent la reprise après panne."),
);
if (strm) {
  const al = strm.alertes || {};
  add(
    H2("8.2 Résultats du flux simulé"),
    P(`Le flux a rejoué ${strm.n_lots} jours (${fr(strm.n_releves)} relevés, du ${strm.periode[0].slice(0, 10)} au ${strm.periode[1].slice(0, 10)}). La prévision en continu obtient une **MAE de ${fr(strm.mae_globale)} véh/h** (RMSE ${fr(strm.rmse_globale)}), et le niveau de congestion est correct dans **${pct(strm.exactitude_niveaux)}** des cas. Ces résultats sont cohérents avec l'évaluation batch, ce qui valide la chaîne de bout en bout. Le modèle B est utilisé pour ${pct(strm.part_modele_B, 0)} des relevés, les autres retombant sur le modèle A faute d'historique complet (autour de petits trous dans les données). Alertes émises : ${Object.entries(al).map(([k, v]) => `${k} : ${v}`).join(", ") || "aucune"}. La latence moyenne d'un micro-lot est de ${fr(strm.latence_moyenne_lot_s, 1)} s en local, très inférieure à la période réelle d'arrivée des données (une heure). La requête Q2 a produit ${fr(strm.n_fenetres_3h)} fenêtres de 3 h.`),
    ...IMG("stream_suivi.png", "Flux simulé : volume réel, prévu, moyenne glissante, alertes et MAE cumulée"),
    ...IMG("stream_niveaux.png", "Niveau de congestion observé au fil du flux"),
    P("La MAE cumulée (Figure 19, en bas) se stabilise rapidement, ce qui indique que la qualité ne se dégrade pas au fil de l'arrivée des données sur cette période. Sur une période plus longue, ce suivi permettrait de détecter une dérive et de déclencher un ré-entraînement."),
  );
}

// ---------- 9. Discussion ----------
add(
  H1("9. Discussion : limites et perspectives"),
  H2("9.1 Limites"),
  B("**Une seule station, un seul sens** : les résultats décrivent un tronçon de l'I-94 (sens ouest). Le modèle ne capte pas la propagation de la congestion d'un tronçon à l'autre."),
  B("**Le volume n'est pas la congestion** : sans vitesse ni taux d'occupation, un volume moyen peut correspondre à un trafic fluide ou à un bouchon (relation débit-densité). Nos niveaux mesurent donc la **charge** ; la détection d'anomalies (chutes de débit) compense en partie cette limite."),
  B("**Étiquettes construites** : les seuils de quantiles sont un choix de modélisation, et une autre définition donnerait d'autres scores. L'exactitude de la classification mesure la cohérence avec cette définition, pas avec une vérité terrain."),
  B(`**Qualité des données** : la lacune de 10 mois, la période basse de fin 2015 et les ${fr(eda.n_trous)} trous réduisent l'historique utilisable et imposent d'écarter des heures pour le scénario B.`),
  B("**Météo observée et non prévue** : le scénario A utilise la météo réelle de l'heure. En prévision réelle, il faudrait une prévision météo, moins précise."),
  B("**Horizon h+1 seulement** pour le scénario B, et une grille d'hyperparamètres réduite, limitée par le temps de calcul local."),
  B("**Streaming simulé** : la source fichiers et l'état gardé côté driver conviennent à une station ; pour des milliers de capteurs, il faudrait un état distribué (applyInPandasWithState / transformWithState)."),
  H2("9.2 Améliorations possibles"),
  B("Enrichir les données avec la vitesse et le taux d'occupation (boucles MnDOT), plusieurs stations et les événements (matchs, concerts, travaux)."),
  B("Prévoir à plusieurs horizons (h+1 à h+24) avec des modèles directs ou récursifs, et produire des intervalles de prédiction (régression quantile)."),
  B("Tester des modèles séquentiels (LSTM, Temporal Fusion Transformer) ou des modèles spatio-temporels sur graphe pour un réseau de capteurs."),
  B("Valider par validation croisée glissante (plusieurs fenêtres temporelles) et étendre la recherche d'hyperparamètres sur un cluster."),
  B("Passer à Kafka comme source, utiliser un état distribué, et brancher un tableau de bord temps réel (Grafana, Superset) sur les sorties."),
  B("Détecter la dérive en continu (MAE glissante) et déclencher un ré-entraînement automatique."),
);

// ---------- 10. Conclusion ----------
add(
  H1("10. Conclusion"),
  P(`Ce projet a mis en œuvre une chaîne complète d'analyse du trafic avec PySpark : contrôle de qualité et nettoyage justifié, analyse exploratoire qui fait ressortir le double cycle journalier et hebdomadaire et l'effet de la neige, prédiction du volume avec Spark ML, catégorisation de la congestion, détection d'anomalies et traitement en continu avec Structured Streaming.`),
  P(`La prévision calendaire (scénario A) bat de peu un profil moyen déjà très solide. La prévision à court terme (scénario B), qui exploite l'arrivée continue des observations, réduit la RMSE de ${pct(gainB, 0)} et atteint un R² de ${fr(tB.r2, 3)}. Le niveau de congestion de l'heure suivante est prédit correctement dans ${pct(rf.accuracy)} des cas, avec ${pct(rf.recall_par_niveau["Congestionné"], 0)} des heures congestionnées détectées. Le traitement en continu reproduit ces performances, ce qui répond à la problématique : les nouvelles observations sont exploitées au fil de leur arrivée pour anticiper et signaler les situations difficiles.`),
  pageBreak(),
  H1("Annexe : exécution du code"),
  P("Prérequis : Java 17 ou 21, Python 3.10 ou plus récent.", { align: AlignmentType.LEFT }),
  ...["python -m venv venv && source venv/bin/activate", "pip install -r requirements.txt",
    "# placer Metro_Interstate_Traffic_Volume.csv dans data/", "./run_all.sh 30",
    "# ou étape par étape :", "python src/01_eda_preparation.py", "python src/02_prediction.py",
    "python src/03_congestion.py", "python src/05_streaming.py --days 30 --interval 1"].map((l) =>
    new Paragraph({ spacing: { after: 0 }, shading: { fill: "F2F2F2", type: ShadingType.CLEAR },
      children: [new TextRun({ text: l, font: "Consolas", size: 18 })] })),
  P(" "),
  P("Sous Windows : exécuter d'abord setup_windows.ps1 (télécharge winutils.exe et hadoop.dll, indispensables à Spark pour écrire des fichiers), puis run_all.ps1 au lieu de run_all.sh. Python 3.10 à 3.12 est recommandé.", { align: AlignmentType.LEFT }),
  P("Toutes les valeurs chiffrées de ce rapport sont lues automatiquement dans outputs/metrics/*.json et toutes les figures proviennent de outputs/figures/. Le rapport est régénéré par la commande node rapport/build_report.js.", { align: AlignmentType.LEFT }),
);

// ---------- document ----------
const doc = new Document({
  creator: "Projet de données massives", title: "Prédiction du trafic urbain et détection de la congestion",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true, color: ACCENT }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "2E75B6" }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true, color: "404040" }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }, { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 1080, hanging: 270 } } } }] },
    { reference: "nums", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1270, right: 1270 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "Prédiction du trafic et détection de la congestion – PySpark", size: 16, color: "888888" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "888888" })] })] }) },
    children,
  }],
});

const out = path.join(__dirname, "Rapport_Prediction_Trafic.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("Rapport ->", out); });
