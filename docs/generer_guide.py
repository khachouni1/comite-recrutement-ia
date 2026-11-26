# -*- coding: utf-8 -*-
"""Génère docs/Guide_du_code_Sujet11.pdf (documentation interne pour le groupe).

    python docs/generer_guide.py
"""
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "Guide_du_code_Sujet11.pdf"
OUT.parent.mkdir(exist_ok=True)
FIG = ROOT / "reports" / "figures"

F = "C:/Windows/Fonts/"
pdfmetrics.registerFont(TTFont("Arial", F + "arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-B", F + "arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Arial-I", F + "ariali.ttf"))
pdfmetrics.registerFont(TTFont("Mono", F + "consola.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("Arial", normal="Arial", bold="Arial-B", italic="Arial-I", boldItalic="Arial-B")

BLEU = colors.HexColor("#1f4e79")
BLEU_CLAIR = colors.HexColor("#dce9f5")
GRIS = colors.HexColor("#f3f4f6")
VERT = colors.HexColor("#e3f4e8")
ORANGE = colors.HexColor("#fdf0dc")
TEXTE = colors.HexColor("#1f2328")

st = {
    "titre": ParagraphStyle("titre", fontName="Arial-B", fontSize=26, leading=32, textColor=BLEU, alignment=TA_CENTER),
    "sous": ParagraphStyle("sous", fontName="Arial", fontSize=13, leading=18, textColor=TEXTE, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="Arial-B", fontSize=17, leading=22, textColor=BLEU, spaceBefore=6, spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName="Arial-B", fontSize=12.5, leading=16, textColor=BLEU, spaceBefore=10, spaceAfter=5, keepWithNext=1),
    "p": ParagraphStyle("p", fontName="Arial", fontSize=10, leading=14, textColor=TEXTE, spaceAfter=5),
    "puce": ParagraphStyle("puce", fontName="Arial", fontSize=10, leading=15.5, textColor=TEXTE, leftIndent=14,
                           bulletIndent=4, spaceAfter=2),
    "cell": ParagraphStyle("cell", fontName="Arial", fontSize=8.6, leading=11, textColor=TEXTE),
    "cellb": ParagraphStyle("cellb", fontName="Arial-B", fontSize=8.6, leading=11, textColor=colors.white),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.4, leading=11, textColor=TEXTE, backColor=GRIS,
                           borderPadding=6, leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=8),
    "note": ParagraphStyle("note", fontName="Arial", fontSize=9.5, leading=13, textColor=TEXTE, backColor=ORANGE,
                           borderPadding=7, leftIndent=7, rightIndent=7, spaceBefore=6, spaceAfter=10),
    "boite": ParagraphStyle("boite", fontName="Arial", fontSize=9, leading=12, textColor=TEXTE, alignment=TA_CENTER),
    "toc1": ParagraphStyle("toc1", fontName="Arial", fontSize=11, leading=17, leftIndent=10),
    "legende": ParagraphStyle("legende", fontName="Arial-I", fontSize=8.5, leading=11, alignment=TA_CENTER,
                              textColor=colors.HexColor("#555555"), spaceAfter=10),
}


class Doc(SimpleDocTemplate):
    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name == "h1":
            self.notify("TOCEntry", (0, fl.getPlainText(), self.page))


def pied(c, d):
    c.saveState()
    c.setFont("Arial", 8)
    c.setFillColor(colors.HexColor("#777777"))
    c.drawString(2 * cm, 1.2 * cm, "Sujet 11 · Comité de recrutement multi-agents · Guide du code (usage interne)")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {d.page}")
    c.restoreState()


S = []
P = lambda t, s="p": S.append(Paragraph(t, st[s]))
H1 = lambda t: S.append(Paragraph(t, st["h1"]))
H2 = lambda t: S.append(Paragraph(t, st["h2"]))


def puces(items):
    for it in items:
        S.append(Paragraph(it, st["puce"], bulletText="•"))
    S.append(Spacer(1, 4))


def code(t):
    S.append(Preformatted(t.strip("\n"), st["code"]))


def tableau(entete, lignes, largeurs, fond_alterne=True):
    data = [[Paragraph(h, st["cellb"]) for h in entete]]
    data += [[Paragraph(str(c), st["cell"]) for c in l] for l in lignes]
    t = Table(data, colWidths=[w * cm for w in largeurs], repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), BLEU), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8ced6")),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if fond_alterne:
        style += [("BACKGROUND", (0, i), (-1, i), GRIS) for i in range(2, len(data), 2)]
    t.setStyle(TableStyle(style))
    S.append(t)
    S.append(Spacer(1, 8))


def chaine(boites, largeur=15.5):
    """Schéma vertical : une boîte par étape, reliées par des flèches."""
    data = []
    for i, (titre, txt, couleur) in enumerate(boites):
        data.append([Paragraph(f"<b>{titre}</b><br/>{txt}", st["boite"])])
        if i < len(boites) - 1:
            data.append([Paragraph("<font size=13>↓</font>", st["boite"])])
    t = Table(data, colWidths=[largeur * cm])
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    for i, (_, _, couleur) in enumerate(boites):
        r = 2 * i
        style += [("BACKGROUND", (0, r), (0, r), couleur), ("BOX", (0, r), (0, r), 0.6, BLEU),
                  ("TOPPADDING", (0, r), (0, r), 6), ("BOTTOMPADDING", (0, r), (0, r), 6)]
    t.setStyle(TableStyle(style))
    S.append(t)
    S.append(Spacer(1, 10))


def figure(nom, legende, largeur=15.5):
    path = FIG / f"{nom}.png"
    if path.exists():
        img = Image(str(path))
        ratio = img.imageHeight / img.imageWidth
        img.drawWidth, img.drawHeight = largeur * cm, largeur * cm * ratio
        S.append(KeepTogether([img, Paragraph(legende, st["legende"])]))


# ============================================================================ page de garde
S.append(Spacer(1, 5 * cm))
P("Guide du code", "titre")
S.append(Spacer(1, 0.4 * cm))
P("Comité de recrutement multi-agents :<br/>évaluer un CV face à une offre d'emploi", "sous")
S.append(Spacer(1, 1.2 * cm))
P("École Centrale de Casablanca — Ingénierie Machine Learning &amp; Statistique — Sujet n° 11", "sous")
S.append(Spacer(1, 3 * cm))
P("Document interne au groupe projet : à quoi sert chaque dossier, comment le pipeline s'enchaîne "
  "de A à Z, et quelles notions du cours sont utilisées et où.", "sous")
S.append(PageBreak())

toc = TableOfContents()
toc.levelStyles = [st["toc1"]]
P("Sommaire", "h2")
S.append(toc)
S.append(PageBreak())

# ============================================================================ 1. vue d'ensemble
H1("1. Le projet en une page")
P("<b>Le problème.</b> Un recruteur reçoit une offre d'emploi et des CV. Le projet construit un "
  "<b>comité d'agents</b> qui lit le CV et l'offre (texte, PDF ou Word), note le candidat critère par critère, "
  "puis rend une <b>décision argumentée</b> : <i>Recommandé</i>, <i>À examiner</i>, <i>Non retenu</i> ou "
  "<i>Écarté (véto)</i>. Le site peut aussi <b>classer plusieurs CV</b> pour une même offre.")
P("<b>Les données.</b> Jeu Hugging Face <i>resume-job-description-fit</i> : 8 000 paires (CV, offre) en anglais, "
  "étiquetées <i>No Fit</i> (≈ 50 %), <i>Potential Fit</i> (≈ 25 %) ou <i>Good Fit</i> (≈ 25 %). "
  "Il n'y a que 643 CV et 351 offres distincts : un même CV est associé à plusieurs offres.")
P("<b>L'idée directrice.</b> On combine deux mondes du cours : l'<b>apprentissage automatique</b> "
  "(représenter le texte, apprendre à prédire l'adéquation) et l'<b>aide à la décision multicritère</b> "
  "(AHP pour les poids, TOPSIS pour agréger les notes). Chaque agent reste <b>explicable</b> : il dit ce qu'il a "
  "trouvé (« 4 compétences sur 6 », « 3 ans détectés pour 5 exigés »).")
H2("Le chemin d'un CV, de A à Z")
chaine([
    ("A. Entrée", "CV + offre d'emploi (texte collé, .pdf ou .docx) — <i>texte.lire_fichier</i>", BLEU_CLAIR),
    ("B. Nettoyage et anonymisation", "mots collés séparés ; e-mail, téléphone, âge, genre, situation familiale… "
     "retirés AVANT toute évaluation — <i>texte.nettoyer / anonymiser</i>", BLEU_CLAIR),
    ("C. Extraction de variables", "compétences, soft skills, années d'expérience, diplôme (règles + lexiques) ; "
     "similarités TF-IDF, LSA, embeddings Hugging Face — <i>features.py, representation.py</i>", BLEU_CLAIR),
    ("D. 6 agents évaluateurs", "Technique · Expérience · Formation · Soft skills · Adéquation · Avis prédictif (ML) "
     "→ chacun une note /100 + confiance + arguments — <i>agents/evaluateurs.py</i>", VERT),
    ("E. Coordinateur", "véto → poids AHP → score TOPSIS → seuils calibrés → désaccord avec l'agent ML "
     "→ contrôle anomalies et éthique — <i>agents/coordinateur.py</i>", VERT),
    ("F. Décision", "Recommandé · À examiner · Non retenu · Écarté (véto), avec justification", ORANGE),
])
P("Le pipeline d'<b>entraînement</b> (scripts 00 → 04) apprend tout ce dont ce chemin a besoin "
  "(vocabulaire, modèle, poids, seuils) et l'enregistre dans <font face='Mono'>models/comite.joblib</font>. "
  "Le <b>site web</b> recharge ensuite ce fichier et applique le chemin A → F à chaque CV déposé.")
S.append(PageBreak())

# ============================================================================ 2. démarrer
H1("2. Lancer le projet")
P("Toutes les commandes se lancent depuis la racine du projet <font face='Mono'>Projet_ML_Sujet11/</font>.")
tableau(["Commande", "Ce qu'elle fait", "Durée"], [
    ["<font face='Mono'>pip install -r requirements.txt</font>", "Installe les bibliothèques (scikit-learn, xgboost, "
     "imbalanced-learn, sentence-transformers, shap, streamlit…)", "quelques min"],
    ["<font face='Mono'>python scripts/run_all.py</font>", "Exécute toute la chaîne : étapes 00 → 04 "
     "(téléchargement, données, représentation, modèles, comité)", "≈ 30 min"],
    ["<font face='Mono'>python scripts/03_supervise.py</font>", "Relance une seule étape (chaque script lit les sorties "
     "de l'étape précédente)", "variable"],
    ["<font face='Mono'>streamlit run app/app.py</font>", "Ouvre le site web (utilise le comité déjà entraîné "
     "fourni dans models/)", "immédiat"],
    ["<font face='Mono'>python -m pytest</font>", "Lance les 21 tests unitaires", "≈ 2 min"],
], [5.6, 8.4, 2.0])
P("<b>Règle d'or :</b> toutes les hypothèses (matrice AHP, seuils, variables de chaque agent, taille de la "
  "validation…) sont dans <font face='Mono'>src/recrutement/config.py</font>. Pour changer une hypothèse, on "
  "modifie ce fichier puis on relance <font face='Mono'>run_all.py</font> — jamais de constante en dur ailleurs.",
  "note")

# ============================================================================ 3. dossiers
H1("3. Rôle de chaque dossier")
tableau(["Dossier / fichier", "Contenu et rôle", "Dans Git ?"], [
    ["<b>app/</b>", "<font face='Mono'>app.py</font> : le site Streamlit, 3 onglets — <i>Évaluer un candidat</i> "
     "(1 CV + 1 offre), <i>Classer plusieurs candidats</i> (TOPSIS), <i>Comment ça marche</i> (méthode, résultats, "
     "figures). Il charge <font face='Mono'>models/comite.joblib</font> et ne réentraîne rien. "
     "<font face='Mono'>app/requirements.txt</font> : dépendances allégées pour la mise en ligne.", "oui"],
    ["<b>data/raw/cv_offres/</b>", "Données brutes <font face='Mono'>train.csv</font> (6 241 paires) et "
     "<font face='Mono'>test.csv</font> (1 759 paires), téléchargées par l'étape 00.", "non (66 Mo)"],
    ["<b>data/processed/</b>", "Fichiers intermédiaires régénérés par le pipeline : "
     "<font face='Mono'>train/val/test.pkl</font> (textes nettoyés), "
     "<font face='Mono'>features_*.pkl</font> (variables), <font face='Mono'>cache_embeddings.pkl</font>.", "non"],
    ["<b>data/exemples_demo.csv</b>", "Petit échantillon du Test, proposé comme exemples sur le site en ligne.", "oui"],
    ["<b>data/README.md</b>", "Source, version, licence et traitements des données (à citer dans le rapport).", "oui"],
    ["<b>models/</b>", "<font face='Mono'>comite.joblib</font> : le comité entraîné (utilisé par le site). "
     "<font face='Mono'>modele_final.joblib</font> : meilleur modèle de l'étape 3. "
     "<font face='Mono'>representations.joblib</font> : TF-IDF + LSA. "
     "<font face='Mono'>all-MiniLM-L6-v2/</font> : modèle d'embeddings Hugging Face (copie locale).",
     "seul comite.joblib"],
    ["<b>reports/figures/</b>", "Les 21 figures numérotées <font face='Mono'>01_…</font> à "
     "<font face='Mono'>21_…</font>, dans l'ordre des étapes (à réutiliser dans le rapport et les slides).", "oui"],
    ["<b>reports/resultats/</b>", "Tous les chiffres : tableaux CSV et synthèses JSON préfixés par l'étape "
     "(<font face='Mono'>01_</font> à <font face='Mono'>04_</font>), plus <font face='Mono'>log_run_all.txt</font>, "
     "la trace complète de la dernière exécution.", "oui"],
    ["<b>scripts/</b>", "La démarche pas à pas : <font face='Mono'>00</font> téléchargement → "
     "<font face='Mono'>01</font> données/EDA → <font face='Mono'>02</font> représentation et non supervisé → "
     "<font face='Mono'>03</font> supervisé → <font face='Mono'>04</font> comité MCDM ; "
     "<font face='Mono'>run_all.py</font> les enchaîne. Les scripts orchestrent ; la logique est dans src/.", "oui"],
    ["<b>src/recrutement/</b>", "Le cœur du code : un package Python réutilisable (détaillé en section 4).", "oui"],
    ["<b>tests/</b>", "Tests unitaires pytest : texte, MCDM, données, comité (section 8).", "oui"],
    ["<b>.streamlit/config.toml</b>", "Thème et réglages du site.", "oui"],
    ["<b>DEPLOIEMENT.md</b>", "Procédure de mise en ligne sur Streamlit Community Cloud.", "oui"],
    ["<b>requirements.txt</b>", "Dépendances complètes pour relancer tout le pipeline.", "oui"],
    ["<b>.claude/</b>", "Fichier de l'outil Claude Code (lancement du site). Sans rapport avec le projet : "
     "à retirer avant le rendu.", "oui (à retirer)"],
], [3.6, 10.4, 2.0])

# ============================================================================ 4. package
H1("4. Le package src/recrutement, module par module")
P("Les modules sont listés dans l'ordre où le pipeline les utilise.")
H2("4.1 Socle : configuration, données, texte")
tableau(["Module", "Rôle", "Fonctions / classes clés"], [
    ["config.py", "Toutes les constantes : chemins, étiquettes, modèle d'embeddings, variables de chaque agent, "
     "critères, matrice AHP, seuils de véto et de décision.", "AGENT_FEATURES, CRITERIA, AHP_MATRIX, VETO_QUANTILE, "
     "PRECISION_RECO / PRECISION_REJET"],
    ["data.py", "Charge les CSV, nettoie et anonymise chaque texte une seule fois, crée les identifiants cv_id / "
     "offre_id, découpe <b>par offre</b> en Train (85 %) / Validation (15 %), Test = test officiel.",
     "charger_brut, preparer, decouper (GroupShuffleSplit), sauvegarder / charger"],
    ["texte.py", "Lecture PDF / Word, nettoyage, <b>anonymisation</b> par expressions régulières, extraction de "
     "critères : compétences, niveau de diplôme, années d'expérience (CV) et années exigées (offre).",
     "lire_fichier, nettoyer, anonymiser, competences, niveau_diplome, annees_experience_cv, annees_exigees_offre"],
    ["lexiques.py", "Dictionnaires de 120 compétences techniques et 16 soft skills (nom canonique → variantes "
     "d'écriture), et 5 niveaux de diplôme.", "HARD_SKILLS, SOFT_SKILLS, DEGREES"],
], [2.6, 8.0, 5.4])
H2("4.2 Variables et représentations")
tableau(["Module", "Rôle", "Fonctions / classes clés"], [
    ["features.py", "Pour chaque paire (CV, offre) : 17 variables explicables (couverture des compétences, ratio "
     "d'années, écart de diplôme, similarités, longueurs) + 768 interactions d'embeddings [u × v, |u − v|].",
     "analyser_cv, analyser_offre, comparer, details, construire, construire_une (site)"],
    ["representation.py", "TF-IDF (unigrammes + bigrammes), LSA = SVD tronquée à 100 axes, embeddings "
     "all-MiniLM-L6-v2 (texte découpé en morceaux de 180 mots puis moyenné, avec cache). Similarité cosinus. "
     "Tout est appris sur le Train seulement.", "Representations.fit, similarites, embedding_vec, cosinus"],
    ["preprocessing.py", "Pipeline standardisation → SMOTE → modèle. SMOTE n'agit que sur les plis "
     "d'entraînement : aucune fuite en validation croisée.", "build_pipeline"],
], [2.6, 8.0, 5.4])
H2("4.3 Analyse et apprentissage")
tableau(["Module", "Rôle", "Fonctions / classes clés"], [
    ["eda.py", "Analyse exploratoire du Train : structure des jeux, longueurs, compétences demandées, test de "
     "Kruskal-Wallis entre les 3 étiquettes.", "structure, tests_kruskal, plot_*"],
    ["unsupervised.py", "Variance de la LSA, clustering des CV (K-Means pour k = 2…12 et CAH de Ward, choix de k "
     "par silhouette), mots-clés de chaque famille, détecteur d'anomalies gaussien.",
     "clustering_cv, mots_cles_clusters, GaussianAnomalyDetector"],
    ["supervised.py", "Catalogue des modèles, réglage par GridSearchCV avec StratifiedGroupKFold (5 plis groupés "
     "par offre), métriques, réentraînement final, score attendu = 100·(0,5·P(potentiel) + P(adapté)).",
     "catalogue, regler_et_comparer, metriques, score_attendu, reentrainer"],
    ["explain.py", "Interprétabilité : SHAP global et local, importance par permutation, matrice de confusion et "
     "profil des erreurs. Les 768 colonnes d'embeddings sont regroupées en un seul bloc.",
     "shap_adapte, plot_shap, permutation, erreurs"],
    ["plots.py", "Style commun des figures et sauvegarde dans reports/figures/.", "save"],
], [2.6, 8.0, 5.4])
H2("4.4 Aide à la décision : mcdm/")
tableau(["Module", "Rôle"], [
    ["mcdm/ahp.py", "Classe AHP : vérifie la matrice (positive, réciproque), calcule les poids par le vecteur propre "
     "principal, λmax, CI et CR ; refuse les jugements incohérents (CR ≥ 0,10)."],
    ["mcdm/topsis.py", "TOPSIS, en mode classique (candidats comparés entre eux) ou à <b>référence fixe</b> "
     "(idéal et anti-idéal figés sur le Train, pour noter un candidat seul)."],
    ["mcdm/wsm.py", "Somme pondérée après normalisation min-max : la baseline MCDM."],
    ["mcdm/sensitivity.py", "Fait varier chaque poids de −50 % à +50 % et mesure la stabilité du classement "
     "(Spearman, recouvrement du top-K)."],
], [3.2, 12.8])
H2("4.5 Le comité : agents/")
tableau(["Module", "Rôle"], [
    ["agents/base.py", "Classe abstraite <b>Agent</b> (fit, noter, evaluer) et <b>Avis</b> : note /100, confiance, "
     "points forts, points faibles, texte."],
    ["agents/evaluateurs.py", "<b>AgentExpert</b> (×5) : un barème explicable sur ses seules variables (couverture lissée, barème "
     "d'années ou de diplôme, percentile de similarité), confiance = information disponible, arguments lisibles. <b>AgentPredictif</b> : reprend le modèle "
     "retenu à l'étape 3 (XGBoost), note = score attendu."],
    ["agents/controle.py", "<b>AgentAnomalies</b> : loi gaussienne multivariée sur 5 variables du CV, alerte si "
     "densité trop faible ou CV très court. <b>AgentEthique</b> : liste les informations retirées et fait le "
     "<b>test contrefactuel</b> (on ajoute genre / âge / situation familiale, les notes ne doivent pas bouger)."],
    ["agents/coordinateur.py", "<b>Coordinateur</b> : entraîne les agents (fit), calibre les seuils sur la "
     "Validation (calibrer), applique la règle de décision (decider), produit le rapport d'un candidat "
     "(evaluer) ou le classement de plusieurs (classer)."],
], [3.6, 12.4])

# ============================================================================ 5. pipeline
S.append(PageBreak())
H1("5. Le pipeline de A à Z")
P("Chaque étape est un script qui lit les sorties de la précédente. "
  "<font face='Mono'>run_all.py</font> les exécute dans l'ordre.")
chaine([
    ("00 · Téléchargement", "données CSV (version figée) + modèle d'embeddings", BLEU_CLAIR),
    ("01 · Données & EDA", "nettoyage, anonymisation, découpage par offre, extraction, Kruskal-Wallis", BLEU_CLAIR),
    ("02 · Représentation & non supervisé", "TF-IDF, LSA, embeddings, variables, clustering des CV", BLEU_CLAIR),
    ("03 · Supervisé", "7 modèles × 2 jeux de variables, choix, test unique, SHAP", VERT),
    ("04 · Comité MCDM", "agents, AHP, TOPSIS vs WSM, seuils, éthique, sensibilité → comite.joblib", VERT),
    ("Site web", "streamlit run app/app.py", ORANGE),
], largeur=12)

H2("Étape 00 — scripts/00_telecharger_donnees.py")
puces(["Télécharge <font face='Mono'>train.csv</font> et <font face='Mono'>test.csv</font> depuis Hugging Face à un "
       "<b>commit figé</b> (reproductibilité), et le modèle <font face='Mono'>all-MiniLM-L6-v2</font> (88 Mo).",
       "Ne retélécharge rien si les fichiers sont déjà présents."])

H2("Étape 01 — scripts/01_donnees_eda.py")
puces(["Charge les données brutes, compte valeurs manquantes et doublons (1 doublon retiré).",
       "<b>Nettoie et anonymise</b> chaque CV et chaque offre (data.preparer).",
       "<b>Découpe par offre</b> : Test = test officiel (71 offres) ; le train officiel est séparé en Train et "
       "Validation (42 offres). Le script vérifie qu'aucune offre n'est partagée entre les jeux.",
       "Extrait les critères par règles sur le Train et mesure le taux de réussite de l'extraction.",
       "Test de <b>Kruskal-Wallis</b> : chaque variable a-t-elle une distribution différente selon l'étiquette ?",
       "Sorties : <font face='Mono'>data/processed/{train,val,test}.pkl</font>, figures 01–03, résultats "
       "01_structure, 01_tests_kruskal, 01_qualite_extraction."])

H2("Étape 02 — scripts/02_representation_non_supervise.py")
puces(["Apprend TF-IDF et LSA (100 axes) sur les textes du Train, encode les textes en embeddings.",
       "Construit la table de variables de chaque jeu : 17 variables explicables + 768 interactions d'embeddings.",
       "Compare les trois représentations par l'AUC de leur similarité CV / offre (sur la Validation).",
       "Clustering des CV : K-Means (k de 2 à 12) et CAH, indices silhouette, Davies-Bouldin, Calinski-Harabasz "
       "→ 12 familles de métiers ; accord K-Means / CAH mesuré par l'ARI.",
       "Sorties : <font face='Mono'>models/representations.joblib</font>, "
       "<font face='Mono'>features_{train,val,test}.pkl</font>, figures 04–08, résultats 02_*."])

H2("Étape 03 — scripts/03_supervise.py")
puces(["Deux jeux de variables : <b>A</b> = 17 explicables ; <b>B</b> = A + 768 interactions d'embeddings.",
       "Jeu A : baseline naïve, régression softmax (baseline), arbre, forêt aléatoire, Gradient Boosting, XGBoost. "
       "Jeu B : softmax régularisée et XGBoost.",
       "Chaque modèle est réglé par <b>GridSearchCV</b> avec validation croisée <b>groupée par offre</b> "
       "(5 plis) et SMOTE dans le pipeline ; il est ensuite mesuré sur la Validation.",
       "Choix du modèle sur l'AUC de validation croisée → <b>XGBoost sur le jeu B</b> "
       "(max_depth = 4, learning_rate = 0,1), enregistré dans <font face='Mono'>03_modele_retenu.json</font>.",
       "Réentraînement sur Train + Validation, <b>une seule</b> évaluation sur le Test, courbe d'apprentissage.",
       "Interprétabilité : SHAP global et local, permutation, matrice de confusion, analyse des erreurs.",
       "Sorties : <font face='Mono'>models/modele_final.joblib</font>, figures 09–16, résultats 03_*."])

H2("Étape 04 — scripts/04_comite_mcdm.py")
puces(["Entraîne les agents, puis choisit sur la <b>Validation</b> l'importance p de l'avis prédictif dans la "
       "matrice <b>AHP</b> (p de 1 à 5, AUC du score TOPSIS) → p = 5, CR = 0,022.",
       "Les agents et l'agent Anomalies apprennent sur le <b>Train</b> ; seuils de véto "
       "(5e percentile des « Good Fit » du Train sur Technique et Adéquation).",
       "<b>Calibre</b> les seuils de décision sur la <b>Validation</b> : « Recommandé » si ≥ 70 % de vrais "
       "adéquats au-dessus, « Non retenu » si ≥ 65 % de vrais non adaptés en dessous.",
       "Évalue sur le <b>Test</b> : TOPSIS contre WSM et contre chaque agent seul (AUC, Spearman, NDCG@5 et "
       "précision top-3 par offre) ; tableau décisions / réalité.",
       "Test éthique contrefactuel, analyse de sensibilité des poids.",
       "Sorties : <font face='Mono'>models/comite.joblib</font>, figures 17–21, résultats 04_*."])

H2("Le site web — app/app.py")
puces(["Charge <font face='Mono'>comite.joblib</font> (mis en cache) ; lit les fichiers déposés avec texte.lire_fichier.",
       "<b>Évaluer</b> : appelle Coordinateur.evaluer → avis de chaque agent, radar des notes, score TOPSIS et WSM, "
       "décision et justification, contrôle qualité et éthique.",
       "<b>Classer</b> : appelle Coordinateur.classer → classement TOPSIS des CV pour une offre. L'utilisateur peut "
       "saisir ses propres priorités : une nouvelle matrice AHP est alors calculée."])

# ============================================================================ 6. comité
S.append(PageBreak())
H1("6. Le comité multi-agents en détail")
H2("Les agents")
tableau(["Agent", "Ce qu'il observe", "Comment il note"], [
    ["Compétences techniques", "couverture des compétences de l'offre, nb de compétences communes, nb dans le CV",
     "couverture lissée : 100·(trouvées + 0,5) / (demandées + 1)"],
    ["Expérience", "années détectées, ratio années CV / exigées, exigence connue ou non", "barème : 80 à l'exigence, 100 à 1,5×"],
    ["Formation", "niveau de diplôme du CV, écart avec le niveau exigé", "barème : 80 au niveau, +10 / −25 par niveau"],
    ["Soft skills", "couverture des savoir-être demandés", "couverture lissée"],
    ["Adéquation au poste", "similarités embeddings, LSA, TF-IDF", "percentile parmi les paires du Train (1 à 99)"],
    ["Avis prédictif (ML)", "les 785 variables", "XGBoost de l'étape 3 : score attendu"],
    ["Contrôle qualité", "longueur, nb de compétences, années, diplôme du CV", "loi gaussienne : alerte, pas de note"],
    ["Éthique", "le CV brut", "liste des infos retirées + test contrefactuel"],
], [3.6, 7.4, 5.0])
P("Chaque expert note <b>ce que son critère mesure</b>. Une première version lui faisait apprendre à prédire "
  "l'étiquette (régression logistique) : comme diplôme et soft skills n'ont aucun lien avec l'étiquette dans ces "
  "données (Kruskal-Wallis, p &gt; 0,3), ces agents donnaient ~50/100 à tout le monde. Le poids prédictif de "
  "chaque critère est maintenant porté par l'AHP et par l'agent ML. La <b>confiance</b> mesure l'information "
  "disponible : l'offre fixe-t-elle une exigence, le CV contient-il l'élément ?")
H2("La règle de décision du coordinateur (dans cet ordre)")
tableau(["#", "Règle", "Résultat"], [
    ["1", "Note Technique ou Adéquation sous son seuil de véto", "Écarté (véto)"],
    ["2", "Score TOPSIS (poids AHP, référence = Train, sur 100) ≥ seuil de recommandation (35,2)", "Recommandé*"],
    ["3", "Score entre le seuil de rejet et le seuil de recommandation (zone vide avec les poids retenus : les deux seuils valent 35,2)", "À examiner"],
    ["4", "Score < seuil de rejet", "Non retenu*"],
    ["5", "* mais l'agent prédictif contredit avec une probabilité ≥ 0,60", "À examiner (désaccord)"],
    ["6", "* mais le contrôle qualité signale un dossier atypique", "À examiner"],
], [0.8, 11.2, 4.0])
H2("Poids AHP retenus")
tableau(["Critère", "Poids"], [
    ["Avis prédictif (ML)", "55,9 %"], ["Compétences techniques", "13,7 %"], ["Adéquation au poste", "13,7 %"],
    ["Expérience", "8,0 %"], ["Soft skills", "5,1 %"], ["Formation", "3,6 %"],
    ["Cohérence : λmax = 6,139 ; CI = 0,028 ; CR = 0,022 (&lt; 0,10 : cohérent)", ""],
    ["Choix de p sur la Validation : AUC 0,689 (p = 1) · 0,735 (2) · 0,751 (3) · 0,756 (4) · 0,758 (5)", ""],
], [10, 3])

# ============================================================================ 7. cours
S.append(PageBreak())
H1("7. Les notions du cours utilisées, et où")
P("Tableau à garder sous la main pour le rapport et l'oral : chaque notion, l'endroit exact du code, et pourquoi.")
H2("Cours 1 — Préparation des données et apprentissage supervisé")
tableau(["Notion", "Où dans le code", "Pourquoi / comment"], [
    ["Three-Way Holdout (Train / Validation / Test)", "data.decouper, scripts 01, 03, 04",
     "Train pour apprendre, Validation pour choisir (modèle, seuils), Test mesuré une seule fois."],
    ["Découpage groupé (pas de fuite)", "GroupShuffleSplit, StratifiedGroupKFold",
     "Un CV apparaît dans plusieurs paires : on découpe par offre, le Test ne contient que des postes jamais vus."],
    ["Standardisation", "preprocessing.build_pipeline (StandardScaler)",
     "Mettre les variables à la même échelle (indispensable pour la régression logistique)."],
    ["Déséquilibre des classes : SMOTE", "preprocessing.build_pipeline",
     "Classe « No Fit » ≈ 50 % : SMOTE crée des exemples synthétiques, dans les plis d'entraînement seulement."],
    ["Validation croisée k plis + recherche sur grille", "supervised.regler_et_comparer (GridSearchCV, 5 plis)",
     "Régler les hyperparamètres sans toucher à la Validation ni au Test."],
    ["Baseline naïve et régression softmax", "supervised.catalogue",
     "Points de comparaison : classe majoritaire, puis logistique multinomiale."],
    ["Arbre, forêt aléatoire, Gradient Boosting, XGBoost", "supervised.catalogue",
     "Modèles avancés non linéaires ; XGBoost est retenu."],
    ["Métriques : AUC, F1 macro, accuracy équilibrée", "supervised.metriques",
     "AUC macro « un contre tous » adaptée aux 3 classes déséquilibrées ; F1 macro pour chaque classe."],
    ["Courbe d'apprentissage, surapprentissage", "script 03 (figure 10)",
     "AUC Train ≈ 1,00 contre ≈ 0,68 en validation croisée : surapprentissage identifié."],
    ["Interprétabilité : SHAP, permutation, erreurs", "explain.py (figures 12–16)",
     "Les trois approches demandées : contribution des variables, perte d'AUC, matrice de confusion."],
    ["Choix sur la Validation (poids AHP)", "scripts/04_comite_mcdm.py, config.ahp_matrix",
     "Seule l'importance de l'avis prédictif est réglée, sur la Validation, jamais sur le Test."],
], [4.0, 4.6, 7.4])
H2("Cours 2 — Apprentissage non supervisé")
tableau(["Notion", "Où dans le code", "Pourquoi / comment"], [
    ["ACP / réduction de dimension", "representation.py (LSA = TruncatedSVD), unsupervised.plot_lsa_variance",
     "La LSA est l'ACP appliquée au texte : 100 « thèmes » latents, éboulis de variance (figure 04)."],
    ["K-Means", "unsupervised.clustering_cv", "Familles de CV ; choix de k par la méthode du coude et la silhouette."],
    ["CAH (Ward) et dendrogramme", "unsupervised.clustering_cv, plot_clustering",
     "Second clustering pour confirmer K-Means (ARI = 0,65)."],
    ["Indices de qualité", "silhouette, Davies-Bouldin, Calinski-Harabasz", "Comparer les valeurs de k (figure 05)."],
    ["Détection d'anomalies gaussienne", "unsupervised.GaussianAnomalyDetector, agents/controle.AgentAnomalies",
     "μ et Σ estimés sur le Train ; anomalie si p(x) &lt; ε (quantile 2 %)."],
], [4.0, 4.6, 7.4])
H2("Statistique, texte et consigne du sujet")
tableau(["Notion", "Où dans le code", "Pourquoi / comment"], [
    ["Test de Kruskal-Wallis", "eda.tests_kruskal", "Comparer 3 groupes sans hypothèse de normalité."],
    ["TF-IDF et similarité cosinus", "representation.py", "Représentation de base du texte."],
    ["Embeddings Hugging Face (consigne)", "representation.embedding_vec (all-MiniLM-L6-v2)",
     "Rapprocher des textes de même sens sans mots communs."],
    ["Système multi-agents (sujet 11)", "agents/", "Évaluateurs, contrôle, coordinateur."],
    ["AHP", "mcdm/ahp.py", "Poids des critères à partir de comparaisons par paires, contrôle de cohérence."],
    ["TOPSIS et WSM", "mcdm/topsis.py, mcdm/wsm.py", "Agréger les 6 notes ; WSM sert de baseline."],
    ["Analyse de sensibilité", "mcdm/sensitivity.py", "Robustesse du classement aux poids (figure 21)."],
    ["Éthique et équité", "texte.anonymiser, agents/controle.AgentEthique",
     "Anonymisation avant évaluation + test contrefactuel (30/30 réussis)."],
], [4.0, 4.6, 7.4])

# ============================================================================ 8. modèles et formules
S.append(PageBreak())
H1("8. Les modèles et leurs formules")
H2("Représentation du texte")
puces(["<b>TF-IDF</b> : tfidf(t, d) = tf(t, d) · log(N / df(t)). Un mot pèse lourd s'il est fréquent dans le "
       "document et rare dans le corpus. Réglages : unigrammes et bigrammes, 30 000 termes max, stop-words anglais.",
       "<b>LSA</b> : SVD tronquée de la matrice TF-IDF, X ≈ U<sub>k</sub> Σ<sub>k</sub> V<sub>k</sub><super>T</super> "
       "avec k = 100 (28 % de la variance).",
       "<b>Embeddings</b> : réseau pré-entraîné <i>all-MiniLM-L6-v2</i>, 384 dimensions. Le modèle lit au plus "
       "~256 jetons : le texte est découpé en morceaux de 180 mots, et on fait la moyenne des vecteurs.",
       "<b>Similarité cosinus</b> : cos(u, v) = u·v / (‖u‖ ‖v‖).",
       "<b>Interactions</b> pour le modèle ML : [u × v, |u − v|] (produit terme à terme et écart absolu), "
       "soit 2 × 384 = 768 variables."])
H2("Modèles supervisés")
puces(["<b>Régression softmax</b> : P(y = k | x) = exp(w<sub>k</sub>·x) / Σ<sub>j</sub> exp(w<sub>j</sub>·x).",
       "<b>XGBoost</b> : somme d'arbres ajoutés un à un, chacun corrige les erreurs des précédents "
       "(gradient boosting régularisé) ; 300 arbres, sous-échantillonnage des lignes (80 %) et des colonnes (50 %).",
       "<b>Score attendu</b> de l'agent prédictif : 100 · (0,5 · P(potentiel) + 1 · P(adapté))."])
H2("Aide à la décision")
puces(["<b>AHP</b> : A·w = λmax·w ; CI = (λmax − n) / (n − 1) ; CR = CI / RI(n), avec RI(6) = 1,24. "
       "Jugements acceptés si CR &lt; 0,10.",
       "<b>TOPSIS</b> : r<sub>ij</sub> = x<sub>ij</sub> / √(Σ<sub>i</sub> x<sub>ij</sub><super>2</super>) ; "
       "v<sub>ij</sub> = w<sub>j</sub> r<sub>ij</sub> ; distances D<super>+</super> à l'idéal et "
       "D<super>−</super> à l'anti-idéal ; score C = D<super>−</super> / (D<super>+</super> + D<super>−</super>). "
       "En mode « référence fixe », idéal et anti-idéal sont figés sur le Train : la note d'un candidat seul "
       "est comparable d'une offre à l'autre.",
       "<b>WSM</b> : normalisation min-max puis S = Σ w<sub>j</sub> r<sub>j</sub>. Méthode compensatoire : une "
       "très bonne note peut masquer une très mauvaise, d'où l'intérêt de TOPSIS et du véto.",
       "<b>Anomalies</b> : p(x) = N(x ; μ, Σ) sur les variables standardisées ; anomalie si log p(x) &lt; log ε."])

# ============================================================================ 9. résultats
S.append(PageBreak())
H1("9. Résultats clés (pour le rapport)")
H2("Représentations du texte (Validation)")
tableau(["Représentation", "AUC adéquat vs non", "Spearman"], [
    ["TF-IDF (baseline)", "0,656", "0,216"], ["LSA", "0,638", "0,217"], ["Embeddings Hugging Face", "0,660", "0,242"],
], [7, 4.5, 4.5])
H2("Modèles supervisés (Test : 1 759 paires, 71 offres jamais vues)")
tableau(["Modèle", "AUC macro", "AUC adéquat vs non", "F1 macro"], [
    ["Régression softmax (baseline), 17 variables", "0,595", "0,633", "0,395"],
    ["<b>XGBoost, 17 variables + interactions d'embeddings</b>", "<b>0,688</b>", "<b>0,729</b>", "<b>0,428</b>"],
], [8, 2.6, 3, 2.4])
H2("Comité (Test)")
tableau(["Méthode", "AUC adéquat vs non", "NDCG@5 par offre"], [
    ["<b>TOPSIS (comité)</b>", "<b>0,717</b>", "0,660"], ["WSM (baseline MCDM)", "0,702", "<b>0,666</b>"],
    ["Meilleur expert seul (Adéquation)", "0,614", "0,599"], ["Avis prédictif (ML) seul", "0,727", "0,644"],
], [8, 4, 4])
puces(["TOPSIS bat WSM sur l'AUC (WSM légèrement devant sur le NDCG@5) et dépasse nettement chaque expert seul.",
       "Pour classer les candidats d'une même offre (NDCG@5), le comité fait mieux que le ML seul.",
       "L'avis prédictif pèse 56 % : le score du comité dépend surtout de l'agent ML, les experts expliquent.",
       "Décisions : 70 % des « Recommandés » sont réellement adéquats ; 61 % des « Non retenus » et 64 % des "
       "« Écartés (véto) » ne sont pas adaptés.",
       "Éthique : 30 tests contrefactuels sur 30 réussis (écart maximal 0,0 point)."])
figure("20_comparaison_methodes", "Figure 20 — comparaison des méthodes d'agrégation sur le Test.", 14)

# ============================================================================ 10. tests + modifier
S.append(PageBreak())
H1("10. Tests et modifications courantes")
H2("Les tests unitaires (python -m pytest)")
tableau(["Fichier", "Ce qui est vérifié"], [
    ["tests/test_texte.py", "nettoyage des mots collés, anonymisation, détection des compétences, des années et du "
     "diplôme, calcul de la couverture"],
    ["tests/test_mcdm.py", "AHP cohérent / incohérent / non réciproque, TOPSIS place une alternative dominante en "
     "premier, bornes du WSM, sensibilité nulle sans variation"],
    ["tests/test_donnees.py", "aucune offre partagée entre les jeux, tailles et étiquettes, textes anonymisés"],
    ["tests/test_agents.py", "rapport complet, un CV pertinent mieux noté qu'un hors-sujet, contrefactuel, "
     "classement de plusieurs CV, refus d'une matrice AHP incohérente"],
], [4, 12])
H2("Je veux…")
tableau(["Objectif", "Où intervenir", "Puis"], [
    ["changer l'importance des critères", "config.AHP_MATRIX (garder la réciprocité, CR &lt; 0,10)", "relancer l'étape 04"],
    ["ajouter une compétence reconnue", "lexiques.HARD_SKILLS ou SOFT_SKILLS", "relancer 01 → 04"],
    ["changer les seuils de décision", "config.PRECISION_RECO, PRECISION_REJET, VETO_QUANTILE", "relancer l'étape 04"],
    ["donner d'autres variables à un agent", "config.AGENT_FEATURES", "relancer l'étape 04"],
    ["tester un autre modèle ML", "supervised.catalogue", "relancer 03 puis 04"],
    ["modifier le site", "app/app.py", "streamlit run app/app.py"],
], [4.5, 7.5, 4])

# ============================================================================ 11. limites
H1("11. Points d'attention pour l'oral")
puces(["<b>Difficulté du problème</b> : les classes « potentiel » et « adapté » sont très proches ; F1 macro ≈ 0,43. "
       "Le système est un outil d'aide au tri, la décision finale reste humaine (zone « À examiner »).",
       "<b>Poids dominés par le ML</b> : l'avis prédictif pèse 56 % (p = 5, borne de la grille testée). "
       "Le comité reste explicable critère par critère, mais son score dépend surtout de l'agent ML.",
       "<b>Surapprentissage de XGBoost</b> : AUC ≈ 1,00 en entraînement contre ≈ 0,68 en validation croisée ; "
       "la généralisation reste stable, une régularisation plus forte serait une piste.",
       "<b>Protocole</b> : la Validation ne compte que 42 offres, donc le modèle est choisi sur la validation "
       "croisée (238 offres). Ce critère a été fixé après une première exécution, et un essai exploratoire a été "
       "mesuré sur le Test : petite entorse, signalée par transparence.",
       "<b>Données</b> : en anglais, sans licence déclarée, sans attribut démographique (pas d'audit d'équité par "
       "groupe, seulement des tests contrefactuels). Les noms propres ne sont pas anonymisés.",
       "<b>Lexiques</b> : ils couvrent les métiers du jeu de données ; un métier très différent serait mal analysé."])

doc = Doc(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
          title="Guide du code — Sujet 11", author="Groupe projet Sujet 11")
doc.multiBuild(S, onLaterPages=pied, onFirstPage=lambda c, d: None)
print(OUT)
