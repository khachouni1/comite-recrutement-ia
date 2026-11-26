"""
Agents ÉVALUATEURS : chacun note le candidat sur UN critère, à partir de ses propres variables.

┌──────────────────────┬─────────────────────────────────────────────┬───────────────────────────────────┐
│ Agent                │ Ce qu'il observe (extrait du texte)         │ Comment il note                   │
├──────────────────────┼─────────────────────────────────────────────┼───────────────────────────────────┤
│ Compétences techn.   │ compétences de l'offre retrouvées dans le CV│ couverture lissée                 │
│ Expérience           │ années détectées / années exigées           │ barème sur le ratio d'années      │
│ Formation            │ diplôme détecté / diplôme exigé             │ barème sur l'écart de niveau      │
│ Soft skills          │ savoir-être demandés retrouvés dans le CV   │ couverture lissée                 │
│ Adéquation au poste  │ similarités TF-IDF, LSA, embeddings         │ percentile parmi les CV du Train  │
│ Prédictif (ML)       │ toutes les variables                        │ meilleur modèle de l'étape 3      │
└──────────────────────┴─────────────────────────────────────────────┴───────────────────────────────────┘

Pourquoi des barèmes et non une régression logistique par agent ?
Une première version faisait apprendre à chaque expert  P(adéquat | ses variables). Or, dans ces données,
le diplôme et les soft skills n'ont aucun lien avec l'étiquette (Kruskal-Wallis, p > 0.3) : la régression
retombait sur le taux de base et donnait ~50/100 à TOUS les candidats (écart-type < 2 points), parfois avec
des signes absurdes (plus de diplôme -> note plus basse). Un expert doit noter CE QUE SON CRITÈRE MESURE ;
le poids prédictif de chaque critère est porté par l'AHP, et la mémoire des décisions passées par l'agent ML.

La CONFIANCE d'un expert mesure l'information dont il dispose (l'offre fixe-t-elle une exigence ? le CV
contient-il l'élément ?), et non la distance de sa note à 50.
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone

from .. import config as C
from ..lexiques import DEGREE_NAMES
from ..preprocessing import build_pipeline
from ..supervised import catalogue, score_attendu
from .base import Agent, Avis


def _verdict(note: float) -> str:
    return ("très favorable" if note >= 75 else "favorable" if note >= 55
            else "réservé" if note >= 35 else "défavorable")


def _lissee(n_trouves, n_demandes, a_priori: float = 1.0) -> np.ndarray:
    """Couverture lissée vers 50 % : 1 compétence sur 1 -> 75, 5 sur 5 -> 92, rien de demandé -> 50."""
    n_trouves, n_demandes = np.asarray(n_trouves, float), np.asarray(n_demandes, float)
    return 100 * (n_trouves + 0.5 * a_priori) / (n_demandes + a_priori)


def _note_experience(annees, ratio, exigence_connue) -> np.ndarray:
    annees, ratio, connue = (np.asarray(v, float) for v in (annees, ratio, exigence_connue))
    # exigence connue : 80 points au ratio 1 (exigence tout juste atteinte), 100 points à 1,5 fois l'exigence
    exige = np.where(ratio < 1, 80 * ratio, 80 + 20 * np.minimum((ratio - 1) / 0.5, 1))
    exige = np.where(annees > 0, exige, 25)          # rien détecté : extraction possiblement ratée -> prudence
    libre = np.where(annees > 0, 50 + 30 * np.minimum(annees, 10) / 10, 50)  # pas d'exigence : 50 à 80
    return np.where(connue > 0, exige, libre)


def _note_formation(diplome, ecart, exigence_connue) -> np.ndarray:
    dc, e, connue = (np.asarray(v, float) for v in (diplome, ecart, exigence_connue))
    exige = np.where(e >= 0, 80 + 10 * np.minimum(e, 2), np.maximum(10, 60 + 25 * e))
    exige = np.where(dc > 0, exige, 35)               # exigence connue mais aucun diplôme détecté
    libre = np.where(dc > 0, 45 + 8 * dc, 50)         # pas d'exigence : un diplôme plus élevé reste un atout
    return np.where(connue > 0, exige, libre)


class AgentExpert(Agent):
    VARIABLES_EN_PLUS = {"score_technique": ["n_hard_offre"], "score_soft_skills": ["n_soft_offre"]}
    REGLES = {
        "score_technique": "couverture lissée des compétences demandées",
        "score_experience": "barème : 80 pts à l'exigence atteinte, 100 pts à 1,5 fois l'exigence",
        "score_formation": "barème : 80 pts au niveau exigé, +10 par niveau au-dessus, −25 par niveau en dessous",
        "score_soft_skills": "couverture lissée des savoir-être demandés",
        "score_adequation": "percentile de la similarité CV / offre parmi les paires du Train",
    }

    def __init__(self, critere: str):
        self.critere = critere
        self.nom = C.CRITERIA_LABELS[critere]
        self.variables = C.AGENT_FEATURES[critere] + self.VARIABLES_EN_PLUS.get(critere, [])
        self.regle = self.REGLES[critere]

    def fit(self, feats: pd.DataFrame, y: pd.Series | None = None) -> "AgentExpert":
        """Seul l'agent Adéquation apprend : la distribution des similarités sur le Train (sa référence)."""
        if self.critere == "score_adequation":
            sims = feats[self.variables].astype(float)
            self.moyenne_, self.ecart_ = sims.mean(), sims.std().replace(0, 1)
            self.reference_ = np.sort(self._similarite(feats))
        return self

    def _similarite(self, feats: pd.DataFrame) -> np.ndarray:
        """Moyenne des trois similarités standardisées (chaque mesure compte autant)."""
        return ((feats[self.variables].astype(float) - self.moyenne_) / self.ecart_).mean(axis=1).to_numpy()

    def noter(self, feats: pd.DataFrame) -> np.ndarray:
        f, c = feats, self.critere
        if c == "score_technique":
            return _lissee(f["n_hard_communs"], f["n_hard_offre"])
        if c == "score_soft_skills":
            return _lissee(f["n_soft_communs"], f["n_soft_offre"])
        if c == "score_experience":
            return _note_experience(f["annees_cv"], f["ratio_annees"], f["exigence_annees_connue"])
        if c == "score_formation":
            return _note_formation(f["diplome_cv"], f["ecart_diplome"], f["exigence_diplome_connue"])
        # adéquation : rang parmi les paires du Train, borné à [1, 99] (pas de 0 ni de 100 « absolus »)
        rang = np.searchsorted(self.reference_, self._similarite(f), side="right") / len(self.reference_)
        return np.clip(100 * rang, 1, 99)

    def confiance_info(self, f: pd.Series, note: float) -> float:
        """Part d'information disponible pour juger (0 à 1)."""
        c = self.critere
        if c == "score_technique":
            return round(min(1.0, f["n_hard_offre"] / 5) if f["n_hard_offre"] else 0.2, 3)
        if c == "score_soft_skills":
            return round(min(1.0, f["n_soft_offre"] / 3) if f["n_soft_offre"] else 0.2, 3)
        if c in ("score_experience", "score_formation"):
            exige, present = ((f["exigence_annees_connue"], f["annees_cv"] > 0) if c == "score_experience"
                              else (f["exigence_diplome_connue"], f["diplome_cv"] > 0))
            return {2: 0.9, 1: 0.5, 0: 0.2}[int(bool(exige)) + int(bool(present))]
        return round(0.5 + 0.5 * abs(note / 50 - 1), 3)   # adéquation : avis tranché loin de la médiane

    def evaluer(self, feats: pd.DataFrame, details: dict) -> Avis:
        note = float(self.noter(feats)[0])
        f = feats.iloc[0]
        forts, faibles, texte = self._arguments(f, details)
        return Avis(self.nom, self.critere, round(note, 1), self.confiance_info(f, note), forts, faibles,
                    f"Avis {_verdict(note)} ({note:.0f}/100). {texte}".strip())

    # arguments propres à chaque critère, lisibles par un recruteur
    def _arguments(self, f: pd.Series, d: dict):
        c = self.critere
        if c == "score_technique":
            forts, faibles = d["hard_trouvees"], d["hard_manquantes"]
            n_req = len(forts) + len(faibles)
            texte = (f"{len(forts)} compétence(s) demandée(s) sur {n_req} retrouvée(s) dans le CV."
                     if n_req else "L'offre ne cite pas de compétence technique reconnue.")
            return forts, faibles, texte
        if c == "score_soft_skills":
            forts, faibles = d["soft_trouvees"], d["soft_manquantes"]
            n_req = len(forts) + len(faibles)
            return forts, faibles, (f"{len(forts)} savoir-être demandé(s) sur {n_req} mis en avant dans le CV."
                                    if n_req else "L'offre ne précise pas de savoir-être.")
        if c == "score_experience":
            a, req = d["annees_cv"], d["annees_exigees"]
            if req is None:
                return ([f"{a:.0f} ans d'expérience détectés"] if a else []), [], \
                    f"{a:.0f} an(s) d'expérience détecté(s) ; l'offre ne fixe pas de minimum."
            ok = a >= req
            msg = f"{a:.0f} an(s) détecté(s) pour {req:.0f} exigé(s)."
            return ([msg] if ok else []), ([] if ok else [msg]), msg
        if c == "score_formation":
            dc, dr = d["diplome_cv"], d["diplome_exige"]
            msg = f"Diplôme détecté : {DEGREE_NAMES[dc]} ; exigé : {DEGREE_NAMES[dr]}."
            ok = dr == 0 or dc >= dr
            return ([msg] if ok and dc else []), ([] if ok else [msg]), msg
        # adéquation
        sim = f["sim_embedding"]
        msg = f"Similarité sémantique CV / offre = {sim:.2f}."
        return ([msg] if sim >= 0.5 else []), ([msg] if sim < 0.3 else []), msg


class AgentPredictif(Agent):
    """
    Reprend le modèle et les hyperparamètres retenus à l'étape 3, ré-entraîné sur le Train seul.
    Il note le 6e critère (« avis prédictif ») : la mémoire des décisions passées.
    """
    nom, critere = "Avis prédictif (ML)", "score_predictif"

    def __init__(self):
        path = C.RESULTS_DIR / "03_modele_retenu.json"
        if not path.exists():
            raise FileNotFoundError("Exécutez d'abord  python scripts/03_supervise.py")
        self.config = json.loads(path.read_text(encoding="utf-8"))
        self.variables = self.config["variables"]

    def fit(self, feats: pd.DataFrame, y: pd.Series) -> "AgentPredictif":
        model, _ = catalogue(riche=len(self.variables) > 50)[self.config["modele"]]
        model = clone(model).set_params(**self.config["hyperparametres"])
        self.modele = build_pipeline(model).fit(feats[self.variables], y)
        return self

    def probas(self, feats: pd.DataFrame) -> np.ndarray:
        return self.modele.predict_proba(feats[self.variables])

    def noter(self, feats: pd.DataFrame) -> np.ndarray:
        return score_attendu(self.probas(feats))

    def evaluer(self, feats: pd.DataFrame, details: dict | None = None) -> Avis:
        p = self.probas(feats)[0]
        note = float(score_attendu(p[None, :])[0])
        texte = (f"D'après les décisions passées : {p[2]:.0%} adapté, {p[1]:.0%} potentiel, "
                 f"{p[0]:.0%} non adapté (score attendu {note:.0f}/100).")
        return Avis(self.nom, self.critere, round(note, 1), round(float(p.max()), 3), texte=texte,
                    details={"probas": {C.LABELS[k]: round(float(v), 3) for k, v in enumerate(p)}})


def evaluateurs() -> dict:
    """Les 6 agents notateurs, dans l'ordre des critères : 5 experts explicables + l'agent prédictif."""
    agents = {c: AgentExpert(c) for c in C.AGENT_FEATURES}
    agents["score_predictif"] = AgentPredictif()
    return agents
