# Comité de recrutement multi-agents : évaluer un CV face à une offre d'emploi

**École Centrale de Casablanca — Ingénierie Machine Learning & Statistique — Sujet n° 11**

> *Système multi-agents fondé sur les méthodes MCDM pour l'aide à la sélection de candidats en entreprise.*

## Ce que fait le projet

Un **site web** reçoit une **offre d'emploi** et un **CV** (texte, PDF ou Word). Un comité d'agents évalue le candidat
critère par critère, puis rend une décision argumentée :

```
 CV + offre ──► nettoyage + ANONYMISATION ──► extraction des critères + similarités textuelles
                                                         │
     ┌──────────────────── 6 AGENTS ÉVALUATEURS (note /100 + confiance + arguments) ─────────────────────┐
     │ 🛠️ Technique │ 📈 Expérience │ 🎓 Formation │ 🤝 Soft skills │ 🎯 Adéquation │ 🤖 Avis prédictif (ML) │
     └───────────────────────────────────────────┬─────────────────────────────────────────────────────┘
                                                 ▼
     COORDINATEUR : véto ▸ poids AHP (CR < 0.10) ▸ score TOPSIS (baseline : WSM) ▸ seuils calibrés
                    ▸ désaccord avec l'agent prédictif → « À examiner » ▸ contrôles (anomalies, éthique)
                                                 ▼
               ✅ Recommandé   🟠 À examiner   ❌ Non retenu   ⛔ Écarté (véto)
```

Le site permet aussi de **classer plusieurs CV pour une même offre** avec TOPSIS, et de saisir ses propres priorités.
