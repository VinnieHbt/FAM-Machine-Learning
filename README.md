# Prédiction des retards aériens à J-1

Outil de priorisation du risque de retard, construit sur 3,9 millions de vols opérés entre 20 grands aéroports américains (janvier 2024 – août 2026).

---

# 1. Project Information

- **Project Title:** Prédiction des retards aériens à J-1
- **Group Name:** VMCDL
- **Group Members:**
  - Student 1 – Vincent Habert
  - Student 2 – Deborah Duchange
  - Student 3 – Christine Wang
  - Student 4 – Mathieu Farny
  - Student 5 – Luc Xia
- **Course:** Introduction to Machine Learning – AI in Finance, Université Paris 1 Panthéon-Sorbonne (2026-2027)
- **Instructors:** Nicolas de Roux & Mohamed El Fakir
- **Submission Date:** 05/12/2026

---

# 2. Project Description

Dans nos données, environ un vol sur quatre arrive avec au moins 15 minutes de retard (23,6 % en 2024-2025, 25,4 % en 2026). Ces retards perturbent les correspondances des voyageurs ainsi que l'organisation des compagnies aériennes et des aéroports.

Connaître ce risque **la veille du départ** permettrait :
- aux **compagnies et aéroports** de repérer à l'avance les vols les plus exposés, de renforcer les équipes là où le risque est élevé et de surveiller ces vols en priorité ;
- aux **voyageurs** de mieux anticiper leurs correspondances et leur trajet.

Le projet croise des données historiques de vols (Bureau of Transportation Statistics), les horaires programmés et des **prévisions** météorologiques archivées (modèle GFS, via Open-Meteo) pour estimer le risque de retard à l'arrivée **24 heures avant le départ prévu**. Il s'agit d'une **simulation historique** : les variables sont choisies pour correspondre à ce qui était censé être connu la veille, mais leur disponibilité exacte à J-1 n'est pas entièrement certifiée (voir section 12).

---

# 3. Project Goal

L'objectif est d'estimer, pour chaque vol, la **probabilité qu'il arrive avec au moins 15 minutes de retard**, environ 24 heures avant le départ.

Le modèle doit **classer les vols par niveau de risque** : les vols les plus probablement en retard doivent apparaître en haut du classement. Au-delà d'un seuil choisi, le vol est mis en alerte.

**Périmètre de la prédiction :** elle porte sur les retards à l'arrivée des **vols effectivement opérés**. Les vols annulés ou déroutés sont exclus après coup, faute de retard mesurable. Le modèle ne mesure donc pas le risque global de perturbation d'un vol programmé, et cette exclusion rétrospective est une limite pour un usage opérationnel à J-1.

Une solution réussie :
- fait nettement mieux que le hasard et qu'une simple table de fréquences historiques ;
- reste stable sur une période jamais vue pendant le développement (2026) ;
- est construite pour ne pas utiliser d'information postérieure au moment de la prédiction (pas de fuite de données).

Le modèle estime un risque individuel pour chaque vol, sans pouvoir garantir qu'un vol donné sera en retard : c'est un outil de **priorisation**.

---

# 4. Task Definition

- **Task Type:** classification binaire supervisée (le modèle produit une probabilité, transformée en alerte par un seuil).
- **Input Variables:** 50 variables construites pour simuler une prédiction 24 heures avant le départ, à partir d'informations programmées et de prévisions météo archivées : informations du vol (compagnie, aéroports, horaires programmés, distance, durée), prévisions météo au départ et à l'arrivée, calendrier (week-end, jours fériés), combinaisons météo, marge de l'horaire et croisements catégoriels (voir section 5).
- **Target Variable:** `late` = 1 si le retard à l'arrivée est d'au moins 15 minutes, 0 sinon.
- **Evaluation Metric(s):** PR-AUC (métrique principale), ROC-AUC, score de Brier et courbe de calibration, précision / rappel / F1 selon la règle d'alerte, taux de retard dans le top X % des vols les plus risqués.

---

# 5. Dataset Description

## Dataset Overview

- **Number of samples:** 3 971 280 vols programmés sur 32 mois (janvier 2024 – août 2026), dont 3 893 278 vols opérés exploitables (hors annulations et déroutements) :

| Période | Vols programmés | Vols opérés | Utilisation |
|------|------|------|------|
| Janvier 2024 | 115 239 | 110 755 | Exclus de la modélisation (météo incomplète) |
| Février 2024 – décembre 2025 | 2 872 367 | 2 826 702 | Développement (apprentissage, calibration, choix du modèle et des seuils) |
| Janvier – août 2026 | 983 674 | 955 821 | Test final |
| **Total** | **3 971 280** | **3 893 278** | |

Le modèle est donc développé et évalué sur 2 826 702 + 955 821 = 3 782 523 vols.
- **Number of features:** 50 (22 variables de base + 28 variables créées).
- **Target variable:** `late` (retard à l'arrivée ≥ 15 min).
- **Data sources:**
  - [BTS – On-Time Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/) : vols, horaires, retard constaté, annulations, déroutements.
  - [Open-Meteo – Previous Runs API (modèle GFS)](https://open-meteo.com/en/docs/previous-runs-api) : prévisions horaires archivées telles qu'émises 1, 2 et 3 jours avant.
  - [airportsdata](https://pypi.org/project/airportsdata/) : coordonnées et fuseau horaire de chaque aéroport.

**Périmètre :** vols dont l'origine et la destination font toutes deux partie des 20 grands aéroports américains sélectionnés : ATL, ORD, DFW, DEN, LAX, JFK, SFO, SEA, CLT, LAS, MCO, MIA, EWR, PHX, IAH, BOS, MSP, DTW, PHL, LGA.

## Feature Description

**22 variables de base**

| Variable | Description | Type |
|------|------|------|
| `airline` | Compagnie aérienne | Catégorielle |
| `origin`, `dest` | Aéroports de départ et d'arrivée | Catégorielle |
| `weekday`, `month` | Jour de la semaine, mois du vol | Numérique (discrète) |
| `dep_hour_local` | Heure de départ programmée (heure locale) | Numérique |
| `scheduled_arr_hour_local`, `scheduled_arr_minute_local` | Heure et minute d'arrivée programmées | Numérique |
| `distance` | Distance de la liaison | Numérique |
| `duration` | Durée de vol programmée | Numérique |
| `origin_fc2_*` (6 variables) | Prévision météo au départ, émise environ 2 jours avant : température, précipitations, vitesse et direction du vent, couverture nuageuse, pression | Numérique |
| `dest_fc3_*` (6 variables) | Mêmes prévisions à l'arrivée, émises environ 3 jours avant | Numérique |

**28 variables créées par l'équipe**

| Groupe | Variables | Rôle |
|------|------|------|
| Codage circulaire (10) | sinus / cosinus de l'heure de départ, de l'heure d'arrivée, du mois et de la direction du vent (départ et arrivée) | 23 h est proche de minuit, décembre de janvier, 359° de 1° |
| Calendrier (3) | `weekend`, `jour_ferie_us`, `proche_ferie_us` | Effet des week-ends et des jours fériés fédéraux |
| Froid et précipitations (4) | `origin/dest_froid_precip`, `origin/dest_precip_froide_mm` | Indicateurs indirects du risque de conditions hivernales (la neige prévue, mal couverte dans les archives, n'est pas utilisée) |
| Météo combinée (7) | `pluie_max`, `vent_max`, `pluie_vent_depart/arrivee`, `froid_humide_depart/arrivee`, `ecart_temperature` | Interactions entre pluie, vent et froid |
| Marge de l'horaire (1) | `route_padding_minutes` | Durée programmée comparée à la durée habituelle de la liaison (médiane calculée sur l'apprentissage) |
| Croisements (3) | `route_planifiee` (liaison), `origine_creneau` (aéroport × heure), `compagnie_origine` (compagnie × aéroport) | Interactions catégorielles |

## Target Variable

- **Nom :** `late`
- **Signification :** le vol arrive avec au moins 15 minutes de retard (seuil officiel du BTS), calculé à partir du retard à l'arrivée `ArrDelay`.
- **Valeurs possibles :** 1 = en retard (≥ 15 min), 0 = à l'heure.

Les vols annulés (66 244) et déroutés (11 758) n'ont pas de retard à l'arrivée mesurable : ils sont exclus.

## Data Types

- **Catégorielles :** compagnie, aéroports, croisements (liaison, aéroport × créneau, compagnie × aéroport).
- **Numériques continues :** prévisions météo, distance, durée, marge de l'horaire.
- **Numériques discrètes / ordinales :** heure, jour de la semaine, mois.
- **Binaires :** week-end, jour férié, indicateurs froid + précipitations.
- **Temporelles :** date du vol, utilisée uniquement pour le découpage chronologique (jamais comme variable explicative).

## Data Distribution

- **Classes déséquilibrées :** 23,6 % de vols en retard sur 2024-2025, 25,4 % sur 2026. Un modèle qui répond toujours « à l'heure » obtient environ 75 % d'accuracy sans détecter un seul retard.
- **Forte saisonnalité :** de 14,0 % de retards (octobre 2024) à 33,3 % (juillet 2024), avec un pic chaque été et un mois de décembre chargé.
- **Heure de départ :** 8,6 % de retards pour les départs de 5 h, 34,8 % vers 20 h (les retards s'accumulent dans la journée).
- **Pluie prévue au départ :** 22,5 % de retards sans pluie, 41,7 % au-delà de 2 mm/h.
- **Froid et précipitations :** 59,1 % de retards quand on prévoit 0 °C ou moins avec des précipitations, contre 23,5 % sinon.
- **Compagnies :** de 17,2 % (Endeavor Air) à 30,7 % (Frontier).

L'exploration porte uniquement sur 2024-2025, pour ne pas être influencée par la période de test.

## Data Quality

Le script `Audit_BDD.py` contrôle les 32 fichiers mensuels sans les modifier (dates, codes, horaires, cohérence de la cible, doublons, couverture météo) :
- **Janvier 2024 exclu :** la météo n'y est renseignée qu'à environ 37 % (début de l'archive Open-Meteo).
- **Anomalies marginales (< 0,2 % des lignes) :** 10 doublons exacts, 13 durées aberrantes, couverture nuageuse à 101 %, vols en collision horaire. Elles sont conservées et signalées.
- **Cible :** aucune incohérence trouvée à l'audit.
- **Valeurs météo manquantes :** jamais remplacées par une observation (voir section 6).

---

# 6. Data Preprocessing

| Étape | Pourquoi |
|------|------|
| Conversion des horaires en temps universel (UTC) avec le fuseau de chaque aéroport | Joindre correctement la météo et vérifier qu'aucune prévision n'est postérieure au moment de la décision |
| Jointure des prévisions météo au départ (fc2) et à l'arrivée (fc3), avec contrôles bloquants (pas de doublon, pas de météo observée, pas de prévision émise après J-1) | Limiter les entrées à ce qui était censé être disponible la veille |
| Exclusion des vols annulés ou déroutés | Leur retard à l'arrivée n'est pas mesurable |
| Exclusion de janvier 2024 | Couverture météo insuffisante |
| Valeurs manquantes : laissées telles quelles pour CatBoost, remplacées par la médiane de l'apprentissage pour les autres modèles | CatBoost gère nativement les manquants ; la médiane est calculée sur l'apprentissage seulement, pour éviter toute fuite |
| Encodage des variables catégorielles (natif pour CatBoost, encodage adapté pour les autres modèles) | Les algorithmes ont besoin d'entrées numériques ou de catégories déclarées |
| Création de 28 variables (voir section 5) | Capter les cycles horaires, le calendrier et les interactions météo |
| Variables volontairement écartées : météo observée, trafic des aéroports, retards des jours précédents | Non garanties la veille du vol : les utiliser serait une fuite de données |
| Contrôle automatique des variables interdites (retard réel, annulation…) | Le code s'arrête si l'une d'elles apparaît dans les entrées |

---

# 7. Modeling Approach

## Chosen Models

13 modèles comparés, du plus simple au plus complexe (PR-AUC sur novembre 2025, hasard = 0,234) :

| Modèle | PR-AUC |
|------|------|
| Baseline (risque constant) | 0,234 |
| Table de fréquences aéroport × heure × mois | 0,287 |
| Régression logistique (variables du vol) | 0,315 |
| XGBoost (variables du vol) | 0,324 |
| Régression logistique (variables créées) | 0,351 |
| Random Forest | 0,360 |
| XGBoost (+ météo prévue) | 0,376 |
| XGBoost (+ variables créées) | 0,383 |
| XGBoost (+ interactions) | 0,384 |
| CatBoost (variables créées) | 0,385 |
| LightGBM (interactions) | 0,389 |
| LightGBM (variables créées) | 0,389 |
| **CatBoost (interactions) — retenu** | **0,392** |

## Modeling Strategy

- **Baselines :** un risque constant et une table de fréquences historiques servent de référence ; le machine learning doit faire mieux (0,392 contre 0,287).
- **Progression :** on ajoute les blocs de variables un à un pour mesurer leur apport. La météo prévue apporte le plus gros gain (+0,052 de PR-AUC pour XGBoost).
- **Découpage strictement chronologique (pas de mélange aléatoire)** : apprentissage février 2024 – août 2025, calibration septembre-octobre 2025, choix du modèle novembre 2025, choix des seuils décembre 2025, test janvier – août 2026. Un mélange aléatoire mettrait des vols du même jour (même orage) à la fois en apprentissage et en test.
- **Validation croisée temporelle :** les candidats à moins de 0,005 du meilleur sont réévalués sur 4 backtests (nov.-déc. 2024, mars-avril 2025, mai-juin 2025, juillet-août 2025). On retient celui dont le pire gain au-dessus du hasard est le plus élevé → **CatBoost avec interactions**.
- **Réglage des hyperparamètres :** XGBoost réglé avec Optuna (12 essais, validation chronologique) ; CatBoost et LightGBM utilisés avec des réglages par défaut raisonnables.
- **Calibration :** aucune, Platt ou isotonique, apprises sur septembre-octobre 2025 ; Platt retenue (meilleur score de Brier sur novembre 2025).
- **Seuils d'alerte :** fixés sur décembre 2025 (seuil qui maximise le F1, et règles « top 5 / 10 / 20 % des vols du jour »).
- **Gel et évaluation unique :** modèle, réglages et code figés avant 2026, avec empreintes SHA256. Le test sur 2026 est lancé une seule fois, sans rien modifier après coup.

## Evaluation Metrics

- **PR-AUC (métrique principale) :** aire sous la courbe précision-rappel. Adaptée aux classes déséquilibrées ; le hasard vaut le taux de retard (≈ 0,25), pas 0,5.
- **ROC-AUC :** probabilité qu'un vol en retard reçoive un score plus élevé qu'un vol à l'heure (hasard = 0,5).
- **Précision / rappel / F1 :** qualité des alertes pour un seuil donné.
- **Score de Brier et courbe de calibration :** les probabilités annoncées correspondent-elles aux fréquences observées ?
- **Incertitude :** intervalles de confiance à 95 % par bootstrap sur des journées entières (1 000 tirages), car les vols d'un même jour ne sont pas indépendants.
- **L'accuracy n'est pas utilisée** pour juger le modèle : avec 75 % de vols à l'heure, elle récompense un modèle qui ne prédit jamais de retard.

---

# 8. Project Structure

```
FAM-Machine-Learning/
├── README.md                       # Ce fichier
├── requirements.txt                # Bibliothèques Python nécessaires
├── .gitattributes                  # Empêche Git de modifier les fichiers (contrôle SHA256)
├── .gitignore                      # Fichiers temporaires à ne pas envoyer
├── preparation_BDD.py              # Construction de la base : vols BTS + prévisions météo GFS
├── Audit_BDD.py                    # Contrôle qualité de la base (ne modifie rien)
├── Modele_retards_aeriens.ipynb    # Notebook principal : modèles, validation, test 2026
├── data/
│   ├── final/                      # Base utilisée par le modèle, un fichier Parquet par mois (2024_01 → 2026_08)
│   ├── vols/                       # Vols BTS nettoyés
│   ├── horaires/                   # Horaires servant au calcul du trafic
│   ├── trafic/                     # Vols avec le trafic programmé par aéroport (non utilisé par le modèle final)
│   ├── meteo/                      # Prévisions météo GFS par aéroport
│   └── meteo_extension_2026_08/    # Prévisions météo d'août 2026
├── resultats/
│   ├── developpement/              # Comparaison des modèles, validation 2025, modèle figé (MODELE_FIGE.joblib) et verrou
│   │   └── figures/
│   └── evaluation_2026/            # Résultats du test final (janvier – août 2026)
│       └── figures/
└── compléments/                    # Rapport (résultats et limites) et présentation en PDF
```

Le dossier `audit_qualite_base/` est créé au lancement de `Audit_BDD.py`.

---

# 9. Installation

Python 3.11 ou plus récent. Dans un terminal ouvert à la racine du projet :

```bash
git clone https://github.com/VinnieHbt/FAM-Machine-Learning.git
cd FAM-Machine-Learning
python -m pip install -r requirements.txt
```

---

# 10. Usage

**1. Préparation de la base (facultatif)**
La base finale est déjà dans `data/final/`. Cette étape demande une connexion internet et plusieurs heures. Les fichiers existants ne sont pas remplacés.

```bash
python preparation_BDD.py complet
```

**2. Audit de la base**
Contrôle qualité, sans modifier les données. Les rapports sont écrits dans `audit_qualite_base/`.

```bash
python Audit_BDD.py
```

**3. Modèle : `Modele_retards_aeriens.ipynb`**
1. Ouvrir le dossier du projet dans VS Code (extension Jupyter) ou JupyterLab, puis le notebook.
2. Choisir le noyau Python où les bibliothèques sont installées (*Select Kernel*).
3. Lancer **Run All**.

Le modèle a déjà été entraîné et testé, et tout est enregistré dans `resultats/`. *Run All* ne relance donc pas l'entraînement : le notebook vérifie que le code, les données et les résultats n'ont pas changé (empreintes SHA256), puis recharge et affiche les tableaux et graphiques. Cela prend quelques minutes.

⚠️ Ne pas modifier les cellules de code des sections 1 à 5 ni l'annexe du notebook : le contrôle d'intégrité arrêterait l'exécution.

**Refaire tous les calculs (facultatif, plusieurs heures)**
1. Copier tout le dossier du projet ailleurs.
2. Dans la copie, supprimer le dossier `resultats/` (garder `data/final/` et le nom du notebook).
3. Ouvrir le notebook de la copie et lancer *Run All* : réglage, comparaison des modèles, calibration, seuils, puis test sur 2026.

Les chiffres obtenus peuvent différer légèrement (versions des bibliothèques, nombre de cœurs). Les résultats de référence sont ceux du dossier `resultats/` fourni : ne jamais le supprimer dans le projet d'origine.

---

# 11. Results

Test final sur janvier – août 2026 (955 821 vols, jamais vus pendant le développement) :

| Indicateur | Résultat | Hasard | IC 95 % |
|------|------|------|------|
| PR-AUC | **0,428** | 0,254 | 0,410 – 0,447 |
| ROC-AUC | **0,691** | 0,500 | 0,683 – 0,698 |
| Score de Brier | 0,180 | — | 0,176 – 0,183 |

**Vols les plus risqués** (taux de retard réel, moyenne = 25,4 %) :

| Top 1 % | Top 5 % | Top 10 % | Top 20 % |
|------|------|------|------|
| 67,3 % | 56,8 % | 51,5 % | 45,5 % |

**Règles d'alerte** (fixées sur décembre 2025) :

| Règle | Précision | Rappel | Vols alertés |
|------|------|------|------|
| Seuil F1 (référence) | 34,1 % | 76,6 % | 56,9 % |
| Seuil précision 50 % | 43,2 % | 43,6 % | 25,6 % |
| Top 10 % des vols du jour | 46,8 % | 18,5 % | 10,0 % |
| Top 5 % des vols du jour | 50,4 % | 10,0 % | 5,0 % |

Avec le seuil F1, le modèle détecte 185 561 retards sur 242 389 et déclenche 357 984 fausses alertes. Le choix du seuil est un choix opérationnel : détecter beaucoup de retards implique beaucoup de fausses alertes.

![Courbe précision-rappel 2026](resultats/evaluation_2026/figures/courbe_precision_rappel.png)
![Calibration 2026](resultats/evaluation_2026/figures/calibration.png)
![Matrice de confusion 2026](resultats/evaluation_2026/figures/matrice_confusion.png)

**À retenir :**
- Le modèle fait 1,7 fois mieux que le hasard en PR-AUC, comme en validation : le classement des vols tient sur une période jamais vue.
- **Classement et probabilités ne sont pas au même niveau.** Le classement est bon, mais les probabilités sont trop élevées : 32,6 % de risque moyen annoncé pour 25,4 % de retards observés.
- La météo prévue est le bloc de variables le plus utile ; le choix entre CatBoost, LightGBM et XGBoost compte peu.

**Conclusion :** le modèle hiérarchise efficacement les vols selon leur risque relatif, mais ses probabilités doivent être recalibrées avant toute utilisation opérationnelle.

---

# 12. Limitations

- **Probabilités trop élevées en 2026** : 32,6 % annoncés en moyenne pour 25,4 % observés (jusqu'à +13,6 points en mai). Les seuils fixes déclenchent donc trop d'alertes ; les règles par quota quotidien ne sont pas touchées.
- **Beaucoup de retards sont imprévisibles la veille** (pannes, équipage, gestion du trafic) : 66 % de fausses alertes au seuil F1.
- **Scénario J-1 simulé approximativement** : les données BTS sont publiées après coup et l'heure exacte de publication de chaque prévision GFS n'a pas été vérifiée.
- **Vols annulés et déroutés exclus** (environ 2 %) : le modèle ne couvre pas les journées les plus perturbées.
- **Test limité à janvier – août** : l'automne et les fêtes ne sont pas testés ; les seuils ont été choisis sur un seul mois.
- **Performances plus faibles en hiver et à JFK.**
- **CatBoost et LightGBM non réglés** ; seul XGBoost passe par Optuna.

**Pistes d'amélioration :** recalibrer chaque mois, ajouter la rotation des avions (vols déjà effectués par l'appareil, temps d'escale), prédire aussi les annulations et déroutements.

Le détail est dans le rapport [Explications projet, résultats et limites](<compléments/Explications projet, résultats et limites.pdf>) et dans la [présentation](<compléments/Presentation_retards_aeriens.pdf>).
