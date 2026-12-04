"""Contrôle qualité de la base des retards aériens.

Commande : python Audit_BDD_corrige.py
Sorties : dossier audit_qualite_base, sans modification des fichiers Parquet.

Niveaux d'alerte :
- CRITIQUE : donnée fausse ou inutilisable ;
- AVERTISSEMENT : anomalie réelle à examiner ;
- INFO : particularité connue et expliquée (ne change pas le statut du mois).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import airportsdata
    AEROPORTS_META = airportsdata.load("IATA")
    CONTROLE_FUSEAUX = True
except ImportError:
    AEROPORTS_META = {}
    CONTROLE_FUSEAUX = False

AEROPORTS = set("ATL ORD DFW DEN LAX JFK SFO SEA CLT LAS MCO MIA EWR PHX IAH BOS MSP DTW PHL LGA".split())
METEO_TYPES = ["temperature_2m", "precipitation", "wind_speed_10m", "wind_direction_10m", "cloud_cover", "pressure_msl"]
COLONNES_METEO = ["origin_fc2_" + v for v in METEO_TYPES] + ["dest_fc3_" + v for v in METEO_TYPES]
OBLIGATOIRES = [
    "flight_date", "airline", "origin", "dest", "dep_utc", "arr_utc",
    "dep_hour_local", "scheduled_arr_hour_local", "scheduled_arr_minute_local",
    "weekday", "month", "distance", "duration", "cancelled", "diverted",
    "late", "delay_minutes", "_preparation_version",
] + COLONNES_METEO
OPTIONNELLES = ["disruption", "origin_fc2_snowfall", "dest_fc3_snowfall",
              "traffic_dep_1h", "traffic_dep_3h", "traffic_arr_1h", "traffic_arr_3h"]

TRAFIC = ["traffic_dep_1h", "traffic_dep_3h", "traffic_arr_1h", "traffic_arr_3h"]
VERSION_ATTENDUE = "v6_15min_2026_11_scheduled_jmoins1"
# Une durée programmée hors [0,5 ; 2] x la médiane de la ligne aérienne est jugée aberrante.
RATIO_DUREE_MIN, RATIO_DUREE_MAX = 0.5, 2.0
SEUIL_INCOHERENCE_BTS = 0.001  # 0,1 % des vols du mois

BASES = None
SORTIE = None
MOIS = []
CALCULER_SHA256 = True
SCHEMAS = {}

def num(df, c):
    return pd.to_numeric(df[c], errors="coerce")

def emp_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(bloc)
    return h.hexdigest()

def erreur_horaire_cycle(heure_observee, heure_attendue):

    return ((heure_observee - heure_attendue + 720) % 1440) - 720

def controle_fuseaux(df):
    """Vérifie les horaires locaux sans présumer de l'heure d'arrivée officielle."""
    resultat = {'depart_local_ecart_gt_2min': None,
                'date_locale_depart_incoherente': None,
                'arrivee_locale_ecart_gt_2min': None,
                'calendrier_local_incoherent': None,
                'aeroports_sans_fuseau': []}
    if not CONTROLE_FUSEAUX or df.empty:
        return resultat
    dep = pd.to_datetime(df['dep_utc'], errors='coerce', utc=True)
    arr = pd.to_datetime(df['arr_utc'], errors='coerce', utc=True)
    jour = pd.to_datetime(df['flight_date'], errors='coerce').dt.normalize()
    dep_hour = num(df, 'dep_hour_local')
    dow = num(df, 'weekday'); month_num = num(df, 'month')
    arr_hour = num(df, 'scheduled_arr_hour_local')
    arr_min = num(df, 'scheduled_arr_minute_local')
    e_dep = 0; e_jour = 0; e_arr = 0; e_cal = 0; inconnus = set()
    for a, idx in df.groupby('origin', dropna=False).groups.items():
        tz = AEROPORTS_META.get(str(a), {}).get('tz')
        if not tz:
            inconnus.add(str(a)); continue
        local = dep.loc[idx].dt.tz_convert(tz)
        valide = local.notna() & dep_hour.loc[idx].notna()
        e_dep += int((valide & (local.dt.hour != dep_hour.loc[idx])).sum())
        e_cal += int((local.notna() & ((local.dt.day_of_week != dow.loc[idx]) |
                    (local.dt.month != month_num.loc[idx]))).sum())
        e_jour += int((local.notna() & jour.loc[idx].notna() &
                       (local.dt.tz_localize(None).dt.normalize() != jour.loc[idx])).sum())
    for a, idx in df.groupby('dest', dropna=False).groups.items():
        tz = AEROPORTS_META.get(str(a), {}).get('tz')
        if not tz:
            inconnus.add(str(a)); continue
        local = arr.loc[idx].dt.tz_convert(tz)
        valide = local.notna() & arr_hour.loc[idx].notna() & arr_min.loc[idx].notna()
        horaire_attendu = arr_hour.loc[idx] * 60 + arr_min.loc[idx]
        horaire_calcule = local.dt.hour * 60 + local.dt.minute
        ecart = erreur_horaire_cycle(horaire_calcule, horaire_attendu)
        e_arr += int((valide & ecart.abs().gt(2)).sum())
    return {'depart_local_ecart_gt_2min': e_dep,
            'date_locale_depart_incoherente': e_jour,
            'arrivee_locale_ecart_gt_2min': e_arr,
            'calendrier_local_incoherent': e_cal,
            'aeroports_sans_fuseau': sorted(inconnus)}

ALERTES, MENSUEL, METEO_RAPPORT, MANIFESTE = [], [], [], []
def alerte(mois, niveau, controle, nb, detail):
    ALERTES.append({'mois': mois, 'niveau': niveau, 'controle': controle,
                    'nb_concerne': int(nb), 'explication': detail})

def auditer_un_mois(mois):
    path = BASES / f"{mois}.parquet"
    if not path.is_file():
        alerte(mois, 'CRITIQUE', 'Fichier absent', 1, 'Mois manquant dans data/final')
        return {'mois': mois, 'statut': 'CRITIQUE', 'vols_bruts': 0, 'vols_modelisables': 0}
    manifeste = {'mois': mois, 'fichier': path.name,
                 'taille_Mo': round(path.stat().st_size / (1024 ** 2), 2),
                 'sha256': emp_sha256(path) if CALCULER_SHA256 else 'non_calcule'}
    try:
        schema = pq.read_schema(path)
        colonnes = set(schema.names)
        SCHEMAS[mois] = {f.name: str(f.type) for f in schema}
    except Exception as e:
        alerte(mois, 'CRITIQUE', 'Parquet illisible', 1, str(e)[:220])
        MANIFESTE.append(manifeste)
        return {'mois': mois, 'statut': 'CRITIQUE', 'vols_bruts': 0, 'vols_modelisables': 0}
    absentes = sorted(set(OBLIGATOIRES) - colonnes)
    if absentes:
        alerte(mois, 'CRITIQUE', 'Colonnes obligatoires absentes', len(absentes), ', '.join(absentes))
        MANIFESTE.append(manifeste)
        return {'mois': mois, 'statut': 'CRITIQUE', 'vols_bruts': 0, 'vols_modelisables': 0}
    colonnes_lues = list(dict.fromkeys(OBLIGATOIRES + [c for c in OPTIONNELLES if c in colonnes]))
    try:
        df = pd.read_parquet(path, columns=colonnes_lues)
    except Exception as e:
        alerte(mois, 'CRITIQUE', 'Lecture Parquet', 1, str(e)[:220])
        MANIFESTE.append(manifeste)
        return {'mois': mois, 'statut': 'CRITIQUE', 'vols_bruts': 0, 'vols_modelisables': 0}
    n = len(df)
    manifeste['lignes'] = n
    MANIFESTE.append(manifeste)
    if n == 0:
        alerte(mois, 'CRITIQUE', 'Fichier vide', 1, 'Aucun vol dans le mois')
        return {'mois': mois, 'statut': 'CRITIQUE', 'vols_bruts': 0, 'vols_modelisables': 0}
    s = {'mois': mois, 'vols_bruts': n, 'meteo_historique_incomplete': mois == '2024_01'}

    date = pd.to_datetime(df['flight_date'], errors='coerce')
    n_dates = int((date.isna() | date.dt.strftime('%Y_%m').ne(mois)).sum())
    if n_dates:
        alerte(mois, 'CRITIQUE', 'Dates hors mois', n_dates, 'flight_date incompatible avec le nom de fichier')
    s['dates_invalides'] = n_dates
    jours_attendus = pd.Period(mois.replace('_', '-'), freq='M').days_in_month
    jours_presents = int(date.dt.normalize().nunique())
    s['jours_presents'] = jours_presents
    if jours_presents != jours_attendus:
        alerte(mois, 'AVERTISSEMENT', 'Jours manquants', jours_attendus - jours_presents,
               f'{jours_presents} jours présents sur {jours_attendus}')
    versions = df['_preparation_version'].dropna().astype(str).unique().tolist()
    s['version_preparation'] = ', '.join(versions[:3])
    n_sans_version = int(df['_preparation_version'].isna().sum())
    if versions != [VERSION_ATTENDUE] or n_sans_version:
        alerte(mois, 'CRITIQUE', 'Version préparation', n,
               f'Attendu {VERSION_ATTENDUE} ; trouvé {versions[:3]} ; {n_sans_version} lignes sans marqueur')

    orig, dest = df['origin'].astype('string'), df['dest'].astype('string')
    n_codes = int((~orig.isin(AEROPORTS) | ~dest.isin(AEROPORTS)).sum())
    s['vols_codes_aeroports_invalides'] = n_codes
    if n_codes:
        alerte(mois, 'CRITIQUE', 'Codes aéroports', n_codes, 'Origine/destination hors des 20 aéroports du projet')
    s['airlines_manquantes'] = int(df['airline'].isna().sum())
    if s['airlines_manquantes']:
        alerte(mois, 'AVERTISSEMENT', 'Compagnie absente', s['airlines_manquantes'], 'Variable catégorielle manquante')

    co, di = num(df, 'cancelled'), num(df, 'diverted')
    y, delta = num(df, 'late'), num(df, 'delay_minutes')
    flags_invalides = int((~co.isin([0,1]) | ~di.isin([0,1])).sum())
    if flags_invalides:
        alerte(mois, 'CRITIQUE', 'Annulé / dérouté', flags_invalides, 'Indicateurs non binaires ou manquants')
    modelisables = co.eq(0) & di.eq(0) & delta.notna()
    s['vols_modelisables'] = int(modelisables.sum())
    s['vols_annules'] = int(co.eq(1).sum())
    s['vols_deroutes'] = int(di.eq(1).sum())
    s['vols_operes_sans_delai'] = int((co.eq(0) & di.eq(0) & delta.isna()).sum())

    erreurs_y = int((modelisables & (y.isna() | ~y.isin([0,1]) | y.ne(delta.ge(15).astype(int)))).sum())
    s['incoherences_cible'] = erreurs_y
    if erreurs_y:
        alerte(mois, 'CRITIQUE', 'Cible retard 15 min', erreurs_y, 'late != (delay_minutes >= 15) sur vols admissibles')
    if s['vols_operes_sans_delai'] > 0:
        alerte(mois, 'AVERTISSEMENT', 'Delai manquant', s['vols_operes_sans_delai'], 'Vol opéré dont le retard en minutes est manquant')
    if 'disruption' in df:
        dis = num(df, 'disruption')
        expected = (y.eq(1) | co.eq(1) | di.eq(1)).astype(int)
        inco = int((dis.notna() & dis.ne(expected)).sum())
        if inco:
            alerte(mois, 'AVERTISSEMENT', 'Indicateur disruption', inco, 'disruption ne correspond pas aux flags')

    heures = num(df, 'dep_hour_local'); h_arr = num(df, 'scheduled_arr_hour_local')
    min_arr = num(df, 'scheduled_arr_minute_local')
    duree = num(df, 'duration'); dist = num(df, 'distance')
    n_hh = int((~heures.between(0,23) | ~h_arr.between(0,23) | ~min_arr.between(0,59)).sum())
    n_dd = int((~duree.between(20,1440) | ~dist.between(1,10000)).sum())
    s['horaires_incoherents'] = n_hh; s['distances_durees_incoherentes'] = n_dd
    if n_hh: alerte(mois, 'CRITIQUE', 'Horaires programmés', n_hh, 'Heures ou minutes hors plage')
    if n_dd: alerte(mois, 'CRITIQUE', 'Durée ou distance', n_dd, 'Durée hors 20-1440 min ou distance hors 1-10000 miles')
    # Plausibilité : durée comparée à la médiane de la même ligne dans le mois.
    mediane = duree.groupby([orig, dest]).transform('median')
    ratio = duree / mediane
    aberrant = ratio.notna() & ~ratio.between(RATIO_DUREE_MIN, RATIO_DUREE_MAX)
    s['durees_aberrantes'] = int(aberrant.sum())
    if s['durees_aberrantes']:
        exemples = '; '.join(f"{o}-{d} {int(x)} min (médiane {int(m)})" for o, d, x, m in
                             zip(orig[aberrant], dest[aberrant], duree[aberrant], mediane[aberrant]))
        alerte(mois, 'AVERTISSEMENT', 'Durée programmée aberrante', s['durees_aberrantes'],
               f'Hors [{RATIO_DUREE_MIN}; {RATIO_DUREE_MAX}] x médiane de la ligne : {exemples[:220]}')
    dep_utc = pd.to_datetime(df['dep_utc'], errors='coerce', utc=True)
    arr_utc = pd.to_datetime(df['arr_utc'], errors='coerce', utc=True)
    n_utc = int((dep_utc.isna() | arr_utc.isna()).sum())
    if n_utc: alerte(mois, 'CRITIQUE', 'Horaires UTC manquants', n_utc, 'Impossible de joindre les prévisions horaires')
    duree_utc = (arr_utc - dep_utc).dt.total_seconds().div(60)
    n_duree = int((duree_utc.notna() & duree.notna() & (duree_utc-duree).abs().gt(1)).sum())
    if n_duree: alerte(mois, 'CRITIQUE', 'Durée UTC vs durée programmée', n_duree, 'Incohérence >1 min')
    s['ecarts_duree_utc'] = n_duree
    tz = controle_fuseaux(df)
    for cle, label in [('depart_local_ecart_gt_2min','Heure locale départ'),
                       ('date_locale_depart_incoherente','Date locale du départ'),
                       ('arrivee_locale_ecart_gt_2min','Heure locale arrivée'),
                       ('calendrier_local_incoherent','Mois / jour de semaine local')]:
        s[cle] = tz[cle]
        if tz[cle]:
            # Quelques vols par mois : incohérence interne au BTS (durée programmée vs heure
            # d'arrivée programmée, souvent les jours de changement d'heure). arr_utc repose
            # sur la durée programmée ; au-delà de 0,1 % des vols, c'est un vrai problème.
            niveau = 'INFO' if tz[cle] / n < SEUIL_INCOHERENCE_BTS else 'AVERTISSEMENT'
            alerte(mois, niveau, label, tz[cle], 'Écart entre horaires UTC calculés et horaires locaux BTS')
    if tz['aeroports_sans_fuseau']:
        alerte(mois,'AVERTISSEMENT','Fuseau absent',len(tz['aeroports_sans_fuseau']),
               ', '.join(tz['aeroports_sans_fuseau']))

    cle = ['flight_date', 'airline', 'origin', 'dest', 'dep_utc']
    collisions = int(df.duplicated(cle, keep=False).sum())
    doublons = int(df.duplicated(keep=False).sum())
    s['lignes_en_collision'] = collisions
    s['lignes_doublons_exacts'] = doublons
    if collisions - doublons:
        # Fréquent chez les régionales (YX, OO) qui opèrent pour plusieurs compagnies :
        # même horaire mais vols distincts (durées et retards différents).
        alerte(mois, 'INFO', 'Collisions de vol', collisions - doublons,
               'Même date+compagnie+ligne+départ UTC mais valeurs différentes : vols distincts probables')
    if doublons:
        alerte(mois, 'AVERTISSEMENT', 'Doublons exacts', doublons,
               'Lignes identiques sur toutes les colonnes lues : doublon probable, sans suppression')

    presentes = [c for c in TRAFIC if c in df]
    if presentes:
        t = df[presentes].apply(pd.to_numeric, errors='coerce')
        n_trafic = int((t.isna() | t.lt(0) | t.ne(t.round())).any(axis=1).sum())
        if {'traffic_dep_1h', 'traffic_dep_3h'} <= set(presentes):
            n_trafic += int(t['traffic_dep_1h'].gt(t['traffic_dep_3h']).sum())
        if {'traffic_arr_1h', 'traffic_arr_3h'} <= set(presentes):
            n_trafic += int(t['traffic_arr_1h'].gt(t['traffic_arr_3h']).sum())
        s['trafic_incoherent'] = n_trafic
        if n_trafic:
            alerte(mois, 'CRITIQUE', 'Trafic programmé', n_trafic,
                   'Valeur manquante, négative, non entière ou fenêtre 1 h > fenêtre 3 h')

    # Garantie formelle : avec previous_day2 (origine) et previous_day3 (destination),
    # ce contrôle ne peut échouer que pour un vol de plus de 48 h.
    decision = dep_utc - pd.Timedelta(hours=24)
    orig_theorique = dep_utc.dt.floor('h') - pd.Timedelta(hours=48)
    dest_theorique = arr_utc.dt.floor('h') - pd.Timedelta(hours=72)
    apres_decision = int(((orig_theorique > decision) | (dest_theorique > decision)).sum())
    if apres_decision:
        alerte(mois,'CRITIQUE','Horizon météo théorique',apres_decision,
               'L’horizon previous_dayN peut tomber après la décision à T-24h')

    mins = []
    for variable in COLONNES_METEO:
        valeurs = num(df, variable)
        manque = int(valeurs.isna().sum())
        couverture = 100 * (1 - manque / n)
        mins.append(couverture)
        METEO_RAPPORT.append({'mois':mois,'variable':variable,'couverture_pct':round(couverture,3),
                              'valeurs_manquantes':manque, 'min':valeurs.min(), 'max':valeurs.max()})
        if couverture < 90:
            niveau = 'INFO' if mois == '2024_01' else 'AVERTISSEMENT'
            alerte(mois,niveau,'Couverture météo ' + variable,manque,
                   f'{couverture:.1f}% renseigné ; vérifier l’archive Open-Meteo et son traitement')
        suffixe = next((v for v in METEO_TYPES if variable.endswith(v)),None)
        plages = {'temperature_2m': (-90,70), 'precipitation':(0,500),
                  'wind_speed_10m':(0,400), 'wind_direction_10m':(0,360),
                  'cloud_cover':(0,100), 'pressure_msl':(800,1100)}
        if suffixe:
            a,b = plages[suffixe]
            tol = 0.01 * (b - a)  # artefacts d'interpolation GFS (ex. nuages à -1 ou 101 %)
            hors = int((valeurs.notna() & (~valeurs.between(a - tol, b + tol))).sum())
            limite = int((valeurs.notna() & (~valeurs.between(a, b)) & valeurs.between(a - tol, b + tol)).sum())
            if hors:
                alerte(mois,'AVERTISSEMENT','Valeurs météo atypiques '+variable,hors,
                       f'Valeurs hors plage de vérification [{a}; {b}] ; unités à contrôler')
            if limite:
                alerte(mois,'INFO','Valeurs météo en limite '+variable,limite,
                       f'Dépassement <= {tol:g} de [{a}; {b}] : artefact du modèle, à borner si besoin')
    s['meteo_couverture_mini_pct'] = round(min(mins),2)
    s['meteo_couverture_moyenne_pct'] = round(float(np.mean(mins)),2)
    niveaux = [a['niveau'] for a in ALERTES if a['mois']==mois]
    s['statut'] = ('CRITIQUE' if 'CRITIQUE' in niveaux else
                   'A_VERIFIER' if 'AVERTISSEMENT' in niveaux else 'OK')
    del df
    return s



def trouver_bases(dossier: str | None) -> Path:
    if dossier:
        p = Path(dossier).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Dossier de données introuvable : {p}")
        return p
    # Seulement le dossier du script et le dossier courant : pas de recherche dans les
    # dossiers parents, qui pourrait auditer la base d'un autre projet.
    for racine in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        chemin = racine / "data" / "final"
        if chemin.is_dir():
            return chemin
    raise FileNotFoundError("Dossier data/final introuvable. Utiliser --data pour indiquer son chemin.")


def main() -> None:
    global BASES, SORTIE, MOIS, CALCULER_SHA256, VERSION_ATTENDUE
    parser = argparse.ArgumentParser(description="Audit de qualité des données aériennes")
    parser.add_argument("--version-attendue", default=VERSION_ATTENDUE,
                        help="Valeur attendue de _preparation_version")
    parser.add_argument("--data", default=None, help="Chemin du dossier data/final")
    parser.add_argument("--sortie", default=None, help="Chemin du dossier de résultats")
    parser.add_argument("--debut", default="2024-01")
    parser.add_argument("--fin", default="2026-08")
    parser.add_argument("--sans-sha256", action="store_true")
    args = parser.parse_args()

    BASES = trouver_bases(args.data)
    SORTIE = Path(args.sortie).expanduser().resolve() if args.sortie else BASES.parent.parent / "audit_qualite_base"
    SORTIE.mkdir(parents=True, exist_ok=True)
    MOIS = pd.period_range(args.debut, args.fin, freq="M").strftime("%Y_%m").tolist()
    if not MOIS:
        parser.error("La plage de mois est vide.")
    CALCULER_SHA256 = not args.sans_sha256
    VERSION_ATTENDUE = args.version_attendue

    print(f"Base : {BASES}")
    print(f"Période : {MOIS[0]} à {MOIS[-1]} ({len(MOIS)} mois)")
    for mois in MOIS:
        MENSUEL.append(auditer_un_mois(mois))

    # Schéma : mêmes colonnes et mêmes types d'un mois à l'autre (le type majoritaire sert de référence).
    if SCHEMAS:
        types = pd.DataFrame(SCHEMAS).T
        reference = types.mode().iloc[0]
        for mois, ligne in types.iterrows():
            ecarts = [f"{c}: {ligne[c]} au lieu de {reference[c]}" for c in types.columns
                      if str(ligne[c]) != str(reference[c])]
            if ecarts:
                alerte(mois, 'AVERTISSEMENT', 'Schéma différent des autres mois', len(ecarts),
                       '; '.join(ecarts)[:220])
                resultat = next(r for r in MENSUEL if r['mois'] == mois)
                if resultat.get('statut') == 'OK':
                    resultat['statut'] = 'A_VERIFIER'

    for numero, resultat in enumerate(MENSUEL, 1):
        print(f"[{numero:02}/{len(MOIS)}] {resultat['mois']} | {resultat.get('statut', '?'):11} | "
              f"{resultat.get('vols_bruts', 0):>8,} vols")

    mensuel = pd.DataFrame(MENSUEL)
    alertes = pd.DataFrame(ALERTES, columns=["mois", "niveau", "controle", "nb_concerne", "explication"])
    meteo = pd.DataFrame(METEO_RAPPORT)
    manifeste = pd.DataFrame(MANIFESTE)
    mensuel.to_csv(SORTIE / "01_synthese_mensuelle.csv", index=False, encoding="utf-8-sig")
    alertes.to_csv(SORTIE / "02_alertes_a_verifier.csv", index=False, encoding="utf-8-sig")
    meteo.to_csv(SORTIE / "03_couverture_meteo_12_variables.csv", index=False, encoding="utf-8-sig")
    manifeste.to_csv(SORTIE / "04_manifeste_fichiers.csv", index=False, encoding="utf-8-sig")
    parametres = {
        "methode": "Contrôle en lecture seule des fichiers Parquet",
        "dossier_donnees": str(BASES),
        "mois": MOIS,
        "controle_fuseaux": CONTROLE_FUSEAUX,
        "empreintes_sha256": CALCULER_SHA256,
        "variables_meteo_controlees": COLONNES_METEO,
        "limites": [
            "Horaires BTS publiés rétrospectivement",
            "Heure de disponibilité exacte des prévisions GFS non certifiée",
            "Collisions d'horaires non équivalentes à des doublons certains",
        ],
    }
    (SORTIE / "05_parametres_audit.json").write_text(
        json.dumps(parametres, ensure_ascii=False, indent=2), encoding="utf-8")

    if not meteo.empty:
        pivot = meteo.pivot(index="mois", columns="variable", values="couverture_pct").reindex(MOIS)
        fig, ax = plt.subplots(figsize=(15, max(7, len(MOIS) * 0.25)))
        image = ax.imshow(pivot.to_numpy(dtype=float), vmin=0, vmax=100, aspect="auto", cmap="RdYlGn")
        ax.set_yticks(np.arange(len(pivot)))
        ax.set_yticklabels(pivot.index, fontsize=8)
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=65, ha="right", fontsize=8)
        ax.set_title("Complétude des prévisions météorologiques (%)")
        fig.colorbar(image, ax=ax, label="Données disponibles (%)")
        fig.tight_layout()
        fig.savefig(SORTIE / "couverture_meteo.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    if not mensuel.empty:
        fig, ax = plt.subplots(figsize=(12, 3.5))
        ax.bar(mensuel["mois"], mensuel["vols_bruts"])
        ax.set_title("Effectifs mensuels de vols")
        ax.set_ylabel("Nombre de vols")
        ax.tick_params(axis="x", labelrotation=70)
        fig.tight_layout()
        fig.savefig(SORTIE / "volumes_mensuels.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    critiques = int(mensuel["statut"].eq("CRITIQUE").sum())
    avertissements = int(mensuel["statut"].eq("A_VERIFIER").sum())
    total_vols = int(pd.to_numeric(mensuel["vols_bruts"], errors="coerce").fillna(0).sum())
    print(f"\nBilan : {total_vols:,} vols | {critiques} mois critiques | "
          f"{avertissements} mois à vérifier | {len(MOIS)-critiques-avertissements} mois OK")
    if not alertes.empty:
        print("Alertes par type :")
        print(alertes.groupby(["niveau", "controle"]).size().sort_values(ascending=False).head(12).to_string())
    print(f"Rapports : {SORTIE}")


if __name__ == "__main__":
    main()
