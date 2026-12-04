"""Préparation de la base BTS et des prévisions météo GFS, de janvier 2024 à août 2026.

Utilisation :
    python preparation_BDD.py complet
    python preparation_BDD.py aout

Les fichiers existants ne sont pas remplacés par ces deux commandes.

Horizon de décision : T-24h avant le départ programmé. Le modèle n'utilise que
origin_fc2_* (prévision émise >= 48 h avant l'heure de départ) et dest_fc3_*
(prévision émise >= 72 h avant l'heure d'arrivée) : ces prévisions étaient
publiées avant T-24h, délai de mise à disposition du GFS compris. Les colonnes
fc1 restent dans la base pour information mais ne doivent pas servir de variables.

Limites connues des données produites :
- janvier 2024 : prévisions GFS disponibles sur ~38 % des vols seulement
  (début de l'archive Open-Meteo « previous runs ») ;
- snowfall : absent avant décembre 2024 (non utilisé par le modèle) ;
- 1re heure de 2024 et dernière heure d'août 2026 : fenêtres de trafic
  tronquées faute de mois voisin.
"""

from __future__ import annotations

import argparse
import logging
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import airportsdata
import duckdb
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
VOLS = DATA / "vols"
HORAIRES = DATA / "horaires"
TRAFIC = DATA / "trafic"
METEO = DATA / "meteo"
FINAL = DATA / "final"
for d in (VOLS, HORAIRES, TRAFIC, METEO, FINAL):
    d.mkdir(parents=True, exist_ok=True)

# Doit correspondre à la valeur écrite dans les parquets livrés.
MARQUEUR_PREPARATION = "v6_15min_2026_11_scheduled_jmoins1"
# Horizons des prévisions utilisées par le modèle (jours d'avance Open-Meteo).
HORIZON_ORIGINE = 2
HORIZON_DESTINATION = 3
COUVERTURE_MIN = 0.90
AEROPORTS = ["ATL", "ORD", "DFW", "DEN", "LAX", "JFK", "SFO", "SEA",
             "CLT", "LAS", "MCO", "MIA", "EWR", "PHX", "IAH", "BOS",
             "MSP", "DTW", "PHL", "LGA"]
META = airportsdata.load("IATA")
METEO_VARS = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m",
              "wind_direction_10m", "cloud_cover", "pressure_msl"]
COLONNES_BTS = ["FlightDate", "Reporting_Airline", "Origin", "Dest",
                "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance",
                "ArrDel15", "ArrDelay", "Cancelled", "Diverted"]
METEO_API = "https://previous-runs-api.open-meteo.com/v1/forecast"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "FlightDataResearch (academic)"})


def mois_liste(debut: str, fin: str) -> list[str]:
    a = pd.Period(debut, freq="M")
    b = pd.Period(fin, freq="M")
    if b < a:
        raise ValueError("--fin doit être après --debut")
    return [str(p).replace("-", "_") for p in pd.period_range(a, b, freq="M")]


def fichier_incompatible(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        v = pd.read_parquet(path, columns=["_preparation_version"])
        return (v.empty or v["_preparation_version"].isna().any()
                or set(v["_preparation_version"].astype(str)) != {MARQUEUR_PREPARATION})
    except Exception:
        return True


def ecrire_parquet(df: pd.DataFrame, cible: Path, force: bool) -> bool:
    if cible.exists() and not force:
        if fichier_incompatible(cible):
            raise RuntimeError(
                f"Métadonnées de préparation invalides : {cible}. "
                "Vérifier le fichier avant toute régénération."
            )
        print("Déjà à jour :", cible.name, flush=True)
        return False
    df["_preparation_version"] = MARQUEUR_PREPARATION
    # Suffixe .tmp final : un fichier interrompu n'est pas lu par un glob *.parquet.
    temporaire = cible.with_name(cible.name + ".tmp")
    df.to_parquet(temporaire, index=False, compression="zstd")
    temporaire.replace(cible)
    return True


def heure_crs_minutes(x: pd.Series) -> pd.Series:
    """Convertit HHMM des horaires programmés BTS en minutes, NaN si invalide."""
    h = pd.to_numeric(x, errors="coerce")
    hh = np.floor(h / 100)
    mm = h % 100
    correct = h.notna() & (h >= 0) & (h <= 2400) & (mm < 60) & ((hh < 24) | (h == 2400))
    return pd.Series(np.where(correct, hh * 60 + mm, np.nan), index=x.index, dtype="float64")


def nettoyer_bts(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les horaires programmés et convertit les dates en UTC."""
    df = df.copy()
    dep_min = heure_crs_minutes(df["CRSDepTime"])
    arr_min = heure_crs_minutes(df["CRSArrTime"])
    duree = pd.to_numeric(df["CRSElapsedTime"], errors="coerce")
    dates = pd.to_datetime(df["FlightDate"], errors="coerce")
    valide = (dep_min.notna() & dates.notna() & duree.between(20, 1440))
    if (~valide).sum():
        logging.info("Vols sans départ/durée programmés valides écartés : %s", (~valide).sum())
    df = df.loc[valide].copy()
    dep_min, arr_min, duree, dates = (s.loc[valide] for s in (dep_min, arr_min, duree, dates))
    df["local_dep"] = dates + pd.to_timedelta(dep_min, unit="m")
    df["dep_hour_local"] = (dep_min // 60).astype("int8") % 24
    df["scheduled_arr_hour_local"] = (arr_min // 60) % 24
    df["scheduled_arr_minute_local"] = (arr_min % 60)
    df["duration"] = duree
    df["tz_orig"] = df["Origin"].map(lambda i: META.get(i, {}).get("tz"))
    df["dep_utc"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for tz, indices in df.groupby("tz_orig").groups.items():
        local = df.loc[indices, "local_dep"]
        utc = (local.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
                     .dt.tz_convert("UTC").dt.tz_localize(None))
        df.loc[indices, "dep_utc"] = utc.to_numpy()
    n = len(df)
    df = df.loc[df["dep_utc"].notna()].copy()
    logging.info("Vols écartés (fuseau inconnu / heure DST ambiguë) : %s", n-len(df))
    df["arr_utc"] = df["dep_utc"] + pd.to_timedelta(df["duration"], unit="m")
    return df


def telecharger_archive(annee: int, mois: int, zip_path: Path) -> None:
    if zip_path.exists() and zipfile.is_zipfile(zip_path):
        return
    url = ("https://www.transtats.bts.gov/PREZIP/"
           "On_Time_Reporting_Carrier_On_Time_Performance_"
           f"1987_present_{annee}_{mois}.zip")
    print(f"BTS : téléchargement {annee}-{mois:02d}", flush=True)
    reponse = SESSION.get(url, timeout=(30, 300))
    reponse.raise_for_status()
    temporaire = zip_path.with_suffix(".download")
    temporaire.write_bytes(reponse.content)
    if not zipfile.is_zipfile(temporaire):
        temporaire.unlink(missing_ok=True)
        raise ValueError(f"Archive ZIP invalide : {url}")
    temporaire.replace(zip_path)


def etape_vols(mois: list[str], force: bool, garder_zip: bool) -> None:
    for nom in mois:
        sortie_vol = VOLS / f"{nom}.parquet"
        sortie_horaire = HORAIRES / f"{nom}.parquet"
        if not force and sortie_vol.exists() and sortie_horaire.exists():
            if fichier_incompatible(sortie_vol) or fichier_incompatible(sortie_horaire):
                raise RuntimeError(f"Anciennes bases {nom} détectées. Utilise --force.")
            print("Vols et horaires déjà à jour :", nom)
            continue
        annee, mois_no = (int(a) for a in nom.split("_"))
        zip_path = VOLS / f"source_{nom}.zip"
        telecharger_archive(annee, mois_no, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            csvs = [a for a in z.namelist() if a.lower().endswith(".csv")]
            if not csvs:
                raise RuntimeError(f"CSV absent dans {zip_path}")
            with z.open(csvs[0]) as f:
                raw = pd.read_csv(f, usecols=COLONNES_BTS, low_memory=False)
        raw = raw.loc[raw["Origin"].isin(AEROPORTS) | raw["Dest"].isin(AEROPORTS)].copy()
        df = nettoyer_bts(raw)
        horaires = df[["Origin", "Dest", "dep_utc", "arr_utc"]].rename(
            columns={"Origin": "origin", "Dest": "dest"}
        )
        ecrire_parquet(horaires, sortie_horaire, force=True)
        df = df.loc[df["Origin"].isin(AEROPORTS) & df["Dest"].isin(AEROPORTS)].copy()
        df["flight_date"] = pd.to_datetime(df["FlightDate"])
        df["airline"] = df["Reporting_Airline"].astype("string")
        df["origin"] = df["Origin"].astype("string")
        df["dest"] = df["Dest"].astype("string")
        df["weekday"] = df["local_dep"].dt.day_of_week.astype("int8")
        df["month"] = df["local_dep"].dt.month.astype("int8")
        df["distance"] = pd.to_numeric(df["Distance"], errors="coerce")
        for dst, src in (("cancelled", "Cancelled"), ("diverted", "Diverted"),
                         ("late", "ArrDel15"), ("delay_minutes", "ArrDelay")):
            df[dst] = pd.to_numeric(df[src], errors="coerce")
        df["disruption"] = ((df["late"] == 1) | (df["cancelled"] == 1) |
                             (df["diverted"] == 1)).astype("int8")
        colonnes = ["flight_date", "airline", "origin", "dest", "dep_utc", "arr_utc",
                    "dep_hour_local", "scheduled_arr_hour_local",
                    "scheduled_arr_minute_local", "weekday", "month", "distance", "duration",
                    "cancelled", "diverted", "late", "delay_minutes", "disruption"]
        ecrire_parquet(df[colonnes].copy(), sortie_vol, force=True)
        print(f"Vols {nom}: {len(df):,} vols entre nos 20 aéroports ; "
              f"{len(horaires):,} horaires pour trafic", flush=True)
        if not garder_zip:
            zip_path.unlink(missing_ok=True)
    print("\nÉTAPE VOLS TERMINÉE", flush=True)


def sql_liste_parquets(repertoire: Path, mois: list[str]) -> str:
    chemins = []
    for nom in mois:
        fichier = repertoire / f"{nom}.parquet"
        if not fichier.exists():
            raise FileNotFoundError(f"Parquet manquant : {fichier} ; exécute d'abord l'étape précédente")
        if fichier_incompatible(fichier):
            raise RuntimeError(f"Ancien fichier détecté : {fichier}. Régénère-le avec --force")
        chemins.append("'" + fichier.as_posix().replace("'", "''") + "'")
    return "[" + ",".join(chemins) + "]"


def etape_congestion(mois: list[str], force: bool) -> None:
    a_faire = [n for n in mois if force or not (TRAFIC / f"{n}.parquet").exists()]
    for n in mois:
        p = TRAFIC / f"{n}.parquet"
        if p.exists() and fichier_incompatible(p) and not force:
            raise RuntimeError(f"Ancien trafic détecté : {p}. Utilise --force")
    if not a_faire:
        print("Tous les fichiers de trafic sont déjà à jour.")
        return
    sources = sql_liste_parquets(HORAIRES, mois)
    db = duckdb.connect()
    try:
        db.execute(f"""
            CREATE TEMP TABLE mouvements AS
            SELECT origin AS airport, date_trunc('hour', dep_utc) AS heure,
                   1 AS dep, 0 AS arr FROM read_parquet({sources})
            UNION ALL
            SELECT dest AS airport, date_trunc('hour', arr_utc) AS heure,
                   0 AS dep, 1 AS arr FROM read_parquet({sources})
        """)
        db.execute("""
            CREATE TEMP TABLE volumes AS
            SELECT airport, heure, SUM(dep) AS dep_1h, SUM(arr) AS arr_1h
            FROM mouvements GROUP BY airport, heure
        """)
        db.execute("""
            CREATE TEMP TABLE congestion AS
            SELECT airport, heure, dep_1h, arr_1h,
                SUM(dep_1h) OVER (
                    PARTITION BY airport ORDER BY heure
                    RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND INTERVAL 1 HOUR FOLLOWING
                ) AS dep_3h,
                SUM(arr_1h) OVER (
                    PARTITION BY airport ORDER BY heure
                    RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND INTERVAL 1 HOUR FOLLOWING
                ) AS arr_3h
            FROM volumes
        """)
        for n in a_faire:
            source = (VOLS / f"{n}.parquet").as_posix().replace("'", "''")
            df = db.execute(f"""
                SELECT f.*,
                    COALESCE(o.dep_1h, 0) AS traffic_dep_1h,
                    COALESCE(o.dep_3h, 0) AS traffic_dep_3h,
                    COALESCE(d.arr_1h, 0) AS traffic_arr_1h,
                    COALESCE(d.arr_3h, 0) AS traffic_arr_3h
                FROM read_parquet('{source}') f
                LEFT JOIN congestion o ON f.origin=o.airport
                     AND date_trunc('hour', f.dep_utc)=o.heure
                LEFT JOIN congestion d ON f.dest=d.airport
                     AND date_trunc('hour', f.arr_utc)=d.heure
                ORDER BY f.dep_utc, f.origin, f.dest, f.airline
            """).df()
            ecrire_parquet(df, TRAFIC / f"{n}.parquet", force=True)
            print(f"Congestion {n} : {len(df):,} lignes", flush=True)
    finally:
        db.close()
    print("\nÉTAPE CONGESTION TERMINÉE", flush=True)


def appeler_meteo(url: str, params: dict, tentatives: int = 6) -> dict:
    for i in range(tentatives):
        try:
            r = SESSION.get(url, params=params, timeout=(30, 240))
            r.raise_for_status()
            body = r.json()
            if "hourly" not in body or "time" not in body["hourly"]:
                raise ValueError(f"Réponse Open-Meteo sans hourly/time : {str(body)[:500]}")
            return body["hourly"]
        except (requests.RequestException, ValueError) as e:
            if i == tentatives - 1:
                raise RuntimeError(f"Open-Meteo indisponible pour {params.get('latitude')}, "
                                   f"{params.get('start_date')} : {e}") from e
            pause = min(90, 5 * (i + 1) ** 2)
            logging.warning("Requête météo échouée (%s). Nouvelle tentative dans %ds", e, pause)
            time.sleep(pause)
    raise AssertionError("Inaccessible")


def plage_meteo(mois: list[str]) -> dict[int, tuple[date, date]]:
    premier = pd.Period(mois[0].replace("_", "-"), freq="M")
    dernier = pd.Period(mois[-1].replace("_", "-"), freq="M")
    debut = premier.start_time.date()
    fin = dernier.end_time.date() + timedelta(days=3)
    plages = {}
    for annee in range(debut.year, fin.year + 1):
        a = max(debut, date(annee, 1, 1))
        b = min(fin, date(annee, 12, 31))
        if a <= b:
            plages[annee] = a, b
    return plages


def etape_meteo(mois: list[str], force: bool) -> None:
    for annee, (debut, fin) in plage_meteo(mois).items():
        for code in AEROPORTS:
            dest = METEO / f"{code}_{annee}.parquet"
            if dest.exists() and not force:
                if fichier_incompatible(dest):
                    raise RuntimeError(f"Ancienne météo {dest}. Régénère avec --force.")
                print("Météo déjà à jour :", dest.name)
                continue
            meta = META.get(code)
            if not meta:
                raise RuntimeError(f"Métadonnées de {code} absentes")
            fields = [f"{v}_previous_day{h}" for h in (1, 2, 3) for v in METEO_VARS]
            params = {
                "latitude": meta["lat"], "longitude": meta["lon"],
                "start_date": debut.isoformat(), "end_date": fin.isoformat(),
                "timezone": "GMT", "models": "gfs_global", "hourly": ",".join(fields)
            }
            print(f"Prévisions GFS historiques {code} {debut} → {fin}", flush=True)
            prevu = appeler_meteo(METEO_API, params)
            heures = pd.to_datetime(prevu["time"], utc=True).tz_localize(None)
            meteo = pd.DataFrame({"heure_utc": heures, "airport": code})
            for v in METEO_VARS:
                for h in (1, 2, 3):
                    k = f"{v}_previous_day{h}"
                    if k not in prevu:
                        raise RuntimeError(f"Champ météo manquant dans réponse API : {k}")
                    if len(prevu[k]) != len(meteo):
                        raise RuntimeError(f"Longueur météo incompatible pour {code} {k}")
                    # float64 partout : même schéma quel que soit le taux de valeurs manquantes.
                    meteo[f"fc{h}_{v}"] = pd.to_numeric(prevu[k], errors="coerce").astype("float64")
            couvertures = {h: meteo[f"fc{h}_temperature_2m"].notna().mean() for h in (1, 2, 3)}
            print("  Couvertures température : " + ", ".join(f"fc{h}={t:.1%}" for h, t in couvertures.items()))
            if max(couvertures.values()) < 0.05:
                raise RuntimeError("Prévisions presque toutes manquantes. Vérifier la couverture du modèle/API.")
            for h in (HORIZON_ORIGINE, HORIZON_DESTINATION):
                if couvertures[h] < COUVERTURE_MIN:
                    logging.warning("Couverture fc%s faible pour %s %s : %.1f%%",
                                    h, code, annee, 100 * couvertures[h])
            ecrire_parquet(meteo, dest, force=True)
    print("\nÉTAPE MÉTÉO TERMINÉE", flush=True)


def controle_fuite(vols: pd.DataFrame) -> None:
    """Vérifie que les prévisions utilisées étaient émises avant la décision T-24h.

    Open-Meteo `previous_dayN` = prévision émise au moins N x 24 h avant l'heure
    prévue. On contrôle donc l'heure d'émission la plus tardive possible.
    """
    if vols["duration"].gt(1440).any():
        raise RuntimeError("Durée > 24 h : horizon météo destination à réviser")
    decision = vols["dep_utc"] - pd.Timedelta(hours=24)
    emission_orig = vols["dep_hour"] - pd.Timedelta(days=HORIZON_ORIGINE)
    emission_dest = vols["arr_hour"] - pd.Timedelta(days=HORIZON_DESTINATION)
    n_orig = int((emission_orig > decision).sum())
    n_dest = int((emission_dest > decision).sum())
    if n_orig or n_dest:
        raise RuntimeError(f"Prévision postérieure à la décision T-24h : origine {n_orig}, "
                           f"destination {n_dest} vols")
    obs = [c for c in vols if c.startswith(("origin_obs_", "dest_obs_"))]
    if obs:
        raise RuntimeError(f"Variables observées présentes dans la base finale : {obs}")


def etape_fusion(mois: list[str], force: bool) -> None:
    plages = plage_meteo(mois)
    paths = []
    for a in AEROPORTS:
        for annee in plages:
            p = METEO / f"{a}_{annee}.parquet"
            if not p.exists():
                raise FileNotFoundError(f"Météo manquante : {p}")
            if fichier_incompatible(p):
                raise RuntimeError(f"Ancienne météo détectée : {p}. Utilise --force sur météo.")
            paths.append(p)
    meteo = pd.concat((pd.read_parquet(p) for p in paths), ignore_index=True)
    if meteo.duplicated(["airport", "heure_utc"]).any():
        raise RuntimeError("Clés météo en doublon (airport,heure_utc)")
    cols = [c for c in meteo.columns if c.startswith("fc")]
    orig = meteo[["airport", "heure_utc"] + cols].rename(columns={
        "airport": "origin", "heure_utc": "dep_hour",
        **{c: f"origin_{c}" for c in cols}
    })
    dest = meteo[["airport", "heure_utc"] + cols].rename(columns={
        "airport": "dest", "heure_utc": "arr_hour",
        **{c: f"dest_{c}" for c in cols}
    })
    for n in mois:
        cible = FINAL / f"{n}.parquet"
        if cible.exists() and not force:
            if fichier_incompatible(cible):
                raise RuntimeError(f"Ancienne base finale détectée : {cible}. Relance avec --force")
            print("Final déjà à jour :", n)
            continue
        source = TRAFIC / f"{n}.parquet"
        if not source.exists() or fichier_incompatible(source):
            raise RuntimeError(f"Trafic {n} absent ou périmé. Régénère d'abord congestion.")
        vols = pd.read_parquet(source)
        vols["dep_hour"] = vols["dep_utc"].dt.floor("h")
        vols["arr_hour"] = vols["arr_utc"].dt.floor("h")
        n_init = len(vols)
        vols = vols.merge(orig, on=["origin", "dep_hour"], how="left", validate="many_to_one")
        vols = vols.merge(dest, on=["dest", "arr_hour"], how="left", validate="many_to_one")
        if len(vols) != n_init:
            raise RuntimeError("La fusion météo a dupliqué des vols.")
        controle_fuite(vols)
        ecrire_parquet(vols, cible, force=True)
        dep_cover = vols[f"origin_fc{HORIZON_ORIGINE}_temperature_2m"].notna().mean()
        dest_cover = vols[f"dest_fc{HORIZON_DESTINATION}_temperature_2m"].notna().mean()
        print(f"Final {n} : {len(vols):,} vols | météo origine J-{HORIZON_ORIGINE} {dep_cover:.1%} "
              f"| destination J-{HORIZON_DESTINATION} {dest_cover:.1%}", flush=True)
        if min(dep_cover, dest_cover) < COUVERTURE_MIN:
            logging.warning("Couverture météo < %.0f%% pour %s : valeurs manquantes à traiter "
                            "dans la modélisation", 100 * COUVERTURE_MIN, n)
    print("\nÉTAPE FUSION TERMINÉE", flush=True)


MOIS = '2026_08'
DOSSIER_METEO_AOUT = DATA / 'meteo_extension_2026_08'
DOSSIER_METEO_AOUT.mkdir(parents=True, exist_ok=True)
SORTIE = FINAL / (MOIS + '.parquet')
DATE_DEBUT = date(2026, 8, 1)
DATE_FIN = date(2026, 8, 31) + timedelta(days=3)


def telecharger_previsions_aout() -> None:
    """Archive nouvelle dans un dossier separe, sans toucher aux meteo YYYY.parquet."""
    print('\n[3/5] Previsions GFS historiques aout 2026 (archives separees)', flush=True)
    hourly = [f'{variable}_previous_day{h}'
              for h in (1, 2, 3) for variable in METEO_VARS]
    for code in AEROPORTS:
        fichier = DOSSIER_METEO_AOUT / f'{code}_{MOIS}.parquet'
        if fichier.exists():
            present = pd.read_parquet(fichier,
                                      columns=['heure_utc', 'fc2_temperature_2m',
                                               'fc3_temperature_2m', '_preparation_version'])
            mini = pd.Timestamp(DATE_DEBUT)
            maxi = pd.Timestamp(DATE_FIN + timedelta(days=1))
            if (present.empty or present.heure_utc.min() > mini or
                    present.heure_utc.max() < maxi - pd.Timedelta(hours=1) or
                    fichier_incompatible(fichier)):
                raise RuntimeError(f'Archive meteo aout incomplete : {fichier}. Ne pas modifier les archives annuelles.')
            print('  Cache valide :', code, flush=True)
            continue
        meta = META.get(code)
        if not meta:
            raise RuntimeError(f'Metadonnees aeroport {code} absentes')
        params = {
            'latitude': meta['lat'],
            'longitude': meta['lon'],
            'start_date': DATE_DEBUT.isoformat(),
            'end_date': DATE_FIN.isoformat(),
            'timezone': 'GMT',
            'models': 'gfs_global',
            'hourly': ','.join(hourly),
        }
        print(f'  Telechargement {code} : {DATE_DEBUT} -> {DATE_FIN}', flush=True)
        prevu = appeler_meteo(METEO_API, params)
        heures = pd.to_datetime(prevu['time'], utc=True).tz_localize(None)
        donnees = pd.DataFrame({'heure_utc': heures, 'airport': code})
        for var in METEO_VARS:
            for h in (1, 2, 3):
                k = f'{var}_previous_day{h}'
                if k not in prevu or len(prevu[k]) != len(donnees):
                    raise RuntimeError(f'Previsions absentes / incoherentes : {code} / {k}')
                donnees[f'fc{h}_{var}'] = pd.to_numeric(prevu[k], errors='coerce').astype('float64')
        if donnees.duplicated(['airport', 'heure_utc']).any():
            raise RuntimeError(f'Heures meteo dupliquees : {code}')
        for champ in (f'fc{HORIZON_ORIGINE}_temperature_2m', f'fc{HORIZON_DESTINATION}_temperature_2m'):
            couverture = donnees[champ].notna().mean()
            if couverture < COUVERTURE_MIN:
                raise RuntimeError(f'Couverture meteo insuffisante pour {code}, {champ} : {couverture:.1%}')
        ecrire_parquet(donnees, fichier, force=False)


def fusionner_uniquement_aout() -> None:
    """Associe les prévisions météo aux vols du mois d’août."""
    print('\n[4/5] Fusion aout sans modifier les mois anterieurs', flush=True)
    fichiers = [DOSSIER_METEO_AOUT / f'{code}_{MOIS}.parquet' for code in AEROPORTS]
    absents = [str(p) for p in fichiers if not p.exists()]
    if absents:
        raise FileNotFoundError(f'Previsions meteo manquantes : {absents}')
    meteo = pd.concat((pd.read_parquet(path) for path in fichiers), ignore_index=True)
    if meteo.duplicated(['airport', 'heure_utc']).any():
        raise RuntimeError('Cles meteo en doublon')

    champs = [c for c in meteo.columns if c.startswith('fc')]
    orig = meteo[['airport', 'heure_utc'] + champs].rename(columns={
        'airport': 'origin', 'heure_utc': 'dep_hour',
        **{c: 'origin_' + c for c in champs}})
    dest = meteo[['airport', 'heure_utc'] + champs].rename(columns={
        'airport': 'dest', 'heure_utc': 'arr_hour',
        **{c: 'dest_' + c for c in champs}})

    trafic = TRAFIC / (MOIS + '.parquet')
    if not trafic.exists():
        raise FileNotFoundError(f'Trafic aout manquant : {trafic}')
    vols = pd.read_parquet(trafic)
    if vols.empty:
        raise RuntimeError('Fichier de vols aout vide')
    dates = pd.to_datetime(vols['flight_date'], errors='raise')
    if not dates.dt.strftime('%Y_%m').eq(MOIS).all():
        raise RuntimeError('Le fichier trafic contient des vols hors aout 2026')
    vols['dep_hour'] = vols['dep_utc'].dt.floor('h')
    vols['arr_hour'] = vols['arr_utc'].dt.floor('h')
    n = len(vols)
    vols = vols.merge(orig, on=['origin', 'dep_hour'], how='left', validate='many_to_one')
    vols = vols.merge(dest, on=['dest', 'arr_hour'], how='left', validate='many_to_one')
    if len(vols) != n:
        raise RuntimeError('La jointure a duplique certains vols')
    controle_fuite(vols)

    for col in (f'origin_fc{HORIZON_ORIGINE}_temperature_2m',
                f'dest_fc{HORIZON_DESTINATION}_temperature_2m'):
        couverture = vols[col].notna().mean()
        print(f'  {col}: {couverture:.1%} renseigne', flush=True)
        if couverture < COUVERTURE_MIN:
            raise RuntimeError(f'Couverture insuffisante de {col} : {couverture:.1%}')

    if SORTIE.exists():
        raise FileExistsError(f'{SORTIE} existe deja : fichier non ecrase')
    ecrire_parquet(vols, SORTIE, force=False)
    print(f'  Base finale aout produite : {SORTIE} ({len(vols):,} lignes)', flush=True)


def controle_final() -> None:
    print('\n[5/5] Vérification du schéma et des dates', flush=True)
    import pyarrow.parquet as pq
    colonnes = set(pq.read_schema(SORTIE).names)
    requises = {
        'flight_date', 'airline', 'origin', 'dest', 'weekday', 'month',
        'distance', 'dep_hour_local', 'scheduled_arr_hour_local',
        'scheduled_arr_minute_local', 'duration', 'cancelled', 'diverted',
        'delay_minutes', 'late', 'origin_fc2_temperature_2m',
        'dest_fc3_temperature_2m', '_preparation_version',
    }
    requises |= {f'origin_fc2_{x}' for x in METEO_VARS}
    requises |= {f'dest_fc3_{x}' for x in METEO_VARS}
    if not requises.issubset(colonnes):
        raise RuntimeError(f'Colonnes requises manquantes : {sorted(requises - colonnes)}')
    jours = pd.read_parquet(SORTIE, columns=['flight_date'])['flight_date']
    if not pd.to_datetime(jours).dt.strftime('%Y_%m').eq(MOIS).all():
        raise RuntimeError('Mois des vols incorrect')
    print('  Schéma et période vérifiés.', flush=True)


def preparer_aout(garder_zip: bool = False) -> None:
    print('Préparation des données d’août 2026', flush=True)
    if SORTIE.exists():
        print(f'Le fichier {SORTIE} existe deja : rien ne sera ecrase.', flush=True)
        controle_final()
        return
    print('\n[1/5] Vols BTS aout 2026', flush=True)
    etape_vols([MOIS], force=False, garder_zip=garder_zip)
    print('\n[2/5] Trafic programme aout 2026 (avec juillet pour la frontiere de mois)', flush=True)
    etape_congestion(['2026_07', MOIS], force=False)
    telecharger_previsions_aout()
    fusionner_uniquement_aout()
    controle_final()


def main() -> None:
    p = argparse.ArgumentParser(description="Préparation de la base BTS et météo GFS")
    p.add_argument("etape", nargs="?", default="complet",
                   choices=["complet", "aout", "vols", "congestion", "meteo", "fusion"])
    p.add_argument("--debut", default="2024-01")
    p.add_argument("--fin", default="2026-07")
    p.add_argument("--force", action="store_true")
    p.add_argument("--garder-zip", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.etape in ("complet", "aout"):
        if args.force:
            p.error("--force est réservé aux étapes individuelles.")
        if (args.debut, args.fin) != ("2024-01", "2026-07"):
            p.error("--debut et --fin concernent seulement les étapes individuelles.")
        if args.etape == "complet":
            mois = mois_liste("2024-01", "2026-07")
            etape_vols(mois, force=False, garder_zip=args.garder_zip)
            etape_congestion(mois, force=False)
            etape_meteo(mois, force=False)
            etape_fusion(mois, force=False)
        preparer_aout(garder_zip=args.garder_zip)
        return

    mois = mois_liste(args.debut, args.fin)
    if max(mois) > "2026_07":
        p.error("Pour août 2026, utiliser 'aout' ou 'complet'.")
    actions = {
        "vols": lambda: etape_vols(mois, args.force, args.garder_zip),
        "congestion": lambda: etape_congestion(mois, args.force),
        "meteo": lambda: etape_meteo(mois, args.force),
        "fusion": lambda: etape_fusion(mois, args.force),
    }
    actions[args.etape]()


if __name__ == "__main__":
    main()
