import io
import json
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits

from config import (BJD_OFFSET, FALSE_LABELS, LIGHT_CURVE_URL, MAX_SECTORS, PLANET_LABELS,
                    SECTOR_SCRIPT_URL)

COLUMNS = {"TIC ID": "tic", "TOI": "toi", "TFOPWG Disposition": "disposition",
           "TESS Mag": "tmag", "Epoch (BJD)": "epoch_bjd", "Period (days)": "period",
           "Duration (hours)": "duration_hours",
           "Stellar Eff Temp (K)": "teff", "Stellar log(g) (cm/s^2)": "logg",
           "Stellar Radius (R_Sun)": "rstar", "Stellar Mass (M_Sun)": "mstar",
           "Sectors": "sectors"}
STAR_KEYS = ("TESSMAG", "TEFF", "LOGG", "RADIUS")  # tmag, teff, logg, rstar in file headers
TARGET = re.compile(r"-s\d{4}-(\d{16})-\d{4}-s_lc\.fits")


def get(url, timeout=120, headers=None):
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def tidy_tois(raw):
    """Keep the columns the vetter uses and attach labels (1 planet, 0 false positive)."""
    tois = raw[list(COLUMNS)].rename(columns=COLUMNS)
    tois = tois[(tois.period > 0) & (tois.duration_hours > 0) & tois.epoch_bjd.notna()]
    tois = tois[tois.duration_hours / 24 < tois.period / 2].copy()
    tois["label"] = np.select([tois.disposition.isin(PLANET_LABELS),
                               tois.disposition.isin(FALSE_LABELS)], [1.0, 0.0], np.nan)
    tois["epoch"] = tois.epoch_bjd - BJD_OFFSET
    tois["duration"] = tois.duration_hours / 24
    return tois.sort_values("toi").reset_index(drop=True)


def sector_map(path):
    """Sector -> (file timestamp, spacecraft configuration id) from the study snapshot."""
    known = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): tuple(v) for k, v in known.items()}


def light_curve_url(tic, sector, stamp, scid):
    name = f"{int(tic):016d}"
    return LIGHT_CURVE_URL.format(sector=sector, a=name[:4], b=name[4:8], c=name[8:12],
                                  d=name[12:], stamp=stamp, tic=name, scid=scid)


def read_light_curve(payload):
    """Good-quality samples of one SPOC two-minute light curve, flux scaled to median 1."""
    with fits.open(io.BytesIO(payload)) as hdul:
        data, header, primary = hdul[1].data, hdul[1].header, hdul[0].header
        flux = np.asarray(data["PDCSAP_FLUX"], dtype=float)
        good = ((data["QUALITY"] == 0) & np.isfinite(data["TIME"]) & np.isfinite(flux)
                & np.isfinite(data["MOM_CENTR1"]) & np.isfinite(data["MOM_CENTR2"]))
        if good.sum() < 100 or np.median(flux[good]) <= 0:
            return None
        scale = np.median(flux[good])
        return dict(time=np.asarray(data["TIME"], dtype=float)[good],
                    flux=(flux[good] / scale).astype(np.float32),
                    column=np.asarray(data["MOM_CENTR1"], dtype=np.float32)[good],
                    row=np.asarray(data["MOM_CENTR2"], dtype=np.float32)[good],
                    crowding=float(header.get("CROWDSAP", np.nan)),
                    star=[primary.get(key) or np.nan for key in STAR_KEYS])


LIGHT_CURVE_KEYS = ("time", "flux", "column", "row")


def join_parts(parts):
    """One light curve from (sector, light curve) pairs, with the `sector` of every point."""
    arrays = {k: np.concatenate([p[k] for _, p in parts]) for k in LIGHT_CURVE_KEYS}
    arrays["sector"] = np.concatenate([np.full(p["time"].size, s, dtype=np.int16)
                                       for s, p in parts])
    return arrays


def fetch_target(tic, sectors, stamps, cache, max_sectors=MAX_SECTORS):
    """Download up to max_sectors two-minute light curves for one star into cache.

    A cached star is fetched again only when it holds fewer than max_sectors light curves
    and the catalogue lists a sector that was not tried before.
    """
    path = cache / f"{int(tic)}.npz"
    sectors = sorted(sector for sector in sectors if sector in stamps)  # chronological
    if path.exists():
        with np.load(path) as data:
            tried = set(data["tried"]) if "tried" in data.files else set()
            complete = data["crowding"].size >= max_sectors
        if complete or set(sectors) <= tried:
            return path
    parts = []
    for sector in sectors:
        try:
            part = read_light_curve(get(light_curve_url(tic, sector, *stamps[sector])))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                continue
            raise
        if part is not None:
            parts.append((sector, part))
        if len(parts) == max_sectors:
            break
    arrays = join_parts(parts) if parts else dict(
        {k: np.array([]) for k in LIGHT_CURVE_KEYS}, sector=np.array([], dtype=np.int16))
    np.savez_compressed(
        path, **arrays,
        crowding=np.array([p["crowding"] for _, p in parts]),
        star=np.array(parts[0][1].get("star", [np.nan] * 4) if parts else [], dtype=float),
        tried=np.array(sectors, dtype=np.int16))
    return path


def parse_sectors(text):
    return [int(s) for s in str(text).split(",") if s.strip().isdigit()]


def toi_sectors(tois):
    """Star -> sectors the catalogue lists for it."""
    return tois.groupby("tic").sectors.first().map(parse_sectors).to_dict()


def sector_targets(sector):
    """Stars with a two-minute light curve in one sector."""
    script = get(SECTOR_SCRIPT_URL.format(sector=sector), 300).decode("ascii", "replace")
    return sorted({int(tic) for tic in TARGET.findall(script)})


def fetch_all(targets, stamps, cache, workers=16, log=print):
    """Download the light curves of every star in `targets` (star -> sectors) into cache."""
    cache.mkdir(parents=True, exist_ok=True)

    def job(item):
        for _ in range(3):
            try:
                return fetch_target(item[0], item[1], stamps, cache)
            except Exception as error:  # network hiccups: retry, then skip the star
                last = error
        log(f"TIC {item[0]}: {last}")

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(job, targets.items()), 1):
            if i % 250 == 0:
                log(f"{i}/{len(targets)} stars downloaded")


def load_target(cache, tic):
    path = cache / f"{int(tic)}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        target = {k: data[k] for k in data.files}
    return target if target["time"].size else None
