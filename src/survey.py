"""Blind search of many stars, and the tables the candidate ranking is built from."""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import inject
from src.features import robust_sigma
from src.search import same_period, search
from src.tess import load_target

STAR = ("tmag", "teff", "logg", "rstar")


def star_properties(target, star):
    """`star`, or the properties stored with the light curves, plus the mean crowding."""
    if star is None:
        star = dict(zip(STAR, target.get("star", [np.nan] * 4)))
    return dict(star, crowding=float(np.nanmean(target["crowding"])))


def star_rows(cache, tic, known, star, inverted):
    """Detections on one star. `inverted` flips the light curve, so that brightenings are
    searched as if they were dips: a null test in which no real transit can be found."""
    target = load_target(cache, tic)
    if target is None:
        return []
    star = star_properties(target, star)
    if inverted:
        target = dict(target, flux=(2 - target["flux"]).astype(np.float32))
    sectors = len(np.unique(target["sector"]))
    return [dict(tic=tic, inverted=inverted, sectors_used=sectors, **row)
            for row in search(target, known, star) if row["detected"]]


def run(cache, tics, known=None, stars=None, inverted=False, jobs=-1):
    """Search every star in `tics`; `known` maps a star to signals to mask beforehand and
    `stars` to its catalogued properties (default: those stored with the light curves)."""
    return each_star(star_rows, cache, tics, known, stars, inverted, jobs)


def star_scatter(cache, tic):
    target = load_target(cache, tic)
    if target is None:
        return np.nan, 0
    flux, sectors = target["flux"].astype(float), target["sector"]
    return max(robust_sigma(np.diff(flux[sectors == sector])) / np.sqrt(2)
               for sector in np.unique(sectors)), len(flux)


def scatter(cache, tics, jobs=-1):
    """Per star, the `scatter` of its flux from one point to the next, relative to its
    brightness, in its noisiest sector (NaN without a light curve), and the number of
    `points` of its light curve. Slow variability does not count. Targets too faint for
    TESS scatter by more than their own brightness: their light curves are noise in which
    no transit could be seen."""
    values = Parallel(n_jobs=jobs, batch_size=64)(
        delayed(star_scatter)(cache, tic) for tic in tics)
    return pd.DataFrame(values, index=list(tics), columns=["scatter", "points"])


def toi_inputs(tois):
    """Per star: the catalogued signals to mask and the star's properties."""
    known, stars = {}, {}
    for tic, group in tois.groupby("tic"):
        known[tic] = [(r.period, r.epoch, r.duration) for r in group.itertuples()]
        first = group.iloc[0]
        stars[tic] = {key: first[key] for key in STAR + ("mstar",)}
    return known, stars


def same_transits(row, planet):
    """Whether a detection is the injected planet: its period or a harmonic of it, with a
    transit within one injected duration of an injected one. A dip the star already had
    at the same period does not count."""
    harmonic = same_period(row["period"], planet["period"])
    if harmonic is None:
        return False
    step = planet["period"] * min(harmonic, 1)
    offset = (row["epoch"] - planet["epoch"] + step / 2) % step - step / 2
    return abs(offset) <= planet["duration"]


def injected_row(cache, tic, known, star, seed):
    """Search one star after adding a fake planet (see `inject.draw`).

    Returns what was injected with the detection that matches its period and transit
    times, or with `detected` false when the search missed it. Other detections on the
    star are dropped.
    """
    target = load_target(cache, tic)
    if target is None:
        return []
    planet = inject.draw(np.random.default_rng([seed, int(tic)]), target)
    star = star_properties(target, star)
    out = dict(tic=tic, inverted=False, sectors_used=len(np.unique(target["sector"])),
               detected=False, **{f"injected_{key}": value for key, value in planet.items()})
    for row in search(inject.inject(target, planet), known, star):
        if row["detected"] and same_transits(row, planet):
            return [dict(out, **row)]
    return [out]


def run_injected(cache, tics, known=None, stars=None, seed=0, jobs=-1):
    """Inject one fake planet into every star in `tics` and search for it."""
    return each_star(injected_row, cache, tics, known, stars, seed, jobs)


def each_star(function, cache, tics, known, stars, option, jobs):
    """The rows `function(cache, tic, known, star, option)` returns for every star, in
    parallel, as one table."""
    known, stars = known or {}, stars or {}
    results = Parallel(n_jobs=jobs, batch_size=8)(
        delayed(function)(cache, tic, known.get(tic, ()), stars.get(tic), option)
        for tic in tics)
    return pd.DataFrame([row for result in results for row in result])


def save_share(folder, share, shares, sectors, found, counts):
    """Save the detections and star counts of one machine's share of a search."""
    folder.mkdir(parents=True, exist_ok=True)
    name = f"share_{share}_of_{shares}"
    found.to_csv(folder / f"{name}.csv.gz", index=False, float_format="%.6g")
    (folder / f"{name}.json").write_text(json.dumps(dict(
        share=share, shares=shares, sectors=sectors, counts=counts.to_dict("records"))))


def combine_shares(folder, sectors):
    """Detections and star counts of a search run as shares on several machines.

    Every share of the same split and sectors must be there exactly once.
    """
    notes = [json.loads(path.read_text()) for path in sorted(folder.glob("share_*_of_*.json"))]
    if not notes:
        raise SystemExit(f"No shares in {folder}")
    shares = notes[0]["shares"]
    if any(note["shares"] != shares or note["sectors"] != sectors for note in notes):
        raise SystemExit("The shares are not from one search of these sectors")
    if sorted(note["share"] for note in notes) != list(range(1, shares + 1)):
        raise SystemExit(f"Need shares 1 to {shares}, have "
                         f"{sorted(note['share'] for note in notes)}")
    found = pd.concat([pd.read_csv(folder / f"share_{note['share']}_of_{shares}.csv.gz",
                                   low_memory=False) for note in notes], ignore_index=True)
    counts = pd.concat([pd.DataFrame(note["counts"]) for note in notes])
    return found, counts.groupby("sample", sort=False).sum().reset_index()
