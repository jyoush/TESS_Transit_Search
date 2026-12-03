import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.features import flatten, signal_features
from src.tess import load_target

STAR = ("tmag", "teff", "logg", "rstar", "mstar")
KEYS = ("toi", "tic", "disposition", "label")


def toi_rows(cache, tic, group):
    """Features for every catalogued signal on one star."""
    target = load_target(cache, tic)
    if target is None:
        return []
    signals = [(r.period, r.epoch, r.duration) for r in group.itertuples()]
    crowding = float(np.nanmean(target["crowding"]))
    sectors = len(np.unique(target["sector"]))
    rows = []
    for i, r in enumerate(group.itertuples()):
        lc = flatten(target, [signals[i]] + signals[:i] + signals[i + 1:])
        star = {k: getattr(r, k) for k in STAR} | {"crowding": crowding}
        row = {k: getattr(r, k) for k in KEYS} | {"sectors_used": sectors}
        row.update(signal_features(lc, r.period, r.epoch, r.duration, star))
        if row["n_in_transit"] == 0:
            continue
        rows.append(row)
    return rows


def build(tois, cache, jobs=-1):
    """Feature table for every TOI with two-minute data in the cache."""
    groups = [(tic, group) for tic, group in tois.groupby("tic")]
    results = Parallel(n_jobs=jobs, batch_size=16)(
        delayed(toi_rows)(cache, tic, group) for tic, group in groups)
    table = pd.DataFrame(row for result in results for row in result)
    return table.sort_values("toi", kind="stable", ignore_index=True)
