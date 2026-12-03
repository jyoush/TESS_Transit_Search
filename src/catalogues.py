"""Published lists of periodic signals on TESS stars, used to tell known signals from new."""
import io
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from config import BINARIES_URL, CTOI_URL, MATCH_TOLERANCE, PLANETS_URL, TCE_URL
from src.search import same_period
from src.tess import get

# Checked in this order; the first list holding a signal names it.
SOURCES = ("TOI", "confirmed planet", "community candidate", "eclipsing binary",
           "pipeline detection")


def entries(tic, period, source, name):
    table = pd.DataFrame(dict(tic=pd.to_numeric(tic, errors="coerce"),
                              period=pd.to_numeric(period, errors="coerce"),
                              source=source, name=np.asarray(name, dtype=str)))
    return table[(table.period > 0) & table.tic.notna()].astype({"tic": np.int64})


def pipeline_detections():
    """Every threshold-crossing event of NASA's SPOC pipeline, one file per search."""
    names = re.findall(r'href="(tess[^"]+tcestats\.csv)"', get(TCE_URL).decode())

    def read(name):
        table = pd.read_csv(io.BytesIO(get(TCE_URL + name, 600)), comment="#",
                            usecols=["ticid", "tce_period", "sectors"])
        return entries(table.ticid, table.tce_period, "pipeline detection", table.sectors)

    with ThreadPoolExecutor(8) as pool:
        return pd.concat(list(pool.map(read, names)))


def download(tois, path):
    """Fetch every list and save one table: tic, period, source, name."""
    ctoi = pd.read_csv(io.BytesIO(get(CTOI_URL, 600)))
    planets = pd.read_csv(io.BytesIO(get(PLANETS_URL, 600)))
    binaries = pd.read_csv(io.BytesIO(get(BINARIES_URL, 600)))
    table = pd.concat([
        entries(tois["TIC ID"], tois["Period (days)"], "TOI",
                tois["TOI"].astype(str) + " " + tois["TFOPWG Disposition"].fillna("")),
        entries(planets.tic_id.astype(str).str.replace("TIC ", ""), planets.pl_orbper,
                "confirmed planet", planets.pl_name),
        entries(ctoi["TIC ID"], ctoi["Period (days)"], "community candidate", ctoi["CTOI"]),
        entries(binaries.tess_id, binaries.period, "eclipsing binary", binaries.signal_id),
        pipeline_detections()])
    table = table.drop_duplicates(["tic", "source", "period"])
    table.to_csv(path, index=False, float_format="%.8g")
    return table


def match(signals, catalogue, tolerance=MATCH_TOLERANCE):
    """Add `catalogue` (the list holding each signal's period, '' if none), `catalogue_name`
    and `star_lists` (every list that has any signal on the star)."""
    order = {source: i for i, source in enumerate(SOURCES)}
    stars = {tic: group.sort_values("source", key=lambda s: s.map(order))
             for tic, group in catalogue[catalogue.tic.isin(signals.tic)].groupby("tic")}
    found, names, lists = [], [], []
    for tic, period in zip(signals.tic, signals.period):
        group = stars.get(tic)
        hit = ("", "")
        if group is not None:
            for other, source, name in zip(group.period, group.source, group.name):
                if same_period(period, other, tolerance):
                    hit = (source, name)
                    break
        found.append(hit[0])
        names.append(hit[1])
        lists.append("" if group is None else
                     "; ".join(s for s in SOURCES if s in set(group.source)))
    return signals.assign(catalogue=found, catalogue_name=names, star_lists=lists)
