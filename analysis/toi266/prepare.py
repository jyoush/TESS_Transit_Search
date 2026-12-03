"""Build the five-sector data set for TIC 164767175 from the raw SPOC files."""

import numpy as np
from astropy.io import fits

out = {k: [] for k in ("time", "flux", "sap", "err", "column", "row", "sector", "bkg")}
dumps = []
for s in (3, 30, 97, 107, 108):
    with fits.open(f"lc_s{s:04d}.fits") as h:
        d = h[1].data
        q = d["QUALITY"]
        t = np.asarray(d["TIME"], float)
        dumps += list(t[((q & 32) > 0) & np.isfinite(t)])
        f = np.asarray(d["PDCSAP_FLUX"], float)
        sap = np.asarray(d["SAP_FLUX"], float)
        g = (
            (q == 0)
            & np.isfinite(t)
            & np.isfinite(f)
            & np.isfinite(d["MOM_CENTR1"])
            & np.isfinite(d["MOM_CENTR2"])
            & np.isfinite(sap)
        )
        m = np.median(f[g])
        out["time"].append(t[g])
        out["flux"].append(f[g] / m)
        out["err"].append(np.asarray(d["PDCSAP_FLUX_ERR"], float)[g] / m)
        out["sap"].append(sap[g] / np.median(sap[g]))
        out["column"].append(np.asarray(d["MOM_CENTR1"], float)[g])
        out["row"].append(np.asarray(d["MOM_CENTR2"], float)[g])
        out["bkg"].append(np.asarray(d["SAP_BKG"], float)[g])
        out["sector"].append(np.full(g.sum(), s, np.int16))
np.savez("toi266.npz", dumps=np.array(dumps), **{k: np.concatenate(v) for k, v in out.items()})
print({k: len(np.concatenate(v)) for k, v in out.items()}, len(dumps))
