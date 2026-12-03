import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from src import tess
from astropy.io import fits

tic = 164767175
stamps = tess.sector_map(R / "data/tess_sectors.json")
for s in (3, 30, 97, 107, 108):
    p = Path(f"lc_s{s:04d}.fits")
    if not p.exists():
        p.write_bytes(tess.get(tess.light_curve_url(tic, s, *stamps[s])))
    with fits.open(p) as h:
        d, hd, pr = h[1].data, h[1].header, h[0].header
        print(
            s,
            len(d),
            "CROWDSAP",
            hd.get("CROWDSAP"),
            "FLFRCSAP",
            hd.get("FLFRCSAP"),
            "cam/ccd",
            pr.get("CAMERA"),
            pr.get("CCD"),
            "Tmag",
            pr.get("TESSMAG"),
            "Teff",
            pr.get("TEFF"),
            "R",
            pr.get("RADIUS"),
            "logg",
            pr.get("LOGG"),
            "RA/Dec",
            pr.get("RA_OBJ"),
            pr.get("DEC_OBJ"),
            "dumps",
            int(((d["QUALITY"] & 32) > 0).sum()),
        )
