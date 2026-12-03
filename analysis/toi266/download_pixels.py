import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from src import tess

stamps = tess.sector_map(R / "data/tess_sectors.json")
for s in (3, 30, 97, 107, 108):
    p = Path(f"tp_s{s:04d}.fits")
    if p.exists():
        continue
    u = tess.light_curve_url(164767175, s, *stamps[s]).replace("_lc.fits", "_tp.fits")
    for _ in range(3):
        try:
            p.write_bytes(tess.get(u, timeout=600))
            print(s, p.stat().st_size // 1e6, "MB", flush=True)
            break
        except Exception as e:
            print(s, "ERR", repr(e)[:100], flush=True)
