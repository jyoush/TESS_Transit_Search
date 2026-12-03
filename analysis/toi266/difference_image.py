"""Difference imaging: where on the sky does the 5.84 d dip come from?"""

import numpy as np
import json
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import shift as nshift
from scipy.optimize import minimize
from common import phase_time, CAND

B = (10.75111, 3962.6010, 2.9 / 24)
C = (19.60535, 3966.5919, 4.3 / 24)
P, E, dur = CAND


def diff_image(t, cube, epoch):
    ph = phase_time(t, P, epoch)
    n = np.round((t - epoch) / P).astype(int)
    imgs = []
    bad = (np.abs(phase_time(t, *B[:2])) < B[2]) | (np.abs(phase_time(t, *C[:2])) < C[2])
    for k in np.unique(n):
        m = (n == k) & ~bad
        ins = m & (np.abs(ph) < dur / 2)
        pre = m & (ph < -0.75 * dur) & (ph > -3 * dur)
        post = m & (ph > 0.75 * dur) & (ph < 3 * dur)
        if ins.sum() < 40 or pre.sum() < 60 or post.sum() < 60:
            continue
        imgs.append(0.5 * (cube[pre].mean(0) + cube[post].mean(0)) - cube[ins].mean(0))
    return np.array(imgs)


def fit_offset(D, I, sig, mask):
    def chi(p):
        dx, dy = p
        M = nshift(I, (dy, dx), order=3, mode="nearest")
        a = np.sum(D[mask] * M[mask] / sig[mask] ** 2) / np.sum(M[mask] ** 2 / sig[mask] ** 2)
        return np.sum(((D - a * M)[mask] / sig[mask]) ** 2)

    best = min(
        (
            minimize(chi, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4))
            for x0 in ([0, 0], [1, 0], [-1, 0], [0, 1], [0, -1])
        ),
        key=lambda r: r.fun,
    )
    dx, dy = best.x
    M = nshift(I, (dy, dx), order=3, mode="nearest")
    a = np.sum(D[mask] * M[mask] / sig[mask] ** 2) / np.sum(M[mask] ** 2 / sig[mask] ** 2)
    return dx, dy, a, best.fun


res = {}
store = {}
rng = np.random.default_rng(3)
for s in (3, 30, 97, 107, 108):
    with fits.open(f"tp_s{s:04d}.fits") as h:
        d = h[1].data
        q = (d["QUALITY"] == 0) & np.isfinite(d["TIME"])
        t = np.asarray(d["TIME"], float)[q]
        cube = np.asarray(d["FLUX"], float)[q]
        ap = h[2].data
        w = WCS(h[2].header)
    ok = np.isfinite(cube).all(axis=(1, 2))
    t, cube = t[ok], cube[ok]
    I = np.median(cube, 0)
    obs = diff_image(t, cube, E)
    Dm = obs.mean(0)
    null = [diff_image(t, cube, E + x * P) for x in np.linspace(0.08, 0.92, 43)]
    null = np.array([x.mean(0) for x in null if len(x) >= max(2, len(obs) - 1)])
    sig = null.std(0)
    cy, cx = np.unravel_index(np.argmax(I), I.shape)
    yy, xx = np.indices(I.shape)
    mask = (np.abs(yy - cy) <= 2) & (np.abs(xx - cx) <= 2)
    dx, dy, a, chi = fit_offset(Dm, I, sig, mask)
    # on-target simulations: scaled star image plus real noise maps taken at other orbital phases
    sims = np.array([fit_offset(a * I + nz, I, sig, mask)[:2] for nz in null])
    # local pixel scale / orientation
    r0, d0 = w.all_pix2world(cx, cy, 0)
    r1, d1 = w.all_pix2world(cx + 1, cy, 0)
    r2, d2 = w.all_pix2world(cx, cy + 1, 0)
    J = (
        np.array(
            [
                [(r1 - r0) * np.cos(np.deg2rad(d0)), (r2 - r0) * np.cos(np.deg2rad(d0))],
                [d1 - d0, d2 - d0],
            ]
        )
        * 3600
    )
    sky = J @ np.array([dx, dy])
    simsky = (J @ sims.T).T
    apflux = float(I[(ap & 2) > 0].sum())
    apdip = float(Dm[(ap & 2) > 0].sum())
    res[s] = dict(
        transits=len(obs),
        dx=float(dx),
        dy=float(dy),
        depth_fit_ppm=float(a * 1e6),
        aperture_depth_ppm=apdip / apflux * 1e6,
        east_arcsec=float(sky[0]),
        north_arcsec=float(sky[1]),
        sim_sd_east=float(simsky[:, 0].std()),
        sim_sd_north=float(simsky[:, 1].std()),
        sim_median_radius=float(np.median(np.hypot(*simsky.T))),
        n_null=len(null),
        peak_pixel_snr=float((Dm / sig)[cy, cx]),
        chi2=float(chi),
        npix=int(mask.sum()),
    )
    store[f"I{s}"] = I
    store[f"D{s}"] = Dm
    store[f"S{s}"] = sig
    print(s, json.dumps(res[s]), flush=True)
E_ = np.array([res[s]["east_arcsec"] for s in res])
N_ = np.array([res[s]["north_arcsec"] for s in res])
se = np.array([res[s]["sim_sd_east"] for s in res])
sn = np.array([res[s]["sim_sd_north"] for s in res])
we, wn = 1 / se**2, 1 / sn**2
e = np.sum(we * E_) / we.sum()
n = np.sum(wn * N_) / wn.sum()
ee, en = 1 / np.sqrt(we.sum()), 1 / np.sqrt(wn.sum())
res["combined"] = dict(
    east_arcsec=float(e),
    north_arcsec=float(n),
    err_east=float(ee),
    err_north=float(en),
    offset=float(np.hypot(e, n)),
    sigma=float(np.sqrt((e / ee) ** 2 + (n / en) ** 2)),
    radius_3sigma=float(np.hypot(e, n) + 3 * max(ee, en)),
)
print(json.dumps(res["combined"]))
json.dump(res, open("output/diffimg.json", "w"), indent=1, default=float)
np.savez("diffimg.npz", **store)
