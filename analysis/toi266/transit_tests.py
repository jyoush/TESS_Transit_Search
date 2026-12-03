import numpy as np
from common import CAND, D, SEC, T, detrend, phase_time, window

B = (10.75111, 3962.6010, 2.9 / 24)
C = (19.60535, 3966.5919, 4.3 / 24)
P, E, dur = CAND
other = window(*B, 1.0) | window(*C, 1.0)
hide = other | window(P, E, dur, 1.5)
res = {}


def series(name):
    y = D[name].astype(float)
    base = detrend(y, hide)
    ok = np.isfinite(base) & ~other
    return ok, (y / base if name in ("flux", "sap") else y - base)


ok, f = series("flux")
ph = phase_time(T, P, E)
n = np.round((T - E) / P).astype(int)


def depth(mask, flux=f, inw=dur / 2, lo=0.75, hi=3.0):
    ins = mask & ok & (np.abs(ph) < inw)
    out = mask & ok & (np.abs(ph) > lo * dur) & (np.abs(ph) < hi * dur)
    if ins.sum() < 10 or out.sum() < 10:
        return np.nan, np.nan, 0
    return (
        (np.mean(flux[out]) - np.mean(flux[ins])) * 1e6,
        np.sqrt(np.var(flux[ins]) / ins.sum() + np.var(flux[out]) / out.sum()) * 1e6,
        int(ins.sum()),
    )


all_ = np.ones(len(T), bool)
d0, e0, n0 = depth(all_)
print("ALL depth %.0f +- %.0f ppm (white) SNR %.1f, in-transit points %d" % (d0, e0, d0 / e0, n0))
rows = []
for k in np.unique(n[np.abs(ph) < dur / 2]):
    m = n == k
    d, e, c = depth(m)
    if c < 20:
        continue
    tc = E + k * P
    rows.append((int(k), tc, int(SEC[m][0]), c, d, e, float(np.min(np.abs(D["dumps"] - tc)))))
tr = np.array([(r[4], r[5]) for r in rows])
w = 1 / tr[:, 1] ** 2
wm = np.sum(w * tr[:, 0]) / w.sum()
chi = np.sum(w * (tr[:, 0] - wm) ** 2)
print(
    "transits",
    len(rows),
    "weighted mean %.0f +- %.0f; scatter-based error %.0f; chi2 %.1f for %d dof"
    % (
        wm,
        1 / np.sqrt(w.sum()),
        np.std(tr[:, 0], ddof=1) / np.sqrt(len(rows)),
        chi,
        len(rows) - 1,
    ),
)
for r in rows:
    print("  n=%4d tc=%.2f s%3d pts=%3d depth=%5.0f+-%3.0f  dump %.2f d" % r)
print(
    "positive transits %d/%d; >1sigma positive %d; deepest share of total signal %.2f"
    % (
        (tr[:, 0] > 0).sum(),
        len(rows),
        (tr[:, 0] > tr[:, 1]).sum(),
        (tr[:, 0] * w).max() / np.sum(tr[:, 0] * w),
    )
)
for s in np.unique(SEC):
    d, e, c = depth(SEC == s)
    d2, e2, _ = depth(SEC != s)
    print(
        "sector %3d: depth %4.0f+-%3.0f (%.1f) | without it: %4.0f+-%3.0f (%.1f)"
        % (s, d, e, d / e, d2, e2, d2 / e2)
    )
do, eo, _ = depth(n % 2 == 1)
de, ee, _ = depth(n % 2 == 0)
print(
    "odd %.0f+-%.0f even %.0f+-%.0f diff %.1f sigma"
    % (do, eo, de, ee, (do - de) / np.hypot(eo, ee))
)
ph2 = phase_time(T, P, E + P / 2)
ins = ok & (np.abs(ph2) < dur / 2)
out = ok & (np.abs(ph2) > 0.75 * dur) & (np.abs(ph2) < 3 * dur)
sd = (np.mean(f[out]) - np.mean(f[ins])) * 1e6
se = np.sqrt(np.var(f[ins]) / ins.sum() + np.var(f[out]) / out.sum()) * 1e6
print("secondary at phase 0.5: %.0f+-%.0f ppm" % (sd, se))
_, fs = series("sap")
ds, es, _ = depth(all_, fs)
print("SAP depth %.0f+-%.0f" % (ds, es))
for name in ("column", "row", "bkg"):
    okc, c = series(name)
    ins = okc & (np.abs(ph) < dur / 2)
    out = okc & (np.abs(ph) > 0.75 * dur) & (np.abs(ph) < 3 * dur)
    sh = np.mean(c[ins]) - np.mean(c[out])
    se = np.sqrt(np.var(c[ins]) / ins.sum() + np.var(c[out]) / out.sum())
    res[name] = (sh, se)
    print(
        name,
        "in-out %.2e +- %.2e (%.1f sigma)" % (sh, se, sh / se),
        "| per sector:",
        " ".join(
            "%d:%.1e(%.1f)"
            % (
                s,
                *(lambda a, b: (a, a / b))(
                    np.mean(c[ins & (SEC == s)]) - np.mean(c[out & (SEC == s)]),
                    np.sqrt(
                        np.var(c[ins & (SEC == s)]) / (ins & (SEC == s)).sum()
                        + np.var(c[out & (SEC == s)]) / (out & (SEC == s)).sum()
                    ),
                ),
            )
            for s in np.unique(SEC)
        ),
    )
dd = d0 * 1e-6
off = np.hypot(res["column"][0], res["row"][0]) / dd
offe = np.hypot(res["column"][1], res["row"][1]) / dd
print(
    "implied source offset %.2f +- %.2f pix = %.1f +- %.1f arcsec; 3-sigma radius %.1f arcsec"
    % (off, offe, off * 21, offe * 21, 3 * offe * 21)
)
# duration scan: depth SNR vs assumed duration, and depth at shifted phases (false-alarm sanity)
for w_ in (1.0, 1.5, 2.2, 3.0, 4.0):
    d, e, _ = depth(all_, inw=w_ / 48, lo=max(0.75, w_ / 2.208 * 0.6))
    print("box %.1f h: %.0f+-%.0f (%.1f)" % (w_, d, e, d / e))
sn = []
for shift in np.linspace(0.08, 0.92, 43):
    p2 = phase_time(T, P, E + shift * P)
    ins = ok & (np.abs(p2) < dur / 2)
    out = ok & (np.abs(p2) > 0.75 * dur) & (np.abs(p2) < 3 * dur)
    sn.append(
        (np.mean(f[out]) - np.mean(f[ins]))
        / np.sqrt(np.var(f[ins]) / ins.sum() + np.var(f[out]) / out.sum())
    )
sn = np.array(sn)
print(
    "same test at 43 other phases: SNR mean %.2f std %.2f min %.1f max %.1f"
    % (sn.mean(), sn.std(), sn.min(), sn.max())
)
np.savez("detrended.npz", t=T[ok], f=f[ok], sec=SEC[ok], err=D["err"][ok])
