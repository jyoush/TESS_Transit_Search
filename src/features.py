import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from config import (GAP_DAYS, GLOBAL_BINS, LOCAL_BINS, LOCAL_DURATIONS, MASK_DURATIONS,
                    MIN_TREND_WINDOW_DAYS, TREND_STEP_DAYS, TREND_WINDOW_DURATIONS)

EARTH_PER_SUN_RADIUS = 109.1
SCALED_AXIS_SUN = 4.2087  # a/R* of a 1-day orbit around a star of solar density
VIEW_BINS = (GLOBAL_BINS, LOCAL_BINS, LOCAL_BINS)


def phase_time(t, period, epoch, centre=0.0):
    """Days from the nearest transit midpoint (centre=0) or from orbital phase `centre`."""
    return ((np.asarray(t) - epoch - centre * period + period / 2) % period) - period / 2


def robust_sigma(x):
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def smooth(values, size):
    """Outlier-resistant quadratic smoothing; bins hidden by the mask are refined iteratively."""
    empty = ~np.isfinite(values)
    if empty.all():
        return values
    index = np.arange(len(values))
    values = np.interp(index, index[~empty], values[~empty])
    if len(values) < 7:
        return np.full(len(values), np.median(values))
    size = min(size, len(values) - (len(values) + 1) % 2)
    for _ in range(3):
        fitted = savgol_filter(median_filter(values, size=5, mode="nearest"), size, 2,
                               mode="nearest")
        if not empty.any():
            break
        values[empty] = fitted[empty]
    return fitted


def trend(t, y, mask, window):
    """Smooth trend of y estimated from unmasked samples, per continuous segment."""
    result = np.full(len(t), np.nan)
    size = max(5, int(round(window / TREND_STEP_DAYS)) | 1)
    for index in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > GAP_DAYS) + 1):
        keep = index[~mask[index]]
        if len(keep) < 10:
            continue
        start = t[index[0]]
        bins = ((t[keep] - start) / TREND_STEP_DAYS).astype(int)
        grid = np.arange(int((t[index[-1]] - start) / TREND_STEP_DAYS) + 1)
        medians = binned(bins + 0.5, y[keep], 0, len(grid), len(grid), fill=False)
        result[index] = np.interp(t[index], start + (grid + 0.5) * TREND_STEP_DAYS,
                                  smooth(medians, size))
    return result


def flatten(target, signals):
    """Detrend flux and centroids with every known transit on the star masked.

    signals is a list of (period, epoch, duration); the first is the one being vetted.
    Returns arrays restricted to detrendable samples, with other signals' transits removed.
    """
    t = target["time"]
    in_any = np.zeros(len(t), dtype=bool)
    other = np.zeros(len(t), dtype=bool)
    for i, (period, epoch, duration) in enumerate(signals):
        hit = np.abs(phase_time(t, period, epoch)) < MASK_DURATIONS * duration / 2
        in_any |= hit
        if i:
            other |= hit
    window = max(MIN_TREND_WINDOW_DAYS, TREND_WINDOW_DURATIONS * signals[0][2])
    flux = target["flux"].astype(float)
    base = trend(t, flux, in_any, window)
    keep = np.isfinite(base) & ~other
    out = dict(time=t[keep], raw=flux[keep], flux=(flux / base)[keep],
               sector=target["sector"][keep])
    for name in ("column", "row"):
        centroid = target[name].astype(float)
        out[name] = (centroid - trend(t, centroid, in_any, window))[keep]
    return out


def box_depth(flux, inside, sigma):
    n = int(inside.sum())
    if n == 0:
        return np.nan, np.nan, 0
    return 1 - flux[inside].mean(), sigma / np.sqrt(n), n


def binned(x, y, lo, hi, bins, fill=True):
    """Median of y in equal bins of x over [lo, hi); empty bins are interpolated if fill."""
    index = np.floor((x - lo) / (hi - lo) * bins).astype(int)
    ok = (index >= 0) & (index < bins)
    out = np.full(bins, np.nan)
    order = np.argsort(index[ok], kind="stable")
    idx, val = index[ok][order], y[ok][order]
    starts = np.flatnonzero(np.diff(idx, prepend=-1))
    sizes = np.diff(starts, append=len(idx))
    for size in np.unique(sizes):
        rows = starts[sizes == size]
        samples = val[rows[:, None] + np.arange(size)]
        out[idx[rows]] = np.median(samples, axis=1, overwrite_input=True)
    if not fill:
        return out
    filled = np.isfinite(out)
    if not filled.any():
        return np.zeros(bins)
    return np.interp(np.arange(bins), np.flatnonzero(filled), out[filled])


def views(time, flux, period, epoch, duration):
    """Folded light curve as global, local and secondary views scaled to a transit depth of 1."""
    x = phase_time(time, period, epoch)
    half = min(LOCAL_DURATIONS * duration, period / 2)
    local = binned(x, flux - 1, -half, half, LOCAL_BINS)
    scale = max(-local.min(), 1e-6)
    glob = binned(x / period, flux - 1, -0.5, 0.5, GLOBAL_BINS)
    second = binned(phase_time(time, period, epoch, 0.5), flux - 1, -half, half, LOCAL_BINS)
    return np.concatenate([glob, local, second]) / scale


def signal_features(lc, period, epoch, duration, star=None):
    """Vetting features of one periodic signal in a flattened light curve (see `flatten`)."""
    t, flux = lc["time"], lc["flux"]
    x = phase_time(t, period, epoch)
    inside, outside = np.abs(x) < duration / 2, np.abs(x) > duration
    sigma = robust_sigma(flux[outside])
    depth, depth_err, n_in = box_depth(flux, inside, sigma)
    out = dict(period=period, duration_hours=duration * 24, duration_fraction=duration / period,
               depth_ppm=depth * 1e6, snr=depth / depth_err if n_in else np.nan,
               n_in_transit=n_in, noise_ppm=sigma * 1e6)
    if n_in == 0 or not np.isfinite(sigma) or sigma == 0:
        return out

    # Transit shape: a flat-bottomed box gives 1, a V-shaped eclipse gives more.
    middle = box_depth(flux, np.abs(x) < 0.15 * duration, sigma)[0]
    out["shape"] = middle / depth if depth > 0 else np.nan
    wings = box_depth(flux, (np.abs(x) > duration / 2) & (np.abs(x) < duration), sigma)
    out["wing_ratio"] = wings[0] / depth if depth > 0 else np.nan

    # Individual transits: count, consistency, odd/even difference.
    number = np.round((t - epoch) / period).astype(int)
    cadence = np.median(np.diff(t))
    events = []
    for n in np.unique(number[inside]):
        d, e, k = box_depth(flux, inside & (number == n), sigma)
        if k >= 0.5 * duration / cadence:
            events.append((d, e))
    out["n_transits"] = len(events)
    if events:
        ds, es = map(np.array, zip(*events))
        out["transit_chi2"] = float(np.mean(((ds - depth) / es) ** 2))
        out["max_single_snr"] = float(np.max(ds / es))
    odd = box_depth(flux, inside & (number % 2 == 1), sigma)
    even = box_depth(flux, inside & (number % 2 == 0), sigma)
    if odd[2] and even[2]:
        out["odd_even_sigma"] = abs(odd[0] - even[0]) / np.hypot(odd[1], even[1])

    # Secondary eclipse: at phase 0.5, and the deepest box anywhere away from the transit.
    x2 = phase_time(t, period, epoch, 0.5)
    sec = box_depth(flux, np.abs(x2) < duration / 2, sigma)
    if sec[2]:
        out["secondary_snr"] = sec[0] / sec[1]
        out["secondary_ratio"] = sec[0] / depth if depth > 0 else np.nan
    if period > 4 * duration:
        far = np.abs(x) > 1.5 * duration
        bins = max(4, int((period - 3 * duration) / (duration / 2)))
        fold = (x[far] % period - 1.5 * duration) / (period - 3 * duration)
        index = np.minimum((fold * bins).astype(int), bins - 1)
        count = np.bincount(index, minlength=bins)
        total = np.bincount(index, weights=1 - flux[far], minlength=bins)
        pair_n, pair_s = count[:-1] + count[1:], total[:-1] + total[1:]
        ok = pair_n > 0.5 * n_in / max(len(events), 1)
        if ok.any():
            score = np.where(ok, pair_s / np.sqrt(np.maximum(pair_n, 1)) / sigma, -np.inf)
            out["dip_snr"] = float(score.max())
            best = int(score.argmax())
            out["dip_ratio"] = pair_s[best] / pair_n[best] / depth if depth > 0 else np.nan

    # Correlated noise: scatter of one-hour means against the white-noise expectation.
    hour = np.floor(t[outside] * 24).astype(np.int64)
    _, inverse, counts = np.unique(hour, return_inverse=True, return_counts=True)
    means = np.bincount(inverse, weights=flux[outside]) / counts
    full = counts >= 0.8 * counts.max()
    if full.sum() > 10:
        out["red_noise"] = robust_sigma(means[full]) / (sigma / np.sqrt(np.median(counts[full])))

    # Out-of-transit brightness variation at the orbital period (ellipsoidal, reflection).
    angle = 2 * np.pi * x[outside] / period
    design = np.column_stack([np.ones(angle.size), np.cos(angle), np.sin(angle),
                              np.cos(2 * angle), np.sin(2 * angle)])
    coef = np.linalg.lstsq(design, lc["raw"][outside], rcond=None)[0]
    out["harmonic1_ppm"] = float(np.hypot(coef[1], coef[2]) * 1e6)
    out["harmonic2_ppm"] = float(np.hypot(coef[3], coef[4]) * 1e6)
    out["harmonic2_ratio"] = out["harmonic2_ppm"] / (depth * 1e6) if depth > 0 else np.nan

    # Centroid motion in transit: light lost from a neighbouring star shifts the centroid.
    shifts = []
    for name in ("column", "row"):
        c = lc[name]
        noise = robust_sigma(c[outside]) / np.sqrt(n_in)
        shifts.append((c[inside].mean() - np.median(c[outside]), noise))
    (dc, ec), (dr, er) = shifts
    if ec > 0 and er > 0:
        out["centroid_sigma"] = float(np.hypot(dc / ec, dr / er))
        out["centroid_offset_pixels"] = float(np.hypot(dc, dr) / depth) if depth > 0 else np.nan

    if star:
        out.update(star_features(depth, period, duration, **star))
    return out


def star_features(depth, period, duration, tmag=np.nan, teff=np.nan, logg=np.nan,
                  rstar=np.nan, mstar=np.nan, crowding=np.nan):
    out = dict(tmag=tmag, teff=teff, logg=logg, rstar=rstar, crowding=crowding)
    out["planet_radius_earth"] = (np.sqrt(depth) * rstar * EARTH_PER_SUN_RADIUS
                                  if depth > 0 else np.nan)
    density = mstar / rstar ** 3 if np.isfinite(mstar) else 10 ** (logg - 4.438) / rstar
    if np.isfinite(density) and density > 0:
        circular = period / (np.pi * SCALED_AXIS_SUN * period ** (2 / 3) * density ** (1 / 3))
        out["duration_ratio"] = duration / circular
    return out
