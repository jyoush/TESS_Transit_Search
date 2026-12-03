"""Test a candidate in sectors the search never used."""
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.timeseries import BoxLeastSquares

from config import CHECK_PERIOD_WINDOW, CHECK_TRIALS, CV_SEED
from src.features import phase_time
from src.search import prepare, same_period
from src.tess import get, join_parts, light_curve_url, read_light_curve


def unseen_sectors(tic, used, stamps, workers=16):
    """Light curves of every sector with two-minute data that is not in `used`."""
    def fetch(sector):
        for _ in range(3):
            try:
                return read_light_curve(get(light_curve_url(tic, sector, *stamps[sector])))
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return None
            except OSError:
                continue
    sectors = [s for s in sorted(stamps) if s not in set(used)]
    with ThreadPoolExecutor(workers) as pool:
        parts = [(s, p) for s, p in zip(sectors, pool.map(fetch, sectors)) if p is not None]
    if not parts:
        return None
    return join_parts(parts)


def best_snr(series, period, duration):
    """Strongest box of this duration at any period within the window around `period`."""
    t, flux, _, noise = series
    span = max(np.ptp(t), 27.0)
    step = duration / (8 * span * period)
    frequency = np.arange((1 - CHECK_PERIOD_WINDOW) / period,
                          (1 + CHECK_PERIOD_WINDOW) / period, step)
    power = BoxLeastSquares(t, flux, dy=noise).power(1 / frequency, duration, objective="snr")
    i = int(np.argmax(power.depth_snr))
    return float(power.depth_snr[i]), float(power.period[i]), float(power.depth[i])


def box_snr(series, period, epoch, duration):
    """Depth (ppm) and SNR of a box at exactly this ephemeris, nothing fitted."""
    t, flux, _, noise = series
    inside = np.abs(phase_time(t, period, epoch)) < duration / 2
    if not inside.any():
        return np.nan, np.nan
    depth = np.mean(flux[~inside]) - np.mean(flux[inside])
    return float(depth * 1e6), float(depth / np.sqrt(np.mean(noise[inside] ** 2) / inside.sum()))


def held_out(target, signal, known=(), trials=CHECK_TRIALS, seed=CV_SEED):
    """How a candidate (period, epoch, duration) fares in light curves it was not found in.

    `predicted_*` measure the dip exactly where the candidate's ephemeris puts it; `refit_*`
    let the period move within the window, which allows for the ephemeris drifting over
    years. Each p-value is the share of random other periods, treated the same way, that
    give a dip at least as strong (ten times as many for the cheaper predicted test).
    Nothing is masked while detrending, so that the candidate and the random periods are
    treated alike; this makes depths read about a quarter shallow.
    """
    period, epoch, duration = signal
    out = dict(new_sectors=len(np.unique(target["sector"])))
    series = prepare(target, list(known))
    if series is None:
        return out
    depth, snr = box_snr(series, period, epoch, duration)
    refit_snr, refit_period, refit_depth = best_snr(series, period, duration)
    rng = np.random.default_rng(seed)
    fixed, fitted = [], []
    while len(fixed) < 10 * trials:
        other = period * rng.uniform(0.7, 1.4)
        if any(same_period(other, p, 0.02) for p in [period] + [k[0] for k in known]):
            continue
        fixed.append(box_snr(series, other, epoch + rng.uniform(0, other), duration)[1])
        if len(fitted) < trials:
            fitted.append(best_snr(series, other, duration)[0])

    def p_value(value, null):
        null = [n for n in null if np.isfinite(n)]
        if not np.isfinite(value) or not null:
            return np.nan  # no transit of the candidate, or of any trial, was observed
        return (1 + sum(n >= value for n in null)) / (1 + len(null))

    return dict(out, predicted_depth_ppm=depth, predicted_snr=snr,
                predicted_p_value=p_value(snr, fixed), refit_period=refit_period,
                refit_depth_ppm=refit_depth * 1e6, refit_snr=refit_snr,
                refit_p_value=p_value(refit_snr, fitted))
