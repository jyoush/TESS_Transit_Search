"""Rebuild the paper's three photometry plots from the TESS data and transit fit."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter

from analysis.toi266.transit_model import model
from src.features import phase_time, robust_sigma

matplotlib.use("Agg")
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
KNOWN = [(10.75101, 1758.620, 2.9 / 24), (19.6053, 1751.195, 4.3 / 24)]


def detrend(time, flux, sector):
    keep = np.ones(len(time), dtype=bool)
    for period, epoch, duration in KNOWN:
        keep &= np.abs(phase_time(time, period, epoch)) > 0.9 * duration
    flat = np.empty_like(flux)
    breaks = np.flatnonzero((np.diff(time) > 0.3) | (np.diff(sector) != 0)) + 1
    for rows in np.split(np.arange(len(time)), breaks):
        t, f, ok = time[rows], flux[rows], keep[rows]
        if ok.sum() < 10:
            flat[rows] = f / np.median(f)
            continue
        grid = np.arange(t[0], t[-1] + 1 / 720, 1 / 720)
        interp = np.interp(grid, t[ok], f[ok])
        trend = median_filter(interp, size=1081, mode="nearest")
        flat[rows] = f / np.interp(t, grid, trend)
    for s in np.unique(sector):
        rows = sector == s
        keep[rows] &= np.abs(flat[rows] - np.median(flat[rows])) < 7 * robust_sigma(flat[rows])
    return flat, keep


def search_near_candidate(time, flux, error):
    slot = np.floor((time - time.min()) / (10 / 1440)).astype(int)
    _, index = np.unique(slot, return_inverse=True)
    weights = error ** -2
    total = np.bincount(index, weights=weights)
    binned = [np.bincount(index, weights=a * weights) / total for a in (time, flux)]
    return BoxLeastSquares(*binned, dy=total ** -0.5).power(
        np.linspace(5.80, 5.88, 6001), np.linspace(1.5, 4.5, 13) / 24, oversample=15
    )


def plot_light_curves(time, flat, sector, period, epoch, path):
    sectors = np.unique(sector)
    fig, axes = plt.subplots(len(sectors), 1, figsize=(9, 5.5), layout="constrained",
                             squeeze=False)
    for ax, s in zip(axes[:, 0], sectors):
        select = sector == s
        t = time[select]
        ax.scatter(t, (flat[select] - 1) * 1e6, s=1, c="#64748b")
        cycles = np.arange(np.ceil((t.min() - epoch) / period),
                           np.floor((t.max() - epoch) / period) + 1)
        for transit in epoch + period * cycles:
            ax.axvline(transit, color="#d97706", alpha=0.7, linewidth=1)
        ax.set(ylabel=f"S{s} flux (ppm)", ylim=(-2200, 2200))
    axes[-1, 0].set_xlabel("BTJD = BJD$_{TDB}$ − 2457000")
    save(fig, path)


def plot_periodogram(result, path):
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    ax.plot(result.period, result.power, color="#1d4ed8")
    ax.axvline(result.period[np.argmax(result.power)], color="#d97706")
    ax.set(xlabel="Period (days)", ylabel="BLS log-likelihood power")
    save(fig, path)


def plot_fold(time, flux, theta, path):
    period, epoch, *_ = theta
    hours = phase_time(time, period, epoch) * 24
    edges = np.linspace(-8, 8, 49)
    mid, means, errors = [], [], []
    for left, right in zip(edges[:-1], edges[1:]):
        values = flux[(hours >= left) & (hours < right)]
        if len(values):
            mid.append((left + right) / 2)
            means.append((values.mean() - 1) * 1e6)
            errors.append(values.std() / np.sqrt(len(values)) * 1e6)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.errorbar(mid, means, yerr=errors, fmt="o", markersize=3, label="TESS (20 min bins)")
    grid = np.linspace(-8, 8, 600)
    ax.plot(grid, (model(theta, epoch + grid / 24) - 1) * 1e6,
            color="#b83b32", label="Fitted transit model")
    ax.axhline(0, color="0.7", linewidth=0.8)
    ax.set(xlabel="Time from mid-transit (hours)", ylabel="Relative flux change (ppm)",
           title="HIP 8152 (TOI-266): 5.84-day transit candidate")
    ax.legend()
    save(fig, path)


def save(fig, path):
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(HERE / "toi266.npz") as data:
        t, flux, err, sector = (data[key] for key in ("time", "flux", "err", "sector"))
    good = np.isfinite(err) & (err > 0)
    order = np.argsort(t[good])
    t, flux, err, sector = (a[good][order] for a in (t, flux, err, sector))
    flat, keep = detrend(t, flux, sector)
    result = search_near_candidate(t[keep], flat[keep], err[keep])
    fit = json.loads((HERE / "output/fit.json").read_text(encoding="utf-8"))["density prior"]
    theta = [fit[key][0] for key in ("P", "T0_first", "k", "b", "rho")]
    plot_light_curves(t, flat, sector, *theta[:2], args.output / "figure-1-light-curves.png")
    plot_periodogram(result, args.output / "figure-2-bls-periodogram.png")
    with np.load(HERE / "detrended.npz") as data:
        plot_fold(data["t"], data["f"], theta, args.output / "figure-3-folded-transit.png")
    peak = np.argmax(result.power)
    print(f"{len(t)} cadences; BLS peak: {result.period[peak]:.6f} d "
          f"(log-likelihood power {result.power[peak]:.2f})")


if __name__ == "__main__":
    main()
