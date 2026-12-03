"""Search the public RVs and set a mass limit on the 5.84-day TOI-266 candidate."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np

from analysis.toi266.rv_model_comparison import (
    EARTHLIKE_MASS,
    HERE,
    INSTRUMENTS,
    KNOWN,
    STAR_MASS,
    best,
    candidate,
    chains,
    interval,
    mass,
    posterior,
    radvel_k,
    velocities,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PERIOD_RANGE = (2.0, 100.0)
FAP_LEVELS = (0.1, 0.05, 0.01)
LIMIT_PERCENTILES = (50, 95, 99.7)
MIN_MCMC_STEPS = 25  # RadVel 1.6.7 rounds nrun / 49 to the nearest full batch.


def circular_template(t, period, epoch):
    return -np.sin(2 * np.pi * (t - epoch) / period)


def gls_basis(t, sigma, design, frequencies):
    """Weighted, orthonormal bases for the null and the added sine and cosine."""
    null, _ = np.linalg.qr(design / sigma[:, None])
    theta = 2 * np.pi * frequencies[:, None] * (t - t.mean())
    waves = np.stack((np.sin(theta), np.cos(theta)), axis=-1) / sigma[:, None]
    tolerance = np.linalg.norm(waves, axis=(1, 2)) * 1e-11
    waves -= null @ (null.T @ waves)
    waves, singular, _ = np.linalg.svd(waves, full_matrices=False)
    waves *= (singular > tolerance[:, None])[:, None, :]
    return null, np.ascontiguousarray(waves.transpose(0, 2, 1))


def gls_power(whitened, null, waves):
    """Fractional weighted chi-square improvement, retaining null terms in every fit."""
    residual = whitened - (whitened @ null) @ null.T
    components = residual @ waves.reshape(-1, waves.shape[-1]).T
    improvement = np.square(components.reshape(len(residual), len(waves), 2)).sum(axis=-1)
    return improvement / np.square(residual).sum(axis=1, keepdims=True)


def noise_maxima(null, waves, count, rng):
    maxima = np.empty(count)
    for start in range(0, count, 64):
        stop = min(start + 64, count)
        noise = rng.standard_normal((stop - start, len(null)))
        maxima[start:stop] = gls_power(noise, null, waves).max(axis=1)
    return maxima


def periodogram(t, rv, sigma, design, frequencies, probes, count, rng):
    null, waves = gls_basis(t, sigma, design, frequencies)
    power = gls_power((rv / sigma)[None, :], null, waves)[0]
    maxima = noise_maxima(null, waves, count, rng)

    def result(i):
        return {
            "period_days": float(1 / frequencies[i]),
            "power": float(power[i]),
            "global_fap": float((1 + np.count_nonzero(maxima >= power[i])) / (count + 1)),
        }

    return power, {
        "strongest_peak": result(np.argmax(power)),
        "probes": {
            label: result(np.searchsorted(frequencies, 1 / p)) for label, p in probes.items()
        },
        "thresholds": {str(fap): float(np.quantile(maxima, 1 - fap)) for fap in FAP_LEVELS},
    }


def analyze(data, ephemeris, count, steps, seed):
    t, rv = data.t.to_numpy(), data.rv.to_numpy()
    offsets = np.column_stack([data.tel == tel for tel in INSTRUMENTS])
    known = np.column_stack([circular_template(t, *ephem) for ephem in KNOWN.values()])
    design = np.column_stack((offsets, known))
    fit = best(posterior(data, list(KNOWN.values())))["values"]
    coefficients = [fit[f"gamma_{tel}"] for tel in INSTRUMENTS] + [fit["k1"], fit["k2"]]
    residual = rv - design @ coefficients
    jitter = {tel: fit[f"jit_{tel}"] for tel in INSTRUMENTS}
    sigma = np.hypot(data.err.to_numpy(), data.tel.map(jitter).to_numpy())
    probes = {"5.3 d": 5.3, "candidate": ephemeris[0], **{k: v[0] for k, v in KNOWN.items()}}
    fmin, fmax = sorted(1 / np.asarray(PERIOD_RANGE))
    nfreq = int(np.ceil(10 * np.ptp(t) * (fmax - fmin))) + 1
    frequencies = np.union1d(np.linspace(fmin, fmax, nfreq), [1 / p for p in probes.values()])
    rng = np.random.default_rng(seed)
    spectra = {}
    report = {
        "radvel_version": version("radvel"),
        "seed": seed,
        "candidate": {"period_days": ephemeris[0], "transit_btjd": ephemeris[1]},
        "points": {tel: int(offsets[:, i].sum()) for i, tel in enumerate(INSTRUMENTS)},
        "jitter_m_s": jitter,
        "period_range_days": PERIOD_RANGE,
        "frequencies": len(frequencies),
        "white_noise_trials_per_search": count,
        "periodogram": {},
    }
    for name, values, nuisance in (("joint", rv, offsets), ("residual", residual, design)):
        spectra[name], report["periodogram"][name] = periodogram(
            t, values, sigma, nuisance, frequencies, probes, count, rng
        )

    ephemerides = [*KNOWN.values(), ephemeris]
    signed = chains(posterior(data, ephemerides), steps, seed)["k3"].to_numpy()
    physical = chains(posterior(data, ephemerides, positive=(3,)), steps, seed + 1)[
        "k3"
    ].to_numpy()
    masses = mass(physical, ephemeris[0], rng)
    radius = json.loads((HERE / "output" / "fit.json").read_text())["density prior"]["Rp"]
    report["posterior"] = {
        "signed_k_m_s_median_minus_plus": interval(signed),
        "signed_k_probability_above_zero": float(np.mean(signed > 0)),
        "nonnegative_k_prior_m_s": [0, 20],
        "stellar_mass_solar_mean_sd": STAR_MASS,
        "samples_signed": len(signed),
        "samples_nonnegative": len(physical),
        "percentiles": LIMIT_PERCENTILES,
        "k_m_s": np.percentile(physical, LIMIT_PERCENTILES).tolist(),
        "m_sin_i_earth": np.percentile(masses, LIMIT_PERCENTILES).tolist(),
        "radius_earth_median_minus_plus": radius,
        "earthlike_reference_mass_earth": EARTHLIKE_MASS,
        "earthlike_reference_k_m_s": radvel_k(EARTHLIKE_MASS, ephemeris[0]),
    }
    return report, frequencies, spectra, residual, sigma


def save_figure(fig, path):
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def plot_periodograms(frequencies, spectra, report, path):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.2, 5.1), layout="constrained")
    for ax, (name, power) in zip(axes, spectra.items()):
        results = report["periodogram"][name]
        ax.semilogx(1 / frequencies, power, color="#263746", lw=0.8)
        for fap, color, style in zip(
            FAP_LEVELS, ("#999999", "#666666", "#222222"), (":", "-.", "--")
        ):
            ax.axhline(
                results["thresholds"][str(fap)],
                color=color,
                ls=style,
                lw=0.85,
                label=f"{fap:.0%} false-alarm level",
            )
        for label, color, align, shift in (
            ("5.3 d", "#8c510a", "right", -3),
            ("candidate", "#b2182b", "left", 3),
            ("b", "#355f8c", "left", 3),
            ("c", "#355f8c", "left", 3),
        ):
            probe = results["probes"][label]
            period = probe["period_days"]
            ax.axvline(period, color=color, lw=0.85, alpha=0.7)
            ax.scatter(period, probe["power"], color=color, s=13, zorder=3)
            name_at_line = "5.84 d" if label == "candidate" else label
            ax.annotate(
                name_at_line,
                (period, 0.95),
                xycoords=ax.get_xaxis_transform(),
                xytext=(shift, 0),
                textcoords="offset points",
                ha=align,
                va="top",
                color=color,
                fontsize=9,
            )
        y_max = max(power.max(), max(results["thresholds"].values()))
        ax.set(ylim=(0, 1.22 * y_max), xlim=PERIOD_RANGE)
    axes[0].set_title("(a) HIRES + ESPRESSO")
    axes[1].set_title("(b) After removing b and c")
    axes[1].set_xlabel("Trial period (days)")
    axes[1].set_xticks([2, 3, 5, 10, 20, 30, 50, 100], [2, 3, 5, 10, 20, 30, 50, 100])
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.supylabel("Periodogram power")
    save_figure(fig, path)


def phase_fold(t, period, epoch):
    return ((t - epoch) / period + 0.5) % 1 - 0.5


def plot_phase(data, residual, sigma, report, path):
    eph = report["candidate"]
    phase = phase_fold(data.t.to_numpy(), eph["period_days"], eph["transit_btjd"])
    fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    for tel, color, marker in zip(INSTRUMENTS, ("#55768e", "#a54c0b"), ("o", "^")):
        use = (data.tel == tel).to_numpy()
        ax.errorbar(
            phase[use],
            residual[use],
            sigma[use],
            fmt=marker,
            ms=3.5,
            lw=0.7,
            color=color,
            alpha=0.65,
            label=f"{tel.upper()} ({use.sum()})",
        )
    edges = np.linspace(-0.5, 0.5, 9)
    bins = np.searchsorted(edges, phase, side="right") - 1
    for i in range(len(edges) - 1):
        use = bins == i
        if use.any():
            w = sigma[use] ** -2
            ax.errorbar(
                np.average(phase[use], weights=w),
                np.average(residual[use], weights=w),
                w.sum() ** -0.5,
                fmt="ks",
                ms=4,
                capsize=2.5,
                label="Weighted bin means" if i == bins.min() else None,
            )
    x = np.linspace(-0.5, 0.5, 300)
    p = report["posterior"]
    for k, style, label in (
        (p["signed_k_m_s_median_minus_plus"][0], "-", "Signed-fit median"),
        (p["k_m_s"][1], "--", "95% upper limit"),
    ):
        ax.plot(
            x,
            k * circular_template(x, 1, 0),
            style,
            color="#a51c30",
            label=f"{label} ({k:.2f} m/s)",
        )
    ax.axvline(0, color="0.55", linestyle=":", lw=1)
    ax.set(
        xlim=(-0.5, 0.5),
        xlabel=f"Phase at {eph['period_days']:.4f} days (0 = mid-transit)",
        ylabel="RV after removing b and c (m/s)",
    )
    ax.legend(ncol=2, fontsize=9, frameon=False, loc="upper center")
    ax.margins(y=0.18)
    save_figure(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument("--trials", type=int, default=10_000)
    parser.add_argument(
        "--steps", type=int, default=10_000, help="MCMC steps per walker (at least 25)"
    )
    parser.add_argument("--seed", type=int, default=266)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.steps < MIN_MCMC_STEPS:
        parser.error(f"--steps must be at least {MIN_MCMC_STEPS} for RadVel to sample a batch")
    args.output.mkdir(parents=True, exist_ok=True)
    data = velocities()
    report, f, spectra, residual, sigma = analyze(
        data, candidate(), args.trials, args.steps, args.seed
    )
    (args.output / "rv_candidate.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    plot_periodograms(f, spectra, report, args.output / "rv_candidate_periodograms")
    plot_phase(data, residual, sigma, report, args.output / "rv_candidate_phase")
    for name, results in report["periodogram"].items():
        probe = results["probes"]["candidate"]
        print(
            f"{name}: candidate power {probe['power']:.4f}, global FAP {probe['global_fap']:.2%}"
        )
    p = report["posterior"]
    print(
        f"Median / 95% / 99.7%: K (m/s) {p['k_m_s']}; M sin i (Earth masses) {p['m_sin_i_earth']}"
    )


if __name__ == "__main__":
    main()
