"""Circular RV injection and recovery on the joint TOI-266 observing window."""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.toi266.rv_candidate import gls_basis, gls_power, noise_maxima, plt, save_figure
from analysis.toi266.rv_model_comparison import HERE, STAR_MASS, candidate, radvel_k, velocities
from analysis.toi266.rv_residual_peak import rv_design


GLOBAL_FAP = 0.01
MIN_NOISE_TRIALS = int(np.ceil(1 / GLOBAL_FAP)) - 1


def empirical_fap(power, sorted_maxima):
    at_least = len(sorted_maxima) - np.searchsorted(sorted_maxima, power, side="left")
    return (1 + at_least) / (1 + len(sorted_maxima))


def recovered_fractions(rv, templates, k, null, waves, frequencies, injected_freq, width, maxima):
    """Add phase templates to the observed series and run the same blind search."""
    rv = rv - (rv @ null) @ null.T
    templates = templates - (templates @ null) @ null.T
    basis = waves.reshape(-1, waves.shape[-1]).T
    base = (rv @ basis).reshape(len(waves), 2)
    signal = (templates @ basis).reshape(len(templates), len(waves), 2)
    base_power = np.square(base).sum(axis=-1)
    cross_power = 2 * np.sum(signal * base, axis=-1)
    signal_power = np.square(signal).sum(axis=-1)
    base_chi2 = rv @ rv
    cross_chi2 = 2 * (templates @ rv)
    signal_chi2 = np.square(templates).sum(axis=-1)
    rows = np.arange(len(templates))
    result = []
    for amplitude in k:
        power = base_power + amplitude * (cross_power + amplitude * signal_power)
        index = power.argmax(axis=1)
        total = base_chi2 + amplitude * (cross_chi2 + amplitude * signal_chi2)
        close = abs(frequencies[index] - injected_freq) <= width
        fap = empirical_fap(power[rows, index] / total, maxima)
        result.append(float(np.mean(close & (fap <= GLOBAL_FAP))))
    return result


def crossing(masses, fractions, goal):
    """Interpolate the first crossing in log mass; do not extrapolate."""
    for i in range(1, len(masses)):
        if fractions[i - 1] < goal <= fractions[i]:
            x = np.interp(goal, fractions[i - 1 : i + 1], np.log(masses[i - 1 : i + 1]))
            return float(np.exp(x))
    return None


def analyze(data, phases, noise_trials, seed, mass_limit):
    t, rv, sigma, design = rv_design(data)
    width = 1 / np.ptp(t)
    p0 = candidate()[0]
    periods = np.union1d(np.geomspace(1, 100, 39), [p0])
    masses = np.geomspace(0.5, 30, 21)
    n = int(np.ceil(8 * (1 - 0.01) / width)) + 1
    f = np.union1d(np.linspace(0.01, 1, n), 1 / periods)
    rng = np.random.default_rng(seed)
    null, waves = gls_basis(t, sigma, design, f)
    maxima = np.sort(noise_maxima(null, waves, noise_trials, rng))
    original = gls_power((rv / sigma)[None, :], null, waves)[0]
    peak = original.argmax()
    fractions = []
    for period in periods:
        phase = rng.uniform(0, 2 * np.pi, (phases, 1))
        templates = np.sin(2 * np.pi * (t - t.mean()) / period + phase) / sigma
        k = masses * radvel_k(1, period)
        fractions.append(
            recovered_fractions(
                rv / sigma, templates, k, null, waves, f, 1 / period, width, maxima
            )
        )
    at_candidate = fractions[np.searchsorted(periods, p0)]
    return {
        "seed": seed,
        "trials_per_cell": phases,
        "false_alarm_trials": noise_trials,
        "global_fap_threshold": GLOBAL_FAP,
        "blind_search_original_peak": {
            "period_days": float(1 / f[peak]),
            "power": float(original[peak]),
            "global_fap": float(empirical_fap(original[peak], maxima)),
        },
        "frequency_tolerance_cycles_per_day": width,
        "search_frequencies": len(f),
        "search_period_range_days": [1, 100],
        "stellar_mass_solar": STAR_MASS[0],
        "periods_days": periods.tolist(),
        "minimum_masses_earth": masses.tolist(),
        "recovery_fraction_rows_periods_columns_masses": fractions,
        "candidate_period_days": p0,
        "candidate_95_upper_limit_earth": mass_limit,
        "candidate_recovery_fraction": at_candidate,
        "candidate_50_recovery_mass_earth": crossing(masses, at_candidate, 0.5),
        "candidate_90_recovery_mass_earth": crossing(masses, at_candidate, 0.9),
        "candidate_recovery_at_95_upper_limit": float(np.interp(mass_limit, masses, at_candidate)),
    }


def plot(report, path):
    p = report["periods_days"]
    m = report["minimum_masses_earth"]
    c = report["recovery_fraction_rows_periods_columns_masses"]
    fig, (ax, cut) = plt.subplots(
        1, 2, figsize=(9.5, 4.1), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]}
    )
    colors = ax.contourf(p, m, np.asarray(c).T, levels=np.linspace(0, 1, 11), cmap="cividis")
    ax.contour(p, m, np.asarray(c).T, levels=[0.5, 0.9], colors="white", linewidths=0.8)
    limit = report["candidate_95_upper_limit_earth"]
    p0 = report["candidate_period_days"]
    ax.scatter(
        p0,
        limit,
        s=65,
        marker="D",
        color="#e9634b",
        edgecolor="white",
        label="5.84 d: 95% RV upper limit",
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Injected period (days)",
        ylabel=r"Injected $M\sin i$ (Earth masses)",
        title="(a) Joint RV sensitivity",
    )
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    fig.colorbar(colors, ax=ax, label="Recovery fraction", ticks=np.linspace(0, 1, 6))
    cut.semilogx(m, report["candidate_recovery_fraction"], "o-", ms=3.5, color="#395b75")
    cut.axvline(limit, color="#ad3c29", ls="--", lw=1, label="95% RV upper limit")
    cut.scatter(limit, report["candidate_recovery_at_95_upper_limit"], s=65, marker="D",
                color="#e9634b", edgecolor="white", zorder=3)
    for level in (0.5, 0.9):
        cut.axhline(level, color="0.55", ls=":", lw=0.8)
    cut.set(
        xlabel=r"Injected $M\sin i$ (Earth masses)",
        ylabel="Recovery fraction",
        title="(b) At the candidate period",
        ylim=(-0.03, 1.03),
        xlim=(m[0], m[-1]),
    )
    cut.legend(loc="lower right", fontsize=8, frameon=False)
    save_figure(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument("--phases", type=int, default=64)
    parser.add_argument("--noise-trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=267)
    args = parser.parse_args()
    if args.phases < 1:
        parser.error("--phases must be positive")
    if args.noise_trials < MIN_NOISE_TRIALS:
        parser.error(f"--noise-trials must be at least {MIN_NOISE_TRIALS} to resolve a 1% FAP")
    fit = json.loads((HERE / "output" / "rv_candidate.json").read_text(encoding="utf-8"))
    report = analyze(
        velocities(),
        args.phases,
        args.noise_trials,
        args.seed,
        fit["posterior"]["m_sin_i_earth"][1],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "rv_completeness"
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot(report, path)
    print(
        "5.84 d: 50% / 90% recovery masses (Earth):",
        report["candidate_50_recovery_mass_earth"],
        report["candidate_90_recovery_mass_earth"],
    )
    print("Recovery fraction at 95% upper limit:", report["candidate_recovery_at_95_upper_limit"])


if __name__ == "__main__":
    main()
