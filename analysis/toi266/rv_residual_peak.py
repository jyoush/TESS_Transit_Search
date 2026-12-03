"""Test the origin and repeatability of the strongest residual RV peak."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import chi2, spearmanr

from analysis.toi266.rv_candidate import circular_template, periodogram, plt, save_figure
from analysis.toi266.rv_model_comparison import (
    BTJD,
    HERE,
    INSTRUMENTS,
    KNOWN,
    TIME_BASE,
    best,
    posterior,
    velocities,
)

CADENCES = {"solar day": 1.0, "sidereal day": 0.9972696, "lunar month": 29.53059, "year": 365.25}
ACTIVITY = {
    "hires": ("hires_activity_akana_murphy2023.csv", {"s_index": "HIRES S-index"}),
    "espresso": (
        "espresso_activity_dace.csv",
        {
            "s_index": "ESPRESSO S-index",
            "h_alpha": "ESPRESSO Hα",
            "fwhm_ms": "ESPRESSO FWHM",
            "bis_ms": "ESPRESSO BIS",
        },
    ),
}


def rv_design(data):
    t = data.t.to_numpy()
    offsets = [data.tel == name for name in data.tel.unique()]
    design = np.column_stack([*offsets, *(circular_template(t, *e) for e in KNOWN.values())])
    fit = best(posterior(data, list(KNOWN.values())))["values"]
    jitter = {name: fit[f"jit_{name}"] for name in data.tel.unique()}
    return t, data.rv.to_numpy(), np.hypot(data.err, data.tel.map(jitter)).to_numpy(), design


def spectral_window(t, frequencies, weights):
    weights = weights / weights.sum()
    return np.concatenate(
        [
            np.abs(np.exp(2j * np.pi * f[:, None] * (t - t.mean())) @ weights) ** 2
            for start in range(0, len(frequencies), 256)
            for f in [frequencies[start : start + 256]]
        ]
    )


def aliases(period, target):
    return {
        name: [
            {
                "side": sign,
                "period_days": 1 / f,
                "frequency_distance_cycles_per_day": abs(f - 1 / target),
            }
            for sign in (-1, 1)
            if (f := abs(1 / period + sign / cadence)) > 0
        ]
        for name, cadence in CADENCES.items()
    }


def local_sinusoid(t, rv, sigma, design, period):
    theta = 2 * np.pi * (t - TIME_BASE) / period
    x = np.column_stack((design, np.sin(theta), np.cos(theta))) / sigma[:, None]
    beta = np.linalg.lstsq(x, rv / sigma, rcond=None)[0][-2:]
    cov = np.linalg.pinv(x.T @ x)[-2:, -2:]
    k = np.linalg.norm(beta)
    phase = np.arctan2(beta[1], -beta[0]) / (2 * np.pi)
    return {
        "k_m_s": float(k),
        "k_error_m_s": float(np.sqrt(beta @ cov @ beta) / k) if k else None,
        "transit_parameter_btjd": float(TIME_BASE + phase * period),
        "quadrature_m_s": beta.tolist(),
        "quadrature_covariance": cov.tolist(),
    }


def fit_peak(data, period, initial):
    known = list(KNOWN.values())
    bounds = (period - 2, period + 2)
    models = {"b_and_c": best(posterior(data, known))}
    for eccentric in (False, True):
        fits = []
        for e, omega in (
            [(0.0, 0.0), (0.2, 0.0), (0.2, np.pi / 2), (0.2, np.pi)] if eccentric else [(0.0, 0.0)]
        ):
            post = posterior(
                data,
                [*known, (period, initial["transit_parameter_btjd"])],
                eccentric=(3,) if eccentric else (),
                free_time=(3,),
                positive=(3,),
                period_bounds={3: bounds},
            )
            post.params["k3"].value = initial["k_m_s"]
            post.params["secosw3"].value = np.sqrt(e) * np.cos(omega)
            post.params["sesinw3"].value = np.sqrt(e) * np.sin(omega)
            post.vector.dict_to_vector()
            fits.append(best(post))
        model = min(fits, key=lambda x: x["bic"])
        model["delta_vs_b_and_c"] = {
            stat: model[stat] - models["b_and_c"][stat] for stat in ("bic", "aic", "aicc")
        }
        pars = model["values"]
        model["eccentricity"] = pars["secosw3"] ** 2 + pars["sesinw3"] ** 2 if eccentric else 0.0
        models["eccentric" if eccentric else "circular"] = model
    return {"period_bounds_days": bounds, "models": models}


def activity_search(t, residual, name, f, probes, noise_trials, rng):
    file, indicators = ACTIVITY[name]
    activity = pd.read_csv(HERE / "rv" / file)
    distance = abs((t + BTJD)[:, None] - activity.bjd.to_numpy()[None, :])
    nearest = distance.argmin(axis=1)
    if distance.min(axis=1).max() > 1e-6 or len(set(nearest)) != len(t):
        raise ValueError(f"{name} activity table must match the checked-in RV dates")
    activity = activity.iloc[nearest]
    spectra, report = {}, {}
    for key, label in indicators.items():
        y = activity[key].to_numpy()
        err = activity[f"{key}_err"].to_numpy()
        use = np.isfinite(y) & np.isfinite(err) & (err > 0)
        spectra[label], result = periodogram(
            t[use], y[use], err[use], np.ones((use.sum(), 1)), f, probes, noise_trials, rng
        )
        correlation = spearmanr(y[use], residual[use])
        report[label] = {
            **result,
            "points": int(use.sum()),
            "residual_spearman_rho": float(correlation.statistic),
            "residual_spearman_p": float(correlation.pvalue),
        }
    return spectra, report


def analyze(data, period, noise_trials, seed):
    t, rv, sigma, design = rv_design(data)
    n = int(np.ceil(10 * np.ptp(t) * (0.5 - 0.01))) + 1
    f = np.union1d(np.linspace(0.01, 0.5, n), [1 / period, 1 / 33])
    obs = {"26 d": period, "rotation estimate": 33.0}
    rng = np.random.default_rng(seed)
    early = t <= np.median(t)
    masks = {
        "joint": np.ones(len(t), dtype=bool),
        **{name: (data.tel == name).to_numpy() for name in INSTRUMENTS},
        "early": early,
        "late": ~early,
    }
    spectra, results = {}, {}
    for name, mask in masks.items():
        x = design[mask]
        x = x[:, np.any(x != 0, axis=0)]
        spectra[name], row = periodogram(
            t[mask], rv[mask], sigma[mask], x, f, obs, noise_trials, rng
        )
        row["points"] = {tel: int(np.sum(mask & (data.tel == tel))) for tel in INSTRUMENTS}
        row["btjd_range"] = [float(t[mask].min()), float(t[mask].max())]
        row["fixed_period_fit"] = local_sinusoid(t[mask], rv[mask], sigma[mask], x, period)
        results[name] = row

    fw = np.union1d(np.linspace(1 / 600, 1.05, 12_000), [1 / p for p in CADENCES.values()])
    windows = {
        name: spectral_window(t[m], fw, sigma[m] ** -2)
        for name, m in masks.items()
        if name not in ("early", "late")
    }
    window_report = {}
    for name, power in windows.items():
        peaks = find_peaks(power)[0]
        strongest = peaks[np.argsort(power[peaks])[-8:][::-1]]
        window_report[name] = {
            "top_local_peaks": [{"period_days": 1 / fw[i], "power": power[i]} for i in strongest],
            "power_at_cadences": {
                k: float(np.interp(1 / p, fw, power))
                for k, p in {**CADENCES, "26 d": period}.items()
            },
        }
    offset_design = design[:, : len(INSTRUMENTS)]
    planet_aliases = {}
    for name, (p, epoch) in KNOWN.items():
        _, row = periodogram(
            t,
            circular_template(t, p, epoch),
            sigma,
            offset_design,
            np.union1d(f, [1 / p]),
            {**obs, "input": p},
            1,
            rng,
        )
        planet_aliases[name] = {
            "analytic": aliases(p, period),
            "noiseless_sampling_power_at_26d": row["probes"]["26 d"]["power"],
        }

    coeff = np.linalg.lstsq(design / sigma[:, None], rv / sigma, rcond=None)[0]
    activity_spectra, activity_report = {}, {}
    for name in INSTRUMENTS:
        m = masks[name]
        powers, stats = activity_search(
            t[m], (rv - design @ coeff)[m], name, f, obs, noise_trials, rng
        )
        activity_spectra.update(powers)
        activity_report.update(stats)
    e, l = [results[name]["fixed_period_fit"] for name in ("early", "late")]
    delta = np.asarray(e["quadrature_m_s"]) - l["quadrature_m_s"]
    var = np.asarray(e["quadrature_covariance"]) + l["quadrature_covariance"]
    difference = float(delta @ np.linalg.solve(var, delta))
    report = {
        "period_days": period,
        "seed": seed,
        "noise_trials_per_search": noise_trials,
        "residual_search": results,
        "early_vs_late_fixed_period_consistency": {
            "chi2": difference,
            "degrees_of_freedom": 2,
            "p": float(chi2.sf(difference, 2)),
        },
        "window": window_report,
        "known_orbit_aliases": planet_aliases,
        "rotation_estimate_days": [33, 9],
        "rotation_source": "Hobson et al. 2026 (activity-calibrated), DOI 10.1051/0004-6361/202659915",
        "activity": activity_report,
        "keplerian": fit_peak(data, period, results["joint"]["fixed_period_fit"]),
    }
    return report, f, spectra, fw, windows, activity_spectra


def plot(report, f, spectra, fw, windows, activity, path):
    fig, axes = plt.subplots(2, 2, figsize=(9.1, 6.1), layout="constrained")
    fig.supylabel("Periodogram power")
    period = report["period_days"]
    groups = [("joint", "hires", "espresso"), ("early", "late")]
    for ax, names, title in zip(axes[0], groups, ("(a) By instrument", "(b) By observing date")):
        for name in names:
            n = sum(report["residual_search"][name]["points"].values())
            ax.plot(1 / f, spectra[name], lw=0.9, label=f"{name.upper()} ({n})")
        ax.axvline(period, ls="--", color="0.35", lw=1)
        ax.set(xlim=(12, 65), title=title)
        ax.legend(fontsize=8, frameon=False)
    ax = axes[1, 0]
    for name, power in windows.items():
        ax.semilogx(1 / fw, power, lw=0.85, label=name.upper())
    for name, p in (("day", 1), ("Moon", CADENCES["lunar month"]), ("year", CADENCES["year"])):
        ax.axvline(p, color=".6", lw=0.7, ls=":")
        ax.annotate(
            name,
            (p, 0.83),
            xycoords=ax.get_xaxis_transform(),
            fontsize=8,
            xytext=(3, 0),
            textcoords="offset points",
        )
    ax.set(xlim=(0.9, 700), xlabel="Period (days)", title="(c) Sampling window")
    ax.legend(fontsize=8, frameon=False, loc="upper center")
    ax = axes[1, 1]
    ax.axvspan(24, 42, color="0.85", alpha=0.6)
    for name, power in activity.items():
        ax.plot(1 / f, power, lw=0.85, label=name)
    ax.axvline(period, ls="--", color="0.35", lw=1)
    ax.set(xlim=(12, 65), xlabel="Period (days)", title="(d) Stellar activity")
    ax.legend(fontsize=7, ncol=2, frameon=False)
    save_figure(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument("--noise-trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=268)
    args = parser.parse_args()
    if args.noise_trials < 1:
        parser.error("--noise-trials must be positive")
    parent = json.loads((HERE / "output" / "rv_candidate.json").read_text(encoding="utf-8"))
    period = parent["periodogram"]["residual"]["strongest_peak"]["period_days"]
    report, *plot_data = analyze(velocities(), period, args.noise_trials, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "rv_residual_peak"
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot(report, *plot_data, path)
    for name, row in report["residual_search"].items():
        print(
            name,
            "26 d power, FAP:",
            row["probes"]["26 d"]["power"],
            row["probes"]["26 d"]["global_fap"],
        )
    for name in ("circular", "eccentric"):
        print(name, report["keplerian"]["models"][name]["delta_vs_b_and_c"])


if __name__ == "__main__":
    main()
