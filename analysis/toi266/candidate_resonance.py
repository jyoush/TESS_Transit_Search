"""Measure how far the 5.84-day TOI-266 candidate is from orbital commensurabilities."""

import argparse
import json
from importlib.metadata import version
from math import gcd
from pathlib import Path

import numpy as np

from analysis.toi266.dynamics import OUTPUT, PLANETS, START, orbits, system

HIGHER_ORDER = {"b": (11, 6), "c": (10, 3)}
INITIAL_ECCENTRICITY = 0.02


def nearest_ratio(ratio, order):
    """Nearest reduced (q + order):q by absolute difference in period ratio."""
    q = np.arange(1, int(np.ceil(order / (ratio - 1))) + order + 1)
    return min(
        ((int(j + order), int(j)) for j in q if gcd(int(j), order) == 1),
        key=lambda pq: abs(ratio - pq[0] / pq[1]),
    )


def commensurability(inner, outer, p, q):
    """Fractional offset and time for one full beat cycle at fixed periods."""
    beat = p / outer - q / inner
    return {
        "p": p,
        "q": q,
        "order": p - q,
        "delta": (outer / inner) / (p / q) - 1,
        "super_period_days": 1 / abs(beat) if beat else None,
    }


def angles(inner, outer, p, q):
    """Eccentricity-type critical angles for a p:q period ratio (radians)."""
    order = p - q
    return np.array(
        [
            p * outer.l - q * inner.l - j * inner.pomega - (order - j) * outer.pomega
            for j in range(order + 1)
        ]
    )


def integrate(pairs):
    """Check critical angles for one illustrative low-eccentricity configuration."""
    sim = system(ecc={name: INITIAL_ECCENTRICITY for name in PLANETS})
    sim.integrator = "ias15"
    terms = [(name, row) for name, pair in pairs.items() for row in pair["commensurabilities"]]
    duration = 10 * max(row["super_period_days"] for _, row in terms)
    # Resolve the fastest critical angles without ambiguity when unwrapping.
    dt = min(row["super_period_days"] for _, row in terms) / 16
    times = np.linspace(0, duration, int(np.ceil(duration / dt)) + 1)
    samples = [[] for _ in terms]
    for t in times:
        sim.integrate(START + t)
        inner, b, c = orbits(sim)
        for (name, row), values in zip(terms, samples):
            values.append(angles(inner, b if name == "b" else c, row["p"], row["q"]))
    for (_, row), values in zip(terms, samples):
        turns = np.unwrap(values, axis=0) / (2 * np.pi)
        delta = turns[-1] - turns[0]
        span = np.ptp(turns, axis=0)
        row["angle_check"] = [
            {
                "inner_periapse_coefficient": j,
                "net_turns": float(net),
                "span_turns": float(extent),
                "circulates_in_run": bool(abs(net) >= 1),
            }
            for j, (net, extent) in enumerate(zip(delta, span))
        ]
    return {
        "rebound_version": version("rebound"),
        "integrator": "IAS15",
        "duration_days": duration,
        "samples": len(times),
        "stellar_mass_solar": sim.particles[0].m,
        "assumed_initial_eccentricity": INITIAL_ECCENTRICITY,
        "assumed_initial_periapse_arguments_degrees": 0,
        "assumed_nodes_degrees": 0,
        "masses_earth": {name: orbit["mass"] for name, orbit in PLANETS.items()},
    }


def analyze():
    inner = PLANETS["candidate"]["period"]
    pairs = {}
    for name in ("b", "c"):
        outer = PLANETS[name]["period"]
        ratio = outer / inner
        pairs[name] = {
            "outer_period_days": outer,
            "period_ratio": ratio,
            "commensurabilities": [
                commensurability(inner, outer, p, q)
                for p, q in (nearest_ratio(ratio, 1), nearest_ratio(ratio, 2), HIGHER_ORDER[name])
            ],
        }
    return {"candidate_period_days": inner, "pairs": pairs, "integration": integrate(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=OUTPUT.with_name("candidate_resonance.json")
    )
    args = parser.parse_args()
    report = analyze()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, pair in report["pairs"].items():
        print(f"{name}: P_outer/P_candidate = {pair['period_ratio']:.7f}")
        for row in pair["commensurabilities"]:
            circulation = sum(angle["circulates_in_run"] for angle in row["angle_check"])
            print(
                f"  {row['p']}:{row['q']}: delta {row['delta']:+.3%}, "
                f"beat {row['super_period_days']:.1f} d, "
                f"{circulation}/{len(row['angle_check'])} angles circulate"
            )


if __name__ == "__main__":
    main()
