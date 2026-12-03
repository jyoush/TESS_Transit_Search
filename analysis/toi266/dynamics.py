"""Construct the nominal HIP 8152 system for the resonance test."""

from pathlib import Path

import numpy as np

G = 2.9591220828559e-4  # AU^3 / (solar mass day^2)
EARTH = 3.0034896e-6  # solar masses
STAR_MASS = (0.91, 0.06)  # Akana Murphy et al. 2023, the star of the transit fit
# Period (d), transit time (BTJD), mass (Earth masses), inclination (deg).
# b and c: Hobson et al. 2026. Candidate: output/fit.json, with the mass of a rocky planet
# of its radius, which the velocities allow (README).
PLANETS = {
    "candidate": dict(period=5.839278, epoch=1387.2577, mass=3.0, inc=88.82),
    "b": dict(period=10.751014, epoch=1393.0855, mass=7.39, inc=88.35),
    "c": dict(period=19.6055, epoch=1398.2917, mass=9.00, inc=89.33),
}
START = 1380.0  # BTJD, before sector 3
OUTPUT = Path(__file__).parent / "output" / "dynamics.json"


def system(mass=None, ecc=None, peri=None, node=None, period=None, star=STAR_MASS[0]):
    """The star and the three planets at START, each placed to transit at its epoch.

    The observer looks down the z axis, so a planet transits where its orbit comes nearest
    to +z. Each argument is a dictionary by planet name (Earth masses, degrees, days); a
    planet left out has its measured mass, period and inclination, a circular orbit, and
    no twist of its orbit about the line of sight.
    """
    import rebound

    sim = rebound.Simulation()
    sim.G, sim.t = G, START
    sim.add(m=star)
    for name, planet in PLANETS.items():
        e = (ecc or {}).get(name, 0.0)
        w = np.radians((peri or {}).get(name, 0.0))
        days = (period or {}).get(name, planet["period"])
        f = np.pi / 2 - w  # true anomaly at mid-transit
        E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(f / 2), np.sqrt(1 + e) * np.cos(f / 2))
        sim.add(
            m=(mass or {}).get(name, planet["mass"]) * EARTH,
            P=days,
            e=e,
            omega=w,
            inc=np.radians(planet["inc"]),
            Omega=np.radians((node or {}).get(name, 0.0)),
            M=E - e * np.sin(E) + 2 * np.pi * (START - planet["epoch"]) / days,
            primary=sim.particles[0],
        )
    sim.move_to_com()
    return sim


def orbits(sim):
    """The orbit of each planet about the star."""
    return [sim.particles[i].orbit(primary=sim.particles[0]) for i in range(1, len(PLANETS) + 1)]
