"""Fake planets added to real light curves: labelled examples of weak, real-looking transits."""
import numpy as np

from config import SEARCH_MAX_PERIOD, SEARCH_MIN_PERIOD
from src.features import robust_sigma

LIMB = (0.40, 0.22)  # quadratic limb darkening, TESS band, Sun-like star


def scaled_distance(period, density):
    """Orbital distance in stellar radii for a period (days) and stellar density (solar)."""
    return 4.2066 * period ** (2 / 3) * density ** (1 / 3)


def transit_model(t, period, epoch, ratio, impact, density):
    """Relative flux of a star transited by a small planet on a circular orbit.

    The planet is small against the star, so it removes the light of the patch it covers:
    limb darkening sets the shape and the overlap of the two discs the ingress.
    """
    angle = 2 * np.pi * (t - epoch) / period
    distance = scaled_distance(period, density)
    z = np.hypot(distance * np.sin(angle), impact * np.cos(angle))
    z = np.where(np.cos(angle) > 0, z, np.inf)
    mu = np.sqrt(np.clip(1 - np.minimum(z, 1 - 1e-6) ** 2, 0, 1))
    u1, u2 = LIMB
    brightness = (1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / (1 - u1 / 3 - u2 / 6)
    covered = np.clip((1 + ratio - z) / (2 * ratio), 0, 1)
    return 1 - ratio ** 2 * brightness * covered


def duration(period, ratio, impact, density):
    """First-to-last-contact duration in days."""
    chord = np.sqrt(max((1 + ratio) ** 2 - impact ** 2, 0))
    return period / np.pi * np.arcsin(min(chord / scaled_distance(period, density), 1))


def draw(rng, target, snr_range=(5.0, 20.0)):
    """Random planet for one star, sized so that its expected SNR falls in `snr_range`."""
    period = float(np.exp(rng.uniform(np.log(SEARCH_MIN_PERIOD), np.log(SEARCH_MAX_PERIOD))))
    impact, density = float(rng.uniform(0, 0.9)), float(np.exp(rng.normal(0, 0.4)))
    epoch = float(target["time"].min() + rng.uniform(0, period))
    noise = robust_sigma(np.diff(target["flux"])) / np.sqrt(2)
    width = duration(period, 0.01, impact, density)
    in_transit = max(target["time"].size * width / period, 1)
    snr = float(np.exp(rng.uniform(*np.log(snr_range))))
    ratio = float(np.sqrt(snr * noise / np.sqrt(in_transit)))
    return dict(period=period, epoch=epoch, ratio=ratio, impact=impact, density=density,
                expected_snr=snr, duration=float(duration(period, ratio, impact, density)))


def inject(target, planet):
    """Copy of a star's light curves with the planet's transits added."""
    model = transit_model(target["time"], *(planet[k] for k in
                                           ("period", "epoch", "ratio", "impact", "density")))
    return dict(target, flux=(target["flux"] * model).astype(np.float32))
