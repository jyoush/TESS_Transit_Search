"""Transit profile used for the five-sector fit and its phase-folded figure."""

import numpy as np

U1, U2 = 0.40, 0.22  # quadratic limb darkening, TESS band, Teff 5530 K (Claret 2017, approximate)


def overlap(z, k):
    """Fraction of the planet's disc that lies on the stellar disc."""
    out = np.zeros_like(z)
    out[z <= 1 - k] = 1.0
    mid = (z > 1 - k) & (z < 1 + k)
    zz = z[mid]
    a1 = np.arccos(np.clip((zz**2 + k**2 - 1) / (2 * zz * k), -1, 1))
    a2 = np.arccos(np.clip((zz**2 + 1 - k**2) / (2 * zz), -1, 1))
    area = (
        k**2 * a1
        + a2
        - 0.5
        * np.sqrt(np.clip((-zz + k + 1) * (zz + k - 1) * (zz - k + 1) * (zz + k + 1), 0, None))
    )
    out[mid] = area / (np.pi * k**2)
    return out


def model(theta, tt):
    P, T0, k, b, rho = theta
    aR = 4.2066 * P ** (2 / 3) * rho ** (1 / 3)
    x = 2 * np.pi * (tt - T0) / P
    z = np.sqrt((aR * np.sin(x)) ** 2 + (b * np.cos(x)) ** 2)
    z[np.cos(x) < 0] = 99
    mu = np.sqrt(np.clip(1 - np.minimum(z, 1 - 1e-6) ** 2, 0, 1))
    I = (1 - U1 * (1 - mu) - U2 * (1 - mu) ** 2) / (1 - U1 / 3 - U2 / 6)
    return 1 - k**2 * I * overlap(z, k)
