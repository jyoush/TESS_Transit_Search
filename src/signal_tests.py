"""Follow-up tests of one periodic signal, run on its flattened light curve.

These are the checks first made by hand on the TOI-266 candidate (analysis/toi266), in a
form cheap enough to run on every detection. Each returns plain numbers a model can use.
"""
import numpy as np

from src.features import box_depth, phase_time, robust_sigma

NULL_PHASES = np.linspace(0.1, 0.9, 21)
MIN_SIDE_POINTS = 0.5  # of the in-transit count, needed before and after a transit


def _events(lc, period, epoch, duration):
    """Per transit: depth, error, and whether it was observed before, during and after."""
    t, flux = lc["time"], lc["flux"]
    x = phase_time(t, period, epoch)
    number = np.round((t - epoch) / period).astype(int)
    inside, near = np.abs(x) < duration / 2, (np.abs(x) > duration) & (np.abs(x) < 3 * duration)
    sigma = robust_sigma(flux[np.abs(x) > duration])
    full = 0.5 * duration / np.median(np.diff(t))
    rows = []
    for n in np.unique(number[inside]):
        this = number == n
        depth, error, count = box_depth(flux, inside & this, sigma)
        if count < full:
            continue
        need = MIN_SIDE_POINTS * count
        both = (near & this & (x < 0)).sum() >= need and (near & this & (x > 0)).sum() >= need
        rows.append((n, depth, error, both))
    return rows, sigma


def repeat_tests(lc, period, epoch, duration):
    """Does every transit dip? A real transit repeats; noise gives dips and bumps alike."""
    rows, _ = _events(lc, period, epoch, duration)
    if not rows:
        return {}
    depth, error = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    return dict(dip_share=float(np.mean(depth > 0)),
                dip_share_1sigma=float(np.mean(depth > error)))


def phase_null(lc, period, epoch, duration):
    """The same box test at other phases of the same period.

    Its scatter measures the real noise at this period and duration, correlated noise
    included, so the calibrated SNR is comparable between stars and durations. The null
    phases were not masked while detrending, unlike the signal, so the calibrated SNR of a
    real signal is somewhat generous; every signal gets the same treatment.
    """
    flux = lc["flux"]
    sigma = robust_sigma(flux[np.abs(phase_time(lc["time"], period, epoch)) > duration])
    values = []
    for shift in NULL_PHASES:
        inside = np.abs(phase_time(lc["time"], period, epoch + shift * period)) < duration / 2
        depth, error, count = box_depth(flux, inside, sigma)
        if count:
            values.append(depth / error)
    if len(values) < 5:
        return {}
    spread = float(np.std(values))
    inside = np.abs(phase_time(lc["time"], period, epoch)) < duration / 2
    depth, error, count = box_depth(flux, inside, sigma)
    if not count or not spread > 0:
        return dict(phase_sd=spread)
    return dict(phase_sd=spread, calibrated_snr=float(depth / error / spread),
                phase_max_snr=float(np.max(values)))


def sector_tests(lc, period, epoch, duration):
    """Is the dip there in every sector, at a consistent depth?"""
    flux, sector = lc["flux"], lc["sector"]
    x = phase_time(lc["time"], period, epoch)
    inside = np.abs(x) < duration / 2
    sigma = robust_sigma(flux[np.abs(x) > duration])
    total = box_depth(flux, inside, sigma)[0]
    snrs, pulls = [], []
    for s in np.unique(sector[inside]):
        depth, error, count = box_depth(flux, inside & (sector == s), sigma)
        if count:
            snrs.append(depth / error)
            pulls.append((depth - total) / error)
    if not snrs:
        return {}
    return dict(sectors_with_transits=len(snrs), sectors_with_dip=int(np.sum(np.array(snrs) > 0)),
                sector_min_snr=float(np.min(snrs)), sector_chi2=float(np.mean(np.square(pulls))))


def centroid_test(lc, period, epoch, duration):
    """Centroid shift in transit, per sector, against the same measurement at other phases.

    Sectors have different detector orientations, so shifts are never averaged across
    them; each is scaled by its own scatter and the scaled shifts are combined. Transits
    not observed on both sides are left out: a pointing jump at a data gap is not a shift.
    """
    t, sector = lc["time"], lc["sector"]

    def shift(name, start, s):
        rows, _ = _events(lc, period, start, duration)
        keep = [n for n, _, _, both in rows if both]
        x = phase_time(t, period, start)
        number = np.round((t - start) / period).astype(int)
        use = np.isin(number, keep) & (sector == s)
        inside, near = use & (np.abs(x) < duration / 2), use & (np.abs(x) > duration) \
            & (np.abs(x) < 3 * duration)
        if inside.sum() < 10 or near.sum() < 10:
            return np.nan
        return lc[name][inside].mean() - lc[name][near].mean()

    scaled = []
    for s in np.unique(sector):
        for name in ("column", "row"):
            value = shift(name, epoch, s)
            null = np.array([shift(name, epoch + p * period, s) for p in NULL_PHASES])
            null = null[np.isfinite(null)]
            if np.isfinite(value) and len(null) >= 5 and null.std() > 0:
                scaled.append(value / null.std())
    if not scaled:
        return {}
    return dict(centroid_sector_sigma=float(np.sqrt(np.mean(np.square(scaled)))),
                centroid_sector_max=float(np.max(np.abs(scaled))))


def signal_tests(lc, period, epoch, duration):
    """All follow-up tests of one signal as a flat dict."""
    out = {}
    for test in (repeat_tests, phase_null, sector_tests, centroid_test):
        out.update(test(lc, period, epoch, duration))
    return out


TEST_NAMES = ("dip_share", "dip_share_1sigma", "phase_sd", "calibrated_snr", "phase_max_snr",
              "sectors_with_transits", "sectors_with_dip", "sector_min_snr", "sector_chi2",
              "centroid_sector_sigma", "centroid_sector_max")
