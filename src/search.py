import numpy as np
from astropy.timeseries import BoxLeastSquares

from config import (MASK_DURATIONS, MATCH_TOLERANCE, SEARCH_BIN_DAYS, SEARCH_DURATIONS,
                    SEARCH_FREQUENCY_STEP, SEARCH_MAX_GLITCHES, SEARCH_MAX_PERIOD,
                    SEARCH_MAX_SHARE, SEARCH_MAX_SIGNALS, SEARCH_MIN_PERIOD,
                    SEARCH_MIN_REPEAT_SNR, SEARCH_MIN_SNR, SEARCH_MIN_TRANSITS,
                    SEARCH_STRETCH_GAP, SEARCH_WINDOW_DAYS)
from src.features import (box_depth, flatten, phase_time, robust_sigma, signal_features,
                          trend)
from src.signal_tests import signal_tests

HARMONICS = (1, 2, 1 / 2, 3, 1 / 3)


def bin_series(t, flux, sector, step=SEARCH_BIN_DAYS):
    """Mean time and flux in bins of `step` days, with the noise of each sector's bins."""
    index = np.floor((t - t[0]) / step).astype(np.int64)
    _, start, count = np.unique(index, return_index=True, return_counts=True)
    tb, fb = np.add.reduceat(t, start) / count, np.add.reduceat(flux, start) / count
    sb = sector[start]
    noise = np.ones(len(tb))
    for s in np.unique(sb):
        noise[sb == s] = robust_sigma(fb[sb == s])
    ok = (count >= 0.5 * np.median(count)) & (noise > 0)
    return tb[ok], fb[ok], sb[ok], noise[ok]


def stretches(t, sector, gap=SEARCH_STRETCH_GAP):
    """Number of the stretch each point belongs to: sectors that follow one another with
    no gap longer than `gap` days form one stretch of data."""
    ids, stretch, end = np.zeros(len(t), dtype=int), 0, None
    for s in np.unique(sector):
        m = sector == s
        if end is not None and t[m].min() - end > gap:
            stretch += 1
        ids[m], end = stretch, t[m].max()
    return ids


def trial_frequencies(longest, sectors=1):
    """Trial frequencies from 1/longest to 1/SEARCH_MIN_PERIOD.

    The spacing grows as frequency^(2/3), following how transit duration scales with period,
    so a transit stays aligned over a stretch of `sectors` sectors at every period.
    """
    low, high = (1 / longest) ** (1 / 3), (1 / SEARCH_MIN_PERIOD) ** (1 / 3)
    step = SEARCH_FREQUENCY_STEP / (3 * (1 / SEARCH_MAX_PERIOD) ** (2 / 3) * sectors)
    return np.arange(low, high, step) ** 3


def periodogram(t, flux, stretch, noise, periods):
    """Box-search SNR at each trial period, added in quadrature over stretches of data.

    Each stretch (see `stretches`) is searched on its own, so the trial periods only need
    to be fine enough for the longest stretch even when a star's sectors are years apart.
    Sectors that follow one another are folded together: their transits line up, which
    noise does not.
    """
    total = np.zeros(len(periods))
    for s in np.unique(stretch):
        m = stretch == s
        if m.sum() < 200:
            continue
        power = BoxLeastSquares(t[m], flux[m], dy=noise[m]).power(
            periods, SEARCH_DURATIONS, objective="snr")
        total += np.maximum(power.depth_snr, 0) ** 2
    return np.sqrt(total)


def refine(t, flux, noise, period, baseline):
    """Best period, epoch and duration near `period`, fitted to all sectors together."""
    span = max(t[-1] - t[0], baseline)
    width = SEARCH_DURATIONS[-1] / (baseline * period)
    step = SEARCH_DURATIONS[0] / (8 * span * period)
    frequency = 1 / period + np.arange(-width, width + step, step)
    frequency = frequency[(frequency >= 1 / SEARCH_MAX_PERIOD)
                          & (frequency <= 1 / SEARCH_MIN_PERIOD)]
    power = BoxLeastSquares(t, flux, dy=noise).power(1 / frequency, SEARCH_DURATIONS,
                                                     objective="snr")
    i = int(np.argmax(power.depth_snr))
    return float(power.period[i]), float(power.transit_time[i]), float(power.duration[i])


def prepare(target, masked):
    """Detrended, binned flux with the `masked` signals removed: time, flux, sector, noise."""
    t, sector = target["time"], target["sector"]
    hide = np.zeros(len(t), dtype=bool)
    for period, epoch, duration in masked:
        hide |= np.abs(phase_time(t, period, epoch)) < MASK_DURATIONS * duration
    flux = target["flux"].astype(float)
    base = trend(t, flux, hide, SEARCH_WINDOW_DAYS)
    keep = np.isfinite(base) & ~hide
    if keep.sum() < 500:
        return None
    return bin_series(t[keep], (flux / base)[keep], sector[keep])


def strongest(target, masked):
    """Strongest periodic dip left in a star once the `masked` signals are removed."""
    series = prepare(target, masked)
    if series is None or len(series[0]) < 200:
        return None
    tb, fb, sb, noise = series
    baseline = max(np.ptp(tb[sb == s]) for s in np.unique(sb))
    # One sector cannot show three transits of a period longer than half its length.
    several = len(np.unique(sb)) > 1
    stretch = stretches(tb, sb)
    longest = max(len(np.unique(sb[stretch == s])) for s in np.unique(stretch))
    frequency = trial_frequencies(SEARCH_MAX_PERIOD if several
                                  else min(SEARCH_MAX_PERIOD, baseline / 2), longest)
    power = periodogram(tb, fb, stretch, noise, 1 / frequency)
    spread = robust_sigma(power)
    if not spread > 0:
        return None
    i = int(np.argmax(power))
    period, epoch, duration = refine(tb, fb, noise, 1 / frequency[i], baseline)
    return dict(period=period, epoch=epoch, duration=duration,
                sde=float((power[i] - np.median(power)) / spread))


def repeat_test(lc, period, epoch, duration):
    """How well a signal repeats: its SNR with the deepest single transit left out, the
    share of the total dip that transit carries, and its time.

    A real transit repeats, so no single event dominates; an isolated glitch does.
    """
    t, flux = lc["time"], lc["flux"]
    x = phase_time(t, period, epoch)
    inside = np.abs(x) < duration / 2
    sigma = robust_sigma(flux[np.abs(x) > duration])
    number = np.round((t - epoch) / period).astype(int)
    events = np.unique(number[inside])
    lost = np.array([(1 - flux[inside & (number == n)]).sum() for n in events])
    if len(events) < 2 or not sigma > 0 or lost.sum() <= 0:
        return 0.0, 1.0, epoch
    deepest = events[int(np.argmax(lost))]
    depth, error, _ = box_depth(flux, inside & (number != deepest), sigma)
    return float(depth / error), float(lost.max() / lost.sum()), float(epoch + deepest * period)


def passes(row):
    return (row.get("snr", 0) >= SEARCH_MIN_SNR
            and row.get("n_transits", 0) >= SEARCH_MIN_TRANSITS and repeats(row))


def repeats(row):
    return (row["repeat_snr"] >= SEARCH_MIN_REPEAT_SNR
            and row["deepest_share"] <= SEARCH_MAX_SHARE)


def search(target, known=(), star=None, max_signals=SEARCH_MAX_SIGNALS):
    """Signals found in one star's light curves, strongest first, with vetting features.

    `known` signals (period, epoch, duration) are masked before searching. Each signal found
    is masked in turn and the search repeated until one fails the detection thresholds. A
    signal carried by one deep event is treated as a glitch: the event is masked and the
    search repeated.
    """
    masked, found, glitches = list(known), [], 0
    while len(found) < max_signals:
        peak = strongest(target, masked)
        if peak is None:
            break
        signal = (peak["period"], peak["epoch"], peak["duration"])
        lc = flatten(target, [signal] + masked)
        row = dict(rank=len(found) + 1, epoch=peak["epoch"], sde=peak["sde"])
        row.update(signal_features(lc, *signal, star))
        row["repeat_snr"], row["deepest_share"], deepest = repeat_test(lc, *signal)
        row["detected"] = bool(passes(row))
        if (row.get("snr", 0) >= SEARCH_MIN_SNR and not repeats(row)
                and glitches < SEARCH_MAX_GLITCHES):
            glitches += 1
            masked.append((1e9, deepest, max(2 * peak["duration"], 0.25)))
            continue
        if row["detected"]:
            row.update(signal_tests(lc, *signal))
        found.append(row)
        if not row["detected"]:
            break
        masked.append(signal)
    return found


def same_period(period, other, tolerance=MATCH_TOLERANCE):
    """Harmonic (1, 2, 1/2, 3, 1/3) of `other` that `period` matches, else None."""
    for harmonic in HARMONICS:
        if abs(period / (other * harmonic) - 1) < tolerance:
            return harmonic
    return None
