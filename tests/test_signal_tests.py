import numpy as np

from src.features import flatten, phase_time
from src.search import search
from src.signal_tests import TEST_NAMES, signal_tests
from tests.test_features import DEPTH, DURATION, EPOCH, PERIOD, star


def checks(target, period=PERIOD, epoch=EPOCH):
    return signal_tests(flatten(target, [(period, epoch, DURATION)]), period, epoch, DURATION)


def test_a_real_transit_repeats_in_every_transit_and_sector():
    result = checks(star())
    assert result["dip_share"] == 1.0 and result["dip_share_1sigma"] > 0.9
    assert result["sectors_with_dip"] == result["sectors_with_transits"] == 2
    assert result["calibrated_snr"] > 20 and result["sector_min_snr"] > 10
    assert result["centroid_sector_sigma"] < 3


def test_a_wrong_ephemeris_fails_the_repeat_and_phase_tests():
    result = checks(star(), period=PERIOD * 1.37, epoch=EPOCH + 0.4)
    assert result["dip_share_1sigma"] < 0.5 and abs(result["calibrated_snr"]) < 4


def test_a_flipped_light_curve_has_no_dips():
    target = star()
    flipped = dict(target, flux=(2 - target["flux"]).astype(np.float32))
    result = checks(flipped)
    assert result["dip_share"] == 0.0 and result["calibrated_snr"] < -20


def test_centroid_shift_is_flagged_and_gap_transits_are_ignored():
    assert checks(star(shift=0.01))["centroid_sector_sigma"] > 5
    target = star()
    # A pointing jump right after one transit, followed by a data gap.
    jump = (target["time"] > EPOCH + DURATION / 2) & (target["time"] < EPOCH + 0.2)
    gap = (target["time"] > EPOCH + DURATION) & (target["time"] < EPOCH + 1.0)
    column = target["column"] + 0.05 * jump
    cut = {k: (v[~gap] if np.ndim(v) and len(v) == len(gap) else v)
           for k, v in dict(target, column=column.astype(np.float32)).items()}
    assert checks(cut)["centroid_sector_sigma"] < 3


def test_search_attaches_the_tests_to_detections_only():
    found = search(star())
    assert all(name in found[0] for name in TEST_NAMES)
    assert "calibrated_snr" not in found[1]


def test_injected_planet_is_found_at_its_period_and_passes_the_tests():
    from src import inject
    from src.search import same_period
    quiet = star()
    built_in = np.abs(phase_time(quiet["time"], PERIOD, EPOCH)) < DURATION / 2
    quiet = dict(quiet, flux=(quiet["flux"] + DEPTH * built_in).astype(np.float32))
    planet = dict(period=4.2, epoch=1.3, ratio=0.04, impact=0.3, density=1.0)
    model = inject.transit_model(quiet["time"], *planet.values())
    assert abs((1 - model.min()) / planet["ratio"] ** 2 - 1.2) < 0.15  # limb-darkened centre
    assert abs(inject.duration(4.2, 0.04, 0.3, 1.0) - (model < 1).sum() * 2 / 1440 / 13) < 0.01
    first = search(inject.inject(quiet, planet))[0]
    assert first["detected"] and same_period(first["period"], 4.2) == 1
    assert first["dip_share"] == 1.0 and first["calibrated_snr"] > 10
    drawn = inject.draw(np.random.default_rng(0), quiet)
    assert 0.5 <= drawn["period"] <= 15 and 5 <= drawn["expected_snr"] <= 20
