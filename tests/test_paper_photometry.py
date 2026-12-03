import numpy as np

from analysis.toi266.paper_photometry import detrend, search_near_candidate
from analysis.toi266.transit_model import model
from src.features import phase_time


def test_narrow_bls_finds_the_injected_period_without_an_epoch():
    period = 5.83928
    time = np.concatenate([np.arange(start, start + 25, 0.015)
                           for start in (1382, 2115, 3937, 4262, 4290)])
    phase = phase_time(time, period, 1387.2577)
    flux = 1 - 250e-6 * (np.abs(phase) < 0.06)
    result = search_near_candidate(time, flux, np.full(len(time), 150e-6))
    assert abs(result.period[np.argmax(result.power)] - period) < 2e-4


def test_detrending_masks_known_orbits_but_leaves_the_candidate():
    time = np.arange(1382, 1409, 1 / 720)
    sector = np.full(len(time), 3)
    flux = 1 + 2e-5 * (time - time[0])
    flux += np.random.default_rng(266).normal(0, 50e-6, len(time))
    transit = np.abs(phase_time(time, 10.75101, 1758.620)) < 0.05
    candidate = np.abs(phase_time(time, 5.83928, 1387.2577)) < 0.05
    flux[transit] *= 0.998
    flux[candidate] *= 0.9998
    flat, keep = detrend(time, flux, sector)
    assert not keep[transit].any()
    assert keep[candidate & ~transit].mean() > 0.95
    assert np.median(flat[candidate & ~transit]) < 0.99985
    assert np.isclose(np.median(flat[~(candidate | transit)]), 1, atol=1e-5)


def test_folded_model_uses_the_reference_epoch_and_a_transit_depth():
    period, epoch = 5.839278, 1387.2577
    theta = (period, epoch, 0.012964, 0.29, 1.06)
    prediction = model(theta, epoch + np.array([0, period / 2, period]))
    assert 180 < (1 - prediction[0]) * 1e6 < 215
    np.testing.assert_allclose(prediction, [prediction[0], 1, prediction[0]])
