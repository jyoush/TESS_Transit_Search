import sys

import numpy as np
import pytest

pytest.importorskip("radvel")
from analysis.toi266.rv_candidate import circular_template, main, periodogram, phase_fold


def test_weighted_joint_gls_matches_nested_least_squares_including_known_period():
    rng = np.random.default_rng(266)
    t = np.sort(rng.uniform(0, 230, 70))
    tel = rng.random(len(t)) > 0.6
    sigma = rng.uniform(0.3, 1.8, len(t))
    known = circular_template(t, 10.75, 0.23)
    design = np.column_stack((tel, ~tel, known))
    rv = design @ [2, -4, 3] + circular_template(t, 5.84, 1) + rng.normal(0, sigma)
    periods = {"known": 10.75, "candidate": 5.84}
    frequencies = np.sort(1 / np.array(list(periods.values())))
    power, result = periodogram(t, rv, sigma, design, frequencies, periods, 200, rng)

    def chi2(x):
        x = x / sigma[:, None]
        y = rv / sigma
        beta = np.linalg.lstsq(x, y, rcond=1e-11)[0]
        return np.linalg.norm(y - x @ beta) ** 2

    for f, observed in zip(frequencies, power):
        theta = 2 * np.pi * f * t
        expected = 1 - chi2(np.column_stack((design, np.sin(theta), np.cos(theta)))) / chi2(design)
        assert observed == pytest.approx(expected)
    assert result["strongest_peak"] == result["probes"]["candidate"]
    assert 1 / 201 <= result["probes"]["candidate"]["global_fap"] <= 1
    levels = result["thresholds"]
    assert levels["0.01"] >= levels["0.05"] >= levels["0.1"]


def test_phase_is_zero_at_each_transit_and_template_has_correct_sign():
    t = np.array([10, 11, 12, 13, 14])
    phase = phase_fold(t, 4, 10)
    np.testing.assert_allclose(phase, [0, 0.25, -0.5, -0.25, 0])
    np.testing.assert_allclose(circular_template(phase, 1, 0), [0, -1, 0, 1, 0], atol=1e-14)


def test_cli_rejects_steps_that_round_to_zero_batches(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rv_candidate", "--steps", "24"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "--steps must be at least 25" in capsys.readouterr().err
