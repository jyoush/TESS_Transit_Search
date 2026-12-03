import sys

import numpy as np
import pytest

pytest.importorskip("radvel")
from analysis.toi266.rv_candidate import gls_basis, gls_power
from analysis.toi266.rv_completeness import crossing, empirical_fap, main, recovered_fractions
from analysis.toi266.rv_model_comparison import posterior, velocities
from analysis.toi266.rv_residual_peak import aliases, local_sinusoid, spectral_window


def test_vectorized_injection_matches_direct_periodograms():
    rng = np.random.default_rng(267)
    t = rng.uniform(0, 100, 35)
    f = np.linspace(0.02, 0.5, 101)
    target = f[24]
    offsets = np.stack((t < 50, t >= 50), axis=1)
    null, waves = gls_basis(t, np.ones(len(t)), offsets, f)
    y = rng.normal(size=len(t)) + offsets @ [3, -4]
    templates = np.sin(2 * np.pi * target * t + rng.uniform(0, 2 * np.pi, (30, 1)))
    masses = [0, 1, 50]
    maxima = np.full(99, 0.3)
    actual = recovered_fractions(y, templates, masses, null, waves, f, target, 0.01, maxima)
    expected = []
    for k in masses:
        power = gls_power(y + k * templates, null, waves)
        peak = power.argmax(axis=1)
        count = (maxima >= power.max(axis=1)[:, None]).sum(axis=1)
        expected.append(np.mean((abs(f[peak] - target) <= 0.01) & ((1 + count) / 100 <= 0.01)))
    assert actual == expected and actual[0] == 0 and actual[-1] == 1
    assert crossing([1, 4], [0.2, 0.8], 0.5) == pytest.approx(2)
    assert crossing([1, 4], [0.2, 0.8], 0.9) is None


def test_sampling_window_and_daily_sidebands():
    np.testing.assert_allclose(
        spectral_window(np.arange(10), np.array([0.5, 1.0]), np.ones(10)),
        [0, 1],
        atol=1e-14,
    )
    a = aliases(5, 26)["solar day"]
    assert [x["period_days"] for x in a] == pytest.approx([1.25, 5 / 6])


def test_fixed_period_sinusoid_uses_both_quadratures():
    t = np.linspace(2200, 2400, 80)
    theta = 2 * np.pi * (t - 2300) / 26
    v = 1.2 - 3 * np.sin(theta) + 4 * np.cos(theta)
    result = local_sinusoid(t, v, np.ones(len(t)), np.ones((len(t), 1)), 26)
    assert result["k_m_s"] == pytest.approx(5)
    assert result["quadrature_m_s"] == pytest.approx([-3, 4])


def test_radvel_only_varies_periods_explicitly_given_bounds():
    post = posterior(velocities(), [(10.75, 1393.09), (26.05, 2300)], period_bounds={2: (24, 28)})
    assert "per1" not in post.name_vary_params()
    assert "per2" in post.name_vary_params()
    post.params["per2"].value = 30
    post.vector.dict_to_vector()
    assert post.logprob() == -np.inf


def test_empirical_fap_counts_tied_noise_maxima_and_includes_one_trial():
    maxima = np.r_[np.full(98, 0.15), 0.25]
    np.testing.assert_allclose(empirical_fap([0.15, 0.25, 0.26], maxima), [1, 0.02, 0.01])


def test_completeness_cli_rejects_unresolvable_false_alarm_threshold(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rv_completeness", "--noise-trials", "98"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "--noise-trials must be at least 99" in capsys.readouterr().err
