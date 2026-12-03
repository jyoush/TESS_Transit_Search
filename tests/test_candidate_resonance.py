from types import SimpleNamespace

import numpy as np
import pytest

from analysis.toi266.candidate_resonance import angles, commensurability, nearest_ratio
from analysis.toi266.dynamics import PLANETS, orbits, system


def test_nominal_system_starts_on_its_measured_periods():
    pytest.importorskip("rebound")
    sim = system(mass=dict.fromkeys(PLANETS, 1e-6),  # negligible interactions at setup
                 ecc=dict(candidate=0.2, c=0.1), peri=dict(candidate=70, c=200))
    assert np.allclose([orbit.P for orbit in orbits(sim)],
                       [planet["period"] for planet in PLANETS.values()])


@pytest.mark.parametrize(
    ("ratio", "order", "nearest"),
    [(1.841, 1, (2, 1)), (1.841, 2, (5, 3)), (3.358, 2, (3, 1)), (1.21, 2, (11, 9))],
)
def test_nearest_low_order_ratio_is_reduced(ratio, order, nearest):
    assert nearest_ratio(ratio, order) == nearest


def test_fractional_offset_and_beat_period():
    result = commensurability(6, 11, 2, 1)
    assert result["delta"] == pytest.approx(-1 / 12)
    assert result["super_period_days"] == pytest.approx(66)
    assert commensurability(6, 12, 2, 1)["super_period_days"] is None


def test_critical_angles_include_all_periapse_combinations():
    inner = SimpleNamespace(l=0.8, pomega=0.2)
    outer = SimpleNamespace(l=0.5, pomega=0.3)
    np.testing.assert_allclose(angles(inner, outer, 3, 1), [0.1, 0.2, 0.3])
