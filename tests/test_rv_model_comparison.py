import pytest

pytest.importorskip("radvel")
from analysis.toi266.rv_model_comparison import radvel_k, velocities

def test_the_public_velocities_load_as_two_instruments():
    data = velocities()
    assert (data.tel == "hires").sum() == 94 and (data.tel == "espresso").sum() == 26
    assert data.t.between(1700, 3000).all() and abs(data.rv.median()) < 1


def test_an_earth_like_candidate_would_give_about_one_metre_per_second():
    assert abs(radvel_k(3.0, 5.839278) - 1.1) < 0.1
