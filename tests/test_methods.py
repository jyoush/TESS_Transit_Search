import numpy as np
import pytest

from src import methods

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")
pytest.importorskip("catboost")


def table(n=600, seed=0):
    """Rows of 200 stars; the first input tells real from null, the second has gaps."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = np.column_stack([y + rng.normal(0, 0.3, n), rng.normal(0, 1, n), rng.normal(0, 1, n)])
    x[rng.random(n) < 0.2, 1] = np.nan
    return x, y, np.where(y == 1, 2.0, 1.0), np.arange(n) % 200


def test_blend_is_the_mean_of_the_log_odds():
    assert np.allclose(methods.blended([np.array([0.5, 0.9]), np.array([0.5, 0.1])]), 0.5)
    assert methods.blended([np.array([0.0]), np.array([1.0])])[0] == pytest.approx(0.5)
    x, y, weight, _ = table()
    model = methods.Blend().fit(x, y, sample_weight=weight)
    odds = model.predict_proba(x)
    assert odds.shape == (len(y), 2) and np.allclose(odds.sum(1), 1)
    assert np.mean((odds[:, 1] > 0.5) == y) > 0.9
    alone = [m.predict_proba(x)[:, 1] for m in model.models]
    assert len(alone) == 3 and np.allclose(odds[:, 1], methods.blended(alone))
