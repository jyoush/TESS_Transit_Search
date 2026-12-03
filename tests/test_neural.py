import numpy as np
import pandas as pd
import pytest

from config import GLOBAL_BINS, LOCAL_BINS
from src import candidates, vetting
from src.neural_data import WIDTH, earlier_signals, fold_star, star_groups
from tests.test_features import DURATION, EPOCH, PERIOD, star

torch = pytest.importorskip("torch")
from src import neural  # noqa: E402  (needs torch)


def signals(n=600, seed=0):
    """Real signals dip at the centre of the local view; null ones are noise."""
    rng = np.random.default_rng(seed)
    kind = np.repeat(["catalogued", "injected", "null"], [n // 6, n // 3, n // 2])
    views = rng.normal(0, 0.3, (n, WIDTH))
    middle = GLOBAL_BINS + LOCAL_BINS // 2
    views[kind != "null", middle - 4:middle + 5] -= 1
    views[kind != "null", GLOBAL_BINS // 2] -= 1
    table = pd.DataFrame(dict(
        tic=rng.integers(0, n // 3, n), sample=np.where(kind == "null", "field", "recovery"),
        kind=kind, label=(kind != "null").astype(float), period=rng.uniform(1, 10, n),
        snr=rng.uniform(7, 30, n), sde=rng.normal(8 + 6 * (kind != "null"), 2, n),
        repeat_snr=rng.normal(5, 1, n), deepest_share=rng.uniform(0, 1, n)))
    return table, views.astype(np.float32)


def test_network_reads_the_three_views_and_mirroring_keeps_their_order():
    x = torch.arange(2.0 * WIDTH).reshape(2, WIDTH)
    flipped = neural.mirrored(x)
    assert flipped[0, 0] == GLOBAL_BINS - 1 and flipped[0, GLOBAL_BINS] == GLOBAL_BINS + 60
    assert torch.equal(neural.mirrored(flipped), x)
    assert neural.Network()(x).shape == (2,)


def test_network_learns_the_dip_and_is_reproducible():
    table, views = signals()
    y, weight = table.label.to_numpy(), candidates.signal_weights(table)
    train, test = vetting.folds(table)[0]
    first = neural.score(neural.fit(views[train], y[train], weight[train], table.tic[train],
                                    epochs=6), views[test])
    again = neural.score(neural.fit(views[train], y[train], weight[train], table.tic[train],
                                    epochs=6), views[test])
    assert np.array_equal(first, again) and first.min() >= 0 and first.max() <= 1
    assert first[y[test] == 1].min() > first[y[test] == 0].max()


def test_every_signal_is_scored_by_a_network_that_never_saw_its_star(monkeypatch):
    table, views = signals(240)
    rows = pd.DataFrame(dict(tic=[*table.tic[:30], 10_000, 10_001]))
    row_views = np.concatenate([views[:30], views[:2]])
    fitted = []

    def fit(x, y, weight, groups, **kwargs):
        fitted.append(set(groups))
        return len(fitted) - 1

    scored = {}
    monkeypatch.setattr(neural, "fit", fit)
    monkeypatch.setattr(neural, "score", lambda model, x: scored.setdefault(
        model, len(x)) * 0 + np.full(len(x), float(model)))
    held_out, scores = neural.star_unseen_scores(table, views, rows, row_views,
                                                 log=lambda *_: None)
    assert len(fitted) == 6 and fitted[5] == set(table.tic)
    for network, tic in zip(held_out, table.tic):
        assert tic not in fitted[int(network)]
    for network, tic in zip(scores[:30], rows.tic):  # the network that left its star out
        assert tic not in fitted[int(network)]
    assert (scores[30:] == 5).all() and scored[5] == 2  # new stars: the network of all
    assert (held_out[:30] == scores[:30]).all()


def detections(rows):
    columns = ["tic", "sample", "inverted", "rank", "sectors_used", "period", "epoch",
               "duration_hours"]
    table = pd.DataFrame(rows, columns=columns)
    for key in ("period", "epoch", "ratio", "impact", "density"):
        table["injected_" + key] = np.nan
    return table


def test_views_are_folded_at_the_search_ephemeris_with_earlier_signals_masked(tmp_path):
    np.savez_compressed(tmp_path / "7.npz", **star())
    table = detections([(7, "recovery", False, 1, 2, PERIOD, EPOCH, DURATION * 24),
                        (7, "recovery", False, 2, 2, 4.1, 0.7, 2.0),
                        (7, "hosts", True, 1, 2, 2.3, 0.2, 2.0),
                        (7, "injected hosts", False, 1, 2, 5.0, 2.0, 3.0)])
    table.loc[3, ["injected_" + k for k in ("period", "epoch", "ratio", "impact", "density")]] = [
        5.0, 2.0, 0.08, 0.2, 1.4]
    table["earlier"] = earlier_signals(table)
    assert table.earlier.tolist() == [(), ((PERIOD, EPOCH, DURATION),), (), ()]
    (key, rows), = star_groups(table).items()
    assert key == (False, 7)
    out = dict(fold_star((tmp_path, 7, rows, [(PERIOD, EPOCH, DURATION)])))
    assert all(curve.shape == (WIDTH,) and np.isfinite(curve).all() for curve in out.values())
    local = slice(GLOBAL_BINS, GLOBAL_BINS + LOCAL_BINS)
    middle = GLOBAL_BINS + LOCAL_BINS // 2
    assert out[0][middle] < -0.8 and out[3][middle] < -0.8  # the transit and the fake planet
    assert abs(out[2][local]).max() == pytest.approx(1) and abs(out[2][middle]) < 1
    with pytest.raises(ValueError, match="expected 3 sectors"):
        fold_star((tmp_path, 7, [(0, "hosts", False, 3, (), 2.3, 0.2, 2.0)], []))
