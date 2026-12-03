import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import vetting
from src.dataset import build
from tests.test_features import DURATION, EPOCH, PERIOD, star


def catalogue(rows):
    columns = ["toi", "tic", "disposition", "label", "period", "epoch", "duration"]
    tois = pd.DataFrame(rows, columns=columns)
    return tois.assign(tmag=10.0, teff=5700.0, logg=4.4, rstar=1.0, mstar=1.0)


def test_build_reads_cached_stars(tmp_path):
    np.savez_compressed(tmp_path / "7.npz", **star())
    np.savez_compressed(tmp_path / "8.npz", time=np.array([]), flux=np.array([]),
                        column=np.array([]), row=np.array([]), sector=np.array([]),
                        crowding=np.array([]))
    tois = catalogue([(102.01, 8, "PC", np.nan, 2.0, 0.5, 0.1),
                      (101.02, 7, "PC", np.nan, 5.0, 0.3, 0.1),
                      (101.01, 7, "KP", 1.0, PERIOD, EPOCH, DURATION),
                      (103.01, 9, "FP", 0.0, 2.0, 0.5, 0.1)])
    table = build(tois, tmp_path, jobs=1)
    assert table.toi.tolist() == [101.01, 101.02]
    assert table.sectors_used.tolist() == [2, 2]
    assert table.snr[0] > 100 > 5 > table.snr[1]
    assert table.crowding[0] == np.float64(0.975)


def labelled(n=400, seed=0):
    """SNR says nothing about the label; `secondary_snr` and `rstar` do."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    return pd.DataFrame(dict(
        toi=np.arange(n) + 0.01, tic=np.arange(n) // 2, disposition=np.where(label, "CP", "FP"),
        label=label.astype(float), sectors_used=1, snr=rng.normal(30, 5, n),
        noise=rng.normal(0, 1, n), secondary_snr=rng.normal(4 * (1 - label), 1, n),
        rstar=rng.normal(1 + label, 1, n)))


def test_vetting_beats_snr_and_keeps_stars_together():
    table = labelled()
    table.loc[::7, "secondary_snr"] = np.nan
    scores = np.zeros((2, len(table)))
    for train, test in vetting.folds(table):
        assert not set(table.tic[train]) & set(table.tic[test])
        for i, stellar in enumerate((False, True)):
            model = vetting.fit(table.iloc[train], stellar=stellar)
            scores[i, test] = vetting.score(model, table.iloc[test], stellar=stellar)
    assert sorted(np.concatenate([test for _, test in vetting.folds(table)])) == list(range(400))
    assert scores.min() >= 0 and scores.max() <= 1
    assert roc_auc_score(table.label, table.snr) < 0.6
    assert roc_auc_score(table.label, scores[0]) > 0.9
    assert roc_auc_score(table.label, scores[1]) > roc_auc_score(table.label, table.snr) + 0.3
    assert 0 <= (scores[1, table.label == 0] >= 0.5).mean() < 0.2


def test_scores_new_signals():
    table = labelled()
    assert "rstar" not in vetting.feature_names(table, stellar=False)
    fresh = labelled(50, seed=1)
    scores = vetting.score(vetting.fit(table), fresh)
    assert scores.shape == (50,)
    assert scores[fresh.label == 1].mean() > scores[fresh.label == 0].mean() + 0.5
