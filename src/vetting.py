import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from config import CV_FOLDS, CV_SEED

IDENTIFIERS = ("toi", "tic", "disposition", "label", "sectors_used")
# Features that depend on the catalogued star rather than on the light curve alone
STELLAR = ("tmag", "teff", "logg", "rstar", "crowding", "planet_radius_earth", "duration_ratio")


def feature_names(table, stellar=True):
    skip = IDENTIFIERS if stellar else IDENTIFIERS + STELLAR
    return [c for c in table.columns if c not in skip]


def inputs(table, stellar=True):
    x = table[feature_names(table, stellar)].to_numpy(dtype=float)
    x[~np.isfinite(x)] = np.nan
    return x


def folds(table):
    """Train/test row indices; every signal of a star lands on the same side."""
    y = table.label.to_numpy(dtype=int)
    splitter = StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=CV_SEED)
    return list(splitter.split(y, y, table.tic.to_numpy()))


def fit(table, *, stellar=True):
    estimator = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=1.0, random_state=CV_SEED)
    return estimator.fit(inputs(table, stellar), table.label.to_numpy(dtype=int))


def score(estimator, table, *, stellar=True):
    return estimator.predict_proba(inputs(table, stellar))[:, 1]
