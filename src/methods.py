"""Tree classifiers blended by averaging their log-odds."""
import numpy as np
from scipy.special import expit, logit

from config import CV_SEED

THREADS = 8


def xgboost():
    """XGBoost draws its row samples per thread, so the thread count is part of the model."""
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                         tree_method="hist", n_jobs=THREADS, random_state=CV_SEED)


def lightgbm():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                          reg_lambda=1.0, random_state=CV_SEED, verbose=-1)


def catboost():
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=1500, learning_rate=0.05, depth=6,
                              random_seed=CV_SEED, verbose=0, allow_writing_files=False)


def blended(scores):
    """One probability from several: the mean of their log-odds."""
    return expit(np.mean([logit(np.clip(s, 1e-9, 1 - 1e-9)) for s in scores], axis=0))


class Blend:
    """Classifiers fitted on the same rows and blended; stands in for one estimator."""

    def fit(self, x, y, sample_weight=None):
        self.models = [make().fit(x, y, sample_weight=sample_weight)
                       for make in (xgboost, lightgbm, catboost)]
        return self

    def predict_proba(self, x):
        real = blended([model.predict_proba(x)[:, 1] for model in self.models])
        return np.column_stack([1 - real, real])
