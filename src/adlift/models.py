"""Baselines and uplift models, all with the same simple interface.

Every model has:
    fit(X, t, y)      -> learn from features X, treatment t (0/1), outcome y (0/1)
    predict(X)        -> one uplift score per user (higher = target first)
"""

import numpy as np
from causalml.inference.meta import BaseSClassifier, BaseTClassifier, BaseXClassifier
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class RandomModel:
    """Baseline 1: target users in random order. Any real model must beat this."""

    name = "random"

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, X, t, y):
        return self

    def predict(self, X) -> np.ndarray:
        return np.random.default_rng(self.seed).random(len(X))


class ResponseModel:
    """Baseline 2: the classic "who is likely to buy?" model (logistic regression).

    Trained on treated users only, the way a normal campaign model would be: it learns
    P(buy | saw ads, X). It ranks likely buyers first, which is NOT the same as ranking
    the users ads actually persuade. That's exactly what we want to show.
    """

    name = "response"

    def __init__(self, seed: int = 42):
        self.model = make_pipeline(StandardScaler(),
                                   LogisticRegression(max_iter=1000, random_state=seed))

    def fit(self, X, t, y):
        treated = np.asarray(t) == 1
        self.model.fit(X[treated], np.asarray(y)[treated])
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class _MetaLearner:
    """Shared wrapper around causalml meta-learners."""

    name = "meta"

    def __init__(self, lgbm_params: dict, seed: int = 42, treat_share: float = 0.85):
        self.params = {**lgbm_params, "random_state": seed}
        self.treat_share = treat_share
        self.model = self._build()

    def clf(self):
        return LGBMClassifier(**self.params)

    def reg(self):
        return LGBMRegressor(**self.params)

    def _build(self):
        raise NotImplementedError

    def _p(self, n: int) -> np.ndarray:
        # Propensity = chance of being treated. It was set by the experiment (85% for
        # everyone), so we pass the known value instead of letting causalml estimate it.
        return np.full(n, self.treat_share)

    def fit(self, X, t, y):
        self.model.fit(np.asarray(X), treatment=np.asarray(t), y=np.asarray(y), p=self._p(len(X)))
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(self.model.predict(np.asarray(X), p=self._p(len(X)))).ravel()


class SLearner(_MetaLearner):
    """One model; treatment is just another input feature.

    uplift = model(X, treated=1) - model(X, treated=0)
    Simple, but the tree may barely use the treatment column if its effect is small.
    """

    name = "s_learner"

    def _build(self):
        return BaseSClassifier(learner=self.clf(), control_name=0)


class TLearner(_MetaLearner):
    """Two separate models: one on treated users, one on control users.

    uplift = model_treated(X) - model_control(X)
    Easy to understand; the difference of two noisy models can be noisy itself.
    """

    name = "t_learner"

    def _build(self):
        return BaseTClassifier(learner=self.clf(), control_name=0)


class XLearner(_MetaLearner):
    """T-Learner plus a second stage that models the uplift directly.

    1. Fit outcome models on treated and control users (like the T-Learner).
    2. For each treated user: imputed effect = actual outcome - control model's guess.
       For each control user: imputed effect = treated model's guess - actual outcome.
    3. Fit regressors that predict those imputed effects from X.
    4. Blend the two effect models, weighted by the propensity.
    Designed for unbalanced groups like our 85/15 split.
    """

    name = "x_learner"

    def _build(self):
        return BaseXClassifier(outcome_learner=self.clf(), effect_learner=self.reg(),
                               control_name=0)


MODELS = {m.name: m for m in [RandomModel, ResponseModel, SLearner, TLearner, XLearner]}


def build(name: str, cfg: dict, seed: int | None = None):
    """Create a model by name using settings from config.yaml."""
    seed = cfg["seed"] if seed is None else seed
    cls = MODELS[name]
    if issubclass(cls, _MetaLearner):
        return cls(cfg["model"]["lgbm"], seed=seed,
                   treat_share=cfg["experiment"]["expected_treatment_share"])
    return cls(seed=seed)
