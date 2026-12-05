import numpy as np
import pandas as pd
import pytest

from adlift.data import load_config
from adlift.models import MODELS, build
from adlift.split import load_split, split_data

CFG = load_config()
FAST = {**CFG, "model": {**CFG["model"], "lgbm": {"n_estimators": 30, "min_child_samples": 50,
                                                   "verbose": -1}}}


def fake_data(n=30_000, seed=0):
    """Ads only work for users with x0 > 0."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    t = (rng.random(n) < 0.85).astype(int)
    p = 0.05 + 0.10 * t * (X[:, 0] > 0)
    y = (rng.random(n) < p).astype(int)
    return X, t, y


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_returns_one_score_per_user(name):
    X, t, y = fake_data()
    scores = build(name, FAST).fit(X, t, y).predict(X[:500])
    assert scores.shape == (500,)
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("name", ["s_learner", "t_learner", "x_learner"])
def test_uplift_models_find_the_persuadable_users(name):
    X, t, y = fake_data()
    scores = build(name, FAST).fit(X, t, y).predict(X)
    # users with x0 > 0 should get clearly higher uplift than the rest
    assert scores[X[:, 0] > 0].mean() > scores[X[:, 0] <= 0].mean() + 0.03


def test_split_keeps_strata_and_sizes():
    rng = np.random.default_rng(0)
    n = 20_000
    df = pd.DataFrame({"f0": rng.normal(size=n), "treatment": (rng.random(n) < 0.85).astype(int),
                       "conversion": (rng.random(n) < 0.05).astype(int)})
    parts = split_data(df, CFG)
    assert sum(len(p) for p in parts.values()) == n
    assert abs(len(parts["train"]) / n - 0.6) < 0.01
    for p in parts.values():
        assert abs(p["treatment"].mean() - df["treatment"].mean()) < 0.005
        assert abs(p["conversion"].mean() - df["conversion"].mean()) < 0.003


def test_test_set_is_locked():
    with pytest.raises(PermissionError):
        load_split("test")
