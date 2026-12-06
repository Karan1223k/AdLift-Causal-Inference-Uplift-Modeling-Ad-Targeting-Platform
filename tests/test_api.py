"""Phase 6 tests: the exported scorer, champion / challenger rule, and the API.

They use a tiny model trained on fake data, so they run in seconds and don't need
the real dataset or the real champion."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from adlift.data import load_config
from adlift.models import build
from adlift.score import Scorer, export_s_learner, score_file
from adlift.train import should_promote

CFG = load_config()
FEATURES = CFG["columns"]["features"]
FAST = {**CFG, "model": {**CFG["model"], "lgbm": {"n_estimators": 30, "min_child_samples": 50,
                                                   "verbose": -1}}}
USER = {f: 0.5 for f in FEATURES}


def fake_data(n=20_000, seed=0):
    """Ads only work for users with f0 > 0."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    t = (rng.random(n) < 0.85).astype(int)
    y = (rng.random(n) < 0.05 + 0.15 * t * (X["f0"] > 0)).astype(int)
    return X, t, y


@pytest.fixture(scope="module")
def trained():
    X, t, y = fake_data()
    return build("s_learner", FAST).fit(X, t, y), X


@pytest.fixture(scope="module")
def champion_file(trained, tmp_path_factory):
    model, _ = trained
    d = tmp_path_factory.mktemp("models")
    export_s_learner(model, d / "champion.txt")
    info = {"run_id": "test-run", "model_file": "champion.txt", "features": FEATURES,
            "threshold": 0.05, "model": "s_learner", "trained_at": "2026-01-01T00:00:00"}
    (d / "champion.json").write_text(json.dumps(info))
    return d / "champion.json"


@pytest.fixture(scope="module")
def client(champion_file):
    mp = pytest.MonkeyPatch()
    mp.setenv("ADLIFT_CHAMPION", str(champion_file))
    from api.main import app
    with TestClient(app) as c:
        yield c
    mp.undo()


# --- scorer -------------------------------------------------------------------------------

def test_exported_scorer_matches_training_model(trained, champion_file):
    """Production (LightGBM only) must give the same scores as the causalml model."""
    model, X = trained
    np.testing.assert_allclose(Scorer.load(champion_file).uplift(X[:1000]),
                               model.predict(X[:1000]), atol=1e-9)


def test_scorer_finds_the_persuadable_users(champion_file):
    X, _, _ = fake_data(seed=1)
    up = Scorer.load(champion_file).uplift(X)
    assert up[X["f0"] > 0].mean() > up[X["f0"] <= 0].mean() + 0.05


def test_batch_file_scoring(champion_file, tmp_path):
    X, _, _ = fake_data(n=500)
    X.to_parquet(tmp_path / "users.parquet")
    out = score_file(tmp_path / "users.parquet", tmp_path / "scored.csv", champion_file,
                     chunk_size=200)
    scored = pd.read_csv(tmp_path / "scored.csv")
    assert out["users"] == len(scored) == 500
    assert {"uplift", "show_ad"} <= set(scored.columns)


# --- champion / challenger ----------------------------------------------------------------

def test_first_model_becomes_champion():
    assert should_promote(0.10, None)


def test_only_a_better_model_replaces_the_champion():
    champ = {"valid_qini": 0.18}
    assert should_promote(0.19, champ)
    assert not should_promote(0.18, champ)
    assert not should_promote(0.17, champ)
    assert not should_promote(0.185, champ, min_gain=0.01)


# --- API ----------------------------------------------------------------------------------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_version"] == "test-run"


def test_score_one_user(client):
    r = client.post("/score", json=USER)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"uplift", "show_ad", "model_version"}
    assert body["show_ad"] == (body["uplift"] >= 0.05)


def test_persuadable_user_gets_the_ad(client):
    yes = client.post("/score", json={**USER, "f0": 2.0}).json()
    no = client.post("/score", json={**USER, "f0": -2.0}).json()
    assert yes["uplift"] > no["uplift"]
    assert yes["show_ad"] and not no["show_ad"]


def test_score_batch(client):
    users = [{**USER, "f0": v} for v in (-2.0, 0.0, 2.0)]
    r = client.post("/score/batch", json={"users": users})
    assert r.status_code == 200
    assert len(r.json()["decisions"]) == 3


@pytest.mark.parametrize("bad", [
    {k: v for k, v in USER.items() if k != "f3"},  # missing feature
    {**USER, "f3": "high"},                         # text instead of a number
    {**USER, "f12": 1.0},                           # unknown field
])
def test_bad_input_is_rejected(client, bad):
    assert client.post("/score", json=bad).status_code == 422


def test_empty_and_oversized_batches_are_rejected(client):
    assert client.post("/score/batch", json={"users": []}).status_code == 422
    too_many = [USER] * (CFG["serve"]["max_batch"] + 1)
    assert client.post("/score/batch", json={"users": too_many}).status_code == 413


# --- end-to-end training ------------------------------------------------------------------

def test_training_end_to_end(tmp_path, monkeypatch):
    """Fake splits -> train -> champion saved; training again with no gain keeps it."""
    from adlift.data import write_fake_splits
    from adlift.train import train

    cfg = {**FAST, "split": {**CFG["split"], "dir": str(tmp_path / "splits")},
           "mlflow": {**CFG["mlflow"], "tracking_uri": str(tmp_path / "mlflow.db")},
           "serve": {**CFG["serve"], "champion_file": str(tmp_path / "models" / "champion.json")}}
    write_fake_splits(20_000, cfg)
    monkeypatch.chdir(tmp_path)

    first = train(cfg)
    assert first["promoted"] and first["valid_qini"] > 0.05
    assert not train(cfg)["promoted"]  # same data, same seed -> not better -> champion kept
    scorer = Scorer.load(tmp_path / "models" / "champion.json")
    assert scorer.version == first["run_id"]
