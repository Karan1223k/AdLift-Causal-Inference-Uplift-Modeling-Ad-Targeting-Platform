"""Retrain the champion model with one command, log it to MLflow, and promote it only
if it beats the current champion.

    python -m adlift.train                  # full training data (~8.4M users)
    python -m adlift.train --sample 500000  # quick run on a random subset

Steps:
    1. load train + validation splits                 (split.py)
    2. train the S-Learner on visits                  (models.py)
    3. score validation users, measure Qini           (evaluate.py)
    4. set the "show ad" cut-off at the top 42%       (Phase 5 rule)
    5. log settings, scores and model to MLflow       (the training diary)
    6. challenger beats champion? -> promote it        (champion / challenger)
"""

import argparse
import json
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np

from adlift.data import ROOT, load_config
from adlift.evaluate import summary
from adlift.models import build
from adlift.score import Scorer, export_s_learner
from adlift.split import load_split


def current_champion(cfg: dict) -> dict | None:
    path = ROOT / cfg["serve"]["champion_file"]
    return json.loads(path.read_text()) if path.exists() else None


def should_promote(challenger_qini: float, champion: dict | None, min_gain: float = 0.0) -> bool:
    """Replace the champion only if the challenger is clearly better.

    No champion yet -> the first model wins by default.
    Same or worse -> keep the old one, so a bad month of data can't silently
    downgrade the model the business is using.
    """
    if champion is None:
        return True
    return challenger_qini > champion["valid_qini"] + min_gain


def promote(model_txt: Path, info: dict, cfg: dict) -> Path:
    """Copy the challenger into place as the new champion."""
    champion_file = ROOT / cfg["serve"]["champion_file"]
    champion_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(model_txt, champion_file.parent / info["model_file"])
    champion_file.write_text(json.dumps(info, indent=2))
    return champion_file


def setup_mlflow(cfg: dict) -> None:
    db = ROOT / cfg["mlflow"]["tracking_uri"]
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    name = cfg["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(db.parent / "mlartifacts").as_uri())
    mlflow.set_experiment(name)


def train(cfg: dict | None = None, sample: int | None = None) -> dict:
    cfg = cfg or load_config()
    tc, cols = cfg["train"], cfg["columns"]
    if tc["model"] != "s_learner":
        raise ValueError("Serving supports the S-Learner only (the Phase 4 winner).")
    feats, T, Y = cols["features"], cols["treatment"], cols["outcome"]

    # 1. data
    tr = load_split("train", cfg)
    va = load_split("valid", cfg)
    if sample:
        tr = tr.sample(n=min(sample, len(tr)), random_state=cfg["seed"])

    setup_mlflow(cfg)
    with mlflow.start_run() as run, tempfile.TemporaryDirectory() as tmp:
        # 2. train
        start = time.time()
        model = build(tc["model"], cfg).fit(tr[feats], tr[T], tr[tc["outcome"]])
        train_seconds = time.time() - start

        # 3. score validation with the exact file production will use
        model_txt = export_s_learner(model, Path(tmp) / "model.txt")
        info = {"run_id": run.info.run_id, "model_file": "champion.txt", "features": feats,
                "threshold": 0.0}
        scores = Scorer(lgb.Booster(model_file=str(model_txt)), info).uplift(va[feats])
        metrics = summary(va[Y], va[T], scores)

        # 4. cut-off: users above this score are in the top target_share
        threshold = float(np.quantile(scores, 1 - tc["target_share"]))

        # 5. log to MLflow
        mlflow.log_params({"model": tc["model"], "trained_on": tc["outcome"],
                           "train_rows": len(tr), "seed": cfg["seed"],
                           "target_share": tc["target_share"],
                           **{f"lgbm_{k}": v for k, v in cfg["model"]["lgbm"].items()}})
        mlflow.log_metrics({"valid_qini": metrics["qini"],
                            "valid_uplift_at_10": metrics["uplift@10%"],
                            "valid_uplift_at_30": metrics["uplift@30%"],
                            "threshold": threshold, "train_seconds": train_seconds})
        mlflow.log_artifact(str(model_txt))

        # 6. champion / challenger
        champion = current_champion(cfg)
        promoted = should_promote(metrics["qini"], champion, tc["min_gain"])
        mlflow.set_tag("promoted", str(promoted).lower())
        info.update({"model": tc["model"], "trained_on": tc["outcome"], "threshold": threshold,
                     "target_share": tc["target_share"], "valid_qini": metrics["qini"],
                     "valid_uplift_at_10": metrics["uplift@10%"], "train_rows": len(tr),
                     "trained_at": datetime.now(UTC).isoformat(timespec="seconds")})
        if promoted:
            promote(model_txt, info, cfg)

    return {"run_id": info["run_id"], "valid_qini": round(metrics["qini"], 4),
            "champion_qini": round(champion["valid_qini"], 4) if champion else None,
            "promoted": promoted, "threshold": threshold, "train_rows": len(tr),
            "train_seconds": round(train_seconds)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Retrain the uplift model.")
    ap.add_argument("--sample", type=int, help="train on a random subset of this many users")
    result = train(sample=ap.parse_args().sample)
    for k, v in result.items():
        print(f"{k:>14}: {v}")
    print("New champion promoted." if result["promoted"] else "Champion kept (challenger not better).")
