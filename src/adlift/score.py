"""Score users with the champion model: used by the API and for batch scoring.

Production doesn't need causalml or any training code. Our S-Learner is a single LightGBM
model with "saw the ad?" as its first input column, so:

    uplift = P(visit | ad, X) - P(visit | no ad, X)

We save that LightGBM model as a plain text file and score with LightGBM alone. It's
smaller, faster, and it installs anywhere (including Docker on Apple-chip Macs).

Batch scoring from the command line:
    python -m adlift.score users.parquet scored.parquet
"""

import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from adlift.data import ROOT, load_config


def export_s_learner(model, path: Path) -> Path:
    """Save the LightGBM model inside a fitted adlift SLearner as a text file."""
    model.model.models[1].booster_.save_model(str(path))
    return path


class Scorer:
    """The champion model plus its targeting rule, ready to score users."""

    def __init__(self, booster: lgb.Booster, info: dict):
        self.booster = booster
        self.info = info
        self.features = info["features"]
        self.threshold = info["threshold"]
        self.version = info["run_id"]

    @classmethod
    def load(cls, champion_file: str | Path | None = None) -> "Scorer":
        """Load the champion. Order: argument, ADLIFT_CHAMPION env variable, config.yaml."""
        champion_file = Path(champion_file or os.environ.get("ADLIFT_CHAMPION")
                             or ROOT / load_config()["serve"]["champion_file"])
        info = json.loads(champion_file.read_text())
        booster = lgb.Booster(model_file=str(champion_file.parent / info["model_file"]))
        return cls(booster, info)

    def uplift(self, X) -> np.ndarray:
        """Predicted uplift for each row of X (columns in self.features order)."""
        X = np.asarray(X, dtype=float)
        no_ad = np.column_stack([np.zeros(len(X)), X])
        ad = np.column_stack([np.ones(len(X)), X])
        return self.booster.predict(ad) - self.booster.predict(no_ad)

    def decide(self, uplift: np.ndarray) -> np.ndarray:
        """Show the ad if the user's uplift is in the top target_share (Phase 5 rule)."""
        return np.asarray(uplift) >= self.threshold

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add `uplift` and `show_ad` columns to a table of users."""
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing}")
        out = df.copy()
        out["uplift"] = self.uplift(df[self.features])
        out["show_ad"] = self.decide(out["uplift"])
        return out


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)


def write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False) if path.suffix == ".csv" else df.to_parquet(path, index=False)


def score_file(src: str | Path, dst: str | Path, champion_file=None,
               chunk_size: int = 1_000_000) -> dict:
    """Batch job: score every user in a CSV/Parquet file and save the result."""
    scorer = Scorer.load(champion_file)
    df = read_table(Path(src))
    parts = [scorer.score(df.iloc[i:i + chunk_size]) for i in range(0, len(df), chunk_size)]
    scored = pd.concat(parts) if parts else scorer.score(df)
    write_table(scored, Path(dst))
    return {"users": len(scored), "show_ad": int(scored["show_ad"].sum()),
            "share_targeted": float(scored["show_ad"].mean()) if len(scored) else 0.0,
            "model_version": scorer.version}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score a file of users with the champion model.")
    ap.add_argument("src", help="input .parquet or .csv with columns f0..f11")
    ap.add_argument("dst", help="output .parquet or .csv")
    ap.add_argument("--champion", help="path to champion.json (default: from config.yaml)")
    args = ap.parse_args()
    print(score_file(args.src, args.dst, args.champion))
