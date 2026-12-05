"""Train / validation / test split, with the test set locked until final evaluation."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from adlift.data import ROOT, load, load_config

NAMES = ("train", "valid", "test")


def split_data(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Split into train / valid / test, stratified by treatment AND outcome.

    Stratifying on both keeps the same share of (treated, bought), (treated, didn't),
    (control, bought), (control, didn't) in every split. With only ~4,000 control
    buyers in the whole dataset, an unlucky split could otherwise starve one part.
    """
    cols = cfg["columns"]
    s = cfg["split"]
    strata = df[cols["treatment"]].astype(str) + "_" + df[cols["outcome"]].astype(str)
    train, rest = train_test_split(df, train_size=s["train"], stratify=strata,
                                   random_state=cfg["seed"])
    valid_share = s["valid"] / (s["valid"] + s["test"])
    valid, test = train_test_split(rest, train_size=valid_share, stratify=strata.loc[rest.index],
                                   random_state=cfg["seed"])
    return {"train": train, "valid": valid, "test": test}


def save_splits(cfg: dict | None = None) -> dict[str, int]:
    """Create the splits from the full dataset and save them as Parquet files."""
    cfg = cfg or load_config()
    out = ROOT / cfg["split"]["dir"]
    out.mkdir(parents=True, exist_ok=True)
    parts = split_data(load(cfg=cfg), cfg)
    for name, part in parts.items():
        part.reset_index(drop=True).to_parquet(out / f"{name}.parquet", index=False)
    return {name: len(part) for name, part in parts.items()}


def load_split(name: str, cfg: dict | None = None, unlock_test: bool = False) -> pd.DataFrame:
    """Load one split. The test set refuses to load unless explicitly unlocked.

    Looking at the test set while building models leaks information into our choices
    and makes the final score look better than it really is. The lock makes that
    mistake impossible to make by accident.
    """
    if name not in NAMES:
        raise ValueError(f"split must be one of {NAMES}")
    if name == "test" and not unlock_test:
        raise PermissionError("Test set is locked until final evaluation (pass unlock_test=True).")
    cfg = cfg or load_config()
    return pd.read_parquet(Path(ROOT / cfg["split"]["dir"]) / f"{name}.parquet")


if __name__ == "__main__":
    print(save_splits())
