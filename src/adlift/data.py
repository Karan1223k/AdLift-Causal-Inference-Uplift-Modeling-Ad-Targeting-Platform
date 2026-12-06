"""Download, convert and load the Criteo uplift dataset."""

import urllib.request
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    """Read config.yaml into a dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def download(cfg: dict) -> Path:
    """Download the raw CSV once. Skips if the file already exists."""
    raw = ROOT / cfg["data"]["raw_file"]
    if raw.exists():
        print(f"Already downloaded: {raw}")
        return raw
    raw.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {cfg['data']['url']} ...")
    tmp = raw.with_suffix(".part")
    urllib.request.urlretrieve(cfg["data"]["url"], tmp)
    tmp.rename(raw)
    print(f"Saved to {raw}")
    return raw


def convert(cfg: dict) -> Path:
    """Turn the raw CSV into a compact Parquet file (float32 features, int8 labels)."""
    out = ROOT / cfg["data"]["full_file"]
    if out.exists():
        print(f"Already converted: {out}")
        return out
    cols = cfg["columns"]
    labels = [cols["treatment"], cols["exposure"], cols["outcome"], cols["second_outcome"]]
    dtypes = {f: "float32" for f in cols["features"]} | {c: "int8" for c in labels}
    df = pd.read_csv(ROOT / cfg["data"]["raw_file"], dtype=dtypes, engine="pyarrow")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")
    return out


def make_sample(cfg: dict) -> Path:
    """Save a random sample for fast experiments."""
    out = ROOT / cfg["data"]["sample_file"]
    df = pd.read_parquet(ROOT / cfg["data"]["full_file"])
    sample = df.sample(n=cfg["data"]["sample_size"], random_state=cfg["seed"])
    sample.to_parquet(out, index=False)
    print(f"Saved {len(sample):,}-row sample to {out}")
    return out


def load(sample: bool = False, cfg: dict | None = None) -> pd.DataFrame:
    """Load the full dataset, or the small sample."""
    cfg = cfg or load_config()
    key = "sample_file" if sample else "full_file"
    return pd.read_parquet(ROOT / cfg["data"][key])


def make_fake(n: int = 200_000, seed: int = 0) -> pd.DataFrame:
    """Synthetic data with the same columns as Criteo. NOT real data.

    Used by CI (GitHub can't download 300 MB on every push) and for trying the pipeline
    without the real dataset. Ads only raise visits for users with f0 > 0.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 12)).astype("float32"),
                      columns=[f"f{i}" for i in range(12)])
    t = (rng.random(n) < 0.85).astype("int8")
    visit = rng.random(n) < 0.04 + 0.04 * t * (df["f0"].to_numpy() > 0)
    conversion = visit & (rng.random(n) < 0.06)
    return df.assign(treatment=t, exposure=(t * (rng.random(n) < 0.04)).astype("int8"),
                     visit=visit.astype("int8"), conversion=conversion.astype("int8"))


def write_fake_splits(n: int, cfg: dict | None = None) -> Path:
    """Save fake train/valid/test splits. Refuses to overwrite real ones."""
    cfg = cfg or load_config()
    out = ROOT / cfg["split"]["dir"]
    if (out / "train.parquet").exists():
        raise FileExistsError(f"{out} already has splits; not overwriting them with fake data.")
    out.mkdir(parents=True, exist_ok=True)
    df = make_fake(n, seed=cfg["seed"])
    cut = [int(n * cfg["split"]["train"]), int(n * (cfg["split"]["train"] + cfg["split"]["valid"]))]
    for name, part in zip(["train", "valid", "test"], [df[:cut[0]], df[cut[0]:cut[1]], df[cut[1]:]]):
        part.reset_index(drop=True).to_parquet(out / f"{name}.parquet", index=False)
    print(f"Wrote {n:,} fake users to {out}")
    return out


def prepare() -> None:
    """Run the whole pipeline: download -> convert -> sample."""
    cfg = load_config()
    download(cfg)
    convert(cfg)
    make_sample(cfg)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Download and prepare the Criteo dataset.")
    ap.add_argument("--fake", type=int, metavar="N",
                    help="instead, write N synthetic users as splits (for CI / quick tries)")
    args = ap.parse_args()
    write_fake_splits(args.fake) if args.fake else prepare()
