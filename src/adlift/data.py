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


def prepare() -> None:
    """Run the whole pipeline: download -> convert -> sample."""
    cfg = load_config()
    download(cfg)
    convert(cfg)
    make_sample(cfg)


if __name__ == "__main__":
    prepare()
