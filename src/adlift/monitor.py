"""Phase 7: notice automatically when the model stops working.

Every week of production traffic gets three checks:

1. Input drift: do this week's users look like the users the model was trained on?
   PSI and KS per feature, plus a check for values never seen in training (data bugs).
2. Score drift: does the model's output look normal? (PSI of the uplift scores and
   the share of users it decides to target.)
3. Performance: does the ad still work better on the users the model picks?
   Measured with a permanent random holdout: a small share of users never gets ads,
   so we can always compare "targeted + ad" against "targeted-type, no ad".

Then one action per week: ok / watch / fix data / retrain.

    python -m adlift.monitor week.parquet            # check one batch of users
    python -m adlift.monitor week.parquet --retrain  # ...and retrain if needed
"""

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from adlift.data import ROOT, load_config
from adlift.score import Scorer, read_table
from adlift.split import load_split

# --- drift measures -----------------------------------------------------------------------


def _bin_edges(ref: np.ndarray, bins: int) -> np.ndarray:
    # Quantile edges from the reference. Many Criteo features have one very common value,
    # so repeated edges are dropped: such a feature simply gets fewer bins.
    return np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))


def psi(ref, cur, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index: how much a distribution moved between two samples.

    PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%).
    Rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 big shift.
    """
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = _bin_edges(ref, bins)
    n_bins = len(edges) + 1
    r = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=n_bins) / len(ref)
    c = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=n_bins) / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def ks(ref, cur) -> float:
    """Kolmogorov-Smirnov statistic: the biggest gap between the two cumulative curves
    (0 = identical, 1 = completely different). We use the statistic, not the p-value:
    with ~280k users a week, even a meaningless difference gets a tiny p-value."""
    return float(stats.ks_2samp(ref, cur).statistic)


def out_of_range(ref, cur) -> float:
    """Share of values outside anything seen in training: usually a broken data feed."""
    ref, cur = np.asarray(ref), np.asarray(cur)
    return float(np.mean((cur < ref.min()) | (cur > ref.max())))


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, features: list[str],
                  cfg: dict) -> pd.DataFrame:
    m = cfg["monitor"]
    rows = []
    for f in features:
        p = psi(ref[f], cur[f])
        oor = out_of_range(ref[f], cur[f])
        status = ("data error" if oor > m["out_of_range_alert"] else
                  "drift" if p >= m["psi_alert"] else
                  "watch" if p >= m["psi_warn"] else "ok")
        rows.append({"feature": f, "psi": p, "ks": ks(ref[f], cur[f]),
                     "out_of_range": oor, "status": status})
    return pd.DataFrame(rows).set_index("feature")


# --- performance with the random holdout --------------------------------------------------


def targeted_uplift(df: pd.DataFrame, show_ad: np.ndarray, outcome: str = "visit",
                    treatment: str = "treatment") -> tuple[float, float]:
    """Uplift among users the model targets: (got the ad) vs (holdout, same kind of user).

    Returns (uplift, standard error). Holdout users never get ads but are still scored,
    so the targeted part of the holdout shows what targeted users would do without the ad.
    """
    top = df[np.asarray(show_ad)]
    a = top.loc[top[treatment] == 1, outcome]
    b = top.loc[top[treatment] == 0, outcome]
    return float(a.mean() - b.mean()), float(np.sqrt(a.var() / len(a) + b.var() / len(b)))


# --- reference: what "normal" looks like --------------------------------------------------


def build_reference(cfg: dict | None = None, scorer: Scorer | None = None) -> dict:
    """Training users for input drift; validation users for scores and expected uplift."""
    cfg = cfg or load_config()
    scorer = scorer or Scorer.load()
    feats = cfg["columns"]["features"]
    tr = load_split("train", cfg)
    ref = tr.sample(n=min(cfg["monitor"]["reference_size"], len(tr)), random_state=cfg["seed"])
    va = load_split("valid", cfg)
    scores = scorer.uplift(va[feats])
    show = scorer.decide(scores)
    base, _ = targeted_uplift(va, show)
    return {"features": ref[feats].reset_index(drop=True), "scores": scores,
            "share_targeted": float(show.mean()), "targeted_uplift": base}


# --- one week's check ---------------------------------------------------------------------


def check(batch: pd.DataFrame, reference: dict, scorer: Scorer, cfg: dict) -> dict:
    """Run all checks on one batch of users and decide what to do."""
    feats = scorer.features
    drift = feature_drift(reference["features"], batch, feats, cfg)
    scores = scorer.uplift(batch[feats])
    show = scorer.decide(scores)
    out = {"users": len(batch),
           "max_feature_psi": float(drift["psi"].max()),
           "worst_feature": drift["psi"].idxmax(),
           "score_psi": psi(reference["scores"], scores),
           "share_targeted": float(show.mean()),
           "expected_share": reference["share_targeted"],
           "drift": drift}

    # Performance needs outcomes + the holdout (in production they arrive later).
    if {"treatment", "visit"} <= set(batch.columns):
        up, se = targeted_uplift(batch, show)
        z = (reference["targeted_uplift"] - up) / se  # how far below normal, in std errors
        out.update({"targeted_uplift": up, "targeted_uplift_se": se,
                    "expected_uplift": reference["targeted_uplift"],
                    "uplift_drop_p": float(stats.norm.sf(z))})
    out["action"], out["reasons"] = decide(out, cfg)
    return out


def decide(result: dict, cfg: dict) -> tuple[str, list[str]]:
    """Turn the checks into one action.

    fix data  -> values the model has never seen: a broken feed. Retraining on broken
                 data would teach the model the bug, so fix the pipeline first.
    retrain   -> users or results have really changed.
    watch     -> something moved a little, or the model targets noticeably more or fewer
                 users than planned (which changes the ad budget); keep an eye on it.
    ok        -> nothing to do.
    """
    m = cfg["monitor"]
    d = result["drift"]
    broken = d.index[d["status"] == "data error"].tolist()
    if broken:
        return "fix data", [f"unseen values in {', '.join(broken)}"]

    reasons = []
    drifted = d.index[d["status"] == "drift"].tolist()
    if drifted:
        reasons.append(f"inputs drifted: {', '.join(drifted)}")
    if result["score_psi"] >= m["psi_alert"]:
        reasons.append(f"scores drifted (PSI {result['score_psi']:.2f})")
    if result.get("uplift_drop_p", 1.0) < m["perf_alpha"]:
        reasons.append(f"targeted uplift fell to {result['targeted_uplift'] * 100:.2f} pts "
                       f"(normal {result['expected_uplift'] * 100:.2f})")
    if reasons:
        return "retrain", reasons

    watched = d.index[d["status"] == "watch"].tolist()
    if watched:
        reasons.append(f"small shift: {', '.join(watched)}")
    if result["score_psi"] >= m["psi_warn"]:
        reasons.append(f"scores shifted a little (PSI {result['score_psi']:.2f})")
    gap = result["share_targeted"] - result["expected_share"]
    if abs(gap) > m["share_tolerance"]:
        reasons.append(f"targeting {result['share_targeted']:.0%} of users instead of "
                       f"{result['expected_share']:.0%} (ad budget changes)")
    return ("watch", reasons) if reasons else ("ok", [])


# --- replay: simulate weeks of production traffic -----------------------------------------


def make_weeks(df: pd.DataFrame, n_weeks: int, holdout_share: float, seed: int = 42
               ) -> list[pd.DataFrame]:
    """Split held-out users into weeks, shrinking the control group to the holdout size.

    The experiment kept 15% of users without ads. A real business would keep fewer,
    so we keep just enough control users that they are `holdout_share` of all users.
    """
    rng = np.random.default_rng(seed)
    c = df["treatment"] == 0
    keep_c = holdout_share * (~c).sum() / ((1 - holdout_share) * c.sum())
    df = df[~c | (rng.random(len(df)) < keep_c)]
    week = rng.integers(0, n_weeks, len(df))
    return [df[week == w].reset_index(drop=True) for w in range(n_weeks)]


def pipeline_bug(df: pd.DataFrame, feature: str, value: float = 0.0) -> pd.DataFrame:
    """A broken feed: one feature suddenly arrives as a constant (e.g. 0)."""
    return df.assign(**{feature: value})


def population_shift(df: pd.DataFrame, feature: str, weight: float, seed: int = 42
                     ) -> pd.DataFrame:
    """More of one kind of user: users with an above-median value of `feature` become
    `weight` times as common (e.g. a new marketing channel brings different people)."""
    w = np.where(df[feature] > df[feature].median(), weight, 1.0)
    return df.sample(n=len(df), replace=True, weights=w, random_state=seed).reset_index(drop=True)


def concept_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """The users look the same, but who responds to ads changes: outcomes are shuffled
    across users, so features no longer predict uplift. Input checks can't see this."""
    rng = np.random.default_rng(seed)
    cols = ["treatment", "visit", "conversion"]
    out = df.copy()
    out[cols] = df[cols].to_numpy()[rng.permutation(len(df))]
    return out


def summary_table(results: list[dict], labels: list[str]) -> pd.DataFrame:
    keys = ["max_feature_psi", "worst_feature", "score_psi", "share_targeted",
            "targeted_uplift", "uplift_drop_p", "action"]
    t = pd.DataFrame([{k: r.get(k) for k in keys} for r in results])
    t.insert(0, "scenario", labels)
    t["reasons"] = ["; ".join(r["reasons"]) for r in results]
    t.index = pd.RangeIndex(1, len(t) + 1, name="week")
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check one batch of users for drift.")
    ap.add_argument("batch", help=".parquet or .csv of users (f0..f11, optional outcomes)")
    ap.add_argument("--retrain", action="store_true", help="retrain if the check says so")
    args = ap.parse_args()
    cfg = load_config()
    scorer = Scorer.load()
    result = check(read_table(ROOT / args.batch), build_reference(cfg, scorer), scorer, cfg)
    print(result["drift"].round(3))
    print(f"\nscore PSI {result['score_psi']:.3f} | targeted {result['share_targeted']:.1%}")
    print(f"ACTION: {result['action'].upper()}  {'; '.join(result['reasons'])}")
    if result["action"] == "retrain" and args.retrain:
        from adlift.train import train
        print(train())
