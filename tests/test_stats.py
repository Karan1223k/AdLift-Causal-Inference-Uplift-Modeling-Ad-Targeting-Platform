import numpy as np
import pandas as pd

from adlift.stats import (
    ab_test,
    bootstrap_ci,
    iv_cace,
    make_buckets,
    mde,
    regression_adjusted,
    segment_lifts,
)


def make_df(n=200_000, seed=0, effect=0.02, exposure_rate=0.4):
    """Fake experiment: ads raise conversion by `effect`, only for exposed users."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = (rng.random(n) < 0.85).astype(int)
    e = t * (rng.random(n) < exposure_rate)
    p = 0.05 + 0.02 * (x > 0) + effect * e
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"f0": x, "treatment": t, "exposure": e, "conversion": y})


def test_ab_test_finds_effect():
    r = ab_test(make_df(), "treatment", "conversion")
    # ITT = effect * exposure rate = 0.008
    assert r["abs_ci_low"] < 0.008 < r["abs_ci_high"]
    assert r["p_two_sided"] < 0.05


def test_ab_test_no_effect():
    r = ab_test(make_df(effect=0.0), "treatment", "conversion")
    assert r["abs_ci_low"] < 0 < r["abs_ci_high"]


def test_bootstrap_matches_formula():
    df = make_df()
    a = ab_test(df, "treatment", "conversion")
    b = bootstrap_ci(df, "treatment", "conversion", n_boot=5000)
    assert abs(a["abs_ci_low"] - b["abs_ci_low"]) < 0.001
    assert abs(a["abs_ci_high"] - b["abs_ci_high"]) < 0.001


def test_regression_adjustment_shrinks_se():
    df = make_df()
    # make the feature strongly predictive, like the real Criteo features
    df["conversion"] = ((df["f0"] > 1) | (df["conversion"] == 1)).astype(int)
    r = regression_adjusted(df, "treatment", "conversion", ["f0"])
    raw = ab_test(df, "treatment", "conversion")
    assert r["se"] < r["se_unadjusted"]
    # randomised data: adjusting should barely move the estimate
    assert abs(r["abs_lift"] - raw["abs_lift"]) < 2 * raw["se"]


def test_iv_recovers_effect_on_exposed():
    r = iv_cace(make_df(), "treatment", "exposure", "conversion")
    assert abs(r["first_stage"] - 0.4) < 0.01
    assert r["cace_ci_low"] < 0.02 < r["cace_ci_high"]
    assert abs(r["cace"] - r["itt"] / r["first_stage"]) < 1e-6


def test_mde_shrinks_with_more_users():
    assert mde(1_000_000, 200_000, 0.01)["abs_mde"] < mde(10_000, 2_000, 0.01)["abs_mde"]


def test_make_buckets_spiky_feature():
    x = pd.Series([5.0] * 80 + list(range(6, 26)))
    b = make_buckets(x)
    assert (b == "default").sum() == 80
    assert (b == "low").sum() == 10 and (b == "high").sum() == 10


def test_segment_lifts_has_bh_columns():
    out = segment_lifts(make_df(), "treatment", "conversion", ["f0"])
    assert {"p_adjusted", "significant_bh"} <= set(out.columns)
    assert (out["p_adjusted"] >= out["p_value"]).all()
