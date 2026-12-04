import numpy as np
import pandas as pd

from adlift.checks import data_quality, exposure_check, smd, srm_test


def make_df(n=20_000, share=0.85, seed=0):
    rng = np.random.default_rng(seed)
    t = (rng.random(n) < share).astype(int)
    return pd.DataFrame({
        "f0": rng.normal(size=n),
        "f1": rng.normal(size=n),
        "treatment": t,
        "exposure": t * (rng.random(n) < 0.3),
    })


def test_srm_passes_on_correct_split():
    assert not srm_test(make_df(), "treatment", 0.85)["srm_detected"]


def test_srm_catches_wrong_split():
    assert srm_test(make_df(share=0.80), "treatment", 0.85)["srm_detected"]


def test_smd_balanced_when_random():
    assert smd(make_df(), ["f0", "f1"], "treatment")["balanced"].all()


def test_smd_flags_shifted_feature():
    df = make_df()
    df.loc[df.treatment == 1, "f0"] += 0.5
    out = smd(df, ["f0", "f1"], "treatment").set_index("feature")
    assert not out.loc["f0", "balanced"]
    assert out.loc["f1", "balanced"]


def test_exposure_only_in_treatment():
    assert exposure_check(make_df(), "treatment", "exposure")["passed"]


def test_exposure_check_fails_on_leak():
    df = make_df()
    df.loc[df.index[df.treatment == 0][:5], "exposure"] = 1
    assert not exposure_check(df, "treatment", "exposure")["passed"]


def test_data_quality_counts_duplicates():
    df = make_df(n=100)
    df = pd.concat([df, df.iloc[:3]])
    assert data_quality(df, ["f0", "f1"])["duplicate_rows"] == 3
