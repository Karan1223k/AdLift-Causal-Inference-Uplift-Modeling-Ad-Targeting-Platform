"""Phase 7 tests: drift measures, drift injections and the action rules."""

import numpy as np
import pandas as pd
import pytest

from adlift import monitor as mo
from adlift.data import load_config

CFG = load_config()
rng = np.random.default_rng(0)
REF = rng.normal(size=50_000)


def test_psi_is_zero_for_the_same_population():
    assert mo.psi(REF, rng.normal(size=50_000)) < 0.01


def test_psi_flags_a_real_shift():
    assert mo.psi(REF, REF + 1.0) > CFG["monitor"]["psi_alert"]


def test_psi_handles_a_feature_with_one_very_common_value():
    spiky = np.where(rng.random(50_000) < 0.8, 4.68, rng.normal(size=50_000))
    assert np.isfinite(mo.psi(spiky, spiky))
    assert mo.psi(spiky, np.full(1000, -3.0)) > CFG["monitor"]["psi_alert"]


def test_out_of_range_spots_a_broken_feed():
    assert mo.out_of_range(REF, REF[:1000]) == 0
    assert mo.out_of_range(REF, np.full(100, 99.0)) == 1


def fake_week(n=20_000):
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["f0", "f1", "f2"])
    return X.assign(treatment=(rng.random(n) < 0.85).astype(int),
                    visit=(rng.random(n) < 0.05).astype(int),
                    conversion=(rng.random(n) < 0.003).astype(int))


def test_injections_change_what_they_should():
    w = fake_week()
    assert (mo.pipeline_bug(w, "f1", 0.0)["f1"] == 0).all()
    assert mo.population_shift(w, "f0", 5)["f0"].mean() > w["f0"].mean() + 0.3
    c = mo.concept_drift(w)
    pd.testing.assert_frame_equal(c[["f0", "f1", "f2"]], w[["f0", "f1", "f2"]])  # inputs untouched
    assert c["visit"].sum() == w["visit"].sum()                                  # same totals


def test_make_weeks_keeps_holdout_share():
    weeks = mo.make_weeks(fake_week(100_000), n_weeks=4, holdout_share=0.05)
    assert len(weeks) == 4
    share = 1 - pd.concat(weeks)["treatment"].mean()
    assert share == pytest.approx(0.05, abs=0.005)


def result(statuses=("ok",), score_psi=0.0, share=0.42, drop_p=0.5):
    drift = pd.DataFrame({"status": list(statuses)},
                         index=[f"f{i}" for i in range(len(statuses))])
    return {"drift": drift, "score_psi": score_psi, "share_targeted": share,
            "expected_share": 0.42, "uplift_drop_p": drop_p, "targeted_uplift": 0.01,
            "expected_uplift": 0.022}


@pytest.mark.parametrize("kwargs, action", [
    ({}, "ok"),
    ({"statuses": ("ok", "watch")}, "watch"),
    ({"share": 0.51}, "watch"),
    ({"statuses": ("ok", "drift")}, "retrain"),
    ({"score_psi": 0.3}, "retrain"),
    ({"drop_p": 0.001}, "retrain"),
    ({"statuses": ("data error", "drift"), "drop_p": 0.001}, "fix data"),  # data first
])
def test_decide(kwargs, action):
    assert mo.decide(result(**kwargs), CFG)[0] == action
