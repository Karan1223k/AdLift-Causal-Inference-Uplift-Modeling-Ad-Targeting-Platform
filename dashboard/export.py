"""Turn the project's results into small CSV files for the dashboard (and Power BI).

The dashboard never touches the 14M-row dataset. It only reads the tables saved here,
which are a few KB each and safe to put on GitHub.

    python dashboard/export.py
"""

import pandas as pd

from adlift import evaluate as ev
from adlift import monitor as mo
from adlift import stats as st
from adlift.data import ROOT, load, load_config
from adlift.score import Scorer
from adlift.split import load_split

OUT = ROOT / "dashboard" / "data"
POLICIES = {"s_learner_visit": "Uplift model", "response": "Response model", "random": "Random"}


def experiment(cfg: dict) -> None:
    """Phases 1-2: is the split fair, do ads work, where do they work more?"""
    c = cfg["columns"]
    df = load(cfg=cfg)
    rows = [st.ab_test(df, c["treatment"], y) for y in ("conversion", "visit")]
    iv = st.iv_cace(df, c["treatment"], c["exposure"], "conversion")
    ab = pd.DataFrame(rows)
    ab["users"] = len(df)
    ab["exposed_share_of_treated"] = iv["first_stage"]
    ab["cace"] = [iv["cace"], None]
    ab["complier_baseline"] = [iv["complier_baseline"], None]
    ab.to_csv(OUT / "ab_test.csv", index=False)

    seg = st.segment_lifts(df, c["treatment"], "conversion", c["features"])
    seg.to_csv(OUT / "segments.csv", index=False)
    print("experiment: done")


def targeting() -> None:
    """Phases 4-5: uplift by decile and cumulative curves on the locked test set."""
    test = pd.read_parquet(ROOT / "data" / "processed" / "test_scores.parquet")
    y, t = test["conversion"].to_numpy(), test["treatment"].to_numpy()

    deciles, curves = [], []
    for col, name in POLICIES.items():
        d = ev.by_decile(y, t, test[col])
        deciles.append(d.assign(policy=name))
        curves.append(ev.cumulative_curve(y, t, test[col], n_points=100).assign(policy=name))
    pd.concat(deciles).to_csv(OUT / "deciles.csv", index=False)
    pd.concat(curves).to_csv(OUT / "curves.csv", index=False)
    print("targeting: done")


def monitoring(cfg: dict) -> None:
    """Phase 7: the 10-week replay with injected problems (same as the notebook)."""
    scorer = Scorer.load()
    ref = mo.build_reference(cfg, scorer)
    weeks = mo.make_weeks(load_split("test", cfg, unlock_test=True), 10,
                          cfg["monitor"]["holdout_share"], seed=cfg["seed"])
    plan = [("Normal", lambda d: d)] * 3 + [
        ("Data bug: f8 = 0", lambda d: mo.pipeline_bug(d, "f8", 0.0)),
        ("Normal", lambda d: d),
        ("2x more high-f9 users", lambda d: mo.population_shift(d, "f9", 2)),
        ("5x more high-f9 users", lambda d: mo.population_shift(d, "f9", 5)),
        ("Normal", lambda d: d),
        ("Ads persuade different people", mo.concept_drift),
        ("Normal", lambda d: d),
    ]
    results = [mo.check(fn(w), ref, scorer, cfg) for (_, fn), w in zip(plan, weeks)]
    table = mo.summary_table(results, [p[0] for p in plan])
    table["targeted_uplift_se"] = [r["targeted_uplift_se"] for r in results]
    table["expected_uplift"] = ref["targeted_uplift"]
    table["expected_share"] = ref["share_targeted"]
    table.to_csv(OUT / "monitoring.csv")
    print("monitoring: done")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    targeting()
    monitoring(cfg)
    experiment(cfg)
