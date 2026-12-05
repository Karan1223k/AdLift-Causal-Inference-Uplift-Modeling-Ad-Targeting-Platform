import numpy as np
from sklift.metrics import uplift_at_k

from adlift.evaluate import bootstrap, by_decile, cumulative_curve, paired_win_rate, summary
from adlift.profit import best, policy_statement, profit_curve, sensitivity


def fake(n=60_000, seed=0):
    """Ads add +10 points of buying, but only for the 20% of users with x > 0.84."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = (rng.random(n) < 0.85).astype(int)
    y = (rng.random(n) < 0.02 + 0.10 * t * (x > 0.84)).astype(int)
    return x, t, y


def test_curve_ends_at_overall_uplift():
    x, t, y = fake()
    c = cumulative_curve(y, t, x)
    overall = y[t == 1].mean() - y[t == 0].mean()
    assert abs(c["uplift_rate"].iloc[-1] - overall) < 1e-12
    assert c["frac"].iloc[-1] == 1.0


def test_curve_matches_sklift_uplift_at_k():
    x, t, y = fake()
    c = cumulative_curve(y, t, x, n_points=10)
    assert abs(c.loc[2, "uplift_rate"] - uplift_at_k(y, x, t, strategy="overall", k=0.3)) < 1e-3


def test_good_score_beats_random():
    x, t, y = fake()
    rnd = np.random.default_rng(1).random(len(x))
    assert summary(y, t, x)["qini"] > summary(y, t, rnd)["qini"] + 0.1


def test_deciles_put_persuadables_first():
    x, t, y = fake()
    d = by_decile(y, t, x)
    assert d.loc[0, "uplift"] > 0.05 and abs(d.loc[9, "uplift"]) < 0.02


def test_paired_bootstrap():
    x, t, y = fake()
    rnd = np.random.default_rng(1).random(len(x))
    b = bootstrap(y, t, {"good": x, "random": rnd}, n_boot=20)
    assert paired_win_rate(b, "good", "random") == 1.0
    assert b.loc["good", "qini_ci_low"] < b.loc["good", "qini_boot_mean"] < b.loc["good", "qini_ci_high"]


def test_profit_picks_the_persuadable_share():
    x, t, y = fake(n=200_000)
    # each persuadable user is worth 0.10 * 50 = $5; others ~$0 -> target ~top 20% at $1 cost
    c = profit_curve(y, t, x, value=50, cost=1.0, population=1_000_000)
    assert 0.15 <= best(c)["frac"] <= 0.25
    assert "Targeting the top" in policy_statement(c, 0.2)


def test_profit_targets_nobody_when_ads_too_expensive():
    x, t, y = fake()
    c = profit_curve(y, t, x, value=50, cost=100.0, population=1_000_000)
    assert best(c)["frac"] == 0.0


def test_sensitivity_grid_shape():
    x, t, y = fake()
    s = sensitivity(y, t, x, values=[10, 50], costs=[0.1, 1.0], population=1000)
    assert len(s) == 4
