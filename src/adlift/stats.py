"""A/B testing and causal inference for the ad experiment.

Everything here works on the full 14M-row dataset in seconds by using
closed-form formulas instead of slow generic model fitting.
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------- A/B test

def ab_test(df: pd.DataFrame, treatment: str, outcome: str, alpha: float = 0.05) -> dict:
    """Difference in rates between treatment and control, with a normal-approximation CI.

    - absolute lift = rate_t - rate_c
    - relative lift = absolute lift / rate_c
    - z-test p-values: two-sided (H1: different) and one-sided (H1: treatment higher)
    """
    t = df.loc[df[treatment] == 1, outcome]
    c = df.loc[df[treatment] == 0, outcome]
    n_t, n_c = len(t), len(c)
    p_t, p_c = t.mean(), c.mean()
    diff = p_t - p_c
    se = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    z = stats.norm.ppf(1 - alpha / 2)
    z_stat = diff / se
    # CI for relative lift via the delta method on log(p_t / p_c)
    se_log = np.sqrt((1 - p_t) / (n_t * p_t) + (1 - p_c) / (n_c * p_c))
    ratio = p_t / p_c
    return {
        "outcome": outcome,
        "n_treatment": n_t,
        "n_control": n_c,
        "rate_treatment": p_t,
        "rate_control": p_c,
        "abs_lift": diff,
        "abs_ci_low": diff - z * se,
        "abs_ci_high": diff + z * se,
        "rel_lift": ratio - 1,
        "rel_ci_low": ratio * np.exp(-z * se_log) - 1,
        "rel_ci_high": ratio * np.exp(z * se_log) - 1,
        "se": se,
        "z": z_stat,
        "p_two_sided": 2 * stats.norm.sf(abs(z_stat)),
        "p_one_sided": stats.norm.sf(z_stat),
    }


def bootstrap_ci(df: pd.DataFrame, treatment: str, outcome: str, n_boot: int = 10_000,
                 alpha: float = 0.05, seed: int = 42) -> dict:
    """Bootstrap CI for absolute and relative lift.

    Resampling n binary values with replacement gives a count of 1s that follows
    Binomial(n, observed rate) exactly. So instead of copying 14M rows 10,000 times,
    we draw those counts directly: same result, a tiny fraction of the time.
    """
    rng = np.random.default_rng(seed)
    t = df.loc[df[treatment] == 1, outcome]
    c = df.loc[df[treatment] == 0, outcome]
    n_t, n_c = len(t), len(c)
    bt = rng.binomial(n_t, t.mean(), n_boot) / n_t
    bc = rng.binomial(n_c, c.mean(), n_boot) / n_c
    diffs, rels = bt - bc, bt / bc - 1
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {
        "abs_ci_low": np.percentile(diffs, q[0]),
        "abs_ci_high": np.percentile(diffs, q[1]),
        "rel_ci_low": np.percentile(rels, q[0]),
        "rel_ci_high": np.percentile(rels, q[1]),
        "boot_diffs": diffs,
    }


# ---------------------------------------------------------------- regression adjustment

def _ols_robust(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients with HC1 (heteroskedasticity-robust) standard errors."""
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    xe = X * resid[:, None]
    cov = xtx_inv @ (xe.T @ xe) @ xtx_inv * n / (n - k)
    # Several Criteo features are exact copies of each other's default pattern, which makes
    # X'X nearly singular. That can leave tiny negative rounding errors on the diagonal for
    # the redundant feature terms (never the treatment term), so clip them at zero.
    return beta, np.sqrt(np.clip(np.diag(cov), 0, None))


def regression_adjusted(df: pd.DataFrame, treatment: str, outcome: str, features: list[str],
                        interactions: bool = True, alpha: float = 0.05) -> dict:
    """CUPED-style adjustment: regress outcome on treatment + centred pre-treatment features.

    Features are measured before the ad, so they can't be affected by it. Adding them
    (a) removes noise they explain, shrinking the CI, and
    (b) corrects for any small imbalance between groups (Phase 1 found tiny SMDs).
    The treatment coefficient is the adjusted absolute lift.

    interactions=True is Lin's (2013) estimator: it also adds treatment x feature terms,
    letting features relate to the outcome differently in each group. It is the
    recommended form for experiments and never makes precision worse.
    """
    Xf = df[features].to_numpy(dtype=np.float64)
    Xf = Xf - Xf.mean(axis=0)
    t = df[treatment].to_numpy(dtype=np.float64)
    parts = [np.ones(len(df)), t, Xf] + ([Xf * t[:, None]] if interactions else [])
    X = np.column_stack(parts)
    y = df[outcome].to_numpy(dtype=np.float64)
    beta, se = _ols_robust(X, y)
    _, se_raw = _ols_robust(X[:, :2], y)
    z = stats.norm.ppf(1 - alpha / 2)
    return {
        "outcome": outcome,
        "abs_lift": beta[1],
        "abs_ci_low": beta[1] - z * se[1],
        "abs_ci_high": beta[1] + z * se[1],
        "se": se[1],
        "se_unadjusted": se_raw[1],
        "variance_reduction": 1 - (se[1] / se_raw[1]) ** 2,
        "p_two_sided": 2 * stats.norm.sf(abs(beta[1] / se[1])),
    }


# ---------------------------------------------------------------- power / MDE

def mde(n_t: int, n_c: int, base_rate: float, alpha: float = 0.05, power: float = 0.8) -> dict:
    """Minimum Detectable Effect: smallest true lift we'd detect 80% of the time."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    se = np.sqrt(base_rate * (1 - base_rate) * (1 / n_t + 1 / n_c))
    abs_mde = z * se
    return {"abs_mde": abs_mde, "rel_mde": abs_mde / base_rate}


def required_n(base_rate: float, rel_lift: float, treat_share: float = 0.85,
               alpha: float = 0.05, power: float = 0.8) -> int:
    """Total users needed to detect a given relative lift with this treatment share."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    delta = base_rate * rel_lift
    var = base_rate * (1 - base_rate) * (1 / treat_share + 1 / (1 - treat_share))
    return int(np.ceil(var * (z / delta) ** 2))


# ---------------------------------------------------------------- segments

def make_buckets(x: pd.Series, min_spike: float = 0.05) -> pd.Series:
    """Split a feature into 3 buckets that suit these spiky features.

    Every Criteo feature has one very common "default" value sitting at its min or max.
    Buckets: the default value, then the remaining users split in half at their median.
    Features without a spike (no value held by >= min_spike of users) get plain thirds.
    """
    mode = x.mode().iloc[0]
    if (x == mode).mean() < min_spike:
        return pd.qcut(x, 3, labels=["low", "mid", "high"]).astype("object")
    rest = x[x != mode]
    med = rest.median()
    labels = pd.Series("default", index=x.index, dtype="object")
    labels[(x != mode) & (x <= med)] = "low"
    labels[(x != mode) & (x > med)] = "high"
    return labels


def segment_lifts(df: pd.DataFrame, treatment: str, outcome: str, features: list[str],
                  alpha: float = 0.05) -> pd.DataFrame:
    """Lift inside buckets of each feature, with Benjamini-Hochberg correction.

    Testing many buckets means some will look significant by luck. BH controls the
    expected share of false discoveries among the buckets we call significant.
    """
    rows = []
    for f in features:
        for b, part in df.groupby(make_buckets(df[f])):
            r = ab_test(part, treatment, outcome, alpha)
            rows.append({"feature": f, "bucket": str(b), "n": len(part),
                         "rate_control": r["rate_control"], "rate_treatment": r["rate_treatment"],
                         "abs_lift": r["abs_lift"], "rel_lift": r["rel_lift"],
                         "p_value": r["p_two_sided"]})
    out = pd.DataFrame(rows)
    reject, p_adj, _, _ = multipletests(out["p_value"], alpha=alpha, method="fdr_bh")
    out["p_adjusted"] = p_adj
    out["significant_raw"] = out["p_value"] < alpha
    out["significant_bh"] = reject
    return out


# ---------------------------------------------------------------- causal: ITT, IV, naive

def iv_cace(df: pd.DataFrame, treatment: str, exposure: str, outcome: str,
            alpha: float = 0.05) -> dict:
    """Effect of actually seeing an ad, using treatment assignment as the instrument.

    ITT (intent-to-treat)  = effect of being *assigned* to ads
    first stage            = how much assignment raises the chance of exposure
    CACE / LATE            = ITT / first stage
                           = effect on users who see an ad *because* they were assigned
                             ("compliers"). Here exposure is impossible in control, so
                             compliers = all exposed users (effect of treatment on the treated).
    Robust standard error from the just-identified IV sandwich formula.
    """
    z_ = df[treatment].to_numpy(dtype=np.float64)
    d = df[exposure].to_numpy(dtype=np.float64)
    y = df[outcome].to_numpy(dtype=np.float64)
    zc = z_ - z_.mean()
    itt = y[z_ == 1].mean() - y[z_ == 0].mean()
    first_stage = d[z_ == 1].mean() - d[z_ == 0].mean()
    beta = (zc @ (y - y.mean())) / (zc @ (d - d.mean()))
    resid = (y - y.mean()) - beta * (d - d.mean())
    se = np.sqrt(np.sum(zc**2 * resid**2)) / abs(zc @ (d - d.mean()))
    zcrit = stats.norm.ppf(1 - alpha / 2)
    # Baseline for compliers: what exposed users would have done without the ad.
    exposed_rate = y[(z_ == 1) & (d == 1)].mean()
    complier_baseline = exposed_rate - beta
    return {
        "outcome": outcome,
        "itt": itt,
        "first_stage": first_stage,
        "cace": beta,
        "cace_ci_low": beta - zcrit * se,
        "cace_ci_high": beta + zcrit * se,
        "se": se,
        "exposed_rate": exposed_rate,
        "complier_baseline": complier_baseline,
        "cace_rel_lift": beta / complier_baseline if complier_baseline > 0 else np.nan,
    }


def naive_exposure(df: pd.DataFrame, exposure: str, outcome: str) -> dict:
    """The tempting but biased comparison: everyone who saw an ad vs everyone who didn't."""
    seen = df.loc[df[exposure] == 1, outcome].mean()
    unseen = df.loc[df[exposure] == 0, outcome].mean()
    return {"outcome": outcome, "rate_exposed": seen, "rate_unexposed": unseen,
            "naive_lift": seen - unseen, "naive_rel_lift": seen / unseen - 1}


def unexposed_vs_control(df: pd.DataFrame, treatment: str, exposure: str, outcome: str) -> dict:
    """Users assigned to ads who never saw one vs control.

    The ad can't have affected them, so any gap shows that exposure isn't random:
    the people who end up seeing ads are different people.
    """
    unexposed_t = df.loc[(df[treatment] == 1) & (df[exposure] == 0), outcome].mean()
    control = df.loc[df[treatment] == 0, outcome].mean()
    return {"outcome": outcome, "rate_unexposed_treated": unexposed_t, "rate_control": control}
