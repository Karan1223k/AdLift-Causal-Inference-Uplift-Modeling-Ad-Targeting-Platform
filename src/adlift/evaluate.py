"""Uplift evaluation: Qini, uplift curves, deciles, bootstrap confidence intervals.

Key idea: we can't see one user's uplift, so we judge a model on GROUPS.
Sort users by the model's score, then measure the *actual* uplift
(buying rate with ads - buying rate without ads) among the top-ranked users.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklift import metrics as _sk

# scikit-uplift calls a scikit-learn helper that is deprecated (harmless, but it prints a
# warning on every call). Silence just that warning, only around sklift calls.


def qini_auc_score(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*stable_cumsum.*", category=FutureWarning)
        return _sk.qini_auc_score(*args, **kwargs)


def uplift_at_k(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*stable_cumsum.*", category=FutureWarning)
        return _sk.uplift_at_k(*args, **kwargs)


def cumulative_curve(y, t, score, n_points: int = 100) -> pd.DataFrame:
    """Actual results when targeting the top X% of users by score.

    For each targeting share (1%, 2%, ... 100%):
      uplift_rate  = buying rate of ad users - buying rate of no-ad users, inside the top X%
      incremental  = uplift_rate x users targeted = extra purchases caused by ads
                     if we advertise to everyone in the top X% (the "uplift curve")
    """
    y, t, score = np.asarray(y), np.asarray(t), np.asarray(score)
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    n = len(y)
    cut = np.unique(np.ceil(np.linspace(1 / n_points, 1, n_points) * n).astype(int))
    n_t = np.cumsum(t)[cut - 1]
    n_c = cut - n_t
    y_t = np.cumsum(y * t)[cut - 1]
    y_c = np.cumsum(y * (1 - t))[cut - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where((n_t > 0) & (n_c > 0), y_t / n_t - y_c / n_c, np.nan)
    return pd.DataFrame({"frac": cut / n, "n": cut, "n_treatment": n_t, "n_control": n_c,
                         "uplift_rate": rate, "incremental": rate * cut})


def summary(y, t, score) -> dict:
    """Headline metrics for one model.

    qini      : normalised Qini coefficient (scikit-uplift). 0 = random, 1 = perfect.
    uplift@k  : actual uplift among the top k% of users.
    """
    y, t, score = np.asarray(y), np.asarray(t), np.asarray(score)
    return {
        "qini": qini_auc_score(y, score, t),
        "uplift@10%": uplift_at_k(y, score, t, strategy="overall", k=0.1),
        "uplift@30%": uplift_at_k(y, score, t, strategy="overall", k=0.3),
    }


def by_decile(y, t, score, bins: int = 10, alpha: float = 0.05) -> pd.DataFrame:
    """Actual uplift inside each 10% slice of users, best-scored slice first, with 95% CIs."""
    y, t, score = np.asarray(y), np.asarray(t), np.asarray(score)
    rank = pd.Series(score).rank(method="first", ascending=False).to_numpy()
    decile = np.ceil(rank / len(score) * bins).astype(int)
    z = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for d in range(1, bins + 1):
        m = decile == d
        yt, yc = y[m & (t == 1)], y[m & (t == 0)]
        pt, pc = yt.mean(), yc.mean()
        se = np.sqrt(pt * (1 - pt) / len(yt) + pc * (1 - pc) / len(yc))
        rows.append({"decile": d, "n": int(m.sum()), "mean_score": score[m].mean(),
                     "rate_treatment": pt, "rate_control": pc, "uplift": pt - pc,
                     "ci_low": pt - pc - z * se, "ci_high": pt - pc + z * se})
    return pd.DataFrame(rows)


def bootstrap(y, t, scores: dict[str, np.ndarray], n_boot: int = 100, seed: int = 42,
              alpha: float = 0.05) -> pd.DataFrame:
    """Bootstrap the Qini coefficient for several models on the SAME resamples.

    Using the same resampled users for every model lets us compare models fairly
    (a "paired" bootstrap): if model A beats model B in 97 of 100 resamples, that's
    strong evidence; if it's 55 of 100, it's a coin flip.
    """
    y, t = np.asarray(y), np.asarray(t)
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = {name: np.empty(n_boot) for name in scores}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        for name, s in scores.items():
            draws[name][b] = qini_auc_score(y[idx], np.asarray(s)[idx], t[idx])
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    out = pd.DataFrame({name: {"qini_ci_low": np.percentile(d, q[0]),
                               "qini_ci_high": np.percentile(d, q[1]),
                               "qini_boot_mean": d.mean()} for name, d in draws.items()}).T
    out.attrs["draws"] = draws
    return out


def paired_win_rate(boot: pd.DataFrame, a: str, b: str) -> float:
    """Share of bootstrap resamples where model a's Qini beats model b's."""
    d = boot.attrs["draws"]
    return float(np.mean(d[a] > d[b]))
