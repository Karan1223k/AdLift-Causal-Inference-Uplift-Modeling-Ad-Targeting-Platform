"""Experiment validity checks: data quality, SRM, covariate balance, exposure."""

import numpy as np
import pandas as pd
from scipy import stats


def data_quality(df: pd.DataFrame, features: list[str]) -> dict:
    """Rows, missing values and duplicate counts."""
    return {
        "rows": len(df),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(df.duplicated(subset=features).sum()),
    }


def srm_test(df: pd.DataFrame, treatment: str, expected_share: float, alpha: float = 0.05) -> dict:
    """Sample Ratio Mismatch: does the treatment/control split match what was planned?

    Chi-square goodness-of-fit on the two group counts.
    """
    n_treat = int(df[treatment].sum())
    n_control = len(df) - n_treat
    n = n_treat + n_control
    expected = [n * expected_share, n * (1 - expected_share)]
    chi2, p = stats.chisquare([n_treat, n_control], f_exp=expected)
    return {
        "n_treatment": n_treat,
        "n_control": n_control,
        "observed_share": n_treat / n,
        "expected_share": expected_share,
        "chi2": float(chi2),
        "p_value": float(p),
        "srm_detected": bool(p < alpha),
    }


def smd(df: pd.DataFrame, features: list[str], treatment: str) -> pd.DataFrame:
    """Standardised Mean Difference for each feature (treatment vs control).

    SMD = (mean_t - mean_c) / sqrt((var_t + var_c) / 2)
    |SMD| < 0.1 is the usual rule of thumb for "balanced".
    Unlike a p-value, SMD doesn't shrink as the sample grows, so it suits 14M rows.
    """
    t = df[df[treatment] == 1]
    c = df[df[treatment] == 0]
    rows = []
    for f in features:
        mt, mc = t[f].mean(), c[f].mean()
        vt, vc = t[f].var(), c[f].var()
        pooled = np.sqrt((vt + vc) / 2)
        rows.append({
            "feature": f,
            "mean_treatment": mt,
            "mean_control": mc,
            "smd": (mt - mc) / pooled if pooled > 0 else 0.0,
        })
    out = pd.DataFrame(rows)
    out["abs_smd"] = out["smd"].abs()
    out["balanced"] = out["abs_smd"] < 0.1
    return out


def exposure_check(df: pd.DataFrame, treatment: str, exposure: str) -> dict:
    """Exposure should only happen in the treatment group (one-sided noncompliance)."""
    table = pd.crosstab(df[treatment], df[exposure])
    exposed_control = int(((df[treatment] == 0) & (df[exposure] == 1)).sum())
    exposure_rate = float(df.loc[df[treatment] == 1, exposure].mean())
    return {
        "table": table,
        "exposed_in_control": exposed_control,
        "exposure_rate_in_treatment": exposure_rate,
        "passed": exposed_control == 0,
    }


def outcome_rates(df: pd.DataFrame, treatment: str, outcomes: list[str]) -> pd.DataFrame:
    """Raw outcome rates per group (a quick look, not the formal A/B test)."""
    return df.groupby(treatment)[outcomes].mean().rename(index={0: "control", 1: "treatment"})
