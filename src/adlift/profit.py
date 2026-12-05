"""Turn uplift rankings into a profit-maximising targeting policy.

    Profit = (V x extra conversions) - (A x users targeted)

V = value of one conversion, A = cost of advertising to one user.
Extra conversions come from the ACTUAL measured uplift on held-out data,
never from the model's own predictions, which can be miscalibrated.
"""

import numpy as np
import pandas as pd

from adlift.evaluate import cumulative_curve


def profit_curve(y, t, score, value: float, cost: float, population: int,
                 n_points: int = 100) -> pd.DataFrame:
    """Profit for targeting the top 1%, 2%, ... 100% of a campaign of `population` users.

    The measured uplift inside the top X% (from held-out data) is scaled to the campaign size.
    """
    c = cumulative_curve(y, t, score, n_points)
    out = pd.DataFrame({"frac": c["frac"], "uplift_rate": c["uplift_rate"]})
    out["targeted"] = out["frac"] * population
    out["extra_conversions"] = out["uplift_rate"] * out["targeted"]
    out["revenue"] = value * out["extra_conversions"]
    out["spend"] = cost * out["targeted"]
    out["profit"] = out["revenue"] - out["spend"]
    out["roi"] = out["profit"] / out["spend"]
    total = out["extra_conversions"].iloc[-1]
    out["share_of_all_extra_conversions"] = out["extra_conversions"] / total
    return out


def best(curve: pd.DataFrame) -> pd.Series:
    """The targeting share with the highest profit (compared against targeting nobody)."""
    row = curve.loc[curve["profit"].idxmax()]
    return row if row["profit"] > 0 else pd.Series({"frac": 0.0, "profit": 0.0})


def profit_at(curve: pd.DataFrame, frac: float) -> pd.Series:
    """Row of the curve closest to a given targeting share."""
    return curve.iloc[(curve["frac"] - frac).abs().argmin()]


def sensitivity(y, t, score, values: list[float], costs: list[float], population: int) -> pd.DataFrame:
    """Best targeting share and profit for every (value, cost) combination."""
    rows = []
    for v in values:
        for a in costs:
            b = best(profit_curve(y, t, score, v, a, population))
            rows.append({"value_per_conversion": v, "cost_per_user": a,
                         "best_frac": b["frac"], "best_profit": b["profit"]})
    return pd.DataFrame(rows)


def policy_statement(curve: pd.DataFrame, frac: float) -> str:
    """'Targeting the top X% retains Y% of incremental conversions using Z% of the budget.'"""
    r = profit_at(curve, frac)
    return (f"Targeting the top {r['frac']:.0%} of users retains "
            f"{r['share_of_all_extra_conversions']:.0%} of incremental conversions "
            f"while using {r['frac']:.0%} of the advertising budget.")


def break_even_cost(curve: pd.DataFrame, value: float) -> float:
    """Highest cost per user at which advertising to everyone still breaks even."""
    return float(value * curve["uplift_rate"].iloc[-1]) if not np.isnan(curve["uplift_rate"].iloc[-1]) else 0.0
