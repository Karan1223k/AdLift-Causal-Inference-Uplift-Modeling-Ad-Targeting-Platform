# Phase 5 · Profit optimisation and targeting policy

**Question:** how many users should we advertise to, to maximise profit?
**Answer:** under the example assumptions, **the top 42% of users ranked by the uplift model**. That's **+23% profit** compared with advertising to everyone, at **58% less spend**.

Notebook: [`notebooks/05_profit.ipynb`](../notebooks/05_profit.ipynb)

## Assumptions (illustrative)

| | Value |
|---|---|
| Campaign size | 10,000,000 users |
| V: value per conversion | $50 |
| A: cost per user targeted | $0.02 |

**Profit = V × extra conversions − A × users targeted.** Extra conversions come from the **observed** treatment-vs-control uplift among targeted held-out users, never from model predictions.

## Choosing the cut-off (validation)

| Policy | Best % targeted | Profit |
|---|---|---|
| **Uplift model** | **42%** | **$459k** |
| Response model | 45% | $452k |
| Random | 99% | $378k |

![Profit curves](figures/05_profit_valid.png)

## Confirming on the test set

| Strategy | Extra conversions | Spend | Profit (95% CI) |
|---|---|---|---|
| Target nobody | 0 | $0 | $0 |
| Target everyone | 11,508 | $200k | $375k ($300k–$451k) |
| Random 42% | 5,433 | $84k | $188k ($140k–$236k) |
| Response model top 42% | 10,717 | $84k | $452k ($377k–$527k) |
| **Uplift model top 42%** | **10,918** | **$84k** | **$462k ($388k–$536k)** |

![Strategies](figures/05_strategies_test.png)

- **+$86k (+23%) vs targeting everyone, with 58% less spend.** This is statistically clear: the bottom 58% of users bring in at most ~$28k of extra conversions (upper 95% bound) but cost $116k to target.
- **Uplift vs response:** +$10k, within the uncertainty (not statistically distinguishable).
- The validation decision transferred to test ($459k → $462k).

## 20%, 40% or 60%? (test)

| Target | Extra conversions kept | Spend | Profit | ROI |
|---|---|---|---|---|
| 20% | 84% | $40k | $445k | 11.1× |
| **40%** | **94%** | **$80k** | **$462k** | 5.8× |
| 60% | 97% | $120k | $437k | 3.6× |
| 100% | 100% | $200k | $375k | 1.9× |

**40% maximises profit. 20% is the most efficient per dollar.** Beyond ~40%, more advertising reduces profit.

## Sensitivity

![Sensitivity](figures/05_sensitivity.png)

- The optimal share ranges from **5%** (V = $20, A = $0.10) to **96%** (V = $100, A = $0.005).
- It's below 100% in every scenario, and profit is positive everywhere.
- **The uplift model beats the response model in 12 of 15 scenarios** (by $2k–$17k). It loses only when ads are expensive relative to value and just the top ~5–14% should be targeted, where the response model is marginally better at the very top.

## Targeting policy

> **Advertise to the top 42% of users ranked by the uplift model.** This keeps **95% of incremental conversions** for **42% of the budget**, raising campaign profit from **$375k to $462k (+23%)**.

The ranking is robust. The cut-off should be recalculated with the company's real cost per user and value per conversion.
