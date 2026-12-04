# Phase 1 · Data validation report

**Question:** can we trust this experiment?
**Answer:** yes. All three validity checks pass. One small caveat on balance is noted below.

Notebook: [`notebooks/01_data.ipynb`](../notebooks/01_data.ipynb)

## Dataset at a glance

| | Value |
|---|---|
| Users (rows) | 13,979,592 |
| Features | 12 anonymised (`f0`–`f11`) |
| Treatment share | 85.00% |
| Visit rate | 4.70% |
| Conversion rate | 0.29% (40,774 conversions) |
| Missing values | 0 |

Conversions are rare: about 3 in every 1,000 users. Uplift estimates for conversion will be noisy, so `visit` is kept as a secondary outcome.

## Data quality

- **No missing values.**
- **1,655,747 fully identical rows (11.8%).** With no user ID, identical rows can be different users who share the same feature values, so they are kept.
- **Most features pile up on a single value** (see `figures/01_distributions.png`). For example, `f1` has only 60 distinct values and most users share one of them. This is typical of anonymised ad-tech features, where most users have a "default" value.

## Check 1: Sample Ratio Mismatch, PASS

| | Count |
|---|---|
| Treatment | 11,882,655 |
| Control | 2,096,937 |
| Observed treatment share | 85.0000% |
| Chi-square p-value | 0.999 |

The split matches the planned 85/15 almost exactly. No SRM.

## Check 2: Covariate balance (SMD), PASS

All 12 features have |SMD| < 0.1 (largest: `f3` at 0.049).

![SMD](figures/01_smd.png)

**Caveat:** the differences are small in practical terms but larger than pure chance would produce at this sample size. The standard error of an SMD here is about 0.00075, so 0.049 is dozens of standard errors away from zero. A likely reason is that Criteo built the dataset by combining several separate tests. **Implication:** in Phase 2 we report both the simple difference and a regression-adjusted estimate that controls for the features.

## Check 3: Exposure only in treatment, PASS

| | Not exposed | Exposed |
|---|---|---|
| Control | 2,096,937 | **0** |
| Treatment | 11,454,443 | 428,212 |

- No control user saw an ad. The control group is clean.
- **Only 3.60% of the treatment group actually saw an ad.** This is "one-sided noncompliance", and it's why Phase 2 separates the effect of *being assigned* to ads (ITT) from the effect of *actually seeing* one (IV / CACE).

## First look at outcomes (formal tests in Phase 2)

| | Visit rate | Conversion rate |
|---|---|---|
| Control | 3.82% | 0.19% |
| Treatment | 4.85% | 0.31% |

The treatment group visits and converts more. Phase 2 tests whether this is significant and how large it is.

## Conclusion

The experiment is valid: the split is correct, the groups are comparable, and the control group was never exposed. We can move on to measuring the effect of advertising.
