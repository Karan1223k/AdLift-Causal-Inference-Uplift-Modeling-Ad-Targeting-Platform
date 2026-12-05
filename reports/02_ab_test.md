# Phase 2 · A/B test + causal inference report

**Question:** do ads increase conversions, and by how much?
**Answer:** yes. Being assigned to ads raises conversion by about **+0.1 percentage points (+50–60%)**. Actually *seeing* an ad makes a user about **2.5× more likely to buy**.

Notebook: [`notebooks/02_ab_test.ipynb`](../notebooks/02_ab_test.ipynb)

## Analysis plan (set before the results)

| Item | Decision |
|---|---|
| Primary metric | Conversion |
| Secondary metric | Visit |
| H0 / H1 | Ads don't change conversion / ads increase conversion |
| Significance level | α = 0.05 |
| Main test | Two-proportion z-test with 95% CI |
| Checks | Bootstrap CI, feature-adjusted (CUPED-style) estimate |
| Extras | MDE, segment lifts with Benjamini-Hochberg, IV / CACE |

## 1. Intent-to-treat (effect of being assigned to ads)

| | Control | Treatment | Absolute lift (95% CI) | Relative lift (95% CI) |
|---|---|---|---|---|
| **Conversion** | 0.194% | 0.309% | **+0.115 pts** (0.108 to 0.122) | **+59%** (54% to 65%) |
| **Visit** | 3.82% | 4.85% | **+1.03 pts** (1.01 to 1.06) | **+27%** (26% to 28%) |

z = 33.5 for conversion, p < 10⁻²⁰⁰. **H0 rejected.** The bootstrap CI (10,000 resamples) matches the formula CI to 6 decimal places.

## 2. Feature-adjusted estimates

| Method | Conversion lift | Visit lift |
|---|---|---|
| Unadjusted | +0.115 pts | +1.03 pts |
| Lin adjusted (treatment × features) | **+0.100 pts** | +0.77 pts |
| Simple adjusted | +0.092 pts | +0.70 pts |

![Adjusted](figures/02_adjusted.png)

The effect stays clearly positive under every method but shrinks by 13–20% after adjustment. The features predict outcomes very strongly, so even the tiny group imbalances from Phase 1 (max |SMD| 0.049) inflated the raw estimate slightly. **Best single estimate: Lin, +0.100 pts.** Honest range: +0.09 to +0.12 pts.

## 3. Power

- MDE (80% power, α = 0.05): **0.009 pts / 4.8% relative** for conversion, 1.1% relative for visit.
- The observed effect is more than 10× the MDE, so the experiment is well powered.
- Detecting a 10% relative lift at this base rate would need about 3.4M users.

## 4. Segments

Each feature was split into 3 buckets (its "default" value, then low / high for the rest), giving 34 tests with Benjamini-Hochberg correction.

- **All 34 are significant after BH**, as expected with 14M users and a real effect.
- **Lift varies more than 700×:** from +0.004 pts (`f2`/`f8` default) to **+2.7 pts** (`f11` low, `f4` high).
- The highest-lift segments are also high-baseline segments (control conversion 6–8%).
- Several feature pairs (`f0`/`f6`, `f2`/`f8`, `f4`/`f10`, `f5`/`f7`) share identical default-value users.

![Segments](figures/02_segments.png)

This heterogeneity is the business case for uplift modelling (Phase 3).

## 5. Effect of actually seeing an ad (IV)

Only 3.6% of the treatment group was exposed, so the ITT is diluted. Treatment assignment is used as an instrument for exposure.

| | Conversion | Visit |
|---|---|---|
| ITT | +0.115 pts | +1.03 pts |
| First stage (exposure rate gain) | 3.60 pts | 3.60 pts |
| **CACE** | **+3.20 pts** (3.01 to 3.38) | **+28.7 pts** (27.9 to 29.5) |
| Without ad → with ad (exposed users) | 2.18% → 5.38% (**+146%**) | 12.8% → 41.5% (+225%) |
| CACE, feature-adjusted | +2.83 pts | +21.8 pts |
| **Naive** exposed vs unexposed | +5.25 pts (41× buying) | +37.9 pts |

![IV vs naive](figures/02_iv_vs_naive.png)

**Assumptions:** random assignment (checked in Phase 1); assignment drives exposure (3.6% vs 0%); assignment affects buying only through exposure (untestable, plausible); no one is exposed because they were in control (guaranteed, 0 exposed control users). With one-sided noncompliance, CACE is the effect on all exposed users.

**Why the naive comparison is biased:** exposure isn't random. Treated users who were *never* exposed convert at 0.119%, below control's 0.194%, even though the ad couldn't have affected them. Exposed users are a more active, higher-intent group, so comparing them with everyone else confuses activity with ad impact. **The naive estimate overstates the effect by about 65%.**

## Conclusion

1. Ads cause a real and large increase in conversions and visits.
2. For users who actually see an ad, conversion roughly 2.5×.
3. The naive "saw vs didn't" comparison would badly overstate ad effectiveness.
4. The effect is highly uneven across users, so targeting should beat blanket advertising. That's the job of Phase 3.
