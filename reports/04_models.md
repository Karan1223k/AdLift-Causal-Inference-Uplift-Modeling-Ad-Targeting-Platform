# Phase 4 · Model evaluation + explainability report

**Question:** which model best identifies the users that ads actually persuade?
**Answer:** the **S-Learner trained on visits** (`s_learner_visit`), with test Qini **0.182**. Its top 10% of users respond to ads about **7× more than average**. It ties the classic response model: in this dataset, persuadable users and likely buyers are largely the same people.

Notebook: [`notebooks/04_evaluate.ipynb`](../notebooks/04_evaluate.ipynb)

## Method

- **Metric:** normalised Qini coefficient (0 = random, 1 = perfect) plus actual uplift@10% / @30%, all measured from *observed* treatment-vs-control outcomes among top-ranked users.
- **Uncertainty:** 100-draw paired bootstrap (all models scored on the same resamples).
- **Stability:** each uplift model retrained with 5 random seeds.
- **Selection rule (fixed in advance):** highest mean validation Qini across seeds among uplift models. The test set is opened once, after selection.

## Validation results

| Model | Qini (95% CI) | Mean Qini over 5 seeds (std) | Uplift@10% | Uplift@30% |
|---|---|---|---|---|
| **s_learner_visit** | 0.179 | **0.1793** (0.0015) | 0.76 pts | 0.34 pts |
| s_learner | 0.178 (0.145–0.209) | 0.1791 (0.0015) | 0.74 pts | 0.35 pts |
| response (baseline) | 0.179 (0.147–0.208) | 0.1786 (–) | 0.83 pts | 0.34 pts |
| x_learner_visit | 0.165 | 0.1656 (0.0021) | 0.73 pts | 0.33 pts |
| x_learner | 0.156 (0.122–0.185) | 0.1598 (0.0058) | 0.77 pts | 0.32 pts |
| t_learner | 0.122 (0.094–0.152) | 0.1338 (0.0098) | 0.68 pts | 0.30 pts |
| random | 0.011 (−0.006–0.028) | – | 0.13 pts | 0.12 pts |

![Qini](figures/04_qini_valid.png)

**Head-to-head (paired bootstrap):** response vs S-Learner 54% / 46% (tie). Both beat X and T in 100% of draws, and X beats T in 100%. Visit-trained S-Learner vs response: 47% (tie).

![Win rates](figures/04_win_rates.png)

**Stability:** the S-Learner is very stable across seeds (std 0.0015). The T-Learner is the least stable (std 0.0098).

![Seeds](figures/04_seed_stability.png)

**Learning from visits:** visits are 16× more common than purchases (~48k vs 2.4k no-ad events in training). Training on visit uplift improved the X-Learner (0.160 → 0.166) and cut its seed variance by two-thirds, and it matched the best S-Learner.

## Test results (opened once)

| Model | Test Qini (95% CI) | Validation Qini | Uplift@10% | Uplift@30% |
|---|---|---|---|---|
| **s_learner_visit** | **0.182** (0.154–0.205) | 0.179 | 0.82 pts | 0.35 pts |
| response | 0.182 (0.146–0.211) | 0.179 | 0.83 pts | 0.34 pts |
| random | 0.012 | – | 0.08 pts | 0.14 pts |

The winner beats the response model in 58% of test bootstrap draws, a statistical tie. Test performance matches validation, so there's no sign of overfitting.

![Test](figures/04_test_results.png)

**Uplift by decile (test):** 0.82 pts (CI 0.68–0.95) in the top 10%, 0.08 in the second, 0.04 in the third, and ≈0 from the fourth onward. **Ads make a measurable difference for only ~20–30% of users.**

## Explainability (SHAP)

A LightGBM surrogate reproduces the winner's uplift scores with **R² = 0.992**. TreeSHAP on 20k validation users:

- **6 features drive almost all predicted uplift:** `f8`, `f3`, `f6`, `f9`, `f2`, `f0`. The other six contribute almost nothing.
- **Direction:** low `f8`, `f3`, `f6`, `f0` and high `f9` → higher uplift. High `f2` and `f4` → lower uplift.
- **For the top-10% uplift users** features matter 4–7× more, and `f3` becomes the most important.
- These directions largely agree with the Phase 2 segment analysis.

![SHAP](figures/04_shap_summary.png)

**Limitation:** features are anonymised. We describe *which* features matter and in *which direction*, but not what they represent.

## Conclusion

1. **Champion: `s_learner_visit`.** Joint-best Qini, the most stable, learns from a richer signal, and generalises to test.
2. **It ties the response model.** On Criteo, the users ads persuade are mostly users already likely to buy. That's an honest, data-specific finding. The uplift model remains preferable because it estimates the *effect* of the ad directly, and it never ranks "sure things" above persuadables by design.
3. **Clear model tiers:** S-Learner ≈ response > X-Learner > T-Learner >> random.
