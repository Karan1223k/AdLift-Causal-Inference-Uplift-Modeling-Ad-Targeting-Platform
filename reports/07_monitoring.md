# Phase 7 · Monitoring

**Question:** if the model quietly stops working, will we notice?
**Answer:** yes. In a 10-week replay with four problems injected on purpose, **every broken week was caught with the right action, and no normal week raised an alarm.** One problem was invisible in the data and **only the permanent 5% holdout caught it**.

Notebook: [`notebooks/07_monitoring.ipynb`](../notebooks/07_monitoring.ipynb) · Code: [`src/adlift/monitor.py`](../src/adlift/monitor.py)

## Three weekly checks

| Check | Measure | Alarm levels |
|---|---|---|
| **Inputs:** do users look like the training users? | PSI and KS per feature, share of values never seen in training | PSI ≥ 0.10 watch, ≥ 0.25 act. >1% unseen values = data error |
| **Scores:** does the model's output look normal? | PSI of uplift scores, share of users targeted | PSI as above. Share more than ±5 pts from 42% = watch |
| **Performance:** does the ad still work on targeted users? | Visit uplift among targeted users vs a **permanent 5% random holdout** (never shown ads) | Significant drop below the normal 2.23 pts (p < 0.01) |

**Actions:** `fix data` (broken feed: don't retrain on it) → `retrain` (real change) → `watch` → `ok`.

## The replay

The unseen test users were split into 10 weeks of ~250k users, with the control group reduced to exactly 5% of users.

| Week | Injected problem | Biggest feature PSI | Score PSI | Targeted | Targeted uplift | Action |
|---|---|---|---|---|---|---|
| 1–3 | none | ≤ 0.0001 | ≤ 0.0001 | 42% | 2.1–2.9 pts | ok |
| 4 | `f8` arrives as 0 (pipeline bug) | 9.14 (`f8`, 100% unseen) | 1.62 | **78%** | 1.43 | **fix data** |
| 5 | none | 0.0001 | 0.0000 | 42% | 1.61 | ok |
| 6 | 2× more high-`f9` users | 0.096 (`f9`) | 0.048 | **51%** | 2.31 | **watch** |
| 7 | 5× more high-`f9` users | 0.57 (`f9`) | 0.30 | **66%** | 2.97 | **retrain** |
| 8 | none | 0.0001 | 0.0000 | 42% | 2.30 | ok |
| 9 | ads persuade different people (concept drift) | 0.0001 | 0.0001 | 42% | **0.84** (p = 3e-7) | **retrain** |
| 10 | none | 0.0000 | 0.0000 | 42% | 1.66 | ok |

![Monitoring](figures/07_monitoring.png)

- **Week 4:** the bug made the model want to target 78% of users, nearly **doubling the ad budget**. Flagged as a data error, not a retrain.
- **Weeks 6 → 7:** the alarm escalated as the population shift grew. Week 6's features barely moved, but the targeting share (51%) flagged a budget change.
- **Week 9:** inputs, scores and targeting share were all perfectly normal. **Only the holdout showed** that targeted users now respond no better than average.

## Holdout size

Smallest weekly drop in targeted uplift detectable with 80% power at the 1% alarm level (~250k users/week):

| Holdout | Detectable drop | % of normal uplift | Cost per 10M-user campaign |
|---|---|---|---|
| 1% | 2.77 pts | 124% | $5k |
| 2% | 1.97 pts | 88% | $9k |
| **5%** | **1.27 pts** | **57%** | **$23k** |
| 10% | 0.93 pts | 42% | $46k |

**5%** detects a model that has stopped working within one week, at a cost of ~5% of profit. Smaller declines can be caught by pooling several weeks.

## Retraining trigger

```bash
python -m adlift.monitor this_week.parquet --retrain
```

`retrain` runs Phase 6's `train.py`, which promotes the new model only if it beats the champion, so an automatic retrain can't make things worse.

## Limitations

- Problems were simulated. Real drift is usually slower and messier.
- Performance needs outcomes, so it lags by days (visits) or weeks (purchases).
- Visits are monitored instead of purchases, which are too rare to detect a change within a week.
- Evidently was planned but doesn't support pandas 3, so PSI and KS are implemented directly (they're the same standard tests).
