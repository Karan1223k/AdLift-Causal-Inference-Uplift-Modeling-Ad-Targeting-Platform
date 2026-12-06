# Model card: AdLift uplift model

Think of this as the label on the box. What the model does, how well, and where it can let you down.

---

## In one sentence

For each user, the model estimates **how much an ad would raise their chance of visiting**, so a campaign can show ads only to the people it actually persuades.

---

## The basics

| | |
|---|---|
| **Type** | S-Learner (one LightGBM model, with "saw the ad?" as an input) |
| **Learns from** | Visits. They're 16× more common than purchases, which gives a steadier signal. |
| **Judged on** | Purchases (conversions), because that's what makes money |
| **Inputs** | 12 anonymised numbers, `f0` to `f11` |
| **Output** | An uplift score, plus a yes/no "show the ad" decision |
| **Decision rule** | Show the ad to the top 42% of users by score (from the profit analysis) |
| **Version** | Tracked in MLflow. Every API response includes it. |

---

## What it's for

✅ **Good for:**
- Ranking users by how much an ad changes their behaviour
- Deciding *how many* users a campaign should target
- Spotting where ad money is being wasted

❌ **Not for:**
- Predicting whether someone will buy. That's a different question, and a different model.
- Anything involving individual people's real identities. The features are anonymised.
- Commercial use. The data licence (CC BY-NC-SA 4.0) doesn't allow it.

---

## How well does it work?

All of these numbers come from the **test set**: 2.8 million users the model never saw while being built. I opened it once, at the very end.

| Measure | Result |
|---|---|
| **Qini score** (0 = random, 1 = perfect) | **0.182** (95% CI 0.154 to 0.205) |
| Same measure on validation | 0.179, so there's no sign of overfitting |
| **Uplift in the top 10%** | **0.82 pts**, about 7× the average user |
| Uplift in deciles 4–10 | Roughly zero |
| Random targeting, for comparison | Qini 0.012 |

What that means in practice: **ads make a real difference for about 20–30% of users.** For the rest, they barely move anything.

### The honest bit

A plain "who will buy?" model scores the **same** here (Qini 0.182). They're statistically tied.

So why use this one? It estimates the *effect of the ad*, which is what profit depends on. And in the profit analysis it came out ahead in 12 of 15 cost scenarios. On another dataset, where likely buyers and persuadable people differ more, the gap would probably be bigger.

### Stability

- Retrained with 5 different random seeds, the Qini barely moved (**standard deviation 0.0015**).
- Retraining on the full 8.4M training users takes about **25 seconds**, and it reproduces the same score (0.1793).

---

## What drives the predictions

SHAP analysis (Phase 4) shows that **six features do almost all the work: `f8`, `f3`, `f6`, `f9`, `f2` and `f0`**.

Lower `f8`, `f3`, `f6` and `f0`, and higher `f9`, tend to mean a higher uplift.

But here's the catch: nobody outside Criteo knows what those features *are*. So we know *which* knobs matter, just not what they're attached to.

---

## Fairness and risks

This is the part I'm least able to check, and I'd rather say so.

- **I can't test for bias.** There's no age, gender, location or anything similar in the data, so I can't measure whether some groups get excluded from ads more than others.
- **Proxies might exist anyway.** An anonymised feature could quietly stand in for something sensitive. Before any real use, someone with access to what the features mean should check this.
- **"Not shown an ad" is usually low-stakes,** but in areas like jobs, housing or credit, leaving people out of ads can be a real harm. This model shouldn't be used there without a proper review.

---

## Keeping it healthy

The model *will* get stale. That's normal. So:

- **Every week**, monitoring checks for drifting inputs, odd scores, and falling performance.
- **A permanent 5% holdout** (users who never get ads) keeps measuring whether the ads still work on the people the model picks. In testing, this caught a problem that every other check missed.
- **Retraining** goes through a champion/challenger gate. A new model only goes live if it beats the current one.

Details: [07_monitoring.md](07_monitoring.md)

---

## Known limitations

- **Built on one experiment, from one point in time.**
- **The money figures are assumptions** ($50 per purchase, $0.02 per targeted user). Rerun the profit analysis with real numbers before choosing a cut-off.
- **Monitoring uses visits,** because purchases are too rare to show a change within a week.
- **Performance checks lag:** you have to wait for outcomes to arrive.
