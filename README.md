# AdLift

**Causal inference, uplift modelling and ad targeting on a 14M-user advertising experiment.**

Most marketing models ask *"who will buy?"*. AdLift asks *"who will buy **because** of the ad?"*, then targets only those users so ad money isn't spent on people who would have bought anyway.

## What it does

1. **Checks the experiment** – confirms the ad / no-ad split was fair.
2. **Measures the effect** – do ads increase conversions at all? (A/B test, confidence intervals, instrumental variables)
3. **Scores users** – uplift models (S-, T-, X-Learner with LightGBM) estimate how much an ad changes each user's chance of buying.
4. **Picks the audience** – finds the targeting level that maximises profit.
5. **Serves the model** – FastAPI scoring service, Docker, CI/CD and drift monitoring.

## Dataset

[Criteo Uplift Prediction Dataset v2.1](https://huggingface.co/datasets/criteo/criteo-uplift): ~14M users from a randomised ad experiment, 12 anonymised features, treatment / exposure / visit / conversion labels. Licence: CC BY-NC-SA 4.0 (non-commercial).

> Diemert, Betlei, Renaudin, Amini. *A Large Scale Benchmark for Uplift Modeling.* AdKDD 2018.

## Project structure

```
config.yaml        all settings
data/              raw + processed data (not in git)
notebooks/         analysis, one notebook per phase
src/adlift/        reusable code
api/               scoring service
tests/             tests
reports/           findings and charts
```

## Setup

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
```

On macOS, LightGBM also needs OpenMP: `brew install libomp`.

## Progress

See [PLAN.md](PLAN.md) for the full roadmap.

- [x] Phase 0 – Setup
- [x] Phase 1 – Data
- [x] Phase 2 – A/B test + causal
- [x] Phase 3 – Models
- [ ] Phase 4 – Evaluate + explain
- [ ] Phase 5 – Profit
- [ ] Phase 6 – Production
- [ ] Phase 7 – Monitoring
- [ ] Phase 8 – Ship + document
