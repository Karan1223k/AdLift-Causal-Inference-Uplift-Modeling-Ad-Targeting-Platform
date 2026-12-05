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

## Using the model

```bash
python -m adlift.train                       # retrain, log to MLflow, promote if better
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse every training run
uvicorn api.main:app --reload                # scoring API -> http://localhost:8000/docs
python -m adlift.score users.parquet out.parquet    # score a whole file of users
python -m adlift.monitor week.parquet --retrain     # drift checks, retrain if needed
```

Example request:

```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" \
  -d '{"f0":12.6,"f1":10.06,"f2":8.21,"f3":4.68,"f4":10.28,"f5":4.12,"f6":-3.28,"f7":4.83,"f8":3.97,"f9":13.19,"f10":5.3,"f11":-0.17}'
# {"uplift": 0.0004, "show_ad": false, "model_version": "..."}
```

Endpoints: `/score` (one user), `/score/batch` (up to 10,000 users), `/health`.

**Docker** (after training, so `models/champion.*` exists):

```bash
docker build -t adlift .
docker run -p 8000:8000 adlift
```

The image only contains LightGBM and the API (no training libraries), because the S-Learner is exported as a plain LightGBM text model.

## Progress

See [PLAN.md](PLAN.md) for the full roadmap.

- [x] Phase 0 – Setup
- [x] Phase 1 – Data
- [x] Phase 2 – A/B test + causal
- [x] Phase 3 – Models
- [x] Phase 4 – Evaluate + explain
- [x] Phase 5 – Profit
- [x] Phase 6 – Production
- [x] Phase 7 – Monitoring
- [ ] Phase 8 – Ship + document
