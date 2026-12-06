# AdLift build plan

| Phase | Name | Question it answers |
|---|---|---|
| 0 | Setup | Does everything install? |
| 1 | Data | Is the experiment fair? |
| 2 | A/B test + causal | Do ads work at all? |
| 3 | Models | Who do ads work on? |
| 4 | Evaluate + explain | Which model is best, and why? |
| 5 | Profit | Whom should we target? |
| 6 | Production | Can others use it? |
| 7 | Monitoring | Will we know when it breaks? |
| 8 | Ship + document | Can anyone understand and run it? |

**Notebooks** are for exploring and showing results. **`src/adlift/`** holds the clean code they call.

---

## Phase 0 – Setup
**Goal:** a clean workspace where everything installs.
- Folder structure, Python 3.11 environment, `requirements.txt`, `README.md`, git

**Done when:** all libraries import without errors.

## Phase 1 – Data
**Goal:** understand the data and confirm the experiment is fair.
- Download Criteo (~14M rows) and make a small sample for quick testing
- Explore columns, missing values, duplicates, distributions
- SRM test: is the split really 85/15?
- SMD: do the ad and no-ad groups look alike?
- Check that only the ad group saw ads

**Files:** `data.py`, `checks.py`, `01_data.ipynb`, `reports/01_data.md`
**Done when:** you can explain whether the experiment is valid and why.

## Phase 2 – A/B test + causal
**Goal:** find out whether ads increase buying at all.
- Buying rate per group, absolute and relative lift
- Confidence intervals (formula + bootstrap) and significance test
- Regression adjustment (CUPED-style)
- Minimum detectable effect (MDE)
- Lift per segment with Benjamini-Hochberg correction
- IV / CACE: the effect of actually *seeing* the ad, and why the naive comparison is biased

**Files:** `stats.py`, `02_ab_test.ipynb`, `reports/02_ab_test.md`
**Done when:** you can say "ads increase buying by X%, and here's the proof."

## Phase 3 – Models
**Goal:** give every user an uplift score.
- Train / validation / test split, stratified by treatment and outcome (test set stays locked)
- Baselines: random targeting, logistic regression "will they buy?" model
- Uplift models: S-, T-, X-Learner with LightGBM

**Files:** `split.py`, `models.py`, `03_models.ipynb`
**Done when:** every model produces uplift scores on validation data.

## Phase 4 – Evaluate + explain
**Goal:** pick the best model and understand it.
- Qini curves, AUUC, uplift by decile
- Stability across random seeds
- Final test-set evaluation, once, for the winner only
- SHAP on predicted uplift

**Files:** `evaluate.py`, `explain.py`, `04_evaluate.ipynb`, `reports/04_models.md`
**Done when:** you can point at a chart and say "this model wins."

## Phase 5 – Profit
**Goal:** turn scores into a business decision.
- Assumed cost per ad and value per conversion
- Profit for targeting the top 10%, 20%, ... 100% (using *observed* uplift on held-out data)
- Sensitivity analysis on cost and value
- Targeting rule: "Target the top X% to get Y% of incremental conversions for Z% of the budget"

**Files:** `profit.py`, `05_profit.ipynb`, `reports/05_profit.md`
**Done when:** you have a clear recommendation backed by numbers.

## Phase 6 – Production
**Goal:** turn the work into a running service.
- `train.py` driven by `config.yaml`
- MLflow tracking, champion / challenger models
- FastAPI: `/score`, `/score/batch`, `/health`, with the model version in every response
- Batch scoring job, tests, multi-stage Docker image

**Files:** `train.py`, `api/main.py`, `api/schemas.py`, `tests/`, `Dockerfile`
**Done when:** you send a user to the API and get an uplift score back.

## Phase 7 – Monitoring
**Goal:** notice automatically when the model stops working.
- Replay held-out data in batches
- Inject artificial drift, detect it (PSI / KS, Evidently), raise alerts
- Retraining trigger
- Permanent 5% random holdout design

**Files:** `monitor.py`, `reports/07_monitoring.md`
**Done when:** fake drift gets caught automatically.

## Phase 8 – Ship + document
**Goal:** a finished, portfolio-ready project.
- GitHub Actions: Ruff, Pytest, smoke training, Docker build
- Live dashboard on Streamlit Cloud (Qini + profit curves)
- API not hosted (free Docker hosting has dried up). CI builds and tests the container on every push instead.
- Model card, stakeholder memo, architecture diagram, API docs

**Files:** `.github/workflows/ci.yml`, `reports/model_card.md`, `reports/memo.md`
**Done when:** a stranger can open the repo, understand it and run it.
