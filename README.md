# AdLift

![CI](https://github.com/Karan1223k/AdLift-Causal-Inference-Uplift-Modeling-Ad-Targeting-Platform/actions/workflows/ci.yml/badge.svg)

**Who should we show the ad to?**

Most ad models ask *"who's likely to buy?"* That sounds right, but it's the wrong question. Plenty of those people were going to buy anyway, so the ad money spent on them is wasted.

AdLift asks a slightly different question:

> **Who will buy *because* they saw the ad?**

Then it spends the budget only on those people.

**[Open the live dashboard →](https://adlift-uplift.streamlit.app)** (if it's asleep, click the button and give it about 30 seconds)

---

## The short version

I took a real advertising experiment from Criteo (**14 million users**, randomly split into "gets ads" and "no ads"), and worked through it step by step:

1. **Can we trust the experiment?** Yes. The split was fair.
2. **Do ads work at all?** Yes. Conversions went from **0.194% to 0.309%**, about **+59%**.
3. **Who do they work on?** A model found that the top 10% of users respond **about 7× more** than average. For most people, an ad changes almost nothing.
4. **How many people should we target?** The **top 42%**. Profit goes from **$375k to $462k (+23%)**, and the ad spend drops by **58%**.
5. **Can a business use it?** There's a scoring API, a retraining script, Docker, and monitoring that catches the model going wrong.

That's it, really. The rest of this page is the detail.

---

## Results, phase by phase

Each phase has a notebook (with the reasoning in plain English) and a short report.

| Phase | What I found | Report |
|---|---|---|
| **1 · Data** | 13,979,592 users, 85/15 split held almost exactly (p = 0.999). No missing values. Groups were balanced. | [01_data](reports/01_data.md) |
| **2 · A/B test** | Ads raise conversion by **+0.115 pts** (+59%), or **+0.100 pts** after adjusting for features. Only 3.6% of the "ads" group actually saw one. For those who did, buying jumped from 2.2% to 5.4%. | [02_ab_test](reports/02_ab_test.md) |
| **3–4 · Models** | Tried S-, T- and X-Learners. **The winner (an S-Learner trained on visits) scored a Qini of 0.182 on the locked test set.** Honestly, it ties a plain "who will buy?" model on this data. More on that below. | [04_models](reports/04_models.md) |
| **5 · Profit** | Target the **top 42%** and you keep about **95% of the extra purchases** for **42% of the budget**. That's +23% profit compared to targeting everyone. | [05_profit](reports/05_profit.md) |
| **6 · Production** | One-command retraining, MLflow tracking, champion/challenger, a FastAPI service, batch scoring, Docker. | (this page) |
| **7 · Monitoring** | Ran 10 fake "weeks" and broke 4 of them on purpose. **All 4 were caught, with no false alarms.** One of them only showed up through a 5% holdout group. | [07_monitoring](reports/07_monitoring.md) |

### About that tie

I expected the uplift model to clearly beat the "who will buy?" model. It didn't. On this dataset, they're statistically level (Qini 0.182 vs 0.182).

The reason, as far as I can tell, is that here the people ads persuade and the people likely to buy are *mostly the same people*.

I kept the uplift model anyway, for two reasons:

- It measures the thing profit actually depends on: **the effect of the ad**.
- It won 12 of 15 cost scenarios in the profit analysis. Not by much, but consistently.

Still, I'd rather say it plainly than oversell it.

---

## How it fits together

```mermaid
flowchart LR
    A[Criteo data<br/>14M users] --> B[Checks + A/B test<br/>Phases 1-2]
    B --> C[Uplift models<br/>Phases 3-4]
    C --> D[Profit rule<br/>top 42%<br/>Phase 5]
    D --> E[train.py<br/>+ MLflow]
    E -->|better than<br/>champion?| F[(Champion<br/>model)]
    F --> G[FastAPI<br/>in Docker]
    G -->|show ad?| H[Ad server]
    H -.->|a week of users| I[Monitoring<br/>PSI + 5% holdout]
    I -.->|drift found| E
```

In words:

- The **notebooks** (Phases 1–5) are where the thinking happened.
- **`train.py`** turns the winning recipe into one command. It only replaces the live model if the new one is better.
- The **API** answers "show this person the ad?" in milliseconds.
- **Monitoring** checks each week of traffic. If things drift, it triggers a retrain, which loops back round.

---

## Try it

### 1. Set up

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
```

On a Mac, LightGBM also needs `brew install libomp`.

### 2. Get the data

```bash
python -m adlift.data     # downloads ~300 MB from Hugging Face
python -m adlift.split    # train / validation / test
```

Just want to see it run? Use fake data instead. It has the same columns, isn't real, and takes seconds:

```bash
python -m adlift.data --fake 200000
```

### 3. Train, serve, monitor

```bash
python -m adlift.train                              # train + promote if better
uvicorn api.main:app --reload                       # API on http://localhost:8000
python -m adlift.score users.parquet out.parquet    # score a whole file
python -m adlift.monitor week.parquet --retrain     # weekly health check
mlflow ui --backend-store-uri sqlite:///mlflow.db   # see every training run
```

### 4. Open the dashboard

It's online at **[adlift-uplift.streamlit.app](https://adlift-uplift.streamlit.app)**. Or run it yourself:

```bash
streamlit run dashboard/app.py    # opens http://localhost:8501
```

Five tabs: the headline numbers, the A/B test, who to target, a **profit simulator** (put in your own costs and see how many people to target), and model health.

It only reads a few small CSV files in `dashboard/data/` (about 40 KB), so it works without the big dataset. To rebuild them from fresh results, run `python dashboard/export.py`.

### 5. Or use Docker

```bash
docker build -t adlift .
docker run -p 8000:8000 adlift
```

The image is small on purpose. It only has LightGBM and the API, with no training libraries, because the model is exported as a plain LightGBM text file.

---

## The API

The API isn't hosted online. Free Docker hosting has mostly dried up, and paying to keep a demo running didn't seem worth it.

It's still tested for real, though. On every push, CI builds the Docker image, starts it, and sends it actual requests (see below).

To try it yourself, run it locally (step 3 or 5 above). Then open **http://localhost:8000/docs** for a page where you can try every endpoint in the browser.

| Endpoint | What it does |
|---|---|
| `POST /score` | One user in, one decision out |
| `POST /score/batch` | Up to 10,000 users at once |
| `GET /health` | Is it running? Which model version? |

**Example:**

```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" \
  -d '{"f0":12.6,"f1":10.06,"f2":8.21,"f3":4.68,"f4":10.28,"f5":4.12,"f6":-3.28,"f7":4.83,"f8":3.97,"f9":13.19,"f10":5.3,"f11":-0.17}'
```

```json
{"uplift": 0.0005, "show_ad": false, "model_version": "f59c2da0..."}
```

- **`uplift`:** how much the ad raises this person's chance of visiting.
- **`show_ad`:** whether they're in the top 42%.

Bad input (a missing feature, text instead of a number) gets a clear `422` error instead of a silly answer.

---

## What's checked automatically

Every push to GitHub runs:

1. **Ruff:** is the code tidy?
2. **Pytest:** 60 tests, from statistics to the API.
3. **A smoke training run** on fake data.
4. **A Docker build,** then a real request to the running container.

If any of that breaks, the badge at the top turns red.

---

## Project layout

```
config.yaml        every setting in one place
notebooks/         the analysis, one per phase, explained in plain English
src/adlift/        the reusable code (data, stats, models, profit, train, score, monitor)
api/               the scoring service
dashboard/         Streamlit dashboard + the small CSVs it reads
tests/             60 tests
reports/           short write-ups and charts, plus the model card and memo
Dockerfile         the production image
```

Two more documents worth reading:

- **[Model card](reports/model_card.md):** what the model is, what it's good for, and where it falls short.
- **[Memo](reports/memo.md):** the one-page version for a manager.

---

## Honest limitations

- **The features are anonymised.** I can say "low `f3` users respond more," but not *who* those people are.
- **Money figures are assumptions.** I assumed $50 per purchase and $0.02 per targeted user. The ranking holds across 15 different scenarios, but the exact 42% cut-off should be recalculated with real costs.
- **One dataset, one moment in time.** Monitoring exists precisely because this won't stay true forever.
- **The data is for research only.** The Criteo licence is CC BY-NC-SA 4.0, so this project isn't for commercial use.

---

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
- [x] Phase 8 – Ship + document

## Data

[Criteo Uplift Prediction Dataset v2.1](https://huggingface.co/datasets/criteo/criteo-uplift): about 14M users from a randomised ad experiment, with 12 anonymised features.

> Diemert, Betlei, Renaudin, Amini. *A Large Scale Benchmark for Uplift Modeling.* AdKDD 2018.
