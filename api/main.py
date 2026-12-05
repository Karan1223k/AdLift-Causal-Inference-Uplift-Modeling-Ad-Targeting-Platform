"""The scoring API: send a user's features, get back "show the ad?".

Run locally:   uvicorn api.main:app --reload
Try it:        http://localhost:8000/docs
"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Response

from adlift.data import load_config
from adlift.score import Scorer
from api.schemas import BatchRequest, BatchResponse, Decision, Health, ScoreResponse, User

MAX_BATCH = load_config()["serve"]["max_batch"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the champion once at startup, not on every request.
    try:
        app.state.scorer = Scorer.load()
    except FileNotFoundError:
        app.state.scorer = None  # /health will report it; scoring returns 503
    yield


app = FastAPI(title="AdLift scoring API", version="1.0",
              description="Uplift-based ad targeting: who should we show the ad to?",
              lifespan=lifespan)


def scorer() -> Scorer:
    if app.state.scorer is None:
        raise HTTPException(503, "No champion model loaded. Run `python -m adlift.train` first.")
    return app.state.scorer


def decide(users: list[User]) -> list[Decision]:
    s = scorer()
    X = pd.DataFrame([u.model_dump() for u in users])[s.features]
    uplift = s.uplift(X)
    return [Decision(uplift=u, show_ad=d) for u, d in zip(uplift, s.decide(uplift))]


@app.get("/health", response_model=Health)
def health(response: Response):
    s = app.state.scorer
    if s is None:
        response.status_code = 503
        return Health(status="no model")
    return Health(status="ok", model_version=s.version, model=s.info["model"],
                  trained_at=s.info["trained_at"], threshold=s.threshold)


@app.post("/score", response_model=ScoreResponse)
def score(user: User):
    d = decide([user])[0]
    return ScoreResponse(**d.model_dump(), model_version=scorer().version)


@app.post("/score/batch", response_model=BatchResponse)
def score_batch(req: BatchRequest):
    if len(req.users) > MAX_BATCH:
        raise HTTPException(413, f"At most {MAX_BATCH} users per request.")
    return BatchResponse(model_version=scorer().version, decisions=decide(req.users))
