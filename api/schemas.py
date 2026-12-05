"""What the API accepts and returns. Pydantic rejects bad input before it reaches the model:
a missing feature, text instead of a number, an extra unknown field, or NaN/infinity."""

from pydantic import BaseModel, ConfigDict, Field


class User(BaseModel):
    """One user's 12 (anonymised) Criteo features."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, json_schema_extra={
        "example": {"f0": 12.6, "f1": 10.06, "f2": 8.21, "f3": 4.68, "f4": 10.28, "f5": 4.12,
                    "f6": -3.28, "f7": 4.83, "f8": 3.97, "f9": 13.19, "f10": 5.3, "f11": -0.17}})

    f0: float
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float
    f7: float
    f8: float
    f9: float
    f10: float
    f11: float


class Decision(BaseModel):
    uplift: float = Field(description="How much the ad raises this user's chance to visit.")
    show_ad: bool = Field(description="True if the user is in the top share worth advertising to.")


class ScoreResponse(Decision):
    model_version: str


class BatchRequest(BaseModel):
    users: list[User] = Field(min_length=1)


class BatchResponse(BaseModel):
    model_version: str
    decisions: list[Decision]


class Health(BaseModel):
    status: str
    model_version: str | None = None
    model: str | None = None
    trained_at: str | None = None
    threshold: float | None = None
