"""Mine injury risk API.

Run locally:
    uvicorn app:app --port 8000
Interactive docs: http://localhost:8000/docs
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import features as F
from explain import explain
from predict import load_model

MODEL_PATH = Path(__file__).parent / "model" / "model.joblib"

# Example payload: features of a real mine in 2026 Q3, from predict.mine_features(401808)
EXAMPLE = {
    "inj_lag1": 0, "inj_lag2": 0, "inj_lag3": 1, "inj_lag4": 3, "inj_lag5": 1, "inj_lag6": 0, "inj_lag7": 0,
    "n_injuries": 0, "inj_last4": 1, "inj_last8": 5, "serious_last4": 1, "qtrs_since_injury": 3,
    "log_hours": 10.9742, "log_employees": 4.3175, "log_production": 0.0, "hours_last4": 155223,
    "hours_change": 0.6389, "inj_rate_last4": 1.2885, "n_subunits": 2, "qtrs_reported": 106, "quarter_of_year": 3,
    "coal_metal": "M", "mine_type": "Surface", "state": "CA",
}


class MineFeatures(BaseModel):
    """Features of one mine in quarter t, computed as in features.py."""
    inj_lag1: float = Field(ge=0, description="Injuries 1 quarter before t")
    inj_lag2: float = Field(ge=0, description="Injuries 2 quarters before t")
    inj_lag3: float = Field(ge=0, description="Injuries 3 quarters before t")
    inj_lag4: float = Field(ge=0, description="Injuries 4 quarters before t")
    inj_lag5: float = Field(ge=0, description="Injuries 5 quarters before t")
    inj_lag6: float = Field(ge=0, description="Injuries 6 quarters before t")
    inj_lag7: float = Field(ge=0, description="Injuries 7 quarters before t")
    n_injuries: float = Field(ge=0, description="Injuries in quarter t")
    inj_last4: float = Field(ge=0, description="Total injuries in quarters t to t-3")
    inj_last8: float = Field(ge=0, description="Total injuries in quarters t to t-7")
    serious_last4: float = Field(ge=0, description="Serious injuries (codes 01-04) in quarters t to t-3")
    qtrs_since_injury: float = Field(ge=0, description="Quarters since the last injury (99 = none on record)")
    log_hours: float = Field(ge=0, description="log(1 + hours worked in quarter t)")
    log_employees: float = Field(ge=0, description="log(1 + average number of employees)")
    log_production: float = Field(ge=0, description="log(1 + coal production; 0 for non-coal mines)")
    hours_last4: float = Field(ge=0, description="Total hours worked in quarters t to t-3")
    hours_change: float = Field(description="log hours in t minus log hours in t-1")
    inj_rate_last4: float = Field(ge=0, description="Injuries per 200,000 hours worked, last 4 quarters")
    n_subunits: float = Field(ge=0, description="Number of reporting subunits (types of activity)")
    qtrs_reported: float = Field(ge=0, description="How many quarters the mine has reported")
    quarter_of_year: int = Field(ge=1, le=4, description="Quarter of the year (1-4)")
    coal_metal: str = Field(min_length=1, description="C = coal, M = metal/nonmetal")
    mine_type: str = Field(min_length=1, description="Mine type, for example Surface or Underground")
    state: str = Field(min_length=1, description="US state, two-letter code as in the MSHA data (for example CA, WV)")

    model_config = {"json_schema_extra": {"examples": [EXAMPLE]}}


assert list(MineFeatures.model_fields) == F.FEATURES, "API fields differ from the feature list in features.py"

state = {}


@asynccontextmanager
async def lifespan(_):
    state["bundle"] = load_model(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="Mine Injury Risk",
              description="Estimates the chance that a mine has at least one injury incident in the "
                          "next quarter, based on public MSHA data. For active mines only.",
              version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    b = state["bundle"]
    return {"status": "ok", "n_features": len(b["features"]),
            "last_training_quarter": b["data_last_quarter"]}


@app.post("/predict")
def predict(mine: MineFeatures):
    try:
        return explain(state["bundle"], mine.model_dump())
    except ValueError as e:  # extra validation from predict.py
        raise HTTPException(status_code=422, detail=str(e))
