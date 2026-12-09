"""Serve predictions from the saved Wine pipeline with FastAPI."""

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from predict import FEATURE_ORDER, load_pipeline, predict_cultivar


Measurement = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    measurements: list[Measurement] = Field(
        min_length=len(FEATURE_ORDER),
        max_length=len(FEATURE_ORDER),
        description="Raw measurements in this order: " + ", ".join(FEATURE_ORDER),
        examples=[[14.23, 1.71, 2.43, 15.6, 127, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065]],
    )


class PredictionResponse(BaseModel):
    cultivar_id: int
    probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_pipeline()
    yield


app = FastAPI(title="Wine Cultivar Classification", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, error: RequestValidationError):
    # Invalid inputs can contain nonfinite values that JSON cannot encode.
    details = [
        {"loc": item["loc"], "msg": item["msg"], "type": item["type"]}
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


@app.post("/predict", response_model=PredictionResponse)
def predict(body: PredictionRequest, request: Request):
    """Predict a cultivar ID and its class probabilities for one wine."""
    return predict_cultivar(request.app.state.model, body.measurements)
