"""Recognition endpoints: predict letters from hand landmarks."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.schemas import ModelStatus, PredictRequest, PredictResponse
from app.services import model_service

router = APIRouter(prefix="/api", tags=["recognition"])


@router.post("/predict", response_model=PredictResponse)
def predict_landmarks(request: PredictRequest) -> PredictResponse:
    if not model_service.loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model is not loaded. Train it first with "
                "python ml/scripts/train_model.py"
            ),
        )

    try:
        result = model_service.predict(request.landmarks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return PredictResponse(**result)


@router.get("/model/status", response_model=ModelStatus)
def model_status() -> ModelStatus:
    return ModelStatus(
        loaded=model_service.loaded,
        model_path=str(settings.model_path),
        labels=model_service.labels(),
    )
