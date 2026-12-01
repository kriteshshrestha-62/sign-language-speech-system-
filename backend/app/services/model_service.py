"""Loads the trained classifier and serves predictions."""

from __future__ import annotations

import joblib
import numpy as np

from app.config import settings


class ModelService:
    def __init__(self) -> None:
        self._model = None
        self._encoder = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if not settings.model_path.exists():
            raise FileNotFoundError(
                f"No model file at {settings.model_path}. "
                "Train one first: python ml/scripts/train_model.py"
            )
        if not settings.encoder_path.exists():
            raise FileNotFoundError(
                f"No label encoder at {settings.encoder_path}. "
                "Train one first: python ml/scripts/train_model.py"
            )
        self._model = joblib.load(settings.model_path)
        self._encoder = joblib.load(settings.encoder_path)

    def labels(self) -> list[str]:
        if not self.loaded:
            return []
        return [str(label) for label in self._encoder.classes_]

    def predict(self, landmarks: list[float]) -> dict:
        if not self.loaded:
            raise RuntimeError("Model is not loaded")

        if len(landmarks) != settings.feature_count:
            raise ValueError(
                f"Expected {settings.feature_count} landmark values, "
                f"got {len(landmarks)}"
            )

        features = np.asarray(landmarks, dtype=np.float32).reshape(1, -1)
        proba = self._model.predict_proba(features)[0]
        best = int(np.argmax(proba))
        confidence = float(proba[best])
        label = str(self._encoder.inverse_transform([best])[0])

        return {
            "label": label,
            "confidence": round(confidence, 4),
            "confident": confidence >= settings.confidence_threshold,
        }


model_service = ModelService()
