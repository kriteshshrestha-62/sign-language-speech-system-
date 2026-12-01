"""API routers."""

from app.api.predict import router as predict_router
from app.api.speech import router as speech_router

__all__ = ["predict_router", "speech_router"]
