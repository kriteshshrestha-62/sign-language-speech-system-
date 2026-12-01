"""FastAPI application for the Sign Language Recognition system."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import predict_router, speech_router
from app.config import settings
from app.services import model_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        model_service.load()
        logger.info("Model loaded from %s", settings.model_path)
    except FileNotFoundError as exc:
        logger.warning("Model not loaded: %s", exc)
    yield


app = FastAPI(
    title="Sign Language Recognition API",
    description=(
        "Backend for Sign Language Recognition and Speech Conversion System"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict_router)
app.include_router(speech_router)


@app.get("/")
def home():
    return {
        "message": "Sign Language Recognition API is running!",
        "status": "success",
        "model_loaded": model_service.loaded,
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model_service.loaded,
    }
