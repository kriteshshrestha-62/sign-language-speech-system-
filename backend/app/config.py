"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_prefix="SLR_",
        extra="ignore",
    )

    model_path: Path = PROJECT_ROOT / "ml" / "models" / "sign_model.pkl"
    encoder_path: Path = PROJECT_ROOT / "ml" / "models" / "label_encoder.pkl"

    feature_count: int = 63
    confidence_threshold: float = 0.6

    tts_lang: str = "en"
    tts_slow: bool = False

    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
