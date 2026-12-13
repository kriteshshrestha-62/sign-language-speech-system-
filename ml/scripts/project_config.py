"""Shared project paths and pilot config loading for the ML scripts.

The config file (ml/config/nepali_pilot.json) is the single source of truth for
the active label set, dataset/meta paths, model directory and browser export
path. Paths in the config are relative to the repo root.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "ml" / "config" / "nepali_pilot.json"

DEFAULT_DATASET = ROOT / "ml" / "datasets" / "nepali_pilot.csv"
DEFAULT_MODEL_DIR = ROOT / "ml" / "models"
DEFAULT_EXPORT = ROOT / "frontend" / "public" / "model" / "forest.json"


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the repo root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load the pilot config, returning {} when the file does not exist."""
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_path(cfg: dict, override: Path | None = None) -> Path:
    if override is not None:
        return resolve(override)
    return resolve(cfg.get("dataset_path", DEFAULT_DATASET))


def model_dir(cfg: dict, override: Path | None = None) -> Path:
    if override is not None:
        return resolve(override)
    return resolve(cfg.get("model_dir", DEFAULT_MODEL_DIR))


def export_path(cfg: dict, override: Path | None = None) -> Path:
    if override is not None:
        return resolve(override)
    return resolve(cfg.get("export_path", DEFAULT_EXPORT))
