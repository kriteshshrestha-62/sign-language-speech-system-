"""Realtime alphabet prediction from the webcam.

Usage (from anywhere):
    python ml/scripts/predict.py

Requires a trained model: run ml/scripts/train_model.py first. The model
directory comes from ml/config/nepali_pilot.json, so this uses the same model
as the browser and the dataset collector.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np

from features import extract_landmarks_from_tasks, normalize_landmarks
from hand_tracker import HandTracker
from project_config import (
    CONFIG_PATH,
    load_config,
    model_dir as config_model_dir,
    resolve,
)

SMOOTHING_WINDOW = 10
CONFIDENCE_THRESHOLD = 0.6


def load_model(model_dir: Path):
    model_path = model_dir / "sign_model.pkl"
    encoder_path = model_dir / "label_encoder.pkl"
    if not model_path.exists() or not encoder_path.exists():
        raise FileNotFoundError(
            f"Trained model not found in {model_dir}. "
            "Run ml/scripts/train_model.py first."
        )
    return joblib.load(model_path), joblib.load(encoder_path)


def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    model, encoder = load_model(config_model_dir(cfg, args.model_dir))
    hand_model = cfg.get("hand_model_path")
    if not hand_model:
        raise FileNotFoundError("hand_model_path missing from the pilot config")
    tracker = HandTracker(resolve(hand_model))

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError("Unable to open webcam")

    recent: deque[str] = deque(maxlen=SMOOTHING_WINDOW)
    start = time.monotonic()
    try:
        while camera.isOpened():
            success, frame = camera.read()
            if not success:
                break

            # Detect on the unflipped frame, exactly like the collector/browser.
            ts_ms = int((time.monotonic() - start) * 1000)
            hands = tracker.detect(frame, ts_ms)

            predicted_label = "-"
            confidence = 0.0
            if len(hands) == 1:
                features = normalize_landmarks(
                    extract_landmarks_from_tasks(hands[0])
                )
                proba = model.predict_proba([features])[0]
                best = int(np.argmax(proba))
                confidence = float(proba[best])
                predicted_label = str(encoder.inverse_transform([best])[0])
                if confidence >= CONFIDENCE_THRESHOLD:
                    recent.append(predicted_label)

            stable_label = "-"
            if recent:
                stable_label = max(set(recent), key=recent.count)

            # Mirror only the preview so it looks natural to the user.
            preview = cv2.flip(frame, 1)
            cv2.putText(
                preview,
                f"Prediction: {predicted_label} ({confidence:.2f})",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                preview,
                f"Stable: {stable_label}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2,
            )
            cv2.putText(
                preview,
                "Press Q to quit",
                (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1,
            )

            cv2.imshow("NSL Prediction", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        run(args)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Prediction aborted: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
