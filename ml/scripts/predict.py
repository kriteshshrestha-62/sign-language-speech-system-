"""Realtime alphabet prediction from the webcam.

Usage (from anywhere):
    python ml/scripts/predict.py

Requires a trained model: run ml/scripts/train_model.py first.
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from features import extract_landmarks

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "ml" / "models" / "sign_model.pkl"
ENCODER_PATH = ROOT / "ml" / "models" / "label_encoder.pkl"

SMOOTHING_WINDOW = 10
CONFIDENCE_THRESHOLD = 0.6


def load_model():
    if not MODEL_PATH.exists() or not ENCODER_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run ml/scripts/train_model.py first."
        )
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, encoder


def main() -> None:
    model, encoder = load_model()

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    recent: deque[str] = deque(maxlen=SMOOTHING_WINDOW)

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Unable to open webcam")

    try:
        with mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        ) as hands:
            while camera.isOpened():
                success, frame = camera.read()
                if not success:
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_frame)

                predicted_label = "-"
                confidence = 0.0

                if results.multi_hand_landmarks:
                    hand = results.multi_hand_landmarks[0]
                    mp_drawing.draw_landmarks(
                        frame, hand, mp_hands.HAND_CONNECTIONS
                    )

                    features = extract_landmarks(hand)
                    proba = model.predict_proba([features])[0]
                    best = int(np.argmax(proba))
                    confidence = float(proba[best])
                    predicted_label = encoder.inverse_transform([best])[0]

                    if confidence >= CONFIDENCE_THRESHOLD:
                        recent.append(predicted_label)

                stable_label = "-"
                if recent:
                    stable_label = max(set(recent), key=recent.count)

                cv2.putText(
                    frame,
                    f"Prediction: {predicted_label} ({confidence:.2f})",
                    (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Stable: {stable_label}",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    "Press Q to quit",
                    (10, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (200, 200, 200),
                    1,
                )

                cv2.imshow("NSL Prediction", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Prediction aborted: {exc}", file=sys.stderr)
        sys.exit(1)
