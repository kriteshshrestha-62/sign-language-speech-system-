"""MediaPipe HandLandmarker wrapper shared by the ML scripts.

Uses the Tasks API with the same model file and detector settings as the
browser, so collected data and realtime predictions match what the frontend
sees. Frames are passed unflipped; only previews are mirrored for display.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

DETECTOR_OPTIONS = {
    "num_hands": 1,
    "min_hand_detection_confidence": 0.5,
    "min_hand_presence_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}


class HandTracker:
    """MediaPipe HandLandmarker in VIDEO mode, using the browser's model file."""

    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Hand model not found: {model_path}")
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            **DETECTOR_OPTIONS,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list:
        """Return detected hands. Each hand is a list of 21 landmarks."""
        # VIDEO mode requires strictly increasing timestamps.
        ts = max(timestamp_ms, self._last_ts_ms + 1)
        self._last_ts_ms = ts
        # The frame is passed unflipped, exactly as the browser passes its video.
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        result = self._landmarker.detect_for_video(image, ts)
        return list(result.hand_landmarks)

    def close(self) -> None:
        self._landmarker.close()
