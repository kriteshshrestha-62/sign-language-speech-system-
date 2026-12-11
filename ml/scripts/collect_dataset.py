"""Collect hand-landmark samples for the Nepali pilot signs.

Landmarks come from the MediaPipe Tasks API using the same
hand_landmarker.task file the browser loads, so training data matches what
the browser sees. The camera frame is never flipped before detection; only
the preview shown on screen is mirrored.

Run from the project root with the ML environment:
    ml/.venv/bin/python ml/scripts/collect_dataset.py

Keys:
    1-9    select a sign (order from ml/config/nepali_pilot.json)
    SPACE  toggle automatic capture
    C      capture one sample now
    U      undo the last sample saved in this run
    S      start a new session
    Q      quit
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from features import FEATURE_COUNT, extract_landmarks_from_tasks

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "ml" / "config" / "nepali_pilot.json"
WINDOW_NAME = "Nepali Sign Collector"

AUTO_INTERVAL_S = 0.1
# Same detector settings as the browser (numHands: 1, other options default).
DETECTOR_OPTIONS = {
    "num_hands": 1,
    "min_hand_detection_confidence": 0.5,
    "min_hand_presence_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}
DATASET_HEADER = [f"feature_{i}" for i in range(FEATURE_COUNT)] + ["label"]
META_HEADER = ["session_id", "session_sample", "label", "saved_at_utc"]

GREEN = (53, 227, 155)
RED = (255, 77, 109)
YELLOW = (255, 221, 87)
GREY = (170, 180, 190)


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_config(path: Path = CONFIG_PATH) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    labels = cfg["labels"]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("labels must be a non-empty list of unique strings")
    if len(labels) > 9:
        raise ValueError("at most 9 labels are supported (keys 1-9)")
    return cfg


def new_session_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    raise RuntimeError(
        "No Devanagari font found. Add a font path to font_candidates in "
        "ml/config/nepali_pilot.json."
    )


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


def _count_csv_rows(path: Path) -> int:
    with open(path, newline="", encoding="utf-8") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)


class Collector:
    """Capture rules and file storage. No camera or GUI code, so it is testable."""

    def __init__(
        self,
        labels: list[str],
        dataset_path: Path,
        meta_path: Path,
        clock=time.monotonic,
    ) -> None:
        self.labels = list(labels)
        self.dataset_path = Path(dataset_path)
        self.meta_path = Path(meta_path)
        self._clock = clock
        self.selected: str | None = None
        self.auto = False
        self.session_id = new_session_id()
        self.session_count = 0
        self._last_capture_t: float | None = None
        # One entry per sample saved in this run: file sizes before the write.
        self._undo: list[tuple[int, int, str]] = []
        self._ensure_files()

    def _ensure_files(self) -> None:
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.dataset_path.exists() or self.dataset_path.stat().st_size == 0:
            with open(self.dataset_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(DATASET_HEADER)
        else:
            with open(self.dataset_path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f))
            if header != DATASET_HEADER:
                raise ValueError(
                    f"{self.dataset_path} has an unexpected header; "
                    "refusing to append to it."
                )
        if not self.meta_path.exists() or self.meta_path.stat().st_size == 0:
            with open(self.meta_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(META_HEADER)
        if _count_csv_rows(self.dataset_path) != _count_csv_rows(self.meta_path):
            raise ValueError(
                "Dataset and metadata row counts differ; fix or move the files "
                "before collecting."
            )

    def select(self, index: int) -> str:
        self.selected = self.labels[index]
        return f"Sign selected: {self.selected}"

    def toggle_auto(self) -> str:
        self.auto = not self.auto
        return f"Auto capture {'ON' if self.auto else 'OFF'}"

    def new_session(self) -> str:
        self.session_id = new_session_id()
        self.session_count = 0
        return f"New session: {self.session_id}"

    def capture(self, hands: list, auto: bool = False) -> tuple[bool, str]:
        """Save one sample if the rules allow it. Returns (saved, message)."""
        if self.selected is None:
            return False, "Select a sign first (keys 1-9)"
        if len(hands) == 0:
            return False, "No hand detected"
        if len(hands) > 1:
            return False, "Show only one hand"

        now = self._clock()
        if auto and self._last_capture_t is not None:
            if now - self._last_capture_t < AUTO_INTERVAL_S:
                return False, ""

        features = extract_landmarks_from_tasks(hands[0])
        self._append(features, self.selected)
        self._last_capture_t = now
        return True, f"Saved {self.selected} (session #{self.session_count})"

    def _append(self, features: list[float], label: str) -> None:
        ds_size = self.dataset_path.stat().st_size
        meta_size = self.meta_path.stat().st_size
        session_sample = self.session_count + 1
        try:
            with open(self.dataset_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(list(features) + [label])
            with open(self.meta_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    self.session_id,
                    session_sample,
                    label,
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ])
        except OSError:
            # Keep both files aligned if the second write fails.
            os.truncate(self.dataset_path, ds_size)
            os.truncate(self.meta_path, meta_size)
            raise
        self._undo.append((ds_size, meta_size, self.session_id))
        self.session_count = session_sample

    def undo(self) -> str:
        if not self._undo:
            return "Nothing to undo in this run"
        ds_size, meta_size, session = self._undo.pop()
        os.truncate(self.dataset_path, ds_size)
        os.truncate(self.meta_path, meta_size)
        if session == self.session_id:
            self.session_count -= 1
        return "Undid last sample"

    @property
    def total_rows(self) -> int:
        return _count_csv_rows(self.dataset_path)


def draw_hands(preview_bgr: np.ndarray, hands: list) -> None:
    """Draw landmarks on the already-mirrored preview.

    Landmarks are in unflipped coordinates, so x is mirrored for display.
    """
    h, w = preview_bgr.shape[:2]
    for hand in hands:
        for lm in hand:
            center = (int((1.0 - lm.x) * w), int(lm.y * h))
            cv2.circle(preview_bgr, center, 4, (0, 0, 255), -1)


def draw_text(image_bgr: np.ndarray, lines: list[tuple[str, tuple]], font) -> np.ndarray:
    """Draw text with Pillow so Devanagari renders correctly (OpenCV cannot)."""
    img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    y = 10
    for text, color in lines:
        draw.text(
            (12, y), text, font=font, fill=color,
            stroke_width=2, stroke_fill=(0, 0, 0),
        )
        y += 36
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def open_camera(index: int) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Unable to open camera {index}. On macOS, allow camera access for "
            "your terminal in System Settings > Privacy & Security > Camera."
        )
    ok, _ = camera.read()
    if not ok:
        camera.release()
        raise RuntimeError("Camera opened but returned no frames")
    return camera


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=None, help="override dataset CSV path")
    parser.add_argument("--meta", type=Path, default=None, help="override metadata CSV path")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    labels: list[str] = cfg["labels"]
    dataset = resolve(args.dataset or cfg["dataset_path"])
    meta = resolve(args.meta or cfg["meta_path"])

    tracker = HandTracker(resolve(cfg["hand_model_path"]))
    font = load_font(cfg["font_candidates"], 24)
    collector = Collector(labels, dataset, meta)
    camera = open_camera(args.camera)

    legend = "   ".join(f"{i + 1}:{label}" for i, label in enumerate(labels))
    help_line = "1-9 sign | SPACE auto | C capture | U undo | S new session | Q quit"
    message = "Press 1-9 to choose a sign"
    print(f"Dataset: {dataset}\nMetadata: {meta}\nSession: {collector.session_id}")

    start = time.monotonic()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                message = "Camera read failed"
                break

            ts_ms = int((time.monotonic() - start) * 1000)
            hands = tracker.detect(frame, ts_ms)  # unflipped frame

            if collector.auto and len(hands) == 1:
                saved, note = collector.capture(hands, auto=True)
                if saved:
                    message = note

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif ord("1") <= key <= ord("9"):
                index = key - ord("1")
                message = collector.select(index) if index < len(labels) else "No sign for that key"
            elif key == ord(" "):
                message = collector.toggle_auto()
            elif key == ord("c"):
                _, message = collector.capture(hands)
            elif key == ord("u"):
                message = collector.undo()
            elif key == ord("s"):
                message = collector.new_session()

            preview = cv2.flip(frame, 1)  # mirror for display only
            draw_hands(preview, hands)
            hand_state = {0: "none", 1: "detected"}.get(len(hands), "multiple")
            lines = [
                (f"Sign: {collector.selected or '-'}   Session: {collector.session_id}", GREEN),
                (f"Saved this session: {collector.session_count}   "
                 f"Auto: {'ON' if collector.auto else 'off'}   Hand: {hand_state}", GREEN),
                (f"Signs: {legend}", YELLOW),
                (message, GREY),
                (help_line, GREY),
            ]
            preview = draw_text(preview, lines, font)
            cv2.imshow(WINDOW_NAME, preview)
    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()
        print(
            f"Session {collector.session_id}: {collector.session_count} samples saved. "
            f"Dataset rows: {collector.total_rows}"
        )


def main(argv: list[str] | None = None) -> int:
    try:
        run(parse_args(argv))
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Collector stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
