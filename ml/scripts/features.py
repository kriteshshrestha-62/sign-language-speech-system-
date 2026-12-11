"""Shared hand-landmark feature utilities.

A MediaPipe hand has 21 landmarks, each with (x, y, z) in normalized image
coordinates, giving a 63-dimension feature vector per sample. Every script
that reads or writes landmarks should use the helpers here so the dataset,
training and inference pipelines always stay compatible.
"""

from __future__ import annotations

NUM_LANDMARKS = 21
FEATURE_COUNT = NUM_LANDMARKS * 3


def extract_landmarks(hand_landmarks) -> list[float]:
    """Flatten a legacy `mp.solutions.hands` hand into [x0, y0, z0, x1, ...]."""
    features: list[float] = []
    for point in hand_landmarks.landmark:
        features.extend((point.x, point.y, point.z))
    return features


def extract_landmarks_from_tasks(hand_landmarks) -> list[float]:
    """Flatten one hand from the MediaPipe Tasks API result.

    `hand_landmarks` is the list of 21 NormalizedLandmark objects for a single
    hand (`result.hand_landmarks[0]`). The output order and values match the
    browser code `for (const lm of hand) flat.push(lm.x, lm.y, lm.z)`.
    """
    if len(hand_landmarks) != NUM_LANDMARKS:
        raise ValueError(
            f"Expected {NUM_LANDMARKS} landmarks, got {len(hand_landmarks)}"
        )
    features: list[float] = []
    for point in hand_landmarks:
        features.extend((point.x, point.y, point.z))
    return features


def normalize_landmarks(features: list[float]) -> list[float]:
    """Translate to the wrist and scale by hand size for translation/scale
    invariance. Optional: the stored CSV keeps raw coordinates."""
    if len(features) != FEATURE_COUNT:
        raise ValueError(
            f"Expected {FEATURE_COUNT} features, got {len(features)}"
        )

    points = [
        features[i : i + 3] for i in range(0, FEATURE_COUNT, 3)
    ]
    wrist_x, wrist_y, wrist_z = points[0]
    translated = [
        [x - wrist_x, y - wrist_y, z - wrist_z] for x, y, z in points
    ]

    scale = max(
        (x * x + y * y) ** 0.5 for x, y, _ in translated
    ) or 1.0

    normalized: list[float] = []
    for x, y, z in translated:
        normalized.extend((x / scale, y / scale, z / scale))
    return normalized
