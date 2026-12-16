"""Train an alphabet classifier from collected hand-landmark data.

Usage (from anywhere):
    python ml/scripts/train_model.py
    python ml/scripts/train_model.py --config PATH
    python ml/scripts/train_model.py --dataset PATH --model-dir PATH

By default the dataset path, model directory and label set come from
ml/config/nepali_pilot.json. Explicit --dataset/--model-dir flags override it.

Outputs (written to the model dir):
    sign_model.pkl        trained scikit-learn classifier
    label_encoder.pkl     maps encoded integers back to letters
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

from features import normalize_landmarks
from project_config import (
    CONFIG_PATH,
    dataset_path as config_dataset_path,
    load_config,
    model_dir as config_model_dir,
)

MIN_SAMPLES_PER_CLASS = 20
RANDOM_STATE = 42


def load_dataset(dataset_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. "
            "Run ml/scripts/collect_dataset.py first."
        )

    data = pd.read_csv(dataset_path).dropna()
    if "label" not in data.columns:
        raise ValueError("Dataset is missing the 'label' column.")

    feature_cols = [c for c in data.columns if c != "label"]
    if not feature_cols:
        raise ValueError("Dataset has no feature columns.")

    counts = Counter(data["label"].astype(str))
    print("Samples per label:")
    for label, count in sorted(counts.items()):
        flag = "" if count >= MIN_SAMPLES_PER_CLASS else "  <-- collect more"
        print(f"  {label}: {count}{flag}")

    if len(counts) < 2:
        raise ValueError(
            "Need at least 2 different labels to train a classifier. "
            f"Found only: {list(counts)}"
        )

    raw = data[feature_cols].to_numpy(dtype=np.float32)
    X = np.asarray(
        [normalize_landmarks(row.tolist()) for row in raw],
        dtype=np.float32,
    )
    y = data["label"].astype(str).to_numpy()
    return X, y


def cap_class_samples(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically cap every class to the smallest class count."""
    counts = Counter(y.tolist())
    target = min(counts.values())
    print(
        f"\nEqualizing every label to the smallest class count: {target} samples "
        f"(random_state={random_state}):"
    )
    rng = np.random.default_rng(random_state)
    selected_indices: list[np.ndarray] = []

    for label in sorted(set(y.tolist())):
        indices = np.flatnonzero(y == label)
        original_count = len(indices)
        if original_count > target:
            indices = rng.choice(indices, size=target, replace=False)
            print(f"  {label}: {original_count} -> {target} (downsampled)")
        else:
            print(f"  {label}: {original_count} -> {original_count}")
        selected_indices.append(np.sort(indices))

    selected = rng.permutation(np.concatenate(selected_indices))
    return X[selected], y[selected]


def train(dataset_path: Path, model_dir: Path) -> None:
    X, y = load_dataset(dataset_path)
    X, y = cap_class_samples(X, y)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    class_counts = Counter(y_encoded)
    min_count = min(class_counts.values())
    stratify = y_encoded if min_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"\nHold-out accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=sorted(set(y_encoded)),
            target_names=encoder.inverse_transform(sorted(set(y_encoded))),
            zero_division=0,
        )
    )
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    cv_folds = min(5, min_count) if min_count >= 2 else 0
    if cv_folds >= 2:
        scores = cross_val_score(model, X, y_encoded, cv=cv_folds, n_jobs=-1)
        print(f"\n{cv_folds}-fold CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

    # Refit on the full dataset before saving.
    model.fit(X, y_encoded)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "sign_model.pkl"
    encoder_path = model_dir / "label_encoder.pkl"
    joblib.dump(model, model_path)
    joblib.dump(encoder, encoder_path)
    print(f"\nSaved model to {model_path}")
    print(f"Saved label encoder to {encoder_path}")

    if min_count < MIN_SAMPLES_PER_CLASS:
        print(
            f"\nWARNING: some labels have fewer than "
            f"{MIN_SAMPLES_PER_CLASS} samples. Recollect more data for "
            "reliable real-world accuracy."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Pilot config with dataset_path/model_dir (default: ml/config/nepali_pilot.json)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Override the landmark CSV path from the config",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Override the output directory from the config",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        train(
            config_dataset_path(cfg, args.dataset),
            config_model_dir(cfg, args.model_dir),
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Training aborted: {exc}", file=sys.stderr)
        sys.exit(1)
