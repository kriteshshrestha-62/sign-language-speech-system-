"""Export a trained RandomForest to JSON for in-browser inference.

The browser evaluates the forest with a small JavaScript tree walker
(frontend/src/ml/forest.ts). This script converts the scikit-learn model into
flat per-tree arrays and checks the result against scikit-learn before saving.

By default the model is read from and written to the paths in
ml/config/nepali_pilot.json, and the JSON lands in frontend/public/model/forest.json
so the Vite app can load it directly.

Usage:
    ml/.venv/bin/python ml/scripts/export_browser_model.py
    ml/.venv/bin/python ml/scripts/export_browser_model.py --config PATH
    ml/.venv/bin/python ml/scripts/export_browser_model.py --model-dir PATH --out PATH

Output format "rf-json-v1":
    n_features, classes, n_estimators, source (sha256, sklearn version), and
    trees: each tree has left/right child indices (-1 for leaves), feature index,
    threshold (float64), and proba (flat, n_nodes * n_classes, normalized leaf
    class distribution).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn

from project_config import (
    CONFIG_PATH,
    export_path as config_export_path,
    load_config,
    model_dir as config_model_dir,
)

FORMAT = "rf-json-v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_forest(model, encoder) -> dict:
    if not hasattr(model, "estimators_"):
        raise ValueError("Model is not fitted")
    if model.n_outputs_ != 1:
        raise ValueError("Only single-output classifiers are supported")

    classes = [str(c) for c in encoder.classes_]
    n_classes = len(classes)
    # RandomForest was trained on encoded integers 0..n-1; keep that mapping explicit.
    if list(model.classes_) != list(range(n_classes)):
        raise ValueError(
            f"Model classes {list(model.classes_)} do not match encoder "
            f"classes 0..{n_classes - 1}"
        )

    trees = []
    for est in model.estimators_:
        tree = est.tree_
        if tree.value.shape[2] != n_classes:
            raise ValueError("A tree has a different number of classes")
        value = tree.value[:, 0, :].astype(np.float64)
        sums = value.sum(axis=1, keepdims=True)
        proba = np.divide(value, sums, out=np.zeros_like(value), where=sums > 0)
        is_leaf = tree.children_left == -1
        trees.append({
            "left": tree.children_left.astype(np.int64).tolist(),
            "right": tree.children_right.astype(np.int64).tolist(),
            "feature": np.where(is_leaf, -1, tree.feature).astype(np.int64).tolist(),
            "threshold": tree.threshold.astype(np.float64).tolist(),
            "proba": proba.ravel().tolist(),
        })

    return {
        "format": FORMAT,
        "n_features": int(model.n_features_in_),
        "classes": classes,
        "n_estimators": len(trees),
        "trees": trees,
    }


def numpy_forest_proba(forest: dict, x: np.ndarray) -> np.ndarray:
    """Reference evaluation of the exported JSON in numpy, used as a self-check."""
    x32 = np.asarray(x, dtype=np.float32)
    n_classes = len(forest["classes"])
    total = np.zeros(n_classes, dtype=np.float64)
    for t in forest["trees"]:
        node = 0
        while t["left"][node] != -1:
            f = t["feature"][node]
            node = t["left"][node] if x32[f] <= t["threshold"][node] else t["right"][node]
        total += np.asarray(t["proba"][node * n_classes:(node + 1) * n_classes])
    return total / len(forest["trees"])


def self_check(forest: dict, model, samples: np.ndarray) -> float:
    expected = model.predict_proba(samples.astype(np.float32))
    worst = 0.0
    for row, exp in zip(samples, expected):
        got = numpy_forest_proba(forest, row)
        worst = max(worst, float(np.max(np.abs(got - exp))))
    return worst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Pilot config with model_dir/export_path (default: ml/config/nepali_pilot.json)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Override the model directory from the config",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Override the output JSON path from the config",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    model_path_dir = config_model_dir(cfg, args.model_dir)
    out = config_export_path(cfg, args.out)
    model_path = model_path_dir / "sign_model.pkl"
    encoder_path = model_path_dir / "label_encoder.pkl"
    if not model_path.exists() or not encoder_path.exists():
        print(f"Model files missing in {model_path_dir}", file=sys.stderr)
        return 1

    model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)
    forest = export_forest(model, encoder)
    forest["source"] = {
        "model_file": model_path.name,
        "model_sha256": sha256(model_path),
        "encoder_sha256": sha256(encoder_path),
        "sklearn_version": sklearn.__version__,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    # Self-check on random inputs in the landmark range before writing anything.
    rng = np.random.default_rng(0)
    probe = rng.uniform(-1.0, 1.0, size=(200, forest["n_features"]))
    worst = self_check(forest, model, probe)
    if worst > 1e-9:
        print(f"Export self-check failed: max proba difference {worst}", file=sys.stderr)
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(forest), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")
    print(f"classes: {forest['classes']}  features: {forest['n_features']}  trees: {forest['n_estimators']}")
    print(f"self-check max proba difference (numpy vs sklearn): {worst:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
