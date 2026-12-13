"""Create identical input samples and scikit-learn reference outputs for the
Python/JavaScript parity test.

Usage:
    ml/.venv/bin/python ml/scripts/make_parity_fixtures.py
    ml/.venv/bin/python ml/scripts/make_parity_fixtures.py --model-dir PATH --out PATH

Samples include random landmark-range inputs, the existing dataset row, values
exactly on and next to split thresholds (float32 boundaries), special values
(zeros, negative zero, denormals, very large values), and invalid inputs
(NaN, infinity, wrong length). Non-finite numbers are stored as strings because
JSON cannot represent them.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from project_config import (
    CONFIG_PATH,
    dataset_path as config_dataset_path,
    load_config,
    model_dir as config_model_dir,
)

N_FEATURES = 63


def encode_value(v: float):
    if np.isnan(v):
        return "NaN"
    if np.isposinf(v):
        return "Infinity"
    if np.isneginf(v):
        return "-Infinity"
    return float(v)


def build_samples(model, dataset_path: Path) -> list[tuple[str, list[float]]]:
    rng = np.random.default_rng(42)
    samples: list[tuple[str, list[float]]] = []

    # 1. The one real row in the existing dataset.
    if dataset_path.exists():
        with open(dataset_path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]
        for row in rows[:5]:
            samples.append(("dataset_row", [float(v) for v in row[:N_FEATURES]]))

    # 2. Landmark-range random inputs.
    for _ in range(1000):
        samples.append(("uniform_01", rng.uniform(0.0, 1.0, N_FEATURES).tolist()))
    for _ in range(1000):
        samples.append(("uniform_pm1", rng.uniform(-1.0, 1.0, N_FEATURES).tolist()))
    for _ in range(300):
        samples.append(("gauss_small", (rng.normal(0.0, 0.3, N_FEATURES)).tolist()))
    for _ in range(200):
        mags = 10.0 ** rng.uniform(-40, 30, N_FEATURES)
        signs = rng.choice([-1.0, 1.0], N_FEATURES)
        samples.append(("log_uniform", (mags * signs).tolist()))

    # 3. Values on and next to the split thresholds of the trees.
    estimators = model.estimators_
    picks = rng.choice(len(estimators), size=min(150, len(estimators)), replace=False)
    for ti in picks:
        tree = estimators[ti].tree_
        internal = np.where(tree.children_left != -1)[0]
        node = int(rng.choice(internal))
        feat = int(tree.feature[node])
        thr = float(tree.threshold[node])
        thr32 = float(np.float32(thr))
        candidates = {
            "thr_exact": thr,
            "thr_float32": thr32,
            "thr_next_up32": float(np.nextafter(np.float32(thr), np.float32(np.inf))),
            "thr_next_down32": float(np.nextafter(np.float32(thr), np.float32(-np.inf))),
        }
        for label, value in candidates.items():
            base = rng.uniform(0.0, 1.0, N_FEATURES)
            base[feat] = value
            samples.append((label, base.tolist()))

    # 4. Special values.
    specials = {
        "all_zero": [0.0] * N_FEATURES,
        "all_negative_zero": [-0.0] * N_FEATURES,
        "all_one": [1.0] * N_FEATURES,
        "all_minus_one": [-1.0] * N_FEATURES,
        "denormal_float32": [1e-40] * N_FEATURES,
        "tiny_negative": [-1e-45] * N_FEATURES,
        "large_1e30": [1e30] * N_FEATURES,
        "float32_max_edge": [3.4e38] * N_FEATURES,
        "float32_overflow": [3.5e38] * N_FEATURES,
        "mixed_signs": [(-1.0) ** i * (i / 63.0) for i in range(N_FEATURES)],
    }
    for name, values in specials.items():
        samples.append((name, values))

    # 5. Invalid inputs: both implementations must refuse these.
    samples.append(("invalid_nan", [float("nan")] + [0.5] * (N_FEATURES - 1)))
    samples.append(("invalid_inf", [float("inf")] + [0.5] * (N_FEATURES - 1)))
    samples.append(("invalid_neg_inf", [float("-inf")] + [0.5] * (N_FEATURES - 1)))
    samples.append(("invalid_too_short", [0.5] * (N_FEATURES - 1)))
    samples.append(("invalid_too_long", [0.5] * (N_FEATURES + 1)))
    samples.append(("invalid_empty", []))
    return samples


def reference_output(model, x: list[float]) -> dict:
    # App contract: wrong length and non-finite values are rejected. scikit-learn
    # would accept NaN (routing it to a default branch), so NaN is rejected here
    # on purpose and noted in the fixture.
    if len(x) != N_FEATURES or any(not np.isfinite(v) for v in x):
        return {"error": True, "proba": None, "label_index": None}
    arr = np.asarray([x], dtype=np.float64)
    try:
        proba = model.predict_proba(arr)[0]
    except ValueError:
        return {"error": True, "proba": None, "label_index": None}
    best = int(np.argmax(proba))
    ordered = np.sort(proba)[::-1]
    return {
        "error": False,
        "proba": [float(p) for p in proba],
        "label_index": best,
        "top2_margin": float(ordered[0] - ordered[1]) if len(ordered) > 1 else 1.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    model_path_dir = config_model_dir(cfg, args.model_dir)
    dataset = config_dataset_path(cfg, args.dataset)
    out = args.out or (model_path_dir.parent / "exports" / model_path_dir.name / "parity_fixtures.json")
    model = joblib.load(model_path_dir / "sign_model.pkl")
    encoder = joblib.load(model_path_dir / "label_encoder.pkl")
    classes = [str(c) for c in encoder.classes_]

    cases = []
    for name, x in build_samples(model, dataset):
        ref = reference_output(model, x)
        cases.append({
            "name": name,
            "x": [encode_value(v) for v in x],
            **ref,
        })

    errors = sum(1 for c in cases if c["error"])
    fixtures = {"n_features": N_FEATURES, "classes": classes, "cases": cases}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixtures), encoding="utf-8")
    print(f"Wrote {out}: {len(cases)} cases ({errors} expected errors), classes {classes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
