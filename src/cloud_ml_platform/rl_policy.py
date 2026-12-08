"""Deterministic reward-weight fit from real arena episode observations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

FEATURES = ("distance", "threat")


def train(rows: list[dict[str, float]]) -> dict:
    if len(rows) < 4:
        raise ValueError("at least four recorded episode rows are required")
    x = np.asarray([[float(row[k]) for k in FEATURES] for row in rows], dtype=np.float64)
    y = np.asarray([float(row["reward"]) for row in rows], dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("episode data must be finite")
    scale = x.std(axis=0)
    if np.any(scale == 0):
        raise ValueError("each feature must vary in the observed episodes")
    z = (x - x.mean(axis=0)) / scale
    design = np.column_stack([np.ones(len(z)), z])
    weights, *_ = np.linalg.lstsq(design, y, rcond=None)
    return {"algorithm": "least-squares-reward-policy-v1", "observations": len(rows),
            "features": list(FEATURES), "feature_mean": x.mean(axis=0).tolist(),
            "feature_scale": scale.tolist(), "weights": weights.tolist(),
            "training_mse": float(np.mean((design @ weights - y) ** 2))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    with args.input.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        needed = {"reward", *FEATURES}
        if not reader.fieldnames or not needed.issubset(reader.fieldnames):
            p.error("CSV must contain reward, distance, and threat columns")
        result = train(list(reader))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
