"""Small vectorized walk-forward signal sweep over caller-provided close prices."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def train(prices: list[float], windows=(3, 5, 10), train_fraction: float = 0.7) -> dict:
    x = np.asarray(prices, dtype=np.float64)
    if x.ndim != 1 or len(x) < max(windows) + 4 or not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("need finite positive close prices and enough rows for the windows")
    if not 0.5 <= train_fraction < 0.9:
        raise ValueError("train_fraction must be in [0.5, 0.9)")
    split = int(len(x) * train_fraction)
    returns = np.diff(np.log(x))
    scores = []
    for window in windows:
        if window < 2 or window >= split:
            raise ValueError("invalid window")
        ma = np.convolve(x, np.ones(window) / window, mode="valid")
        offset = window - 1
        signal = np.sign(x[offset:] - ma)
        aligned = returns[offset:]
        train_end = max(0, split - 1 - offset)
        pnl = signal[:train_end] * aligned[:train_end]
        scores.append({"window": int(window), "train_mean_return": float(pnl.mean()) if pnl.size else 0.0,
                       "train_observations": int(pnl.size)})
    winner = max(scores, key=lambda row: (row["train_mean_return"], -row["window"]))
    window = winner["window"]
    ma = np.convolve(x, np.ones(window) / window, mode="valid")
    offset = window - 1
    signal = np.sign(x[offset:] - ma)
    train_end = max(0, split - 1 - offset)
    test_returns = returns[offset + train_end:]
    test_signal = signal[train_end:-1]
    test_pnl = test_signal * test_returns
    return {"algorithm": "moving-average-regime-sweep-v1", "rows": len(x), "split_index": split,
            "selected_window": window, "training_sweep": scores,
            "holdout_mean_return": float(test_pnl.mean()) if test_pnl.size else 0.0,
            "holdout_observations": int(test_pnl.size)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    with args.input.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "close" not in reader.fieldnames:
            p.error("input CSV must contain a numeric close column")
        result = train([float(row["close"]) for row in reader])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
