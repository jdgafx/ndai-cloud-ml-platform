"""Numerically stable vector helpers."""
import numpy as np


def normalize(vector: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("vector must be a non-empty finite 1D sequence")
    norm = np.linalg.norm(arr)
    if norm == 0:
        raise ValueError("zero vector cannot be normalized")
    return arr / norm


def cosine_similarity(left: list[float] | np.ndarray, right: list[float] | np.ndarray) -> float:
    a, b = normalize(left), normalize(right)
    if a.shape != b.shape:
        raise ValueError("vectors must have matching dimensions")
    return float(np.clip(np.dot(a, b), -1.0, 1.0))
