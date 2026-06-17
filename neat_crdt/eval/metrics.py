"""Small aggregation helpers for experiment curves and summaries."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def best_so_far(history: Sequence[dict], key: str) -> List[float]:
    """Monotonic best-so-far curve from a run history."""
    out, m = [], float("-inf")
    for h in history:
        m = max(m, float(h[key]))
        out.append(m)
    return out


def pad_to_max(curves: List[List[float]]) -> List[List[float]]:
    """Right-pad shorter curves with their last value (a solved run stays solved)."""
    if not curves:
        return curves
    L = max(len(c) for c in curves)
    return [c + [c[-1]] * (L - len(c)) if c else [0.0] * L for c in curves]


def mean_std_curve(curves: List[List[float]]) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(pad_to_max(curves), dtype=float)
    return arr.mean(axis=0), arr.std(axis=0)


def first_crossing(curve: Sequence[float], threshold: float):
    for i, v in enumerate(curve):
        if v >= threshold:
            return i
    return None
