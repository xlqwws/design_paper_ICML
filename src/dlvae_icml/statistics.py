from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np


def paired_sign_flip_test(
    first: Iterable[float], second: Iterable[float], repeats: int = 100_000, seed: int = 11
) -> Dict[str, float]:
    left = np.asarray(list(first), dtype=np.float64)
    right = np.asarray(list(second), dtype=np.float64)
    if left.shape != right.shape or not len(left):
        raise ValueError("Paired samples must have the same non-zero shape")
    difference = left - right
    observed = float(np.mean(difference))
    if len(difference) <= 20:
        patterns = np.arange(2 ** len(difference), dtype=np.uint64)[:, None]
        bits = (patterns >> np.arange(len(difference), dtype=np.uint64)[None, :]) & 1
        signs = bits.astype(np.float64) * 2.0 - 1.0
        null = np.mean(signs * difference[None, :], axis=1)
    else:
        rng = np.random.default_rng(seed)
        null = np.empty(repeats, dtype=np.float64)
        for start in range(0, repeats, 10_000):
            stop = min(start + 10_000, repeats)
            signs = rng.choice((-1.0, 1.0), size=(stop - start, len(difference)))
            null[start:stop] = np.mean(signs * difference, axis=1)
    correction = int(len(difference) > 20)
    p_value = float((correction + np.sum(np.abs(null) >= abs(observed)-1e-14)) / (len(null) + correction))
    return {"mean_paired_difference": observed, "p_value_two_sided": p_value, "pairs": float(len(left))}


def holm_adjust(p_values: Iterable[float]) -> List[float]:
    values = np.asarray(list(p_values), dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        running = max(running, (total - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()

