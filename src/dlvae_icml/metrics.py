from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .calibration import false_alarm_interval


def _safe_rank_metric(function, y: np.ndarray, score: np.ndarray) -> float:
    return float(function(y, score)) if len(np.unique(y)) == 2 else float("nan")


def detection_metrics(y: np.ndarray, score: np.ndarray, prediction: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.int64)
    benign = y == 0
    attack = y == 1
    false_alarms = int(np.sum((prediction == 1) & benign))
    misses = int(np.sum((prediction == 0) & attack))
    interval = false_alarm_interval(false_alarms, int(benign.sum()))
    result = {
        "auroc": _safe_rank_metric(roc_auc_score, y, score),
        "auprc": _safe_rank_metric(average_precision_score, y, score),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "false_alarm_rate": float(false_alarms / max(1, benign.sum())),
        "miss_rate": float(misses / max(1, attack.sum())),
        "far_ci95_lower": interval["lower"],
        "far_ci95_upper": interval["upper"],
        "n": float(len(y)),
        "n_benign": float(benign.sum()),
        "n_attack": float(attack.sum()),
    }
    if len(np.unique(y)) == 2:
        fpr, tpr, _thresholds = roc_curve(y, score)
        candidates = np.flatnonzero(tpr >= 0.95)
        result["fpr_at_95_tpr"] = float(fpr[candidates[0]]) if len(candidates) else 1.0
    else:
        result["fpr_at_95_tpr"] = float("nan")
    return result


def family_metrics(
    y: np.ndarray, score: np.ndarray, prediction: np.ndarray, family: Iterable[str]
) -> Dict[str, Dict[str, float]]:
    family_array = np.asarray(list(family), dtype=object)
    rows: Dict[str, Dict[str, float]] = {}
    benign_idx = np.flatnonzero(np.asarray(y) == 0)
    for name in sorted({str(item) for item in family_array[np.asarray(y) == 1]}):
        attack_idx = np.flatnonzero(family_array == name)
        idx = np.concatenate([benign_idx, attack_idx])
        rows[name] = detection_metrics(np.asarray(y)[idx], np.asarray(score)[idx], np.asarray(prediction)[idx])
    return rows


def bootstrap_metric(
    y: np.ndarray,
    score: np.ndarray,
    repeats: int = 1_000,
    seed: int = 11,
    groups: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    values = []
    group_array = np.asarray(groups, dtype=object) if groups is not None else None
    unique_groups = np.unique(group_array) if group_array is not None else np.asarray([])
    for _ in range(repeats):
        if len(unique_groups) >= 2:
            sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            idx = np.concatenate([np.flatnonzero(group_array == group) for group in sampled])
        else:
            idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) == 2:
            values.append(roc_auc_score(y[idx], score[idx]))
    if not values:
        return {"auroc_ci95_lower": float("nan"), "auroc_ci95_upper": float("nan")}
    return {
        "auroc_ci95_lower": float(np.quantile(values, 0.025)),
        "auroc_ci95_upper": float(np.quantile(values, 0.975)),
        "bootstrap_units": float(len(unique_groups)) if len(unique_groups) else float(len(y)),
    }
