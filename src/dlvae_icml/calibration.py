from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.stats import beta


@dataclass
class ConformalCalibrator:
    alpha: float = 0.01
    threshold_: Optional[float] = None
    calibration_scores_: Optional[np.ndarray] = None

    def fit(self, benign_scores: np.ndarray) -> "ConformalCalibrator":
        scores = np.asarray(benign_scores, dtype=np.float64)
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
            raise ValueError("Conformal calibration requires finite benign scores")
        n = len(scores)
        rank = n + 1 - int(np.floor((n + 1) * self.alpha))
        self.calibration_scores_ = np.sort(scores)
        self.threshold_ = float(self.calibration_scores_[rank - 1]) if rank <= n else float("inf")
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("Calibrator has not been fit")
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite test score")
        return (np.asarray(scores) > self.threshold_).astype(np.int64)

    def p_values(self, scores: np.ndarray) -> np.ndarray:
        if self.calibration_scores_ is None:
            raise RuntimeError("Calibrator has not been fit")
        values = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite test score")
        n = len(self.calibration_scores_)
        return (1.0 + n - np.searchsorted(self.calibration_scores_, values, side="left")) / (n + 1.0)


def false_alarm_interval(false_alarms: int, benign_count: int, confidence: float = 0.95) -> Dict[str, float]:
    if benign_count <= 0:
        return {"lower": float("nan"), "upper": float("nan")}
    tail = (1.0 - confidence) / 2.0
    lower = 0.0 if false_alarms == 0 else float(beta.ppf(tail, false_alarms, benign_count - false_alarms + 1))
    upper = 1.0 if false_alarms == benign_count else float(
        beta.ppf(1.0 - tail, false_alarms + 1, benign_count - false_alarms)
    )
    return {"lower": lower, "upper": upper}

