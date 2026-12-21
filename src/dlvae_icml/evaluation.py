from __future__ import annotations

import hashlib
import time
from dataclasses import replace
from typing import Any, Callable, Dict, Iterable, Sequence

import numpy as np
import tensorflow as tf

from .calibration import ConformalCalibrator
from .data import LoadedDataset
from .metrics import detection_metrics
from .model import ACEDDLVAE
from .splits import IndexSplit, WindowedData


def _row_tokens(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    joined = np.concatenate([np.round(x.astype(np.float64), 6), mask.astype(np.float64)], axis=1)
    contiguous = np.ascontiguousarray(joined)
    return contiguous.view(np.dtype((np.void, contiguous.dtype.itemsize * contiguous.shape[1]))).ravel()


def duplicate_split_audit(dataset: LoadedDataset, split: IndexSplit) -> Dict[str, Any]:
    tokens = _row_tokens(dataset.x, dataset.mask)
    groups = {
        "train": set(tokens[split.train].tolist()),
        "calibration": set(tokens[split.calibration].tolist()),
        "test": set(tokens[split.test].tolist()),
    }
    digest = hashlib.sha256(tokens.tobytes()).hexdigest()
    return {
        "dataset_fingerprint_sha256": digest,
        "unique_train": len(groups["train"]),
        "unique_calibration": len(groups["calibration"]),
        "unique_test": len(groups["test"]),
        "train_calibration_overlap": len(groups["train"] & groups["calibration"]),
        "train_test_overlap": len(groups["train"] & groups["test"]),
        "calibration_test_overlap": len(groups["calibration"] & groups["test"]),
    }


def explanation_fidelity(
    model: ACEDDLVAE,
    x: np.ndarray,
    mask: np.ndarray,
    delta_t: np.ndarray,
    fractions: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 1.0),
) -> Dict[str, Any]:
    score, evidence = model.score_with_contributions(
        (
            tf.convert_to_tensor(x, dtype=tf.float32),
            tf.convert_to_tensor(mask, dtype=tf.float32),
            tf.convert_to_tensor(delta_t, dtype=tf.float32),
        )
    )
    original = score.numpy()
    evidence_np = evidence.numpy()
    deletion_curve = []
    insertion_curve = []
    feature_count = x.shape[-1]
    for fraction in fractions:
        count = int(np.ceil(feature_count * fraction))
        deleted = x.copy()
        inserted = np.zeros_like(x)
        for sample in range(len(x)):
            order = np.argsort(evidence_np[sample])[::-1]
            selected = order[:count]
            deleted[sample, :, selected] = 0.0
            inserted[sample, :, selected] = x[sample, :, selected]
        deleted_score = model.anomaly_score(
            (
                tf.convert_to_tensor(deleted, dtype=tf.float32),
                tf.convert_to_tensor(mask, dtype=tf.float32),
                tf.convert_to_tensor(delta_t, dtype=tf.float32),
            )
        ).numpy()
        inserted_score = model.anomaly_score(
            (
                tf.convert_to_tensor(inserted, dtype=tf.float32),
                tf.convert_to_tensor(mask, dtype=tf.float32),
                tf.convert_to_tensor(delta_t, dtype=tf.float32),
            )
        ).numpy()
        deletion_curve.append(float(np.mean(original - deleted_score)))
        insertion_curve.append(float(np.mean(inserted_score)))
    return {
        "fractions": [float(item) for item in fractions],
        "deletion_score_drop": deletion_curve,
        "insertion_score": insertion_curve,
        "deletion_aopc": float(np.trapz(deletion_curve, fractions)),
        "insertion_auc": float(np.trapz(insertion_curve, fractions)),
        "examples": int(len(x)),
    }


def robustness_stress_test(
    score_function: Callable[[WindowedData], np.ndarray],
    test: WindowedData,
    calibrator: ConformalCalibrator,
    missing_rates: Iterable[float],
    noise_std: Iterable[float],
    seed: int,
) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    results: Dict[str, Dict[str, float]] = {}
    for rate in missing_rates:
        keep = (rng.uniform(size=test.mask.shape) >= float(rate)).astype(np.float32)
        stressed = replace(test, x=test.x * keep, mask=test.mask * keep)
        scores = score_function(stressed)
        results[f"missing_{float(rate):.2f}"] = detection_metrics(
            test.y, scores, calibrator.predict(scores)
        )
    for std in noise_std:
        noise = rng.normal(0.0, float(std), size=test.x.shape).astype(np.float32)
        stressed = replace(test, x=(test.x + noise) * test.mask)
        scores = score_function(stressed)
        results[f"noise_{float(std):.2f}"] = detection_metrics(
            test.y, scores, calibrator.predict(scores)
        )
    return results


def inference_profile(
    model: ACEDDLVAE,
    data: WindowedData,
    repeats: int = 20,
    batch_size: int = 256,
) -> Dict[str, float]:
    count = min(batch_size, len(data.y))
    inputs = (
        tf.convert_to_tensor(data.x[:count], dtype=tf.float32),
        tf.convert_to_tensor(data.mask[:count], dtype=tf.float32),
        tf.convert_to_tensor(data.delta_t[:count], dtype=tf.float32),
    )
    model.anomaly_score(inputs).numpy()
    durations = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        model.anomaly_score(inputs).numpy()
        durations.append(time.perf_counter() - start)
    values = np.asarray(durations)
    return {
        "parameters": float(model.count_params()),
        "batch_windows": float(count),
        "latency_ms_mean": float(values.mean() * 1000.0),
        "latency_ms_p95": float(np.quantile(values, 0.95) * 1000.0),
        "throughput_windows_s": float(count / max(values.mean(), 1e-12)),
        "repeats": float(len(values)),
    }

