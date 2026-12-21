from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
import tensorflow as tf

from .model import ACEDDLVAE


def feature_evidence(
    model: ACEDDLVAE,
    x: np.ndarray,
    mask: np.ndarray,
    delta_t: np.ndarray,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    score, contributions = model.score_with_contributions(
        (
            tf.convert_to_tensor(x, dtype=tf.float32),
            tf.convert_to_tensor(mask, dtype=tf.float32),
            tf.convert_to_tensor(delta_t, dtype=tf.float32),
        ),
        training=False,
    )
    rows = []
    for sample, (sample_score, values) in enumerate(zip(score.numpy(), contributions.numpy())):
        total = float(np.sum(np.maximum(values, 0.0))) + 1e-12
        for feature, value in zip(feature_names, values):
            rows.append(
                {
                    "sample": sample,
                    "feature": feature,
                    "evidence": float(value),
                    "evidence_fraction": float(max(value, 0.0) / total),
                    "score": float(sample_score),
                }
            )
    return pd.DataFrame(rows).sort_values(["sample", "evidence"], ascending=[True, False])


def gradient_evidence(
    model: ACEDDLVAE, x: np.ndarray, mask: np.ndarray, delta_t: np.ndarray
) -> np.ndarray:
    input_tensor = tf.Variable(x, dtype=tf.float32)
    mask_tensor = tf.convert_to_tensor(mask, dtype=tf.float32)
    dt_tensor = tf.convert_to_tensor(delta_t, dtype=tf.float32)
    with tf.GradientTape() as tape:
        score = tf.reduce_sum(model.anomaly_score((input_tensor, mask_tensor, dt_tensor)))
    gradient = tape.gradient(score, input_tensor)
    return (gradient * input_tensor * mask_tensor).numpy()


@dataclass
class CounterfactualResult:
    counterfactual: np.ndarray
    original_score: float
    counterfactual_score: float
    changed_features: List[int]
    converged: bool


def counterfactual_explanation(
    model: ACEDDLVAE,
    x: np.ndarray,
    mask: np.ndarray,
    delta_t: np.ndarray,
    threshold: float,
    immutable_features: Iterable[int] = (),
    steps: int = 200,
    learning_rate: float = 0.03,
    proximity_weight: float = 0.05,
) -> CounterfactualResult:
    if x.shape[0] != 1:
        raise ValueError("counterfactual_explanation expects one window")
    original = tf.convert_to_tensor(x, dtype=tf.float32)
    variable = tf.Variable(x, dtype=tf.float32)
    mask_tensor = tf.convert_to_tensor(mask, dtype=tf.float32)
    dt_tensor = tf.convert_to_tensor(delta_t, dtype=tf.float32)
    mutable = np.ones(x.shape[-1], dtype=np.float32)
    mutable[list(immutable_features)] = 0.0
    mutable_tensor = tf.convert_to_tensor(mutable[None, None, :], dtype=tf.float32)
    optimizer = tf.keras.optimizers.Adam(learning_rate)
    original_score = float(model.anomaly_score((original, mask_tensor, dt_tensor))[0].numpy())

    for _ in range(steps):
        with tf.GradientTape() as tape:
            score = model.anomaly_score((variable, mask_tensor, dt_tensor))[0]
            proximity = tf.reduce_mean(tf.abs(variable - original) * mask_tensor)
            target = tf.nn.relu(score - threshold)
            loss = target + proximity_weight * proximity
        gradient = tape.gradient(loss, variable) * mutable_tensor * mask_tensor
        optimizer.apply_gradients([(gradient, variable)])
        variable.assign(tf.clip_by_value(variable, -12.0, 12.0) * mutable_tensor + original * (1.0 - mutable_tensor))
        if float(score.numpy()) <= threshold:
            break
    result = variable.numpy()
    final_score = float(model.anomaly_score((variable, mask_tensor, dt_tensor))[0].numpy())
    delta = np.max(np.abs(result - x), axis=(0, 1))
    changed = np.flatnonzero(delta > 1e-3).astype(int).tolist()
    return CounterfactualResult(result, original_score, final_score, changed, final_score <= threshold)

