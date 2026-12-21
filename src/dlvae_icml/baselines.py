from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from .calibration import ConformalCalibrator
from .metrics import detection_metrics
from .model import LegacyDLVAE
from .splits import WindowedData


def _last_step(data: WindowedData) -> Tuple[np.ndarray, np.ndarray]:
    x = data.x[:, -1, :]
    mask = data.mask[:, -1, :]
    return np.concatenate([x * mask, mask], axis=1).astype(np.float32), mask


def _evaluate_scores(
    calibration_score: np.ndarray,
    test_score: np.ndarray,
    y: np.ndarray,
    alpha: float,
) -> Dict[str, float]:
    calibrator = ConformalCalibrator(alpha).fit(calibration_score)
    prediction = calibrator.predict(test_score)
    metrics = detection_metrics(y, test_score, prediction)
    metrics["threshold"] = float(calibrator.threshold_)
    return metrics


def evaluate_classical_baselines(
    train: WindowedData,
    calibration: WindowedData,
    test: WindowedData,
    alpha: float,
    max_train: int = 20_000,
    seed: int = 11,
) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    train_x, _train_mask = _last_step(train)
    calibration_x, _calibration_mask = _last_step(calibration)
    test_x, _test_mask = _last_step(test)
    benign = np.flatnonzero(train.y == 0)
    if len(benign) > max_train:
        benign = rng.choice(benign, max_train, replace=False)
    fit_x = train_x[benign]
    results: Dict[str, Dict[str, float]] = {}

    isolation = IsolationForest(
        n_estimators=300,
        max_samples="auto",
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    ).fit(fit_x)
    results["isolation_forest"] = _evaluate_scores(
        -isolation.score_samples(calibration_x),
        -isolation.score_samples(test_x),
        test.y,
        alpha,
    )

    components = max(1, min(16, fit_x.shape[1] - 1, len(fit_x) - 1))
    pca = PCA(n_components=components, random_state=seed).fit(fit_x)

    def pca_score(values: np.ndarray) -> np.ndarray:
        reconstruction = pca.inverse_transform(pca.transform(values))
        return np.mean(np.square(values - reconstruction), axis=1)

    results["pca_reconstruction"] = _evaluate_scores(
        pca_score(calibration_x), pca_score(test_x), test.y, alpha
    )

    # Kernel methods are quadratic in the number of fit records.  The explicit
    # cap is part of the protocol and is reported, not silently data-dependent.
    svm_fit = fit_x if len(fit_x) <= 8_000 else fit_x[rng.choice(len(fit_x), 8_000, replace=False)]
    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=min(0.1, max(alpha, 1e-3))).fit(svm_fit)
    results["one_class_svm"] = _evaluate_scores(
        -ocsvm.decision_function(calibration_x),
        -ocsvm.decision_function(test_x),
        test.y,
        alpha,
    )
    for value in results.values():
        value["fit_windows"] = float(len(fit_x))
    return results


def evaluate_legacy_dlvae(
    train: WindowedData,
    calibration: WindowedData,
    test: WindowedData,
    alpha: float,
    epochs: int = 20,
    batch_size: int = 256,
    seed: int = 11,
) -> Dict[str, float]:
    import tensorflow as tf

    if hasattr(tf.keras.utils, "set_random_seed"):
        tf.keras.utils.set_random_seed(seed)
    else:
        tf.random.set_seed(seed)
    benign = np.flatnonzero(train.y == 0)
    model = LegacyDLVAE(train.x.shape[-1])
    optimizer = tf.keras.optimizers.Adam(3e-4)
    rng = np.random.default_rng(seed)
    for _epoch in range(epochs):
        rng.shuffle(benign)
        for start in range(0, len(benign), batch_size):
            idx = benign[start : start + batch_size]
            x = tf.convert_to_tensor(train.x[idx], dtype=tf.float32)
            mask = tf.convert_to_tensor(train.mask[idx, -1, :], dtype=tf.float32)
            target = x[:, -1, :]
            with tf.GradientTape() as tape:
                reconstruction, mean, log_var = model(x, training=True)
                reconstruction_loss = tf.reduce_mean(
                    tf.reduce_sum(tf.math.log(tf.cosh(target - reconstruction) + 1e-6) * mask, axis=1)
                    / tf.maximum(tf.reduce_sum(mask, axis=1), 1.0)
                )
                kl = -0.5 * tf.reduce_mean(
                    tf.reduce_sum(1.0 + log_var - tf.square(mean) - tf.exp(log_var), axis=1)
                )
                loss = reconstruction_loss + 0.001 * kl
            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(
                (gradient, variable)
                for gradient, variable in zip(gradients, model.trainable_variables)
                if gradient is not None
            )

    def score(data: WindowedData) -> np.ndarray:
        values = []
        for start in range(0, len(data.y), batch_size):
            stop = min(start + batch_size, len(data.y))
            x = tf.convert_to_tensor(data.x[start:stop], dtype=tf.float32)
            reconstruction, _mean, _log_var = model(x, training=False)
            target = x[:, -1, :]
            mask = tf.convert_to_tensor(data.mask[start:stop, -1, :], dtype=tf.float32)
            loss = tf.reduce_sum(tf.math.log(tf.cosh(target - reconstruction) + 1e-6) * mask, axis=1)
            loss /= tf.maximum(tf.reduce_sum(mask, axis=1), 1.0)
            values.append(loss.numpy())
        return np.concatenate(values)

    result = _evaluate_scores(score(calibration), score(test), test.y, alpha)
    result["fit_windows"] = float(len(benign))
    result["epochs"] = float(epochs)
    return result
