from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from .config import ModelConfig, TrainConfig
from .model import ACEDDLVAE
from .splits import WindowedData
from .utils import set_global_seed


@dataclass
class TrainingResult:
    history: List[Dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_validation_score: float = float("inf")


def _batch(array: np.ndarray, indices: np.ndarray) -> tf.Tensor:
    return tf.convert_to_tensor(array[indices], dtype=tf.float32)


def _domain_moment_penalty(z: tf.Tensor, domain: tf.Tensor) -> tf.Tensor:
    unique = tf.unique(domain).y
    if int(tf.size(unique)) < 2:
        return tf.constant(0.0, dtype=z.dtype)
    moments = []
    for value in unique.numpy().tolist():
        selected = tf.boolean_mask(z, tf.equal(domain, value))
        moments.append((tf.reduce_mean(selected, axis=0), tf.math.reduce_variance(selected, axis=0)))
    penalties = []
    for left in range(len(moments)):
        for right in range(left + 1, len(moments)):
            penalties.append(
                tf.reduce_mean(tf.square(moments[left][0] - moments[right][0]))
                + tf.reduce_mean(tf.square(moments[left][1] - moments[right][1]))
            )
    return tf.add_n(penalties) / float(len(penalties))


def _corrupt(x: tf.Tensor, mask: tf.Tensor, rate: float) -> Tuple[tf.Tensor, tf.Tensor]:
    keep = tf.cast(tf.random.uniform(tf.shape(mask)) >= rate, mask.dtype)
    corrupted_mask = mask * keep
    noise = tf.random.normal(tf.shape(x), stddev=0.05, dtype=x.dtype)
    return (x + noise) * corrupted_mask, corrupted_mask


class Trainer:
    def __init__(self, model: ACEDDLVAE, model_config: ModelConfig, train_config: TrainConfig):
        self.model = model
        self.model_config = model_config
        self.train_config = train_config
        optimizer_class = getattr(tf.keras.optimizers, "AdamW", tf.keras.optimizers.Adam)
        kwargs = {
            "learning_rate": train_config.learning_rate,
            "clipnorm": train_config.gradient_clip_norm,
        }
        if optimizer_class.__name__ == "AdamW":
            kwargs["weight_decay"] = train_config.weight_decay
        self.optimizer = optimizer_class(**kwargs)

    def _train_step(
        self,
        benign: Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor],
        attack: Optional[Tuple[tf.Tensor, tf.Tensor, tf.Tensor]],
        beta: float,
    ) -> Dict[str, float]:
        x_b, mask_b, dt_b, domain_b = benign
        with tf.GradientTape() as tape:
            output = self.model((x_b, mask_b, dt_b), training=True, sample=True)
            observed = tf.maximum(tf.reduce_sum(mask_b, axis=[1, 2]), 1.0)
            reconstruction = tf.reduce_mean(tf.reduce_sum(output["nll"] * mask_b, axis=[1, 2]) / observed)
            kl = tf.reduce_mean(output["kl_mc"] / float(self.model_config.latent_dim))

            corrupt_x, corrupt_mask = _corrupt(x_b, mask_b, self.model_config.corruption_rate)
            corrupt_mean, _log_var, _states = self.model.encode(
                corrupt_x, corrupt_mask, dt_b, training=True
            )
            consistency = tf.reduce_mean(tf.square(output["z_mean"] - corrupt_mean))
            domain = _domain_moment_penalty(output["z_mean"], domain_b)
            state_delta = output["states"][:, 1:, :] - output["states"][:, :-1, :]
            smoothness = tf.cond(tf.shape(state_delta)[1] > 0,
                lambda: tf.reduce_mean(tf.square(state_delta) / (dt_b[:, 1:, :] + 1.0)),
                lambda: tf.constant(0.0, dtype=x_b.dtype))

            ranking = tf.constant(0.0, dtype=x_b.dtype)
            if attack is not None:
                x_a, mask_a, dt_a = attack
                benign_score = tf.reduce_mean(self.model.anomaly_score((x_b, mask_b, dt_b), training=True))
                attack_score = tf.reduce_mean(self.model.anomaly_score((x_a, mask_a, dt_a), training=True))
                ranking = tf.nn.softplus(
                    self.model_config.ranking_margin + benign_score - attack_score
                )

            total = (
                reconstruction
                + beta * kl
                + self.model_config.consistency_weight * consistency
                + self.model_config.domain_weight * domain
                + self.model_config.smoothness_weight * smoothness
                + self.model_config.ranking_weight * ranking
            )
        gradients = tape.gradient(total, self.model.trainable_variables)
        pairs = [(grad, var) for grad, var in zip(gradients, self.model.trainable_variables) if grad is not None]
        self.optimizer.apply_gradients(pairs)
        return {
            "loss": float(total.numpy()),
            "reconstruction": float(reconstruction.numpy()),
            "kl": float(kl.numpy()),
            "consistency": float(consistency.numpy()),
            "domain": float(domain.numpy()),
            "smoothness": float(smoothness.numpy()),
            "ranking": float(ranking.numpy()),
        }

    def score(self, data: WindowedData, batch_size: Optional[int] = None) -> np.ndarray:
        size = batch_size or self.train_config.batch_size
        scores = []
        for start in range(0, len(data.y), size):
            stop = min(start + size, len(data.y))
            score = self.model.anomaly_score(
                (
                    tf.convert_to_tensor(data.x[start:stop], dtype=tf.float32),
                    tf.convert_to_tensor(data.mask[start:stop], dtype=tf.float32),
                    tf.convert_to_tensor(data.delta_t[start:stop], dtype=tf.float32),
                ),
                training=False,
            )
            scores.append(score.numpy())
        return np.concatenate(scores).astype(np.float64)

    def fit(
        self,
        train: WindowedData,
        validation: WindowedData,
        train_domains: np.ndarray,
    ) -> TrainingResult:
        set_global_seed(self.train_config.seed)
        benign_idx = np.flatnonzero(train.y == 0)
        attack_idx = np.flatnonzero(train.y == 1)
        if not len(benign_idx):
            raise ValueError("Training requires benign windows")
        result = TrainingResult()
        best_weights = None
        stale = 0
        rng = np.random.default_rng(self.train_config.seed)

        for epoch in range(self.train_config.epochs):
            rng.shuffle(benign_idx)
            if len(attack_idx):
                rng.shuffle(attack_idx)
            rows: List[Dict[str, float]] = []
            beta = self.model_config.beta_kl * min(1.0, (epoch + 1) / max(1.0, self.train_config.epochs * 0.25))
            for batch_number, start in enumerate(range(0, len(benign_idx), self.train_config.batch_size)):
                b_idx = benign_idx[start : start + self.train_config.batch_size]
                benign = (
                    _batch(train.x, b_idx),
                    _batch(train.mask, b_idx),
                    _batch(train.delta_t, b_idx),
                    tf.convert_to_tensor(train_domains[b_idx], dtype=tf.int32),
                )
                attack = None
                if len(attack_idx):
                    a_start = (batch_number * self.train_config.batch_size) % len(attack_idx)
                    a_idx = np.resize(attack_idx, a_start + len(b_idx))[a_start : a_start + len(b_idx)]
                    attack = (_batch(train.x, a_idx), _batch(train.mask, a_idx), _batch(train.delta_t, a_idx))
                rows.append(self._train_step(benign, attack, beta))

            benign_validation = subset_windows(validation, np.flatnonzero(validation.y == 0))
            validation_score = float(np.mean(self.score(benign_validation)))
            summary = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
            summary.update({"epoch": float(epoch + 1), "beta": float(beta), "validation_score": validation_score})
            result.history.append(summary)
            if validation_score < result.best_validation_score - self.train_config.min_delta:
                result.best_validation_score = validation_score
                result.best_epoch = epoch + 1
                best_weights = self.model.get_weights()
                stale = 0
            else:
                stale += 1
                if stale >= self.train_config.patience:
                    break
        if best_weights is not None:
            self.model.set_weights(best_weights)
        return result


def subset_windows(data: WindowedData, indices: np.ndarray) -> WindowedData:
    return WindowedData(
        x=data.x[indices],
        mask=data.mask[indices],
        delta_t=data.delta_t[indices],
        y=data.y[indices],
        family=data.family[indices],
        domain=data.domain[indices],
        group=data.group[indices],
        end_index=data.end_index[indices],
    )
