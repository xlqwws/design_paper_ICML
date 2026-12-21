from __future__ import annotations

import math
from typing import Dict, Tuple

import tensorflow as tf

from .config import ModelConfig


class LiquidTimeCell(tf.keras.layers.Layer):
    """Input-dependent stable continuous-time recurrence.

    Unlike the legacy implementation, the elapsed time participates directly in
    state decay and this cell is applied to genuine multi-record windows.
    """

    def __init__(self, units: int, min_tau: float = 1e-2, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.min_tau = float(min_tau)
        self.state_size = self.units
        self.output_size = self.units

    def build(self, input_shape):
        feature_dim = int(input_shape[-1]) - 1
        self.input_kernel = self.add_weight(
            name="input_kernel", shape=(feature_dim, self.units), initializer="glorot_uniform"
        )
        self.recurrent_kernel = self.add_weight(
            name="recurrent_kernel", shape=(self.units, self.units), initializer="orthogonal"
        )
        self.bias = self.add_weight(name="bias", shape=(self.units,), initializer="zeros")
        joint_dim = feature_dim + self.units
        self.tau_kernel = self.add_weight(
            name="tau_kernel", shape=(joint_dim, self.units), initializer="glorot_uniform"
        )
        self.tau_bias = self.add_weight(name="tau_bias", shape=(self.units,), initializer="zeros")
        self.gate_kernel = self.add_weight(
            name="gate_kernel", shape=(joint_dim, self.units), initializer="glorot_uniform"
        )
        self.gate_bias = self.add_weight(name="gate_bias", shape=(self.units,), initializer="zeros")
        super().build(input_shape)

    def call(self, inputs, states):
        features = inputs[:, :-1]
        delta_t = tf.maximum(inputs[:, -1:], 0.0)
        previous = states[0]
        joint = tf.concat([features, previous], axis=-1)
        equilibrium = tf.tanh(
            tf.matmul(features, self.input_kernel)
            + tf.matmul(previous, self.recurrent_kernel)
            + self.bias
        )
        gate = tf.sigmoid(tf.matmul(joint, self.gate_kernel) + self.gate_bias)
        target = gate * equilibrium + (1.0 - gate) * previous
        tau = tf.nn.softplus(tf.matmul(joint, self.tau_kernel) + self.tau_bias) + self.min_tau
        decay = tf.exp(-delta_t / tau)
        state = decay * previous + (1.0 - decay) * target
        return state, [state]

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units, "min_tau": self.min_tau})
        return config


class MixtureGaussianPrior(tf.keras.layers.Layer):
    def __init__(self, components: int, latent_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.components = int(components)
        self.latent_dim = int(latent_dim)

    def build(self, _input_shape):
        self.logits = self.add_weight(name="logits", shape=(self.components,), initializer="zeros")
        self.means = self.add_weight(
            name="means", shape=(self.components, self.latent_dim), initializer="random_normal"
        )
        self.log_scales = self.add_weight(
            name="log_scales", shape=(self.components, self.latent_dim), initializer="zeros"
        )
        super().build(_input_shape)

    def log_prob(self, z: tf.Tensor) -> tf.Tensor:
        z = z[:, None, :]
        scales = tf.nn.softplus(self.log_scales)[None, :, :] + 1e-3
        means = self.means[None, :, :]
        component = -0.5 * tf.reduce_sum(
            tf.square((z - means) / scales) + 2.0 * tf.math.log(scales) + math.log(2.0 * math.pi),
            axis=-1,
        )
        return tf.reduce_logsumexp(component + tf.nn.log_softmax(self.logits)[None, :], axis=-1)

    def call(self, z: tf.Tensor) -> tf.Tensor:
        return self.log_prob(z)


def diagonal_normal_log_prob(z: tf.Tensor, mean: tf.Tensor, log_var: tf.Tensor) -> tf.Tensor:
    return -0.5 * tf.reduce_sum(
        math.log(2.0 * math.pi) + log_var + tf.square(z - mean) * tf.exp(-log_var), axis=-1
    )


def student_t_nll(
    target: tf.Tensor,
    location: tf.Tensor,
    raw_scale: tf.Tensor,
    degrees_of_freedom: float,
    min_scale: float,
) -> tf.Tensor:
    scale = tf.nn.softplus(raw_scale) + min_scale
    nu = tf.cast(degrees_of_freedom, target.dtype)
    standardized = (target - location) / scale
    log_prob = (
        tf.math.lgamma((nu + 1.0) / 2.0)
        - tf.math.lgamma(nu / 2.0)
        - 0.5 * tf.math.log(nu * math.pi)
        - tf.math.log(scale)
        - ((nu + 1.0) / 2.0) * tf.math.log1p(tf.square(standardized) / nu)
    )
    return -log_prob


def gaussian_nll(
    target: tf.Tensor, location: tf.Tensor, raw_scale: tf.Tensor, min_scale: float
) -> tf.Tensor:
    scale = tf.nn.softplus(raw_scale) + min_scale
    return 0.5 * tf.square((target - location) / scale) + tf.math.log(scale) + 0.5 * math.log(
        2.0 * math.pi
    )


class ACEDDLVAE(tf.keras.Model):
    """Attributed, conformal, environment-disentangled liquid VAE."""

    def __init__(self, feature_dim: int, window_size: int, config: ModelConfig, **kwargs):
        super().__init__(**kwargs)
        self.feature_dim = int(feature_dim)
        self.window_size = int(window_size)
        self.config = config
        hidden = config.hidden_dim

        self.feature_gate = tf.keras.layers.Dense(feature_dim, activation="sigmoid", name="feature_gate")
        self.input_projection = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(hidden, activation="swish"),
                tf.keras.layers.LayerNormalization(),
                tf.keras.layers.Dropout(config.dropout),
            ],
            name="input_projection",
        )
        if config.encoder_type == "liquid":
            self.encoder_rnn = tf.keras.layers.RNN(
                LiquidTimeCell(hidden, name="liquid_cell"), return_sequences=True, name="liquid_encoder"
            )
        else:
            self.encoder_rnn = tf.keras.layers.GRU(hidden, return_sequences=True, name="gru_encoder")
        self.posterior_mean = tf.keras.layers.Dense(config.latent_dim, name="posterior_mean")
        self.posterior_log_var = tf.keras.layers.Dense(config.latent_dim, name="posterior_log_var")
        self.prior = MixtureGaussianPrior(config.prior_components, config.latent_dim, name="mixture_prior")

        self.decoder_initial = tf.keras.layers.Dense(hidden, activation="tanh", name="decoder_initial")
        self.decoder_projection = tf.keras.layers.Dense(hidden, activation="swish", name="decoder_projection")
        self.decoder_rnn = tf.keras.layers.GRU(hidden, return_sequences=True, name="temporal_decoder")
        self.decoder_location = tf.keras.layers.Dense(feature_dim, name="decoder_location")
        self.decoder_scale = tf.keras.layers.Dense(feature_dim, name="decoder_scale")

    def encode(
        self, x: tf.Tensor, mask: tf.Tensor, delta_t: tf.Tensor, training: bool = False
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        observed = x * mask
        gate_inputs = tf.concat([observed, mask], axis=-1)
        gates = self.feature_gate(gate_inputs)
        projected = self.input_projection(tf.concat([observed * gates, mask], axis=-1), training=training)
        recurrent_inputs = tf.concat([projected, tf.math.log1p(tf.maximum(delta_t, 0.0))], axis=-1)
        states = self.encoder_rnn(recurrent_inputs, training=training)
        valid_steps = tf.cast(tf.reduce_sum(mask, axis=-1) > 0, x.dtype)
        lengths = tf.maximum(tf.reduce_sum(valid_steps, axis=1), 1.0)
        pooled = tf.reduce_sum(states * valid_steps[:, :, None], axis=1) / lengths[:, None]
        mean = self.posterior_mean(pooled)
        log_var = tf.clip_by_value(self.posterior_log_var(pooled), -10.0, 6.0)
        return mean, log_var, states

    @staticmethod
    def reparameterize(mean: tf.Tensor, log_var: tf.Tensor) -> tf.Tensor:
        return mean + tf.exp(0.5 * log_var) * tf.random.normal(tf.shape(mean), dtype=mean.dtype)

    def decode(self, z: tf.Tensor, delta_t: tf.Tensor, training: bool = False) -> Tuple[tf.Tensor, tf.Tensor]:
        time = tf.cumsum(tf.maximum(delta_t, 0.0), axis=1)
        time = time / (tf.reduce_max(time, axis=1, keepdims=True) + 1e-6)
        repeated = tf.repeat(z[:, None, :], repeats=self.window_size, axis=1)
        decoder_input = self.decoder_projection(tf.concat([repeated, time], axis=-1))
        initial = self.decoder_initial(z)
        decoded = self.decoder_rnn(decoder_input, initial_state=initial, training=training)
        return self.decoder_location(decoded), self.decoder_scale(decoded)

    def call(self, inputs, training: bool = False, sample: bool = True) -> Dict[str, tf.Tensor]:
        x, mask, delta_t = inputs
        mean, log_var, states = self.encode(x, mask, delta_t, training=training)
        z = self.reparameterize(mean, log_var) if sample else mean
        location, raw_scale = self.decode(z, delta_t, training=training)
        if self.config.likelihood == "student_t":
            nll = student_t_nll(
                x, location, raw_scale, self.config.student_df, self.config.min_scale
            )
        else:
            nll = gaussian_nll(x, location, raw_scale, self.config.min_scale)
        log_q = diagonal_normal_log_prob(z, mean, log_var)
        log_p = self.prior(z)
        return {
            "z": z,
            "z_mean": mean,
            "z_log_var": log_var,
            "states": states,
            "location": location,
            "raw_scale": raw_scale,
            "nll": nll,
            "kl_mc": log_q - log_p,
            "prior_surprise": -log_p,
        }

    def score_with_contributions(self, inputs, training: bool = False) -> Tuple[tf.Tensor, tf.Tensor]:
        x, mask, delta_t = inputs
        output = self((x, mask, delta_t), training=training, sample=False)
        observed_count = tf.maximum(tf.reduce_sum(mask, axis=[1, 2]), 1.0)
        reconstruction_score = tf.reduce_sum(output["nll"] * mask, axis=[1, 2]) / observed_count
        prior_score = output["prior_surprise"] / float(self.config.latent_dim)
        score = reconstruction_score + self.config.prior_score_weight * prior_score
        contribution = tf.reduce_sum(output["nll"] * mask, axis=1) / observed_count[:, None]
        # Distribute latent evidence over observed features using reconstruction
        # evidence as a transparent responsibility measure.
        positive_evidence = tf.nn.softplus(contribution) * tf.cast(tf.reduce_any(mask > 0, axis=1), x.dtype)
        responsibility = tf.math.divide_no_nan(
            positive_evidence, tf.reduce_sum(positive_evidence, axis=-1, keepdims=True))
        contribution = contribution + responsibility * (
            self.config.prior_score_weight * prior_score[:, None]
        )
        return score, contribution

    def anomaly_score(self, inputs, training: bool = False) -> tf.Tensor:
        return self.score_with_contributions(inputs, training=training)[0]


class LegacyDLVAE(tf.keras.Model):
    """Leakage-free reimplementation of the local length-one RNN baseline.

    It exists for controlled comparisons; it intentionally does not claim that a
    length-one RNN models temporal dynamics.
    """

    def __init__(self, feature_dim: int, hidden_dim: int = 128, latent_dim: int = 32):
        super().__init__(name="legacy_dlvae")
        self.feature_dim = int(feature_dim)
        self.encoder_rnn = tf.keras.layers.SimpleRNN(hidden_dim)
        self.z_mean = tf.keras.layers.Dense(latent_dim)
        self.z_log_var = tf.keras.layers.Dense(latent_dim)
        self.decoder_hidden = tf.keras.layers.Dense(hidden_dim, activation="relu")
        self.decoder = tf.keras.layers.Dense(feature_dim)

    def call(self, x: tf.Tensor, training: bool = False):
        state = self.encoder_rnn(x[:, -1:, :], training=training)
        mean = self.z_mean(state)
        log_var = tf.clip_by_value(self.z_log_var(state), -10.0, 6.0)
        z = ACEDDLVAE.reparameterize(mean, log_var) if training else mean
        reconstruction = self.decoder(self.decoder_hidden(z))
        return reconstruction, mean, log_var
