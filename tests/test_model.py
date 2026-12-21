import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from dlvae_icml.config import ModelConfig
from dlvae_icml.model import ACEDDLVAE


@pytest.mark.parametrize("encoder_type", ["liquid", "gru"])
def test_model_shapes_and_finite_scores(encoder_type):
    config = ModelConfig(hidden_dim=12, latent_dim=4, prior_components=2, encoder_type=encoder_type)
    model = ACEDDLVAE(feature_dim=7, window_size=5, config=config)
    rng = np.random.default_rng(3)
    x = tf.constant(rng.normal(size=(3, 5, 7)), dtype=tf.float32)
    mask = tf.ones_like(x)
    dt = tf.ones((3, 5, 1), dtype=tf.float32)
    score, evidence = model.score_with_contributions((x, mask, dt))
    assert score.shape == (3,)
    assert evidence.shape == (3, 7)
    assert np.all(np.isfinite(score.numpy()))
    assert np.allclose(score.numpy(), evidence.numpy().sum(axis=1), atol=1e-5)
