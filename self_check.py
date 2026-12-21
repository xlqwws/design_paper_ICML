from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np  # noqa: E402

from dlvae_icml.calibration import ConformalCalibrator  # noqa: E402
from dlvae_icml.config import ModelConfig  # noqa: E402
from dlvae_icml.data import RobustMaskedScaler, make_synthetic_dataset  # noqa: E402
from dlvae_icml.splits import make_split, make_windows  # noqa: E402


def main() -> None:
    scores = np.arange(1.0, 101.0)
    calibrator = ConformalCalibrator(0.05).fit(scores)
    assert calibrator.threshold_ == 96.0
    assert calibrator.predict(np.asarray([96.0, 97.0])).tolist() == [0, 1]

    data = make_synthetic_dataset(rows=2_000)
    split = make_split(data, "leave_one_family_out", 0.6, 0.2, holdout_family="BurstAttack")
    assert not np.any(data.family[split.train] == "BurstAttack")
    assert np.all(data.y[split.calibration] == 0)
    assert not np.intersect1d(split.train, split.test).size
    windows = make_windows(data, split.train, window_size=8, stride=4)
    assert set(windows.end_index).issubset(set(split.train))

    scaler = RobustMaskedScaler().fit(data.x[split.train], data.mask[split.train])
    assert np.all(np.isfinite(scaler.transform(data.x, data.mask)))

    import tensorflow as tf

    from dlvae_icml.model import ACEDDLVAE

    for encoder_type in ("liquid", "gru"):
        config = ModelConfig(
            hidden_dim=12, latent_dim=4, prior_components=2, encoder_type=encoder_type
        )
        model = ACEDDLVAE(feature_dim=7, window_size=5, config=config)
        x = tf.ones((3, 5, 7), dtype=tf.float32)
        mask = tf.ones_like(x)
        delta_t = tf.ones((3, 5, 1), dtype=tf.float32)
        score, evidence = model.score_with_contributions((x, mask, delta_t))
        assert tuple(score.shape) == (3,)
        assert tuple(evidence.shape) == (3, 7)
        assert np.all(np.isfinite(score.numpy()))
        assert np.allclose(score.numpy(), evidence.numpy().sum(axis=1), atol=1e-5)
    print("SELF_CHECK_OK")


if __name__ == "__main__":
    main()
