import numpy as np

from dlvae_icml.calibration import ConformalCalibrator


def test_conformal_rank_and_p_values():
    scores = np.arange(1.0, 101.0)
    calibrator = ConformalCalibrator(alpha=0.05).fit(scores)
    assert calibrator.threshold_ == 96.0
    assert calibrator.predict(np.asarray([96.0, 97.0])).tolist() == [0, 1]
    p = calibrator.p_values(np.asarray([101.0, 1.0]))
    assert np.allclose(p, [1.0 / 101.0, 1.0])

