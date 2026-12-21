import numpy as np

from dlvae_icml.data import make_synthetic_dataset
from dlvae_icml.splits import decontaminate_split, make_split, make_windows


def test_holdout_family_never_enters_training_or_calibration():
    data = make_synthetic_dataset(rows=2000)
    split = make_split(data, "leave_one_family_out", 0.6, 0.2, holdout_family="BurstAttack")
    assert not np.any(data.family[split.train] == "BurstAttack")
    assert np.all(data.y[split.calibration] == 0)
    assert not np.intersect1d(split.train, split.test).size


def test_windows_do_not_cross_split_or_capture():
    data = make_synthetic_dataset(rows=1000)
    split = make_split(data, "chronological", 0.6, 0.2)
    windows = make_windows(data, split.train, window_size=8, stride=4)
    assert set(windows.end_index).issubset(set(split.train))
    assert windows.x.shape[1:] == (8, len(data.feature_names))


def test_decontamination_removes_cross_split_duplicates():
    data = make_synthetic_dataset(rows=1000)
    split = make_split(data, "chronological", 0.6, 0.2)
    data.x[split.test[0]] = data.x[split.train[0]]
    data.mask[split.test[0]] = data.mask[split.train[0]]
    cleaned, report = decontaminate_split(data, split)
    assert split.test[0] not in cleaned.test
    assert report["removed_from_test"] >= 1
