import numpy as np

from dlvae_icml.data import make_synthetic_dataset
from dlvae_icml.evaluation import duplicate_split_audit
from dlvae_icml.splits import make_split
from dlvae_icml.statistics import holm_adjust, paired_sign_flip_test


def test_duplicate_audit_has_fingerprint_and_counts():
    data = make_synthetic_dataset(rows=1000)
    split = make_split(data, "chronological", 0.6, 0.2)
    result = duplicate_split_audit(data, split)
    assert len(result["dataset_fingerprint_sha256"]) == 64
    assert result["unique_train"] > 0


def test_paired_statistics_and_holm():
    result = paired_sign_flip_test([1, 2, 3], [0, 1, 2])
    assert result["mean_paired_difference"] == 1.0
    adjusted = holm_adjust([0.01, 0.04, 0.2])
    assert all(0 <= value <= 1 for value in adjusted)

