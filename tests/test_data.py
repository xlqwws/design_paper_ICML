import numpy as np
import pandas as pd

from dlvae_icml.data import RobustMaskedScaler, _frame_to_canonical, clean_family_name


def test_schema_aliases_and_missingness_are_explicit():
    frame = pd.DataFrame(
        {
            "Flow Duration": [1.0, 2.0],
            "Tot Fwd Pkts": [3.0, np.nan],
            "Label": ["BENIGN", "Attack"],
        }
    )
    loaded = _frame_to_canonical(frame, frame["Label"], "demo", "capture")
    duration = loaded.feature_names.index("duration")
    fwd = loaded.feature_names.index("fwd_packets")
    https = loaded.feature_names.index("https")
    assert loaded.mask[:, duration].tolist() == [1.0, 1.0]
    assert loaded.mask[:, fwd].tolist() == [1.0, 0.0]
    assert loaded.mask[:, https].tolist() == [0.0, 0.0]
    assert loaded.y.tolist() == [0, 1]


def test_scaler_ignores_missing_values():
    x = np.asarray([[1.0, 1000.0], [3.0, 2.0]], dtype=np.float32)
    mask = np.asarray([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    scaler = RobustMaskedScaler().fit(x, mask)
    transformed = scaler.transform(x, mask)
    assert transformed[0, 1] == 0.0
    assert np.all(np.isfinite(transformed))


def test_cic_mojibake_family_is_normalized():
    assert clean_family_name("Web Attack ï¿?Brute Force") == "Web Attack - Brute Force"


def test_empty_feature_and_nan_label_rows_are_removed():
    frame = pd.DataFrame({"Flow Duration": [1.0, np.nan], "Label": ["BENIGN", np.nan]})
    loaded = _frame_to_canonical(frame, frame["Label"], "demo", "capture")
    assert len(loaded) == 1
    assert loaded.family.tolist() == ["BENIGN"]
