from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import DatasetSpec
from .utils import stable_int


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def clean_family_name(value: str) -> str:
    text = str(value).replace("\ufeff", "").strip()
    # Some CICIDS2017 derivatives contain a corrupted en dash encoded as the
    # visible Latin-1 sequence "ï¿?" (or "ï¿½").  Normalize only that marker;
    # retain the semantic label words verbatim.
    text = re.sub(r"\u00ef\u00bf.", "-", text)
    text = re.sub(r"\s*[-–—]+\s*", " - ", text)
    return re.sub(r"\s+", " ", text).strip()


# A semantic, explicitly missing-aware schema.  Aliases cover CICFlowMeter's
# spelling changes and CIC-IoT-2023's aggregate fields; unavailable coordinates
# stay masked and are never silently interpreted as measured zeros.
FEATURE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "duration": ("flowduration", "duration"),
    "protocol": ("protocol", "protocoltype"),
    "header_length": ("headerlength", "fwdheaderlength", "fwdheaderlen"),
    "ttl": ("timetolive", "ttl"),
    "flow_rate": ("rate", "flowpacketss", "flowpktspersec"),
    "byte_rate": ("flowbytess", "flowbytespersec"),
    "fwd_packets": ("totalfwdpackets", "totalfwdpacket", "totfwdpkts"),
    "bwd_packets": ("totalbackwardpackets", "totalbwdpackets", "totbwdpkts"),
    "fwd_bytes": ("totallengthoffwdpackets", "totallengthoffwdpacket", "totlenfwdpkts"),
    "bwd_bytes": ("totallengthofbwdpackets", "totallengthofbwdpacket", "totlenbwdpkts"),
    "packet_min": ("minpacketlength", "packetlengthmin", "pktlenmin", "min"),
    "packet_max": ("maxpacketlength", "packetlengthmax", "pktlenmax", "max"),
    "packet_mean": ("packetlengthmean", "pktlenmean", "avg", "averagepacketsize", "pktsizeavg"),
    "packet_std": ("packetlengthstd", "pktlenstd", "std"),
    "packet_variance": ("packetlengthvariance", "pktlenvar", "variance"),
    "fwd_len_min": ("fwdpacketlengthmin", "fwdpktlenmin"),
    "fwd_len_max": ("fwdpacketlengthmax", "fwdpktlenmax"),
    "fwd_len_mean": ("fwdpacketlengthmean", "fwdpktlenmean", "fwdsegmentsizeavg"),
    "fwd_len_std": ("fwdpacketlengthstd", "fwdpktlenstd"),
    "bwd_len_min": ("bwdpacketlengthmin", "bwdpktlenmin"),
    "bwd_len_max": ("bwdpacketlengthmax", "bwdpktlenmax"),
    "bwd_len_mean": ("bwdpacketlengthmean", "bwdpktlenmean", "bwdsegmentsizeavg"),
    "bwd_len_std": ("bwdpacketlengthstd", "bwdpktlenstd"),
    "iat_mean": ("flowiatmean", "iat"),
    "iat_std": ("flowiatstd",),
    "iat_min": ("flowiatmin",),
    "iat_max": ("flowiatmax",),
    "fwd_iat_mean": ("fwdiatmean",),
    "bwd_iat_mean": ("bwdiatmean",),
    "active_mean": ("activemean",),
    "active_std": ("activestd",),
    "idle_mean": ("idlemean",),
    "idle_std": ("idlestd",),
    "fin": ("finflagcount", "finflagcnt", "finflagnumber", "fincount"),
    "syn": ("synflagcount", "synflagcnt", "synflagnumber", "syncount"),
    "rst": ("rstflagcount", "rstflagcnt", "rstflagnumber", "rstcount"),
    "psh": ("pshflagcount", "pshflagcnt", "pshflagnumber"),
    "ack": ("ackflagcount", "ackflagcnt", "ackflagnumber", "ackcount"),
    "urg": ("urgflagcount", "urgflagcnt", "urgflagnumber"),
    "ece": ("eceflagcount", "eceflagcnt", "eceflagnumber"),
    "cwr": ("cweflagcount", "cwrflagcount", "cwrflagnumber"),
    "down_up_ratio": ("downupratio",),
    "tcp": ("tcp",),
    "udp": ("udp",),
    "icmp": ("icmp",),
    "http": ("http",),
    "https": ("https",),
    "dns": ("dns",),
    "ssh": ("ssh",),
}
CANONICAL_FEATURES: Tuple[str, ...] = tuple(FEATURE_ALIASES)
BENIGN_NAMES = {"benign", "normal", "0", "benigntraffic"}
UNSW_LABELS = {
    0: "Benign",
    1: "Analysis",
    2: "Backdoor",
    3: "DoS",
    4: "Exploits",
    5: "Fuzzers",
    6: "Generic",
    7: "Reconnaissance",
    8: "Shellcode",
    9: "Worms",
}


@dataclass
class LoadedDataset:
    x: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    family: np.ndarray
    domain: np.ndarray
    group: np.ndarray
    order: np.ndarray
    feature_names: Tuple[str, ...] = CANONICAL_FEATURES

    def __len__(self) -> int:
        return len(self.y)


def _find_label_column(columns: Sequence[str]) -> Optional[str]:
    candidates = {"label", "class", "classification", "attack", "attackcat"}
    for column in columns:
        if normalize_name(column) in candidates:
            return column
    return None


def _choose_encoding(path: Path) -> str:
    # The CIC derivatives in this workspace have ASCII headers but may contain
    # isolated non-UTF8 bytes much later in a file, so header-only detection is
    # unsafe.  Latin-1 is lossless at the byte level; all protocol feature names
    # and documented attack labels used by the four adapters are ASCII.
    return "latin1"


def _bounded_family_sample(frame: pd.DataFrame, label_col: str, cap: int, seed: int) -> pd.DataFrame:
    if len(frame) <= cap:
        return frame
    bounded_seed = int(seed) % (2**32 - 1)
    return frame.sample(n=cap, random_state=bounded_seed, replace=False).sort_index()


def _read_embedded_csv(
    path: Path, cap: int, seed: int, default_label: Optional[str] = None
) -> pd.DataFrame:
    encoding = _choose_encoding(path)
    retained: Dict[str, pd.DataFrame] = {}
    row_offset = 0
    rng = np.random.default_rng(int(seed) % (2**32 - 1))
    for chunk in pd.read_csv(path, chunksize=65_536, low_memory=False, encoding=encoding):
        label_col = _find_label_column(chunk.columns)
        if label_col is None:
            if default_label is None:
                raise ValueError(f"No label column found in {path}")
            chunk = chunk.copy()
            chunk["__label__"] = default_label
            label_col = "__label__"
        chunk = chunk.copy()
        chunk["__order__"] = np.arange(row_offset, row_offset + len(chunk), dtype=np.int64)
        chunk["__priority__"] = rng.random(len(chunk))
        row_offset += len(chunk)
        for family, part in chunk.groupby(label_col, dropna=False, sort=False):
            key = str(family)
            merged = pd.concat([retained[key], part], ignore_index=True) if key in retained else part
            retained[key] = merged.nsmallest(cap, "__priority__").sort_values("__order__")
    if not retained:
        raise ValueError(f"Dataset is empty: {path}")
    return pd.concat(retained.values(), ignore_index=True)


def _frame_to_canonical(
    frame: pd.DataFrame,
    labels: Sequence[str],
    dataset_name: str,
    group_name: str,
) -> LoadedDataset:
    normalized = {normalize_name(column): column for column in frame.columns}
    values = np.zeros((len(frame), len(CANONICAL_FEATURES)), dtype=np.float32)
    mask = np.zeros_like(values, dtype=np.float32)
    for index, canonical in enumerate(CANONICAL_FEATURES):
        source = next((normalized[alias] for alias in FEATURE_ALIASES[canonical] if alias in normalized), None)
        if source is None:
            continue
        numeric = pd.to_numeric(frame[source], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(numeric)
        values[finite, index] = numeric[finite].astype(np.float32)
        mask[finite, index] = 1.0
    families = np.asarray([clean_family_name(item) for item in labels], dtype=object)
    valid_label = np.asarray(
        [normalize_name(item) not in {"", "nan", "none", "null"} for item in families], dtype=bool
    )
    valid = valid_label & (np.sum(mask, axis=1) > 0)
    values = values[valid]
    mask = mask[valid]
    families = families[valid]
    y = np.asarray([0 if normalize_name(item) in BENIGN_NAMES else 1 for item in families], dtype=np.int64)
    order = (
        pd.to_numeric(frame["__order__"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)[valid]
        if "__order__" in frame
        else np.arange(len(frame), dtype=np.int64)[valid]
    )
    return LoadedDataset(
        x=values,
        mask=mask,
        y=y,
        family=families,
        domain=np.full(len(families), dataset_name, dtype=object),
        group=np.full(len(families), group_name, dtype=object),
        order=order,
    )


def _load_cic_directory(spec: DatasetSpec) -> LoadedDataset:
    root = Path(spec.path)
    if spec.include_files:
        files = [root / name for name in spec.include_files]
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Configured CSV files do not exist: {missing}")
    else:
        files = sorted(root.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files under {root}")
    parts: List[LoadedDataset] = []
    for file_index, path in enumerate(files):
        inferred_family = re.sub(r"(?:\d+)?\.pcap$", "", path.stem, flags=re.IGNORECASE).rstrip("-_")
        frame = _read_embedded_csv(
            path,
            spec.max_rows_per_family,
            stable_int(spec.name) + file_index,
            default_label=inferred_family,
        )
        label_col = _find_label_column(frame.columns)
        if label_col is None:
            # CIC-IoT-2023 encodes the attack family in each filename.
            labels = np.full(len(frame), inferred_family, dtype=object)
        else:
            labels = frame[label_col].astype(str).to_numpy()
        parts.append(_frame_to_canonical(frame, labels, spec.name, path.stem))
    return concatenate(parts)


def _load_single_embedded(spec: DatasetSpec) -> LoadedDataset:
    path = Path(spec.path)
    frame = _read_embedded_csv(path, spec.max_rows_per_family, stable_int(spec.name))
    label_col = _find_label_column(frame.columns)
    if label_col is None:
        raise ValueError(f"No label column in {path}")
    return _frame_to_canonical(frame, frame[label_col].astype(str), spec.name, path.stem)


def _load_unsw(spec: DatasetSpec) -> LoadedDataset:
    data_path = Path(spec.path)
    if data_path.is_dir():
        data_path = data_path / "Data.csv"
    label_path = Path(spec.label_path) if spec.label_path else data_path.with_name("Label.csv")
    retained: Dict[str, pd.DataFrame] = {}
    rng = np.random.default_rng(stable_int(spec.name))
    row_offset = 0
    feature_reader = pd.read_csv(data_path, chunksize=65_536, low_memory=False, encoding="latin1")
    label_reader = pd.read_csv(label_path, chunksize=65_536, low_memory=False, encoding="latin1")
    for frame, label_frame in zip_longest(feature_reader, label_reader):
        if frame is None or label_frame is None:
            raise ValueError("UNSW feature/label file length mismatch")
        if len(frame) != len(label_frame):
            raise ValueError("UNSW feature/label chunk length mismatch")
        raw = pd.to_numeric(label_frame.iloc[:, 0], errors="raise").astype(int).to_numpy()
        labels = np.asarray(
            [UNSW_LABELS.get(int(item), f"Unknown-{item}") for item in raw], dtype=object
        )
        frame = frame.copy()
        frame["__label__"] = labels
        frame["__order__"] = np.arange(row_offset, row_offset + len(frame), dtype=np.int64)
        frame["__priority__"] = rng.random(len(frame))
        row_offset += len(frame)
        for family, part in frame.groupby("__label__", sort=False):
            key = str(family)
            merged = pd.concat([retained[key], part], ignore_index=True) if key in retained else part
            retained[key] = merged.nsmallest(spec.max_rows_per_family, "__priority__").sort_values(
                "__order__"
            )
    if not retained:
        raise ValueError(f"Dataset is empty: {data_path}")
    sampled = pd.concat(retained.values(), ignore_index=True)
    return _frame_to_canonical(sampled, sampled["__label__"], spec.name, data_path.stem)


def make_synthetic_dataset(name: str = "synthetic", seed: int = 11, rows: int = 4_000) -> LoadedDataset:
    rng = np.random.default_rng(seed)
    features = len(CANONICAL_FEATURES)
    time = np.arange(rows, dtype=np.float32)
    family = np.full(rows, "Benign", dtype=object)
    family[rows // 2 : 3 * rows // 4] = "ShiftAttack"
    family[3 * rows // 4 :] = "BurstAttack"
    y = (family != "Benign").astype(np.int64)
    x = rng.normal(0.0, 0.6, size=(rows, features)).astype(np.float32)
    x[:, 0] += np.sin(time / 30.0)
    x[:, 4] += np.cos(time / 17.0)
    x[family == "ShiftAttack", :6] += 2.5
    x[family == "BurstAttack", 10:18] += rng.normal(0, 3.0, size=((family == "BurstAttack").sum(), 8))
    mask = (rng.uniform(size=x.shape) > 0.05).astype(np.float32)
    x *= mask
    return LoadedDataset(
        x=x,
        mask=mask,
        y=y,
        family=family,
        domain=np.full(rows, name, dtype=object),
        group=np.asarray([f"capture-{index // 500}" for index in range(rows)], dtype=object),
        order=np.arange(rows, dtype=np.int64),
    )


def _load_generic_npz(spec: DatasetSpec) -> LoadedDataset:
    archive = np.load(spec.path, allow_pickle=True)
    if "x" not in archive or "y" not in archive:
        raise ValueError("Generic NPZ requires arrays named 'x' and 'y'")
    x = np.asarray(archive["x"], dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("Generic NPZ x must have shape [records, features]")
    y = np.asarray(archive["y"], dtype=np.int64).reshape(-1)
    if len(x) != len(y):
        raise ValueError("Generic NPZ x/y length mismatch")
    finite = np.isfinite(x)
    mask = np.asarray(archive["mask"], dtype=np.float32) if "mask" in archive else finite.astype(np.float32)
    x = np.where(finite, x, 0.0).astype(np.float32)
    family = (
        np.asarray(archive["family"], dtype=object)
        if "family" in archive
        else np.where(y == 0, "Benign", "Anomaly").astype(object)
    )
    domain = (
        np.asarray(archive["domain"], dtype=object)
        if "domain" in archive
        else np.full(len(x), spec.name, dtype=object)
    )
    group = (
        np.asarray(archive["group"], dtype=object)
        if "group" in archive
        else np.full(len(x), "sequence-0", dtype=object)
    )
    order = (
        np.asarray(archive["time"], dtype=np.int64)
        if "time" in archive
        else np.arange(len(x), dtype=np.int64)
    )
    names = (
        tuple(str(item) for item in archive["feature_names"])
        if "feature_names" in archive
        else tuple(f"feature_{index}" for index in range(x.shape[1]))
    )
    return LoadedDataset(x, mask, y, family, domain, group, order, names)


def load_dataset(spec: DatasetSpec) -> LoadedDataset:
    if normalize_name(spec.name) == "synthetic":
        return make_synthetic_dataset(spec.name, rows=max(500, spec.max_rows_per_family))
    normalized = normalize_name(spec.name)
    if Path(spec.path).suffix.lower() == ".npz":
        return _load_generic_npz(spec)
    if "unsw" in normalized:
        return _load_unsw(spec)
    path = Path(spec.path)
    if path.is_dir():
        return _load_cic_directory(spec)
    return _load_single_embedded(spec)


def concatenate(parts: Iterable[LoadedDataset]) -> LoadedDataset:
    items = list(parts)
    if not items:
        raise ValueError("Cannot concatenate an empty dataset list")
    return LoadedDataset(
        x=np.concatenate([item.x for item in items]),
        mask=np.concatenate([item.mask for item in items]),
        y=np.concatenate([item.y for item in items]),
        family=np.concatenate([item.family for item in items]),
        domain=np.concatenate([item.domain for item in items]),
        group=np.concatenate([item.group for item in items]),
        order=np.concatenate([item.order for item in items]),
        feature_names=items[0].feature_names,
    )


class RobustMaskedScaler:
    def __init__(self, clip: float = 12.0):
        self.clip = float(clip)
        self.center_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray, mask: np.ndarray) -> "RobustMaskedScaler":
        center = np.zeros(x.shape[1], dtype=np.float64)
        scale = np.ones(x.shape[1], dtype=np.float64)
        for index in range(x.shape[1]):
            observed = x[mask[:, index] > 0, index].astype(np.float64)
            observed = observed[np.isfinite(observed)]
            if len(observed):
                center[index] = np.median(observed)
                scale[index] = np.percentile(observed, 75) - np.percentile(observed, 25)
        scale[scale < 1e-6] = 1.0
        self.center_ = center.astype(np.float32)
        self.scale_ = scale.astype(np.float32)
        return self

    def transform(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("Scaler has not been fit")
        scaled = (x - self.center_) / self.scale_
        scaled = np.clip(np.nan_to_num(scaled), -self.clip, self.clip)
        return (scaled * mask).astype(np.float32)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("Scaler has not been fit")
        return x * self.scale_ + self.center_
