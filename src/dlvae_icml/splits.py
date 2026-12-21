from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .data import LoadedDataset, normalize_name


@dataclass
class IndexSplit:
    train: np.ndarray
    calibration: np.ndarray
    test: np.ndarray
    unknown_test: np.ndarray
    holdout_family: Optional[str]


@dataclass
class WindowedData:
    x: np.ndarray
    mask: np.ndarray
    delta_t: np.ndarray
    y: np.ndarray
    family: np.ndarray
    domain: np.ndarray
    group: np.ndarray
    end_index: np.ndarray


def _chronological_parts(indices: np.ndarray, order: np.ndarray, train: float, calibration: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ranked = indices[np.argsort(order[indices], kind="stable")]
    n_train = int(np.floor(len(ranked) * train))
    n_calibration = int(np.floor(len(ranked) * calibration))
    return ranked[:n_train], ranked[n_train : n_train + n_calibration], ranked[n_train + n_calibration :]


def make_split(
    dataset: LoadedDataset,
    protocol: str,
    train_fraction: float,
    calibration_fraction: float,
    holdout_family: Optional[str] = None,
    test_dataset: Optional[str] = None,
) -> IndexSplit:
    train_parts: List[np.ndarray] = []
    calibration_parts: List[np.ndarray] = []
    test_parts: List[np.ndarray] = []

    if protocol == "cross_dataset":
        target = normalize_name(str(test_dataset))
        source_idx = np.flatnonzero([normalize_name(item) != target for item in dataset.domain])
        target_idx = np.flatnonzero([normalize_name(item) == target for item in dataset.domain])
        if not len(source_idx) or not len(target_idx):
            raise ValueError("cross_dataset requires non-empty source and target records")
        # Source data can train the representation.  Target calibration uses only
        # its early benign segment and is kept disjoint from target evaluation.
        train_parts.append(source_idx)
        for group in np.unique(dataset.group[target_idx]):
            idx = target_idx[dataset.group[target_idx] == group]
            _early, calibration, test = _chronological_parts(idx, dataset.order, 0.0, calibration_fraction)
            calibration_parts.append(calibration)
            test_parts.append(test)
    else:
        for group in np.unique(dataset.group):
            idx = np.flatnonzero(dataset.group == group)
            train, calibration, test = _chronological_parts(idx, dataset.order, train_fraction, calibration_fraction)
            train_parts.append(train)
            calibration_parts.append(calibration)
            test_parts.append(test)

    train_idx = np.concatenate(train_parts) if train_parts else np.empty(0, dtype=np.int64)
    calibration_idx = np.concatenate(calibration_parts) if calibration_parts else np.empty(0, dtype=np.int64)
    test_idx = np.concatenate(test_parts) if test_parts else np.empty(0, dtype=np.int64)

    # Calibration is benign-only by construction; no attack label or test score
    # participates in threshold selection.
    calibration_idx = calibration_idx[dataset.y[calibration_idx] == 0]

    if protocol == "leave_one_family_out":
        attack_families = sorted({str(item) for item in dataset.family[dataset.y == 1]})
        if not attack_families:
            raise ValueError("leave_one_family_out requires at least one attack family")
        selected = holdout_family or attack_families[-1]
        held = np.asarray([normalize_name(item) == normalize_name(selected) for item in dataset.family])
        train_idx = train_idx[~held[train_idx]]
        calibration_idx = calibration_idx[~held[calibration_idx]]
        unknown = test_idx[held[test_idx]]
        # Include all held-out-family records in test only if their chronological
        # position belongs to the evaluation segment; this prevents future access.
        holdout_family = selected
    else:
        unknown = test_idx[dataset.y[test_idx] == 1]

    if np.intersect1d(train_idx, calibration_idx).size or np.intersect1d(train_idx, test_idx).size:
        raise AssertionError("split leakage detected")
    if not len(calibration_idx):
        raise ValueError("No benign calibration records remain")
    if not len(test_idx):
        raise ValueError("No test records remain")
    return IndexSplit(train_idx, calibration_idx, test_idx, unknown, holdout_family)


def decontaminate_split(dataset: LoadedDataset, split: IndexSplit) -> Tuple[IndexSplit, Dict[str, int]]:
    joined = np.concatenate(
        [np.round(dataset.x.astype(np.float64), 6), dataset.mask.astype(np.float64)], axis=1
    )
    contiguous = np.ascontiguousarray(joined)
    tokens = contiguous.view(
        np.dtype((np.void, contiguous.dtype.itemsize * contiguous.shape[1]))
    ).ravel()

    train_seen = {bytes(tokens[index]) for index in split.train}
    calibration_keep = np.asarray(
        [index for index in split.calibration if bytes(tokens[index]) not in train_seen], dtype=np.int64
    )
    calibration_seen = {bytes(tokens[index]) for index in calibration_keep}
    test_keep = np.asarray(
        [
            index
            for index in split.test
            if bytes(tokens[index]) not in train_seen and bytes(tokens[index]) not in calibration_seen
        ],
        dtype=np.int64,
    )
    unknown_keep = np.intersect1d(split.unknown_test, test_keep, assume_unique=False)
    cleaned = IndexSplit(
        train=split.train,
        calibration=calibration_keep,
        test=test_keep,
        unknown_test=unknown_keep,
        holdout_family=split.holdout_family,
    )
    report = {
        "removed_from_calibration": int(len(split.calibration) - len(calibration_keep)),
        "removed_from_test": int(len(split.test) - len(test_keep)),
        "remaining_train": int(len(cleaned.train)),
        "remaining_calibration": int(len(cleaned.calibration)),
        "remaining_test": int(len(cleaned.test)),
    }
    return cleaned, report


def make_windows(
    dataset: LoadedDataset,
    indices: Iterable[int],
    window_size: int,
    stride: int,
) -> WindowedData:
    allowed = set(int(item) for item in indices)
    windows_x: List[np.ndarray] = []
    windows_mask: List[np.ndarray] = []
    windows_dt: List[np.ndarray] = []
    labels: List[int] = []
    families: List[str] = []
    domains: List[str] = []
    groups: List[str] = []
    ends: List[int] = []
    for group in np.unique(dataset.group):
        group_idx = np.asarray(
            sorted((item for item in np.flatnonzero(dataset.group == group) if int(item) in allowed), key=lambda item: dataset.order[item]),
            dtype=np.int64,
        )
        if not len(group_idx):
            continue
        # Windows never cross a capture or a split boundary.  Short prefixes are
        # left-padded and explicitly masked so every evaluated record is retained.
        for position in range(0, len(group_idx), stride):
            end = min(position + window_size, len(group_idx))
            start = max(0, end - window_size)
            chosen = group_idx[start:end]
            pad = window_size - len(chosen)
            x = np.pad(dataset.x[chosen], ((pad, 0), (0, 0)))
            mask = np.pad(dataset.mask[chosen], ((pad, 0), (0, 0)))
            dt = np.ones(window_size, dtype=np.float32)
            if len(chosen) > 1:
                gaps = np.diff(dataset.order[chosen]).astype(np.float32)
                dt[pad + 1 :] = np.maximum(gaps, 1.0)
            dt[:pad] = 0.0
            last = int(chosen[-1])
            windows_x.append(x.astype(np.float32))
            windows_mask.append(mask.astype(np.float32))
            windows_dt.append(dt[:, None])
            labels.append(int(dataset.y[last]))
            families.append(str(dataset.family[last]))
            domains.append(str(dataset.domain[last]))
            block = position // max(window_size * 20, 1)
            groups.append(f"{group}::block-{block}")
            ends.append(last)
            if end == len(group_idx):
                break
    if not windows_x:
        raise ValueError("No windows could be constructed")
    return WindowedData(
        x=np.stack(windows_x),
        mask=np.stack(windows_mask),
        delta_t=np.stack(windows_dt),
        y=np.asarray(labels, dtype=np.int64),
        family=np.asarray(families, dtype=object),
        domain=np.asarray(domains, dtype=object),
        group=np.asarray(groups, dtype=object),
        end_index=np.asarray(ends, dtype=np.int64),
    )


def encode_domains(*arrays: WindowedData) -> Tuple[Dict[str, int], List[np.ndarray]]:
    names = sorted({str(value) for array in arrays for value in array.domain})
    mapping = {name: index for index, name in enumerate(names)}
    encoded = [np.asarray([mapping[str(value)] for value in array.domain], dtype=np.int32) for array in arrays]
    return mapping, encoded
