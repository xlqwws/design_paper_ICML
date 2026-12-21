from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .calibration import ConformalCalibrator
from .baselines import evaluate_classical_baselines, evaluate_legacy_dlvae
from .config import ExperimentConfig, save_config
from .data import LoadedDataset, RobustMaskedScaler, concatenate, load_dataset
from .explain import counterfactual_explanation, feature_evidence
from .evaluation import (
    duplicate_split_audit,
    explanation_fidelity,
    inference_profile,
    robustness_stress_test,
)
from .metrics import bootstrap_metric, detection_metrics, family_metrics
from .model import ACEDDLVAE
from .splits import decontaminate_split, encode_domains, make_split, make_windows
from .training import Trainer
from .utils import finite_dict, set_global_seed, write_json


def _dataset_summary(dataset: LoadedDataset) -> Dict[str, Any]:
    observed = dataset.mask.mean(axis=0)
    return {
        "rows": int(len(dataset)),
        "benign_rows": int(np.sum(dataset.y == 0)),
        "attack_rows": int(np.sum(dataset.y == 1)),
        "domains": sorted({str(item) for item in dataset.domain}),
        "groups": int(len(np.unique(dataset.group))),
        "families": {str(name): int(np.sum(dataset.family == name)) for name in np.unique(dataset.family)},
        "feature_observation_rate": {
            name: float(rate) for name, rate in zip(dataset.feature_names, observed)
        },
    }


def _scale_dataset(dataset: LoadedDataset, train_indices: np.ndarray, clip: float):
    benign_train = train_indices[dataset.y[train_indices] == 0]
    if not len(benign_train):
        raise ValueError("No benign training records are available to fit preprocessing")
    scaler = RobustMaskedScaler(clip=clip).fit(dataset.x[benign_train], dataset.mask[benign_train])
    scaled = replace(dataset, x=scaler.transform(dataset.x, dataset.mask))
    return scaled, scaler


def run_experiment(config: ExperimentConfig) -> Dict[str, Any]:
    import tensorflow as tf

    started = time.time()
    set_global_seed(config.train.seed)
    output = Path(config.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    save_config(config, str(output / "resolved_config.json"))

    if not config.data.datasets:
        raise ValueError("At least one dataset must be configured")
    raw = concatenate([load_dataset(spec) for spec in config.data.datasets])
    summary = _dataset_summary(raw)
    write_json(str(output / "data_audit.json"), summary)

    split = make_split(
        raw,
        protocol=config.data.protocol,
        train_fraction=config.data.train_fraction,
        calibration_fraction=config.data.calibration_fraction,
        holdout_family=config.data.holdout_family,
        test_dataset=config.data.test_dataset,
    )
    duplicate_before = duplicate_split_audit(raw, split)
    if config.data.deduplicate_across_splits:
        split, decontamination = decontaminate_split(raw, split)
    else:
        decontamination = {
            "removed_from_calibration": 0,
            "removed_from_test": 0,
            "remaining_train": int(len(split.train)),
            "remaining_calibration": int(len(split.calibration)),
            "remaining_test": int(len(split.test)),
        }
    # Reserve a source-only suffix before scaling or window formation.
    # Exclude feature duplicates of the fitting fold from early stopping as well.
    fit_parts, val_parts = [], []
    for capture in np.unique(raw.group[split.train]):
        ix = split.train[raw.group[split.train] == capture]
        ix = ix[np.argsort(raw.order[ix], kind="stable")]
        benign = np.flatnonzero(raw.y[ix] == 0)
        if len(benign) < 2:
            fit_parts.append(ix)
            continue
        cut = benign[max(1, int(len(benign) * .9))]
        fit_parts.append(ix[:cut])
        val_parts.append(ix[cut:][raw.y[ix[cut:]] == 0])
    if not val_parts:
        raise ValueError("No source validation records")
    inner, _ = decontaminate_split(raw, replace(split, train=np.concatenate(fit_parts),
        calibration=np.concatenate(val_parts), test=np.array([], dtype=np.int64)))
    split = replace(split, train=inner.train)
    validation_idx = inner.calibration
    np.savez(
        output / "split_indices.npz",
        train=split.train,
        validation=validation_idx,
        calibration=split.calibration,
        test=split.test,
        unknown_test=split.unknown_test,
    )
    duplicate_after = duplicate_split_audit(raw, split)
    write_json(
        str(output / "duplicate_audit.json"),
        {"before": duplicate_before, "decontamination": decontamination, "after": duplicate_after},
    )
    data, scaler = _scale_dataset(raw, split.train, config.data.clip_value)
    np.savez(
        output / "preprocessing.npz",
        center=scaler.center_,
        scale=scaler.scale_,
        feature_names=np.asarray(data.feature_names),
    )

    train = make_windows(data, split.train, config.data.window_size, config.data.window_stride)
    validation = make_windows(data, validation_idx, config.data.window_size, config.data.window_stride)
    calibration = make_windows(
        data, split.calibration, config.data.window_size, config.data.window_stride
    )
    test = make_windows(data, split.test, config.data.window_size, config.data.window_stride)
    if len(calibration.y) < config.evaluation.min_calibration_windows:
        raise ValueError(
            f"Calibration has only {len(calibration.y)} windows; "
            f"minimum is {config.evaluation.min_calibration_windows}"
        )
    if config.evaluation.require_both_test_classes and len(np.unique(test.y)) != 2:
        raise ValueError("Test windows must contain both benign and attack classes")
    domain_mapping, encoded = encode_domains(train, calibration, test)
    train_domains, _calibration_domains, _test_domains = encoded

    # A hard audit makes leakage a runtime error rather than a paper-writing promise.
    if split.holdout_family is not None:
        leaked = [
            value
            for value in train.family
            if str(value).strip().lower() == str(split.holdout_family).strip().lower()
        ]
        if leaked:
            raise AssertionError("held-out attack family leaked into training windows")
    if np.any(calibration.y != 0):
        raise AssertionError("attack windows leaked into conformal calibration")

    model = ACEDDLVAE(
        feature_dim=len(data.feature_names),
        window_size=config.data.window_size,
        config=config.model,
        name="aced_dlvae",
    )
    trainer = Trainer(model, config.model, config.train)
    training = trainer.fit(train, validation, train_domains)
    pd.DataFrame(training.history).to_csv(output / "training_history.csv", index=False)
    model.save_weights(output / "best_model.weights.h5")

    calibration_scores = trainer.score(calibration)
    test_scores = trainer.score(test)
    calibrator = ConformalCalibrator(config.evaluation.alpha).fit(calibration_scores)
    prediction = calibrator.predict(test_scores)
    p_values = calibrator.p_values(test_scores)
    pd.DataFrame(
        {
            "end_index": test.end_index,
            "label": test.y,
            "family": test.family,
            "domain": test.domain,
            "score": test_scores,
            "conformal_p": p_values,
            "prediction": prediction,
        }
    ).to_csv(output / "test_predictions.csv", index=False)

    overall = detection_metrics(test.y, test_scores, prediction)
    overall.update(
        bootstrap_metric(
            test.y,
            test_scores,
            repeats=config.evaluation.bootstrap_repeats,
            seed=config.train.seed,
            groups=test.group,
        )
    )
    overall.update(
        {
            "threshold": float(calibrator.threshold_),
            "calibration_n": int(len(calibration_scores)),
            "holdout_family": split.holdout_family,
            "best_epoch": training.best_epoch,
            "best_validation_score": training.best_validation_score,
        }
    )
    by_family = family_metrics(test.y, test_scores, prediction, test.family)
    if split.holdout_family is not None:
        unknown_attack = np.asarray(
            [str(item).strip().lower() == str(split.holdout_family).strip().lower() for item in test.family]
        )
        unknown_idx = np.flatnonzero((test.y == 0) | unknown_attack)
    else:
        unknown_idx = np.arange(len(test.y))
    unknown_metrics = detection_metrics(
        test.y[unknown_idx], test_scores[unknown_idx], prediction[unknown_idx]
    )
    baselines: Dict[str, Dict[str, float]] = {}
    if config.evaluation.run_baselines:
        baselines = evaluate_classical_baselines(
            train,
            calibration,
            test,
            alpha=config.evaluation.alpha,
            max_train=config.evaluation.baseline_max_train,
            seed=config.train.seed,
        )
        if config.evaluation.legacy_epochs > 0:
            baselines["legacy_dlvae"] = evaluate_legacy_dlvae(
                train,
                calibration,
                test,
                alpha=config.evaluation.alpha,
                epochs=config.evaluation.legacy_epochs,
                batch_size=config.train.batch_size,
                seed=config.train.seed,
            )
    write_json(
        str(output / "metrics.json"),
        {
            "overall": finite_dict(overall),
            "held_out_unknown": finite_dict(unknown_metrics),
            "by_family": {key: finite_dict(value) for key, value in by_family.items()},
            "baselines": {key: finite_dict(value) for key, value in baselines.items()},
        },
    )

    flagged = np.flatnonzero(prediction == 1)
    if not len(flagged):
        flagged = np.argsort(test_scores)[::-1]
    chosen = flagged[: config.evaluation.explanation_examples]
    evidence = feature_evidence(
        model,
        test.x[chosen],
        test.mask[chosen],
        test.delta_t[chosen],
        data.feature_names,
    )
    evidence["test_window"] = evidence["sample"].map(
        {index: int(chosen[index]) for index in range(len(chosen))}
    )
    evidence.to_csv(output / "feature_evidence.csv", index=False)
    fidelity = explanation_fidelity(
        model,
        test.x[chosen],
        test.mask[chosen],
        test.delta_t[chosen],
    )
    write_json(str(output / "explanation_fidelity.json"), fidelity)

    counterfactual_rows: List[Dict[str, Any]] = []
    for index in chosen[: min(3, len(chosen))]:
        explanation = counterfactual_explanation(
            model,
            test.x[index : index + 1],
            test.mask[index : index + 1],
            test.delta_t[index : index + 1],
            threshold=float(calibrator.threshold_),
            immutable_features=(1,),  # Protocol is not a meaningful continuous intervention.
            steps=config.evaluation.counterfactual_steps,
            learning_rate=config.evaluation.counterfactual_learning_rate,
        )
        counterfactual_rows.append(
            {
                "test_window": int(index),
                "original_score": explanation.original_score,
                "counterfactual_score": explanation.counterfactual_score,
                "converged": explanation.converged,
                "changed_features": [data.feature_names[item] for item in explanation.changed_features],
            }
        )
    write_json(str(output / "counterfactuals.json"), {"examples": counterfactual_rows})

    stress = robustness_stress_test(
        trainer.score,
        test,
        calibrator,
        missing_rates=config.evaluation.stress_missing_rates,
        noise_std=config.evaluation.stress_noise_std,
        seed=config.train.seed,
    )
    write_json(
        str(output / "robustness_stress.json"),
        {key: finite_dict(value) for key, value in stress.items()},
    )
    efficiency = inference_profile(
        model,
        test,
        repeats=config.evaluation.inference_repeats,
        batch_size=config.train.batch_size,
    )
    write_json(str(output / "efficiency.json"), efficiency)

    manifest = {
        "python": sys.version,
        "tensorflow": tf.__version__,
        "platform": platform.platform(),
        "runtime_seconds": time.time() - started,
        "domain_mapping": domain_mapping,
        "split": {
            "train_records": int(len(split.train)),
            "validation_records": int(len(validation_idx)),
            "calibration_records": int(len(split.calibration)),
            "test_records": int(len(split.test)),
            "train_windows": int(len(train.y)),
            "calibration_windows": int(len(calibration.y)),
            "test_windows": int(len(test.y)),
        },
    }
    write_json(str(output / "run_manifest.json"), manifest)
    return {"output_dir": str(output), "metrics": overall, "manifest": manifest}
