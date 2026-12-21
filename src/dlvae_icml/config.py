from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DatasetSpec:
    name: str
    path: str
    label_path: Optional[str] = None
    max_rows_per_family: int = 20_000
    include_files: Optional[List[str]] = None


@dataclass
class DataConfig:
    datasets: List[DatasetSpec] = field(default_factory=list)
    protocol: str = "leave_one_family_out"
    holdout_family: Optional[str] = None
    test_dataset: Optional[str] = None
    window_size: int = 8
    window_stride: int = 4
    train_fraction: float = 0.60
    calibration_fraction: float = 0.20
    clip_value: float = 12.0
    seed: int = 11
    deduplicate_across_splits: bool = True


@dataclass
class ModelConfig:
    hidden_dim: int = 96
    latent_dim: int = 24
    prior_components: int = 4
    dropout: float = 0.10
    min_scale: float = 0.03
    student_df: float = 4.0
    prior_score_weight: float = 0.15
    beta_kl: float = 0.01
    consistency_weight: float = 0.10
    domain_weight: float = 0.05
    smoothness_weight: float = 0.02
    ranking_weight: float = 0.25
    ranking_margin: float = 1.0
    corruption_rate: float = 0.15
    encoder_type: str = "liquid"
    likelihood: str = "student_t"


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    patience: int = 8
    min_delta: float = 1e-4
    gradient_clip_norm: float = 5.0
    seed: int = 11
    device: str = "auto"


@dataclass
class EvalConfig:
    alpha: float = 0.01
    bootstrap_repeats: int = 1_000
    explanation_examples: int = 32
    counterfactual_steps: int = 200
    counterfactual_learning_rate: float = 0.03
    run_baselines: bool = True
    baseline_max_train: int = 20_000
    legacy_epochs: int = 20
    min_calibration_windows: int = 100
    require_both_test_classes: bool = True
    stress_missing_rates: List[float] = field(default_factory=lambda: [0.1, 0.3, 0.5])
    stress_noise_std: List[float] = field(default_factory=lambda: [0.1, 0.3])
    inference_repeats: int = 20


@dataclass
class ExperimentConfig:
    experiment_name: str = "aced_dlvae"
    output_dir: str = "runs/aced_dlvae"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _update_dataclass(instance: Any, values: Dict[str, Any]) -> Any:
    valid = {item.name: item for item in fields(instance)}
    unknown = sorted(set(values) - set(valid))
    if unknown:
        raise ValueError(f"Unknown configuration keys for {type(instance).__name__}: {unknown}")
    for key, value in values.items():
        current = getattr(instance, key)
        if key == "datasets":
            setattr(instance, key, [DatasetSpec(**entry) for entry in value])
        elif is_dataclass(current) and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            setattr(instance, key, value)
    return instance


def load_config(path: str) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    config = _update_dataclass(ExperimentConfig(), values)
    validate_config(config)
    return config


def validate_config(config: ExperimentConfig) -> None:
    if config.data.protocol not in {"chronological", "leave_one_family_out", "cross_dataset"}:
        raise ValueError(f"Unsupported protocol: {config.data.protocol}")
    if not 0.0 < config.data.train_fraction < 1.0:
        raise ValueError("train_fraction must be in (0, 1)")
    if not 0.0 < config.data.calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be in (0, 1)")
    if config.data.train_fraction + config.data.calibration_fraction >= 1.0:
        raise ValueError("train_fraction + calibration_fraction must be less than 1")
    if config.data.window_size < 1 or config.data.window_stride < 1:
        raise ValueError("window_size and window_stride must be positive")
    if config.data.protocol == "cross_dataset" and not config.data.test_dataset:
        raise ValueError("cross_dataset requires data.test_dataset")
    if not 0.0 < config.evaluation.alpha < 1.0:
        raise ValueError("evaluation.alpha must be in (0, 1)")
    if config.model.encoder_type not in {"liquid", "gru"}:
        raise ValueError("model.encoder_type must be 'liquid' or 'gru'")
    if config.model.likelihood not in {"student_t", "gaussian"}:
        raise ValueError("model.likelihood must be 'student_t' or 'gaussian'")
    if config.train.device not in {"auto", "cpu", "gpu"}:
        raise ValueError("train.device must be 'auto', 'cpu', or 'gpu'")


def save_config(config: ExperimentConfig, path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2, ensure_ascii=False)
