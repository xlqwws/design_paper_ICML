from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


ABLATIONS = {
    "full": {},
    "gru_encoder": {"model.encoder_type": "gru"},
    "gaussian_likelihood": {"model.likelihood": "gaussian"},
    "single_gaussian_prior": {"model.prior_components": 1},
    "no_prior_evidence": {"model.prior_score_weight": 0.0},
    "no_consistency": {"model.consistency_weight": 0.0},
    "no_domain_alignment": {"model.domain_weight": 0.0},
    "no_temporal_smoothness": {"model.smoothness_weight": 0.0},
    "unsupervised": {"model.ranking_weight": 0.0},
}


def assign(config, dotted_key, value):
    target = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", default="configs/ablations")
    args = parser.parse_args()
    with Path(args.base).open("r", encoding="utf-8") as handle:
        base = json.load(handle)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, changes in ABLATIONS.items():
        config = copy.deepcopy(base)
        config["experiment_name"] = f"{config.get('experiment_name', 'experiment')}__{name}"
        config["output_dir"] = str(Path(config.get("output_dir", "runs/experiment")).parent / name)
        for key, value in changes.items():
            assign(config, key, value)
        with (output / f"{name}.json").open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

