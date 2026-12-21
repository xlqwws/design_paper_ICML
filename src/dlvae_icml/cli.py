from __future__ import annotations

import argparse
import json
import os

from .config import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Run an ACED-DL-VAE experiment")
    parser.add_argument("--config", required=True, help="Path to a JSON experiment configuration")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    # TensorFlow enumerates devices at import time, so device selection must
    # happen before importing the experiment/model modules.
    if config.train.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from .experiment import run_experiment

    result = run_experiment(config)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
