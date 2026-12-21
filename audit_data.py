from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from dlvae_icml.config import load_config  # noqa: E402
from dlvae_icml.data import load_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    for spec in config.data.datasets:
        data = load_dataset(spec)
        print(
            json.dumps(
                {
                    "dataset": spec.name,
                    "rows": len(data),
                    "benign": int(np.sum(data.y == 0)),
                    "attack": int(np.sum(data.y == 1)),
                    "families": {str(name): int(np.sum(data.family == name)) for name in np.unique(data.family)},
                    "observed_features": {
                        name: float(rate) for name, rate in zip(data.feature_names, data.mask.mean(axis=0))
                    },
                },
                indent=2,
                ensure_ascii=True,
            )
        )


if __name__ == "__main__":
    main()
