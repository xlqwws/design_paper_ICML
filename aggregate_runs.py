from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail-closed aggregation of multi-seed runs")
    parser.add_argument("--root", required=True)
    parser.add_argument("--seeds", default="11,22,33,44,55")
    parser.add_argument("--output", default="aggregate.csv")
    args = parser.parse_args()
    root = Path(args.root)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    rows = []
    for seed in seeds:
        path = root / f"seed_{seed}" / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"Required run is missing: {path}")
        with path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        for scope in ("overall", "held_out_unknown"):
            for metric, value in metrics[scope].items():
                if isinstance(value, (int, float)) and value is not None:
                    rows.append({"seed": seed, "scope": scope, "metric": metric, "value": value})
    frame = pd.DataFrame(rows)
    aggregate = (
        frame.groupby(["scope", "metric"])["value"]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    aggregate["ci95_half_width"] = 1.96 * aggregate["std"] / np.sqrt(aggregate["count"])
    output = root / args.output
    aggregate.to_csv(output, index=False)
    print(output.resolve())


if __name__ == "__main__":
    main()

