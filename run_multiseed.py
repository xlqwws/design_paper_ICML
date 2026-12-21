from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", default="11,22,33,44,55")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    with Path(args.config).open("r", encoding="utf-8") as handle:
        base = json.load(handle)
    for seed in [int(item) for item in args.seeds.split(",") if item.strip()]:
        config = json.loads(json.dumps(base))
        config.setdefault("data", {})["seed"] = seed
        config.setdefault("train", {})["seed"] = seed
        config["output_dir"] = str(Path(base["output_dir"]) / f"seed_{seed}")
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as handle:
            json.dump(config, handle, indent=2, ensure_ascii=False)
            temporary = handle.name
        command = [sys.executable, str(project / "scripts" / "run_experiment.py"), "--config", temporary]
        subprocess.run(command, cwd=project, check=True)


if __name__ == "__main__":
    main()

