from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from dlvae_icml.cli import main  # noqa: E402


if __name__ == "__main__":
    main()

