#!/usr/bin/env python3
"""Run the full folder pipeline from a Python virtual environment."""
import os
from pathlib import Path
import sys

from deeproot.cli import main


if __name__ == "__main__":
    models = os.environ.get("DEEPROOT_MODELS", str(Path(__file__).resolve().parent / "models"))
    main(["pipeline", "--model-dir", models, *sys.argv[1:]])
