from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT_DIR = ROOT / "Lung-cancer-Prediction-Using-Deep-Learning-main"
SCRIPT_PATH = PROJECT_DIR / "lung_cancer_prediction.py"
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"


def main() -> None:
    if not SCRIPT_PATH.exists():
        raise FileNotFoundError(f"Could not find project script at {SCRIPT_PATH}")

    if VENV_PYTHON.exists() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), str(SCRIPT_PATH), *sys.argv[1:]])

    runpy.run_path(str(SCRIPT_PATH), run_name="__main__")


if __name__ == "__main__":
    main()