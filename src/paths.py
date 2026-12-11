"""Repository paths used by every script.

The defaults are the data/, results/ and figures/ folders at the repository root. They can be
overridden with the environment variables PCA_T2_DATA_DIR, PCA_T2_RESULTS_DIR and PCA_T2_FIGURES_DIR.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PCA_T2_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("PCA_T2_RESULTS_DIR", ROOT / "results"))
FIGURES_DIR = Path(os.environ.get("PCA_T2_FIGURES_DIR", ROOT / "figures"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
