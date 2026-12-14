"""Keep archived data and all outputs of a new run separate."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRAPHS = ROOT / "graphs"
SAVED = ROOT / "results"
OUTPUT = ROOT / "output"
RESULTS = OUTPUT / "results"
FIGURES = OUTPUT / "figures"
INPUT = RESULTS if os.environ.get("PLOT_RERUN") == "1" else SAVED
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
