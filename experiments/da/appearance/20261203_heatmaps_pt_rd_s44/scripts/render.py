"""Run the committed heatmap plan for this model and seed."""
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT.parents[3]))

from scripts.render_da_heatmaps import main

if __name__ == "__main__":
    main(EXPERIMENT / "config.json")
