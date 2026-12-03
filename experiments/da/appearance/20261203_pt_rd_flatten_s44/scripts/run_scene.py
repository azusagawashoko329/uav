#!/usr/bin/env python3
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT.parents[3]))

from scripts.da_publication_scene import main

if __name__ == "__main__":
    main(default_experiment=EXPERIMENT)
