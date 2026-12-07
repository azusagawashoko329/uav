"""Run one category for this fixed InsPLAD model and seed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from scripts.insplad_publication import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1])
