from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[5]
sys.path.insert(0, str(ROOT))

from scripts.insplad_rdpp_score import main


if __name__ == "__main__":
    main(SCRIPT.parents[1], ROOT)
