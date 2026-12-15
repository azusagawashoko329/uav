"""Run independently, or share the frozen teacher with sibling experiments."""
from pathlib import Path
import sys
here = Path(__file__).resolve()
sys.path.insert(0, str(here.parents[5]))
from scripts.da_temporal_train import main

if __name__ == '__main__':
    if len(sys.argv) == 2:
        sys.argv.append(str(here.parents[1].relative_to(here.parents[5])))
    main()
