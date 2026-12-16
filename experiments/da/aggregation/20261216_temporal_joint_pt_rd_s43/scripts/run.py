"""Launch this experiment alone, or supply all sibling paths for the shared queue."""
import sys
from pathlib import Path

here = Path(__file__).resolve()
sys.path.insert(0, str(here.parents[5]))
from scripts.da_temporal_queue import schedule

if __name__ == '__main__':
    paths = [Path(p) for p in sys.argv[2:]] or [here.parents[1].relative_to(here.parents[5])]
    raise SystemExit(schedule(Path(sys.argv[1]).resolve(), paths))
