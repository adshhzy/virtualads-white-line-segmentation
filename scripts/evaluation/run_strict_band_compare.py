"""Replay strict-band protection against a preserved source snapshot."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from experiments.evaluation.evaluate_strict_band import main


if __name__=="__main__":
    raise SystemExit(main())
