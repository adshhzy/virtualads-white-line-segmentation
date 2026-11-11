"""Replay calibrated full frames through the three target-region segmenter."""

from pathlib import Path as _ScriptPath
import sys as _script_sys

_SCRIPT_ROOT = _ScriptPath(__file__).resolve().parents[2]
if str(_SCRIPT_ROOT) not in _script_sys.path:
    _script_sys.path.insert(0, str(_SCRIPT_ROOT))


from experiments.evaluation.evaluate_calibrated import main


if __name__ == "__main__":
    raise SystemExit(main())
