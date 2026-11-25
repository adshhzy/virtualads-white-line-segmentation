"""Source checkout namespace for legacy tools and the same deployable core."""

from pathlib import Path

_root = Path(__file__).resolve().parents[1]
__path__.extend(str(_root / folder / "white_line") for folder in ("core", "extras"))

from .api import *  # noqa: E402,F403
from .api import __all__, __version__  # noqa: E402,F401
