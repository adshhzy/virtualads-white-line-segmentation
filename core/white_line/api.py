"""Convenience imports shared by the installed package and source checkout."""

from .full_line import FullLineSegmenter
from .observations import LineGeometry
from .protection_core import ProtectedFrameResult, ProtectedRegionResult
from .protection_compositing import (
    attach_protection,
    composite_ad,
    compose_protection_alpha,
    make_protection_renderer,
    protection_mask_items,
    render_with_protection,
)
from .synchronous_ordering import SynchronousOrderedSegmenter

__version__ = "0.2.0"

__all__ = [
    "FullLineSegmenter",
    "LineGeometry",
    "ProtectedFrameResult",
    "ProtectedRegionResult",
    "SynchronousOrderedSegmenter",
    "attach_protection",
    "composite_ad",
    "compose_protection_alpha",
    "make_protection_renderer",
    "protection_mask_items",
    "render_with_protection",
]
