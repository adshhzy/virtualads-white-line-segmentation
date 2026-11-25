"""Public finite protection types and geometry raster for deployment."""

from .protection_core import (
    ProtectedFrameResult,
    ProtectedRegionResult,
    protection_alpha,
    regions_from_priors,
)

__all__ = [
    "ProtectedFrameResult",
    "ProtectedRegionResult",
    "protection_alpha",
    "regions_from_priors",
]
