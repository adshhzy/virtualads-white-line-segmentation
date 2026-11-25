"""Shared ROI/frame result contracts without visibility-pipeline dependencies."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .observations import LineGeometry


@dataclass
class CalibratedRegionResult:
    region_id: str
    bbox: tuple | None
    status: str
    projected_endpoints: np.ndarray | None
    geometry: LineGeometry | None
    geometry_band: np.ndarray | None
    visible_mask: np.ndarray | None
    visible_confidence: np.ndarray | None
    search_band: np.ndarray | None
    target_extent: np.ndarray | None
    diagnostics: dict
    timings_ms: dict



@dataclass
class CalibratedFrameResult:
    frame_id: int
    timestamp_ms: float
    scene_id: str
    frame_shape: tuple
    regions: list[CalibratedRegionResult]
    timings_ms: dict
    diagnostics: dict

    def compose_full_frame_mask(self, shape=None):
        """Allocate one optional full-frame union; ROI masks remain independent."""
        shape = self.frame_shape[:2] if shape is None else tuple(shape[:2])
        if tuple(shape) != tuple(self.frame_shape[:2]):
            raise ValueError('Composition shape must match the original frame')
        mask = np.zeros(shape, np.uint8)
        for region in self.regions:
            if region.bbox is None or region.visible_mask is None:
                continue
            x0, y0, x1, y1 = region.bbox
            np.maximum(mask[y0:y1, x0:x1], region.visible_mask,
                       out=mask[y0:y1, x0:x1])
        return mask
