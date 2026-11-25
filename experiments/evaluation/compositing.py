"""Reference blend for evaluating already rendered comparison frames."""
import numpy as np

from white_line.protection_compositing import _copy_item, _validate_frames


def composite_reference(original, rendered, protection_alpha):
    """CPU demonstration/reference of the final original-preservation blend.

    ``rendered`` is the otherwise finished ad composite in the same channel
    order as ``original``. uint8 inputs produce uint8 output by truncation,
    matching the renderer's final conversion. float32 inputs keep float32 for
    arithmetic checks before quantization. No colours or geometry are invented.
    """
    _validate_frames(original, rendered)
    height, width = original.shape[:2]
    alpha = _copy_item((0, 0, width, height), protection_alpha, "protection_alpha")["mask"]
    values = (original.astype(np.float32) * alpha[..., None]
              + rendered.astype(np.float32) * (1. - alpha[..., None]))
    if original.dtype == np.uint8 and rendered.dtype == np.uint8:
        return np.clip(values, 0, 255).astype(np.uint8)
    return values
