"""Project three identified pitch segments without discarding their endpoints.

All image points are floating-point coordinates in the full frame.  A crop is
only an observation window: its extra background does not extend the requested
world-space segment.  Projection supplies a prior, never a visible-white mask.
"""

from dataclasses import dataclass, field
import math
from collections.abc import Mapping

import numpy as np

from .field_geometry import DEFAULT_FIELD_SEGMENTS


REGION_IDS = ("center_midline", "left_penalty_front", "right_penalty_front")


@dataclass
class ProjectedRegion:
    """An identified target and its context crop, in full-frame coordinates.

    ``endpoints`` always retains the original projected business segment, even
    when only part of it is in the image.  ``widths`` is its projected physical
    width at those two endpoints.  ``bbox`` is clipped integer xyxy, with an
    exclusive right and bottom.  Unavailable targets retain their identity and
    report ``out_of_frame`` or ``invalid_projection`` instead of disappearing.
    """

    region_id: str
    bbox: tuple[int, int, int, int] | None
    endpoints: np.ndarray | None
    widths: np.ndarray | None
    status: str
    diagnostics: dict = field(default_factory=dict)

    @property
    def original_endpoints(self):
        """Alias emphasizing that crop/visibility clipping never changes them."""
        return self.endpoints


def _homography(matrix, name):
    h = np.asarray(matrix, dtype=np.float64)
    if h.shape != (3, 3) or not np.isfinite(h).all():
        raise ValueError(f"{name} must be a finite (3,3) matrix")
    scale = float(np.max(np.abs(h)))
    if scale == 0:
        raise ValueError(f"{name} must be nonsingular")
    # Normalizing magnitude rather than h[2,2] handles h[2,2] == 0 and preserves
    # equivalent positive/negative homography scales without changing the map.
    h = h / scale
    singular = np.linalg.svd(h, compute_uv=False)
    if singular[-1] <= 1e-12 * singular[0]:
        raise ValueError(f"{name} must be nonsingular and numerically usable")
    return h


def world_to_image_from_camera(K, w2c):
    """Return K [r1 r2 t] for pitch coordinates (X,Y,0), with no axis flip.

    ``w2c`` is a world-to-camera matrix, not a camera-to-world pose.  Coordinates
    and units must match the supplied pitch segments.  A plane homography alone
    does not resolve whether a physically invalid camera pose looks backwards.
    """
    intrinsic = np.asarray(K, dtype=np.float64)
    extrinsic = np.asarray(w2c, dtype=np.float64)
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
        raise ValueError("K must be a finite (3,3) matrix")
    if (extrinsic.shape not in ((3, 4), (4, 4))
            or not np.isfinite(extrinsic).all()):
        raise ValueError("w2c must be finite with shape (3,4) or (4,4)")
    with np.errstate(over="ignore", invalid="ignore"):
        plane = intrinsic @ extrinsic[:3, [0, 1, 3]]
    return _homography(plane, "camera pitch homography")


def camera_plane_homography(previous_world_to_image, current_world_to_image):
    """Return previous-full-frame -> current-full-frame ground-plane motion."""
    previous = _homography(previous_world_to_image, "previous_world_to_image")
    current = _homography(current_world_to_image, "current_world_to_image")
    return _homography(current @ np.linalg.inv(previous), "frame motion")


def project_regions_from_camera(frame_shape, K, w2c, *, min_depth=1e-6, **kwargs):
    """Project regions with physical front-of-camera checks using camera Z.

    Unlike a sign-ambiguous plane H, a supplied world-to-camera transform gives
    a meaningful signed camera depth. A target is rejected conservatively when
    either centre endpoint or any corner of its paint footprint is behind/too
    close to the camera. ``min_depth`` uses the world/camera coordinate units.
    Other keyword arguments are passed to :func:`project_regions` unchanged.
    """
    if not math.isfinite(min_depth) or min_depth <= 0:
        raise ValueError("min_depth must be finite and > 0")
    h = world_to_image_from_camera(K, w2c)
    regions = project_regions(frame_shape, h, **kwargs)
    return _check_camera_depth(regions, w2c, kwargs.get("segments"),
        [float(kwargs.get("physical_line_width", .12))] * 3, min_depth)


def _check_camera_depth(regions, w2c, segments, line_widths, min_depth):
    extrinsic = np.asarray(w2c, dtype=np.float64)
    world_segments = _segments_array(segments)
    for index, (region, world_points, line_width) in enumerate(
            zip(regions, world_segments, line_widths)):
        if not np.isfinite(world_points).all():
            continue
        delta = world_points[1] - world_points[0]
        length = float(np.linalg.norm(delta))
        if length <= 1e-9:
            continue
        offset = .5 * line_width * np.array([-delta[1], delta[0]]) / length
        points = np.vstack((world_points, world_points - offset, world_points + offset))
        with np.errstate(over="ignore", invalid="ignore"):
            depth = points @ extrinsic[2, :2] + extrinsic[2, 3]
        depth_min = float(depth.min()) if np.isfinite(depth).all() else None
        diagnostics = {**region.diagnostics, "camera_depth_min": depth_min,
                       "camera_min_depth": float(min_depth)}
        if depth_min is None or depth_min <= min_depth:
            diagnostics["reason"] = "segment or paint footprint behind/too close to camera"
            regions[index] = ProjectedRegion(region.region_id, None, None, None,
                                              "invalid_projection", diagnostics)
        else:
            region.diagnostics = diagnostics
    return regions


def _project_regions_with_widths_from_camera(frame_shape, K, w2c, *,
        physical_line_widths, padding=(50, 70), segments=None, min_depth=1e-6):
    """Internal per-identity width path; retains all camera depth checks."""
    if not math.isfinite(min_depth) or min_depth <= 0:
        raise ValueError("min_depth must be finite and > 0")
    h = world_to_image_from_camera(K, w2c)
    regions = _project_regions_with_widths(frame_shape, h,
        physical_line_widths=physical_line_widths, padding=padding, segments=segments)
    return _check_camera_depth(regions, w2c, segments, physical_line_widths, min_depth)


def _project(points, h):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ h.T
    if not np.isfinite(homogeneous).all():
        return None
    denominator = homogeneous[:, 2]
    # A segment/paint footprint crossing the projective horizon cannot safely
    # be represented by a finite crop.  Same-sign negative depths remain valid:
    # H and -H must describe identical image geometry.
    coordinate_scale = np.maximum(1.0, np.linalg.norm(points, axis=1))
    tolerance = 1e-10 * np.linalg.norm(h[2]) * coordinate_scale
    if np.any(np.abs(denominator) <= tolerance):
        return None
    if np.any(np.signbit(denominator) != np.signbit(denominator[0])):
        return None
    pixels = homogeneous[:, :2] / denominator[:, None]
    return pixels if np.isfinite(pixels).all() else None


def _clip_interval(start, delta, left, top, right, bottom):
    """Parametric interval of a finite segment inside a closed rectangle."""
    return _clip_xy(*start.tolist(), *delta.tolist(), left, top, right, bottom)


def _clip_xy(x, y, dx, dy, left, top, right, bottom):
    enter, leave = 0.0, 1.0
    for p, q in ((-dx, x - left), (dx, right - x), (-dy, y - top), (dy, bottom - y)):
        if abs(p) <= 1e-12:
            if q < 0:
                return None
            continue
        ratio = q / p
        if p < 0:
            enter = max(enter, float(ratio))
        else:
            leave = min(leave, float(ratio))
        if enter > leave:
            return None
    return enter, leave


def _clip_segment(points, left, top, right, bottom):
    """Liang-Barsky clipping, retaining subpixel positions."""
    if not isinstance(points, np.ndarray) or points.dtype != np.float64:
        start, end = points
        delta = end - start
        interval = _clip_interval(start, delta, left, top, right, bottom)
        if interval is None:
            return None
        enter, leave = interval
        return np.array((start + enter*delta, start + leave*delta))
    (x, y), (ex, ey) = points.tolist()
    dx, dy = ex - x, ey - y
    interval = _clip_xy(x, y, dx, dy, left, top, right, bottom)
    if interval is None:
        return None
    enter, leave = interval
    return np.array(((x + enter*dx, y + enter*dy), (x + leave*dx, y + leave*dy)))


def _visible_band_segment(points, widths, normal, width, height):
    """Return the centreline portion needed to crop the finite tapered paint.

    The frame is the closed rectangle of pixel centres. Padding for observing
    the line must not make an offscreen target eligible for protection.
    """
    right, bottom = width - 1, height - 1
    (x0, y0), (x1, y1) = points.tolist()
    start_inside = 0 <= x0 <= right and 0 <= y0 <= bottom
    end_inside = 0 <= x1 <= right and 0 <= y1 <= bottom
    if start_inside and end_inside:
        return points
    radius = .5 * max(widths)
    visible = _clip_segment(points, -radius, -radius, right + radius, bottom + radius)
    if visible is None or start_inside or end_inside:
        return visible
    # A centreline spanning the image usually proves intersection immediately.
    x, y = .5 * (visible[0] + visible[1])
    if 0 <= x <= right and 0 <= y <= bottom:
        return visible

    # The radius-expanded frame admits false positives beyond a finite end or
    # beside the narrow end of a taper. Test the actual convex strip against
    # the frame on their separating axes. The four corners run counterclockwise.
    offsets = (.5 * widths)[:, None] * normal
    corners = np.vstack((points - offsets, (points + offsets)[::-1]))
    if np.any(corners.max(axis=0) < 0) or np.any(corners.min(axis=0) > (right, bottom)):
        return None
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        dx, dy = end - start
        # Frame corner farthest inside this strip edge's left half-plane.
        x = right if dy < 0 else 0
        y = bottom if dx > 0 else 0
        if dx * (y - start[1]) - dy * (x - start[0]) < 0:
            return None
    return visible


def _pixel_bbox(points, width, height, extent_x, extent_y, end_x=0., end_y=0.):
    """Exclusive pixel bounds of two endpoints plus symmetric strip support."""
    (x0, y0), (x1, y1) = points.tolist()
    # Subtract normal support then tangent support in the same order as the
    # corner construction. Clip in floating point before converting to integers.
    return (math.floor(max(0, min(width, min(x0, x1) - extent_x - end_x))),
            math.floor(max(0, min(height, min(y0, y1) - extent_y - end_y))),
            math.ceil(max(0, min(width, max(x0, x1) + extent_x + end_x + 1))),
            math.ceil(max(0, min(height, max(y0, y1) + extent_y + end_y + 1))))


def _segments_array(segments):
    if segments is None:
        segments = DEFAULT_FIELD_SEGMENTS
    elif isinstance(segments, Mapping):
        if set(segments) != set(REGION_IDS):
            raise ValueError("segments mapping must contain exactly the three REGION_IDS")
        segments = [segments[key] for key in REGION_IDS]
    result = np.asarray(segments, dtype=np.float64)
    if result.shape not in ((3, 2, 2), (3, 2, 3)):
        raise ValueError("segments must have shape (3,2,2) or (3,2,3)")
    if result.shape[-1] == 3:
        finite_z = result[..., 2][np.isfinite(result[..., 2])]
        if np.any(np.abs(finite_z) > 1e-9):
            raise ValueError("world segments must lie on the pitch plane Z=0")
        # Preserve invalid z coordinates as invalid segment inputs.
        invalid = ~np.isfinite(result).all(axis=(1, 2))
        result = result[..., :2].copy()
        result[invalid] = np.nan
    return result


def project_regions(frame_shape, world_to_image, *, physical_line_width=.12,
                    padding=(50, 70), segments=None):
    """Return all three fixed identities, with crops for visible target paint.

    ``frame_shape`` is the actual frame's (height,width[,channels]). ``padding``
    is horizontal/vertical context beyond the projected paint footprint.
    ``segments`` optionally replaces the three world-space segments in REGION_IDS
    order (or by that exact mapping), allowing dataset-specific pitch dimensions.

    A malformed calibration raises ValueError. A segment at/crossing a horizon
    or with invalid points is individually ``invalid_projection``. An entirely
    offscreen target is ``out_of_frame`` even if its context padding would enter
    the image. Width is a geometric prior; these functions never infer visibility.
    """
    if (not np.isscalar(physical_line_width)
            or not math.isfinite(physical_line_width) or physical_line_width <= 0):
        raise ValueError("physical_line_width must be finite and > 0")
    return _project_regions_with_widths(frame_shape, world_to_image,
        physical_line_widths=[physical_line_width] * 3, padding=padding, segments=segments)


def _project_regions_with_widths(frame_shape, world_to_image, *,
        physical_line_widths, padding=(50, 70), segments=None):
    """Project each identity once with its own frozen physical width.

    The public scalar API remains unchanged. Full-line callers previously
    projected all three identities three times and retained one from each call.
    """
    if (len(frame_shape) < 2
            or any(isinstance(x, (bool, np.bool_))
                   or not isinstance(x, (int, np.integer)) or x <= 0
                   for x in frame_shape[:2])):
        raise ValueError("frame_shape must begin with positive integer height,width")
    height, width = map(int, frame_shape[:2])
    line_widths = np.asarray(physical_line_widths, dtype=np.float64)
    if line_widths.shape != (3,) or not np.isfinite(line_widths).all() or np.any(line_widths <= 0):
        raise ValueError("physical_line_widths must contain three finite positive widths")
    pad = np.asarray(padding, dtype=np.float64)
    if pad.shape != (2,) or not np.isfinite(pad).all() or np.any(pad < 0):
        raise ValueError("padding must contain finite nonnegative x,y context")
    h = _homography(world_to_image, "world_to_image")
    world_segments = _segments_array(segments)
    regions = []
    for region_id, world_points, physical_line_width in zip(REGION_IDS, world_segments, line_widths):
        diagnostics = {"coordinate_system": "full_frame", "padding": pad.tolist(),
                       "physical_line_width": float(physical_line_width)}
        def invalid(reason):
            return ProjectedRegion(region_id, None, None, None,
                                   "invalid_projection", {**diagnostics, "reason": reason})
        if not np.isfinite(world_points).all():
            regions.append(invalid("nonfinite world segment"))
            continue
        delta = world_points[1] - world_points[0]
        length = float(np.linalg.norm(delta))
        if length <= 1e-9:
            regions.append(invalid("zero length world segment"))
            continue
        world_normal = np.array([-delta[1], delta[0]]) / length
        offset = .5 * float(physical_line_width) * world_normal
        points = np.vstack((world_points, world_points - offset, world_points + offset))
        pixels = _project(points, h)
        if pixels is None:
            regions.append(invalid("segment or paint footprint reaches/crosses horizon"))
            continue
        endpoints = pixels[:2].copy()
        image_delta = endpoints[1] - endpoints[0]
        image_length = float(np.linalg.norm(image_delta))
        if image_length <= 1e-8:
            regions.append(invalid("degenerate projected segment"))
            continue
        image_normal = np.array([-image_delta[1], image_delta[0]]) / image_length
        widths = np.abs((pixels[4:6] - pixels[2:4]) @ image_normal)
        if not np.isfinite(widths).all() or np.any(widths <= 1e-10):
            regions.append(invalid("degenerate projected paint width"))
            continue
        # Account for paint entering the image when its centre is barely outside.
        radius = .5 * float(np.max(widths))
        visible = _visible_band_segment(endpoints, widths, image_normal, width, height)
        diagnostics["projected_length_px"] = image_length
        diagnostics["visible_endpoints"] = (visible.tolist() if visible is not None else None)
        if visible is None:
            regions.append(ProjectedRegion(region_id, None, endpoints, widths,
                                           "out_of_frame", diagnostics))
            continue
        # Clip floating bounds before integer conversion, avoiding overflow even
        # for very distant projected endpoints. No endpoint itself is rounded.
        normal_extent = radius * np.abs(image_normal)
        minimum = np.maximum(0., np.minimum([width, height], visible.min(axis=0) - normal_extent - pad))
        maximum = np.maximum(0., np.minimum([width, height], visible.max(axis=0) + normal_extent + pad))
        x0, y0 = np.floor(minimum).astype(int)
        x1, y1 = np.ceil(maximum).astype(int)
        bbox = (int(x0), int(y0), int(x1), int(y1))
        if x1 <= x0 or y1 <= y0:
            regions.append(ProjectedRegion(region_id, None, endpoints, widths,
                                           "out_of_frame", diagnostics))
            continue
        diagnostics["partially_visible"] = bool(np.any(endpoints < 0)
            or np.any(endpoints[:, 0] > width - 1)
            or np.any(endpoints[:, 1] > height - 1))
        regions.append(ProjectedRegion(region_id, bbox, endpoints, widths, "ok", diagnostics))
    return regions


def target_extent_mask(region, *, end_margin_px=2.0):
    """ROI uint8 0/255 gate restricting length only, never normal line width.

    Background context on both sides remains eligible. Downstream image evidence
    decides whether an eligible pixel is white paint; this mask alone is not a
    segmentation. Unavailable targets return None instead of an ambiguous empty
    array. Pixel coordinates follow OpenCV integer-centre coordinates.
    """
    if not math.isfinite(end_margin_px) or end_margin_px < 0:
        raise ValueError("end_margin_px must be finite and >= 0")
    if region.status != "ok" or region.bbox is None or region.endpoints is None:
        return None
    points = np.asarray(region.endpoints, dtype=np.float64)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        raise ValueError("region endpoints must be finite with shape (2,2)")
    start, end = points
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length <= 1e-8:
        raise ValueError("region endpoints must have nonzero length")
    unit = delta / length
    x0, y0, x1, y1 = region.bbox
    xx = np.arange(x0, x1, dtype=np.float64)[None, :]
    yy = np.arange(y0, y1, dtype=np.float64)[:, None]
    along = (xx - start[0]) * unit[0] + (yy - start[1]) * unit[1]
    return ((along >= -end_margin_px) & (along <= length + end_margin_px)).astype(np.uint8) * 255
