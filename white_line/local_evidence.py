"""Current-frame contrast/edge observations; no hard green-grass gate or ML claims."""
from __future__ import annotations

import cv2
import numpy as np

from experiments.legacy.observations import LineGeometry, LineObservation, clip_geometry, render_band


class LocalLineObserver:
    def __init__(self, n_samples=48, min_contrast=7., max_width=64., min_support=.25):
        if n_samples < 8 or min_contrast <= 0 or max_width <= 1 or not 0 < min_support <= 1:
            raise ValueError('Invalid local evidence settings')
        self.n_samples = int(n_samples)
        self.min_contrast = float(min_contrast)
        self.max_width = float(max_width)
        self.min_support = float(min_support)

    def measure(self, image_bgr, prior, search_radius=12, occlusion_mask=None):
        geometry = clip_geometry(prior, image_bgr.shape)
        if geometry is None:
            return LineObservation(None, 0., 0., 0., 'outside_image')
        if not np.isfinite(search_radius) or search_radius <= 0:
            raise ValueError('search_radius must be finite and positive')
        if occlusion_mask is not None and occlusion_mask.shape != image_bgr.shape[:2]:
            raise ValueError('Occlusion mask shape must match image')
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        radius = min(96., max(8., search_radius + geometry.width * .75))
        offsets = np.arange(-radius, radius + .25, .5, dtype=np.float32)
        t = np.linspace(.03, .97, self.n_samples)
        centers = geometry.p0 + t[:, None] * (geometry.p1 - geometry.p0)
        points = centers[:, None, :] + offsets[None, :, None] * geometry.normal
        mx, my = points[..., 0].astype(np.float32), points[..., 1].astype(np.float32)
        valid = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        profiles = cv2.remap(gray, mx, my, cv2.INTER_LINEAR).astype(np.float32)
        blocked = np.zeros_like(valid)
        if occlusion_mask is not None:
            blocked = cv2.remap((occlusion_mask > 0).astype(np.uint8), mx, my,
                                cv2.INTER_NEAREST) > 0
        observations = []
        for index, profile in enumerate(profiles):
            allowed = valid[index] & ~blocked[index]
            background_samples = profile[allowed & (np.abs(offsets) > geometry.width * .7)]
            if background_samples.size < 8:
                continue
            background = float(np.percentile(background_samples, 35))
            noise = max(2., float(np.median(np.abs(background_samples - np.median(background_samples)))))
            # An absolute contrast floor is a noise guard, not an absolute white level.
            # A fixed percentile misses thin lines when the search window widens.
            # Median of the three brightest samples tolerates one isolated spike.
            candidates = profile[allowed]
            peak = float(np.median(np.partition(candidates, max(0, len(candidates) - 3))[-3:]))
            if peak - background < self.min_contrast:
                continue
            threshold = background + max(self.min_contrast * .6, (peak - background) * .48)
            on = (profile > threshold) & allowed
            transitions = np.diff(np.r_[False, on, False].astype(np.int8))
            starts, stops = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
            choices = []
            expected_width = float(geometry.widths_at(centers[index]))
            for start, stop in zip(starts, stops):
                if start == 0 or stop == len(offsets) or stop - start < 2:
                    continue
                # Require measured edges, not a crop boundary or an occlusion boundary.
                if not allowed[start - 1] or not allowed[stop]:
                    continue
                left_fraction = (threshold - profile[start - 1]) / max(profile[start] - profile[start - 1], 1e-5)
                right_fraction = (profile[stop - 1] - threshold) / max(profile[stop - 1] - profile[stop], 1e-5)
                left = offsets[start - 1] + .5 * np.clip(left_fraction, 0, 1)
                right = offsets[stop - 1] + .5 * np.clip(right_fraction, 0, 1)
                width = float(right - left)
                shift = float((left + right) / 2)
                contrast = float(np.median(profile[start:stop]) - background)
                if (not 1 <= width <= self.max_width or abs(shift) > search_radius
                        or contrast < self.min_contrast):
                    continue
                width_cost = abs(np.log(max(width, 1) / max(expected_width, 1)))
                quality = contrast / (contrast + 2 * noise + 5)
                score = quality - .35 * abs(shift) / search_radius - .12 * width_cost
                choices.append((score, shift, width, quality))
            if choices:
                _, shift, width, quality = max(choices)
                observations.append((index, shift, width, quality))
        if len(observations) < max(5, int(self.n_samples * self.min_support)):
            return LineObservation(None, 0., len(observations) / self.n_samples, 0., 'weak_local_evidence')
        values = np.asarray(observations)
        indices = values[:, 0].astype(int)
        along = (t[indices] - .5) * geometry.length
        shifts, widths, quality = values[:, 1], values[:, 2], values[:, 3]
        matrix = np.c_[np.ones(len(along)), along]
        weights = quality.copy()
        for _ in range(3):
            fit = np.linalg.lstsq(matrix * np.sqrt(weights[:, None]),
                                  shifts * np.sqrt(weights), rcond=None)[0]
            residuals = shifts - matrix @ fit
            scale = max(.6, 1.4826 * np.median(np.abs(residuals - np.median(residuals))))
            weights = quality * np.minimum(1., 1.5 * scale / np.maximum(np.abs(residuals), .01))
        inliers = np.abs(residuals) < max(1.8, 2.5 * scale)
        coverage = float(np.count_nonzero(inliers) / self.n_samples)
        spread = float(np.ptp(t[indices[inliers]])) if inliers.any() else 0.
        if coverage < self.min_support or spread < .25:
            return LineObservation(None, 0., coverage, float(scale), 'insufficient_coverage')
        width_fit = np.linalg.lstsq(matrix[inliers] * np.sqrt(quality[inliers, None]),
                                    widths[inliers] * np.sqrt(quality[inliers]), rcond=None)[0]
        end_t = np.array([-.5, .5]) * geometry.length
        shifts_end = fit[0] + fit[1] * end_t
        widths_end = np.clip(width_fit[0] + width_fit[1] * end_t, 1, self.max_width)
        endpoints = np.stack([geometry.p0, geometry.p1]) + shifts_end[:, None] * geometry.normal
        corrected_direction = endpoints[1] - endpoints[0]
        corrected_direction /= np.linalg.norm(corrected_direction)
        corrected_normal = np.array([-corrected_direction[1], corrected_direction[0]])
        widths_end *= abs(float(geometry.normal @ corrected_normal))
        widths_end = np.maximum(widths_end, .5)
        measured = LineGeometry(endpoints[0], endpoints[1], *widths_end)
        rms = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
        confidence = float(np.clip(coverage * np.mean(quality[inliers]) * np.exp(-rms / 3), 0, 1))
        return LineObservation(measured, confidence, coverage, rms, 'local_contrast_edges')

    def visible_mask(self, image_bgr, geometry, occlusion_mask=None):
        """Appearance-supported pixels, NOT guaranteed semantic/occlusion segmentation."""
        band = render_band(image_bgr.shape, geometry)
        if geometry is None:
            return band
        # NumPy nonzero scans the complete image and allocates two int64 arrays.
        # OpenCV scans uint8 directly; only the narrow band's coordinates escape.
        coordinates = cv2.findNonZero(band)
        if coordinates is None:
            return band
        if occlusion_mask is not None and occlusion_mask.shape != band.shape:
            raise ValueError('Occlusion mask shape must match image')
        h, w = band.shape
        coordinates = coordinates.reshape(-1, 2)
        xs, ys = coordinates[:, 0], coordinates[:, 1]
        points = coordinates.astype(np.float32)
        offset = np.clip(geometry.widths_at(points) * .85 + 3, 4, 64)
        normal = geometry.normal
        left, right = points - offset[:, None] * normal, points + offset[:, None] * normal
        # Side samples are <=64 pixels away. Include interpolation neighbours,
        # then convert only this enclosing source rectangle to grayscale. Color
        # conversion is pixelwise, so its values match full-frame conversion.
        x0, x1 = max(0, int(xs.min()) - 65), min(w, int(xs.max()) + 66)
        y0, y1 = max(0, int(ys.min()) - 65), min(h, int(ys.max()) + 66)
        gray = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        def sample(q):
            # Quantize GLOBAL coordinates first, exactly like the original path.
            # Subtracting an integer origin afterwards preserves remap fractions.
            return cv2.remap(gray, (q[:, 0].astype(np.float32) - x0).reshape(-1, 1),
                             (q[:, 1].astype(np.float32) - y0).reshape(-1, 1),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1)
        # Remap is bounded to avoid OpenCV's 32767 destination dimension limit.
        background = np.empty(len(points), dtype=np.float32)
        for start in range(0, len(points), 16000):
            stop = start + 16000
            background[start:stop] = .5 * (sample(left[start:stop]).astype(np.float32)
                                           + sample(right[start:stop]))
        supported = gray[ys - y0, xs - x0].astype(np.float32) - background > self.min_contrast * .6
        side_valid = ((left[:, 0] >= 0) & (left[:, 0] < w) & (left[:, 1] >= 0) & (left[:, 1] < h)
                      & (right[:, 0] >= 0) & (right[:, 0] < w) & (right[:, 1] >= 0) & (right[:, 1] < h))
        keep = supported & side_valid
        if occlusion_mask is not None:
            keep &= occlusion_mask[ys, xs] <= 0
        # The rendered band is no longer needed. Reuse its allocation, while
        # leaving caller-owned images, masks and geometry untouched.
        band.fill(0)
        band[ys[keep], xs[keep]] = 255
        return band
