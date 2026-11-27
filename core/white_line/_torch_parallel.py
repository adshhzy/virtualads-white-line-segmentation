"""Synchronous projection-guided location using only built-in PyTorch operators."""
from contextlib import contextmanager
from functools import lru_cache
import math
from threading import RLock

import numpy as np
import torch

from ._torch_parallel_fit import fit_profiles
from ._torch_parallel_profiles import sample_profiles, _LOCAL_ROWS, _luma


_BATCH = 3
_REVIEW_BATCH = 3 * _BATCH
_ROWS = (64, 160)
_SINGLE_ROWS = (64, 80, 112, 160)
_PARENT_ROWS = (112, 128, 160)
_LUMA_BUCKETS = (128 * 1024, 224 * 1024, 320 * 1024)
_HD_PIXELS = 1920 * 1080
_META_BYTES = _REVIEW_BATCH * 18 * 4


def _source_rectangles(plans, height, width, *, share_crops=False):
    """Use separate crops only when they reduce the total upload."""
    full = (0, 0, width, height)
    if len(plans) == 1:
        return [full]
    rectangles = []
    for x, y, dx, dy, length, width0, width1, radius in plans['parameters'][:, :8].tolist():
        margin = math.ceil(radius + max(width0, width1) + 6.)
        end_x, end_y = x+dx*length, y+dy*length
        rectangles.append((max(0, math.floor(min(x, end_x))-margin),
                           max(0, math.floor(min(y, end_y))-margin),
                           min(width, math.ceil(max(x, end_x))+margin+1),
                           min(height, math.ceil(max(y, end_y))+margin+1)))
    if share_crops:
        # Local reviews usually overlap their parent. A blur probe may extend
        # the parent's box by a few pixels; share their union if it saves bytes.
        crops, owners = [], []
        for left, top, right, bottom in rectangles:
            cost = (right-left)*(bottom-top)
            owner, chosen = len(crops), (left, top, right, bottom)
            for i, (a, b, c, d) in enumerate(crops):
                union = min(a,left), min(b,top), max(c,right), max(d,bottom)
                extra = (union[2]-union[0])*(union[3]-union[1])-(c-a)*(d-b)
                if extra < cost:
                    owner, chosen, cost = i, union, extra
            if owner == len(crops):
                crops.append(chosen)
            else:
                crops[owner] = chosen
            owners.append(owner)
        rectangles = [crops[i] for i in owners]
    area = sum((x1-x0)*(y1-y0) for x0, y0, x1, y1 in set(rectangles))
    return rectangles if area < .8*width*height else [full]*len(plans)


class TorchParallelDetector:
    def __init__(self, device):
        self.torch = torch
        self.device = torch.device('cuda', device)
        self._lock = RLock()
        self._stream = torch.cuda.Stream(device=self.device)
        self._review_stream = None
        self._done = torch.cuda.Event(blocking=True)
        self._capacity = 0
        self._graphs = {}
        self._fits = {}

    @contextmanager
    def _execution(self):
        with self._lock, torch.cuda.device(self.device), torch.cuda.stream(self._stream), \
                torch.inference_mode(), torch.autocast('cuda', enabled=False):
            try:
                yield
            except BaseException:
                # An enqueue can precede a later failure. Finish reading the pinned
                # inputs before another synchronous caller acquires the workspace.
                self._stream.synchronize()
                raise

    def _reserve(self, pixels):
        if pixels <= self._capacity:
            return
        capacity = 1 << (max(pixels, _HD_PIXELS)-1).bit_length()
        self._graphs.clear()
        self._fits.clear()
        # Calibration, crop offsets and BGR pixels share one nonblocking upload.
        self._packet = torch.empty(_META_BYTES + 3*capacity, dtype=torch.uint8, device=self.device)
        self._host_packet = torch.empty_like(self._packet, device='cpu', pin_memory=True)
        self._meta = self._packet[:_META_BYTES].view(torch.float32).view(_REVIEW_BATCH, 18)
        self._image = self._packet[_META_BYTES:].view(-1, 3)
        self._mask = torch.zeros(capacity, dtype=torch.uint8, device=self.device)
        self._host_mask = torch.empty(capacity, dtype=torch.uint8, pin_memory=True)
        self._host_meta = self._host_packet[:_META_BYTES].view(torch.float32).view(_REVIEW_BATCH, 18).numpy()
        self._host_meta.fill(0)
        self._mask_array = self._host_mask.numpy()
        self._image_array = self._host_packet[_META_BYTES:].view(-1, 3).numpy()
        self._host_result = torch.empty((_REVIEW_BATCH, 13 + _ROWS[-1]), dtype=torch.float32, pin_memory=True)
        self._result_array = self._host_result.numpy()
        self._has_mask = False
        self._capacity = capacity

    def _graph(self, count, rows, merged=False, masked=True, dual=False, unit_stride=False, luma_pixels=0):
        paired_pixels = bool(luma_pixels)
        key = (count, rows, merged, masked, dual, unit_stride, luma_pixels)
        if key not in self._graphs:
            if luma_pixels:
                packet_size = _META_BYTES + 3*luma_pixels
                device_packet = self._packet[:packet_size]
                host_packet = self._host_packet[:packet_size]
                # Lazy capture also traces against this call's real metadata.
                device_packet.copy_(host_packet, non_blocking=True)
            meta = self._meta[:count]

            def arguments():
                image = _luma(self._image[:luma_pixels]) if paired_pixels else self._image
                return (image, self._mask, meta[:, :12], meta[:, 12].long(),
                        meta.view(torch.int32)[:, 13:].long())

            def prepare_fit(height, args, share_pixels=False):
                fit_key = (len(args[2]), height, masked, unit_stride, share_pixels, paired_pixels)
                if merged and fit_key in self._fits:
                    return self._fits[fit_key]
                def tensors(image, mask, plans, counts, size):
                    response = sample_profiles(image, mask if masked else None, plans, counts, height,
                                               image_size=size, unit_stride=unit_stride, paired_pixels=share_pixels)
                    return fit_profiles(response, plans, counts, bounded_response=True, include_middle_support=True,
                                        include_profile_support=True, fixed_rows=height, envelope=merged)
                tensors(*args)
                if not merged:
                    return tensors
                traced = torch.jit.trace(tensors, args, check_trace=False)
                for _ in range(3):
                    traced(*args)
                self._fits[fit_key] = traced
                return traced

            args = arguments()
            if dual:
                def group(args, slots):
                    image, mask, plans, counts, size = args
                    return image, mask, plans[slots], counts[slots], size[slots]
                parent, local = slice(0,2), slice(2,6)
                parent_fit = prepare_fit(rows, group(args, parent))
                local_fit = prepare_fit(_LOCAL_ROWS, group(args, local), paired_pixels)
                if self._review_stream is None:
                    self._review_stream = torch.cuda.Stream(device=self.device)
                def evaluate(*args):
                    self._review_stream.wait_stream(self._stream)
                    with torch.cuda.stream(self._review_stream):
                        reviews = local_fit(*group(args, local))
                    parents = parent_fit(*group(args, parent))
                    self._stream.wait_stream(self._review_stream)
                    return torch.cat((parents, reviews))
            else:
                evaluate = prepare_fit(rows, args)
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=self._stream, capture_error_mode='thread_local'):
                if luma_pixels:
                    # Static pinned addresses permit one submission for ROI
                    # upload, both fits, and readback. Padding is never sampled.
                    device_packet.copy_(host_packet, non_blocking=True)
                output = evaluate(*arguments())
                self._host_result[:count].copy_(output, non_blocking=True)
            self._graphs[key] = capture, output
        return self._graphs[key]

    def prepare(self, frame_shape=None, *, merge_reviews=False):
        """Warm the parent graphs and optionally all merged-review and mask layouts."""
        pixels = _HD_PIXELS if frame_shape is None else int(frame_shape[0])*int(frame_shape[1])
        with self._execution():
            self._reserve(pixels)
            meta = self._host_meta
            meta[:, :13] = (0, 0, 1, 0, 32, 4, 4, 16, .14, 6, 32, .15, 8)
            meta.view(np.int32)[:, 13:] = (1, 1, 0, 0, 0)
            self._packet[:_META_BYTES].copy_(self._host_packet[:_META_BYTES], non_blocking=True)
            for count in range(1, _BATCH+1):
                for rows in (_SINGLE_ROWS if count == 1 else _ROWS):
                    self._graph(count, rows)
            if merge_reviews:
                for count in range(_BATCH, _REVIEW_BATCH+1, _BATCH):
                    for rows in _ROWS:
                        for masked in (False, True):
                            self._graph(count, rows, True, masked)
                self._graph(3, _ROWS[-1], True, False, False, True)
                for rows in _PARENT_ROWS:
                    for masked in (False, True):
                        self._graph(6, rows, True, masked, True)
                    self._graph(6, rows, True, False, True, True)
                    for luma_pixels in _LUMA_BUCKETS:
                        self._graph(6, rows, True, False, True, True, luma_pixels)
            self._stream.synchronize()

    def _stage(self, frame, mask, chunk, lanes, merged):
        metadata = self._host_meta[:len(chunk)]
        metadata[:, :12] = chunk['parameters']
        metadata[:, 12] = chunk['profiles']
        crop_info = metadata.view(np.int32)[:, 13:]
        filled = 0
        offsets = {}
        for index, rect in enumerate(_source_rectangles(chunk, *frame.shape[:2], share_crops=merged and lanes == 6)):
            x0, y0, x1, y1 = rect
            width, height = x1-x0, y1-y0
            if rect not in offsets:
                offsets[rect] = filled
                end = filled + width*height
                np.copyto(self._image_array[filled:end].reshape(height, width, 3), frame[y0:y1, x0:x1])
                if mask is not None:
                    dest = self._mask_array[filled:end].reshape(height, width)
                    if mask.dtype == np.uint8 or mask.dtype == np.bool_:
                        np.copyto(dest, mask[y0:y1, x0:x1])
                    else:
                        np.not_equal(mask[y0:y1, x0:x1], 0, out=dest)
                filled = end
            crop_info[index] = height, width, x0, y0, offsets[rect]
        if lanes > len(chunk):
            # Padded lanes read a valid ROI and have no externally visible result.
            self._host_meta[len(chunk):lanes] = metadata[-1]
        return filled

    def _upload(self, filled, mask, merged):
        packet_size = _META_BYTES + 3*filled
        self._packet[:packet_size].copy_(self._host_packet[:packet_size], non_blocking=True)
        if mask is not None:
            self._mask[:filled].copy_(self._host_mask[:filled], non_blocking=True)
            self._has_mask = True
        elif self._has_mask and not merged:
            self._mask.zero_()
            self._has_mask = False

    def detect(self, frame, mask, plans, *, include_middle_support=False, include_profile_support=False,
               merge_reviews=False):
        height, width = frame.shape[:2]
        pixels = height*width
        fields = 13 + _ROWS[-1] if include_profile_support else 13 if include_middle_support else 12
        result = np.empty((len(plans), fields), np.float32)
        if not len(plans):
            return result
        with self._execution():
            self._reserve(pixels)
            limit = _REVIEW_BATCH if merge_reviews else _BATCH
            for start in range(0, len(plans), limit):
                chunk = plans[start:start+limit]
                count = len(chunk)
                lanes = _BATCH * math.ceil(count / _BATCH) if merge_reviews else count
                filled = self._stage(frame, mask, chunk, lanes, merge_reviews)
                required = chunk['profiles'].max()
                dual = bool(merge_reviews and lanes == 6 and required > 64 and
                            chunk['profiles'][2:].max() <= _LOCAL_ROWS)
                buckets = _PARENT_ROWS if dual else (_SINGLE_ROWS if lanes == 1 else _ROWS)
                rows = next(size for size in buckets if size >= required)
                unit_stride = bool(merge_reviews and mask is None and (dual or (lanes == 3 and rows == 160))
                    and (chunk['parameters'][:, 7] == 16.).all() and chunk['parameters'][:, 5:7].max() <= 11.5)
                luma_pixels = 0
                if dual and unit_stride and count == 6 and filled <= _LUMA_BUCKETS[-1]:
                    # Compare packed origin/stride/offset and row count as
                    # well as the two projected axes, before selecting a graph.
                    a, b = self._host_meta[2:6:2], self._host_meta[3:6:2]
                    if (np.array_equal(a[:, :5], b[:, :5]) and
                            np.array_equal(a[:, 12:].view(np.int32), b[:, 12:].view(np.int32))):
                        luma_pixels = next(size for size in _LUMA_BUCKETS if size >= filled)
                if not luma_pixels:
                    self._upload(filled, mask, merge_reviews)
                capture, _ = self._graph(lanes, rows, merge_reviews, mask is not None or not merge_reviews,
                                         dual, unit_stride, luma_pixels)
                capture.replay()
                self._done.record(self._stream)
                self._done.synchronize()
                result[start:start+count] = self._result_array[:count, :fields]
        return result

    def synchronize(self):
        self._stream.synchronize()


@lru_cache(maxsize=4)
def _detector(device):
    return TorchParallelDetector(device)


_INIT_LOCK = RLock()


def get_detector():
    if not torch.cuda.is_available():
        raise RuntimeError('torch_parallel requires CUDA-enabled PyTorch and a visible GPU')
    with _INIT_LOCK:
        return _detector(torch.cuda.current_device())
