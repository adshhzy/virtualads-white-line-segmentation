"""Synchronous projection-guided location using only built-in PyTorch operators."""
from contextlib import contextmanager
from functools import lru_cache
import math
from threading import RLock

import numpy as np
import torch

from ._torch_parallel_fit import fit_profiles
from ._torch_parallel_profiles import sample_profiles


_BATCH = 3
_ROWS = (64, 160)
_SINGLE_ROWS = (64, 80, 112, 160)
_HD_PIXELS = 1920 * 1080
_META_BYTES = _BATCH * 18 * 4


def _source_rectangles(plans, height, width):
    """Use separate crops only when they reduce the total upload."""
    full = (0, 0, width, height)
    if len(plans) == 1:
        return [full]
    rectangles = []
    for row in plans['parameters']:
        x, y, dx, dy, length, width0, width1, radius = map(float, row[:8])
        margin = math.ceil(radius + max(width0, width1) + 6.)
        end_x, end_y = x+dx*length, y+dy*length
        rectangles.append((max(0, math.floor(min(x, end_x))-margin),
                           max(0, math.floor(min(y, end_y))-margin),
                           min(width, math.ceil(max(x, end_x))+margin+1),
                           min(height, math.ceil(max(y, end_y))+margin+1)))
    area = sum((x1-x0)*(y1-y0) for x0, y0, x1, y1 in set(rectangles))
    return rectangles if area < .8*width*height else [full]*len(plans)


class TorchParallelDetector:
    def __init__(self, device):
        self.torch = torch
        self.device = torch.device('cuda', device)
        self._lock = RLock()
        self._stream = torch.cuda.Stream(device=self.device)
        self._done = torch.cuda.Event(blocking=True)
        self._capacity = 0
        self._graphs = {}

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
        self._image = torch.empty((capacity, 3), dtype=torch.uint8, device=self.device)
        self._host_image = torch.empty((capacity, 3), dtype=torch.uint8, pin_memory=True)
        # A fixed header precedes the variable-length byte mask. Both reach the
        # graph in one upload, including when the caller only supplies geometry.
        self._packet = torch.zeros(_META_BYTES + capacity, dtype=torch.uint8, device=self.device)
        self._host_packet = torch.empty(_META_BYTES + capacity, dtype=torch.uint8, pin_memory=True)
        self._meta = self._packet[:_META_BYTES].view(torch.float32).view(_BATCH, 18)
        self._mask = self._packet[_META_BYTES:]
        self._host_meta = self._host_packet[:_META_BYTES].view(torch.float32).view(_BATCH, 18).numpy()
        self._host_meta.fill(0)
        self._mask_array = self._host_packet[_META_BYTES:].numpy()
        self._image_array = self._host_image.numpy()
        self._host_result = torch.empty((_BATCH, 12), dtype=torch.float32, pin_memory=True)
        self._result_array = self._host_result.numpy()
        self._has_mask = False
        self._capacity = capacity

    def _evaluate(self, count, rows):
        plans = self._meta[:count, :12]
        counts = self._meta[:count, 12].long()
        size = self._meta.view(torch.int32)[:count, 13:].long()
        response = sample_profiles(self._image, self._mask, plans, counts, rows, image_size=size)
        return fit_profiles(response, plans, counts, bounded_response=True)

    def _graph(self, count, rows):
        key = (count, rows)
        if key not in self._graphs:
            # Warm the ATen kernels and device constants before stream capture.
            self._evaluate(count, rows)
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=self._stream, capture_error_mode='thread_local'):
                output = self._evaluate(count, rows)
                # The pinned destination is fixed for the lifetime of the graph.
                # The event recorded after replay covers this transfer as well.
                self._host_result[:count].copy_(output, non_blocking=True)
            self._graphs[key] = capture, output
        return self._graphs[key]

    def prepare(self, frame_shape=None):
        """Prepare reusable 1/2/3-line graphs before the live loop."""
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
            self._stream.synchronize()

    def _stage(self, frame, mask, chunk):
        metadata = self._host_meta[:len(chunk)]
        metadata[:, :12] = chunk['parameters']
        metadata[:, 12] = chunk['profiles']
        crop_info = metadata.view(np.int32)[:, 13:]
        filled = 0
        offsets = {}
        for index, rect in enumerate(_source_rectangles(chunk, *frame.shape[:2])):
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
        self._image[:filled].copy_(self._host_image[:filled], non_blocking=True)
        packet_size = _META_BYTES + (filled if mask is not None else 0)
        self._packet[:packet_size].copy_(self._host_packet[:packet_size], non_blocking=True)
        if mask is None and self._has_mask:
            self._mask.zero_()
        self._has_mask = mask is not None

    def detect(self, frame, mask, plans):
        height, width = frame.shape[:2]
        pixels = height*width
        result = np.empty((len(plans), 12), np.float32)
        if not len(plans):
            return result
        with self._execution():
            self._reserve(pixels)
            for start in range(0, len(plans), _BATCH):
                chunk = plans[start:start+_BATCH]
                count = len(chunk)
                self._stage(frame, mask, chunk)
                required = chunk['profiles'].max()
                rows = next(size for size in (_SINGLE_ROWS if count == 1 else _ROWS) if size >= required)
                capture, _ = self._graph(count, rows)
                capture.replay()
                self._done.record(self._stream)
                self._done.synchronize()
                result[start:start+count] = self._result_array[:count]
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
