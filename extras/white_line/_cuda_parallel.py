"""Synchronous CUDA profile and line-consensus detector."""
from __future__ import annotations

import ctypes as C
from functools import lru_cache
from pathlib import Path
import sys
from threading import RLock

import numpy as np

from ._cuda_lsd import _compile_ptx, _function
from .parallel_line import MAX_PROFILES, PLAN_DTYPE


OFFSETS = 65
VOTE_SIDE = 33


@lru_cache(maxsize=4)
def _compile(major, minor):
    path = Path(__file__)
    source = path.with_suffix('.cu').read_bytes() + b'\n' + path.with_name('_cuda_parallel_fit.cuh').read_bytes()
    return _compile_ptx(major, minor, source, b'white_line_parallel.cu')


class CudaParallelDetector:
    """Own pinned buffers and return a compact host result for every prior."""

    def __init__(self, device):
        import torch

        self.torch = torch
        self.device = torch.device('cuda', device)
        self._lock = RLock()
        self._workspaces = lru_cache(maxsize=6)(self._allocate)
        self._done = torch.cuda.Event(blocking=True)
        self._driver = C.WinDLL('nvcuda.dll') if sys.platform == 'win32' else C.CDLL('libcuda.so.1')
        pointer = C.c_void_p
        self._module = pointer()
        self._launch = _function(self._driver, 'cuLaunchKernel', pointer, *([C.c_uint] * 7),
                                 pointer, C.POINTER(pointer), pointer)
        with torch.cuda.device(self.device):
            torch.empty(1, device=self.device)
            ptx = _compile(*torch.cuda.get_device_capability(self.device))
            load = _function(self._driver, 'cuModuleLoadData', C.POINTER(pointer), C.c_char_p)
            self._check(load(C.byref(self._module), ptx), 'load PTX')
            function = _function(self._driver, 'cuModuleGetFunction', C.POINTER(pointer), pointer, C.c_char_p)
            self._kernels = {}
            for name in ('parallel_profiles', 'parallel_vote', 'parallel_fit'):
                kernel = pointer()
                self._check(function(C.byref(kernel), self._module, name.encode()), f'resolve {name}')
                self._kernels[name] = kernel

    @staticmethod
    def _check(status, action):
        if status:
            raise RuntimeError(f'CUDA parallel line detector could not {action} (driver status {status})')

    def _allocate(self, pixels, count, has_mask):
        torch = self.torch
        device = self.device
        with torch.inference_mode(False):
            inputs = [torch.empty(size, dtype=torch.uint8, pin_memory=True)
                      for size in (pixels*3, pixels if has_mask else 0, count*PLAN_DTYPE.itemsize)]
            device_inputs = [torch.empty_like(value, device=device) for value in inputs]
            response = torch.empty((count, MAX_PROFILES, OFFSETS), dtype=torch.float32, device=device)
            votes = torch.empty((count, VOTE_SIDE**2), dtype=torch.float32, device=device)
            result = torch.empty((count, 12), dtype=torch.float32, device=device)
            host_result = torch.empty((count, 12), dtype=torch.float32, pin_memory=True)
        return inputs, device_inputs, response, votes, result, host_result

    def _run(self, name, grid, block, stream, *args):
        parameters = (C.c_void_p * len(args))(*(C.addressof(arg) for arg in args))
        self._check(self._launch(self._kernels[name], *grid, 1, block, 1, 1, 0,
                                 stream.cuda_stream, parameters, None), f'launch {name}')

    def detect(self, frame, mask, plans):
        height, width = frame.shape[:2]
        pixels, count = width*height, len(plans)
        if not count:
            return np.empty((0, 12), np.float32)
        if count > 65535:
            raise ValueError('CUDA parallel line detector supports at most 65535 parents per frame')
        # Power-of-two capacity keeps variable ROI sizes from repeatedly allocating pinned buffers.
        with self._lock, self.torch.cuda.device(self.device):
            host, gpu, responses, votes, result, host_result = self._workspaces(
                1 << (pixels-1).bit_length(), 1 << (count-1).bit_length(), mask is not None)
            sizes = (pixels*3, pixels if mask is not None else 0, plans.nbytes)
            np.copyto(host[0][:sizes[0]].numpy().reshape(frame.shape), frame)
            if mask is not None:
                np.not_equal(mask, 0, out=host[1][:pixels].numpy().reshape(mask.shape))
            np.copyto(host[2][:plans.nbytes].numpy(), plans.view(np.uint8))
            stream = self.torch.cuda.current_stream(self.device)
            for destination, source, size in zip(gpu, host, sizes):
                if size:
                    destination[:size].copy_(source[:size], non_blocking=True)
            pointer, integer = C.c_uint64, C.c_int
            desc = pointer(gpu[2].data_ptr())
            scores, votes_ptr, result_ptr = map(lambda tensor: pointer(tensor.data_ptr()), (responses, votes, result))
            self._run('parallel_profiles', (MAX_PROFILES, count), 128, stream,
                      pointer(gpu[0].data_ptr()), pointer(gpu[1].data_ptr() if mask is not None else 0),
                      integer(width), integer(height), desc, scores)
            self._run('parallel_vote', (count*VOTE_SIDE**2, 1), 64, stream, desc, scores, votes_ptr)
            # The fit kernel uses the parent as its x grid dimension.
            self._run('parallel_fit', (count, 1), 128, stream, desc, scores, votes_ptr, result_ptr)
            host_result[:count].copy_(result[:count], non_blocking=True)
            self._done.record(stream)
            self._done.synchronize()
            return host_result[:count].numpy().copy()

    def synchronize(self):
        self.torch.cuda.current_stream(self.device).synchronize()


@lru_cache(maxsize=4)
def _detector(device):
    return CudaParallelDetector(device)


_INIT_LOCK = RLock()


def get_detector():
    """Initialize on explicit selection so CPU installations never import Torch."""
    try:
        import torch
    except (ImportError, OSError) as error:
        raise RuntimeError('CUDA parallel line detection requires CUDA-enabled PyTorch') from error
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA parallel line detection needs a visible NVIDIA GPU')
    with _INIT_LOCK:
        return _detector(torch.cuda.current_device())
