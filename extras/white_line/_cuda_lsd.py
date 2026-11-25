"""Opt-in OpenCV-compatible STD-LSD detector on CUDA, with CPU byte-exact resize."""
from __future__ import annotations

import ctypes as C
from ctypes.util import find_library
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import sys
from threading import RLock
from time import perf_counter

import cv2
import numpy as np


def _function(library, name, *args, result=C.c_int):
    function = getattr(library, name)
    function.argtypes = list(args)
    function.restype = result
    return function


def _nvrtc(torch):
    if sys.platform == 'win32':
        directory = Path(torch.__file__).parent / 'lib'
        candidates = sorted(directory.glob('nvrtc64_*_0.dll'), reverse=True)
    else:
        directory = Path(torch.__file__).parent.parent / 'nvidia/cuda_nvrtc/lib'
        candidates = sorted(directory.glob('libnvrtc.so.*'), reverse=True)
    for candidate in [*candidates, find_library('nvrtc')]:
        if candidate:
            try:
                return C.CDLL(str(candidate))
            except OSError:
                continue
    raise RuntimeError('CUDA STD-LSD requires the CUDA NVRTC runtime (for example a CUDA PyTorch installation)')


def _source_file(optimized):
    return Path(__file__).with_name('_cuda_lsd_optimized.cu' if optimized else '_cuda_lsd.cu')


@lru_cache(maxsize=8)
def _compile(major, minor, optimized=False, profile=False):
    source = _source_file(optimized).read_bytes()
    if profile:
        from ._cuda_lsd_profile import instrument

        source = instrument(source)
    return _compile_ptx(major, minor, source, b'white_line_cuda_lsd.cu')


def _compile_ptx(major, minor, source, name):
    import torch

    lib = _nvrtc(torch)
    handle = C.c_void_p()
    char, pointer = C.c_char_p, C.c_void_p
    create = _function(lib, 'nvrtcCreateProgram', C.POINTER(pointer), char, char,
                       C.c_int, C.POINTER(char), C.POINTER(char))
    compile_program = _function(lib, 'nvrtcCompileProgram', pointer, C.c_int, C.POINTER(char))
    destroy = _function(lib, 'nvrtcDestroyProgram', C.POINTER(pointer))
    status = create(C.byref(handle), source, name, 0, None, None)
    if status:
        raise RuntimeError(f'NVRTC could not create the STD-LSD program (status {status})')
    try:
        options = [f'--gpu-architecture=compute_{major}{minor}'.encode(), b'--std=c++17',
                   b'--fmad=false', b'--prec-div=true', b'--prec-sqrt=true']
        args = (char * len(options))(*options)
        status = compile_program(handle, len(options), args)
        if status:
            size = C.c_size_t()
            _function(lib, 'nvrtcGetProgramLogSize', pointer, C.POINTER(C.c_size_t))(handle, C.byref(size))
            log = C.create_string_buffer(size.value)
            _function(lib, 'nvrtcGetProgramLog', pointer, pointer)(handle, log)
            raise RuntimeError(f'NVRTC STD-LSD compilation failed ({status})\n{log.value.decode(errors="replace")}')
        size = C.c_size_t()
        if _function(lib, 'nvrtcGetPTXSize', pointer, C.POINTER(C.c_size_t))(handle, C.byref(size)):
            raise RuntimeError('NVRTC could not size STD-LSD PTX')
        ptx = C.create_string_buffer(size.value)
        if _function(lib, 'nvrtcGetPTX', pointer, pointer)(handle, ptx):
            raise RuntimeError('NVRTC could not read STD-LSD PTX')
        return ptx.raw
    finally:
        destroy(C.byref(handle))


class CudaStdDetector:
    """The default OpenCV STD configuration. Calls return owned NumPy arrays."""

    def __init__(self, device, optimized=False):
        import torch

        self.torch = torch
        self.device = torch.device('cuda', device)
        self.optimized = optimized
        self._lock = RLock()
        self._profile_records = ContextVar('cuda_lsd_profile', default=None)
        self._workspaces = lru_cache(maxsize=8)(self._allocate)
        self._readback_done = torch.cuda.Event(blocking=True)
        with torch.cuda.device(self.device):
            torch.empty(1, device=self.device)  # establish the active primary context
            self._driver = C.WinDLL('nvcuda.dll') if sys.platform == 'win32' else C.CDLL('libcuda.so.1')
            pointer = C.c_void_p
            self._launch = _function(self._driver, 'cuLaunchKernel', pointer, *([C.c_uint] * 7),
                                     pointer, C.POINTER(pointer), pointer)
            self._shared_limit = 0
            if optimized:
                get_attribute = _function(self._driver, 'cuDeviceGetAttribute', C.POINTER(C.c_int),
                                          C.c_int, C.c_int)
                optin = C.c_int()
                if get_attribute(C.byref(optin), 97, device) == 0:  # MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
                    self._shared_limit = max(0, min(optin.value - (1024*4 + 128*8), 10600*9))
            self._module, self._kernel, self._global_kernel = self._load_kernels(profile=False)
            self._profile_kernels = None

    def _load_kernels(self, profile):
        ptx = _compile(*self.torch.cuda.get_device_capability(self.device), self.optimized, profile)
        pointer = C.c_void_p
        module = pointer()
        load = _function(self._driver, 'cuModuleLoadData', C.POINTER(pointer), C.c_char_p)
        self._check(load(C.byref(module), ptx), 'load PTX')
        function = _function(self._driver, 'cuModuleGetFunction', C.POINTER(pointer), pointer, C.c_char_p)
        kernel = pointer()
        global_kernel = pointer()
        self._check(function(C.byref(kernel), module, b'std_lsd'), 'resolve kernel')
        if self.optimized:
            self._check(function(C.byref(global_kernel), module, b'std_lsd_global'), 'resolve global kernel')
            if self._shared_limit:
                set_attribute = _function(self._driver, 'cuFuncSetAttribute', pointer, C.c_int, C.c_int)
                self._check(set_attribute(kernel, 8, self._shared_limit), 'opt in to shared memory')
        return module, kernel, global_kernel

    @contextmanager
    def profile_batches(self):
        """Record a separate diagnostic pass on the calling thread."""
        with self._lock, self.torch.cuda.device(self.device):
            if self._profile_kernels is None:
                self._profile_kernels = self._load_kernels(profile=True)
        records = []
        token = self._profile_records.set(records)
        try:
            yield records
        finally:
            self._profile_records.reset(token)

    @staticmethod
    def _check(status, action):
        if status:
            raise RuntimeError(f'CUDA STD-LSD could not {action} (driver status {status})')

    @staticmethod
    def _scaled(image):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 2 or not image.size:
            raise ValueError('CUDA STD-LSD expects a nonempty 2-D uint8 image')
        smooth = cv2.GaussianBlur(image, (7, 7), .6 / .8)
        return cv2.resize(smooth, None, fx=.8, fy=.8, interpolation=cv2.INTER_LINEAR_EXACT)

    def _allocate(self, batch, height, width, capacity):
        torch = self.torch
        shape = (batch, height, width)
        device = self.device
        with torch.inference_mode(False):
            inp = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
            out = torch.empty((batch, 1+capacity, 5), dtype=torch.float64, pin_memory=True)
            image = torch.empty(shape, dtype=torch.uint8, device=device)
            scratch = [torch.empty(shape, dtype=dtype, device=device) for dtype in
                       (torch.float64, torch.float64, torch.uint8, torch.int32, torch.int32)]
            if self.optimized:
                scratch.append(torch.empty((*shape, 4), dtype=torch.float32, device=device))
            output = torch.empty(out.shape, dtype=torch.float64, device=device)
        return inp, out, image, scratch, output

    def _run(self, images, capacity):
        height, width = images[0].shape
        batch = len(images)
        records = self._profile_records.get()
        if records is not None:
            begin = perf_counter()
        host, result, frame, scratch, output = self._workspaces(batch, height, width, capacity)
        host_view = host.numpy()
        for target, image in zip(host_view, images):
            np.copyto(target, image)
        if records is None:
            frame.copy_(host, non_blocking=True)
        integers = C.c_int
        address = C.c_uint64
        log_tests = 5. * (math.log10(width) + math.log10(height)) / 2. + math.log10(11.)
        args = [address(frame.data_ptr()), integers(width), integers(height),
                C.c_double(2. / math.sin(math.pi * 22.5 / 180.)),
                integers(int(-log_tests / math.log10(.125))), integers(capacity),
                *(address(t.data_ptr()) for t in scratch), address(output.data_ptr())]
        stream = self.torch.cuda.current_stream(self.device)
        kernel, global_kernel = self._kernel, self._global_kernel
        shared = 0
        if self.optimized:
            pixels = width*height
            requested = 17*pixels if pixels <= 5600 else 9*pixels if pixels <= 10600 else 0
            if requested <= self._shared_limit:
                shared = requested
        if records is not None:
            staging_done = perf_counter()
            _, kernel, global_kernel = self._profile_kernels
            torch = self.torch
            with torch.inference_mode(False):
                device_timing = torch.empty((batch, 7), dtype=torch.int64, device=self.device)
                host_timing = torch.empty((batch, 7), dtype=torch.int64, pin_memory=True)
            events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
            args.append(address(device_timing.data_ptr()))
            events[0].record(stream)
            frame.copy_(host, non_blocking=True)
            events[1].record(stream)
            events[2].record(stream)
        if self.optimized and not shared:
            kernel = global_kernel
        parameters = (C.c_void_p * len(args))(*(C.addressof(arg) for arg in args))
        self._check(self._launch(kernel, batch, 1, 1, 128, 1, 1, shared,
                                stream.cuda_stream, parameters, None), 'launch kernel')
        if records is not None:
            events[3].record(stream)
            events[4].record(stream)
        result.copy_(output, non_blocking=True)
        if records is not None:
            events[5].record(stream)
            host_timing.copy_(device_timing, non_blocking=True)
        # The call remains synchronous. A blocking event lets the waiting
        # host thread sleep instead of polling while ordered growth runs.
        self._readback_done.record(stream)
        if records is not None:
            wait_start = perf_counter()
        self._readback_done.synchronize()
        if records is not None:
            wait_done = perf_counter()
        values = result.numpy()
        overflow = any(int(tile[0, 0]) > capacity for tile in values)
        detected = self._decode(values) if not overflow else None
        if records is not None:
            unpack_done = perf_counter()
            from ._cuda_lsd_profile import summarize

            timings = host_timing.numpy()
            records.append(dict(
                batch_tiles=batch, tile_shape=[height, width], shared_bytes=shared,
                h2d_bytes=host.numel(), d2h_bytes=result.numel()*result.element_size(),
                host_staging_ms=(staging_done-begin)*1e3, host_enqueue_ms=(wait_start-staging_done)*1e3,
                host_wait_ms=(wait_done-wait_start)*1e3, host_unpack_ms=(unpack_done-wait_done)*1e3,
                gpu_h2d_ms=events[0].elapsed_time(events[1]), gpu_kernel_ms=events[2].elapsed_time(events[3]),
                gpu_d2h_ms=events[4].elapsed_time(events[5]), kernel_phase_ms=summarize(timings),
                growth_calls=int(timings[:, 5].sum()), grown_pixels=int(timings[:, 6].sum()),
                overflow=overflow))
        if not overflow:
            return detected
        if capacity == width*height:
            raise RuntimeError('CUDA STD-LSD exceeded the region count bound')
        # A seed can emit at most one segment. Keep the exact output on textured tiles.
        return self._run(images, width*height)

    @staticmethod
    def _decode(values):
        detected = []
        flat = int(cv2.__version__.split('.')[0]) >= 5
        line_shape = (-1, 4) if flat else (-1, 1, 4)
        scalar_shape = (-1,) if flat else (-1, 1)
        for tile in values:
            count = int(tile[0, 0])
            rows = tile[1:1+count]
            if count:
                detected.append((rows[:, :4].astype(np.float32).reshape(line_shape),
                    rows[:, 4].copy().reshape(scalar_shape),
                    np.full(count, .125, np.float64).reshape(scalar_shape), None))
            else:
                detected.append((None, None, None, None))
        return detected

    def detect_many(self, inputs):
        groups = {}
        result = [None] * len(inputs)
        for index, image in enumerate(inputs):
            scaled = self._scaled(image)
            groups.setdefault(scaled.shape, []).append((index, scaled))
        with self._lock, self.torch.cuda.device(self.device):
            for (height, width), items in groups.items():
                # Bound retained workspace size. Batching here is intra-frame.
                for start in range(0, len(items), 16):
                    chunk = items[start:start+16]
                    found = self._run([tile for _, tile in chunk], min(width*height, 64))
                    for (index, _), outputs in zip(chunk, found):
                        result[index] = outputs
        return result

    def detect(self, image):
        return self.detect_many([image])[0]

    def synchronize(self):
        self.torch.cuda.current_stream(self.device).synchronize()


@lru_cache(maxsize=8)
def _detector(device, optimized=False):
    return CudaStdDetector(device, optimized)


_INIT_LOCK = RLock()


def get_detector(*, optimized=False):
    """Create the CUDA detector on explicit selection. No OpenCV fallback."""
    try:
        import torch
    except (ImportError, OSError) as error:
        raise RuntimeError('CUDA STD-LSD requires CUDA-enabled PyTorch') from error
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA STD-LSD requested but PyTorch has no CUDA device')
    with _INIT_LOCK:
        return _detector(torch.cuda.current_device(), optimized)


def backend_status(*, optimized=False):
    detector = get_detector(optimized=optimized)
    torch = detector.torch
    source = _source_file(optimized)
    return dict(device=torch.cuda.get_device_name(detector.device), torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda, capability=list(torch.cuda.get_device_capability(detector.device)),
                opencv_version=cv2.__version__, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
