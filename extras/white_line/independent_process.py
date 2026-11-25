"""Synchronous complete-frame lanes with one private interpreter per caller.

Each admitted caller owns one lane until its reply has been received. There is
no dispatcher thread, Future, callback or frame-order queue. Inputs are borrowed
until ``process`` returns; callers must keep image, mask and camera inputs stable.
Waiting for a free lane and all image copies/transport remain inside pool time.
"""
from __future__ import annotations

from concurrent.futures.process import BrokenProcessPool
from copy import deepcopy
import ctypes
from dataclasses import dataclass, field
import inspect
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import select
import signal
import struct
from threading import Condition, RLock, get_ident
from time import perf_counter, sleep

import numpy as np

from .observation_preprocessing import prepare_local_observation_frame
from .parallel_observation import (_error_record, _InputLayout, _input_layouts,
                                   _numeric_warmup, _opencv_flags, _remote_error, _touch_pages,
                                   borrowed_input_scope)


_ALPHA_FIELDS = ('protection_alpha', 'raw_protection_alpha')
_ALPHA_DESCRIPTION = struct.Struct('<5Q')
_ALPHA_DESCRIPTION_MAGIC = b'WLA1'


def _initialize_worker(flags, options, index):
    import cv2
    from .full_line import FullLineSegmenter
    cv2.setUseOptimized(flags['optimized'])
    ipp = getattr(cv2, 'ipp', None)
    for name, setter in (('ipp', 'setUseIPP'), ('ipp_not_exact', 'setUseIPP_NotExact')):
        if name in flags:
            getattr(ipp, setter)(flags[name])
    cv2.setNumThreads(1)  # Private child only; never changes caller settings.
    options = dict(options)
    options['processing_mode'] = 'independent'
    # Compatibility with pre-lane FullLineSegmenter snapshots used as fixtures.
    if 'independent_workers' in inspect.signature(FullLineSegmenter).parameters:
        options['independent_workers'] = 0
    backend = (options.get('observer_options') or {}).get('backend', 'auto')
    native = dict(available=None, reason='explicit_python')
    if backend != 'python':
        from ._native_lsd import backend_status
        native = backend_status()
    numeric = _numeric_warmup()
    core = FullLineSegmenter(**options)
    try:
        observers = core.start_observers()
    except BaseException:
        core.close()
        raise
    return core, dict(pid=os.getpid(), lane_index=index, opencv_threads=cv2.getNumThreads(),
        opencv_flags=_opencv_flags(), native_available=native['available'],
        native_reason=native['reason'], native_source_sha256=native.get('source_sha256'),
        native_binary_sha256=native.get('binary_sha256'), observers=observers, **numeric)


def _release_mappings(cache):
    while cache:
        _, entry = cache.popitem()
        _, handle, array = entry
        entry = array = None
        handle.close()


def _release_lane_mappings(core, cache):
    # The outer owner may unlink immediately after this worker's flush ACK.
    # Every nested reader must therefore release its borrowed mapping first.
    inner = None if core is None else getattr(core, '_process_pool', None)
    if inner is not None:
        inner.flush_borrowed_inputs()
    _release_mappings(cache)


def _mapped_input(cache, key, descriptor, *, writable=False):
    old = cache.get(key)
    if old is not None and old[0] == descriptor:
        return old[2]
    if old is not None:
        raise RuntimeError('Shared input changed without a release handshake')
    if descriptor is None:
        return None
    name, shape, dtype = descriptor
    handle = shared_memory.SharedMemory(name=name, create=False)
    try:
        array = np.ndarray(shape, dtype=np.dtype(dtype), buffer=handle.buf)
        array.setflags(write=writable)
    except BaseException:
        handle.close()
        raise
    cache[key] = (descriptor, handle, array)
    return array


def _output_layout(frame_shape):
    capacity = 6 * int(frame_shape[0]) * int(frame_shape[1]) * 4
    if capacity > np.iinfo(np.intp).max:
        raise ValueError('Shared alpha output exceeds addressable memory')
    return _InputLayout((capacity,), np.dtype(np.uint8))


def _pack_output(result, output, *, compact=False):
    """Replace only the two alpha fields by lossless shared-array descriptors."""
    arrays, offset = [], 0
    for index, region in enumerate(result.regions):
        for name in _ALPHA_FIELDS:
            array = getattr(region, name)
            if array is None:
                continue
            if (not isinstance(array, np.ndarray) or array.ndim != 2
                    or array.dtype != np.dtype(np.float32)):
                raise ValueError('Shared alpha output requires two-dimensional float32 arrays')
            if offset + array.nbytes > output.nbytes:
                raise ValueError('Shared alpha output exceeds the prepared frame capacity')
            arrays.append((index, name, array, offset))
            offset += array.nbytes
    descriptions = bytearray(_ALPHA_DESCRIPTION_MAGIC) if compact else []
    for index, name, array, position in arrays:
        destination = np.ndarray(array.shape, array.dtype, buffer=output, offset=position)
        np.copyto(destination, array)
        setattr(result.regions[index], name, None)
        if compact:
            descriptions.extend(_ALPHA_DESCRIPTION.pack(index, _ALPHA_FIELDS.index(name), position,
                                                       *array.shape))
        else:
            descriptions.append(dict(region_index=index, field=name, offset=position,
                shape=tuple(array.shape), dtype=array.dtype.str))
    return bytes(descriptions) if compact else descriptions, offset


def _unpack_output(result, output, descriptions):
    seen, position = set(), 0
    source = None
    try:
        compact = isinstance(descriptions, bytes)
        if compact:
            if (not descriptions.startswith(_ALPHA_DESCRIPTION_MAGIC) or
                    (len(descriptions)-len(_ALPHA_DESCRIPTION_MAGIC)) % _ALPHA_DESCRIPTION.size):
                raise BrokenProcessPool('Invalid independent compact output descriptors')
            records = _ALPHA_DESCRIPTION.iter_unpack(descriptions[len(_ALPHA_DESCRIPTION_MAGIC):])
        elif isinstance(descriptions, list):
            records = descriptions
        else:
            raise BrokenProcessPool('Invalid independent shared output descriptors')
        for description in records:
            try:
                if compact:
                    index, field, offset, height, width = description
                    if field >= len(_ALPHA_FIELDS):
                        raise ValueError('Invalid compact alpha field')
                    name, shape, dtype = _ALPHA_FIELDS[field], (height, width), np.dtype(np.float32)
                else:
                    index, name = description['region_index'], description['field']
                    offset, shape, dtype = description['offset'], description['shape'], np.dtype(description['dtype'])
                if (type(index) is not int or not 0 <= index < len(result.regions)
                        or name not in _ALPHA_FIELDS
                        or (index, name) in seen or type(offset) is not int or offset != position
                        or not isinstance(shape, (tuple, list)) or len(shape) != 2
                        or any(type(value) is not int or value < 0 for value in shape)
                        or dtype != np.dtype(np.float32)):
                    raise ValueError('Invalid shared alpha descriptor')
                size = int(shape[0]) * int(shape[1]) * dtype.itemsize
                if offset + size > output.nbytes or getattr(result.regions[index], name) is not None:
                    raise ValueError('Shared alpha descriptor exceeds output bounds')
                source = np.ndarray(tuple(shape), dtype, buffer=output, offset=offset)
                setattr(result.regions[index], name, np.array(source, copy=True, order='C'))
                source = None
                seen.add((index, name))
                position += size
            except (KeyError, TypeError, ValueError, IndexError) as error:
                raise BrokenProcessPool('Invalid independent shared output response') from error
        return position
    finally:
        # An allocation failure/interrupt traceback must not retain a mapped
        # shared view after the synchronous caller relinquishes its lane.
        output = source = None


def _run_frame(core, cache, payload):
    method, image_descriptor, mask_descriptor, output_descriptor, frame_id, timestamp, kwargs, dispatched = payload
    started = perf_counter()
    before = len(cache)
    image = mask = output = None
    try:
        image = _mapped_input(cache, 'frame', image_descriptor)
        mask = _mapped_input(cache, 'mask', mask_descriptor)
        output = _mapped_input(cache, 'output', output_descriptor, writable=True)
        attached = perf_counter()
        arguments = dict(kwargs)
        arguments['occlusion_mask'] = mask
        arguments['processing_mode'] = 'independent'
        with borrowed_input_scope(image, mask, image_descriptor, mask_descriptor):
            result = getattr(core, method)(image, frame_id, timestamp, **arguments)
        computed = perf_counter()
        minimal = getattr(core, 'diagnostics_level', 'full') == 'minimal'
        descriptions, output_bytes = _pack_output(result, output, compact=minimal)
        ready = perf_counter()
        return result, dict(pid=os.getpid(), queue_delay_ms=(started-dispatched)*1000.,
            attach_ms=(attached-started)*1000., worker_core_ms=(computed-attached)*1000.,
            worker_envelope_ms=(ready-started)*1000., result_ready_counter=ready,
            worker_output_copy_ms=(ready-computed)*1000., output_bytes=output_bytes,
            output_buffer_capacity_bytes=output.nbytes,
            output_descriptor_protocol='compact-v1' if minimal else 'records-v1',
            cached_mappings=len(cache), mapping_reused=before == len(cache)), descriptions
    finally:
        image = mask = output = None


def _prepare_lane(core, cache, payload):
    image_descriptor, mask_descriptor, output_descriptor, frame_shape, mask_dtype = payload
    frame = _mapped_input(cache, 'frame', image_descriptor)
    mask = _mapped_input(cache, 'mask', mask_descriptor)
    output = _mapped_input(cache, 'output', output_descriptor, writable=True)
    touched = _touch_pages(frame, mask, output)
    core.start_observers()
    inner = getattr(core, '_process_pool', None)
    preparation = None if inner is None else inner.prepare_borrowed(
        frame_shape, image_descriptor, mask_descriptor)
    return dict(pid=os.getpid(), cached_mappings=len(cache), inner_preparation=preparation,
        no_images=True, frame_observations=0, **touched)


def _lane_worker(connection, flags, options, index):
    core, cache = None, {}
    try:
        try:
            core, info = _initialize_worker(flags, options, index)
            connection.send(('ready', 0, info))
        except BaseException as error:
            connection.send(('startup_error', 0, _error_record(error)))
            return
        while True:
            payload = result = None
            try:
                command, sequence, payload = connection.recv()
            except EOFError:
                return
            if command == 'stop':
                core.close()
                core = None
                _release_mappings(cache)
                connection.send(('stopped', sequence, None))
                return
            try:
                if command == 'frame':
                    result = _run_frame(core, cache, payload)
                elif command == 'prepare':
                    result = _prepare_lane(core, cache, payload)
                elif command == 'flush':
                    _release_lane_mappings(core, cache)
                    result = os.getpid()
                else:
                    raise ValueError('Unknown independent lane command')
            except Exception as error:
                connection.send(('error', sequence, _error_record(error)))
            else:
                connection.send(('ok', sequence, result))
            finally:
                # Never retain a previous result, request or borrowed image.
                payload = result = None
    finally:
        try:
            if core is not None:
                core.close()
        finally:
            try:
                _release_mappings(cache)
            finally:
                connection.close()


@dataclass
class _Buffer:
    memory: shared_memory.SharedMemory
    array: np.ndarray

    @property
    def descriptor(self):
        return self.memory.name, self.array.shape, self.array.dtype.str

    def close(self):
        self.array = None
        try:
            self.memory.close()
        finally:
            try:
                self.memory.unlink()
            except FileNotFoundError:
                pass


@dataclass
class _Lane:
    index: int
    process: object
    connection: object
    buffers: dict = field(default_factory=dict)
    sequence: int = 0
    child_pids: tuple = ()
    child_leases: list = field(default_factory=list)
    in_flight: bool = False


class _ChildLease:
    """Hold an OS process reference so cleanup cannot hit a reused child PID."""
    def __init__(self, pid):
        self.pid, self.handle, self.kernel = pid, None, None
        self._identity = None
        if os.name == 'nt':
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel.TerminateProcess.restype = ctypes.c_int
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel.CloseHandle.restype = ctypes.c_int
            kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel.WaitForSingleObject.restype = ctypes.c_uint32
            handle = kernel.OpenProcess(0x00100001, False, pid)  # SYNCHRONIZE | PROCESS_TERMINATE
            if not handle:
                raise OSError(ctypes.get_last_error(), 'Could not retain owned observer process')
            self.handle, self.kernel = handle, kernel
        elif hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
            self.handle = os.pidfd_open(pid, 0)
        else:
            record = self._proc_identity()
            self._identity = None if record is None else record[0]

    def _proc_identity(self):
        # On Linux without pidfds, creation ticks identify this exact PID.
        # Other platforms retain resources rather than signal an unverified PID.
        try:
            with open(f'/proc/{self.pid}/stat', encoding='ascii') as source:
                record = source.read()
        except FileNotFoundError:
            return None
        fields = record[record.rfind(')')+2:].split()
        return fields[19], fields[0]  # starttime and state, excluding process name

    def terminate(self):
        try:
            if self.kernel is not None:
                self.kernel.TerminateProcess(self.handle, 1)
            elif self.handle is not None:
                signal.pidfd_send_signal(self.handle, signal.SIGTERM)
            else:
                current = self._proc_identity()
                if current is None and self._identity is not None:
                    return
                if current is not None and current[0] != self._identity:
                    return  # The original owned process has already exited.
                if self._identity is None:
                    try:
                        os.kill(self.pid, 0)
                    except ProcessLookupError:
                        return
                    raise RuntimeError('Cannot terminate an owned observer without verified process identity')
                os.kill(self.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    def wait(self, timeout):
        """Confirm this exact owned process exited, without assuming terminate is synchronous."""
        timeout = max(0., float(timeout))
        if self.kernel is not None:
            status = self.kernel.WaitForSingleObject(self.handle, min(0xfffffffe, int(timeout*1000.+.999)))
            if status == 0:
                return True
            if status == 0x102:
                return False
            raise OSError(ctypes.get_last_error(), 'Could not wait for owned observer process')
        if self.handle is not None:
            ready, _, _ = select.select([self.handle], [], [], timeout)
            return bool(ready)
        deadline = perf_counter()+timeout
        while True:
            try:
                os.kill(self.pid, 0)
            except ProcessLookupError:
                return True
            current = self._proc_identity()
            if current is not None:
                if self._identity is None:
                    raise RuntimeError('Cannot verify the owned observer process identity')
                if current[0] != self._identity or current[1] in ('Z', 'X'):
                    return True
            else:
                if self._identity is not None:
                    return True
                raise RuntimeError('Cannot verify the owned observer process identity')
            remaining = deadline-perf_counter()
            if remaining <= 0.:
                return False
            sleep(min(.01, remaining))

    def close(self):
        if self.handle is not None:
            if self.kernel is not None:
                self.kernel.CloseHandle(self.handle)
            else:
                os.close(self.handle)
            self.handle = None


class IndependentProcessPool:
    """Bounded persistent lanes; concurrent callers synchronously get own results.

    ``start()`` spawns workers and prestarts their configured parent observers,
    without processing an image. Omitted startup is included in the first call.
        Each lane owns one image, optional mask and one lossless output allocation.
        Output reserves six full-frame float32 alpha planes (47.46 MiB at 1080p
        per lane); returned arrays own their memory independently of that storage.
        Capacity
    waiters retain only their caller-owned inputs; they consume no shared lane.
    ``close()`` rejects new/waiting work and waits for all active readers before
    stopping children and releasing buffers. A broken channel poisons the pool;
    ordinary core validation errors leave its lane available for another call.
    """
    response_timeout_s = 30.
    cleanup_timeout_s = 5.

    def __init__(self, workers, core_options):
        if (isinstance(workers, bool) or not isinstance(workers, (int, np.integer))
                or not 1 <= workers <= 32):
            raise ValueError('workers must be an integer in [1,32]')
        if not isinstance(core_options, dict):
            raise ValueError('core_options must be a dictionary')
        self.workers, self.core_options = int(workers), deepcopy(core_options)
        self._condition = Condition(RLock())
        self._lanes, self._available = [], []
        self._active, self._active_threads = 0, {}
        self._closed = self._closing = False
        self._broken = None  # Message only: no retained exceptions/tracebacks.
        self._flags = None
        self._completed = self._submitted = 0
        self.startup_info = dict(started=False, startup_ms=0., workers=[])
        self.preparation_info = {}

    def _check_open(self):
        if self._closed or self._closing:
            raise RuntimeError('IndependentProcessPool is closed')
        if self._broken is not None:
            raise BrokenProcessPool(self._broken)

    def _start_locked(self):
        self._check_open()
        if self._lanes:
            return deepcopy(self.startup_info)
        started = perf_counter()
        context, self._flags = mp.get_context('spawn'), _opencv_flags()
        try:
            for index in range(self.workers):
                parent, child = context.Pipe(duplex=True)
                process = context.Process(target=_lane_worker,
                    args=(child, self._flags, self.core_options, index),
                    name=f'white-line-frame-{index}', daemon=False)
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self._lanes.append(_Lane(index, process, parent))
            deadline, infos = started + self.response_timeout_s, []
            for lane in self._lanes:
                if not lane.connection.poll(max(0., deadline-perf_counter())):
                    raise TimeoutError('Independent frame workers did not initialize in time')
                kind, sequence, info = lane.connection.recv()
                if kind == 'startup_error':
                    raise _remote_error(info)
                if kind != 'ready' or sequence != 0:
                    raise BrokenProcessPool('Unexpected independent startup response')
                records = info.get('observers', {}).get('workers', [])
                lane.child_pids = tuple(record['pid'] for record in
                    (records if isinstance(records, list) else [])
                    if isinstance(record, dict) and 'pid' in record)
                for pid in lane.child_pids:
                    lane.child_leases.append(_ChildLease(pid))
                infos.append(info)
            self._available = list(self._lanes)
            self.startup_info = dict(started=True, startup_ms=(perf_counter()-started)*1000.,
                workers=infos, transport='private_frame_lanes', processing_mode='independent',
                startup_scope='spawn/import/native initialization, fixed non-image SVD/det/inv/unique warmup and observer startup; no images')
            return deepcopy(self.startup_info)
        except BaseException:
            self._broken = 'Independent process startup failed; close and recreate the pool'
            self._shutdown_lanes(force=True)
            raise

    def start(self):
        with self._condition:
            return self._start_locked()

    def prepare(self, frame_shape, *, occlusion_dtype=None):
        """Allocate/touch/map lane and nested observer resources without images.

        Preparation is explicit and requires an idle pool. It submits no frames,
        runs no line/raster algorithm, and leaves frame counters unchanged.
        """
        frame, mask = _input_layouts(frame_shape, occlusion_dtype)
        started = perf_counter()
        with self._condition:
            self._check_open()
            if self._active:
                raise RuntimeError('Cannot prepare independent resources during active calls')
            self._start_locked()
            if _opencv_flags() != self._flags:
                raise RuntimeError('OpenCV numeric flags changed; create a new independent pool')
            requests = []
            try:
                mark = perf_counter()
                for lane in self._lanes:
                    image_descriptor, mask_descriptor, output_descriptor = self._ensure_inputs(lane, frame, mask)
                    for buffer in lane.buffers.values():
                        buffer.array.fill(0)
                    requests.append((lane, self._send(lane, 'prepare',
                        (image_descriptor, mask_descriptor, output_descriptor, frame.shape,
                         None if mask is None else mask.dtype.str))))
                allocation_and_dispatch_ms = (perf_counter()-mark)*1000.
                infos, failure = [], None
                for lane, sequence in requests:
                    kind, payload = self._receive(lane, sequence)
                    if kind == 'error':
                        if failure is None:
                            failure = _remote_error(payload)
                    elif kind == 'ok':
                        infos.append(dict(lane_index=lane.index, **payload))
                    else:
                        raise BrokenProcessPool('Unexpected stop while preparing frame resources')
                if failure is not None:
                    raise failure
                self.preparation_info = dict(total_ms=(perf_counter()-started)*1000.,
                    allocation_and_dispatch_ms=allocation_and_dispatch_ms,
                    frame_shape=list(frame.shape), occlusion_dtype=None if mask is None else mask.dtype.str,
                    shared_buffer_bytes=sum(buffer.array.nbytes for lane in self._lanes
                                            for buffer in lane.buffers.values()),
                    output_buffer_capacity_bytes=sum(lane.buffers['output'].array.nbytes
                                                     for lane in self._lanes),
                    no_images=True, frame_observations=0, submitted=self._submitted,
                    completed=self._completed, workers=infos)
                return deepcopy(self.preparation_info)
            except BaseException as error:
                if isinstance(error, BrokenProcessPool) or any(lane.in_flight for lane in self._lanes):
                    self._broken = f'{type(error).__name__}: {error}'
                    self._condition.notify_all()
                raise

    def _send(self, lane, command, payload=None):
        if lane.in_flight:
            raise BrokenProcessPool('Independent lane has an unconsumed request')
        lane.sequence += 1
        # Mark before send: an interrupt can occur after a partial write or
        # after the worker has begun reading but before send returns.
        lane.in_flight = True
        try:
            lane.connection.send((command, lane.sequence, payload))
        except (EOFError, OSError, ValueError) as error:
            raise BrokenProcessPool(f'Independent lane {lane.index} send failed') from error
        return lane.sequence

    def _receive(self, lane, sequence):
        try:
            if not lane.connection.poll(self.response_timeout_s):
                raise TimeoutError('Independent worker response timed out')
            kind, received, payload = lane.connection.recv()
        except (EOFError, OSError, ValueError, TimeoutError) as error:
            raise BrokenProcessPool(f'Independent lane {lane.index} receive failed: {error}') from error
        if sequence != received or kind not in ('ok', 'error', 'stopped'):
            raise BrokenProcessPool('Independent worker reply did not match its request')
        lane.in_flight = False
        return kind, payload

    def _ensure_inputs(self, lane, frame, mask):
        sources = dict(frame=frame, mask=mask, output=_output_layout(frame.shape))
        replaced = any(key in lane.buffers and (source is None
            or lane.buffers[key].array.shape != source.shape
            or lane.buffers[key].array.dtype != source.dtype) for key, source in sources.items())
        if replaced:
            kind, payload = self._receive(lane, self._send(lane, 'flush'))
            if kind != 'ok' or payload != lane.process.pid:
                raise BrokenProcessPool('Independent worker did not release shared inputs')
            for buffer in lane.buffers.values():
                buffer.close()
            lane.buffers.clear()
        for key, source in sources.items():
            if source is None:
                continue
            if key not in lane.buffers:
                memory = shared_memory.SharedMemory(create=True, size=source.nbytes)
                lane.buffers[key] = _Buffer(memory, np.ndarray(source.shape, source.dtype, buffer=memory.buf))
        return (lane.buffers['frame'].descriptor,
                None if mask is None else lane.buffers['mask'].descriptor,
                lane.buffers['output'].descriptor)

    def _copy_inputs(self, lane, frame, mask):
        descriptors = self._ensure_inputs(lane, frame, mask)
        np.copyto(lane.buffers['frame'].array, frame)
        if mask is not None:
            np.copyto(lane.buffers['mask'].array, mask)
        return descriptors

    def process_timed(self, method, frame, frame_id, timestamp_ms, options, started):
        """Attach the whole synchronous call's transport costs to the worker result."""
        result = self.process(method, frame, frame_id, timestamp_ms, options)
        transport = result.diagnostics['independent_process']
        transport['worker_pipeline_ms'] = dict(result.timings_ms)
        # The unpickled diagnostics belong to this call and can be shared in its result.
        transport['worker_process_observers'] = result.diagnostics.get('process_observers')
        transport['worker_independent_workers'] = result.diagnostics.get('independent_workers', 0)
        result.diagnostics['independent_workers'] = self.workers
        result.timings_ms['worker_core'] = result.timings_ms['total']
        result.timings_ms['frame_lane_wait'] = transport['lane_wait_ms']
        result.timings_ms['frame_input_copy'] = transport['copy_ms']
        result.timings_ms['total'] = (perf_counter()-started)*1000.
        return result

    def process(self, method, frame, frame_id, timestamp_ms, kwargs):
        started = perf_counter()
        if method not in ('process', 'process_projected'):
            raise ValueError('method must be process or process_projected')
        if not isinstance(kwargs, dict):
            raise ValueError('kwargs must be a dictionary')
        arguments = dict(kwargs)
        if arguments.get('processing_mode') not in (None, 'independent'):
            raise ValueError('IndependentProcessPool accepts independent processing only')
        arguments.pop('processing_mode', None)
        mask = arguments.pop('occlusion_mask', None)
        mark = perf_counter()
        prepare_local_observation_frame(frame, occlusion_mask=mask)
        validation_ms = (perf_counter()-mark)*1000.
        thread, lane = get_ident(), None
        waiting = perf_counter()
        startup_this_call_ms = 0.
        with self._condition:
            lane_lock_wait_ms = (perf_counter()-waiting)*1000.
            self._check_open()
            needs_start = not self._lanes
            startup_mark = perf_counter()
            if needs_start:
                self._start_locked()
                startup_this_call_ms = (perf_counter()-startup_mark)*1000.
            if _opencv_flags() != self._flags:
                raise RuntimeError('OpenCV numeric flags changed; create a new independent pool')
            lane_capacity_wait_ms, lane_capacity_wait_count = 0., 0
            while not self._available:
                capacity_started = perf_counter()
                self._condition.wait()
                lane_capacity_wait_ms += (perf_counter()-capacity_started)*1000.
                lane_capacity_wait_count += 1
                self._check_open()
            lane_wait_ms = max(0., (perf_counter()-waiting)*1000.-startup_this_call_ms)
            lane_entry_ms = max(0., lane_wait_ms-lane_lock_wait_ms-lane_capacity_wait_ms)
            lane = self._available.pop(0)
            self._active += 1
            self._submitted += 1
            self._active_threads[thread] = self._active_threads.get(thread, 0) + 1
        broken = False
        try:
            mark = perf_counter()
            image_descriptor, mask_descriptor, output_descriptor = self._copy_inputs(lane, frame, mask)
            copy_ms = (perf_counter()-mark)*1000.
            dispatched = perf_counter()
            sequence = self._send(lane, 'frame', (method, image_descriptor, mask_descriptor, output_descriptor,
                frame_id, timestamp_ms, arguments, dispatched))
            sent = perf_counter()
            kind, payload = self._receive(lane, sequence)
            received = perf_counter()
            if kind == 'error':
                raise _remote_error(payload)
            if kind != 'ok':
                raise BrokenProcessPool('Unexpected independent stop reply')
            result, worker, descriptions = payload
            mark = perf_counter()
            output_bytes = _unpack_output(result, lane.buffers['output'].array, descriptions)
            caller_output_copy_ms = (perf_counter()-mark)*1000.
            if output_bytes != worker['output_bytes']:
                raise BrokenProcessPool('Independent shared output byte count did not match')
            result.diagnostics['independent_process'] = dict(worker,
                lane_index=lane.index, request_seq=sequence, lane_wait_ms=lane_wait_ms,
                lane_lock_wait_ms=lane_lock_wait_ms, lane_capacity_wait_ms=lane_capacity_wait_ms,
                lane_capacity_wait_count=lane_capacity_wait_count, lane_entry_ms=lane_entry_ms,
                startup_this_call_ms=startup_this_call_ms,
                validation_ms=validation_ms, copy_ms=copy_ms, send_ms=(sent-dispatched)*1000.,
                wait_worker_and_return_ms=(received-sent)*1000.,
                caller_output_copy_ms=caller_output_copy_ms,
                return_delay_ms=(received-worker['result_ready_counter'])*1000.,
                pool_total_ms=(perf_counter()-started)*1000.,
                input_copy_bytes=frame.nbytes + (0 if mask is None else mask.nbytes),
                shared_buffer_bytes=sum(value.array.nbytes for value in lane.buffers.values()),
                transport='private_frame_lanes', resource_wait_excluded_from_worker_core=True)
            return result
        except BaseException as error:
            # Any interrupted protocol exchange leaves an uncertain reader.
            # Preserve the original caller exception, poison the pool, and
            # retain shared buffers until close has stopped every reader.
            if isinstance(error, BrokenProcessPool) or lane.in_flight:
                broken = True
                with self._condition:
                    self._broken = f'{type(error).__name__}: {error}'
                    self._condition.notify_all()
            raise
        finally:
            with self._condition:
                self._active -= 1
                self._completed += 1
                self._active_threads[thread] -= 1
                if not self._active_threads[thread]:
                    del self._active_threads[thread]
                if not broken:
                    self._available.append(lane)
                self._condition.notify_all()

    def snapshot(self):
        with self._condition:
            return dict(closed=self._closed, closing=self._closing, broken=self._broken,
                workers=self.workers, active_calls=self._active, submitted=self._submitted,
                completed=self._completed, available_lanes=[lane.index for lane in self._available],
                pids=[lane.process.pid for lane in self._lanes])

    def _shutdown_lanes(self, force=False):
        lanes = list(self._lanes)
        self._available.clear()
        requests = []
        if not force:
            for lane in lanes:
                if lane.process.is_alive():
                    try:
                        requests.append((lane, self._send(lane, 'stop')))
                    except BrokenProcessPool:
                        pass
            for lane, sequence in requests:
                try:
                    self._receive(lane, sequence)
                except BrokenProcessPool:
                    pass
        for lane in lanes:
            lane.process.join(timeout=2.)
            alive = lane.process.is_alive()
            if force or alive:
                # Nested observers are known persistent children reported at
                # startup. Stop them as well when normal worker-finally cleanup
                # cannot run; never enumerate/terminate unrelated processes.
                for lease in lane.child_leases:
                    try:
                        lease.terminate()
                    except (OSError, ProcessLookupError):
                        pass
                if alive:
                    lane.process.terminate()
                    lane.process.join(timeout=2.)
                deadline = perf_counter()+self.cleanup_timeout_s
                for lease in lane.child_leases:
                    if not lease.wait(max(0., deadline-perf_counter())):
                        raise TimeoutError('An owned nested observer did not exit; shared resources retained for cleanup retry')
            lane.connection.close()
            if lane.process.is_alive():
                raise RuntimeError('Independent worker could not be stopped; shared inputs retained')
            for buffer in lane.buffers.values():
                buffer.close()
            lane.buffers.clear()
            for lease in lane.child_leases:
                lease.close()
            lane.child_leases.clear()
            lane.process.close()
            self._lanes.remove(lane)

    def close(self):
        with self._condition:
            if self._closed:
                return
            if self._active_threads.get(get_ident(), 0):
                raise RuntimeError('Cannot close independent pool from an active caller')
            if self._closing:
                while self._closing:
                    self._condition.wait()
                if self._closed:
                    return
                raise RuntimeError('Concurrent independent pool close failed; retry close')
            self._closing = True
            self._condition.notify_all()
            while self._active:
                self._condition.wait()
        try:
            self._shutdown_lanes(force=self._broken is not None)
        except BaseException:
            with self._condition:
                self._closing = False
                self._broken = 'Independent pool cleanup failed; retry close before releasing the pool'
                self._condition.notify_all()
            raise
        else:
            with self._condition:
                self._closed = True
                self._closing = False
                self._condition.notify_all()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
