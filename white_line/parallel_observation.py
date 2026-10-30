"""Bounded synchronous parent observations in persistent spawned processes.

Only one frame is in flight per pool. The parent owns two reusable shared-memory
allocations (image and optional mask), and every submitted reader is joined
before those allocations can be reused, resized or released. Workers receive
descriptors and geometry, not pickled images. Result arrays are independently
owned and returned in the caller's original parent order.
"""
from __future__ import annotations

from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
import multiprocessing as mp
from multiprocessing import shared_memory
from multiprocessing.reduction import ForkingPickler
import math
import os
from threading import Lock
from time import perf_counter
import traceback

import numpy as np

from .observations import LineGeometry
from .observation_preprocessing import LocalObservationFrame, prepare_local_observation_frame


_WORKER_INFO = None
_SHARED_CACHE = {}
_MAPPING_OPENS = 0
_BORROWED_INPUTS = ContextVar('white_line_borrowed_inputs', default=None)
_COALESCE_SHORT_PARENT = False


@contextmanager
def borrowed_input_scope(frame, mask, frame_descriptor, mask_descriptor):
    """Expose descriptor identity to this call only; never retain input arrays."""
    token = _BORROWED_INPUTS.set((id(frame), id(mask), (frame_descriptor, mask_descriptor)))
    try:
        yield
    finally:
        _BORROWED_INPUTS.reset(token)


def current_borrowed_inputs(frame, mask=None):
    value = _BORROWED_INPUTS.get()
    return value[2] if value is not None and value[:2] == (id(frame), id(mask)) else None


def _opencv_flags():
    import cv2
    flags = dict(optimized=bool(cv2.useOptimized()))
    ipp = getattr(cv2, 'ipp', None)
    for name, getter, setter in (('ipp', 'useIPP', 'setUseIPP'),
                                 ('ipp_not_exact', 'useIPP_NotExact', 'setUseIPP_NotExact')):
        if callable(getattr(ipp, getter, None)) and callable(getattr(ipp, setter, None)):
            flags[name] = bool(getattr(ipp, getter)())
    return flags


def _numeric_warmup():
    """Initialize NumPy's fit/uncertainty backends using fixed constants only.

    This pays interpreter-local lazy numeric initialization during explicit
    startup. It neither observes an image nor caches a fit or live-frame result.
    """
    started = perf_counter()
    matrix = np.array([[0., .1], [1., -.2], [2., .4], [3., .2],
                       [4., -.1], [5., .3], [6., -.3], [7., .5]], np.float64)
    np.linalg.svd(matrix, full_matrices=False)
    information = np.array([[2., .25], [.25, 1.]], np.float64)
    np.linalg.det(information)
    np.linalg.inv(information)
    # NumPy may lazily import numpy.ma on its first unique operation. Pay that
    # interpreter-local import during startup, rather than the first live fit.
    np.unique(np.array([0, 1, 1], np.int64))
    return dict(numeric_warmup_ms=(perf_counter()-started)*1000.,
        numeric_warmup_operations=[dict(name='numpy.linalg.svd', input_shape=[8, 2],
            dtype='float64', full_matrices=False, calls=1),
            dict(name='numpy.linalg.det', input_shape=[2, 2], dtype='float64', calls=1),
            dict(name='numpy.linalg.inv', input_shape=[2, 2], dtype='float64', calls=1),
            dict(name='numpy.unique', input_shape=[3], dtype='int64', calls=1)],
        numeric_warmup_source='fixed_non_image_constants', image_warmup=False)


@dataclass(frozen=True)
class _InputLayout:
    shape: tuple
    dtype: np.dtype

    @property
    def nbytes(self):
        return math.prod(self.shape) * self.dtype.itemsize


def _input_layouts(frame_shape, occlusion_dtype):
    """Validate resource metadata without creating or reading an input image."""
    if (not isinstance(frame_shape, (tuple, list)) or len(frame_shape) != 3
            or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                   for value in frame_shape)
            or min(frame_shape[:2]) < 2 or frame_shape[2] != 3):
        raise ValueError('frame_shape must be integer HxWx3 with H and W at least two')
    frame = _InputLayout(tuple(map(int, frame_shape)), np.dtype(np.uint8))
    mask = None
    if occlusion_dtype is not None:
        try:
            dtype = np.dtype(occlusion_dtype)
        except (TypeError, ValueError) as error:
            raise ValueError('occlusion_dtype must be a real boolean/integer/float dtype') from error
        if dtype.kind not in 'buif':
            raise ValueError('occlusion_dtype must be a real boolean/integer/float dtype')
        mask = _InputLayout(frame.shape[:2], dtype)
    if any(layout is not None and layout.nbytes > np.iinfo(np.intp).max for layout in (frame, mask)):
        raise ValueError('Shared input shape exceeds addressable memory')
    return frame, mask


def _borrowed_layouts(frame_shape, frame_descriptor, mask_descriptor):
    try:
        if mask_descriptor is not None and (not isinstance(mask_descriptor, (tuple, list))
                or len(mask_descriptor) != 3):
            raise ValueError('Invalid borrowed mask descriptor')
        frame, mask = _input_layouts(frame_shape,
            None if mask_descriptor is None else mask_descriptor[2])
        normalized = []
        for descriptor, layout in ((frame_descriptor, frame), (mask_descriptor, mask)):
            if layout is None:
                normalized.append(None)
                continue
            if (not isinstance(descriptor, (tuple, list)) or len(descriptor) != 3
                    or not isinstance(descriptor[0], str) or not descriptor[0]
                    or tuple(descriptor[1]) != layout.shape or np.dtype(descriptor[2]) != layout.dtype):
                raise ValueError('Borrowed input descriptor does not match frame metadata')
            normalized.append((descriptor[0], layout.shape, layout.dtype.str))
        return frame, mask, tuple(normalized)
    except (TypeError, IndexError, OverflowError) as error:
        raise ValueError('Invalid borrowed input descriptors') from error


def _prepare_shared_inputs(frame_descriptor, mask_descriptor):
    """Attach zero-filled resource buffers without observing their pixels."""
    before = _MAPPING_OPENS
    frame = _cached_input('frame', frame_descriptor)
    mask = _cached_input('mask', mask_descriptor)
    touched = _touch_pages(frame, mask)
    return dict(pid=os.getpid(), cached_mappings=len(_SHARED_CACHE),
        mapping_opens=_MAPPING_OPENS, mapping_reused=_MAPPING_OPENS == before,
        frame_observations=0, no_images=True, **touched)


def _touch_pages(*arrays):
    """Read one byte per 4 KiB of zero resource storage, without image analysis."""
    pages, mapped_bytes = 0, 0
    for array in arrays:
        if array is not None:
            raw = array.view(np.uint8).reshape(-1)
            raw[::4096].sum(dtype=np.uint64)
            pages += (raw.size + 4095)//4096
            mapped_bytes += raw.size
    return dict(touched_pages=int(pages), touched_bytes=int(pages),
        mapped_bytes=int(mapped_bytes), page_stride_bytes=4096)


def _worker_initialize(flags, backend, slot):
    """Thread settings apply only to this newly spawned private process."""
    global _WORKER_INFO
    import cv2
    from .block_lsd import observe_full_line  # Import eagerly; no detector call.
    cv2.setUseOptimized(flags['optimized'])
    ipp = getattr(cv2, 'ipp', None)
    for name, setter in (('ipp', 'setUseIPP'), ('ipp_not_exact', 'setUseIPP_NotExact')):
        if name in flags:
            getattr(ipp, setter)(flags[name])
    cv2.setNumThreads(1)
    if backend == 'python':
        native = dict(available=None, reason='explicit_python')
    else:
        from ._native_lsd import backend_status
        native = backend_status()  # Load/validate an existing build; never compile.
    numeric = _numeric_warmup()
    _WORKER_INFO = dict(pid=os.getpid(), worker_index=slot, opencv_threads=cv2.getNumThreads(),
        opencv_flags=_opencv_flags(),
        native_available=native['available'], native_reason=native['reason'],
        native_source_sha256=native.get('source_sha256'),
        native_binary_sha256=native.get('binary_sha256'),
        native_manifest_sha256=native.get('manifest_sha256'), **numeric)


def _attach(descriptor):
    if descriptor is None:
        return None, None
    name, shape, dtype = descriptor
    handle = shared_memory.SharedMemory(name=name, create=False)
    try:
        array = np.ndarray(shape, dtype=np.dtype(dtype), buffer=handle.buf)
        array.setflags(write=False)
    except BaseException:
        handle.close()
        raise
    return handle, array


def _release_worker_mappings():
    """Called only between observations or while the owning process exits."""
    failure = None
    while _SHARED_CACHE:
        _, entry = _SHARED_CACHE.popitem()
        descriptor, handle, array = entry
        entry = array = None
        try:
            handle.close()
        except BaseException as error:
            if failure is None:
                failure = error
    if failure is not None:
        raise failure


def _cached_input(key, descriptor):
    global _MAPPING_OPENS
    entry = _SHARED_CACHE.get(key)
    if entry is not None and entry[0] == descriptor:
        return entry[2]
    if entry is not None:
        # Parent resize/mask removal first flushes every worker. This branch is
        # defensive for an unexpected changed descriptor in this worker.
        old_descriptor, handle, array = _SHARED_CACHE.pop(key)
        entry = array = None
        handle.close()
    if descriptor is None:
        return None
    handle, array = _attach(descriptor)
    _MAPPING_OPENS += 1
    _SHARED_CACHE[key] = (descriptor, handle, array)
    return array


def _observe_shared(frame_descriptor, mask_descriptor, prior_values, options,
                    compact_results, dispatched_counter):
    from .block_lsd import BlockLineObservation, observe_full_line
    started = perf_counter()
    frame = mask = prepared = None
    try:
        opens_before = _MAPPING_OPENS
        frame = _cached_input('frame', frame_descriptor)
        mask = _cached_input('mask', mask_descriptor)
        attached = perf_counter()
        # The owning parent already validated these exact copied values before
        # submission. Avoid scanning a full floating mask again in each worker.
        prepared = object.__new__(LocalObservationFrame)
        for key, value in dict(source_frame=frame, occlusion_mask=mask,
                frame_shape=tuple(frame.shape), preparation_ms=0.).items():
            object.__setattr__(prepared, key, value)
        prior = LineGeometry(*prior_values)
        observation_started = perf_counter()
        observation = observe_full_line(frame, prior, prepared=prepared, **options)
        observed = perf_counter()
        if compact_results:
            # FullLineSegmenter consumes the fitted geometry/confidence and
            # diagnostics only. Do not pickle live-only-unused evidence arrays
            # or width warmup records back into the parent. Fitting and all
            # diagnostic sample counts above remain the complete computation.
            observation = BlockLineObservation(observation.geometry,
                observation.confidence, observation.support, observation.residual_px,
                np.empty((0, 2), np.float64), np.empty(0, np.float64), [],
                observation.diagnostics)
        info = dict(pid=os.getpid(),
            queue_delay_ms=(started-dispatched_counter)*1000.,
            attach_ms=(attached-started)*1000.,
            observation_ms=(observed-observation_started)*1000.,
            context_ms=(observation_started-attached)*1000.,
            cached_mappings=len(_SHARED_CACHE), mapping_opens=_MAPPING_OPENS,
            mapping_reused=_MAPPING_OPENS == opens_before,
            compact_results=compact_results, returned_samples=len(observation.samples),
            returned_width_samples=len(observation.width_samples))
        ready = perf_counter()
        info.update(wall_ms=(ready-started)*1000., result_ready_counter=ready,
                    compact_result_ms=(ready-observed)*1000.)
        return observation, info
    finally:
        # Results never alias shared inputs. Keep only the two bounded cached
        # mappings; every private channel acknowledges a flush before replacement.
        prepared = frame = mask = None


def _complete_parent_plans(jobs):
    plans, selected = {}, {}
    for index, plan, tile_ids in jobs:
        plans[index] = plan
        selected.setdefault(index, []).extend(tile_ids)
    return {index: plan for index, plan in plans.items()
            if len(selected[index]) == len(plan.along_values)
            and set(selected[index]) == set(range(len(plan.along_values)))}


def _assign_tile_tasks(tasks, workers, *, initial_bundles=None, initial_loads=None):
    bundles = ([[] for _ in range(workers)] if initial_bundles is None
               else [list(jobs) for jobs in initial_bundles])
    loads = [0]*workers if initial_loads is None else list(initial_loads)
    for pixels, index, plan, tile_ids in sorted(tasks, key=lambda task: (-task[0], task[1], task[3][0])):
        slot = min(range(workers), key=lambda item: (loads[item], item))
        bundles[slot].append((index, plan, tile_ids))
        loads[slot] += pixels
    return bundles, loads


def _schedule_tile_groups(tasks, plans, workers):
    """Keep ordinary balancing unless bounded short-parent affinity fits its budget."""
    baseline, loads = _assign_tile_tasks(tasks, workers)
    baseline_max = max(loads, default=0)
    info = dict(coalesced_parent_index=None, coalesce_split_groups=False,
        baseline_pixel_makespan=baseline_max, reserved_pixel_makespan=baseline_max,
        local_fit_budget_pixels=0, coalesce_allowed_increase_pixels=0)
    active = sorted({index for _, index, _, _ in tasks})
    if not _COALESCE_SHORT_PARENT or workers < 2 or len(active) != 2:
        return baseline, info
    totals = {index: sum(pixels for pixels, parent, _, _ in tasks if parent == index) for index in active}
    short = min(active, key=lambda index: (totals[index], index))
    if any(short in _complete_parent_plans(jobs) for jobs in baseline):
        return baseline, info
    short_plan = plans[short]
    budget = max(int(short_plan.normal_components.shape[0])*values.size for values in short_plan.along_values)
    allowance = max(1, min(budget//4, baseline_max//40))
    info.update(local_fit_budget_pixels=budget, coalesce_allowed_increase_pixels=allowance)
    remaining = []
    for index in active:
        if index != short:
            plan = plans[index]
            # group_size remains an upper bound; finer long-line tasks can
            # recover balance while reserving a whole tile's pixel budget for fit.
            for tile_id, values in enumerate(plan.along_values):
                remaining.append((int(plan.normal_components.shape[0])*values.size,
                                  index, plan, (tile_id,)))
    best = None
    for owner in range(workers):
        initial = [[] for _ in range(workers)]
        initial[owner] = [(index, plan, tile_ids) for _, index, plan, tile_ids in tasks if index == short]
        reserved = [0]*workers
        reserved[owner] = totals[short]+budget
        candidate, candidate_loads = _assign_tile_tasks(remaining, workers,
            initial_bundles=initial, initial_loads=reserved)
        for slot, jobs in enumerate(candidate):
            for index, plan in _complete_parent_plans(jobs).items():
                if index != short:
                    candidate_loads[slot] += max(int(plan.normal_components.shape[0])*values.size
                                                 for values in plan.along_values)
        critical = max(candidate_loads)
        rank = (critical, sum(load*load for load in candidate_loads), owner)
        if critical <= baseline_max+allowance and (best is None or rank < best[0]):
            best = rank, candidate
    if best is None:
        return baseline, info
    info.update(coalesced_parent_index=short, coalesce_split_groups=True,
                reserved_pixel_makespan=best[0][0])
    return best[1], info


def _compact_parent_observation(observation):
    from .block_lsd import BlockLineObservation
    return BlockLineObservation(observation.geometry, observation.confidence,
        observation.support, observation.residual_px, np.empty((0, 2), np.float64),
        np.empty(0, np.float64), [], observation.diagnostics)


def _observe_tile_bundle(frame_descriptor, mask_descriptor, jobs, compact_results, dispatched_counter):
    """One worker message runs several contiguous groups over one shared input."""
    import cv2
    from .block_lsd import run_tile_group, merge_full_line
    started = perf_counter()
    frame = mask = prepared = None
    try:
        opens_before = _MAPPING_OPENS
        frame = _cached_input('frame', frame_descriptor)
        mask = _cached_input('mask', mask_descriptor)
        attached = perf_counter()
        prepared = object.__new__(LocalObservationFrame)
        for key, value in dict(source_frame=frame, occlusion_mask=mask,
                frame_shape=tuple(frame.shape), preparation_ms=0.).items():
            object.__setattr__(prepared, key, value)
        detector_started = perf_counter()
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        detector_creation_ms = (perf_counter()-detector_started)*1000.
        results = [(index, run_tile_group(plan, prepared, tile_ids, detector=detector))
                   for index, plan, tile_ids in jobs]
        complete = _complete_parent_plans(jobs)
        tiles_done = perf_counter()
        fitted = []
        for index, plan in sorted(complete.items()):
            observation = merge_full_line(plan, [result for parent, result in results if parent == index])
            if compact_results:
                observation = _compact_parent_observation(observation)
            fitted.append((index, observation))
        observed = perf_counter()
        counts = {name: sum(result.diagnostics[name] for _, result in results)
                  for name in ('block_count', 'pixel_count', 'lsd_calls')}
        candidate_count, candidate_array_bytes = 0, 0
        for _, result in results:
            for _, records in result.records:
                candidate_count += len(records)
                if isinstance(records, np.ndarray):
                    candidate_array_bytes += records.nbytes
                else:
                    candidate_array_bytes += sum(record['point'].nbytes
                        + (record['normal'].nbytes if 'normal' in record else 0) for record in records)
        returned = [(index, result) for index, result in results if index not in complete]
        returned_candidate_bytes = sum(records.nbytes if isinstance(records, np.ndarray)
            else sum(record['point'].nbytes + (record['normal'].nbytes if 'normal' in record else 0)
                     for record in records)
            for _, result in returned for _, records in result.records)
        ready = perf_counter()
        return returned, fitted, dict(pid=os.getpid(), group_count=len(jobs), **counts,
            candidate_count=candidate_count, candidate_array_bytes=candidate_array_bytes,
            returned_candidate_array_bytes=returned_candidate_bytes,
            complete_parent_count=len(fitted), worker_local_fit_ms=(observed-tiles_done)*1000. if fitted else 0.,
            worker_tile_group_ms=(tiles_done-attached)*1000.,
            detector_creation_ms=detector_creation_ms,
            queue_delay_ms=(started-dispatched_counter)*1000., attach_ms=(attached-started)*1000.,
            observation_ms=(observed-attached)*1000., wall_ms=(ready-started)*1000.,
            result_ready_counter=ready, cached_mappings=len(_SHARED_CACHE),
            mapping_opens=_MAPPING_OPENS, mapping_reused=_MAPPING_OPENS == opens_before)
    finally:
        prepared = frame = mask = None


def _error_record(error):
    return dict(type=type(error).__name__, module=type(error).__module__,
                message=str(error), traceback=traceback.format_exc())


def _remote_error(record):
    # Preserve ordinary public validation failures without importing arbitrary
    # exception types or transferring traceback/frame objects through the pipe.
    classes = {kind.__name__: kind for kind in (ValueError, TypeError, RuntimeError,
        OverflowError, MemoryError, AssertionError, NotImplementedError, IndexError,
        KeyError, TimeoutError, FloatingPointError)}
    kind = classes.get(record.get('type')) if record.get('module') == 'builtins' else None
    if kind is None:
        return RuntimeError(f"{record.get('module')}.{record.get('type')}: {record.get('message')}")
    return kind(record['message'])


def _worker_loop(connection, flags, backend, slot):
    """One private channel per worker; no shared queue or feeder thread."""
    try:
        try:
            _worker_initialize(flags, backend, slot)
            connection.send(('ready', 0, dict(_WORKER_INFO)))
        except BaseException as error:
            connection.send(('startup_error', 0, _error_record(error)))
            return
        while True:
            result = payload = None
            try:
                command, sequence, payload = connection.recv()
            except EOFError:
                return
            if command == 'stop':
                _release_worker_mappings()
                connection.send(('stopped', sequence, None))
                return
            try:
                if command == 'observe':
                    result = _observe_shared(*payload)
                elif command == 'tile_groups':
                    result = _observe_tile_bundle(*payload)
                elif command == 'prepare':
                    result = _prepare_shared_inputs(*payload)
                elif command == 'flush':
                    _release_worker_mappings()
                    result = os.getpid()
                else:
                    raise ValueError('Unknown parent observer command')
            except Exception as error:
                connection.send(('error', sequence, _error_record(error)))
            else:
                connection.send(('ok', sequence, result))
            finally:
                # Group matrices can be much larger than a fitted parent.
                # Keep no completed bundle or plan after sending its reply.
                result = payload = None
    finally:
        try:
            _release_worker_mappings()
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


class ParentProcessPool:
    """Persistent process observers with explicit startup and cleanup.

    Job ordinal modulo worker count selects a private duplex pipe. With
    two workers any two visible parent lines use different processes;
    requests do not pass through a shared task queue or queue-feeder thread.

    ``start()`` initializes processes/native libraries without running a detector
    and returns startup metadata. If omitted, the first ``observe()`` includes
    startup in its latency. ``observe()`` copies the supplied frame and optional
    mask before dispatch, so copying/IPC remain inside the module's timed call.
    Callers must keep their inputs stable until that synchronous call returns.

    ``compact_results=True`` keeps the complete fit and its diagnostics but
    returns empty sample/weight arrays and no width-sample list. It is intended
    for live FullLineSegmenter consumers; default False retains the full
    observation protocol for direct callers and width-evidence inspection.

    Concurrent calls (including close during observation) raise rather than
    allowing two frames to alias the one owned buffer. ``close()`` is idempotent;
    use a context manager or call it after the final ordered frame.
    """
    def __init__(self, workers=3, *, backend='auto', compact_results=False):
        if (isinstance(workers, bool) or not isinstance(workers, (int, np.integer))
                or not 1 <= workers <= 3):
            raise ValueError('workers must be an integer in [1,3]')
        if backend not in ('auto', 'python', 'native'):
            raise ValueError('backend must be auto, python or native')
        if not isinstance(compact_results, (bool, np.bool_)):
            raise ValueError('compact_results must be boolean')
        self.workers = int(workers)
        self.backend = backend
        self.compact_results = bool(compact_results)
        self._processes = []
        self._connections = []
        self._request_counter = 0
        self._pending_requests = set()
        self._buffers = {}
        self._lock = Lock()
        self._closed = False
        self._broken = False
        self._flags = None
        self.startup_info = dict(started=False, startup_ms=0., workers=[])
        self.diagnostics = {}
        self.preparation_info = {}
        self._borrowed_descriptors = None
        self._last_receive_bytes = 0

    def _enter_call(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('ParentProcessPool does not allow concurrent calls')
        if self._closed or self._broken:
            self._lock.release()
            raise RuntimeError('ParentProcessPool is closed' if self._closed
                               else 'ParentProcessPool has a broken worker')

    def _start_locked(self):
        if self._processes:
            return self.startup_info
        started = perf_counter()
        context = mp.get_context('spawn')
        flags = _opencv_flags()
        try:
            for slot in range(self.workers):
                parent, child = context.Pipe(duplex=True)
                process = context.Process(target=_worker_loop,
                    args=(child, flags, self.backend, slot),
                    name=f'white-line-observer-{slot}', daemon=True)
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self._processes.append(process)
                self._connections.append(parent)
            deadline = started + 30.
            infos = []
            for connection in self._connections:
                remaining = max(0., deadline-perf_counter())
                if not connection.poll(remaining):
                    raise TimeoutError('Parent observer workers did not initialize in 30 seconds')
                kind, sequence, info = connection.recv()
                if kind == 'startup_error':
                    raise _remote_error(info)
                if kind != 'ready' or sequence != 0:
                    raise BrokenProcessPool('Unexpected observer startup response')
                infos.append(info)
            self._flags = flags
            self.startup_info = dict(started=True, startup_ms=(perf_counter()-started)*1000.,
                workers=infos, transport='fixed_private_pipes',
                compact_results=self.compact_results,
                startup_scope='process spawn, imports, worker-local OpenCV configuration, native load and fixed non-image SVD/det/inv/unique warmup; no images or detector calls')
            return self.startup_info
        except BaseException:
            self._shutdown_locked(force=True)
            raise

    def _send(self, slot, command, payload=None):
        self._request_counter += 1
        sequence = self._request_counter
        self._pending_requests.add((slot, sequence))
        try:
            self._connections[slot].send((command, sequence, payload))
        except (EOFError, OSError) as error:
            self._broken = True
            raise BrokenProcessPool(f'Observer worker {slot} channel failed') from error
        return sequence

    def _receive(self, slot, sequence, *, timeout=30., measure_bytes=False):
        connection = self._connections[slot]
        try:
            if not connection.poll(timeout):
                raise TimeoutError(f'Observer worker {slot} did not respond in {timeout:g} seconds')
            if measure_bytes:
                encoded = connection.recv_bytes()
                self._last_receive_bytes = len(encoded)
                kind, received_sequence, payload = ForkingPickler.loads(encoded)
            else:
                self._last_receive_bytes = 0
                kind, received_sequence, payload = connection.recv()
        except (EOFError, OSError, TimeoutError) as error:
            self._broken = True
            raise BrokenProcessPool(f'Observer worker {slot} channel failed: {error}') from error
        if received_sequence != sequence or kind not in ('ok', 'error', 'stopped'):
            self._broken = True
            raise BrokenProcessPool('Observer response did not match its request')
        self._pending_requests.discard((slot, sequence))
        return kind, payload

    def _shutdown_locked(self, *, force=False):
        """Stop/join only this instance's children before buffers can be freed."""
        failure = None
        try:
            if not force:
                requests = []
                for slot, process in enumerate(self._processes):
                    if process.is_alive():
                        requests.append((slot, self._send(slot, 'stop')))
                deadline = perf_counter()+5.
                for slot, sequence in requests:
                    kind, payload = self._receive(slot, sequence,
                        timeout=max(0., deadline-perf_counter()))
                    if kind != 'stopped':
                        raise _remote_error(payload) if kind == 'error' else RuntimeError('Stop was not acknowledged')
        except BaseException as error:
            failure, force = error, True
        # A worker may be stuck or have a broken channel. Termination is limited
        # to processes created by this pool; no unrelated interpreter is touched.
        if force:
            for process in self._processes:
                if process.is_alive():
                    process.terminate()
        deadline = perf_counter()+5.
        for process in self._processes:
            process.join(timeout=max(0., deadline-perf_counter()))
        survivors = [process for process in self._processes if process.is_alive()]
        for process in survivors:
            process.kill()
        deadline = perf_counter()+5.
        for process in survivors:
            process.join(timeout=max(0., deadline-perf_counter()))
        if any(process.is_alive() for process in self._processes):
            # Keep handles/buffers for an explicit cleanup retry; never pretend
            # a still-running reader was released.
            raise TimeoutError('An owned observer process did not terminate')
        for connection in self._connections:
            connection.close()
        for process in self._processes:
            process.close()
        self._connections.clear()
        self._processes.clear()
        self._pending_requests.clear()
        if failure is not None:
            raise failure

    def start(self):
        self._enter_call()
        try:
            info = self._start_locked()
            return deepcopy(info)
        finally:
            self._lock.release()

    def _buffer_for(self, key, source):
        old = self._buffers.get(key)
        if old is not None and old.array.shape == source.shape and old.array.dtype == source.dtype:
            return old
        memory = shared_memory.SharedMemory(create=True, size=source.nbytes)
        try:
            new = _Buffer(memory, np.ndarray(source.shape, dtype=source.dtype, buffer=memory.buf))
        except BaseException:
            memory.close()
            memory.unlink()
            raise
        if old is not None:
            try:
                old.close()
            except BaseException:
                self._buffers.pop(key, None)
                new.close()
                raise
        self._buffers[key] = new
        return new

    def _flush_before_replacement(self, frame, occlusion_mask):
        sources = {'frame': frame, 'mask': occlusion_mask}
        replacing = any(source is None or old.array.shape != source.shape or
            old.array.dtype != source.dtype for key, old in self._buffers.items()
            for source in (sources[key],))
        if not replacing and self._borrowed_descriptors is None:
            return 0.
        return self._flush_readers()

    def _flush_readers(self):
        started = perf_counter()
        requests = []
        try:
            for slot in range(self.workers):
                requests.append((slot, self._send(slot, 'flush')))
            pids, failure = [], None
            for slot, sequence in requests:
                kind, payload = self._receive(slot, sequence)
                if kind == 'error':
                    if failure is None:
                        failure = _remote_error(payload)
                elif kind == 'ok':
                    pids.append(payload)
            if failure is not None:
                raise failure
            if len(set(pids)) != self.workers:
                raise RuntimeError('Not every process released its old shared mappings')
            self._borrowed_descriptors = None
        except BaseException:
            self._broken = True
            raise
        return (perf_counter()-started)*1000.

    def flush_borrowed_inputs(self):
        """Release every nested reader before its external owner unmaps inputs."""
        self._enter_call()
        try:
            elapsed = 0. if self._borrowed_descriptors is None else self._flush_readers()
            return dict(flush_ms=elapsed, released=True)
        finally:
            self._lock.release()

    def _select_borrowed(self, descriptors):
        elapsed = 0.
        if self._buffers or (self._borrowed_descriptors is not None
                             and self._borrowed_descriptors != descriptors):
            elapsed = self._flush_readers()
        for buffer in self._buffers.values():
            buffer.close()
        self._buffers.clear()
        self._borrowed_descriptors = descriptors
        return elapsed

    def prepare_borrowed(self, frame_shape, frame_descriptor, mask_descriptor=None):
        """Map/touch external inputs without allocating a duplicate frame/mask."""
        frame, mask, descriptors = _borrowed_layouts(frame_shape, frame_descriptor, mask_descriptor)
        self._enter_call()
        started, protocol_started, joined = perf_counter(), False, 0
        try:
            self._start_locked()
            if _opencv_flags() != self._flags:
                raise RuntimeError('OpenCV numeric flags changed after process startup; create a new pool')
            flush_ms = self._select_borrowed(descriptors)
            requests = []
            protocol_started = True
            for slot in range(self.workers):
                requests.append((slot, self._send(slot, 'prepare', descriptors)))
            infos, failure = [], None
            for slot, sequence in requests:
                kind, payload = self._receive(slot, sequence)
                joined += 1
                if kind == 'error':
                    if failure is None:
                        failure = _remote_error(payload)
                elif kind == 'ok':
                    infos.append(dict(worker_index=slot, **payload))
                else:
                    raise BrokenProcessPool('Unexpected stop while preparing borrowed inputs')
            if failure is not None:
                raise failure
            self.preparation_info = dict(total_ms=(perf_counter()-started)*1000.,
                allocation_touch_ms=0., flush_ms=flush_ms, frame_shape=list(frame.shape),
                occlusion_dtype=None if mask is None else mask.dtype.str,
                shared_buffer_bytes=0, owned_input_bytes=0,
                borrowed_input_bytes=frame.nbytes + (0 if mask is None else mask.nbytes),
                no_images=True, frame_observations=0, workers=infos)
            return deepcopy(self.preparation_info)
        except BaseException as error:
            if isinstance(error, BrokenProcessPool) or self._broken or (protocol_started and joined < self.workers):
                self._broken = True
                self._shutdown_locked(force=True)
            raise
        finally:
            self._lock.release()

    def prepare(self, frame_shape, *, occlusion_dtype=None):
        """Preallocate/touch/attach fixed-shape resources, without processing a frame.

        The pool must be idle. Shape/dtype changes release every worker mapping
        before replacing allocations, using the same handshake as live calls.
        """
        frame, mask = _input_layouts(frame_shape, occlusion_dtype)
        self._enter_call()
        started, requests, joined = perf_counter(), [], 0
        protocol_started = False
        try:
            self._start_locked()
            if _opencv_flags() != self._flags:
                raise RuntimeError('OpenCV numeric flags changed after process startup; create a new pool')
            mark = perf_counter()
            flush_ms = self._flush_before_replacement(frame, mask)
            image_buffer = self._buffer_for('frame', frame)
            image_buffer.array.fill(0)
            if mask is None:
                previous = self._buffers.pop('mask', None)
                if previous is not None:
                    previous.close()
                mask_descriptor = None
            else:
                mask_buffer = self._buffer_for('mask', mask)
                mask_buffer.array.fill(0)
                mask_descriptor = mask_buffer.descriptor
            allocation_touch_ms = (perf_counter()-mark)*1000.
            protocol_started = True
            for slot in range(self.workers):
                requests.append((slot, self._send(slot, 'prepare',
                    (image_buffer.descriptor, mask_descriptor))))
            infos, failure = [], None
            for slot, sequence in requests:
                kind, payload = self._receive(slot, sequence)
                joined += 1
                if kind == 'error':
                    if failure is None:
                        failure = _remote_error(payload)
                elif kind == 'ok':
                    infos.append(dict(worker_index=slot, **payload))
                else:
                    raise BrokenProcessPool('Unexpected stop while preparing observer resources')
            if failure is not None:
                raise failure
            self.preparation_info = dict(total_ms=(perf_counter()-started)*1000.,
                allocation_touch_ms=allocation_touch_ms, flush_ms=flush_ms,
                frame_shape=list(frame.shape), occlusion_dtype=None if mask is None else mask.dtype.str,
                shared_buffer_bytes=sum(buffer.array.nbytes for buffer in self._buffers.values()),
                owned_input_bytes=sum(buffer.array.nbytes for buffer in self._buffers.values()),
                borrowed_input_bytes=0,
                no_images=True, frame_observations=0, workers=infos)
            return deepcopy(self.preparation_info)
        except BaseException as error:
            if (isinstance(error, BrokenProcessPool) or self._broken
                    or (protocol_started and joined < self.workers)):
                self._broken = True
                self._shutdown_locked(force=True)
            raise
        finally:
            self._lock.release()

    def observe(self, frame, priors, occlusion_mask=None, observer_options=None):
        return self._observe(frame, priors, occlusion_mask, observer_options, None)

    def observe_borrowed(self, frame, priors, occlusion_mask=None, observer_options=None,
                         descriptors=None):
        if not isinstance(frame, np.ndarray) or (occlusion_mask is not None
                and not isinstance(occlusion_mask, np.ndarray)):
            raise ValueError('Borrowed inputs must be frame/mask arrays')
        if not isinstance(descriptors, (tuple, list)) or len(descriptors) != 2:
            raise ValueError('Borrowed frame and mask descriptors are required')
        _, _, normalized = _borrowed_layouts(frame.shape, *descriptors)
        if (occlusion_mask is None) != (normalized[1] is None) or (occlusion_mask is not None
                and np.dtype(normalized[1][2]) != occlusion_mask.dtype):
            raise ValueError('Borrowed mask descriptor must match supplied mask')
        return self._observe(frame, priors, occlusion_mask, observer_options, normalized)

    def observe_tile_groups(self, frame, priors, occlusion_mask=None, observer_options=None,
                            *, group_size=4, descriptors=None):
        """Balance contiguous groups across all parents, with one bundle per worker.

        ``group_size`` is an upper bound. A short frame is split further when
        possible so a single visible line can use every available worker. Every
        tile is returned, reordered by parent/tile identity, and fitted once.
        """
        from .block_lsd import prepare_full_line, merge_full_line, BlockLineObservation
        if (isinstance(group_size, (bool, np.bool_))
                or not isinstance(group_size, (int, np.integer)) or group_size < 1):
            raise ValueError('group_size must be a positive integer')
        self._enter_call()
        started = perf_counter()
        detail = dict(status='preparing', transport='fixed_private_pipes',
            execution_scope='tile_groups', group_size=int(group_size),
            startup_this_call_ms=0., validation_ms=0., plan_ms=0., merge_fit_ms=0.,
            copy_ms=0., flush_ms=0., ipc_wall_ms=0., worker_work_sum_ms=0.,
            worker_local_fit_ms=0., complete_parent_count=0,
            submitted_jobs=0, joined_jobs=0, group_count=0, workers=[],
            input_copy_bytes=0, shared_buffer_bytes=0, owned_input_bytes=0,
            borrowed_input_bytes=0, result_payload_bytes=0, candidate_array_bytes=0,
            block_count=0, pixel_count=0, lsd_calls=0, candidate_samples=0,
            compact_results=self.compact_results)
        requests, ipc_started = [], None
        try:
            mark = perf_counter()
            shared = prepare_local_observation_frame(frame, occlusion_mask=occlusion_mask)
            if not isinstance(priors, (tuple, list)) or len(priors) > 3:
                raise ValueError('priors must contain at most three parent geometries')
            if observer_options is not None and not isinstance(observer_options, dict):
                raise ValueError('observer_options must be a dictionary')
            options = dict(observer_options or {})
            options.setdefault('backend', self.backend)
            detail['requested_backend'] = options['backend']
            detail['diagnostics_level'] = options.get('diagnostics_level', 'full')
            if any(key in options for key in ('prepared', 'occlusion_mask', 'gray_image')):
                raise ValueError('Shared image inputs cannot be passed as observer options')
            borrowed = None
            if descriptors is not None:
                if not isinstance(descriptors, (tuple, list)) or len(descriptors) != 2:
                    raise ValueError('Borrowed frame and mask descriptors are required')
                _, _, borrowed = _borrowed_layouts(frame.shape, *descriptors)
                if (occlusion_mask is None) != (borrowed[1] is None) or (occlusion_mask is not None
                        and np.dtype(borrowed[1][2]) != occlusion_mask.dtype):
                    raise ValueError('Borrowed mask descriptor must match supplied mask')
            detail['validation_ms'] = (perf_counter()-mark)*1000.
            mark = perf_counter()
            plans = [None if prior is None else prepare_full_line(frame, prior,
                        prepared=shared, **options)[0] for prior in priors]
            total_tiles = sum(len(plan.along_values) for plan in plans if plan is not None)
            effective_size = min(int(group_size), max(1, math.ceil(total_tiles/self.workers)))
            tasks = []
            for index, plan in enumerate(plans):
                if plan is None:
                    continue
                for begin in range(0, len(plan.along_values), effective_size):
                    tile_ids = tuple(range(begin, min(len(plan.along_values), begin+effective_size)))
                    pixels = int(plan.normal_components.shape[0])*sum(plan.along_values[tile].size for tile in tile_ids)
                    tasks.append((pixels, index, plan, tile_ids))
            bundles, schedule_info = _schedule_tile_groups(tasks, plans, self.workers)
            detail.update(group_count=sum(len(jobs) for jobs in bundles),
                          effective_group_size=effective_size, **schedule_info)
            detail['plan_ms'] = (perf_counter()-mark)*1000.
            grouped = [[] for _ in priors]
            locally_fitted = {}
            if tasks:
                if not self._processes:
                    self._start_locked()
                    detail['startup_this_call_ms'] = self.startup_info['startup_ms']
                elif _opencv_flags() != self._flags:
                    raise RuntimeError('OpenCV numeric flags changed after process startup; create a new pool')
                if borrowed is not None:
                    detail['flush_ms'] = self._select_borrowed(borrowed)
                    image_descriptor, mask_descriptor = borrowed
                    detail['borrowed_input_bytes'] = frame.nbytes + (0 if occlusion_mask is None else occlusion_mask.nbytes)
                else:
                    mark = perf_counter()
                    detail['flush_ms'] = self._flush_before_replacement(frame, occlusion_mask)
                    image_buffer = self._buffer_for('frame', frame)
                    np.copyto(image_buffer.array, frame)
                    image_descriptor = image_buffer.descriptor
                    if occlusion_mask is None:
                        previous = self._buffers.pop('mask', None)
                        if previous is not None:
                            previous.close()
                        mask_descriptor = None
                    else:
                        mask_buffer = self._buffer_for('mask', occlusion_mask)
                        np.copyto(mask_buffer.array, occlusion_mask)
                        mask_descriptor = mask_buffer.descriptor
                    detail['copy_ms'] = (perf_counter()-mark)*1000.
                    detail['shared_buffer_bytes'] = sum(buffer.array.nbytes for buffer in self._buffers.values())
                    detail['owned_input_bytes'] = detail['shared_buffer_bytes']
                    detail['input_copy_bytes'] = frame.nbytes + (0 if occlusion_mask is None else occlusion_mask.nbytes)
                ipc_started = perf_counter()
                for slot, jobs in enumerate(bundles):
                    if jobs:
                        sequence = self._send(slot, 'tile_groups',
                            (image_descriptor, mask_descriptor, jobs, self.compact_results, perf_counter()))
                        requests.append((slot, sequence))
                        detail['submitted_jobs'] += 1
                failure = None
                for slot, sequence in requests:
                    kind, payload = self._receive(slot, sequence, measure_bytes=True)
                    detail['joined_jobs'] += 1
                    detail['result_payload_bytes'] += self._last_receive_bytes
                    if kind == 'error':
                        if failure is None:
                            failure = _remote_error(payload)
                    elif kind == 'ok':
                        results, fitted, worker = payload
                        received = perf_counter()
                        for index, result in results:
                            if (type(index) is not int or not 0 <= index < len(plans)
                                    or plans[index] is None):
                                raise BrokenProcessPool('Invalid partial tile-group parent identity')
                            grouped[index].append(result)
                        expected_complete = _complete_parent_plans(bundles[slot])
                        for index, observation in fitted:
                            if (type(index) is not int or not 0 <= index < len(plans)
                                    or index not in expected_complete or index in locally_fitted
                                    or not isinstance(observation, BlockLineObservation)):
                                raise BrokenProcessPool('Invalid worker-local parent fit identity')
                            locally_fitted[index] = observation
                        detail['workers'].append(dict(worker_index=slot, **worker,
                            result_payload_bytes=self._last_receive_bytes,
                            return_delay_ms=(received-worker['result_ready_counter'])*1000.))
                        detail['candidate_array_bytes'] += worker['candidate_array_bytes']
                        detail['worker_work_sum_ms'] += worker['observation_ms']
                        detail['worker_local_fit_ms'] += worker['worker_local_fit_ms']
                        detail['complete_parent_count'] += worker['complete_parent_count']
                    else:
                        raise BrokenProcessPool('Unexpected stop while observing tile groups')
                detail['ipc_wall_ms'] = (perf_counter()-ipc_started)*1000.
                ipc_started = None
                if failure is not None:
                    raise failure
            mark = perf_counter()
            output = []
            for index, (plan, groups) in enumerate(zip(plans, grouped)):
                if index in locally_fitted and groups:
                    raise BrokenProcessPool('Worker-local fit also returned duplicate tile groups')
                observation = (locally_fitted[index] if index in locally_fitted else
                    None if plan is None else merge_full_line(plan, groups))
                if observation is not None:
                    for name in ('block_count', 'pixel_count', 'lsd_calls', 'candidate_samples'):
                        detail[name] += observation.diagnostics[name]
                    if self.compact_results and index not in locally_fitted:
                        observation = _compact_parent_observation(observation)
                output.append(observation)
            detail['merge_fit_ms'] = (perf_counter()-mark)*1000.
            detail['status'] = 'ok'
            return output
        except BaseException as error:
            detail.update(status='error', error_type=type(error).__name__)
            if isinstance(error, BrokenProcessPool) or self._pending_requests:
                self._broken = True
            if self._broken and self._processes:
                self._shutdown_locked(force=True)
                detail['joined_jobs'] = len(requests)
            raise
        finally:
            if ipc_started is not None:
                detail['ipc_wall_ms'] = (perf_counter()-ipc_started)*1000.
            detail['total_ms'] = (perf_counter()-started)*1000.
            self.diagnostics = detail
            self._lock.release()

    def _observe(self, frame, priors, occlusion_mask, observer_options, borrowed):
        self._enter_call()
        started = perf_counter()
        requests = []
        ipc_started = None
        detail = dict(status='preparing', startup_this_call_ms=0., validation_ms=0.,
            copy_ms=0., flush_ms=0., ipc_wall_ms=0., submitted_jobs=0, joined_jobs=0, workers=[],
            shared_buffer_bytes=0, input_copy_bytes=0, compact_results=self.compact_results,
            owned_input_bytes=0, borrowed_input_bytes=0,
            transport='fixed_private_pipes',
            return_delay_semantics='ordered pipe collection after worker result ready; includes serialization, IPC, scheduling and earlier-parent wait')
        try:
            mark = perf_counter()
            prepare_local_observation_frame(frame, occlusion_mask=occlusion_mask)
            if not isinstance(priors, (list, tuple)) or len(priors) > 3:
                raise ValueError('priors must contain at most three parent geometries')
            if observer_options is not None and not isinstance(observer_options, dict):
                raise ValueError('observer_options must be a dictionary')
            options = dict(observer_options or {})
            options.setdefault('backend', self.backend)
            detail['requested_backend'] = options['backend']
            if any(key in options for key in ('prepared', 'occlusion_mask', 'gray_image')):
                raise ValueError('Shared image inputs cannot be passed as observer options')
            jobs = []
            for index, prior in enumerate(priors):
                if prior is None:
                    continue
                if not isinstance(prior, LineGeometry):
                    raise ValueError('Each prior must be LineGeometry or None')
                owned = LineGeometry(prior.p0, prior.p1, prior.width0, prior.width1)
                jobs.append((index, (owned.p0.tolist(), owned.p1.tolist(), owned.width0, owned.width1)))
            detail['validation_ms'] = (perf_counter()-mark)*1000.
            output = [None] * len(priors)
            if not jobs:
                detail['status'] = 'no_observable_parents'
                return output
            if not self._processes:
                self._start_locked()
                detail['startup_this_call_ms'] = self.startup_info['startup_ms']
            elif _opencv_flags() != self._flags:
                raise RuntimeError('OpenCV numeric flags changed after process startup; create a new pool')
            if borrowed is not None:
                detail['flush_ms'] = self._select_borrowed(borrowed)
                image_descriptor, mask_descriptor = borrowed
                detail['borrowed_input_bytes'] = frame.nbytes + (0 if occlusion_mask is None else occlusion_mask.nbytes)
            else:
                mark = perf_counter()
                detail['flush_ms'] = self._flush_before_replacement(frame, occlusion_mask)
                image_buffer = self._buffer_for('frame', frame)
                np.copyto(image_buffer.array, frame)
                if occlusion_mask is None:
                    previous = self._buffers.pop('mask', None)
                    if previous is not None:
                        previous.close()
                    mask_descriptor = None
                else:
                    mask_buffer = self._buffer_for('mask', occlusion_mask)
                    np.copyto(mask_buffer.array, occlusion_mask)
                    mask_descriptor = mask_buffer.descriptor
                image_descriptor = image_buffer.descriptor
                detail['copy_ms'] = (perf_counter()-mark)*1000.
                detail['shared_buffer_bytes'] = sum(buffer.array.nbytes for buffer in self._buffers.values())
                detail['owned_input_bytes'] = detail['shared_buffer_bytes']
                detail['input_copy_bytes'] = frame.nbytes + (0 if occlusion_mask is None else occlusion_mask.nbytes)
            ipc_started = perf_counter()
            for job_index, (index, prior_values) in enumerate(jobs):
                slot = job_index % self.workers
                dispatched = perf_counter()
                sequence = self._send(slot, 'observe', (image_descriptor,
                    mask_descriptor, prior_values, options, self.compact_results, dispatched))
                requests.append((index, slot, sequence))
                detail['submitted_jobs'] = len(requests)
            failure = None
            for index, slot, sequence in requests:
                kind, payload = self._receive(slot, sequence)
                detail['joined_jobs'] += 1
                if kind == 'error':
                    if failure is None:
                        failure = _remote_error(payload)
                elif kind == 'ok':
                    observation, worker = payload
                    received = perf_counter()
                    output[index] = observation
                    detail['workers'].append(dict(parent_index=index, worker_index=slot, **worker,
                        return_delay_ms=(received-worker['result_ready_counter'])*1000.))
                else:
                    raise BrokenProcessPool('Unexpected stop response during observation')
            if failure is not None:
                raise failure
            detail['status'] = 'ok'
            return output
        except BaseException as error:
            detail.update(status='error', error_type=type(error).__name__)
            if isinstance(error, BrokenProcessPool) or self._pending_requests or detail['joined_jobs'] < len(requests):
                self._broken = True
            if self._broken and self._processes:
                # A failed/partial channel cannot be safely reused. Join every
                # owned reader before returning; shared allocations stay owned.
                self._shutdown_locked(force=True)
                detail['joined_jobs'] = len(requests)
            raise
        finally:
            if ipc_started is not None:
                detail['ipc_wall_ms'] = (perf_counter()-ipc_started)*1000.
            detail['total_ms'] = (perf_counter()-started)*1000.
            self.diagnostics = detail
            self._lock.release()

    def close(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('ParentProcessPool does not allow concurrent calls')
        try:
            if self._closed and not self._processes and not self._buffers:
                return
            self._closed = True
            failure = None
            try:
                self._shutdown_locked(force=self._broken)
            except BaseException as error:
                failure = error
            finally:
                if not self._processes:
                    for buffer in self._buffers.values():
                        try:
                            buffer.close()
                        except BaseException as error:
                            if failure is None:
                                failure = error
                    self._buffers.clear()
                    self._borrowed_descriptors = None
            if failure is not None:
                raise failure
        finally:
            self._lock.release()

    def __enter__(self):
        if self._closed:
            raise RuntimeError('ParentProcessPool is closed')
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
