"""Synchronous ingress with ordered tracking or independent frame processing.

Several caller threads may enter concurrently, in a boundedly disordered source
sequence. Each thread waits for its own turn and executes only its own frame on
that same caller thread. There is no dispatcher thread, Future or callback.

``input_seq`` is a continuous sequence assigned before upstream parallel work,
covering only requests that will reach this wrapper. It is independent of the
original video frame ID, which may skip non-main-camera footage. The upstream
thread pool must still allow a missing earlier request to enter: reserving an
admission slot cannot unblock a request that upstream has never scheduled.

Inputs are borrowed and must remain unchanged until the synchronous call
returns, including while waiting. In ordered mode ``max_in_flight`` bounds
admitted requests; additional blocked callers still own their buffers upstream.

``processing_mode='independent'`` bypasses sequence ordering and temporal
tracking. It still executes on each original caller thread and lets the core
coordinate its own observer resources. Mode changes require an idle wrapper.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from threading import Condition, get_ident
from time import perf_counter


class DuplicateFrameError(ValueError):
    """A sequence was already committed or is registered by another caller."""


class ReorderWindowError(ValueError):
    """A request arrived beyond the agreed number of missing-source positions."""


class MotionReferenceError(ValueError):
    """A supplied motion matrix does not reference the last committed input."""


class OrderingAbortedError(RuntimeError):
    """The stream stopped explicitly; no waiting request was silently skipped."""


class OrderingClosedError(OrderingAbortedError):
    """The synchronous wrapper is closing or has closed."""


class OrderingTimeoutError(TimeoutError):
    """Waiting expired and stopped this stream instead of skipping a frame."""


@dataclass
class _Registration:
    thread_id: int
    received_at: float
    admitted_at: float | None = None


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(name + ' must be a nonnegative integer')
    return int(value)


def _processing_mode(value):
    if value not in ('ordered', 'independent'):
        raise ValueError('processing_mode must be ordered or independent')
    return value


class SynchronousOrderedSegmenter:
    """One synchronous stream wrapper, backed by an existing core.

    Warm up/freeze the core and optionally start its observer processes before
    constructing or using this wrapper. All live calls on that core must then
    go through this wrapper. ``first_input_seq`` is explicit: the first arrival
    is not assumed to be the first source request.

    A failed core call does not advance the processing sequence. Its caller
    receives the original exception and may retry the same sequence while later
    callers wait. This relies on the core's ordinary failure-before-commit
    contract; the wrapper does not attempt to roll back arbitrary user cores.

    A waiting timeout aborts the stream. Pending callers receive explicit errors
    and no later sequence is processed. A core call already running finishes
    and returns its own result. ``close()`` similarly wakes waiting callers and
    waits for the active reader before optionally closing the owned core.

    Only core execution and state commits are ordered. Operating-system thread
    scheduling can reorder when callers observe their returns; downstream must
    continue matching each returned result to its original frame identity.

    Independent mode needs a core supporting ``processing_mode='independent'``.
    It requires neither sequence metadata nor motion-reference continuity and
    has no wrapper admission/window/sequence wait. Its ``compute_ms`` includes
    any resource wait inside the core; ``entry_overhead_ms`` reports validation
    and entry-lock time. ``total_ms`` measures through diagnostic construction;
    caller wall time additionally includes final cleanup. Ordered mode calls
    the core without a new mode keyword, preserving existing ordered-only cores.
    """
    def __init__(self, core, *, first_input_seq=None, max_reorder=3,
                 max_in_flight=5, wait_timeout_s=None, close_core=True,
                 processing_mode='ordered'):
        processing_mode = _processing_mode(processing_mode)
        if processing_mode == 'ordered' or first_input_seq is not None:
            first_input_seq = _nonnegative_integer(first_input_seq, 'first_input_seq')
        self.first_input_seq = first_input_seq
        self.max_reorder = _nonnegative_integer(max_reorder, 'max_reorder')
        self.max_in_flight = _nonnegative_integer(max_in_flight, 'max_in_flight')
        if not self.max_in_flight:
            raise ValueError('max_in_flight must be positive')
        if wait_timeout_s is not None:
            if isinstance(wait_timeout_s, bool):
                raise ValueError('wait_timeout_s must be finite and positive or None')
            wait_timeout_s = float(wait_timeout_s)
            if not math.isfinite(wait_timeout_s) or wait_timeout_s <= 0:
                raise ValueError('wait_timeout_s must be finite and positive or None')
        if not isinstance(close_core, bool):
            raise ValueError('close_core must be boolean')
        if not callable(getattr(core, 'process', None)):
            raise TypeError('core must provide a synchronous process method')
        self._check_ordered_core(core, processing_mode)
        self._core = core
        self._processing_mode = processing_mode
        self.wait_timeout_s = wait_timeout_s
        self.close_core = close_core
        self._condition = Condition()
        self._registered = {}
        self._admitted = 0
        self._next = self.first_input_seq
        self._next_missing = self.first_input_seq
        self._received_ahead = set()
        self._active = None
        self._active_thread = None
        self._independent_threads = set()
        self._last_successful = None
        self._last_shot = None
        self._last_scene = None
        self._last_failure = None
        # Retain only descriptors, never exception instances/tracebacks, which
        # could otherwise keep waiting calls and borrowed image buffers alive.
        self._stop_type = None
        self._stop_reason = None
        self._closing = False
        self._closed = False
        self._close_running = False
        self._counters = dict(received=0, admitted=0, started=0, processed=0,
            failed=0, rejected=0, max_admitted=0, max_registered=0,
            max_independent_active=0)

    @staticmethod
    def _check_ordered_core(core, processing_mode):
        if processing_mode == 'ordered' and getattr(core, 'processing_mode', 'ordered') != 'ordered':
            raise ValueError('Ordered wrapper requires a core whose default processing_mode is ordered')

    @property
    def processing_mode(self):
        """The selected mode; change it explicitly while all calls are idle."""
        with self._condition:
            return self._processing_mode

    def set_processing_mode(self, processing_mode, *, first_input_seq=None):
        """Switch only when no request is registered or executing.

        Entering ordered mode always needs an explicit new continuous sequence
        start. Its first frame is treated as a cut; accumulated counters survive.
        An aborted or closed wrapper cannot be restarted by changing modes.
        """
        processing_mode = _processing_mode(processing_mode)
        if processing_mode == 'ordered' or first_input_seq is not None:
            first_input_seq = _nonnegative_integer(first_input_seq, 'first_input_seq')
        with self._condition:
            self._raise_if_stopped()
            if self._registered or self._active is not None or self._independent_threads:
                raise RuntimeError('Cannot change processing_mode while calls are registered or active')
            self._check_ordered_core(self._core, processing_mode)
            self._processing_mode = processing_mode
            self.first_input_seq = first_input_seq
            self._next = self._next_missing = first_input_seq
            self._received_ahead.clear()
            self._last_successful = self._last_shot = self._last_scene = None
            self._last_failure = None
            self._condition.notify_all()

    def _raise_if_stopped(self):
        if self._stop_type is not None:
            raise self._stop_type(self._stop_reason)

    def _stop_locked(self, error_type, message):
        if self._stop_type is None:
            self._stop_type = error_type
            self._stop_reason = str(message)[:1024]
        self._condition.notify_all()

    def snapshot(self):
        """Return independent JSON-safe scheduling metadata, never frame data."""
        with self._condition:
            return dict(expected_input_seq=self._next,
                processing_mode=self._processing_mode,
                next_missing_input_seq=self._next_missing,
                last_successful_input_seq=self._last_successful,
                last_shot_seq=self._last_shot,
                registered_sequences=sorted(self._registered),
                admitted_sequences=sorted(seq for seq, item in self._registered.items()
                                           if item.admitted_at is not None),
                active_input_seq=self._active,
                independent_active_count=len(self._independent_threads),
                admitted_count=self._admitted + len(self._independent_threads),
                waiting_count=len(self._registered) - int(self._active is not None),
                stopped=self._stop_type is not None, closing=self._closing,
                closed=self._closed,
                stop_reason=self._stop_reason,
                last_failure=None if self._last_failure is None else dict(self._last_failure),
                counters=dict(self._counters),
                first_input_seq=self.first_input_seq,
                max_reorder=self.max_reorder, max_in_flight=self.max_in_flight)

    @property
    def statistics(self):
        return self.snapshot()

    def _register_locked(self, sequence, received_at):
        self._raise_if_stopped()
        if self._active_thread == get_ident():
            raise RuntimeError('Reentrant calls on the same ordered core are not supported')
        if sequence < self._next or sequence in self._registered:
            self._counters['rejected'] += 1
            raise DuplicateFrameError(f'Input sequence {sequence} was already committed or registered')
        if sequence > self._next_missing + self.max_reorder:
            self._counters['rejected'] += 1
            raise ReorderWindowError(
                f'Input sequence {sequence} is beyond missing sequence {self._next_missing} '
                f'plus max_reorder={self.max_reorder}; no frame was accepted or skipped')
        item = _Registration(get_ident(), received_at)
        self._registered[sequence] = item
        # Receipt order and processing backlog are different. Mark receipt before
        # capacity waiting, otherwise an ordinary ordered burst falsely appears
        # to violate the three-frame disorder bound while the core is busy.
        if sequence >= self._next_missing:
            self._received_ahead.add(sequence)
            while self._next_missing in self._received_ahead:
                self._received_ahead.remove(self._next_missing)
                self._next_missing += 1
        self._counters['received'] += 1
        self._counters['max_registered'] = max(self._counters['max_registered'], len(self._registered))
        self._condition.notify_all()
        return item

    def _can_admit_locked(self, sequence):
        expected = self._registered.get(self._next)
        reserve = sequence != self._next and (expected is None or expected.admitted_at is None)
        return self._admitted < self.max_in_flight - int(reserve)

    def _turn_options_locked(self, sequence, shot_seq, motion_from_input_seq, kwargs):
        if self._last_shot is not None and shot_seq < self._last_shot:
            raise ValueError('shot_seq must not decrease in source processing order')
        options = dict(kwargs)
        options.setdefault('scene_id', f'shot:{shot_seq}')
        reset_for_shot = (self._last_shot is None or shot_seq != self._last_shot
            or options['scene_id'] != self._last_scene)
        reset = reset_for_shot or bool(options.get('force_cut', False))
        if reset:
            options['force_cut'] = True
            options['motion_h'] = None
        elif options.get('motion_h') is not None:
            if motion_from_input_seq != self._last_successful:
                raise MotionReferenceError(
                    f'Input {sequence} motion must reference last successful input '
                    f'{self._last_successful}, received {motion_from_input_seq!r}')
        return options, reset_for_shot, reset

    def process(self, frame_bgr, frame_id, timestamp_ms, *, input_seq=None, shot_seq=None,
                motion_from_input_seq=None, **kwargs):
        return self._call('process', frame_bgr, frame_id, timestamp_ms,
            input_seq=input_seq, shot_seq=shot_seq,
            motion_from_input_seq=motion_from_input_seq, kwargs=kwargs)

    def process_projected(self, frame_bgr, frame_id, timestamp_ms, *, input_seq=None,
                          shot_seq=None, motion_from_input_seq=None, **kwargs):
        return self._call('process_projected', frame_bgr, frame_id, timestamp_ms,
            input_seq=input_seq, shot_seq=shot_seq,
            motion_from_input_seq=motion_from_input_seq, kwargs=kwargs)

    def _call(self, method, frame_bgr, frame_id, timestamp_ms, *, input_seq,
              shot_seq, motion_from_input_seq, kwargs):
        received_at = perf_counter()
        if 'processing_mode' in kwargs:
            raise ValueError('Use set_processing_mode to change the wrapper mode while idle')
        if motion_from_input_seq is not None:
            motion_from_input_seq = _nonnegative_integer(motion_from_input_seq, 'motion_from_input_seq')
        processor = getattr(self._core, method, None)
        if not callable(processor):
            raise TypeError('core must provide a synchronous ' + method + ' method')
        with self._condition:
            self._raise_if_stopped()
            mode = self._processing_mode
            sequence = (_nonnegative_integer(input_seq, 'input_seq')
                        if mode == 'ordered' or input_seq is not None else None)
            shot_seq = (_nonnegative_integer(shot_seq, 'shot_seq')
                        if mode == 'ordered' or shot_seq is not None else None)
            if mode == 'independent':
                thread_id = get_ident()
                if thread_id in self._independent_threads:
                    raise RuntimeError('Reentrant calls on the same independent core are not supported')
                self._independent_threads.add(thread_id)
                for counter in ('received', 'admitted', 'started'):
                    self._counters[counter] += 1
                active = len(self._independent_threads)
                self._counters['max_admitted'] = max(self._counters['max_admitted'], active)
                self._counters['max_independent_active'] = max(
                    self._counters['max_independent_active'], active)
                self._condition.notify_all()
                item = None
            else:
                item = self._register_locked(sequence, received_at)
        if mode == 'independent':
            return self._call_independent(processor, frame_bgr, frame_id, timestamp_ms,
                sequence, shot_seq, motion_from_input_seq, kwargs, received_at)
        return self._call_ordered(processor, frame_bgr, frame_id, timestamp_ms,
            sequence, shot_seq, motion_from_input_seq, kwargs, received_at, item)

    def _call_independent(self, processor, frame_bgr, frame_id, timestamp_ms,
                          sequence, shot_seq, motion_from_input_seq, kwargs, received_at):
        try:
            compute_started = perf_counter()
            result = processor(frame_bgr, frame_id, timestamp_ms,
                               processing_mode='independent', **kwargs)
            compute_ended = perf_counter()
            with self._condition:
                self._counters['processed'] += 1
                stopped_after_start = self._stop_type is not None
            result.diagnostics['ordering'] = dict(processing_mode='independent',
                input_seq=sequence, shot_seq=shot_seq,
                motion_from_input_seq=motion_from_input_seq,
                admission_wait_ms=0., ordering_wait_ms=0.,
                entry_overhead_ms=(compute_started - received_at)*1000.,
                compute_ms=(compute_ended - compute_started)*1000.,
                total_ms=(perf_counter() - received_at)*1000.,
                reset_for_shot=False, reset_requested=False,
                stopped_after_start=stopped_after_start,
                execution_thread_id=get_ident())
            return result
        except BaseException as error:
            with self._condition:
                self._counters['failed'] += 1
                self._last_failure = dict(input_seq=sequence, type=type(error).__name__,
                                          message=str(error)[:512])
            raise
        finally:
            with self._condition:
                self._independent_threads.remove(get_ident())
                self._condition.notify_all()

    def _call_ordered(self, processor, frame_bgr, frame_id, timestamp_ms,
                      sequence, shot_seq, motion_from_input_seq, kwargs, received_at, item):
        deadline = None if self.wait_timeout_s is None else received_at + self.wait_timeout_s
        committed = False
        try:
            with self._condition:
                while True:
                    self._raise_if_stopped()
                    remaining = None if deadline is None else deadline - perf_counter()
                    if remaining is not None and remaining <= 0:
                        self._stop_locked(OrderingTimeoutError,
                            f'Input {sequence} timed out waiting for ordered execution; '
                            f'next required input is {self._next}. No frame was skipped')
                        self._raise_if_stopped()
                    if item.admitted_at is None and self._can_admit_locked(sequence):
                        item.admitted_at = perf_counter()
                        self._admitted += 1
                        self._counters['admitted'] += 1
                        self._counters['max_admitted'] = max(self._counters['max_admitted'], self._admitted)
                        self._condition.notify_all()
                    if item.admitted_at is not None and sequence == self._next and self._active is None:
                        options, reset_for_shot, reset_requested = self._turn_options_locked(
                            sequence, shot_seq, motion_from_input_seq, kwargs)
                        self._active, self._active_thread = sequence, get_ident()
                        self._counters['started'] += 1
                        self._condition.notify_all()
                        break
                    self._condition.wait(remaining)
            compute_started = perf_counter()
            result = processor(frame_bgr, frame_id, timestamp_ms, **options)
            compute_ended = perf_counter()
            with self._condition:
                # Abort/close do not interrupt a running core. Its actual success
                # is committed before readers or owned resources can be released.
                self._last_successful, self._last_shot = sequence, shot_seq
                self._last_scene = options['scene_id']
                self._next = sequence + 1
                self._active = self._active_thread = None
                self._counters['processed'] += 1
                committed = True
                stopped_after_start = self._stop_type is not None
                self._condition.notify_all()
            result.diagnostics['ordering'] = dict(processing_mode='ordered',
                input_seq=sequence, shot_seq=shot_seq,
                motion_from_input_seq=motion_from_input_seq,
                admission_wait_ms=(item.admitted_at - received_at)*1000.,
                ordering_wait_ms=(compute_started - item.admitted_at)*1000.,
                compute_ms=(compute_ended - compute_started)*1000.,
                total_ms=(perf_counter() - received_at)*1000.,
                reset_for_shot=reset_for_shot, reset_requested=reset_requested,
                stopped_after_start=stopped_after_start,
                execution_thread_id=get_ident())
            return result
        except BaseException as error:
            if item is not None and not committed:
                with self._condition:
                    if self._active == sequence:
                        self._active = self._active_thread = None
                    self._counters['failed'] += 1
                    self._last_failure = dict(input_seq=sequence, type=type(error).__name__,
                                              message=str(error)[:512])
                    self._condition.notify_all()
            raise
        finally:
            if item is not None:
                with self._condition:
                    if self._registered.get(sequence) is item:
                        del self._registered[sequence]
                        if item.admitted_at is not None:
                            self._admitted -= 1
                    self._condition.notify_all()

    def abort(self, reason='Ordered stream was explicitly aborted'):
        """Wake pending callers with errors; let an already running core finish."""
        with self._condition:
            self._stop_locked(OrderingAbortedError, reason)

    def close(self):
        """Stop admission, wake waiters, then close the core after its last reader."""
        with self._condition:
            if self._active_thread == get_ident() or get_ident() in self._independent_threads:
                raise RuntimeError('Cannot close the core from its own active call')
            while self._close_running:
                self._condition.wait()
            if self._closed:
                return
            self._close_running = True
            self._closing = True
            self._stop_locked(OrderingClosedError, 'Synchronous ordered segmenter is closing or closed')
        succeeded = False
        try:
            with self._condition:
                while self._active is not None or self._independent_threads:
                    self._condition.wait()
            if self.close_core:
                closer = getattr(self._core, 'close', None)
                if callable(closer):
                    closer()
            succeeded = True
        finally:
            with self._condition:
                self._close_running = False
                if succeeded:
                    self._closed = True
                self._condition.notify_all()

    def __enter__(self):
        with self._condition:
            self._raise_if_stopped()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
