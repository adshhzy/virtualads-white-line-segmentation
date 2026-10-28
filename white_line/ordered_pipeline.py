"""Two-stage ordered execution with two leases and at most one ready packet.

``prepare`` runs on one thread, ``render`` on the calling thread. The prepare
callback must return owned frame/metadata/mask storage: it may not publish views
into a reusable decoder, worker or shared-memory buffer. The render callback is
synchronous and must return an independently owned output. Neither callback is
called concurrently with itself. Callbacks must terminate in bounded time;
``on_abort`` can interrupt an external worker before the producer is joined.
"""
from __future__ import annotations

from collections import deque
import math
from numbers import Integral
from queue import Empty, Full, Queue
from threading import BoundedSemaphore, Event, Lock, Thread
from time import perf_counter, sleep


class OrderedPipeline:
    def __init__(self, prepare, render, *, on_abort=None, join_timeout=10., trace_limit=256):
        if not math.isfinite(join_timeout) or join_timeout <= 0:
            raise ValueError("join_timeout must be finite and positive")
        if isinstance(trace_limit, bool) or not isinstance(trace_limit, Integral) or trace_limit < 0:
            raise ValueError("trace_limit must be a nonnegative integer")
        self.prepare, self.render = prepare, render
        self.on_abort, self.join_timeout = on_abort, float(join_timeout)
        self._running = Lock()
        self._poisoned = False
        self.trace_limit = int(trace_limit)
        self.last_run = None

    def run(self, inputs, *, fps=None, stop_event=None, on_output=None):
        """Consume every item in order; optional pacing never resets deadlines.

        No output queue/cache is retained internally. ``on_output`` receives
        each independent output synchronously; consumers may retain it. Stats
        use one parent-process monotonic clock and include real inter-stage
        waits. Cancellation stops admission, joins preparation and drains any
        ready packet. Errors are re-raised after cleanup, with ``last_run``
        retaining the completed-frame trace.
        """
        if fps is not None and (not 0 < fps < float("inf")):
            raise ValueError("fps must be finite and positive")
        if self._poisoned:
            raise RuntimeError("Pipeline is poisoned by an unjoined preparation callback; create a new instance")
        if not self._running.acquire(blocking=False):
            raise RuntimeError("OrderedPipeline.run is already active")
        ready, leases, stop, done, lock = Queue(maxsize=1), BoundedSemaphore(2), Event(), Event(), Lock()
        rows, errors = deque(maxlen=self.trace_limit), []
        counters = dict(in_flight=0, max_in_flight=0, max_ready=0, prepared=0, rendered=0,
                        discarded=0, abort_called=False)
        started = perf_counter()

        def cancelled():
            return stop.is_set() or (stop_event is not None and stop_event.is_set())

        def release():
            with lock:
                counters["in_flight"] -= 1
            leases.release()

        def abort():
            if not counters["abort_called"]:
                counters["abort_called"] = True
                if self.on_abort is not None:
                    self.on_abort()

        def producer():
            owns_lease = False
            try:
                for sequence, item in enumerate(inputs):
                    arrival = perf_counter() if fps is None else started + sequence / fps
                    while not cancelled() and perf_counter() < arrival:
                        # Python's Windows sleep uses a high-resolution waitable
                        # timer. Event.wait can overshoot by a legacy ~15ms tick.
                        # Bounded sleeps keep cancellation responsive without
                        # changing global timer resolution or busy-spinning.
                        sleep(min(.005, max(0., arrival - perf_counter())))
                    if cancelled():
                        break
                    waiting = perf_counter()
                    while not cancelled():
                        if leases.acquire(timeout=.01):
                            owns_lease = True
                            with lock:
                                counters["in_flight"] += 1
                                counters["max_in_flight"] = max(counters["max_in_flight"], counters["in_flight"])
                            break
                    if cancelled():
                        break
                    admitted = perf_counter()
                    row = dict(sequence=sequence, arrival_s=(arrival - started if fps is None else sequence / fps),
                        admitted_s=admitted - started, capacity_wait_ms=(admitted - waiting) * 1000.,
                        admission_delay_ms=(admitted - arrival) * 1000.)
                    row["prepare_start_s"] = perf_counter() - started
                    packet = self.prepare(item)
                    row["prepare_end_s"] = perf_counter() - started
                    row["prepare_ms"] = (row["prepare_end_s"] - row["prepare_start_s"]) * 1000.
                    with lock:
                        counters["prepared"] += 1
                    while not cancelled():
                        try:
                            ready.put((sequence, packet, row), timeout=.01)
                            with lock:
                                counters["max_ready"] = max(counters["max_ready"], 1)
                            owns_lease = False
                            break
                        except Full:
                            pass
                    if owns_lease:
                        with lock:
                            counters["discarded"] += 1
                        break
            except BaseException as error:
                errors.append(error)
                stop.set()
            finally:
                if owns_lease:
                    release()
                done.set()

        producer_thread = Thread(target=producer, name="ordered-prepare", daemon=True)
        failure = None
        try:
            producer_thread.start()
            expected = 0
            while not cancelled():
                try:
                    sequence, packet, row = ready.get(timeout=.01)
                except Empty:
                    if done.is_set():
                        break
                    continue
                try:
                    if sequence != expected:
                        raise RuntimeError("Prepared packets were reordered or dropped")
                    row["render_start_s"] = perf_counter() - started
                    row["ready_wait_ms"] = (row["render_start_s"] - row["prepare_end_s"]) * 1000.
                    output = self.render(packet)
                    row["render_end_s"] = perf_counter() - started
                    row["render_ms"] = (row["render_end_s"] - row["render_start_s"]) * 1000.
                    row["arrival_to_output_ms"] = (row["render_end_s"] - row["arrival_s"]) * 1000.
                    if on_output is not None:
                        on_output(sequence, output, row)
                    rows.append(row)
                    with lock:
                        counters["rendered"] += 1
                    expected += 1
                finally:
                    # A synchronous renderer has finished all reads before the
                    # packet can be released or another frame admitted.
                    del packet
                    release()
                    ready.task_done()
                if done.is_set() and ready.empty():
                    break
        except BaseException as error:
            failure = error
            stop.set()
        finally:
            try:
                if cancelled() or errors or failure is not None:
                    stop.set()
                    try:
                        abort()
                    except BaseException as error:
                        if failure is None:
                            failure = error
                producer_thread.join(timeout=self.join_timeout)
                if producer_thread.is_alive():
                    stop.set()
                    self._poisoned = True
                    if failure is None:
                        failure = TimeoutError("Preparation did not stop within its bounded callback contract")
                while True:
                    try:
                        ready.get_nowait()
                    except Empty:
                        break
                    counters["discarded"] += 1
                    release()
                    ready.task_done()
                self.last_run = dict(rows=list(rows), counters=dict(counters),
                    trace_limit=self.trace_limit, trace_evicted=max(0, counters["rendered"] - len(rows)),
                    duration_s=perf_counter() - started, target_fps=fps,
                    completed=not cancelled() and failure is None and not errors,
                    producer_joined=not producer_thread.is_alive())
            finally:
                self._running.release()
        if failure is not None:
            raise failure
        if errors:
            raise errors[0]
        return self.last_run
