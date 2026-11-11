"""A shared libffi callback has isolated, strictly call-owned remap contexts."""
import gc
from threading import Barrier, Lock, Thread, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import cv2
import numpy as np

from white_line import _native_lsd as native
from white_line.observations import LineGeometry


@unittest.skipUnless(native.backend_status()['available'], 'Optional native evidence kernel not built')
class NativeCallbackContextTests(unittest.TestCase):
    def tile(self, shifted=False):
        gray = np.full((51, 161), 35., np.float32)
        top = 25 if shifted else 22
        gray[top:top+7] = 180.
        valid = np.ones_like(gray)
        enhanced = native.normalize_tile(gray, valid)[0]
        lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(enhanced)[0]
        self.assertIsNotNone(lines)
        return gray, valid, lines

    def observe(self, tile):
        gray, valid, lines = tile
        prior = LineGeometry([0., 0.], [160., 0.], 6., 6.)
        return native.sample_tile(gray, valid, lines, prior=prior,
                                  radius=25., along_start=0., tile_id=0)

    def assert_records_exact(self, expected, actual):
        self.assertEqual(expected[1], actual[1])
        self.assertEqual(len(expected[0]), len(actual[0]))
        self.assertGreater(len(expected[0]), 3)
        for first, second in zip(expected[0], actual[0]):
            self.assertEqual(first.keys(), second.keys())
            for key, value in first.items():
                if isinstance(value, np.ndarray):
                    self.assertEqual(value.tobytes(), second[key].tobytes(), key)
                else:
                    self.assertEqual(value, second[key], key)

    def assert_context_empty(self, context):
        self.assertIsNone(context.planes)
        self.assertIsNone(context.flat_buffers)
        self.assertEqual(context.shaped_buffers, {})
        self.assertEqual(context.errors, [])

    def test_same_module_callback_is_reused_and_successful_context_is_cleared(self):
        tile, contexts, callbacks = self.tile(), [], []
        original_context, records = native._RemapContext, native._LIBRARY.wl_records

        def context_factory(*args):
            context = original_context(*args)
            contexts.append(context)
            return context

        def record(*args):
            callbacks.append(args[-1])
            return records(*args)

        expected = self.observe(tile)
        with patch.object(native, '_RemapContext', new=context_factory), \
                patch.object(native, '_LIBRARY', SimpleNamespace(wl_records=record)):
            for _ in range(3):
                self.assert_records_exact(expected, self.observe(tile))
                self.assertFalse(hasattr(native._REMAP_STATE, 'stack'))
        self.assertEqual(len(callbacks), 3)
        self.assertTrue(all(callback is native._REMAP_CALLBACK for callback in callbacks))
        self.assertEqual(len(contexts), 3)
        for context in contexts:
            self.assert_context_empty(context)

    def test_same_thread_nested_native_call_restores_outer_context_and_exact_output(self):
        outer, inner = self.tile(), self.tile(shifted=True)
        expected_outer, expected_inner = self.observe(outer), self.observe(inner)
        remap = native.cv2.remap
        state = dict(started=False, nested=None, maximum_depth=0)

        def nested_remap(*args, **kwargs):
            state['maximum_depth'] = max(state['maximum_depth'], len(native._REMAP_STATE.stack))
            if not state['started']:
                state['started'] = True
                outer_context = native._REMAP_STATE.stack[-1]
                state['nested'] = self.observe(inner)
                self.assertEqual(len(native._REMAP_STATE.stack), 1)
                self.assertIs(native._REMAP_STATE.stack[-1], outer_context)
            return remap(*args, **kwargs)

        with patch.object(native.cv2, 'remap', new=nested_remap):
            actual_outer = self.observe(outer)
        self.assertEqual(state['maximum_depth'], 2)
        self.assert_records_exact(expected_outer, actual_outer)
        self.assert_records_exact(expected_inner, state['nested'])
        self.assertFalse(hasattr(native._REMAP_STATE, 'stack'))

    def test_concurrent_callbacks_use_separate_thread_contexts(self):
        tiles = [self.tile(), self.tile(shifted=True)]
        expected = [self.observe(tile) for tile in tiles]
        results, errors, owners, seen = [None, None], [], {}, set()
        barrier, lock = Barrier(2), Lock()
        remap = native.cv2.remap

        def simultaneous_remap(*args, **kwargs):
            identity = get_ident()
            context = native._REMAP_STATE.stack[-1]
            self.assertEqual(len(native._REMAP_STATE.stack), 1)
            self.assertIs(context.planes[0], owners[identity][0])
            self.assertIs(context.planes[1], owners[identity][1])
            with lock:
                first = identity not in seen
                seen.add(identity)
            if first:
                barrier.wait(timeout=5.)
            return remap(*args, **kwargs)

        def caller(index):
            try:
                owners[get_ident()] = tiles[index]
                results[index] = self.observe(tiles[index])
                self.assertFalse(hasattr(native._REMAP_STATE, 'stack'))
            except BaseException as error:
                errors.append(error)

        with patch.object(native.cv2, 'remap', new=simultaneous_remap):
            callers = [Thread(target=caller, args=(index,)) for index in range(2)]
            for thread in callers:
                thread.start()
            for thread in callers:
                thread.join(timeout=10.)
            self.assertTrue(all(not thread.is_alive() for thread in callers))
        self.assertEqual(errors, [])
        self.assertEqual(len(seen), 2)
        for reference, actual in zip(expected, results):
            self.assert_records_exact(reference, actual)

    def test_exception_and_unsupported_call_release_context_and_inputs(self):
        original_context = native._RemapContext
        for failing in (False, True):
            contexts = []
            tile = self.tile()
            gray_ref, valid_ref = weakref.ref(tile[0]), weakref.ref(tile[1])

            def context_factory(*args):
                context = original_context(*args)
                contexts.append(context)
                return context

            def failed_remap(*args, **kwargs):
                raise ValueError('controlled shared callback failure')

            with self.subTest(failing=failing), patch.object(native, '_RemapContext', new=context_factory):
                if failing:
                    with patch.object(native.cv2, 'remap', new=failed_remap):
                        try:
                            self.observe(tile)
                        except RuntimeError as error:
                            self.assertIn('interpolation callback failed', str(error))
                            self.assertIsInstance(error.__cause__, ValueError)
                            self.assertEqual(str(error.__cause__), 'controlled shared callback failure')
                        else:
                            self.fail('callback exception was not propagated')
                else:
                    # Nonintegral source tiles are an ordinary old-library
                    # fallback, before any interpolation callback is needed.
                    tile[0].fill(35.25)
                    self.assertIsNone(self.observe(tile))
                self.assertFalse(hasattr(native._REMAP_STATE, 'stack'))
                for context in contexts:
                    self.assert_context_empty(context)
            tile = None
            gc.collect()
            self.assertIsNone(gray_ref())
            self.assertIsNone(valid_ref())


if __name__ == '__main__':
    unittest.main()
