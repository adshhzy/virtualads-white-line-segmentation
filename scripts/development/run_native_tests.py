"""Run tests after requiring both native kernels in this same interpreter.

A real file entry point also lets Windows multiprocessing re-import __main__
without running the test suite recursively. Pure-Python tests still use unittest.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    from white_line._native_lsd import backend_status
    status = backend_status()
    if (not status.get('available') or not status.get('raster_available')
            or not status.get('strict_raster_available')):
        raise RuntimeError('Native evidence, expanded and strict raster kernels are required: ' + str(status))
    print('Native evidence and raster loaded before test discovery: ' + status['binary_sha256'], flush=True)
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        arguments = ['discover', '-s', str(ROOT / 'tests'), '-t', str(ROOT), '-v']
    program = unittest.main(module=None, argv=['unittest', *arguments], exit=False)
    return 0 if program.result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
