"""Deployment acceptance for a renamed source package and a standalone core wheel."""
import csv
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from zipfile import ZipFile

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

# -S disables editable .pth execution; dependency directories are added directly,
# without site.addsitedir.
DRIVER = r'''
import importlib.abc
import json
from pathlib import Path
import sys

VENDOR_PARENT = Path(sys.argv[1]).resolve()
CHECKOUT = Path(sys.argv[2]).resolve()
DEPENDENCIES = [Path(p).resolve() for p in json.loads(sys.argv[3])]
PREFIX = sys.argv[5]
PACKAGE = VENDOR_PARENT.joinpath(*PREFIX.split('.'))
WITH_EXTRAS = PREFIX == 'white_line'
assert sys.flags.isolated and sys.flags.no_site
assert "site" not in sys.modules
assert not any(Path(p or '.').resolve().is_relative_to(CHECKOUT) for p in sys.path)
sys.path[:0] = [str(VENDOR_PARENT), *map(str, DEPENDENCIES)]


class NoDevelopmentOrOptionalDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = {"white_line", "core", "experiments", "legacy", "baselines",
                     "scripts", "examples", "tests", "scipy", "torch", "PIL",
                     "loguru", "virtualads", "site"}
        if WITH_EXTRAS:
            forbidden.remove('white_line')
        internal_development = {"experiments", "legacy", "baselines", "scripts", "examples", "tests"}
        if fullname.split('.')[0] in forbidden or (fullname.startswith(PREFIX + '.') and
                set(fullname.removeprefix(PREFIX + '.').split('.')) & internal_development):
            raise ImportError("Forbidden deployment import: " + fullname)
        return None


sys.meta_path.insert(0, NoDevelopmentOrOptionalDependencies())
import cv2
import numpy as np
from importlib import import_module

package = import_module(PREFIX)
FullLineSegmenter = package.FullLineSegmenter
SynchronousOrderedSegmenter = package.SynchronousOrderedSegmenter
ProtectedFrameResult = package.ProtectedFrameResult
ProtectedRegionResult = package.ProtectedRegionResult
LineGeometry = package.LineGeometry
attach_protection = package.attach_protection
composite_ad = package.composite_ad
compose_protection_alpha = package.compose_protection_alpha


def assert_isolated():
    own = {}
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if file:
            resolved = Path(file).resolve()
            assert not resolved.is_relative_to(CHECKOUT), (name, file)
            if name == PREFIX or name.startswith(PREFIX + '.'):
                assert resolved.is_relative_to(PACKAGE), (name, file)
                own[name] = str(resolved)
        assert WITH_EXTRAS or name.split('.')[0] != 'white_line', name
        assert name.split('.')[0] not in (
            "core", "experiments", "legacy", "baselines",
            "scripts", "examples", "tests", "scipy", "torch", "PIL",
            "loguru", "virtualads", "site"), name
    assert own and FullLineSegmenter.__module__.startswith(PREFIX + '.')
    return own


assert_isolated()


def frame(shift=0.):
    image = np.full((240, 320, 3), (27, 88, 31), np.uint8)
    for x in (70, 160, 250):
        cv2.line(image, (round(x + shift), 40), (round(x + shift), 200),
                 (230, 236, 230), 4)
    return image


def packet(sequence):
    shift = .25 * sequence
    image = frame(shift)
    priors = {"center_midline": dict(endpoints=[[161. + shift, 90.],
        [161. + shift, 150.]], widths=[4., 4.])}
    parents = {"center_midline": dict(endpoints=[[161. + shift, 40.],
        [161. + shift, 200.]], widths=[4., 4.])}
    return dict(sequence=sequence, image=image, before=image.copy(), priors=priors,
        parent_priors=parents, motion_h=np.array([[1., 0., .25], [0., 1., 0.], [0., 0., 1.]]))


def validate_result(result, item, mode):
    assert isinstance(result, ProtectedFrameResult)
    seq = item['sequence']
    assert (result.frame_id, result.timestamp_ms, result.scene_id) == (100 + seq, seq * 33., 'camera')
    assert result.frame_shape == item['image'].shape
    assert result.diagnostics['processing_mode'] == mode
    assert np.array_equal(item['image'], item['before'])
    assert result.diagnostics['parents']['center_midline']['observation']['lsd_calls'] > 0
    assert result.diagnostics['parents']['center_midline']['observation_used']
    assert result.diagnostics['parents']['center_midline']['observation_scope'] == 'full_parent'
    if mode == 'independent':
        assert not result.diagnostics['history_used']
        assert result.diagnostics['ordering']['ordering_wait_ms'] == 0.
    elif seq % 4:
        assert result.diagnostics['history_used']
        assert result.diagnostics['protection_motion']['source'] == 'supplied_independent_motion'
    region, = [r for r in result.regions if r.protection_alpha is not None]
    assert isinstance(region, ProtectedRegionResult)
    assert isinstance(region.protection_geometry, LineGeometry)
    assert region.visible_mask is None
    assert region.protection_geometry.width0 == region.protection_geometry.width1 == 4.
    x0, y0, x1, y1 = region.bbox
    alpha = region.protection_alpha
    assert alpha.dtype == np.float32 and alpha.shape == (y1-y0, x1-x0)
    assert np.isin(alpha, [0., 1.]).all() and alpha.sum() > 100
    merged = result.compose_protection_alpha()
    assert merged.shape == item['image'].shape[:2] and merged.dtype == np.float32
    # The full parent is evidence only: its upper/lower non-target portions
    # must never become protection, even though paint is visible there.
    assert merged[:80].sum() == 0. and merged[160:].sum() == 0.
    geometry = region.protection_geometry
    yy, xx = np.indices(alpha.shape)
    points = np.stack([xx + x0, yy + y0], axis=-1) - geometry.p0
    t = points @ geometry.direction
    n = np.abs(points @ geometry.normal)
    exterior = (t < 0.) | (t > geometry.length) | (n > 2.)
    assert not np.any(alpha[exterior]), 'strict support escaped corrected geometry'
    original_dict = dict(frame_id=result.frame_id)
    attached = attach_protection(original_dict, result.regions, reject_repeated=True)
    assert 'mask_coor_list' not in original_dict
    assert np.array_equal(compose_protection_alpha(item['image'].shape, attached['mask_coor_list']), merged)
    foreground = np.zeros(merged.shape, np.float32)
    foreground[20:30, 10:20] = 1.
    advertisement = np.full_like(item['image'], (190, 35, 130))
    ad_alpha = np.full(merged.shape, .8, np.float32)
    composite, effective = composite_ad(item['image'], advertisement, ad_alpha,
        merged, foreground_mask=foreground)
    total = np.maximum(merged, foreground)
    assert np.array_equal(effective, ad_alpha * (1. - total))
    assert np.array_equal(composite[total == 1.], item['image'][total == 1.])
    assert np.any(composite[total == 0.] != item['image'][total == 0.])
    return merged.copy()


def batch(processor, first, mode):
    from threading import Event, Lock, Thread, get_ident
    from time import monotonic
    items = {seq: packet(seq) for seq in range(first, first + 4)}
    results, errors, calls = {}, [], []
    lock = Lock()
    pulse = Event()
    threads = []

    def run(item, entered):
        seq = item['sequence']
        try:
            with lock:
                calls.append(seq)
            entered.set()
            result = processor.process_projected(item['image'], 100 + seq, seq * 33.,
                input_seq=seq, shot_seq=first // 4, scene_id='camera', priors=item['priors'],
                parent_priors=item['parent_priors'], motion_h=item['motion_h'],
                motion_from_input_seq=None if seq == 0 else seq-1)
            assert result.diagnostics['ordering']['execution_thread_id'] == get_ident()
            with lock:
                results[seq] = result
        except BaseException as error:
            with lock:
                errors.append(repr(error))
            processor.abort('Vendored acceptance caller failed')

    for seq in reversed(list(items)):
        entered = Event()
        thread = Thread(target=run, args=(items[seq], entered))
        threads.append(thread)
        thread.start()
        assert entered.wait(30.)
        if mode == 'ordered' and seq != first:
            deadline = monotonic() + 30.
            while seq not in processor.snapshot()['registered_sequences']:
                assert not errors, errors
                assert monotonic() < deadline, 'Ordered caller did not register'
                pulse.wait(.001)
    for thread in threads:
        thread.join(60.)
    if any(thread.is_alive() for thread in threads):
        processor.abort('Vendored acceptance timed out')
        for thread in threads:
            thread.join(10.)
        raise AssertionError('Blocked synchronous caller')
    assert not errors, errors
    assert calls == list(reversed(list(items))), calls
    assert set(results) == set(items)
    retained = [(r, validate_result(r, items[s], mode)) for s, r in sorted(results.items())]
    if mode == 'ordered' and first:
        assert results[first].diagnostics['ordering']['reset_requested']
        assert not results[first].diagnostics['history_used']
    return retained


def world_projection():
    # Known calibration replaces an upstream estimator. Explicit width fallback
    # provenance is intentional here, rather than an invented measured warmup.
    parents = np.array([[[0., -4.], [0., 4.]], [[-3., -4.], [-3., 4.]],
                        [[3., -4.], [3., 4.]]])
    children = parents.copy()
    children[:, :, 1] = [-1.5, 1.5]
    H = np.array([[30., 0., 160.], [0., 20., 120.], [0., 0., 1.]])
    with FullLineSegmenter(estimate_motion=False, raster_backend='python',
            observer_options={'backend': 'python', 'compute_uncertainty': False}) as core:
        profile = core.freeze_widths(.12)
        assert all(r['source'] == 'explicit_fallback' for r in profile['records'].values())
        result = core.process(frame(), 1, 0., world_to_image=H,
            parent_segments_world=parents, segments_world=children)
    assert len([r for r in result.regions if r.protection_alpha is not None]) == 3
    for child, region in zip(children, result.regions):
        homogeneous = np.c_[child, np.ones(2)] @ H.T
        expected = homogeneous[:, :2] / homogeneous[:, 2:]
        assert np.allclose(region.projected_endpoints, expected, atol=1e-12)
        assert np.allclose([region.protection_geometry.width0,
                           region.protection_geometry.width1], [3.6, 3.6], atol=1e-9)
        assert result.diagnostics['parents'][region.region_id]['observation']['lsd_calls'] > 0
    return True


def main():
    cv2.setNumThreads(1)  # This isolated acceptance process only.
    worker_options = (dict(observer_workers=2, observer_execution='process', observer_granularity='auto',
                           tile_group_size=2, independent_workers=2) if WITH_EXTRAS else {})
    core = FullLineSegmenter(**worker_options, estimate_motion=False, diagnostics_level='minimal',
        observer_options={'backend': 'python', 'compute_uncertainty': False, 'tile_length_px': 96})
    retained = []
    startup = {}
    try:
        for mode in ('ordered', 'independent'):
            startup[mode] = core.start_observers(processing_mode=mode,
                frame_shape=(240, 320, 3), occlusion_dtype=None)
        if WITH_EXTRAS:
            assert all(len(info['workers']) == 2 for info in startup.values())
        else:
            assert all(info['execution'] == 'thread' and info['workers'] == 1 for info in startup.values())
        processor = SynchronousOrderedSegmenter(core, first_input_seq=0,
            processing_mode='ordered', wait_timeout_s=30.)
        try:
            retained += batch(processor, 0, 'ordered')
            processor.set_processing_mode('independent')
            retained += batch(processor, 4, 'independent')
            processor.set_processing_mode('ordered', first_input_seq=8)
            retained += batch(processor, 8, 'ordered')
            assert processor.snapshot()['counters']['processed'] == 12
        finally:
            processor.close()
    finally:
        core.close()
    for result, alpha in retained:
        assert np.array_equal(result.compose_protection_alpha(), alpha), 'Returned alpha was reused'
    assert world_projection()
    # No C build or binary was copied: Python evidence/raster must suffice.
    assert not (PACKAGE / '_native_bin').exists()
    modules = assert_isolated()
    report = dict(status='passed', isolated=True, no_site=True, renamed_package=PREFIX,
        processed_frames=12, modes=['ordered', 'independent', 'ordered'],
        independent_reverse_submission=True, process_workers=WITH_EXTRAS,
        real_lsd=True, world_projection=True, roi_child_only=True,
        strict_alpha=True, foreground_max_composition=True, imports=modules)
    Path(sys.argv[4]).write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
'''

WHEEL_SMOKE = r'''
import importlib.util
from pathlib import Path
import sys

install = Path(sys.argv[1])
sys.path[:0] = [str(install), *sys.argv[2:]]
import numpy as np
import white_line
from white_line import FullLineSegmenter

assert Path(white_line.__file__).is_relative_to(install)
image = np.full((240, 320, 3), (27, 88, 31), np.uint8)
image[40:201, 158:163] = 235
child = {'center_midline': {'endpoints': [[161, 90], [161, 150]], 'widths': [4, 4]}}
parent = {'center_midline': {'endpoints': [[161, 40], [161, 200]], 'widths': [4, 4]}}

def localize(backend):
    with FullLineSegmenter(processing_mode='independent', estimate_motion=False,
            observer_options={'lsd_backend': backend}) as core:
        core.start_observers(frame_shape=image.shape)
        result = core.process_projected(image, 1, 0., priors=child, parent_priors=parent)
    detail = result.diagnostics['parents']['center_midline']
    assert detail['observation_used'], detail
    if backend == 'torch_parallel':
        assert detail['observation']['lsd_backend'] == backend
    alpha = result.compose_protection_alpha()
    assert np.any(alpha[90:150]) and not np.any(alpha[:80]) and not np.any(alpha[160:])
    print(backend)

localize('opencv')
assert 'torch' not in sys.modules
if importlib.util.find_spec('torch') is not None:
    import torch
    if torch.cuda.is_available():
        localize('torch_parallel')
for name, module in sys.modules.copy().items():
    if name.startswith('white_line.'):
        assert Path(module.__file__).is_relative_to(install), name
'''


class VendoredCoreAcceptanceTests(unittest.TestCase):
    dependencies = sorted({str(Path(mod.__file__).resolve().parent.parent) for mod in (np, cv2)})

    def run_isolated_driver(self, sandbox, install, prefix):
        self.assertTrue(all(not Path(p).is_relative_to(ROOT) for p in self.dependencies))
        driver = sandbox / 'acceptance_driver.py'
        driver.write_text(textwrap.dedent(DRIVER), encoding='utf8')
        report_path = sandbox / 'acceptance.json'
        environment = dict(os.environ, PYTHONPATH=str(ROOT))  # Must be ignored by -I.
        completed = subprocess.run([sys.executable, '-I', '-S', str(driver), str(install), str(ROOT),
            json.dumps(self.dependencies), str(report_path), prefix], cwd=sandbox, env=environment,
            capture_output=True, text=True, encoding='utf8', errors='replace', timeout=180.)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        report = json.loads(report_path.read_text(encoding='utf8'))
        self.assertEqual(report['processed_frames'], 12)
        self.assertEqual(report['modes'], ['ordered', 'independent', 'ordered'])
        self.assertEqual(report['process_workers'], prefix == 'white_line')

    def build_wheel(self, sandbox, component):
        project = sandbox / component
        ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '_native_bin', 'build', 'dist', '*.egg-info')
        shutil.copytree(ROOT / component, project, ignore=ignore)
        build = subprocess.run([sys.executable, '-I', '-c',
            'from setuptools.build_meta import build_wheel; build_wheel("dist")'],
            cwd=project, capture_output=True, text=True, errors='replace', timeout=120.)
        self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
        wheel, = (project / 'dist').glob('*.whl')
        return wheel

    @unittest.skipUnless(find_spec('setuptools'), 'wheel build requires setuptools')
    def test_standalone_core_wheel_and_optional_extension_overlay(self):
        # setuptools stages deeply nested egg-info paths on Windows. Keep its
        # disposable build tree short and the installation outside the checkout.
        builds = ROOT / 'outputs'
        builds.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='wb_', dir=builds) as build_dir, \
                tempfile.TemporaryDirectory(prefix='wl_') as temporary:
            sandbox = Path(temporary)
            staging = Path(build_dir)
            wheel = self.build_wheel(staging, 'core')
            install = sandbox / 'install'
            with ZipFile(wheel) as archive:
                entries = archive.namelist()
                for entry in entries:
                    top = entry.split('/')[0]
                    self.assertTrue(top == 'white_line' or top.endswith('.dist-info'), entry)
                packaged = [entry for entry in entries if entry.startswith('white_line/')]
                for entry in packaged:
                    self.assertFalse(set(entry.split('/')[:-1]) &
                                     {'experiments', 'baselines', 'scripts', 'tests', '_native_bin'}, entry)
                    self.assertNotIn(Path(entry).suffix, {'.c', '.cu', '.cuh', '.dll', '.so', '.pyd'}, entry)
                project = staging / 'core'
                sources = {p.relative_to(project).as_posix() for p in (project / 'white_line').rglob('*.py')}
                self.assertEqual({entry for entry in packaged if entry.endswith('.py')}, sources)
                archive.extractall(install)
            run = subprocess.run([sys.executable, '-I', '-S', '-c', WHEEL_SMOKE, str(install),
                *self.dependencies], cwd=sandbox, capture_output=True, text=True, errors='replace', timeout=120.)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('opencv', run.stdout.splitlines())
            extension = self.build_wheel(staging, 'extras')
            owned = []
            for package in (wheel, extension):
                with ZipFile(package) as archive:
                    record, = (name for name in archive.namelist() if name.endswith('.dist-info/RECORD'))
                    records = csv.reader(archive.read(record).decode('utf8').splitlines())
                    owned.append({row[0] for row in records})
            self.assertFalse(owned[0] & owned[1], 'Installing both wheels must not overwrite owned files')
            both = sandbox / 'with_extensions'
            install_result = subprocess.run([sys.executable, '-I', '-m', 'pip', '--isolated', 'install',
                '--disable-pip-version-check', '--no-index', '--no-deps', '--no-cache-dir',
                '--target', str(both), str(wheel), str(extension)], cwd=sandbox,
                capture_output=True, text=True, errors='replace', timeout=120.)
            self.assertEqual(install_result.returncode, 0, install_result.stdout + install_result.stderr)
            self.run_isolated_driver(sandbox, both, 'white_line')

    def test_only_core_package_supports_nested_rename_and_both_sync_modes(self):
        source = ROOT / 'core' / 'white_line'
        self.assertTrue(source.is_dir(), 'Production core package is missing')
        with tempfile.TemporaryDirectory(prefix='white_line_vendor_') as temporary:
            sandbox = Path(temporary)
            app = sandbox / 'business_app'
            vendor = app / 'vendor'
            vendor.mkdir(parents=True)
            (app / '__init__.py').write_text('', encoding='utf8')
            (vendor / '__init__.py').write_text('', encoding='utf8')
            shutil.copytree(source, vendor / 'pitch_guard',
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '_native_bin'))
            self.run_isolated_driver(sandbox, sandbox, 'business_app.vendor.pitch_guard')


if __name__ == '__main__':
    unittest.main()
