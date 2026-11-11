"""Prevent a benchmark from overwriting the evidence it is measuring."""

from pathlib import Path
import tempfile
import unittest

from experiments.benchmarks.benchmark import _discover_images, run_benchmark


class BenchmarkPathTests(unittest.TestCase):
    def test_output_parent_cannot_overwrite_a_later_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images = root / 'masks'
            images.mkdir()
            for name in ('a.jpg', 'a.jpg.png'):
                (images / name).write_bytes(b'original evidence')
            with self.assertRaisesRegex(ValueError, 'must not equal or contain'):
                run_benchmark(images, root)
            self.assertEqual((images / 'a.jpg.png').read_bytes(), b'original evidence')
            self.assertFalse((root / 'report.json').exists())

    def test_single_image_cannot_be_replaced_by_contact_sheet(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / 'contact_sheet.jpg'
            image.write_bytes(b'original evidence')
            with self.assertRaisesRegex(ValueError, 'must not equal or contain'):
                run_benchmark(image, root)
            self.assertEqual(image.read_bytes(), b'original evidence')

    def test_config_cannot_be_overwritten_by_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images, output = root / 'images', root / 'output'
            images.mkdir()
            output.mkdir()
            (images / 'sample.jpg').write_bytes(b'original evidence')
            config = output / 'report.json'
            config.write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'overwrite an input or config'):
                run_benchmark(images, output, config_path=config)
            self.assertEqual(config.read_text(encoding='utf-8'), '{}')

    def test_nested_output_is_excluded_from_discovery(self):
        with tempfile.TemporaryDirectory() as folder:
            # Public runners resolve paths before calling this private helper.
            # Match that boundary when Windows TEMP contains an 8.3 alias.
            root = Path(folder).resolve()
            output = root / 'output'
            output.mkdir()
            (root / 'sample.jpg').write_bytes(b'input')
            (output / 'old-overlay.png').write_bytes(b'output')
            files, _ = _discover_images(root, output)
            self.assertEqual(files, [root / 'sample.jpg'])


if __name__ == '__main__':
    unittest.main()
