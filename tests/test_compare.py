import hashlib
import importlib.util
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def fixture(path, values, dtype='F32', name='layer.weight', shape=None):
    codes = {'F32': 'f', 'F16': 'e', 'I32': 'i', 'F64': 'd'}
    if dtype == 'BF16':
        raw = b''.join(struct.pack('<I', struct.unpack('<I', struct.pack('<f', v))[0])[2:] for v in values)
    else:
        raw = struct.pack('<' + codes[dtype] * len(values), *values)
    header = json.dumps({name: {'dtype': dtype, 'shape': shape if shape is not None else [len(values)], 'data_offsets': [0, len(raw)]}}).encode()
    path.write_bytes(struct.pack('<Q', len(header)) + header + raw)
    return raw


class CompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert importlib.util.find_spec('weight_witness.compare'), 'compare implementation not present'
        from weight_witness import compare
        cls.api = compare

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.left, self.right = self.root/'left.safetensors', self.root/'right.safetensors'

    def compare(self, a, b, **kwargs):
        fixture(self.left, a)
        fixture(self.right, b)
        return self.api.compare_checkpoints(self.left, self.right, **kwargs)

    def test_hand_computed_metrics(self):
        report = self.compare([1, 2, 3], [1, 4, 3], backend='python')
        self.assertEqual(report['status'], 'different')
        m = report['tensors'][0]['metrics']
        self.assertEqual((m['count'], m['changed_values'], m['outside_tolerance'], m['max_abs'], m['worst_index']), (3, 1, 1, 2, 1))
        self.assertAlmostEqual(m['mean_abs'], 2/3)
        self.assertAlmostEqual(m['rmse'], math.sqrt(4/3))
        self.assertEqual(report['summary']['changed'], 1)

    def test_exact_hash_and_equal(self):
        payload = fixture(self.left, [1, 2, 3])
        fixture(self.right, [1, 2, 3])
        report = self.api.compare_checkpoints(self.left, self.right)
        self.assertEqual(report['status'], 'equal')
        self.assertEqual(report['tensors'][0]['left']['sha256'], hashlib.sha256(payload).hexdigest())
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_chunk_invariance(self):
        first = self.compare([1, 2, 3, 0, -9], [1, 4, 3, .5, -8], chunk_bytes=1)
        for chunk in (2, 3, 7, 8, 1024):
            self.assertEqual(first, self.api.compare_checkpoints(self.left, self.right, chunk_bytes=chunk))

    def test_tolerance_boundary_and_reference_direction(self):
        self.assertEqual(self.compare([2], [3], atol=1)['status'], 'close')
        self.assertEqual(self.compare([2], [3], rtol=.5)['status'], 'close')
        self.assertEqual(self.compare([3], [2], rtol=.34)['status'], 'close')
        self.assertEqual(self.compare([2], [3], rtol=.34)['status'], 'different')

    def test_signed_zero_is_numerically_close_not_identical(self):
        report = self.compare([0.0], [-0.0])
        self.assertEqual(report['status'], 'close')
        self.assertEqual(report['tensors'][0]['metrics']['changed_values'], 0)
        self.assertNotEqual(report['tensors'][0]['left']['sha256'], report['tensors'][0]['right']['sha256'])

    def test_nonfinite_is_never_green_and_json_is_standard(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            report = self.compare([value, 1], [value, 2])
            self.assertEqual(report['status'], 'different')
            m = report['tensors'][0]['metrics']
            self.assertEqual((m['nonfinite_left'], m['nonfinite_right'], m['finite_pairs']), (1, 1, 1))
            self.assertEqual(report['summary']['nonfinite'], 1)
            json.dumps(report, allow_nan=False)

    def test_all_nonfinite_metrics_null(self):
        report = self.compare([float('nan')], [float('nan')])
        m = report['tensors'][0]['metrics']
        self.assertIsNone(m['max_abs'])
        self.assertIsNone(m['worst_index'])

    def test_f16_and_bf16_decode(self):
        for dtype in ('F16', 'BF16'):
            fixture(self.left, [1, 2, -4], dtype)
            fixture(self.right, [1, 2.5, -4], dtype)
            report = self.api.compare_checkpoints(self.left, self.right, chunk_bytes=1, backend='python')
            self.assertEqual(report['tensors'][0]['metrics']['max_abs'], .5)
            self.assertEqual(report['tensors'][0]['metrics']['worst_index'], 1)

    def test_integer_and_f64_are_bytewise_not_float_claim(self):
        for dtype in ('I32', 'F64'):
            fixture(self.left, [1, 2], dtype)
            fixture(self.right, [1, 3], dtype)
            r = self.api.compare_checkpoints(self.left, self.right, atol=999)
            self.assertEqual(r['status'], 'different')
            self.assertIsNone(r['tensors'][0]['metrics'])

    def test_added_removed(self):
        fixture(self.left, [1], name='old')
        fixture(self.right, [1], name='new')
        r = self.api.compare_checkpoints(self.left, self.right)
        self.assertEqual([t['status'] for t in r['tensors']], ['added', 'removed'])
        self.assertEqual((r['summary']['added'], r['summary']['removed']), (1, 1))

    def test_dtype_and_shape_incompatible(self):
        fixture(self.left, [1, 2])
        fixture(self.right, [1, 2], 'F16')
        self.assertEqual(self.api.compare_checkpoints(self.left, self.right)['tensors'][0]['status'], 'incompatible')
        fixture(self.right, [1, 2], shape=[1, 2])
        self.assertEqual(self.api.compare_checkpoints(self.left, self.right)['summary']['incompatible'], 1)

    def test_empty_tensor_and_scalar(self):
        r = self.compare([], [])
        self.assertEqual(r['status'], 'equal')
        self.assertEqual(r['tensors'][0]['metrics']['count'], 0)
        fixture(self.left, [3], shape=[])
        fixture(self.right, [5], shape=[])
        self.assertEqual(self.api.compare_checkpoints(self.left, self.right)['tensors'][0]['metrics']['max_abs'], 2)

    @unittest.skipUnless(importlib.util.find_spec('numpy') is not None, 'optional NumPy backend')
    def test_numpy_backend_matches_python_for_bf16_nonfinites_and_ties(self):
        left = [0, 1, 1, -2, float('nan'), float('inf'), -float('inf'), 3]
        right = [0, 2, 2, -1, float('nan'), float('inf'), float('inf'), 2]
        for dtype in ('F32', 'F16', 'BF16'):
            fixture(self.left, left, dtype)
            fixture(self.right, right, dtype)
            for chunk in (1, 3, 7, 64):
                with self.subTest(dtype=dtype, chunk=chunk):
                    fallback = self.api.compare_checkpoints(self.left, self.right, chunk_bytes=chunk, backend='python')
                    fast = self.api.compare_checkpoints(self.left, self.right, chunk_bytes=chunk, backend='numpy')
                    self.assertEqual(fast['status'], fallback['status'])
                    self.assertEqual(fast['summary'], fallback['summary'])
                    self.assertEqual(fast['tensors'][0]['left'], fallback['tensors'][0]['left'])
                    self.assertEqual(fast['tensors'][0]['right'], fallback['tensors'][0]['right'])
                    a, b = fallback['tensors'][0]['metrics'], fast['tensors'][0]['metrics']
                    for key in ('count', 'finite_pairs', 'changed_values', 'outside_tolerance',
                                'nonfinite_left', 'nonfinite_right', 'max_abs', 'worst_index'):
                        self.assertEqual(a[key], b[key], key)
                    self.assertAlmostEqual(a['mean_abs'], b['mean_abs'], places=12)
                    self.assertAlmostEqual(a['rmse'], b['rmse'], places=12)
                    self.assertEqual(b['worst_index'], 1, 'equal worst deltas keep the first flat index')

    @unittest.skipUnless(importlib.util.find_spec('numpy') is not None, 'optional NumPy backend')
    def test_numpy_reduction_is_chunk_invariant_across_internal_windows(self):
        from weight_witness.numpy_backend import REDUCTION_WINDOW_ELEMENTS
        count = REDUCTION_WINDOW_ELEMENTS * 2 + 17
        left = [((i % 31) - 15) / 7 for i in range(count)]
        right = [value + (i % 5) / 11 for i, value in enumerate(left)]
        fixture(self.left, left)
        fixture(self.right, right)
        reports = [self.api.compare_checkpoints(self.left, self.right, chunk_bytes=chunk, backend='numpy')
                   for chunk in (1, 7, 1048576)]
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[0], reports[2])

    @unittest.skipUnless(importlib.util.find_spec('numpy') is not None, 'optional NumPy backend')
    def test_numpy_inspect_matches_python_for_bf16_nonfinites(self):
        fixture(self.left, [1, float('nan'), float('inf'), -float('inf'), -0.0], 'BF16')
        fallback = self.api.inspect_checkpoint(self.left, chunk_bytes=1, backend='python')
        fast = self.api.inspect_checkpoint(self.left, chunk_bytes=3, backend='numpy')
        fallback.pop('backend'); fast.pop('backend')
        fallback.pop('limitations'); fast.pop('limitations')
        self.assertEqual(fast, fallback)
        self.assertEqual(fast['summary']['nonfinite'], 3)

    def test_auto_backend_falls_back_without_numpy_and_explicit_request_fails(self):
        fixture(self.left, [1]); fixture(self.right, [2])
        with patch.object(self.api, 'find_spec', return_value=None):
            report = self.api.compare_checkpoints(self.left, self.right, backend='auto')
            self.assertEqual(report['policy']['backend'], 'python')
            with self.assertRaisesRegex(ValueError, 'NumPy'):
                self.api.compare_checkpoints(self.left, self.right, backend='numpy')

    def test_backend_name_is_validated_and_recorded(self):
        fixture(self.left, [1]); fixture(self.right, [1])
        self.assertEqual(self.api.compare_checkpoints(self.left, self.right, backend='python')['policy']['backend'], 'python')
        self.assertEqual(self.api.inspect_checkpoint(self.left, backend='python')['backend'], 'python')
        for backend in ('', 'gpu', None, True):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                self.api.compare_checkpoints(self.left, self.right, backend=backend)

    def test_invalid_knobs_rejected(self):
        fixture(self.left, [1]); fixture(self.right, [2])
        for kwargs in ({'atol': -1}, {'rtol': float('inf')}, {'atol': float('nan')}, {'atol': True}, {'chunk_bytes': 0}, {'chunk_bytes': True}, {'chunk_bytes': 67108865}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.api.compare_checkpoints(self.left, self.right, **kwargs)

    def test_inspect_real_payload_and_nonfinite(self):
        payload = fixture(self.left, [1, float('nan')])
        r = self.api.inspect_checkpoint(self.left)
        self.assertEqual(r['status'], 'nonfinite')
        self.assertEqual(r['summary'], {'tensors': 1, 'files': 1, 'bytes': 8, 'nonfinite': 1})
        self.assertEqual(r['tensors'][0]['sha256'], hashlib.sha256(payload).hexdigest())
        json.dumps(r, allow_nan=False)

    def test_f32_extremes_metrics_stay_finite(self):
        r = self.compare([3e38, -3e38], [-3e38, 3e38])
        self.assertTrue(math.isfinite(r['tensors'][0]['metrics']['rmse']))
        json.dumps(r, allow_nan=False)


@unittest.skipIf(importlib.util.find_spec('numpy') is not None,
                 'requires NumPy to be genuinely absent (run in .venv-nonumpy)')
class NumpyAbsentTests(unittest.TestCase):
    """Prove the optional backend stays optional with no NumPy installed."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.left, self.right = self.root/'left.safetensors', self.root/'right.safetensors'

    def test_package_and_backend_module_import_without_numpy(self):
        import sys

        self.assertIsNone(importlib.util.find_spec('numpy'), 'this test must run where NumPy is absent')
        import weight_witness  # noqa: F401
        from weight_witness import numpy_backend  # noqa: F401
        self.assertNotIn('numpy', sys.modules, 'importing the backend must not import NumPy')

    def test_core_path_works_and_explicit_numpy_fails(self):
        from weight_witness import compare
        from weight_witness.checkpoint import FormatError
        fixture(self.left, [1.0, 2.0, 3.0])
        fixture(self.right, [1.0, 5.0, 3.0])
        auto = compare.compare_checkpoints(self.left, self.right, backend='auto')
        self.assertEqual(auto['policy']['backend'], 'python')
        self.assertEqual(auto['status'], 'different')
        portable = compare.compare_checkpoints(self.left, self.right, backend='python')
        self.assertEqual(portable['tensors'][0]['metrics']['max_abs'], 3.0)
        inspect = compare.inspect_checkpoint(self.left, backend='python')
        self.assertEqual(inspect['status'], 'valid')
        with self.assertRaisesRegex(FormatError, 'NumPy'):
            compare.compare_checkpoints(self.left, self.right, backend='numpy')


if __name__ == '__main__': unittest.main()
