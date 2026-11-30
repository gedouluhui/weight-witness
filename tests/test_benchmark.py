import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/'tools'/'benchmark_fast.py'


@unittest.skipUnless(importlib.util.find_spec('numpy') is not None, 'benchmark needs optional NumPy backend')
class BenchmarkTests(unittest.TestCase):
    def test_tiny_reproducible_benchmark_records_hardware_memory_and_throughput(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'benchmark.json'
            result = subprocess.run(
                [sys.executable, str(TOOL), '--sizes', '1000', '--repetitions', '1', '--output', str(output)],
                cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT/'src')},
                capture_output=True, text=True, encoding='utf8', timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(output.read_text(encoding='utf8'))
            self.assertNotIn(b'\r\n', output.read_bytes(), 'generated benchmark JSON must use LF newlines')
            self.assertEqual(data['schema_version'], 1)
            self.assertEqual(data['configuration']['backend'], 'numpy')
            self.assertEqual(data['configuration']['dtype'], 'F32')
            self.assertEqual(data['configuration']['compared_streams'], 2)
            self.assertEqual(data['configuration']['repetitions'], 1)
            self.assertGreater(data['hardware']['logical_cpus'], 0)
            self.assertGreater(data['hardware']['total_memory_bytes'], 0)
            self.assertTrue(data['hardware']['processor'])
            self.assertIn('python', data['hardware'])
            self.assertIn('numpy', data['hardware'])
            self.assertEqual(len(data['results']), 1)
            row = data['results'][0]
            self.assertEqual(row['elements'], 1000)
            self.assertEqual(row['verification']['status'], 'equal')
            self.assertEqual(row['verification']['metrics']['count'], 1000)
            self.assertEqual(row['verification']['metrics']['changed_values'], 0)
            self.assertEqual(row['verification']['left_sha256'], row['verification']['right_sha256'])
            self.assertGreater(row['peak_rss_bytes']['max'], 0)
            self.assertGreater(row['throughput_elements_per_second']['median'], 0)
            self.assertGreater(row['throughput_gib_per_second']['median'], 0)
            self.assertEqual(json.loads(result.stdout)['results'][0]['elements'], 1000)


if __name__ == '__main__':
    unittest.main()
