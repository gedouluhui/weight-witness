#!/usr/bin/env python3
"""Reproducible synthetic CPU benchmark for the optional NumPy backend.

Each size creates one deterministic F32 safetensors payload, then compares that
file with itself in fresh worker processes. File generation is excluded from
timing. Throughput counts both streams read by the comparison; peak RSS is the
worker process high-water mark, including Python and NumPy.
"""
import argparse
import json
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIZES = (1_000_000, 100_000_000, 1_000_000_000)


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return value


def peak_rss_bytes():
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
        raise RuntimeError('GetProcessMemoryInfo failed')
    import resource
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == 'darwin' else value * 1024


def total_memory_bytes():
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        class Status(ctypes.Structure):
            _fields_ = [('dwLength', wintypes.DWORD), ('dwMemoryLoad', wintypes.DWORD),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        status = Status()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
        raise RuntimeError('GlobalMemoryStatusEx failed')
    return int(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'))


def processor_name():
    value = platform.processor()
    if value:
        return value
    if sys.platform.startswith('linux'):
        try:
            for line in Path('/proc/cpuinfo').read_text(encoding='utf8').splitlines():
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
        except OSError:
            pass
    return os.environ.get('PROCESSOR_IDENTIFIER', 'unknown CPU')


def hardware():
    import numpy as np

    from weight_witness import __version__

    return {
        'system': platform.system(), 'release': platform.release(),
        'machine': platform.machine(), 'processor': processor_name(),
        'logical_cpus': os.cpu_count(), 'total_memory_bytes': total_memory_bytes(),
        'python': platform.python_version(), 'python_implementation': platform.python_implementation(),
        'numpy': np.__version__, 'weight_witness': __version__,
    }


def write_synthetic(path, elements):
    import numpy as np

    width = 4
    header = json.dumps({'x': {'dtype': 'F32', 'shape': [elements],
                              'data_offsets': [0, elements * width]}},
                        separators=(',', ':')).encode('utf8')
    header += b' ' * ((-len(header)) % 8)
    block_elements = min(elements, 262144)
    indices = np.arange(block_elements, dtype=np.int64)
    block = (((indices % 1009) - 504) / 503).astype('<f4').tobytes()
    with path.open('wb') as stream:
        stream.write(struct.pack('<Q', len(header)))
        stream.write(header)
        remaining = elements
        while remaining:
            count = min(remaining, block_elements)
            stream.write(block if count == block_elements else block[:count * width])
            remaining -= count


def worker(path, chunk_bytes):
    from weight_witness.compare import compare_checkpoints

    started = time.perf_counter()
    report = compare_checkpoints(path, path, backend='numpy', chunk_bytes=chunk_bytes)
    elapsed = time.perf_counter() - started
    row = report['tensors'][0]
    return {
        'elapsed_seconds': elapsed,
        'peak_rss_bytes': peak_rss_bytes(),
        'verification': {
            'status': report['status'], 'metrics': row['metrics'],
            'left_sha256': row['left']['sha256'], 'right_sha256': row['right']['sha256'],
        },
    }


def distribution(values):
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values), 'samples': values}


def run_worker(path, chunk_bytes):
    environment = dict(os.environ)
    environment['PYTHONPATH'] = str(ROOT/'src')
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), '--worker', str(path), '--chunk-bytes', str(chunk_bytes)],
        cwd=ROOT, env=environment, capture_output=True, text=True, encoding='utf8', timeout=900)
    if result.returncode:
        raise RuntimeError(f'benchmark worker failed ({result.returncode}): {result.stderr}')
    return json.loads(result.stdout)


def benchmark_size(elements, repetitions, chunk_bytes):
    with tempfile.TemporaryDirectory(prefix='weight-witness-benchmark-') as folder:
        path = Path(folder)/'synthetic.safetensors'
        write_synthetic(path, elements)
        runs = [run_worker(path, chunk_bytes) for _ in range(repetitions)]
    verification = runs[0]['verification']
    if any(run['verification'] != verification for run in runs):
        raise RuntimeError('synthetic comparison was not deterministic across repetitions')
    elapsed = distribution([run['elapsed_seconds'] for run in runs])
    rss = distribution([run['peak_rss_bytes'] for run in runs])
    element_rates = distribution([elements * 2 / run['elapsed_seconds'] for run in runs])
    byte_rates = distribution([elements * 4 * 2 / run['elapsed_seconds'] / (1024 ** 3) for run in runs])
    return {
        'elements': elements, 'dtype': 'F32', 'payload_bytes_per_tensor': elements * 4,
        'bytes_read_per_repetition': elements * 4 * 2,
        'elapsed_seconds': elapsed, 'peak_rss_bytes': rss,
        'throughput_elements_per_second': element_rates,
        'throughput_gib_per_second': byte_rates,
        'verification': verification,
    }


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--sizes', nargs='+', type=positive_int, default=list(DEFAULT_SIZES),
                        help='element counts; default: 1M 100M 1B')
    result.add_argument('--repetitions', type=positive_int, default=3,
                        help='fresh worker processes per size; default: 3')
    result.add_argument('--chunk-bytes', type=positive_int, default=8 * 1024 * 1024,
                        help='comparison streaming chunk size; default: 8 MiB')
    result.add_argument('--output', type=Path, default=ROOT/'docs'/'benchmarks-v3.json')
    result.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.worker:
        print(json.dumps(worker(args.worker, args.chunk_bytes), allow_nan=False))
        return 0
    if args.chunk_bytes > 64 * 1024 * 1024:
        parser().error('--chunk-bytes must not exceed 64 MiB')
    if not args.output.parent.is_dir():
        parser.error('output parent must exist')
    data = {
        'schema_version': 1, 'benchmark': 'weight-witness-v3-synthetic-self-comparison',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'hardware': hardware(),
        'configuration': {
            'backend': 'numpy', 'dtype': 'F32', 'compared_streams': 2,
            'repetitions': args.repetitions, 'chunk_bytes': args.chunk_bytes,
            'pattern': '((index % 1009) - 504) / 503, little-endian F32',
        },
        'results': [benchmark_size(size, args.repetitions, args.chunk_bytes) for size in args.sizes],
        'notes': [
            'One deterministic synthetic tensor is compared with itself; this measures scan/hash/metric throughput, not model quality.',
            'File generation is excluded. Repeated reads may be served by the operating-system cache; this is not a cold-disk benchmark.',
            'Throughput counts both tensor streams. Peak RSS is the worker high-water mark and includes Python and NumPy.',
            'Each repetition runs in a fresh process. Median, minimum and maximum are reported without timing guarantees.',
        ],
    }
    text = json.dumps(data, indent=2, allow_nan=False) + '\n'
    args.output.write_text(text, encoding='utf8', newline='\n')
    print(text, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
