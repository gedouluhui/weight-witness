"""Optional bounded NumPy kernels for supported floating-point tensors.

Importing this module does not import NumPy. Callers select it explicitly or
through ``backend='auto'``; the portable implementation remains the fallback.
Reduction windows are independent of I/O chunk sizes so reports are invariant
to ``--chunk-bytes``.
"""
import hashlib
from importlib import import_module

from .checkpoint import DTYPE_BYTES, FormatError, iter_tensor_bytes

REDUCTION_WINDOW_ELEMENTS = 65536


def require_numpy():
    try:
        return import_module('numpy')
    except ImportError as exc:
        raise FormatError(
            'NumPy backend requested but NumPy is unavailable; '
            'install weight-witness[fast] or use backend=python') from exc


def _decode(data, dtype, count, np):
    if dtype == 'F32':
        return np.frombuffer(data, dtype='<f4', count=count)
    if dtype == 'F16':
        return np.frombuffer(data, dtype='<f2', count=count)
    bits = np.frombuffer(data, dtype='<u2', count=count).astype('<u4')
    return np.left_shift(bits, 16).view('<f4')


def _arrays(tensor, chunk_bytes, hasher, np):
    """Yield aligned arrays in canonical reduction windows, hashing every byte."""
    width = DTYPE_BYTES[tensor.dtype]
    window_bytes = REDUCTION_WINDOW_ELEMENTS * width
    pending = bytearray()
    for block in iter_tensor_bytes(tensor, chunk_bytes):
        if hasher is not None:
            hasher.update(block)
        pending.extend(block)
        end = len(pending) - len(pending) % width
        full = end // window_bytes
        if full:
            data = bytes(pending[:full * window_bytes])
            del pending[:full * window_bytes]
            for offset in range(0, len(data), window_bytes):
                yield _decode(data[offset:offset + window_bytes], tensor.dtype,
                              REDUCTION_WINDOW_ELEMENTS, np)
    if len(pending) % width:
        raise FormatError('unaligned tensor payload')
    if pending:
        yield _decode(bytes(pending), tensor.dtype, len(pending) // width, np)


class _Sum:
    """Sequential compensated combination of deterministic NumPy window sums."""
    def __init__(self):
        self.value = 0.0
        self.correction = 0.0

    def add(self, value):
        adjusted = value - self.correction
        total = self.value + adjusted
        self.correction = (total - self.value) - adjusted
        self.value = total


def scan(tensor, chunk_bytes):
    np = require_numpy()
    hasher = hashlib.sha256()
    nonfinite = sum(int((~np.isfinite(values)).sum())
                    for values in _arrays(tensor, chunk_bytes, hasher, np))
    return hasher.hexdigest(), nonfinite


def metrics(left, right, chunk_bytes, atol, rtol):
    """Return the same public metric keys as the portable per-element kernel."""
    np = require_numpy()
    left_hash, right_hash = hashlib.sha256(), hashlib.sha256()
    left_values = _arrays(left, chunk_bytes, left_hash, np)
    right_values = _arrays(right, chunk_bytes, right_hash, np)
    absolute, squared = _Sum(), _Sum()
    count = finite = changed = outside = bad_left = bad_right = 0
    maximum = worst = None
    for a, b in zip(left_values, right_values, strict=False):
        count += int(a.size)
        finite_left = np.isfinite(a)
        finite_right = np.isfinite(b)
        bad_left += int((~finite_left).sum())
        bad_right += int((~finite_right).sum())
        paired = finite_left & finite_right
        if not paired.any():
            continue
        aa = a[paired].astype(np.float64)
        bb = b[paired].astype(np.float64)
        delta = np.abs(bb - aa)
        paired_count = int(delta.size)
        finite += paired_count
        changed += int(np.count_nonzero(aa != bb))
        outside += int(np.count_nonzero(delta > atol + rtol * np.abs(aa)))
        absolute.add(float(np.sum(delta, dtype=np.float64)))
        squared.add(float(np.sum(delta * delta, dtype=np.float64)))
        block_maximum = float(delta.max())
        if maximum is None or block_maximum > maximum:
            maximum = block_maximum
            positions = np.flatnonzero(paired)
            worst = count - int(a.size) + int(positions[int(delta.argmax())])
    if next(left_values, None) is not None or next(right_values, None) is not None or count != left.numel:
        raise FormatError('tensor stream length changed during comparison')
    return {
        'count': count, 'finite_pairs': finite, 'changed_values': changed,
        'outside_tolerance': outside, 'nonfinite_left': bad_left,
        'nonfinite_right': bad_right, 'max_abs': maximum,
        'mean_abs': absolute.value / finite if finite else None,
        'rmse': (squared.value / finite) ** 0.5 if finite else None,
        'worst_index': worst,
    }, left_hash.hexdigest(), right_hash.hexdigest()
