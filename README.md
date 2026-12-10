# Weight Witness

[![CI](https://github.com/gedouluhui/weight-witness/actions/workflows/ci.yml/badge.svg)](https://github.com/gedouluhui/weight-witness/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/tag/gedouluhui/weight-witness?label=release&sort=semver)](https://github.com/gedouluhui/weight-witness/releases)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/gedouluhui/weight-witness/blob/main/pyproject.toml)
[![License](https://img.shields.io/github/license/gedouluhui/weight-witness)](LICENSE)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/gedouluhui/weight-witness/badge)](https://securityscorecards.dev/viewer/?uri=github.com/gedouluhui/weight-witness)

**What changed in your checkpoint? Follow the bytes.**

Audit local safetensors shard ownership and compare tensor values, without loading a model, importing PyTorch, executing pickle, or sending data anywhere.

[Live demo](https://gedouluhui.github.io/weight-witness/demo/) · [中文说明](README.zh-CN.md) · [Offline report](docs/demo/index.html) · [Machine-readable example](docs/demo/report.json) · [Design and boundaries](docs/DESIGN.md)

[![Audit tests](https://github.com/gedouluhui/weight-witness/actions/workflows/ci.yml/badge.svg)](https://github.com/gedouluhui/weight-witness/actions/workflows/ci.yml)

![Recorded terminal session](docs/assets/demo.svg)

*The committed demo artifacts are compared three ways: a re-sharded copy is equal, the candidate's values differ, and a shard index that claims a tensor it does not own is refused. Paths shortened; every other character is the recorded output. Raw transcript: [docs/assets/demo.txt](docs/assets/demo.txt).*

> Experimental v0.1.2. Original code under MIT. No GPU or API key. The base install has no third-party runtime dependencies; the optional `[fast]` extra adds NumPy. A weight-artifact check is **not** a model-quality, provenance, or security verdict.

![Actual synthetic checkpoint diff report](docs/demo/preview.png)

## The failure this catches

Two shards can each be valid safetensors files, and the combined tensor names can be correct, while the index points a tensor to **the wrong existing shard**. Weight Witness checks ownership in both directions rather than trusting the index or silently deduplicating keys.

It also compares tensors **by name**, so re-sharding an unchanged checkpoint does not look like a model change. A changed float gets a maximum absolute delta, RMSE, first worst flat index, nonfinite counts, and payload fingerprints. Shape and dtype changes are structural differences, never rounded away.

## Try it in two minutes

Python 3.10 or newer:

```sh
git clone https://github.com/gedouluhui/weight-witness.git
cd weight-witness
python -m pip install .
# Optional CPU acceleration; auto uses it when present and otherwise uses Python:
python -m pip install '.[fast]'
python examples/make_demo.py --output artifacts/demo

# Same tensor values, different shard layout: exit 0, status equal
weight-witness diff artifacts/demo/base artifacts/demo/resharded

# Actual weight changes: exit 1 is the EXPECTED result
weight-witness diff artifacts/demo/base artifacts/demo/candidate --json artifacts/diff.json --html artifacts/diff.html

# Individually valid files, incorrect shard ownership: exit 2
weight-witness inspect artifacts/demo/broken
```

Open `artifacts/diff.html` directly in a browser. Summary counts and a short “Review first” list come before the evidence. Search displayed tensor names, show differences only, select a tensor in the fingerprint strip, and expand its evidence. HTML shows at most 1,000 highest-priority rows by default; `--html-top-n N` changes that limit and any omitted rows are stated explicitly. JSON/stdout always remains complete. It works offline and displayed rows remain readable with JavaScript disabled. The generated demo is **synthetic**, not a trained language model. Choose a fresh output directory when rerunning the generator; it refuses to overwrite existing directories.

Prefer module invocation? Every command also works as `python -m weight_witness ...`. The project is not published to PyPI; `pip install weight-witness` is **not** the documented installation route.

## Use your own local checkpoint

```sh
weight-witness inspect ./model.safetensors --html ./audit.html
weight-witness inspect ./checkpoint/model.safetensors.index.json --json ./audit.json
weight-witness diff ./before ./after --atol 0.00001 --rtol 0.0001 --backend numpy --html ./changes.html --html-top-n 500
```

Directories resolve in this order: `model.safetensors.index.json`, `model.safetensors`, or exactly one `*.safetensors` file. Ambiguous directories fail rather than choosing an arbitrary file. Index shard values must be simple relative basenames; nested paths and symlinks are deliberately unsupported.

JSON is always written to stdout for completed analyses and input/operational errors. `--json` saves the same object; `--html` writes a standalone report. Output parents must exist. The CLI rejects outputs that alias a source checkpoint, a referenced shard, the index, or each other. Argument-usage errors also produce a JSON error and exit 2; help and version remain ordinary text output.

| Exit | Meaning |
|---|---|
| `0` | Structurally valid inspect with no detected nonfinite values in scanned dtypes, or equal/close diff |
| `1` | Differences, incompatible/missing/added tensors, or detected nonfinite floating values |
| `2` | Invalid/unsupported input, budget failure, or I/O error; **not** a partial success |

A CI job can simply run `weight-witness diff expected actual`. Choose tolerances for your numerical workflow; this tool does not guess them. An empty checkpoint is structurally legal, but its report explicitly says no tensor payloads were audited.

## Precise scope

- **Numerical scanning:** F32, F16 and BF16, decoded little-endian. Finite-pair metrics only; NaN and either infinity are separately counted and never pass, even when their bytes match.
- **Exact-byte-only types:** BOOL, U8/I8, U16/I16, U32/I32, U64/I64, F64, F8_E4M3 and F8_E5M2. No numerical-health claims for these types. Packed and unknown future dtypes are rejected.
- **Tolerance:** `abs(right - left) <= atol + rtol * abs(left)`. The left side is the reference. Both tolerances must be finite and nonnegative. `equal` means identical tensor payload hashes; `close` permits different bytes within the rule, including +0 versus -0.
- **Structure:** duplicate JSON keys, invalid Unicode, unsigned-64-bit dimension overflow, bad lengths, gaps/overlaps/trailing data, wrong shape byte counts, missing shards, duplicate or wrong ownership, and inconsistent declared total size are rejected.
- **Budgets:** 16 MiB per header/index, 100,000 tensors, 4,096 shards, at most 64 dimensions. Streaming chunks default to 1 MiB and are configurable from 1 byte to 64 MiB. Memory is O(header metadata + output rows + chunk), **not** constant memory in tensor count. The NumPy kernel uses fixed 65,536-element reduction windows independent of I/O chunk size, preserving chunk-invariant reports. HTML evidence is capped at 1,000 rows by default; JSON output is not truncated.
- **Snapshot assumption:** source size, mtime and inode/device are checked around reads. This detects ordinary changes, not a malicious concurrent writer. Use stable, immutable checkpoint copies. Reports expose payload and header hashes, not signed authenticity.
- **Privacy:** no networking or telemetry. Reports omit absolute input paths and arbitrary metadata values, but tensor/shard names can still be private. Inspect before sharing. HTML includes only its displayed top-N rows; a UI filter does not redact those rows, and JSON can contain the complete inventory.
- **Output atomicity:** each output replacement is atomic, but JSON and HTML are not one filesystem transaction. An OS failure during the second replacement can leave the first output updated.

The portable backend reads **all** supported float values and remains dependency-free. With `.[fast]`, `backend='auto'` (the default) selects a bounded NumPy CPU kernel; `--backend python` forces the fallback and `--backend numpy` fails clearly if NumPy is absent. Both backends hash the same bytes, count BF16/F32/F16 nonfinites, keep the first worst-index tie, and produce chunk-invariant reports. Mean/RMSE use deterministic window reductions in the fast path and may differ from the portable compensated per-element sum only by floating-point rounding. This is not a LoRA merger, quantization validator, training debugger, model evaluator, GPU accelerator, or replacement for the official loader.

## Python API

```python
from weight_witness.compare import inspect_checkpoint, compare_checkpoints
from weight_witness.report import render_html

report = compare_checkpoints("before", "after", atol=0.0, rtol=0.0, backend="auto")
assert report["status"] in {"equal", "close", "different"}
page = render_html(report, top_n=500)  # None renders every row
# Invalid or unsupported artifacts raise weight_witness.checkpoint.FormatError.
```

Reports are deterministic JSON-safe dictionaries (schema version 1); no timestamps or machine paths are injected. Tensor and source payloads are never modified. Public interfaces are experimental until a stable release.

## Verify it, don't trust the screenshot

```sh
python -m pip install .
python -m unittest discover -s tests -v

# Optional independent oracle, not a runtime dependency:
python -m pip install numpy safetensors
python -m unittest discover -s tests -p test_oracle.py -v
```

The oracle uses the official writer/reader, independently compares metrics with NumPy float64, and tests changed layouts and incorrect ownership. Without those optional packages, the oracle tests are marked skipped, not passed. Symlink rejection tests can skip on Windows without symlink privileges; CI provides a Linux path as well. See [verification notes](docs/VERIFICATION.md) for actual release checks and untested areas.

## Synthetic performance evidence

The published [v3 benchmark JSON](docs/benchmarks-v3.json) records a deterministic F32 self-comparison on Windows 11 AMD64, Intel64 Family 6 Model 154 Stepping 3, 20 logical CPUs, 34,121,420,800 bytes RAM, Python 3.12.3 and NumPy 2.4.6. One fresh worker and one timed repetition were used per size with an 8 MiB I/O chunk.

| Elements | Elapsed | Peak RSS | Throughput (both streams) |
|---:|---:|---:|---:|
| 1,000,000 | 0.204 s | 54.9 MiB | 9.82M elements/s · 0.037 GiB/s |
| 100,000,000 | 3.989 s | 92.6 MiB | 50.13M elements/s · 0.187 GiB/s |
| 1,000,000,000 | 53.953 s | 92.6 MiB | 37.07M elements/s · 0.138 GiB/s |

Reproduce from the repository after installing `.[fast]`:

```sh
python tools/benchmark_fast.py --sizes 1000000 100000000 1000000000 --repetitions 1 --output docs/benchmarks-v3.json
```

Generation time is excluded. Throughput counts both tensor streams read by the comparison. Repeated reads may hit the operating-system cache; these are not cold-disk, GPU, real-model, or statistically guaranteed results. Peak RSS includes Python and NumPy. The 1M case includes proportionally more process/import overhead, and the 1B rate is lower than 100M on this host.

## Why another tool?

[Safetensors](https://huggingface.co/docs/safetensors/index) is the authoritative format and loader. [safetensors-cli](https://docs.rs/crate/safetensors-cli/0.1.0/source/src/main.rs) lists tensor metadata; [safetensors_explorer](https://docs.rs/crate/safetensors_explorer/0.2.0/source/src/explorer.rs) provides browsing; [huggingface_hub metadata APIs](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.get_safetensors_metadata) inspect Hub-hosted metadata. Weight Witness focuses on a narrower offline handoff: **declared shard ownership + layout-independent value diff + a shareable evidence file**. It does not claim those tools lack all auditing features or that this workflow is globally novel.

Format reference: [safetensors 0.8.0](https://docs.rs/safetensors/0.8.0/safetensors/#format). Shard index reference: [Transformers shard metadata](https://huggingface.co/docs/transformers/main/en/big_models#shard-metadata).

## Contributing

A useful report includes a tiny synthetic reproducer, Python/package versions, expected outcome and actual JSON. **Do not upload private model weights or credentials.** Add a regression test with any fix. Contributions extending dtype/path support must include official-writer interoperability checks and a precise numerical policy.

This project was developed with AI assistance and independent code review. Test results demonstrate the covered cases, not universal correctness or real-user adoption.

## Quickstart and support

### Problem
Audit safetensors shard ownership and compare tensor values without loading a model, importing PyTorch, executing pickle, or sending data anywhere.

### Install
```sh
python -m pip install .
```

### Success
```sh
python examples/make_demo.py --output artifacts/demo && weight-witness diff artifacts/demo/base artifacts/demo/resharded
```
Expected: The unchanged tensors in a different shard layout compare as equal; exit 0.

### Deliberate failure
```sh
weight-witness diff artifacts/demo/base artifacts/demo/candidate --json artifacts/diff.json --html artifacts/diff.html
```
Expected: The actual weight changes are reported as different and exit 1.

### Evidence and coverage boundaries
Evidence includes structural parser tests, real CLI round trips, output-alias protection, deterministic reports, portable/NumPy parity for BF16 and nonfinites, worst-index ties, chunk invariance, HTML truncation, an optional official safetensors/NumPy oracle, and published 1M/100M/1B synthetic benchmarks. Coverage is the documented safetensors dtype/path subset; it is not a model-quality, provenance, malware, or security verdict.

### Support status
Version 0.1.2 is experimental and supports Python 3.10+. The base install has no third-party runtime dependencies; `.[fast]` optionally installs NumPy. The project is not published to PyPI according to the README. Maintenance is best-effort with no SLA.

### Limitations
The scanner supports documented safetensors dtypes and simple relative shard basenames only. The optional NumPy path is CPU streaming code, not a GPU or cold-disk guarantee; it does not certify origin. HTML is top-N by default while JSON remains complete, and each output replacement is atomic but JSON plus HTML are not one filesystem transaction.
