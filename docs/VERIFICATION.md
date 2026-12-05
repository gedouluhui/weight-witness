# v0.1.0 verification record

Maintainer-local checks on 2026-11-18, with an Unreleased v3 addendum below. These are observed checks, not external-user, model-quality, security-certification, or real-model performance results.

## Unreleased v3 flagship — 2026-11-30

The optional NumPy backend, HTML top-N view, benchmark harness and release-tag trigger were developed test-first. New backend tests initially failed because `backend` and `numpy_backend` did not exist; HTML tests initially failed because `top_n` was unsupported; the benchmark test initially failed because the harness was absent. The final Windows newline-hygiene regressions were also reproduced RED: `python -m unittest tests.test_benchmark tests.test_demo -v` ran 2 tests with 2 failures because generated JSON/HTML contained CRLF. Explicit LF writes made the same 2 tests pass without changing report semantics.

Local environment: Windows 11 AMD64, Intel64 Family 6 Model 154 Stepping 3, 20 logical CPUs, 34,121,420,800 bytes RAM, Python 3.12.3, NumPy 2.4.6, safetensors 0.7.0, Weight Witness source version 0.1.2.

| Check | Actual result | Reproduce |
|---|---|---|
| Complete unittest suite | 79 tests discovered: 78 passed, 1 skipped (Windows unprivileged symlink creation) | `python -m unittest discover -s tests -v` |
| Backend/oracle parity | BF16 bit decoding, NaN/Inf counts, finite-pair metrics, first worst-index ties and chunk invariance pass for portable and NumPy backends | `python -m unittest tests.test_compare tests.test_oracle -v` |
| HTML top-N | Alert-prioritized selection, summary-first ordering, explicit omissions, escaping and complete `top_n=None` behavior pass | `python -m unittest tests.test_report -v` |
| Benchmark smoke | 1,000-element harness test and separate 1M smoke completed with equal hashes and positive throughput/RSS evidence | `python -m unittest tests.test_benchmark -v`; `python tools/benchmark_fast.py --sizes 1000000 --repetitions 1 --output artifacts/benchmark-smoke-v3.json` |
| Published synthetic scales | 1M/100M/1B F32 self-comparisons completed; exact hardware, samples, hashes, peak RSS and throughput are in [benchmarks-v3.json](benchmarks-v3.json) | `python tools/benchmark_fast.py --sizes 1000000 100000000 1000000000 --repetitions 1 --output docs/benchmarks-v3.json` |
| Browser report | 18 headless Edge checks passed under CSP, including search/filter, keyboard expansion, responsive widths, no-JS rows, hostile-name text and no external requests | `python tools/verify_browser.py --channel msedge` |
| Build and contents | Wheel and sdist built at unchanged version 0.1.2; NumPy module, benchmark tool/data and `Provides-Extra: fast` metadata verified | `python -m build --no-isolation` plus ZIP/tar inspection |
| Clean artifact installs | Wheel and sdist each installed with `--no-deps` in a fresh venv outside the checkout; NumPy/torch/safetensors absent; portable backend returned equal/different verdicts | Isolated install smoke using both `dist/weight_witness-0.1.2*` artifacts |

| Elements | Elapsed | Peak RSS | Both-stream throughput |
|---:|---:|---:|---:|
| 1,000,000 | 0.204 s | 54.9 MiB | 9.82M elements/s · 0.037 GiB/s |
| 100,000,000 | 3.989 s | 92.6 MiB | 50.13M elements/s · 0.187 GiB/s |
| 1,000,000,000 | 53.953 s | 92.6 MiB | 37.07M elements/s · 0.138 GiB/s |

One fresh worker and one timed repetition were used per size with an 8 MiB chunk. File generation is excluded, both tensor streams count toward throughput, repeated reads may be cached, and peak RSS includes Python/NumPy. This is a synthetic CPU scan/hash/metric benchmark, not a cold-disk, GPU, real-model or model-quality result.

## Environment

Windows, Python 3.12.3. Build backend setuptools 78.1.0. Independent oracle safetensors 0.7.0 and NumPy 2.4.6. The format scope was also checked against the published safetensors 0.8.0 specification; this local run did **not** execute the 0.8.0 library. Browser: headless Edge 157.0.4341.46 with an isolated temporary context.

## Executed checks

| Check | Actual result | Reproduce |
|---|---|---|
| Complete unittest suite | 58 tests discovered: 57 passed, 1 skipped (Windows unprivileged symlink creation) | `python -m unittest discover -s tests -v` |
| Native-writer interoperability | 4 oracle tests passed, including numeric comparison against independent NumPy float64, dtype/shape roundtrips and re-sharding | `python -m unittest discover -s tests -p test_oracle.py -v` |
| Deliberate implementation defects | 6 of 6 isolated mutations triggered their named failing assertions; baseline controls passed; original source hashes unchanged | `python tools/verify_mutations.py` |
| Clean installed wheel | Installed with `--no-index --no-deps` in a new venv; `python -I` ran outside the repository; torch/numpy/safetensors absent; equal/different/bad-index exit codes 0/1/2 and HTML output verified | `python tools/verify_install.py` after build |
| Browser report | 18 checks passed: live search/filter, empty results, keyboard expansion, strip navigation, 1360/768/390px document widths, no-JS readability, hostile-name text rendering, no external requests and no page exceptions | `python tools/verify_browser.py` |
| Build | Wheel and source distribution built successfully without the former deprecated-license warning | `python -m build --no-isolation` |
| Visual review | Desktop screenshot and full mobile-width screenshot opened and inspected; no document-level horizontal overflow or obscured primary controls observed | `docs/demo/preview.png`; local browser script also saves mobile evidence |

The unit suite includes invalid headers, duplicate keys, metadata, shape/offset failures, empty/scalar tensors, shard ownership, source modification, tolerances, signed zero, nonfinite values, BF16 bit decoding, chunk-size invariance, JSON/HTML escaping, output protection and CLI argument errors. Optional oracle absence is reported as a skip, not a pass.

The mutation suite removes index ownership checks, duplicate-key checks, numeric threshold checks, BF16 bit-shift correctness, HTML escaping and both CLI source-output guards. A nonzero process exit alone is insufficient: each variant must fail its named assertion. Mutations run only in disposable copied trees.

## Independent review and fixes

The first read-only review found that Python JSON accepted isolated Unicode surrogates and that a zero dimension could hide an earlier unsigned-64-bit product overflow. Both were independently reproduced, given failing regressions, and fixed at the parser boundary. Native safetensors rejects the same counterexamples.

A second whole-core review identified two error-state inconsistencies: invalid argparse values did not emit JSON, and rendering an error object hid its reason behind an unknown/zero-count report. Both were reproduced and fixed. A separate scoped review confirmed both fixes and checked help/version and injection regressions. No open blocker was reported in that scoped review. This is not an exhaustive formal audit.

## Synthetic demonstration

The demo has 12 tensors in the base checkpoint. Its candidate comparison contains a 13-name union: 6 equal, 4 changed, 1 added, 1 removed, 1 dtype-incompatible. These counts come from `compare_checkpoints` on files generated by `examples/make_demo.py`, not a hand-authored UI fixture. The same tensors re-sharded into two files compare equal. A deliberately wrong index points a real key to the wrong existing shard and is rejected.

To rebuild the public report after generating `artifacts/demo`:

```sh
python examples/render_demo.py
```

The page is explicitly marked synthetic. It is not evidence of a trained model, real production incident, speedup, or accuracy improvement.

## Not verified here

- GPU behavior, model quality, real-model multi-billion-parameter throughput/RSS, cold-disk behavior, or real users. The Unreleased v3 addendum covers only synthetic CPU self-comparisons through 1B elements.
- Safari/Firefox, screen readers, or physical mobile devices.
- Windows symlink behavior on the maintainer's machine. The Linux hosted CI run described below did execute and pass the symlink rejection test.
- Packed/sub-byte dtypes, unknown future dtypes, nested shard paths, and hostile concurrent writers: outside the declared v0.1 scope.
- A universal absence of sensitive information. A scoped pre-publication text/path scan found no credential/private-path pattern matches in selected source files; arbitrary tensor names still need human review before sharing a report.

## Hosted checks

[GitHub Actions run 44173355164](https://github.com/gedouluhui/weight-witness/actions/runs/44173355164), source commit `4c437d9aa6e7ec32bc904255ad1a83515204b818`, completed successfully: Windows and Ubuntu on Python 3.10/3.12/3.13, plus the independent-oracle job (seven jobs). The oracle log explicitly records NumPy 2.5.5 and safetensors 0.8.0, all 58 tests passed with no skips, including the Linux symlink test. The dependency-free Linux job correctly skipped the four optional-oracle tests; those are not counted as passes.

GitHub Pages reported the same commit built successfully. The published demo was then loaded in a separate browser connection: 13 tensor rows, active search/filter enhancement, visible synthetic label, and no resource subrequests. These hosted results are separate from the local 0.7.0 oracle run above. New runs remain visible on the repository; release files and published source must match their reviewed commit.
