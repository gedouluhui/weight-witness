# Changelog

## Unreleased

- Add the optional `[fast]` NumPy CPU backend with `auto`/`python`/`numpy` selection, a dependency-free fallback, BF16/nonfinite/worst-index-tie parity, and chunk-invariant fixed-window reductions.
- Publish reproducible 1M/100M/1B synthetic self-comparison results with hardware, peak RSS, throughput, methodology, and a benchmark harness.
- Make HTML summary-first with alert prioritization, configurable top-N evidence, and explicit omission counts while keeping JSON complete.
- Add `v*` tag CI coverage and include the NumPy kernel, benchmark harness, and published benchmark data in source distributions.

## 0.1.2 — 2026-11-30

- Inject transactional publication and rollback faults directly so Windows and Python matrix runs exercise the exact replace operation deterministically.

## 0.1.1 — 2026-11-28

- Publish paired JSON/HTML outputs through staged backups and reverse-order rollback, retaining named recovery copies if restoration fails.
- Add an official safetensors compatibility corpus distinguishing accepted, rejected and unsupported native extensions.
- Build and install wheel/sdist outside the checkout in CI, and align governance, bilingual quickstarts, documentation validation, and immutable Action pins.
- Current source version. Publication status and supported environments are documented in [README.md](README.md).

## 0.1.0

- Current source version. Publication status and supported environments are documented in [README.md](README.md).
