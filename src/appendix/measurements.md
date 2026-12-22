# Measurements

> - **Status**: written - the numbers below are the book-wide and baseline counts; each was produced by the command beside it on the date and commit named.
> - **Rule of this book**: a number lives on this page only with the command that produced it and the commit it was read at. A number without those is a claim, not a measurement.

## The book itself

Read 2026-11-12 at commit of this repository that first contains this page.

| Quantity | Value | Command |
|---|---|---|
| Chapters | 29 | `ls -d src/[0-9][0-9]-*/ \| wc -l` |
| Lessons (checklist items under `## Lessons`) | 151 | counted per page by `scripts/probe.py` |
| Pages under `src/` | 48 | `find src -name '*.md' \| wc -l` |
| Prose bytes under `src/` | 1199499 | `find src -name '*.md' \| xargs wc -c \| tail -1` |
| Status | 29 written / 0 draft / 0 stub | `rg -o --no-filename 'Status\*\*: \S+' src/[0-9][0-9]-*/index.md \| sort \| uniq -c` |
| Sources in the reference index | 32 | `python3 scripts/references.py` (prints the count) |
| minfer citations tracked | 174 | `python3 scripts/minfer-drift.py --check-inventory reference/baseline-citations.json` |
| Behaviour probes recorded | 1 run, 1 probe executed / 7 defined | `ls runs/*.json`, `bash scripts/contract-probes.sh --list` |
| Figures planned / drawn | 63 / 62 | `FIGURES.md`, `ls src/figures/*.svg \| wc -l` |
| Reader starter skeleton | 6 crates, 0 dependencies, builds offline | `cp -R starter /tmp/x && cd /tmp/x && cargo build && cargo test` |

None of these are performance numbers. A chapter count is a fact about an outline, not evidence that the book teaches anything.

## The reference project

Read at the [pinned baseline](baseline.md) (2026-12-21) in `github.com/yusiwen/minfer`. The counts are re-derived by `scripts/minfer-drift.py`, which compares them against `minfer.lock`.

| Quantity | Value | Command |
|---|---|---|
| Rust lines in the engine | 121295 | `find src -name '*.rs' \| xargs wc -l \| tail -1` |
| Rust lines in the CLI package | 26983 | `find crates/minfer-cli/src -name '*.rs' \| xargs wc -l \| tail -1` |
| Architecture decision records | 85 | `ls docs/adr/[0-9]*.md \| wc -l` |
| CUDA step records | 201 | `ls docs/cuda_optimization_steps/[0-9]*.md \| wc -l` |
| CUDA kernel sources | 17 `.cu` (+1 `.cuh` header) | `ls src/cuda/kernels/*.cu \| wc -l` |
| `__global__` kernels in those files | 115 | `grep -h '__global__' src/cuda/kernels/*.cu \| wc -l` |
| Unit tests in the engine crate | 812 | `grep -rn '#\[test\]' src --include=*.rs \| wc -l` |
| Integration tests | 24 | `grep -rn '#\[test\]' tests --include=*.rs \| wc -l` |

**These numbers were re-derived, not copied.** The project's own README, its architecture document and its support matrix disagree with each other about several counts, which is exactly why this page states its commands. When a chapter quotes one of these numbers, this page is the source.

## What this page does not cover

This page carries the book-wide and baseline counts; per-chapter measurements live in the chapter that quotes them and in its `facts/*.json` artifact.

| Not on this page | Why | Where to find it |
|---|---|---|
| Throughput on any machine | each chapter reports its own measured numbers with the machine and command | Chapters 20, 22 and 28, and their facts files |
| Any accuracy or tolerance figure | per-chapter oracles live with their gates and fixtures | Chapter 27 and its fixtures |
| Build time and binary size | not measured | `time cargo build --release`, recorded with the toolchain |
| Anything marked *reported* from the project's campaign | quoted from `docs/cuda_optimization_steps/`, never re-run here | the step record it cites |

## Reading

- `docs/TEST-BASELINES.md` and `docs/CUDA_OPTIMIZATION.md` in the reference repository - what the project measures about itself
- [Chapter 28](../28-speed-you-can-defend/index.md) - the harness every future number on this page must come from

## Reading a model file

Not a measurement of the machine, but of the artifact every chapter about bytes is about: the map of a
real GGUF, and the same map produced by a second implementation.

```bash
python3 scripts/gguf-inspect.py ~/.cache/myfer/qwen2.5-0.5b-instruct-q4_k_m.gguf --meta --hex
python3 scripts/facts.py --write ~/.cache/myfer/qwen2.5-0.5b-instruct-q4_k_m.gguf --name gguf-qwen2.5-0.5b
uv run --with gguf python scripts/gguf-crosscheck.py \
    --facts facts/gguf-qwen2.5-0.5b.json --model ~/.cache/myfer/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

Result on the M4 Pro (2026-11-13): 291 tensors, 26 metadata entries, blob at byte 5,947,744, 1,463 of
1,463 structural fields agreeing with `gguf-py`, and the whole map parsed in 0.16 s.
