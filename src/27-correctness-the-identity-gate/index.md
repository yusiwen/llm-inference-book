# Chapter 27 · Correctness: The Identity Gate

> - **Compute tier**: ✅ any laptop (the discipline is the point; the GPU parts need a GPU)
> - **Status**: written - the contract is minfer's `docs/GATE-CONTRACT.md` and ADR-0010 at the pinned baseline, the excerpts below are quoted from that tree, and the failure and bisection cases are reported records (minfer #856 and the arena-offset bug in ADR-0002); what is *not* here is the speed harness (Chapter 28) or the serving layer (Chapter 29)
> - **Build step S27**: A gate that decides, mechanically, whether a change to your engine changed its answers: bitwise where the contract demands it, tolerance-classed where it does not.
> - **Rule of this book**: Measurement is Chapter 28. This chapter is about being right; Chapter 28 is about being fast, and the gate is what stops the second from silently destroying the first.

## First, the gist

An inference engine fails in a way most software does not: a wrong answer is a fluent sentence. Testing therefore has to compare against a recorded truth at a precision the design chose, and it has to say which precision - bitwise for anything with a file-format or cache-layout contract, a named tolerance for anything with a reordered reduction. This chapter builds that gate: golden fixtures with content hashes, per-op and end-to-end comparisons, debug dumps and per-node traces, and the rule the project this book follows adopted - the identity gate is **bitwise by default**, and any tolerance is a **named class** a human wrote down, not a convenient epsilon.

The chain has a shape, and every link states its own bar before it runs:

<figure class="book-figure">{{#include ../figures/27-identity-chain.svg}}</figure>

*Figure 27.1 - the correctness chain: a hashed fixture pins the input, per-op oracles pin individual operations, and end-to-end ids pin the answer the user sees; each comparison is marked bitwise or tolerance-classed.*

## What you'll be able to do

- Build a golden-fixture suite with hashes so a fixture cannot drift silently.
- Decide per comparison whether it must be bitwise, and defend the choice in writing.
- Diagnose a mismatch: per-op dumps, per-node traces, and the bisection that finds the first divergent node.

## Lessons

- [ ] 1. What a wrong answer looks like here: fluent text, no exception
- [ ] 2. Golden fixtures and content hashes: the gate that cannot be talked out of
- [ ] 3. Bitwise by default: why a tolerance is a decision, not a default
- [ ] 4. Dumps and traces: per-layer hidden states, per-node timings, and the first divergent node (payoff: bisection beats guessing)
- [ ] 5. Test baselines as measurements too: what a suite records about itself

### Lesson 1 · What a wrong answer looks like here

There is no exception, no segfault and usually no crash log. A sign error in a quantized dot product, a rope angle off by one pair, a cache row read from the wrong offset: each of them produces a sentence that reads as if the model said it. On a bad day the sentence is even plausible for a while, because the sampler is doing its job and the vocabulary is full of continuations that fit most prefixes.

That changes what a test has to be. A test for an inference engine cannot ask "did the function return"; it has to compare the answer against **a recorded truth** and fail at the first place the two disagree. The cheapest truth to record is the sequence of token ids a greedy run produces, and the most useful failure message names the index, both sides and the artifact the golden came from.

The engine this book follows does exactly that in its pinned real-model gate. The test runs the production decode loop over a recorded prompt and compares the continuation ids with the fixture:

<!-- code: src/models/tests.rs::llama_greedy_tokens_match_the_pinned_llama_cpp_reference@c1f34c6 -->
```rust
    let class = match model.device() {
        Device::Cpu => None,
        Device::Metal => Some("metal"),
        Device::Cuda => Some("cuda"),
    };

    if let Some(key) = class {
        // On a device the ids are pinned as that device's **golden** (its logits
        // differ from the CPU's by class, so a near-tie can legitimately flip), and
        // the prefix on which the two arms agree must stay inside the measured
        // cross-class tolerance.
        let dev = &fx["device"][key];
        assert!(
            !dev.is_null(),
            "llama_pin({key}): this run's forwards execute on the {key} device, but \
             tests/fixtures/llama/reference_tokens.json records no `device.{key}` golden. \
             Run this gate on that box and record the ids it produces (the `cuda` block is \
             the shape) — a device arm never falls back to the CPU's ids, because that asks \
             one numeric class to answer for another"
        );
        let golden = fixture_ids(dev, "ids");
        let tol = dev["tolerance"].as_f64().expect("device.tolerance") as f32;
        let cpu_top2 = fx["cpu_top2"].as_array().expect("cpu_top2");
// ...
        let mut bad = Vec::new();
        for (i, (g, w)) in got.ids.iter().zip(golden.iter()).enumerate() {
            if g != w {
                bad.push(i);
            }
        }
        assert!(
            bad.is_empty(),
            "llama_pin({key}): {model_name} diverged from the recorded {key} golden at {} of \
             {} ids (first difference at index {}, got {}, expected {})\n\
             got:      {:?}\n\
             expected: {:?}\n\
             recorded: {} on {}",
            bad.len(),
            golden.len(),
            bad[0],
            got.ids[bad[0]],
            golden[bad[0]],
            got.ids,
            golden,
            dev["reference"].as_str().unwrap_or("?"),
            dev["box"].as_str().unwrap_or("?")
        );
```
<!-- /code -->

The leading lines select the class from `model.device()` and fetch that class's fixture block; the source comment says why the ids are pinned per class. The `// ...` between `cpu_top2` and the loop is one `assert_eq!` on the two array lengths; everything the failure message needs is in the quoted block. Three things in it are worth copying into your gate. It separates the **expected** (`golden`, from the fixture) from the pointer to **why that is the expected** (`reference`, `box`); it reports the count, the first index, and the two ids; and it refuses to compare a **device** against the CPU's ids. A device has its own numeric class, so the fixture carries a golden per class - `device.metal`, `device.cuda` - and the test looks up the class the run actually executed on rather than the one the crate was compiled for. The device arm asserts **exact** equality of the token ids against that class's golden (`bad.is_empty()`); a near-tie between numeric classes can legitimately produce a different token, which is why each class has its own recorded golden rather than reusing the CPU's. After the ids match golden, `cpu_top2` is the diagnostic: it checks that the prefix agreeing with the CPU reference stayed within the class tolerance and reports the divergence step.

Reported, not measured by this book: at the time of writing, minfer issue [#856](https://github.com/yusiwen/minfer/issues/856) records a real-model gate that is **red**, not green. The Metal packed-versus-f32 gate fails on Qwen3-0.6B Q8_0 with a `q8_0` KV cache - maximum absolute logit difference 16.887, 9.506 at the argmax - while the Qwen2.5-0.5B Q4_0 arm passes at 2.113 / 0.516; the numbers are identical on clean master with the epilogue patch (#844) stashed. The default model is the 0.5B, which passes, so the failure went unnoticed. [This book's issue 11](https://github.com/yusiwen/llm-inference-book/issues/11) tracks the page claim. The lesson is not that the engine is careless; it is that a green gate proves what its fixture covers and nothing beyond it - a fixture on a 0.5B model is not evidence about a 0.6B model's packed cache.

### Lesson 2 · Golden fixtures and content hashes

A fixture with expected outputs is half a fixture if it does not also pin **which artifact produced the expectation**. Model files get re-quantized and re-downloaded; expectations recorded against one file are meaningless against the next. So the fixture records a content hash, and the gate hashes the file before it runs anything.

The engine hashes in 8 MiB chunks and compares the digest against the fixture's `sha256` field:

<!-- code: src/models/tests.rs::sha256_of@c1f34c6 -->
```rust
fn sha256_of(path: &std::path::Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}
```
<!-- /code -->

<!-- code: src/models/tests.rs::llama_greedy_tokens_match_the_pinned_llama_cpp_reference@c1f34c6 -->
```rust
    let path = std::path::PathBuf::from(path);
    let want_sha = fx["sha256"].as_str().expect("sha256");
    let got_sha = sha256_of(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(
        got_sha,
        want_sha,
        "{} is not the pinned {model_name} file — the committed ids belong to the \
         artifact with sha256 {want_sha}; point MINFER_LLAMA_TEST_MODEL at that file",
        path.display()
    );
```
<!-- /code -->

The failure is a *refusal*, not a warning: the committed ids are tied to that digest, so a different file stops the comparison before it can produce a misleading pass. The fixture at `tests/fixtures/llama/reference_tokens.json` holds the model name, the file name, the digest, the prompt ids, the continuation ids and the per-class goldens; the reader can inspect it in the pinned tree and see that the hash and the ids are one object, not two independent claims.

At scale the same idea becomes a manifest. The F6 quantized-file fixtures live in a cache outside the repository, so minfer keeps `tests/fixtures/f6-fixtures.json` under version control: one entry per **content identity** - path, byte count, full `sha256` (or a clearly marked truncated `sha256_prefix`), the exact producer command, the producer's identity (engine commit, llama.cpp commit, compiler, flags), the date, and an absolute box label. When the same path has two recorded contents because two machines' encoders differ, a `divergence_notes` entry has to explain the difference; a path with more than one entry and no note is itself a failure. The checker `scripts/check_f6_fixtures.py` audits the manifest (it can run offline, so CI does) and, in `--verify` mode, hashes the cache against it. S5 of that checker is the property that makes the record maintainable: every fixture path spelled in the source has to be an entry, and every path a producer command names has to be an entry, so a gate that grows a new fixture or a recipe that gains a step cannot silently leave the provenance behind.

A small fixture can be committed and regenerated instead of cached. The engine keeps a 113 KB toy GGUF under `tests/fixtures/toy/toy-qwen2-f32.gguf`, generated by `scripts/gen_toy_gguf.py`, and `--check` reproduces the committed bytes (reported in `docs/TEST-BASELINES.md`); the template end-to-end tests run against it in CI with no download. The two mechanisms solve different problems: the manifest pins files too large to commit, and the generator makes a small fixture reproducible by one command. What they share is the rule in this chapter's Project: **a fixture nobody can regenerate is a fossil.**

### Lesson 3 · Bitwise by default

The default comparison in the contract is not "close enough", it is **equality of bits**. ADR-0010 records the reason in the form of a decision: any change to a kernel or an execution path is A/B'd against the existing path, and the default bar is bitwise-identical. Where bitwise is impossible, the change must **name the tolerance class and its cause** - "the slack is a decision with a stated reason, not a constant".

"Impossible" is a structural statement, not a feeling. The recorded example is the prefill boundary: batched multi-token `mmvq` is bitwise up to `nt <= 8`; at `nt = 9` the matmul falls onto a different kernel whose accumulator lifetime differs, so the comparison there is tolerance-classed. The alternative - extend the bitwise kernel to cover `nt` 9-16 - was tried and rejected by measurement (it re-streamed weights from DRAM or spilled registers), so the boundary stayed and the class was written down beside it. A fused path must be compared against an unfused path that runs the same `FusionPass`, or the two differ by the fusion's own rounding and the comparison measures the wrong thing.

The code names its classes in one function, and the CPU arm is the proof that the default really is zero:

<!-- code: src/models/qwen2/graph/tests.rs::cross_shape_tolerance@c1f34c6 -->
```rust
fn cross_shape_tolerance() -> f32 {
    #[cfg(feature = "cuda")]
    if crate::cuda::CudaState::get().is_some() {
        return 1.0;
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if crate::metal::MpsState::get().is_some() {
// ...
        return 0.1;
    }
    0.0
}
```
<!-- /code -->

The elided comment on the Metal arm gives the class's stated cause (a batched forward runs the windowed attention kernel while a single-sequence forward runs the causal flash/prefill kernel, and the GEMMs tile by `nt`) and reports an observed maximum difference of at most 0.0153 on the 0.5B gates against a class of 0.1; the CUDA arm's doc comment reports a maximum of at most 0.37 on these fixtures against a class of 1.0. Both classes were named before measuring, and both say they are gross-error detectors rather than proofs of correctness: the same-shape gates stay bitwise and are what pin the mechanism. On the CPU the function returns 0.0 - the same comparisons are run bitwise there. Write that class's numeric bar as $\tau_{\text{backend}}$: 1.0 on CUDA, 0.1 on Metal, 0.0 on CPU. A comparison has exactly one bar - bitwise equality ($a = b$) or a named class's $\tau_{\text{backend}}$; a comparison with neither is refused rather than loosely passed.

Two things follow for the reader's own suite. First, the name of a test should let a reader see the bar without reading the assertion: the engine names gates `*_bitwise*`, `*matches_the_cpu_reference*` or `*_is_a_named_tolerance_class`, and ADR-0010 makes that a convention for exactly this reason. Second, **a gate that has never failed has not been shown to test anything.** GATE-CONTRACT rule 3 asks for mutation evidence: break the implementation (not the test), watch the gate go red, revert. The engine pays for that discipline with one seam:

<!-- code: src/testfail.rs::guard@c1f34c6 -->
```rust
pub fn guard(site: &str) -> Result<(), String> {
    if requested(site) {
        Err(format!(
            "[testfail] deliberate failure injected at site '{site}' \
             (MINFER_TEST_CALL_FAIL={site})"
        ))
    } else {
        Ok(())
    }
}
```
<!-- /code -->

One environment variable at the command line (`MINFER_TEST_CALL_FAIL=site`, or `all`, comma-separated) makes any armed chokepoint fail through the same matcher the production path uses, so a mutation run is one command instead of a ticket-local mock. The seam is off whenever the variable is unset - CI, a normal `cargo test`, `compute-sanitizer` - and the property is pinned by a test of its own; in-process arms are thread-local so one gate's deliberate failure cannot reach another gate running in the same test process. Five gates in the project's history had passed for the wrong reason until a deliberate break caught them: a relation-blind comparison, a self-clearing assertion, a process-global table, a wrong-message assertion and a wrong-name assertion. That count is the argument for mutation evidence, and the seam exists because the experiment had become expensive enough to be skipped.

What a tolerance must **not** be is the default convenience. ADR-0010 explicitly rejects a single absolute tolerance such as "logits within 1e-3": it cannot see a regression below the bar, and it makes the bar unattributable, so a legitimate architecture difference and a bug look the same. It also rejects comparing mode A with mode B as the only gate, for the reason GATE-CONTRACT rule 1 states first: both sides can be wrong in the same way. A mode-versus-mode comparison is the fast arm, never the only arm; a value arm computed independently (a scalar oracle, a dequantized reference, a pinned literal) is what catches a shared fault.

### Lesson 4 · Dumps and traces

When the end-to-end gate goes red, it has done its job: it has said the answers changed. It has not said where. The next step is not to read the diff again and guess; it is to raise the resolution until the first divergent **node** is visible, then look at one node.

The engine has three instruments, at three resolutions, and they answer different questions.

**Per-layer state and graph dumps.** Setting `MINFER_GRAPH_DUMP` makes the model's forward write raw f32 files: logits, a handful of early node outputs, and every layer's K and V regions. The comment on the loop says why both halves of the cache are written: persistent buffers are always live, so the dumps are reliable for a layer bisection between two backends.

<!-- code: src/models/qwen2/graph.rs::forward_batch@c1f34c6 -->
```rust
        if let Some(dir) = crate::config::get().graph_dump.clone() {
            static DUMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let dump_n = DUMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let logits = alloc.copy_to_cpu(graph.outputs[0]).expect("logits buffer");
            let tag = if nt == 1 { "decode" } else { "prefill" };
            let _ = std::fs::write(format!("{dir}/logits_{tag}_{dump_n:05}.f32"), {
// ...
            });
            for nid in [0usize, 1, 2, 3, 5, 8, 10, 11] {
                if nid < graph.n_nodes() {
                    if let Some(buf) = alloc.copy_to_cpu(nid) {
                        let mut b = Vec::with_capacity(buf.len() * 4);
                        for x in &buf {
                            b.extend_from_slice(&x.to_le_bytes());
                        }
                        let _ = std::fs::write(format!("{dir}/node{nid}_{tag}.f32"), b);
                    }
                }
            }
// ...
            for layer in 0..model.n_layer() {
                if let Some((k, v)) = alloc.copy_kv_to_cpu(layer) {
                    for (kind, data) in [("k", k), ("v", v)] {
                        let mut b = Vec::with_capacity(data.len() * 4);
                        for x in &data {
                            b.extend_from_slice(&x.to_le_bytes());
                        }
                        let _ = std::fs::write(format!("{dir}/kv{layer}{kind}_{tag}.f32"), b);
                    }
                }
            }
```
<!-- /code -->

The elisions are the byte-packing loop that writes the logits file, and the two comment lines between the node loop and the layer loop. (The `debug_dump` feature and `docs/debug-dump.md` document the older per-layer workflow: `src/dump.rs` now writes only the rendered prompt text, and its header says the per-layer f32 dumps went away with the imperative forward path, the graph path dumping through `MINFER_GRAPH_DUMP` instead. A reader who follows the old doc will find that the mechanism moved - read the source's header, not only the document.) The comparison tool has a gate of its own that is worth stealing: `scripts/compare_layers.py` refuses to compare layers if the two prompt files differ, because a bisection that compared unequal inputs to begin with is not a bisection. Its output table maps a divergence pattern to a suspect - an embed mismatch, attention, FFN, the output matmul, or "bug elsewhere, check the sampler" - which is the outline of the bisection step below.

**Per-node trace.** `MINFER_TRACE=<path>` records every executed node's output statistics (min, max, mean, absolute mean) and a strided sample of its values, one JSON document per run; the visualizer and the live SSE view (`/viz/events`, `src/live.rs::record_node`) consume the same data. The recording function shows the shape of the cheap version:

<!-- code: src/trace.rs::record_node@c1f34c6 -->
```rust
pub fn record_node(
    id: usize,
    dtype: &'static str,
    stats: [f64; 4],
    values: Vec<f32>,
    stride: usize,
    n_total: usize,
) {
    let mut t = trace().lock().unwrap();
    let Some(phase) = t.phases.last_mut() else {
        return;
    };
    let Some(step) = phase.steps.last_mut() else {
        return;
    };
    step.nodes.push((
        id,
        NodeData {
            dtype,
            stats,
            values,
            stride,
            n_total,
        },
    ));
}
```
<!-- /code -->

Two properties make it a diagnostic rather than a profiler: the sample is capped (`MAX_SAMPLE = 64`) and strided, so the memory cost does not scale with the buffer; and the event is a no-op unless a phase and step are open, so a normal run pays one environment check. The graph exports in `src/graph/dot.rs::dump_dot` (Graphviz DOT) and `src/graph/json.rs::runtime_gparams` (the visualizer's JSON) are what let you map a node id in the trace back to the op that produced it.

**Per-op timing.** `MINFER_OP_TIMING` accumulates nanos and call counts per op in a fixed table indexed by the operation, with `op_index` exhaustive over every op variant so a new op is a compile error rather than a silent zero. Its module documentation is a model of saying what a number measures: the timer wraps the scheduler's dispatch, so it includes the backend's prologue and, on a backend that batches nodes into one command buffer, excludes the actual device work; it does not attribute the split-level synchronize, cross-backend staging copies, allocator liveness or input fill. The table is for finding which op got slower, not for pricing a kernel - a difference the book's Chapter 22 launch sheet and Chapter 24 ladder measure at their own resolutions.

**The bisection itself.** Here is a reported case, not a book measurement. A sequence's logits tail turned out to depend on its absolute arena offset; the project's execution plan records that a **layer bisect** put the entry at layer 0's attention output, and then a **rope-injection intervention** - injecting run A's 48 rope outputs into run B - made the logits bitwise identical, proving the entry was RoPE alone. The fix made positions sequence-relative and removed the coupling (ADR-0002), and the offset tests tightened to bitwise. Three method notes survive in the record. A zero from a perturbation probe means nothing without a loud control. A control validates the path, not the equivalence of the perturbation: a single element nudged by 1e-5 is not the same experiment as a distributed offset. And an intermediate buffer may be read only immediately after its own node runs, because the graph's output set does not extend liveness. None of that is about GPU trivia; it is how bisection stops being guesswork:

<figure class="book-figure">{{#include ../figures/27-bisect.svg}}</figure>

*Figure 27.2 - bisecting a mismatch: validate the inputs, compare layer outputs against the reference, split the first divergent layer into attention and FFN, and bisect inside the failing node until one operator is caught.*

The practical recipe is short enough to keep beside the keyboard:

1. **Confirm the inputs.** Same prompt bytes, same token ids, same model digest. If the two runs differ before layer 0, stop - you are comparing different questions.
2. **Compare whole layers.** Walk the layer outputs (or the per-layer K/V dumps) in order; the first layer whose output differs from the reference narrows the search to one block.
3. **Split the block.** Compare attention output and FFN output separately; on a node trace, compare the per-layer stats and the sampled values to see which side is already wrong.
4. **Bisect inside the node.** Swap one implementation for the other where the seam allows it (the fused and unfused paths, the CPU and device backends, a scoped kernel change), and re-run the one comparison that tells them apart. Keep a control arm that differs only in the property under test; GATE-CONTRACT rule 2 documents a negative control that was refused by an earlier length check and therefore proved nothing.

Write down the first divergent node and how you know. That is the Deliverable's third bullet, and it is the difference between a fix and a guess that happened to make the test green.

### Lesson 5 · Test baselines as measurements too

A test suite is an instrument, so its own numbers are measurements: on this box, with this command, at this date, this many tests ran and these many were ignored. Those numbers drift with every new test, every feature gate and every machine, and if they live only in hand-written prose they go stale silently. The engine's answer is to treat them like any other measured number: put the source of truth in a machine-readable ledger, `scripts/test-baselines.toml` (ADR-0023: the ledger lives beside its checker), and have `scripts/check_baselines.py --check` fail when `docs/TEST-BASELINES.md` disagrees - naming the file, the line and both values. Each row carries its absolute box label (`dgxspark (aarch64, GB10 sm_121)`, `x86_64 (CI runner)` - never "this box" or "local"), its date and its command. One row is compared **live** in CI against the cargo log the job just produced (`--check-live`); every other row is a recorded measurement, refreshed only by a real run, because CI has no GPU and no macOS runner. A row whose tests share a binary with a moved CPU row gets a **projection hint** printed beside it, explicitly a hint and not a comparison, so a stale row cannot look current without someone seeing it.

The checker's own help text is the honest limit, and the engine asserts that `--help` contains it:

<!-- code: scripts/check_baselines.py::HELP_LIMIT@c1f34c6 -->
```python
HELP_LIMIT = (
    "What it proves: the prose agrees with scripts/test-baselines.toml, and (in "
    "--check-live) that a counts row's numbers matched a cargo log that was parsed. "
    "What it cannot prove: that a measurement was real."
)
```
<!-- /code -->

That is the same limit every gate in this chapter has: structure can be checked mechanically, truth cannot. The book follows the same discipline for its own artifacts - a facts block that disagrees with its JSON fails the build, and a `passes: true` with no tolerance fails the book's own gate, because a verdict with nothing compared is worse than no verdict. When this chapter's suite records a count, ask the lead's question: **what would have to change to make this number move, and who would notice?**

There is a second half to a suite recording itself: **which paths actually ran**. A test that says "the vectorized dot was used" by asking the dispatch function which branch it believes is self-certifying; the path could be wrong in the same way on both sides, or the report could be stale. The engine's observation half is a counter bumped by the chokepoint itself:

<!-- code: src/testfail.rs::note_checked@c1f34c6 -->
```rust
pub fn note_checked(site: &'static str) {
    CHECKED.with(|c| {
        let mut v = c.borrow_mut();
        match v.iter_mut().find(|(s, _)| *s == site) {
            Some((_, n)) => *n += 1,
            None => v.push((site, 1)),
        }
    });
}
```
<!-- /code -->

A gate calls `reset_checked`, runs the production entry point, and asserts the counter advanced (`testfail::checked(site) > 0`); `vec_ops::tests::f16_dot_uses_the_vectorized_path` is the recorded example. The counter proves a path executed, not that its arithmetic is right - that is the identity gate's job - but it stops the specific self-deception of a gate that asserts a branch it never took. And a suite-count baseline has the same relationship to this counter that a coverage report has to a test: one says how many tests exist, the other says which code they reached. Neither is a proof by itself; together they are why the next person can believe the red and the green.

## Comparison classes

Every comparison in the suite belongs to a written-down class. This is minfer's table as the contract and the code state it at the pinned baseline; your engine's table will have the same rows and possibly different numbers.

<!-- no-code: this is the chapter-specific ledger - a table of decisions and the gate that enforces each, not a function or a passed gate. The code for each row is quoted or named in the lesson above; a second excerpt per row would duplicate them. -->

| Comparison | The bar | Why | Where enforced |
|---|---|---|---|
| quantized file vs reference | bitwise, no tolerance | deterministic integer program; the file format is a contract (ADR-0020) | F6 byte-parity gates and the fixture manifest |
| per-op CPU vs oracle | bitwise for integer and quantized dots; a relative 1e-5 class for the f16 dot | integer sums are exact; a reordered f32 reduction rounds differently, and the class names that cause | `avx2_q8k_dots_match_scalar_bitwise`, `f16_dot_matches_the_scalar_oracle` |
| backend vs CPU | ids exact (per-class golden); logits a named class: 1.0 CUDA, 0.1 Metal, 0 CPU | CPU quantizes activations to Q8_0 while devices read f32 (ADR-0010); a near-tie can flip a token inside the class | the pinned llama gate, Chapter 21's token-sha256 gate |
| end-to-end ids | bitwise, no tolerance | a wrong token is a wrong answer; "fluent" is not a tolerance | the fixture's `continuation_ids`, Chapter 13's deterministic replay |
| session reload | bitwise, no tolerance | the restored rows are the bytes the in-memory run wrote | the session-reload gate, Chapter 18's checksum |

Where the enforcement lives, with paths: the quantized-file row in `tests/fixtures/f6-fixtures.json` and `scripts/check_f6_fixtures.py`; the per-op row in `src/quants/avx2_correctness.rs::avx2_q8k_dots_match_scalar_bitwise` and `src/vec_ops/tests.rs::f16_dot_matches_the_scalar_oracle`; the backend row in `src/models/tests.rs::llama_greedy_tokens_match_the_pinned_llama_cpp_reference`; the session row in `src/models/qwen2/graph/tests/cuda_kv.rs::a_session_resumed_from_disk_continues_bitwise`.

Three rows are worth reading twice. **Per-op CPU vs oracle** is where a reader usually grants a tolerance without noticing: a vectorized f16 dot compares against a scalar oracle with a `1e-5` relative bound because the summation order differs, while a quantized int8 dot is asserted *bitwise* because integer sums are exact - the class follows the arithmetic, not the writer's nerves. **Backend vs CPU** splits into two claims that are often conflated: the **ids** are exact (the chapter's whole point is that a wrong answer is a wrong token) while the **logits** are tolerance-classed because the CPU quantizes activations while the device reads f32. And **session reload** is bitwise because there is no arithmetic in saving and loading bytes; if that comparison ever needs a tolerance, the bug is in the serializer, not in the floating-point class.

## Project

**Build step S27 · the gate you cannot bypass.** Build the gate before the second backend, not after. A gate written after two implementations exist tends to be calibrated to whatever they happen to disagree by.

Keep one fixture you can regenerate with a single command, and hash it. A fixture nobody can regenerate is a fossil.

## Deliverable

- A gate script that runs the suite and fails on any unclassified mismatch
- Fixtures with content hashes, regenerable by a documented command
- One mismatch diagnosed to a single node, written up

## How you know you passed

- A deliberately broken kernel is caught, and the failure names the fixture and the class.
- No comparison in the suite uses an epsilon that is not written down as a class.
- The fixture's hash is checked before the comparison runs, and the test would fail if it drifted.

## Reading

- code: `src/testfail.rs`, `docs/GATE-CONTRACT.md`, `src/graph/dot.rs`, `src/graph/json.rs`, `src/dump.rs`, `src/trace.rs`, `src/live.rs`, `src/optiming.rs`, `src/models/tests.rs`, `src/models/qwen2/graph.rs`, `src/models/qwen2/graph/tests.rs`, `scripts/check_baselines.py`, `scripts/check_f6_fixtures.py`, `scripts/compare_layers.py` at the book's [pinned baseline](../appendix/baseline.md)
- decisions: ADR-0010 (the identity gate: bitwise by default), ADR-0020 (a quantized file is byte-identical), ADR-0023 (machine ledgers live beside their checkers), ADR-0002 (the arena-offset bisection this chapter reports)
- docs: `docs/TEST-BASELINES.md`, `docs/debug-dump.md`, `docs/GGUF-TOOLING.md` (the F6 fixture recipes)
- fixtures: `tests/fixtures/llama/reference_tokens.json`, `tests/fixtures/f6-fixtures.json`, `tests/fixtures/toy/toy-qwen2-f32.gguf` (generated by `scripts/gen_toy_gguf.py`)
- [goldberg] Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic* (ACM Computing Surveys, 1991) - no arXiv ID (journal paper)
- [ieee754] *IEEE 754-2019, Standard for Floating-Point Arithmetic* - no arXiv ID (standard)

## Backfill

- [x] Question 1: Where does the time go? (compute-bound or bandwidth-bound, and how do I tell?) - Lesson 4's three resolutions and their limits: per-op timing says which op changed, the trace and dumps say where, and Chapter 22's byte arithmetic and Chapter 24's ladder are what turn "slower" into a cause.
- [x] Question 2: Why are the weights bytes instead of floats? (what quantization buys and costs) - Lesson 2: the fixture is a contract on the quantized bytes, and ADR-0020 makes a quantized file byte-identical to the reference or wrong; a tolerance on a deterministic integer program is a way of not looking.
- [x] Question 3: Where does the boundary between the engine and the device live? (graph, backend seam, dispatch) - Lesson 3 and the class table: the backend-versus-CPU row is exact on ids and a named class on logits, because the CPU quantizes activations while the device reads f32; the class is where the seam's numeric contract is written down.
- [x] Question 4: How do I know it is correct, and how do I know it is faster? (identity gate, measurement) - this whole chapter is the first half: a hashed fixture, a bitwise default, mutation evidence, and a bisection that names the node; Chapter 28 is the second half, and the gate is what makes its numbers mean anything.
