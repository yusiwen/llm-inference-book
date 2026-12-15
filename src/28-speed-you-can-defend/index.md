# Chapter 28 · Speed You Can Defend

> - **Compute tier**: ⚠️ for the throughput numbers (a real model and a quiet machine); the method needs nothing
> - **Status**: written - the harness behaviour is quoted from minfer's `bench.rs` and `spec_verify.rs` at the pinned baseline; the clock-ramp, contamination and interleaving cases are reported step records (100, 101, 63, 77) and the worked record is the #54 re-measurement in `docs/PERF-QWEN3-4B-VS-LLAMACPP.md`; what is *not* here is the campaign audit (Chapter 26) or the gate itself (Chapter 27)
> - **Build step S28**: A benchmark harness with warmup budgets, interleaved A/B runs inside one window, medians, and a written statement of what the number does not cover.
> - **Rule of this book**: Chapter 1 computed a ceiling; this chapter measures against it. Chapter 26 ran a campaign; this is the measurement discipline that campaign depends on.

## First, the gist

Almost every performance number you will read is incomparable to almost every other one, because the machine state, the prompt length, the quantization and the warmup all changed. Defensible measurement is mostly refusal: refuse to quote a number without its shape and configuration; refuse to compare numbers taken in different sessions; refuse to trust a delta smaller than the window's own noise. This chapter builds a harness that enforces those refusals, then uses it to price one real optimization end to end, including a correction - because a baseline can be contaminated, and a campaign that cannot correct itself is a campaign that publishes the wrong number confidently.

Three habits are the whole chapter, and they are all negative:

- **Name the cell.** A throughput number is meaningless without `pp<P>` or `tg<T>`, the model, the quantization, the backend, the threads and the context size. The harness prints the configuration beside the number because a number alone cannot be filed.
- **Share the window.** Two runs from different sessions, or from opposite sides of a clock ramp, are not an A/B. Alternate the builds inside one window until the window's drift cancels.
- **State the noise floor and the limit.** A delta smaller than the spread of unchanged re-runs is inconclusive; a claim about prefill says nothing about decode; and what was *not* measured belongs on the record with everything that was.

<figure class="book-figure">{{#include ../figures/28-ab-window.svg}}</figure>

*Figure 28.1 - one measurement window: alternate A and B inside it, take the median of the per-round ratios, and compare the delta against the window's noise floor; A from one session against B from another is a different question and is invalid.*

## What you'll be able to do

- Measure prefill and decode separately with steady-state warmup, report the centre and spread the instrument actually prints, and run a two-build interleaved A/B median with the driver you build.
- State a noise floor for a given machine and window, and refuse deltas below it.
- Detect a contaminated baseline and correct a published delta honestly.

## Lessons

- [ ] 1. Two numbers, never one: prefill throughput and decode throughput
- [ ] 2. Warmup budgets, steady state, and the first ten seconds that are not the thing
- [ ] 3. Interleaved A/B inside one window: why cross-session comparisons are invalid
- [ ] 4. Medians, spread, and the noise floor you must state before claiming a win (payoff: the delta that survives re-measurement)
- [ ] 5. Correcting a number: what to do when the baseline was contaminated

### Lesson 1 · Two numbers, never one

A language model has two speeds, and they are limited by different resources. **Prefill** ingests the prompt in one pass: it reads the weights once and does a matrix multiply with many rows, so it is compute-bound (or, at small prompt sizes, launch- and latency-bound) and its work per token is set by the weight matrix, not by the prompt one token at a time. **Decode** produces one token from the whole prefix at a time: it reads the whole weight matrix again for each token, so it is memory-bandwidth-bound. Chapter 1 turned this into a ceiling: bytes read per token divided by streaming bandwidth is the floor of a decode step, and the arithmetic of the matrix multiply is the floor of a prefill. Chapter 22 measured the streaming rate those ceilings use.

Because the two are bounded differently, a single "tokens per second" figure is always a lie of omission. The engine's own benchmark separates them into two test strings, `pp<P>` and `tg<T>`, and the decode case shows exactly what is inside the wall time:

<!-- code: crates/minfer-cli/src/bench.rs::decode_once@e844591 -->
```rust
/// One tg rep: untimed context prefill from position 0, then the timed decode
/// of exactly `n_gen` tokens (sampling included — main.rs's "Generated" caliber).
/// Returns tok/s. Greedy sampling → identical token stream across reps.
fn decode_once(
    model: &dyn ModelDef,
    cache: &mut GraphCache,
    prompt_tokens: &[u32],
    n_ctx: usize,
    p_prompt: usize,
    n_gen: usize,
    seed_tok: u32,
) -> f64 {
    // Fresh context per rep: the prefill re-writes KV slots 0..P and attention
    // never reads beyond a query token's own position (module docs), so no KV
    // zeroing or reload is needed between reps.
    let mut logits = if p_prompt > 0 {
        let positions: Vec<usize> = (0..p_prompt).collect();
        model.forward_graph_cached(prompt_tokens, &positions, 1, n_ctx, cache)
    } else {
        // No context: one seed token starts the decode chain (position 0).
        model.forward_graph_cached(&[seed_tok], &[0], 1, n_ctx, cache)
    };
    let start = Instant::now();
    let mut pos = if p_prompt > 0 { p_prompt } else { 1 };
    for _ in 0..n_gen {
        let sampled = minfer::sampler::sample_greedy(&logits);
        logits = model.forward_graph_cached(&[sampled.token_id], &[pos], 1, n_ctx, cache);
        pos += 1;
    }
    n_gen as f64 / start.elapsed().as_secs_f64()
}
```
<!-- /code -->

Read the boundaries of the timer, because they define the caliber. The prompt prefill runs **before** `start`; the clock covers exactly `n_gen` decode forwards; sampling is inside the timed loop (`sample_greedy` runs between steps, so the decode number includes it); the branch is greedy, so every rep processes the same token stream and the reps are comparable. The module's docs add the other half: each rep starts from position 0 into the same cache, with no model reload and no KV zeroing. That is sound because KV positions are data, not structure - attention reads only up to a query's own position, so a rep never reads a stale slot. A benchmark that had to reload the model between reps would be timing the loader.

The harness's own report format is the "what was measured" contract; later in this chapter it becomes the template for a measurement record. It prints model, size, params, backend, threads, test (`pp...`/`tg...`) and the centre plus spread, so no row leaves the screen without its cell:

<!-- code: crates/minfer-cli/src/bench.rs::print_md@e844591 -->
```rust
fn print_md(
    model_name: &str,
    total_bytes: u64,
    n_params: u64,
    backend: &str,
    threads: usize,
    rows: &[BenchRow],
) {
    let headers = [
        "model", "size", "params", "backend", "threads", "test", "t/s",
    ];
// ...
                format!("{:.2} ± {:.2}", r.mean, r.stdev),
```
<!-- /code -->

The elision is the table-formatting loop that aligns columns. Note the config columns: backend and thread count sit beside the rate because they change the rate, and the test name carries the prompt/output lengths (`pp512` versus `pp2048` is a different measurement even on the same file). The reported spread is the **sample standard deviation** (`n-1` divisor, the llama-bench formula, in `crates/minfer-cli/src/bench.rs::stdev`), while the speculative-verify instrument in the next lessons reports a median and the 10th/90th percentiles - different instruments, so a record must say which centre and spread it prints.

The practical rule is to quote both numbers, with their cells, every time: "decode tg128 74.11 ± 0.19 tok/s and prefill pp241 729.83 ± 0.20 tok/s" - numbers from minfer's #54 re-measurement of Qwen3-4B Q4_K_M on the M4 Pro (`macbook (macOS 27.0.1, Apple M4 Pro)`), reported in `docs/PERF-QWEN3-4B-VS-LLAMACPP.md` - is a measurement; "75 tok/s on the M4" is a rumour. A speedup is a ratio of two cells, and a ratio whose numerator is decode and whose denominator is prefill is arithmetic that should not have been performed. Neither quoted engine instrument is the two-build A/B driver this chapter's Deliverable asks you to build: `bench` reports mean ± sample stdev for one build and `specverify` reports a median and p10/p90 within one build's alternating phases; the interleaved two-binary protocol in Lesson 3 is a written campaign rule, so the driver around the instruments is your code.

### Lesson 2 · Warmup budgets, steady state, and the first ten seconds that are not the thing

A cold machine does not run at its steady rate. The GPU in the engine's campaign box idles at 208 MHz and ramps to 3003 MHz under load; a run of a few seconds may never finish the ramp, so the same binary measured twice can differ by 7 to 12 per cent - **reported** in step record [100](https://github.com/yusiwen/minfer/blob/master/docs/cuda_optimization_steps/100-qs-plane-drift.md), where the qs-plane repack, whose sequential kernel timings looked 12.4 to 15.8 per cent faster, measured **NULL** under interleaved A/B and was reverted. On the CPU side the same time is spent on page faults, first-touch allocations, JIT/weight upload and graph construction. A benchmark that starts its clock at process start is measuring the ramp, not the engine.

The fix is a warmup **budget** measured in time, not in iterations, spent before the clock starts. The benchmark harness reads one environment variable (default 2000 ms) and keeps running the production forward until the budget has elapsed:

<!-- code: crates/minfer-cli/src/bench.rs::run@e844591 -->
```rust
    // doc 100/101: steady-clock warmup budget shared by the pp/tg loops.
    let warmup_ms: u128 = std::env::var("MINFER_BENCH_WARMUP_MS")
        .ok()
        .and_then(|v| v.parse::<u128>().ok())
        .unwrap_or(2000);
// ...
        let warm_start = std::time::Instant::now();
        let mut warm_iters = 0usize;
        while warm_iters < 1 || warm_start.elapsed().as_millis() < warmup_ms {
            let _ = model.forward_graph_cached(&prompt_tokens, &positions, 1, n_ctx, &mut cache);
            warm_iters += 1;
        }
```
<!-- /code -->

The excerpt is the **prefill** branch's warmup: `positions` is that prompt's position vector, defined in the elided setup, and the elision also drops the test-matrix declaration and the opening of the `if p_prompt > 0` branch; `warm_iters` counts the warmup repetitions so a very fast test still runs at least once. The comment names the source and the reason: one rep ramps nothing, so the budget wins over a fixed iteration count. The decode loop is a separate branch with the same shape: an untimed warmup that calls the same `decode_once` as the measured reps, until the budget is spent, then the measured loop. The speculative-verify instrument (`crates/minfer-cli/src/spec_verify.rs::measure_phase`) adds a floor of three warmup iterations for allocator and graph stability on top of the same time budget; its own doc comment records why the switch from 3/1 un-ramped iterations to the budget collapsed the same-config repetition drift from ±7–12 per cent to **±0.1–0.5 tok/s** - reported in step record [101](https://github.com/yusiwen/minfer/blob/master/docs/cuda_optimization_steps/101-steady-state-method.md).

There is a second warmup trap: **the warmup must have the shape of the thing you measure**. The engine's `bench` runs `decode_once` (prefill then decode) in its warmup for the decode test, not a bare forward; the speculative verifier warms up one `nt` phase with that `nt`'s tokens and positions, because `GraphParams.n_tokens` is part of the graph's reuse identity, so switching `nt` rebuilds the graph. A warmup at the wrong shape warms the wrong graph. For end-to-end CLI runs (not the harness), step record 101's recipe is a throwaway warm run (`-n 16`) before the measured run, so the first request does not pay the cold path.

<figure class="book-figure">{{#include ../figures/28-warmup.svg}}</figure>

*Figure 28.2 - throughput from a cold start to steady state: clocks, allocations, weight upload and graph build are paid before the plateau, and a time-budgeted warmup is what puts the measured reps on the plateau.*

The lesson generalises to any engine: **the first ten seconds are not the thing you are measuring** unless you say they are. A long-running server amortises its warmup once and its steady-state rate is the one users see; a one-shot CLI invocation pays it on every call; a benchmark wants the steady state and a warmup that reaches it. Those are three different claims, and each needs its own number.

### Lesson 3 · Interleaved A/B inside one window

Suppose you have a change you believe is faster. If you measure binary A now, rebuild, and measure binary B ten minutes later, the difference you get is the change plus whatever the machine did in those ten minutes. The campaign's own history says that "whatever" is not small: step record [63](https://github.com/yusiwen/minfer/blob/master/docs/cuda_optimization_steps/63-r59b-clean-remeasure.md) reports window drift of -9 per cent to +38 per cent between sessions over the campaign's early rounds, and record [100](https://github.com/yusiwen/minfer/blob/master/docs/cuda_optimization_steps/100-qs-plane-drift.md) reports the clock-ramp band of ±7–12 per cent inside one session. Cross-session absolutes are not comparable; the engine's `docs/CUDA_OPTIMIZATION.md` opens by saying exactly that.

The only instrument that cancels the window is to put both builds **inside** it and alternate them. Build A (the baseline) and build B (the new build) live as two binaries; for each round $i$ run A, then B, then the next round B, A (or A, B, A, B), collecting baseline reading $A_i$, new reading $B_i$ and ratio $r_i = B_i/A_i$ per round in one contiguous window. Whatever the machine is doing during that window is shared by both members of every pair, so the median $\hat{r} = \operatorname{median}_i(r_i)$ is an estimate of the change with the window divided out. Record 77's gate chain writes the protocol down: three or five same-window pairs, warmup, alternating order, medians; and for a headline number, it asks for **distribution separation** - the minimum of the new build greater than the maximum of the baseline - not just a larger mean. Record 101 turns it into a rule for the box: every kernel- or end-to-end claim uses steady-state warmup plus interleaved A/B; sequential before/after runs are invalid instruments.

The engine's speculative verifier shows the same idea in miniature inside a single binary. It measures each `nt` phase in forward order (1, 3, 5) and then again in reverse order (5, 3, 1); the amortisation is computed from the forward pass and the reverse pass exists as a **drift check**:

<!-- code: crates/minfer-cli/src/spec_verify.rs::run@e844591 -->
```rust
    let mut pass1: Vec<Phase> = Vec::new();
    for &nt in &nts {
        eprintln!(
            "specverify: pass 1 nt={nt} n_out={} (warmup {warmup_ms} ms + {reps} timed) ...",
            if force_nout1 { 1 } else { nt }
        );
        pass1.push(measure_at(&*model, &mut cache, nt));
    }
    let mut pass2: Vec<Phase> = Vec::new();
    for &nt in nts.iter().rev() {
        eprintln!("specverify: pass 2 (drift check) nt={nt} ...");
        pass2.push(measure_at(&*model, &mut cache, nt));
    }
```
<!-- /code -->

It is not a two-binary A/B - there is no build change - but it enforces the same discipline against a different nuisance: if the machine drifts during the run, the forward and reverse passes disagree, and the record shows it. The output carries both passes' samples, so a reader can see the drift instead of having it averaged away.

Two other nuisances look like drift and are worth separating. A **live co-tenant** is a real tax on the window (record 63 reports a baseline reading of 3144–3151 tok/s under a live co-tenant against 3181 on a quiet machine). An **idle resident** process is not: record 63's audit found 0 per cent utilisation across 15 samples and two independent anchors within 0.03 and 0.08 per cent of clean-machine values, so the "co-tenant tax" hypothesis was voided. The rule that survives: measure the co-tenant's utilisation before blaming it, and anchor the window with a known-record run. And a **flaky test** is not a noisy measurement: the campaign's gate chain adjudicates flaky tests with an isolated `--exact` rerun - proven isolated or fixed, never silently retried to green.

### Lesson 4 · Medians, spread, and the noise floor

Given a set of samples from one cell, which number do you report and how do you know a delta is real? The default answer of the engine's two instruments differs, and both are honest about what they compute. The benchmark reports mean ± sample standard deviation over the measured reps. The speculative verifier reports the **median** and the 10th and 90th percentiles, keeping the full sample list in its output:

<!-- code: crates/minfer-cli/src/spec_verify.rs::measure_phase@e844591 -->
```rust
    let mut sorted = samples_ms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pick = |q: f64| sorted[((q * (sorted.len() - 1) as f64).round()) as usize];
    Phase {
        nt,
        n_out,
        median_ms: sorted[sorted.len() / 2],
        p10_ms: pick(0.10),
        p90_ms: pick(0.90),
        samples_ms,
    }
```
<!-- /code -->

A median is robust to one disturbed round; a mean moves with every outlier, and its standard deviation is only as meaningful as the distribution allows. That is why the A/B protocol takes the median of the per-round ratios and why `specverify` prints p10 and p90 beside the median: with a handful of rounds, *where the distribution's tails sit* is the information a single ± cannot carry. The denominator of the quantile pick is `len - 1`, so the sample minimum and maximum are reachable rather than being trimmed away - a detail worth copying.

**The noise floor is not a property of the machine alone.** It is the spread of unchanged re-runs under a specific harness, warmup and window. Before warmup the campaign saw ±7–12 per cent clock-ramp drift; after the time-budgeted warmup, same-config repetition tightened to ±0.1–0.5 tok/s on the headline table (record 101). After the baseline-contamination audit, record 63's clean same-window re-measurement produced a spread so tight that ten HEAD runs fell in a range of 3553.8–3591.5 around a 3590.8 median - a different regime from the ±7–12 per cent one. So the floor is measured, not assumed: repeat an unchanged run (A against A) inside the same window, write $A^{(0)}_j$ for its $j$-th reading, report the spread $\max_j A^{(0)}_j - \min_j A^{(0)}_j$, and put it in the record beside every delta. A delta below that spread is **inconclusive** - a verdict the campaign uses deliberately, and a sentence that is worth more than a number that cannot be defended.

State the bar before the measurement. Record 77 records the whole-prefill landing bar at **+1.5 per cent** relative to the re-measured baseline (calibrated early in the campaign); a later campaign's phase gates write their target numbers down before building the kernel. A bar chosen after seeing the result is not a gate, as Chapter 26 showed at a compliance rate of one record in six.

Two more engineering rules belong here because they stop a "measurement" from being a machine measurement instead of an engine measurement. From GATE-CONTRACT rule 4: **bound a gate's runtime by work, not by seconds**, because a verdict that depends on how fast the machine was is a verdict about the machine. The recorded cases: a batched-versus-serial throughput gate asserted two sequential single measurements and failed under a parallel harness (21.20 s "batched" against 9.95 s "serial" = 0.47x in parallel, against 1.50x serially); it now interleaves matched rounds and asserts the median of the per-round `serial/batched` ratios is greater than 1.0. A request-loop gate bounded by absolute deadlines panicked with 16 extra CPU spinners on the box (28 passed, 1 failed); it now bounds work units and a step budget, and its failure detection went from 120 s to 0.18 s. Where a clock cannot be avoided, the rule is interleaved matched rounds, a median, a round count fixed in advance, and every per-round value printed.

And the negative control: **run the unchanged binary through the harness and confirm the delta is null.** Record 100's qs-plane experiment is the model case - its sequential comparison promised a gain, its interleaved A/B measured null, and the null was recorded rather than hidden. A harness that cannot return null will eventually return everything.

### Lesson 5 · Correcting a number

The hardest and most valuable case is not a failed lever; it is a **contaminated baseline**. Step record [63](https://github.com/yusiwen/minfer/blob/master/docs/cuda_optimization_steps/63-r59b-clean-remeasure.md) is the worked example, and it is worth following its sequence as a procedure.

1. **Anomaly, not just a number.** After r59 landed, the on-the-spot measurement claimed +26.2 per cent - an order of magnitude above every same-family lever the campaign had landed (the W_dsc plane +2.35%, the W_exp bundle +5.03%). The kernel-level counter evidence (ffn_down -34.6%, gate/up -35%) was real, but extrapolating it across the whole prefill could not support +26 per cent. The record's own phrase: the magnitude was the alarm.
2. **Check the window first.** The window had a 46 GB co-tenant process resident; 15 utilisation samples all read 0 per cent, and two independent anchors agreed with clean-machine values within 0.03 and 0.08 per cent (llama-bench 3323.29 against 3324.42; the known binary behind the record 3217.0 against 3219.6). An idle resident collects no tax. The window was clean, so the instrument was suspect.
3. **Check the instrument.** Three binaries that claimed to be "the baseline code" were compared in the same window: the healthy anchor, the r59 session's `/tmp` baseline snapshot, and a fresh `git worktree` rebuild of the same commit. The snapshot read 2824.7 tok/s (-12.2 per cent), while the fresh rebuild read 3232.0 (+0.5 per cent). The snapshot was actually the r58-delta binary, mistaken for the pre-r58 baseline. The fingerprint matched: -12.2 per cent is approximately the -12.6 per cent the snapshot's build had measured in its own A/B.
4. **Re-measure, both sides rebuilt.** A fresh HEAD rebuild and a fresh baseline worktree rebuild were interleaved in one window: 3590.8 against 3232.0 = **+11.1 per cent** (and 1.080x against llama-bench 3323.29 at pp3314). The numerator had barely moved; the entire inflation came from the denominator (2843.2 contaminated against 3232.0 healthy). Contamination is **multiplicative**: a baseline deficient by 12 per cent turns a true +11 per cent into +26 per cent. The bigger a delta is hyped, the more suspect its denominator first.
5. **Check what survives.** An orthogonal quantity pinned the scope: the memory two-mode census moved +1454 MB, matching r59's +1456 MB. The mechanism evidence (same-binary before/after kernel numbers) survived; the baseline attribution was voided. The record says: history is not erased. Row 73's value was corrected from +26.2 to +11.1, the original text is preserved with a correction note, and the "co-tenant tax" attribution is struck as a footnote.
6. **Write the rule the incident earned.** Every A/B baseline must be **behaviourally anchored in the same window** before its delta is trusted: re-measure a binary with a known record, or rebuild the baseline commit in a clean worktree. `/tmp` snapshots have no provenance; a baseline binary is a measuring instrument, not scenery.

This book did its own small version of step 5 in Chapter 10. The Q8_0 KV-cache paragraph says the packed cache was 1.224x slower on prefill and 1.239x slower on decode, and then that both halves were retired by later levers - and when the second half was retired, the chapter was rewritten twice, each time naming which half of the claim had expired, who expired it, and what was still owed. The paragraph now carries the four cells, the commit that moved them, and the records behind them. That is the shape a correction should take: keep the original claim visible, overlay the corrected number, and name the evidence and the reason. A record that quietly replaces +26 with +11 without explaining the -12 per cent denominator is not a corrected record; it is a new claim with the same trust problem.

Finally, a correction performed in the open creates its own gate. The campaign's later measurements carry the warmup budget, the interleaving protocol, the anchors and the absolute box labels - the things that would have caught r59's contamination in the first place. `docs/TEST-BASELINES.md` makes the same move for suite counts (Chapter 27): date, device, command, checker. When you correct a number, ask which of these safeguards would have prevented it, and add that one before you publish the next.

<!-- no-code: this lesson is a post-mortem process - its evidence is two step records (63 and 101) and the book's own corrected Chapter 10 paragraph, not a function; the harness it corrects is quoted in Lessons 1-4 and its record output in the table below. -->

## A measurement record

One row per published number, filled from a real record (reported in `docs/PERF-QWEN3-4B-VS-LLAMACPP.md` for minfer #54, `6b95763`, measured on `macbook (macOS 27.0.1, Apple M4 Pro 20-core)`):

| Field | Value | Why it is required |
|---|---|---|
| machine + driver | macbook (macOS 27.0.1, Apple M4 Pro 20-core; Metal) | the same binary reads differently on another box, and a driver change can move the plateau |
| model + quantization | Qwen3-4B-Instruct Q4_K_M (2.32 GiB; the same file for both engines in the original table) | file identity, not just "a 4B model"; weights are the workload |
| prompt length / output length | `-p 241 -n 128 -r 3`; prefill row is `pp241`, decode row is `tg128` | `pp` and `tg` are two numbers, and prompt length moves both |
| warmup and window | minfer bench's steady-clock warm-up budget (default 2000 ms, `MINFER_BENCH_WARMUP_MS`), then three timed reps back to back in one session | an un-ramped run measures the clock; a different session is a different window |
| median + spread | decode **74.11 ± 0.19** tok/s; prefill **729.83 ± 0.20** tok/s (mean ± sample stdev over 3 reps - bench's centre, not a median) | a centre without a spread cannot tell a win from noise; saying which centre it is prevents a false comparison |
| what was not measured | llama.cpp was **not** re-run in this session, so the ratio columns remain the 2026-08 record; one machine, one file, one window | the limit belongs in the record, not discovered later by someone comparing across sessions |

The table is deliberately small. Chapter 28's deliverable is not a dashboard; it is a habit of printing these six fields beside every number and refusing to publish the number until it has them.

## Project

**Build step S28 · a harness that refuses.** Write the harness so that it refuses to print a number without its configuration. Then use it on your own engine and compare against the ceiling from Chapter 1.

Re-measure one of your earlier claims with the new harness. If it moves, that is the lesson: the old number was not wrong, it was unattributed.

## Deliverable

- A harness that measures prefill and decode with warmup, prints the configuration beside the number, and runs a two-build interleaved A/B; the engine's quoted instruments supply mean ± sample stdev (`bench`) and median/p10/p90 (`specverify`), and the alternating driver is yours to write
- A stated noise floor for your machine, measured by repeating an unchanged run
- One before/after with interleaved runs, plus one corrected earlier claim

## How you know you passed

- Every published number carries its configuration and its window.
- A null change measures as null under your harness (the negative control).
- At least one earlier number of yours was corrected, and the correction is documented with the reason.

## Reading

- code: `crates/minfer-cli/src/bench.rs`, `crates/minfer-cli/src/spec_verify.rs` at the book's [pinned baseline](../appendix/baseline.md)
- docs: `docs/cuda_optimization_steps/101-steady-state-method.md`, `63-r59b-clean-remeasure.md`, `77-verification-methodology.md`, `100-qs-plane-drift.md`
- docs: `docs/TEST-BASELINES.md`, `docs/PERF-QWEN3-4B-VS-LLAMACPP.md`
- docs: `docs/CUDA_OPTIMIZATION.md` section 0 for how the campaign recorded deltas across sessions
- [rigorous-bench] Georges, Buytaert and Eeckhout, *Statistically Rigorous Java Performance Evaluation* (OOPSLA 2007) - no arXiv ID (conference paper)

## Backfill

- [x] Question 1: Where does the time go? (compute-bound or bandwidth-bound, and how do I tell?) - Lesson 1: prefill and decode are bounded by different resources, so they get different cells and different ceilings; Chapter 1's arithmetic and Chapter 22's streaming rate are the two rulers.
- [x] Question 2: Why are the weights bytes instead of floats? (what quantization buys and costs) - the workload in every cell is a quantized file: the measurement record's model + quantization row is not decoration, and the same file is the only way two engines' numbers are comparable.
- [x] Question 3: Where does the boundary between the engine and the device live? (graph, backend seam, dispatch) - the configuration row names backend and threads because the seam's dispatch decisions are part of the cell; a number that crossed backend without saying so is a different claim.
- [x] Question 4: How do I know it is correct, and how do I know it is faster? (identity gate, measurement) - Lesson 4's noise floor and Lesson 5's anchored baseline: a delta survives only if it clears the window's own spread and the baseline was built from the code it claims to be; the gate (Chapter 27) decides the first half.
