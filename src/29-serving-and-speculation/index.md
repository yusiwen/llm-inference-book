# Chapter 29 · Serving, and the Speculation Trade

> - **Compute tier**: ⚠️ for measurements under load; the design and the cost model need nothing
> - **Status**: written - the server behaviour, the slot and worker shapes and the speculative loop are quoted from minfer at the pinned baseline; the throughput numbers and the identity battery are reported step records (83, 88, 92, 94, 95) and the Metal audit in `docs/SPECULATIVE-DECODING-PLAN.md`; what is *not* here is a load generator or a latency SLA
> - **Build step S29**: An HTTP server with slots, a bounded batch worker, metrics and a graceful drain - and a speculative decoder that pays for itself or is switched off.
> - **Rule of this book**: The loop is Chapter 20 and the sampler Chapter 13. This chapter is concurrency plus one throughput idea whose cost model decides whether it is worth having.

## First, the gist

Serving turns an engine into a shared resource: several conversations at once, arriving and leaving unpredictably, each expecting a stream. That means slots with their own cache, one worker that batches work against a bound, metrics that answer "why is it slow now", and a shutdown path that drains instead of dropping requests. The second half is speculation, a different way to go faster: a small draft model guesses several tokens, the big model verifies them in one pass, and any prefix that survives is free. It is a real speedup only when the acceptance rate and the verification cost multiply to more than one, which is a fact about a model pair on a machine - not a property of the technique.

Two refusals organise the chapter. The server **refuses to grow without bound**: the queue has a depth, a stuck run has a step limit, and a drain has a deadline; each refusal reaches the client as a named error instead of disappearing into memory. Speculation **refuses to be a sampling shortcut**: every emitted token is still the target's own decision, so the greedy stream must be byte-identical to sequential decode - and features whose state a verify round cannot carry faithfully (mirostat, a grammar, a packed KV cache) are refused at construction rather than sampled differently. A feature that cannot state its limits is not a feature; it is a rigged demo.

## What you'll be able to do

- Serve several sessions with per-slot caches, a bounded worker, and metrics that name the bottleneck.
- Build a speculative decoder and compute, from measurements, whether it pays on a given model pair.
- Shut down cleanly: refuse new work, finish what is in flight, and leave no session in an unknown state.

## Lessons

- [ ] 1. Slots: several conversations, one engine, one device
- [ ] 2. A bounded worker and what a lagging slot does to the ones behind it
- [ ] 3. Metrics and cancellation: the three numbers that explain a slow request
- [ ] 4. Speculation: draft, verify, accept - and the identity contract it must respect (payoff: greedy identity, or the whole idea is a lie)
- [ ] 5. The cost model: acceptance rate times tokens saved against verify cost (payoff: the model pair where speculation loses)

### Lesson 1 · Slots: several conversations, one engine, one device

A single-request engine keeps one KV cache. A server keeps several: each conversation must see only its own prefix, and each needs a place to put the rows the next token will attend to. The engine's slot is that place, and its comments state the two facts the rest of the server is built on:

<!-- code: crates/minfer-cli/src/server/slot.rs::Slot@e004e97 -->
```rust
/// One inference slot. Only ever touched by the serial worker thread, so no
/// locking is needed; the queue provides concurrency between requests.
// ...
pub struct Slot {
    pub state: SlotState,
    pub cache: GraphCache,
    /// B2: the token sequence the slot's KV rows currently hold — row `i` holds
    /// `cached_tokens[i]`. Kept in lockstep with the KV writes (the prefill and
    /// every committed decode token) so the next request can reuse the cache
    /// when its prompt starts with exactly this sequence, and prefills from
    /// position 0 otherwise. Cleared on any error, because a failed request may
    /// have written part of a row.
    pub cached_tokens: Vec<u32>,
    pub n_ctx_slot: usize,
}
```
<!-- /code -->

The elision is the deleted `id`-field comment that explains why the worker addresses slots positionally. `new_slots` divides `n_ctx` equally among the slots - the same `n_ctx_slot = n_ctx / n_slots` convention as llama.cpp's `--parallel` - and gives each slot its own `GraphCache`. That `Slot`/`GraphCache` pair is the **serial** path's model; the batched path in the next paragraph replaces it with its own `SlotState` and one shared arena, while a speculative session deliberately keeps this per-slot run-to-completion path. The lock-free comment is not an optimisation; it is the architecture: all inference runs on one dedicated worker thread, so slot state needs no mutex and no second thread can observe a half-written KV row. Concurrency lives in the queue, not in the state.

The second half is what the worker does with **several ready slots at once**. In the batched path's own `SlotState`, the slots' KV lives as reservations in one arena, and one `forward_batch` per step carries every ready slot's next token - one weight pass for all of them. That is continuous batching in one sentence, and the incremental scope is equally explicit: `crates/minfer-cli/src/server/batch.rs`'s module docs say a speculative session keeps the run-to-completion loop (the identity contract is per request), that prefill stays chunked (`DEFAULT_PREFILL_CHUNK = 2048` fed tokens, so a long prompt no longer blocks every other slot's decode for its whole duration), and that a step's batch is capped at `MAX_BATCH = 16` tokens so CUDA rides its batched split-attention path. The cost of chunking is stated too: each chunk re-streams the weights and re-fills the graph.

<figure class="book-figure">{{#include ../figures/29-slots.svg}}</figure>

*Figure 29.1 - serving slots against a bounded queue: the queue holds the oldest waiters within a depth, the worker admits at most one job per idle slot, and a lagging run is failed and its slot reclaimed; drain answers queued work and lets in-flight tokens finish.*

Three structural consequences follow, and they are the design. First, a slot is a **budget**, not a thread: `n_ctx_slot` is what one conversation may use, and a request that wants more than its share either claims reclamation of idle slots through the arena (as `AppState`'s comment on `n_ctx` describes) or is answered `400` for the context overflow. Second, prefix reuse is a **cache-key equality check**, not a guess: `cached_tokens` is the token sequence the slot's rows hold, so a new request whose prompt starts with exactly that sequence can continue from it, and anything else prefills from position 0. Third, a failed request **clears** `cached_tokens` because a partial KV write has no record of how far it reached; a bad session poisons only its own slot, never the next one.

### Lesson 2 · A bounded worker and what a lagging slot does to the ones behind it

The worker is one thread draining a job channel and stepping the engine. Its failure modes are the interesting part: a request can wait forever if the queue is unbounded; a slot can be held forever if a step wedges; a request can be ignored if shutdown drops the channel. The server answers each with a **named bound**, and all three are counts or structural conditions rather than wall-clock guesses.

The queue is bounded at one number, `MINFER_QUEUE_MAX` (default `QUEUE_MAX = 64`, the job channel's capacity), and admission is oldest-first into idle slots. The overflow is refused at the back of the line, not in the middle:

<!-- code: crates/minfer-cli/src/server/batch.rs::serve_loop@e004e97 -->
```rust
            // #150: the queue bound. Keep the oldest `queue_max` jobs waiting and
            // answer the rest, newest first: a deeper backlog would only make every
            // client wait longer for the same slots, and #121's rule is that a
            // refusal must reach the client rather than disappear into a deque.
            if pending.len() > queue_max {
                let overflow = pending.len() - queue_max;
                let e = ApiError::unavailable(QUEUE_FULL_MESSAGE);
                for _ in 0..overflow {
                    let job = pending.pop_back().expect("overflow counted");
                    reject(job, e.clone());
                }
                metrics
                    .jobs_admitted_total
                    .fetch_add(overflow as u64, std::sync::atomic::Ordering::Relaxed);
                metrics
                    .jobs_dropped_total
                    .fetch_add(overflow as u64, std::sync::atomic::Ordering::Relaxed);
                crate::server::log::warn(format_args!(
                    "[server] queue full ({queue_max} waiting): answered {overflow} job(s) with 503"
                ));
            }
```
<!-- /code -->

The elision above is the earlier drain arm of the same loop. The choice of **newest** for the refusal keeps the oldest waiters' place; the two counter bumps keep the queue accounting exact (`requests_total - jobs_admitted_total` is the backlog, and a dropped job still leaves the queue); and the client gets a 503 whose message names the queue, not a silent hang. ADR-0059 records what this replaced: the batched path once answered 503 whenever every slot was busy while the serial path queued, and the original plan's intent was "defer, never reject with 503". The decision makes both paths queue and makes the **bound** the only refusal on admission, with the drain as the second named refusal.

A draining server refuses at the door: `serve_with_shutdown` sets `draining` **before** the watch fires a request to race the signal, and `serve_loop` answers every queued-but-unadmitted job `503 unavailable_error("server is draining")` at once. In-flight requests are given `MINFER_DRAIN_MS` (default 30 s) to finish; `bounded_drain` returns `Clean` if they do, or `Forced { in_flight }` if the deadline expires, and `drain_abandoned` records what was left. The alternative - awaiting the serve future unboundedly - hangs for as long as the slowest SSE client keeps its connection open, because that client's handler holds a sender clone that keeps the channel alive.

Liveness is the second bound. A step that leaves the engine busy while its `work_units` counter does not move is the #196 arm; a step that keeps advancing the counter while no request completes is the #198 arm, and the two need different bounds. The per-run bound gives every run a stamp at its last attributable progress (a token it committed, a row written for it), and answers `500 server_error("the run made no progress")` when the lag reaches `RUN_STALL_STEP_LIMIT = 64` steps, freeing its slot and letting the worker carry on with the queue. A **queued** job is not a run yet, so waiting can never trip a stall bound - that distinction is structural, not a timeout. That is what a lagging slot costs the ones behind it in this design: the lagging slot is failed on a counted bound, not waited on; and a long prompt is chunked so it interleaves with other slots' decode instead of freezing them. Wall-clock wait bounds were considered and rejected by GATE-CONTRACT rule 4 (Chapter 28): a verdict about the code must not depend on how fast the machine was.

### Lesson 3 · Metrics and cancellation: the three numbers that explain a slow request

When a request is slow, the question is almost always one of three, and `/metrics` answers each with a number whose definition is in its own help text. **Am I waiting?** `minfer_queue_depth` is "jobs accepted by the HTTP side and not yet taken by the worker: the channel backlog plus the worker's pending deque", and `minfer_worker_pending_jobs` is just the worker's own deque. **Am I running, and where?** `minfer_requests_running` is "requests currently occupying an engine slot", against `--n-slots`; a low number with a deep queue means slots are held by long runs, a high number with a shallow queue is the good case. **How fast is the work when it runs?** `minfer_completion_tokens_per_second` is a **trailing-window** rate over recently delivered completion tokens, not a lifetime average - a server that served at 40 tok/s an hour ago and is idle now reads low, which is the honest signal. Beside these, the error families separate what happened: `minfer_requests_rejected_total` (refused before queueing), `minfer_jobs_dropped_total` (admission refusals, including the queue bound), `minfer_requests_failed_total{class=...}` (terminal errors by `ApiError::error_type`), `minfer_worker_stalled_total` / `minfer_worker_stops_total` / `minfer_worker_restarts_total` (worker health). The `/metrics` endpoint keeps working while the model is busy because it carries only `Arc<ServerMetrics>`, with no model or job channel in its state.

The counters are written where the event they name actually happens. A terminal error is counted at the two places an error becomes a response - the non-streaming collection and the SSE error frame - not at the worker's individual send sites, because a ninth send site would be silently uncounted. Completion tokens are counted only when a response is **produced**, which is why cancellation has a definition:

<!-- code: crates/minfer-cli/src/server/metrics.rs::record_tokens@e004e97 -->
```rust
    /// Record one finished request's token counts, and add its completion tokens
    /// to the throughput window.
    ///
    /// Called by the HTTP side when a response is *produced*, so it covers the
    /// batched and the serial path uniformly and needs no plumbing through the
    /// engine. A client that disconnects before its answer is complete is not
    /// counted: those tokens were never delivered, and counting them would report
    /// throughput no user received.
    pub fn record_tokens(&self, prompt: u64, completion: u64) {
        let r = Ordering::Relaxed;
        if prompt > 0 {
            self.prompt_tokens_total.fetch_add(prompt, r);
        }
        if completion > 0 {
            self.completion_tokens_total.fetch_add(completion, r);
            self.token_window.add(completion, now_secs());
        }
    }
```
<!-- /code -->

Cancellation is a dropped connection, and it is handled at two boundaries. On the HTTP side an `InFlight` guard rides the response - for SSE it is owned by the stream and drops when the client is done or disconnects - and its `Drop` decrements `in_flight` and bumps `requests_completed_total`; that is why `in_flight` falls on a disconnected client and a graceful drain does not hang on it. On the worker side, the per-request event channel is the backpressure: when the stream is gone, a send fails and the generation loop returns `500` with the message `client disconnected`, stopping work for a client nobody is listening to. The throughput counters correctly show no extra delivered tokens. That is the cancellation contract in one sentence: **disconnecting stops work at the next token, and a token never delivered is never counted as served**.

### Lesson 4 · Speculation: draft, verify, accept

Speculation changes one loop for another. Instead of one target forward per token, a round runs **d sequential forwards of a small draft model** to propose d tokens, then **one target forward at `nt = d + 1` with `n_out = d + 1`** to evaluate every proposed position at once - using the same `forward_graph_cached` primitive, with the target's KV in its own cache and the draft's in another. Then the accept loop walks the rows in order: sample the target's own token from row i; if it equals proposal i, commit it and continue; at the first mismatch (or the last row), commit the target's sample as the bonus token and end the round. Rejected KV slots cost nothing to roll back: both graphs write rows in place and causal attention only reads rows up to the one being written, so the next round simply overwrites them. The single hole - a full accept leaves the draft's row at `pos + d` unwritten - is repaired with one draft forward. The identity's guarantee lives in the sampler, not in the draft:

<!-- code: src/spec.rs::accept_loop@e004e97 -->
```rust
    for i in 0..=d {
        let mut row = logits[i * nv..(i + 1) * nv].to_vec();
        let (b1, b2) = top2(&row);
        let t = sampler::sample_with_config(&mut row, &s.cfg, prev_tokens, &mut mirostat, rng);
// ...
        if i < d && t.token_id == proposals[i] {
            emitted.push(proposals[i]);
            push_capped(prev_tokens, proposals[i]);
            crate::trace::token_trace(base_pos + i + 1, proposals[i]);
            accepted += 1;
        } else {
// ...
            emitted.push(t.token_id);
            push_capped(prev_tokens, t.token_id);
            crate::trace::token_trace(base_pos + i + 1, t.token_id);
            break;
        }
    }
```
<!-- /code -->

The elisions are the trace printing and the mismatch diagnostic. `push_capped` is the second half of the contract: every committed token enters the penalty window trimmed to `sampler::REPEAT_LAST_N = 64`, the same window sequential decode maintains. Without that cap the spec path's window grew to the whole generation and the repeat penalty reached tokens the sequential run no longer penalized - the divergence that record 94 localised at the first token more than 64 positions back. With the cap and the batched-verify attention made bitwise position-invariant, the identity battery (4 prompts, both cells, `-n 128` and `-n 200`) is **4/4 byte-identical to sequential decode** - reported, with the fixes' cost about +1 per cent on the verify round.

The draft's rule matters to yield, not to correctness. A draft proposal is the argmax of the draft's logits **after the target's deterministic filter prefix**, not a raw argmax:

<!-- code: src/spec.rs::draft_proposal@e004e97 -->
```rust
pub fn draft_proposal(logits: &mut [f32], cfg: &sampler::SamplerConfig, window: &[u32]) -> u32 {
    sampler::apply_deterministic_filters(logits, cfg, window);
    argmax(logits)
}
```
<!-- /code -->

ADR-0072 is the argument: the target's pick is filtered (logit bias, penalties, DRY), so a raw argmax proposes tokens the target demotes. The same-model control - one model as both draft and target, where every proposal *should* survive - measured acceptance at 51.6 per cent with the raw argmax and **58.6 per cent** with the filtered pick at d = 2 under the default repeat penalty (reported). Seven points of yield from a three-line rule. The same control also shows why the rule is not a cure: even with identical weights on both sides the acceptance ceiling is below 100 per cent because verify rows are only tolerance-equal to decode's logits, and a repeat penalty of 1.1 amplifies that difference.

Finally, the identity contract **refuses** what a round cannot carry. ADR-0017 records three loud refusals at construction: mirostat (per-step state the round never commits), a grammar or JSON schema (one automaton state for several rows), and a packed KV cache (it routes the verify band to a different attention kernel, so the reduction schedule would not be the one the guarantee rests on). The adaptive depth controller is capped at d = 7 because `nt <= 8` is bitwise while `nt = 9` crosses into a different GEMM family (Chapter 27's tolerance class); a static `--spec-draft-n 8` remains available for throughput and is documented as outside the identity guarantee. A draft token is never emitted because the drafter believed it - only because the target's own sampler agreed.

### Lesson 5 · The cost model: acceptance against verify cost

Speculation is not free speed; it trades more work per round for more tokens per round. If d tokens are proposed and per-depth acceptance probabilities are p1, p2, ..., the expected committed tokens in a round are $E(d) = 1 + p_1 + p_1 p_2 + \dots + p_1 \cdots p_d$ (the +1 is the bonus or the first rejected row). The round costs one verify forward plus d draft forwards: $V(d+1) + d \cdot t_{\text{draft}}$, against a serial decode step $C_T(1)$. The speedup is therefore

<div class="math-display">

$$
E(d) \cdot C_T(1) / (V(d+1) + d \cdot t_{\text{draft}})
$$

</div>

and the d that maximises it is a property of the model pair and the prompt, not of the technique. The engine's adaptive controller does exactly this maximisation every round from online estimates:

<!-- code: src/spec.rs::pick@e004e97 -->
```rust
        let mut best_d = 1usize;
        let mut best_score = f64::NEG_INFINITY;
        for cand in 1..=d_cap {
            let mut run_p = 1.0f64;
            let mut e = 1.0f64;
            for j in 0..cand {
                run_p *= rate(j);
                e += run_p;
            }
            let cost = self.v[cand - 1] + cand as f64 * self.t_draft;
            let score = e / cost;
            if score > best_score {
                best_score = score;
                best_d = cand;
            }
        }
// ...
        // Hysteresis: keep the incumbent depth unless the challenger wins by
        // AD_SWITCH_MARGIN (see the constant's note on starvation).
        let d = if self.last_pick >= 1
            && self.last_pick <= d_cap
            && best_d != self.last_pick
            && best_score < self.last_score * (1.0 + AD_SWITCH_MARGIN)
        {
            self.last_pick
        } else {
            best_d
        };
```
<!-- /code -->

The elision is the rate-estimate preamble and the score bookkeeping. Three details in the controller are worth copying because each one fixes a measured mis-step (reported in record 95's evolution table). **Acceptance** is a Laplace-smoothed beta mean over observed depths, with an unobserved depth inheriting the depth-1 rate: that optimism makes exploration emergent on flat code acceptance and merely optimistic on collapsing prose. **Cost** is the minimum of the last four samples per nt, not an EWMA, because a deterministic kernel's first execution after a depth switch has capture/warm-up spikes that would poison the curve and lock the controller shallow. **Hysteresis** requires a 10 per cent score margin before switching, because a few unlucky deep trials can drag a beta mean far below the truth, and without the margin the pick collapses to d = 1 and starves that depth forever. The controller is capped at d = 7 for the bitwise identity boundary; with the cap, adaptive passes all four of its pre-registered throughput gates with margin, and the identity battery stays 4/4 - reported.

The measurements are where the technique learns its limits. On the measured 14B + 0.5B pair with d = 2 and a q4_0 draft, step record 88 reports **35.7 / 42.5 tok/s against 25.2 serial = 1.42x / 1.68x** (prose / code), which is 95 per cent and 88 per cent of llama.cpp's absolute speculative speed on the same window - while the engine's own serial decode is about 10 per cent faster than llama's. Deeper is not uniformly better. With the q4_0 draft, d = 8 measured **16.1 tok/s = 0.63x** end-to-end - slower than serial - because accepted tokens collapse with depth on prose and the verify forward gets expensive at nt = 9. With a q4_K_M draft on code-shaped prompts, acceptance at d = 8 reaches 76.5 per cent (above the threshold the campaign computed) and d = 8 reaches **46.6 tok/s** against d = 2's 43.6, 96 per cent of llama.cpp; on prose the same d = 8 collapses to 16.9 per cent acceptance and 24.5 tok/s. The recommendation is therefore a pair: q4_0 draft at d = 2 as the workload-agnostic default, `--spec-draft-n 8 --spec-draft <q4_k_m>` for code sessions.

<figure class="book-figure">{{#include ../figures/29-speculation.svg}}</figure>

*Figure 29.2 - the speculation trade: draft forwards propose, one target verify forward evaluates all rows, the accepted prefix is kept and the first mismatch contributes the bonus; below the break-even acceptance the same machinery is slower than serial.*

The Metal audit added the missing dimension - length. The plan reports that a **1.17x** reading at 64 output tokens fell to **0.96x** over 192 tokens for the same configuration, because acceptance decays with generation length (76.0 per cent to 58.5 per cent) while llama.cpp's stays nearly flat (76.9 per cent to 73.9 per cent). The audited break-even yield is 2.29 tokens per round at 118.1 ms per round against a 51.6 ms decode step; the measured configuration sat below that bar, which is why the 64-token reading did not survive 192 tokens. The survivors of that audit were the proposal rule (ADR-0072, the +7 points) and the verify's logit equality; a 64-token measurement had hidden a losing configuration, so "it pays" is always a claim with a shape, a pair and a length attached.

## Speculation cost model

One row per quantity, filled from the campaign's reported measurements on the 14B target pair and the adaptive controller's gates. Values are **reported** records unless marked; the formula column is arithmetic on those measurements, not a new experiment.

<!-- no-code: this is a cost-model ledger, not a function; its entries are the reported values from records 88, 92, 94 and 95 and the formula from record 95, not an excerpt of one symbol. -->

| Quantity | Symbol | Your measurement | Break-even value |
|---|---|---|---|
| draft tokens per round | `d` | static default `d = 2` (q4_0 draft); `d = 8` with q4_K_M draft on code; adaptive picks per round, capped at 7 for the bitwise identity boundary | the d that maximises `E(d) / (V(d+1) + d * t_draft)`; `d = 8` with q4_0 measured 0.63x end-to-end (record 88) |
| acceptance rate | `p_j` per depth | d = 2, q4_0: 51.6% prose / 74.0% code; q4_K_M: 49.2% / 76.5%; d = 8, q4_K_M: code 76.5%, prose 16.9% (collapses) - record 94 | d = 2 break-even roughly 0.18-0.35 with an efficient verify; d = 8 needs about 0.755 on code (record 94's threshold), below it the deep round loses |
| verify cost vs decode step | `V(d+1) / C_T(1)` | 14B: `C_T(1)` 39.7 ms, `C_T(3)` 48.6, `C_T(5)` 56.2, `C_T(9)` 86.4 before / 73.0 after auto-ksplit (records 92/94/95, reported) | `E(d) * C_T(1) > V(d+1) + d * t_draft`: the round must buy more tokens than it costs |
| net tokens per second | `E(d) * C_T(1) / (V(d+1) + d * t_draft)` | 35.7 / 42.5 tok/s = 1.42x / 1.68x vs serial 25.2 (record 88); code d = 8 q4_K_M 46.6 vs d = 2 43.6; d = 8 q4_0 16.1 tok/s = 0.63x; adaptive passes all four pre-registered throughput gates (record 95); Metal audit 1.17x at 64 tokens -> 0.96x at 192 (plan) | beat serial `C_T(1)` tok/s in the same window, with the same prompt and output length; a 64-token win can be a 192-token loss |

## Project

**Build step S29 · concurrency and a trade.** Build the server before the speculation: speculation changes the loop's shape, and a loop you have not made concurrent yet is not ready for it.

Test the drain: send a request, start shutting down, and require the in-flight token to arrive and the connection to close cleanly.

## Deliverable

- A server with slots, a bounded worker, a metrics endpoint and a drain path
- A speculative decoder behind a flag, with an identity test and a cost model measured on one model pair
- A written verdict: enable it or not, with the numbers that decided

## How you know you passed

- Two concurrent sessions produce the same tokens as running them one after the other.
- Speculation's greedy output is identical to non-speculative greedy output; if it is not, the feature is off.
- The verdict quotes both sides of the trade, including the case where it loses.

## Reading

- code: `crates/minfer-cli/src/server/mod.rs`, `crates/minfer-cli/src/server/slot.rs`, `crates/minfer-cli/src/server/worker.rs`, `crates/minfer-cli/src/server/metrics.rs`, `crates/minfer-cli/src/server/batch.rs`, `crates/minfer-cli/src/server/toolcall.rs`, `src/spec.rs`, `crates/minfer-cli/src/spec_verify.rs` at the book's [pinned baseline](../appendix/baseline.md)
- docs: `docs/OPENAI-CHAT-API-PLAN.md`, `docs/SPECULATIVE-DECODING-PLAN.md`, `docs/LLAMA-CPP-SPECULATIVE-ANALYSIS.md`
- docs: `docs/cuda_optimization_steps/83-d5-r-stage1-spec-loop.md`, `88-d5-r-stage5-final-battery.md`, `92-ksplit-shipped-flip-resolved-no.md`, `94-greedy-identity-and-d8-crossing.md`, `95-adaptive-draft-depth.md`
- decisions: ADR-0017 (speculation refuses what its identity contract cannot carry), ADR-0059 (the batched worker queues against a bound), ADR-0072 (a draft proposal is the target's own filtered pick)
- [spec-decoding] Leviathan, Kalman and Matias, *Fast Inference from Transformers via Speculative Decoding* (2022) - arXiv:2211.17192
- [paged-attention] Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023) - arXiv:2309.06180

## Backfill

- [x] Question 1: Where does the time go? (compute-bound or bandwidth-bound, and how do I tell?) - Lesson 5: a spec round trades one verify forward (compute-heavy, `nt = d+1`) plus d small draft forwards for several tokens; it pays only when acceptance times tokens saved beats verify cost, and on a bandwidth-bound decode step the verify's extra rows are what the cost model prices.
- [x] Question 2: Why are the weights bytes instead of floats? (what quantization buys and costs) - Lesson 5's pair is quantization-specific: q4_0 at d = 2 pays on both prompt shapes, q4_K_M at d = 8 pays on code and loses on prose, because acceptance and verify cost both depend on the draft/target files; the same weight format question reappears as a serving trade.
- [x] Question 3: Where does the boundary between the engine and the device live? (graph, backend seam, dispatch) - Lesson 1's slabs share one graph arena through `forward_graph_cached`/`forward_batch`; Lesson 4's identity sits on the verify kernel band (`nt <= 8` bitwise, `nt = 9` tolerance class), and ADR-0017 refuses a packed KV cache precisely because it reroutes that band's dispatch.
- [x] Question 4: How do I know it is correct, and how do I know it is faster? (identity gate, measurement) - Lesson 4 is the identity contract (byte-identical greedy output or the feature is off; identity battery 4/4 reported) and Lesson 5 is the measurement (interleaved, same-window cost model; a 64-token win that is a 192-token loss is reported as a loss). Chapter 27's gate and Chapter 28's protocol are the two halves this chapter applies.
