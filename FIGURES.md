# Figure plan

> **Status**: in progress - **64 of 65 figures drawn** (13.2 is not drawn by design - see its row). This file is repository material, not book content: it is the drawing order and the acceptance test, and it never appears in the built site.
> **Rule**: a figure must be cheaper to author than the paragraph it replaces, and must carry a claim the prose cannot make as quickly. A diagram nobody remembers is a table.
> **Ship rule**: a chapter's P0 figures are written *with* the chapter, in the same sitting, and are part of what "the chapter is drafted" means - a stub may have none, a `draft` may not owe a P0. P1 figures are added when the chapter is revised, or dropped.

65 figures across the 31 pages that have figures: **50 core (P0)** and **15 supporting (P1)**. P1 figures are drawn only after every P0 exists; a P1 that never gets drawn costs nothing, because its lesson is written to stand without it.

## How a figure is built here (and why)

Three properties, each of which the build stays green through when it is broken. The mechanics live in `mdbook-figures`; the short version:

1. **SVG produced at build time, never in the browser.** No Mermaid, no diagram JavaScript: a client-side renderer is blank wherever scripts are blocked and absent from print/PDF.
2. **Inline, never `<img>`.** CSS custom properties do not cross an image boundary, so an image reference loses the theme in the other four themes.
3. **The source is text in git** - `src/figures/NN-slug.svg`, hand-authored with the shared class vocabulary, diffable, reviewed in the same commit as the prose.

The include idiom, with no blank line anywhere inside the SVG:

```markdown
<figure class="book-figure">{{#include ../figures/01-two-regimes.svg}}</figure>

*Figure 1.1 - prefill is limited by arithmetic, decode by bytes read; the same weights, two different walls.*
```

- **File name = chapter prefix + slug** (`01-two-regimes.svg`), **caption number = `Figure <chapter>.<n>`** in reading order within that page. `figcheck` fails when the two disagree.
- **`viewBox` 810 wide** (or 800 where the content needs it) - the page scales a figure to the column, so a 920-wide box shrinks 11.5 px labels to an illegible 8.6 px.
- **Class vocabulary, shared with the author's other handbook**: `fig-card`, `fig-alt` (band), `fig-t` (title text), `fig-s` (secondary text), `fig-n` (numbers), `fig-cap` (the letterspaced header line), `fig-grid`, `fig-edge`, and accents `fig-a-*` named for meaning (`pos`, `neg`, `acc`, `cheap`, `mid`, `dear`). Fill and stroke come from `var(--quote-bg, #...)`, `var(--quote-border, #...)`, `var(--fg, #...)`; the accents are the only literal colours and must clear 3:1 against both card fills.
- **No LaTeX in a figure** - the SVG cannot see MathJax. Plain text: `A = -0.15`, `gamma`, `V(s)`.
- **`role="img"` and an `aria-label`** that states what a reader should take away. The sentence in the table below *is* that label: if it cannot be written in one clause, the figure is not understood yet.
- **Placement**: immediately after the paragraph or table it explains, never in a gallery.

## The numbers rule

A figure is a claim. Until a chapter measures something, every number in a figure is either a **definition** (32 weights per block, 4.5 bits per weight) or **arithmetic on stated assumptions** (a cache size computed from a model's config), and the caption says which. A figure never carries a *reported* number from the reference project's campaign without naming it as reported. This is the same rule the prose follows, and no gate checks it - the caption is read by a human or not at all.

### Appendix · One run by the numbers

> This page is number **30** in the book's own numbering - it is the first of the appendix pages, and mdBook numbers them on from the last chapter - so its figures take the `30` series and their files the `30-` prefix. Two things to know if the appendix order changes: every later appendix page moves up one number with it, and the figure numbers move by re-naming the eight files (the caption is checked against the file prefix, so the two can never drift apart silently). The nine files were drawn for the reference project's walkthrough first and carried over with the page - `30-rope.svg` in the second pass, when the walkthrough's attention turned out to be position-blind without it; one of them changed on the way in - the space mark is a `_` rather than the byte-level glyph, because this book's prose and figures are ASCII plus Latin-1 (the same rule Figure 11.1 follows, and gate step 2 checks it). In the page itself, two vector rows that had been an aligned monospace block became tables, because `sketch-probe` reads three aligned rows as a ledger drawn with spaces.

| Fig | File | Pri | Shape | Lesson | What it teaches (the aria-label draft) |
|---|---|---|---|---|---|
| 30.1 | `30-one-run-on-a-page.svg` | P0 | flow | §2 · the whole path | The whole path at toy size: three pieces become three ids, one pre-norm layer turns them into three vectors, the output projection gives one score per vocabulary entry, the sampler picks one id, and the next step writes one more KV row and reuses the same graph. |
| 30.2 | `30-text-to-ids.svg` | P0 | ladder | §3 · text to ids | Text to ids at toy size: the pre-tokenizer cuts the prompt into three pieces, each piece is rebuilt from characters by the merge loop, and each surviving piece is looked up in the eight-entry vocabulary. The leading space is drawn as `_`. |
| 30.3 | `30-quantized-weights.svg` | P0 | byte map | §4 · the weights | The weight row and the activation row quantized: one scale per row, an integer per value, the stored bytes, and the integer dot that scales back to the same answer the f32 rows give. |
| 30.4 | `30-one-layer-as-nodes.svg` | P0 | graph | §5 · one layer | One pre-norm layer as the builder emits it: twelve nodes from the first norm to the final residual, each with the toy shape it produces. |
| 30.5 | `30-rope.svg` | P0 | rotation | §6 · RoPE | Rotary position embedding at toy size: each position turns the two dimension pairs of a head by 90 and 45 degrees per step, so the query and key vectors change with position, and the attention score between two tokens stops being a function of their contents alone. |
| 30.6 | `30-attention.svg` | P0 | matrix | §6 · attention | Attention at toy size for one head: the three by three score matrix scaled by the square root of the head dimension, the causal mask blocking future positions, the softmax weights per row, and the weighted sum of the value rows that gives position two its output. |
| 30.7 | `30-kv-rows.svg` | P0 | grid | §7 · the KV rows | The two KV regions of the toy layer: the prefill filled rows 0-2, the first decode step writes row 3 at the position the graph carries, and attention reads the contiguous range 0 to 3. |
| 30.8 | `30-ffn-and-logits.svg` | P0 | flow | §8 · the FFN and logits | The FFN and the output projection at toy size: the two 8-to-16 projections, the SwiGLU product, the projection back to 8, the residual, the final norm, and the eight scores that end in a prediction. |
| 30.9 | `30-sampler-and-loop.svg` | P0 | loop | §9 · sampler and loop | The sampler and the loop at toy size: softmax over the eight scores, top-k keeping three, the greedy pick, and three decode steps that reuse one graph and write one KV row each. |

### Part 0 · Before you start

| Fig | File | Pri | Shape | Lesson | What it teaches (the aria-label draft) |
|---|---|---|---|---|---|
| 0.1 | `00-book-map.svg` | P0 | ladder | Part 0 · routing | Six parts and 29 chapters as a build ladder: each rung compiles on top of the one below, and the GPU rungs are marked as needing hardware. |
| 0.2 | `00-four-questions.svg` | P0 | map | Part 0 · the contract | The four book questions and which part answers each, so a stuck reader can route instead of re-reading. |

### Part 1 · The ground truth

| Fig | File | Pri | Shape | Lesson | What it teaches (the aria-label draft) |
|---|---|---|---|---|---|
| 1.1 | `01-two-regimes.svg` | P0 | panel | L2 | Prefill multiplies a matrix by many activation rows and is limited by arithmetic; decode multiplies it by one row and is limited by the bytes it must read. |
| 1.2 | `01-decode-ceiling.svg` | P1 | nomogram | L4 | The decode ceiling as a nomogram: model file size, bytes read per token, and memory bandwidth, with no machine-specific number baked in. |
| 2.1 | `02-gguf-layout.svg` | P0 | byte map | L3 | A GGUF file from byte zero: header, metadata key-values, tensor table, alignment padding, data blob, and the byte range one tensor occupies. |
| 3.1 | `03-views-and-stride.svg` | P0 | grid | L3 | One 2-D tensor whose rows are packed with **no** padding (616 B each), and a two-row view sharing those bytes: the view's pointer is the parent plus 616, its stride is 616, and it owns nothing. The figure corrects the plan - GGML pads between tensors, never between rows. |
| 4.1 | `04-block-anatomy.svg` | P0 | byte map | L1 | A Q4_0 block: one 16-bit scale and 16 packed nibble bytes for 32 weights, which is the 4.5 bits per weight the file pays. |
| 4.2 | `04-block-error.svg` | P1 | bar | L5 | One outlier weight forces a larger block scale, so the other 31 values are quantized more coarsely: the error a block sees. |
| 5.1 | `05-superblock.svg` | P0 | byte map | L2 | A 256-weight K-quant super-block: eight sub-blocks, one shared d/dmin pair, and the 12 bytes holding eight 6-bit scales and eight 6-bit mins - drawn as it is, not as planned: the packing puts sub-block 5's step in three different bytes. |
| 5.2 | `05-scale-packing.svg` | P0 | byte map | L2 | The 12-byte scale/min plane at bit granularity: which bits of which byte belong to which sub-block's scale or minimum, with sub-block 5 outlined. |

### Part 2 · Arithmetic

| Fig | File | Pri | Shape | Lesson | What it teaches (the aria-label draft) |
|---|---|---|---|---|---|
| 6.1 | `06-layer-weights.svg` | P0 | bar | L1 | One layer's 14.9M weights split by tensor: the three feed-forward matrices are 88 per cent of them, and attention's four are the short bars. |
| 6.2 | `06-quantized-dot.svg` | P0 | flow | L3 | The dot-product contract as dataflow: f32 activations quantized to Q8_0 once, an integer dot against the weight row, and the scale corrections that restore f32. |
| 6.3 | `06-bandwidth-headroom.svg` | P0 | bar | L5 | The three scalar kernels against the machine's measured streaming bandwidth, with the 17x gap drawn as a bracket. |
| 7.1 | `07-lanes.svg` | P0 | lanes | L2 | Eight AVX2 lanes and four NEON SDOT lanes doing the same quantized dot, with the nibble unpack and horizontal fold that differ between them. |
| 8.1 | `08-gemv-vs-gemm.svg` | P0 | matrix | L1 | One activation row against a weight matrix (decode, no reuse) versus N rows against the same weights (prefill, each weight read serving N tokens). |
| 9.1 | `09-precision-ledger.svg` | P1 | flow | L5 | Where each op widens and narrows: f16 or bf16 weights entering f32 accumulation, and the ops whose output must stay f32 for the identity gate. |
| 10.1 | `10-attention-shapes.svg` | P0 | matrix | L1 | Queries, keys and values per head, the causal mask as a triangle, and the three matmuls attention performs over the cached prefix. |
| 10.2 | `10-gqa-heads.svg` | P1 | heads | L3 | Grouped-query attention: four query heads reading one key/value head, and the cache size that sharing divides. |

### Part 3 · Language

| Fig | File | Pri | Shape | Lesson | What it teaches (the aria-label draft) |
|---|---|---|---|---|---|
| 11.1 | `11-merge-loop.svg` | P0 | ladder | L1 | The merge loop on one piece: six byte marks, five rounds, the pair with the lowest merge rank winning each round, ending in one vocabulary token. Drawn as a merge ladder rather than the planned four-dialect panel - only the Qwen2 dialect is measurable here, and a panel of three documented columns beside one measured one is a claim, not a figure. |
| 11.2 | `11-utf8-holdback.svg` | P0 | byte map | L5 | One four-byte character split across two tokens, with the bytes a streamer may print after each id and the bytes it must hold back. |
| 12.1 | `12-prompt-anatomy.svg` | P1 | byte map | L1 | One user turn rendered by the model's own template, drawn twice - once with each segment as wide as its bytes, once with every token the same width - showing that 27 of the 36 tokens are the template, 18 of them a default system sentence the user never wrote. The planned single annotated prompt was replaced because the token row is what makes the small segments readable. |
| 13.1 | `13-sampler-pipeline.svg` | P0 | funnel | L1 | The funnel on one measured step - 151,936 logits, 40 after top-k, 21 after top-p, 1 drawn - beside the same top-p count on all 24 steps of the run, which is what shows that top-k never bound and top-p did the cutting. Bar lengths are log10, because the first and last are five orders of magnitude apart. |
| 13.2 | `13-grammar-mask.svg` | P1 | matrix | L5 | A grammar masking the vocabulary at one decoder state, so tokens that would break the schema are impossible rather than unlikely.  Not drawn: the CLI does not expose the per-state mask, and a hand-drawn matrix would be an illustration of a mechanism rather than a measurement of one. The measured claim it would carry - 8 of 8 constrained runs parse, 0 of 8 unconstrained - is in the lesson as a table. |

### Part 4 · The graph

| Fig | File | Pri | Shape | Lesson | What it teaches (the aria-label draft) |
|---|---|---|---|---|---|
| 14.1 | `14-two-passes.svg` | P0 | panel | L2 | The op histogram of the two graph types, measured from the engine's trace: prefill 443 nodes and decode 440, with the entire difference being three nodes - one input and two `get_rows` for the tail-row gather. The planned imperative-versus-graph panel was replaced because the imperative path is deleted from this tree; a panel of the after against a remembered before would be a drawing, and this is arithmetic from the graph. |
| 14.2 | `14-graph-reuse.svg` | P1 | timeline | L4 | One run as a timeline: step 0 executes the prefill graph built once at 0.5 ms, steps 1-7 execute the same decode graph built once at 0.4 ms, and the KV cell count rises from 34 to 41 underneath a topology row that never changes again. |
| 15.1 | `15-fusion.svg` | P0 | flow | L4 | The rewrite and its orphan, with the measured ledger under it: before, the activation writes a temporary and the multiply reads it back (5 passes over the row); after, one node reads both operands and writes once (3 passes) - and the node that used to feed the multiply stays in the graph with no consumer, no buffer and no execution. The planned panel stopped at "three nodes folded into one"; the engine keeps the third node, so the figure shows that instead. |
| 15.2 | `15-fusion-cost.svg` | P0 | scatter | L5 | Achieved bandwidth of the same 3-to-1 rewrite on two activations at four row counts, against this machine's single-core streaming copy rate (124.7 GB/s): silu sits at an eighth of the line (it is waiting on `expf`), relu sits on it (it is waiting on memory), which is why the same 40% byte reduction is worth 1.06x on one and 1.64x on the other. |
| 16.1 | `16-assignment.svg` | P0 | graph | L3 | The assignment this machine produced, with the ladder it was chosen from: three registry ids, priority metal 300 > cuda 200 > cpu 100, cpu and metal registered and cuda not compiled into this build, and all 443 prefill nodes in one contiguous cpu run with zero cross-split edges. The planned two-boundary picture was replaced because this run has no boundary to draw - the figure prices a boundary instead (a 34x896 f32 residual stream is 121,856 B per crossing) and says so. |
| 17.1 | `17-liveness.svg` | P0 | ledger | L3 | Four numbers for one graph at two scales. The top bar is the book's arithmetic (every transient buffer its own allocation, 84.7 MiB); the three below are the engine's pool at a 28x larger scale - high-water 3.00 MiB, peak live 2.05 MiB, live at the end of the phase 0.60 MiB. Replaces the first-fit span picture this row used to plan: that arena was the book's model, and the chapter now prints the engine's own pool instead, so the figure has to be the engine's numbers on the engine's scale. |
| 17.2 | `17-plane-cap.svg` | P1 | bar | L4 | One cap per load: free at load start splits into the raw weights the loader is about to register, the cap the optional planes share, and a quarter of free held back for the KV and activation pool; the eight planes charge that cap in registration order, and the first one that does not fit is skipped with the raw bytes serving that tensor. |
| 17.3 | `17-memory-ledger.svg` | P0 | bar | L5 | The ledger, each line attributed: weights 463.0 MiB and KV regions 96.0 MiB and pool 3.0 MiB (engine), predicted resident 562.0 MiB (book), observed peak RSS 473.9 MiB (kernel). The prediction is 88.0 MiB *above* the observation; the KV region alone is allocated for 4096 tokens while 34 were written, which is why the sign was predictable and the size was not. |
| 18.1 | `18-cells-and-spans.svg` | P0 | grid | L2 | The measured sharing experiment to scale: a 64-cell arena, the donor's 34-cell run, the sharer's 8-cell run and the 34 rows it borrows in place, and the single free run of 22. Shows why `free_cells` must equal the sum of the runs, and that releasing a pinned donor frees 0. |
| 18.2 | `18-session-file.svg` | P1 | byte map | L5 | A saved KV session as a byte map: 36-byte header with the field offsets, 24 layer records of 4.19 MB, 393,600 bytes of arena bookkeeping (one 16,384-byte owner table per layer), the host blob, the trailing FNV-1a checksum. 99.6 per cent of the file is KV rows. Drawn from the writer's field order and then **checked against a file the engine wrote**: 101,057,232 bytes predicted with an empty host state, 101,058,161 measured, and the 929-byte difference is exactly the host blob. |
| 19.1 | `19-family-deltas.svg` | P0 | block | L3 | A dense layer as a vertical stack with four divergences marked on it: the q/k/v widths and their optional bias, a per-head q/k norm box drawn dashed because only one family has it (and the fused qkv+rope decode path it costs), the rope table's width and scaling, and the tied output at the end. The footer is the chapter's claim: a family owns shapes, flags and a stop set. |
| 20.1 | `20-engine-loop.svg` | P0 | loop | L1 | The loop with the measured costs on it: prompt tokens through a build (0.6 ms) and one prefill pass, sample, append; the first decode step builds the nt=1 shape (0.4 ms) and every later step reuses it. The cache strip underneath says what is never rebuilt, and the stop box lists the three ways out. The footer carries the test: a 24-token and a 1-token generation both build two graphs. |
| 20.2 | `20-step-budget.svg` | P1 | bar | L1 | What a step spends: a prefill token 4.94 ms, a decode token 12.61 ms of which the forward pass is 12.81 (99.2 per cent) and the sampler 0.08 - six pixels, drawn as wide as it is - and the build 0.4 ms once, 3.1 per cent of one step. The point is the opposite of the usual one: there is nothing cheap left in the loop to optimise. |

### Part 5 · Devices

| Fig | File | Pri | Shape | Lesson | What it teaches (the aria-label draft) |
|---|---|---|---|---|---|
| 5.1 | `5-sm-anatomy.svg` | P0 | stack | L2 | One SM: four partitions with a warp scheduler each, over one register file and one L1/shared array - and the two arrays that cap how many warps can be resident at all. |
| 5.2 | `5-execution-hierarchy.svg` | P0 | grid | L3 | The four levels nested - grid, block on one SM, warp, thread - beside the three verbs: blocks are placed, warps are switched, and nothing in a grid synchronises. |
| 5.3 | `5-memory-ladder.svg` | P0 | ladder | L4 | One 32-lane request at three strides: four sectors and no waste, eight sectors and half of it thrown away, thirty-two sectors for the same useful bytes - then the line hashed across partitions behind a crossbar. |
| 21.1 | `21-four-layers.svg` | P0 | stack | L1 | The four layers every backend has - runtime, launch, kernels, executor - drawn for CPU, Metal and CUDA, with the only polymorphic layer marked. |
| 22.1 | `22-memory-hierarchy.svg` | P0 | stack | L3 | The GPU memory hierarchy from registers to device memory with the cost of each level, and the levels a decode kernel actually touches. |
| 22.2 | `22-access-patterns.svg` | P0 | grid | L4 | Three warps reading the same 32 values - coalesced, strided, diverged - and the memory transactions each one costs. |
| 23.1 | `23-seam.svg` | P0 | stack | L1 | The Rust-CUDA seam as five crossings - allocation, ownership, error, wait, link - and what each costs when it is left unowned. |
| 24.1 | `24-ladder.svg` | P0 | ladder | L1 | The matmul ladder as five rungs from elementwise to integer matrix-vector, with the reuse each rung gains and the shape that selects it. |
| 24.2 | `24-tiling.svg` | P1 | matrix | L3 | Shared-memory tiling: one weight tile loaded once and used by every thread in the block, and the reuse factor as arithmetic. |
| 24.3 | `24-planes.svg` | P0 | byte map | L5 | The eight optional weight planes on three quant families: one weight row repacked by split, expansion, pair extraction, permutation or padding, each row with its consumer and its baseline default; pad48 and kmajor are alternatives, q6k_dsc rides the q6k_exp gate, and every one of the eight keeps the raw bytes as its fallback. |
| 25.1 | `25-flash-tiling.svg` | P0 | matrix | L1 | Attention prefill tiled so the score matrix never materializes: the causal triangle, the tiles on it, and the running max and sum replacing a full row. |
| 25.2 | `25-cuda-graph.svg` | P1 | timeline | L5 | A hundred small launches per decode step against one captured graph replayed, on the same time axis. |
| 26.1 | `26-gate-chain.svg` | P0 | flow | L3 | The campaign's gate chain: hypothesis, predicted counts, one lever, correctness, identity, a delta above the noise floor, then land or revert. |
| 26.2 | `26-campaign-verdicts.svg` | P1 | bar | L4 | The campaign's own record by verdict - landed, reverted, measurement-only, closed - showing most levers fail and the failures are the documentation. |

### Part 6 · Proving it

| Fig | File | Pri | Shape | Lesson | What it teaches (the aria-label draft) |
|---|---|---|---|---|---|
| 27.1 | `27-identity-chain.svg` | P0 | flow | L2 | The correctness chain from a hashed fixture through per-op oracles to end-to-end ids, each comparison marked bitwise or tolerance-classed. |
| 27.2 | `27-bisect.svg` | P1 | graph | L4 | Bisecting a mismatch to the first divergent node by comparing per-node dumps down the graph instead of guessing at the last one that looks wrong. |
| 28.1 | `28-ab-window.svg` | P0 | timeline | L3 | Interleaved A and B runs inside one measurement window with their medians and the noise floor, and the cross-session comparison that is invalid. |
| 28.2 | `28-warmup.svg` | P1 | curve | L2 | Throughput against elapsed time from a cold start to steady state, and where a warmup budget must end before a median means anything. |
| 29.1 | `29-slots.svg` | P0 | queue | L1 | Serving slots against a bounded worker queue: two conversations in flight, one lagging, and the drain that finishes in-flight tokens at shutdown. |
| 29.2 | `29-speculation.svg` | P0 | flow | L5 | Speculative decoding: a draft proposing k tokens, the target verifying them in one pass, the accepted prefix kept, and the acceptance rate where the trade stops paying. |

## Drawing batches

One batch per sitting, drawn in chapter order, each batch committed on its own so a broken figure is one commit to revert:

| Batch | Figures | Why this order |
|---|---|---|
| 1 | 0.1-0.2, 1.1-1.2, 2.1, 3.1 | the front door and the file layer: these set the visual vocabulary every later figure reuses |
| 2 | 4.1-4.2, 5.1, 6.1, 7.1 | quantization and the dot product: the diagrams with the most arithmetic in them |
| 3 | 8.1, 9.1, 10.1-10.2, 11.1, 12.1, 13.1-13.2 | the shape diagrams (matrices, funnels) where a picture beats a table |
| 4 | 14.1-14.2, 15.1, 16.1, 17.1-17.3, 18.1-18.2, 19.1, 20.1-20.2 | the graph part: layout-heavy, one shared grid idiom |
| 5 | 21.1, 22.1-22.2, 23.1, 24.1-24.3, 25.1-25.2 | devices: the only batch that needs no measured numbers at all |
| 6 | 26.1-26.2, 27.1-27.2, 28.1-28.2, 29.1-29.2 | the proof part: timelines and gate chains, drawn last because the chapters define the gates |

26.2 (`26-campaign-verdicts`) is the only figure whose numbers must be **derived from the reference project's record** (`docs/CUDA_OPTIMIZATION.md` section 0, one row per step, each labelled landed / reverted / measurement-only / closed). It is drawn after that count is taken with a command and recorded on `src/appendix/measurements.md`, not before.

## Accepting a figure

```bash
python3 scripts/figcheck.py --root . --strict   # structure, theme classes, geometry, captions
mdbook build && grep -o '<svg' book/<page>/index.html | wc -l
```

Then, because the build cannot see any of it: open the page, switch every shipped theme (`light`, `rust`, `coal`, `navy`, `ayu` - `rust` is the one that bites), and look at the rendered figure. One figure per check, read back before the next: a figure can pass `figcheck`, pass the character gate and still have a label colliding with a bar.

## Current state

| Quantity | Value | How |
|---|---|---|
| Planned figures | 63 | this file, one row per figure |
| Drawn | 53 | `ls src/figures/*.svg \| wc -l` |
| Pages that will carry at least one figure | 28 | `rg -l 'include ../figures/' src --glob '*.md' \| wc -l` |
| Chapters with no figure | 3 | 27, 28 and 29 are stubs: their rows above are planned, not drawn |
