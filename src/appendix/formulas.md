# Formula Index

> - **Status**: written - every statement below is the canonical form of an equation a written chapter derives or uses, covering all 29 chapters and the Part 5 device page; where a chapter says the equation in words only, the entry says so and is labelled *textbook fact*.
> - **Rule of this page**: the statement is owned here, once. The derivation, the numbers and the caveats stay in the chapter that teaches them, and this page links there rather than repeating them.

An engine is a handful of equations executed a few billion times. The chapters introduce them one at a time, in the order a reader builds the engine, which is the wrong order for looking one up. This page is the other order: every equation the book uses, stated once, with the chapter and lesson that owns it.

## How to read this page

- **One entry per formula**, grouped by the stage of inference it belongs to, not by chapter.
- **The key in backticks is the address.** `f-kv-bytes` is stable and citable from anywhere; there is no equation numbering because TeX numbering cannot be referenced across mdBook pages without breaking.
- **`Where`** names the chapter and lesson that derives or uses the equation: `[Ch 10](../10-attention-and-kv-by-hand/index.md) · L3` means Chapter 10, Lesson 3.
- **A label is part of the statement.** *textbook fact* means this book teaches the equation in words and the form below is the standard one - the chapter is the authority on what the engine does with it, not on the algebra. Everything unlabelled is derived in the chapter named.
- **Symbols are the chapters' own**, and they do disagree in one place worth knowing: the head dimension is $h_d$ in Chapter 9 and $d$ in Chapter 10. They are the same quantity.

## 1. What one token costs

The four equations that decide whether any later speed number is possible. Chapter 1 derives all of them from a file size and a bandwidth.

### `f-loop` · the decoding loop

<div class="math-display">
$$
x_{t+1} = \operatorname{draw}\big(\operatorname{model}(x_0, \dots, x_t)\big), \qquad x_{t+1}\ \text{appended to the prefix}
$$
</div>

What it tells you: one token costs one pass over the model, and the prefix is an input, not a return value. Every optimisation in the book attacks one of those two facts - how many passes, or how much of the prefix is recomputed.

Where: [Ch 1](../01-one-token-at-a-time/index.md) · L1.

### `f-intensity` · arithmetic intensity

<div class="math-display">
$$
\text{intensity} = \frac{2\ \text{FLOP per parameter}}{b/8\ \text{byte per parameter}} = \frac{16}{b}\ \text{FLOP per byte}
$$
</div>

What it tells you: a decode step's arithmetic per byte moved depends on the weight format and on nothing else - not the model width, not the sequence length. At four and a half bits a decode step performs about 3.6 FLOP for every byte it reads, which is why it is memory-bound on any machine with thousands of lanes.

Where: [Ch 1](../01-one-token-at-a-time/index.md) · L3.

### `f-ridge` · the roofline ceiling

<div class="math-display">
$$
\text{ridge} = \frac{\text{peak FLOP per second}}{\text{peak byte per second}}, \qquad \text{achievable} \le \min\big(\text{peak FLOP per second},\ \text{intensity} \times \text{bandwidth}\big)
$$
</div>

What it tells you: one comparison, two machines. A workload whose intensity sits below the machine's ridge is bound by bytes; above it, by arithmetic. Quantized decode at an intensity near 4 sits far below a GPU's ridge and close to a CPU's, which is why the same kernel is memory-bound on one and nearly balanced on the other.

Where: [Ch 1](../01-one-token-at-a-time/index.md) · L3. The appendix's [machines](machines.md) page carries the measured bandwidths the comparison needs.

### `f-ceiling` · the decode ceiling

<div class="math-display">
$$
\text{tokens per second} \le \frac{\text{bandwidth}}{\text{bytes read per token}} \approx \frac{\text{bandwidth}}{\text{file size}}
$$
</div>

What it tells you: the second step is the assumption, not the algebra - it says every byte of the file is read exactly once per token, which is what a well-written decode kernel does. Quoted in the book as a ceiling that a measurement is checked against, never as a prediction of what a kernel achieved.

Where: [Ch 1](../01-one-token-at-a-time/index.md) · L4.

### `f-bpw` · bits per weight, measured from the file

<div class="math-display">
$$
b = 8 \cdot \frac{\text{file size in bytes}}{\text{parameter count}}
$$
</div>

What it tells you: the format's name is not the answer. A 7B model at "Q4_K_M" lands at 4.92 bits per weight, because the name describes the common block and the file is a mix of blocks. This is the equation that turns a file listing into a bandwidth prediction.

Where: [Ch 1](../01-one-token-at-a-time/index.md) · L4; the same division is applied to every dtype in [Ch 3](../03-tensors-strides-and-bytes/index.md) · L2.

## 2. The file and its tensor table

### `f-file` · what a model file contains

<div class="math-display">
$$
\text{file} = \text{header} + \text{metadata} + \text{tensor table} + \text{padding} + \text{blob}
$$
</div>

What it tells you: five regions, in that order, and only the last one holds weights. Every offset in the tensor table is relative to the blob, not to the file - the single most common off-by-one in a first parser.

Where: [Ch 2](../02-the-file-is-the-model/index.md) · L1, applied in L3.

### `f-blob-align` · where the blob starts

<div class="math-display">
$$
\text{blob start} = \left\lceil \frac{\text{end of tensor table}}{\text{alignment}} \right\rceil \times \text{alignment}
$$
</div>

What it tells you: the padding is the format's concession to zero-copy - every tensor begins on an aligned boundary, so a typed view over the mapped file needs no fix-up. The ceiling, not a round, because the end of the table is rarely aligned.

Where: [Ch 2](../02-the-file-is-the-model/index.md) · L3.

### `f-tensor-bytes` · a tensor's byte length

<div class="math-display">
$$
\text{bytes} = \frac{\text{number of elements}}{\text{elements per block}} \times \text{bytes per block}
$$
</div>

What it tells you: a quantized tensor has no length until the block layout is known, which is why the type tag indexes a block table rather than naming a byte size. The division must be exact; a shape that is not a whole number of blocks is a refusal, not a rounding.

Where: [Ch 2](../02-the-file-is-the-model/index.md) · L3, with the block table in [Ch 4](../04-quantized-blocks-the-base-formats/index.md) · L1.

### `f-offset` · element offset from strides

<div class="math-display">
$$
\text{offset}(i, j) = i \cdot \text{stride}_0 + j \cdot \text{stride}_1, \qquad \text{stride}_0 = 1,\quad \text{stride}_1 = ne_0
$$
</div>

What it tells you: row-major, innermost dimension contiguous, and GGML stores dimensions innermost-first - so `[896, 151936]` means 151,936 rows of 896, not the reverse. Get the convention backwards and every tensor is transposed, which reads as a slow kernel rather than a bug.

Where: [Ch 3](../03-tensors-strides-and-bytes/index.md) · L2.

### `f-row` · row bytes for a quantized row

<div class="math-display">
$$
\text{blocks per row} = \frac{ne_0}{\text{elements per block}}, \qquad \text{row bytes} = \text{blocks per row} \times \text{bytes per block}
$$
</div>

What it tells you: a row of 896 Q5_0 weights is 28 blocks of 22 bytes, so 616 bytes - not 896 values of anything. This is also the equation that makes a misaligned row a refusal: 896 works, 900 does not.

Where: [Ch 3](../03-tensors-strides-and-bytes/index.md) · L2.

## 3. Blocks, scales and bits

A block format trades a scale per group of weights for precision. The first equation is the trade; the rest are the five formats the book's own file uses.

### `f-scale-overhead` · what a scale costs

<div class="math-display">
$$
b = b_{\text{data}} + \frac{16}{\text{block size}}
$$
</div>

What it tells you: the scale is pure overhead - sixteen bits that describe the weights instead of being one of them. At 32 weights it costs half a bit per weight; at 16 it costs a whole bit; halving the group halves the error a block sees and doubles what the scale costs. The 32 in the formats is that trade settled empirically (*textbook fact*; the chapter cites the experiment).

Where: [Ch 4](../04-quantized-blocks-the-base-formats/index.md) · L1.

### `f-q4-0` · Q4_0, quantize and reconstruct

<div class="math-display">
$$
d = \frac{\max}{-8}, \qquad q_j = \min\left(\operatorname{trunc}\left(\frac{x_j}{d} + 8.5\right), 15\right), \qquad \hat{x}_j = d\,(q_j - 8)
$$
</div>

What it tells you: four bits per weight, one f16 scale, and a code centred on 8 rather than on zero. The truncation is not a stylistic choice: the reference truncates toward zero and clamps, and a rounder quantizer drifts from `llama-quantize` by twelve nibbles in 64,512 on one tensor - which is why Chapter 5 argues a file format needs byte identity, not a tolerance.

Where: [Ch 4](../04-quantized-blocks-the-base-formats/index.md) · L2 and L5.

### `f-q4-1` · Q4_1, the offset twin

<div class="math-display">
$$
d = \frac{\max - \min}{15}, \qquad m = \min, \qquad q_j = \min\left(\operatorname{trunc}\left(\frac{x_j - m}{d} + 0.5\right), 15\right), \qquad \hat{x}_j = d\,q_j + m
$$
</div>

What it tells you: a second f16 buys a minimum, so the block's range is fitted instead of centred - better on a block whose values are all positive, at two extra bytes per 32 weights (5.0 bits instead of 4.5). The two fields, the divisor, the truncation toward zero and the clamp at 15 are the format's (*textbook fact*); the chapter reads the block's fields and reconstructs its 32 weights.

Where: [Ch 4](../04-quantized-blocks-the-base-formats/index.md) · L2.

### `f-q5` · what one more bit buys

<div class="math-display">
$$
b = 1 + 4 + \frac{16}{32} = 5.5\ \text{bits per weight}
$$
</div>

What it tells you: the fifth bit is a separate plane of high bits, not a wider nibble - 22 bytes for 32 weights. The extra bit is where Q5_0's notorious bug lives: reconstruct it in the wrong order and every value is off by a power of two inside its block.

Where: [Ch 4](../04-quantized-blocks-the-base-formats/index.md) · L3.

### `f-q8-act` · Q8_0, the activation format

<div class="math-display">
$$
d = \frac{\operatorname{amax}}{127}, \qquad q_j = \operatorname{round}\left(\frac{x_j}{d}\right), \qquad \hat{x}_j = d\,q_j
$$
</div>

What it tells you: eight bits per activation value, computed on the fly per 32-wide block, and here the rounding *is* a round - unlike the weight formats. This is the format that makes the integer dot product possible: a Q4_0 weight block times a Q8_0 activation block is an integer accumulation with two f32 multiplies per block - one combining the two scales, one applying the product to the integer partial.

Where: [Ch 4](../04-quantized-blocks-the-base-formats/index.md) · L4.

### `f-q4k` · Q4_K, the super-block

<div class="math-display">
$$
b = 4 + \frac{128}{256} = 4.5,\qquad \text{layout} = 144\ \text{bytes per 256 weights}
$$
</div>

What it tells you: the super-block does not make a file smaller - Q4_0 and Q4_K are both 4.50 bits per weight. It spends the same 128 description bits per 256 weights on sixteen numbers instead of eight: eight 6-bit scales and eight 6-bit minimums, plus two shared f16 values. Same price, twice the resolution inside it.

Where: [Ch 5](../05-k-quants-and-byte-identity/index.md) · L1.

### `f-q6k` · Q6_K, and why 6.5625

<div class="math-display">
$$
b = \frac{8 \times 210}{256} = 6.5625
$$
</div>

What it tells you: about 1.94 bits (23 per cent) below Q8_0's 8.5, and about 77 per cent of Q8_0's 272 bytes for the same 256 weights - the format that pays for itself on the tensors where four bits visibly hurt. Its sub-block count differs from Q4_K's (sixteen of 16 weights, signed 8-bit scales, one f16 for the whole super-block), which is the field order everybody gets wrong once.

Where: [Ch 5](../05-k-quants-and-byte-identity/index.md) · L3.

## 4. The arithmetic

### `f-dot-quant` · the quantized dot product

<div class="math-display">
$$
\sum_j w_j a_j = \sum_{\text{blocks}} d_w^{(b)}\, d_a^{(b)} \sum_{j \in b} q_{w,j}\, q_{a,j}
$$
</div>

What it tells you: the integer sum is exact and the only float work is two f32 multiplies per block (combine the two scales, then apply the product to the partial) - 34 bytes of activation block against 18 bytes of weight block. Every kernel in Part 2 and Part 5 is some arrangement of this one line, and the arrangement is what the speed numbers measure.

Where: [Ch 6](../06-the-dot-product-contract/index.md) · L3; the error the Q8_0 activation contributes is budgeted in L2.

### `f-dp4a` · the instruction-level form

<div class="math-display">
$$
\text{acc} := \text{acc} + \sum_{i=0}^{3} q_i\, q'_i
$$
</div>

What it tells you: one instruction folds four 8-bit products into a 32-bit accumulator (DP4A on NVIDIA, SDOT on ARM), which is why the portable path over int8 is not eight times slower but close to native. The widest ISA does not automatically win - Chapter 7 measures a case where it loses.

Where: [Ch 7](../07-simd-dispatch-in-anger/index.md) · L1 and L3.

### `f-macs` · multiply-adds against bytes moved

<div class="math-display">
$$
\text{MACs} = od \times id \times nt, \qquad \text{weight bytes} = od \times \frac{id}{32} \times 18, \qquad \text{intensity}(nt = 1) = \frac{32}{18} \approx 1.78
$$
</div>

What it tells you: the intensity of a decode matmul has no $od$ and no $id$ in it - only the block's bytes per 32 weights. Batching $nt$ tokens multiplies the arithmetic and leaves the weight traffic alone, which is the entire argument for batching and the reason amortization is a lever rather than a free win.

Where: [Ch 8](../08-gemv-gemm-and-the-thread-pool/index.md) · L1.

## 5. Vector ops and attention

### `f-head-dim` · the shapes everything else is expressed in

<div class="math-display">
$$
h_d = \frac{n_{\text{embd}}}{n_{\text{head}}}, \qquad \text{kv width} = \frac{n_{\text{kv-embd}}}{n_{\text{kv}}}
$$
</div>

What it tells you: four hyperparameters - hidden width, query heads, key/value heads, head dimension - and every tensor shape in the graph is one of them or a product. Chapter 19 builds them from the file's metadata; Chapter 10 uses them, and calls $h_d$ simply $d$.

Where: [Ch 19](../19-architectures-as-graph-construction/index.md) · L2; consumed in [Ch 10](../10-attention-and-kv-by-hand/index.md) · L1 and L3.

### `f-rmsnorm` · RMS normalisation

<div class="math-display">
$$
\operatorname{rms}(x) = \sqrt{\frac{1}{n}\sum_{i=0}^{n-1} x_i^2}, \qquad y_i = \frac{x_i}{\operatorname{rms}(x)}\, w_i
$$
</div>

What it tells you: no mean subtraction - the vector is rescaled, not re-centred, which is one pass saved and the whole difference from LayerNorm. The epsilon is not decoration: it keeps the square root away from zero for a vector that is almost all zeros.

Where: [Ch 9](../09-vector-ops-and-precision/index.md) · L1.

### `f-rope-theta` · rotation angle per position and pair

<div class="math-display">
$$
\theta_{d,p} = \frac{p}{\text{base}^{\,2d/h_d}}
$$
</div>

What it tells you: low subspaces rotate fast and carry local position; high subspaces rotate slowly and carry the long range. Long-context tricks are this equation with the frequencies scaled - which is why the table of frequencies can arrive as data in the model file.

Where: [Ch 9](../09-vector-ops-and-precision/index.md) · L2.

### `f-rope-pair` · the rotation itself

<div class="math-display">
$$
q'_{i_0} = q_{i_0}\cos\theta_{d,p} - q_{i_1}\sin\theta_{d,p}, \qquad q'_{i_1} = q_{i_0}\sin\theta_{d,p} + q_{i_1}\cos\theta_{d,p}
$$
</div>

What it tells you: it is a rotation, so the vector's length is preserved and the pair is what gets rotated - $(i_0, i_1) = (2d, 2d+1)$ in the interleaved style, $(d,\, d + h_d/2)$ in the half-split style. Both styles exist in the wild; picking the wrong one is a model that speaks a language fluently and answers nothing.

Where: [Ch 9](../09-vector-ops-and-precision/index.md) · L2.

### `f-softmax` · softmax, with the subtraction

<div class="math-display">
$$
m = \max_j x_j, \qquad y_i = \frac{\exp(x_i - m)}{\sum_j \exp(x_j - m)}
$$
</div>

What it tells you: the subtraction is mathematically a no-op and numerically mandatory - exponentials of raw logits in the tens overflow f32 to infinity. It is also the equation whose two statistics (max and sum) can be maintained incrementally, which is the whole of Chapter 25's online softmax.

Where: [Ch 9](../09-vector-ops-and-precision/index.md) · L3; the recurrence is `f-online-softmax` below.

### `f-silu` · SiLU

<div class="math-display">
$$
\operatorname{silu}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$
</div>

What it tells you: a gate with no parameter of its own - one exponential per element, which is why the fused activation kernel is worth measuring on SiLU and not on ReLU.

Where: [Ch 9](../09-vector-ops-and-precision/index.md) · L4; measured in [Ch 15](../15-ops-nodes-and-fusion/index.md) · L5.

### `f-swiglu` · the gated FFN

<div class="math-display">
$$
h = \operatorname{silu}(W_{\text{gate}}x) \odot (W_{\text{up}}x), \qquad y = W_{\text{down}}h
$$
</div>

What it tells you: three matmuls per FFN block, and the elementwise product is the only op between them - the shape that makes the fusion in Chapter 15 possible (and the orphan node that stays behind when it fires).

Where: [Ch 9](../09-vector-ops-and-precision/index.md) · L4.

### `f-attention` · one head, one position

<div class="math-display">
$$
q = W_q x, \quad k_j = W_k x_j, \quad v_j = W_v x_j, \qquad s_j = \frac{q \cdot k_j}{\sqrt{d}}, \qquad p = \operatorname{softmax}(s), \qquad o = \sum_j p_j\, v_j
$$
</div>

What it tells you: three matmuls and a softmax. The scale by $\sqrt{d}$ is not decoration - a dot of $d$ independent products has a standard deviation that grows with $\sqrt{d}$, and without the division the softmax saturates as the head widens.

Where: [Ch 10](../10-attention-and-kv-by-hand/index.md) · L1.

### `f-causal` · the mask

<div class="math-display">
$$
p_j = 0 \quad \text{for} \quad j > t
$$
</div>

What it tells you: implemented as $-\infty$ on the score before the softmax, and equal to zero only after it. A mask applied one position too late or too early survives every test that does not compare logits - the off-by-one Chapter 10 · L2 is about.

Where: [Ch 10](../10-attention-and-kv-by-hand/index.md) · L2.

### `f-gqa` · which key/value head a query head reads

<div class="math-display">
$$
k(h) = \frac{h}{n_{\text{head}}/n_{\text{kv}}}
$$
</div>

What it tells you: integer division, because the mapping is grouped - heads 0-6 read key head 0 and 7-13 read key head 1 at fourteen queries and two cache heads. The wrong version, `h % n_kv`, also compiles and runs and silently describes a different model.

Where: [Ch 10](../10-attention-and-kv-by-hand/index.md) · L3.

## 6. The cache

### `f-kv-bytes` · what a token costs the cache

<div class="math-display">
$$
\text{bytes per token} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv}} \cdot h_d \cdot \text{bytes per element}
$$
</div>

What it tells you: the two regions (K and V), the layer count, and - the term that matters - `n_kv` where the query count would otherwise be. Grouped-query attention divides this number by $n_{\text{head}}/n_{\text{kv}}$, which is why it is a serving decision rather than a format detail. The format term is the trap: f16 and f32 reserve the same bytes in this engine's allocator (a cell is a whole number of f32 words), and only the packed 8-bit format moves the number.

Where: [Ch 10](../10-attention-and-kv-by-hand/index.md) · L3 and L5, with the measured table there; formats in [Ch 18](../18-the-kv-cache-subsystem/index.md) · L4.

### `f-region` · region size under a context limit

<div class="math-display">
$$
\text{region bytes} = \text{positions} \times \text{bytes per token}
$$
</div>

What it tells you: the allocator asks for the whole window up front, so a doubling of context is a doubling of bytes - there is no lazy growth at the page level, and no reallocation mid-stream. That is what makes the cache's size a decision at admission time rather than a surprise under load.

Where: [Ch 18](../18-the-kv-cache-subsystem/index.md) · L1 and L3.

## 7. Scores to an id

Chapter 13 turns logits into one token through a fixed sequence of stages. Only the last stage is random; the rest are arithmetic on the score vector.

### `f-temperature` · temperature

<div class="math-display">
$$
p_i = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}
$$
</div>

What it tells you: $T < 1$ sharpens and $T > 1$ flattens, and the candidate *set* does not change - only the weights on it do. That is the distinction the chapter's stage table makes visible: top-k and top-p change which candidates survive, temperature changes what they are worth. (*textbook fact*; the chapter names the stage and measures its effect on the sampled id.)

Where: [Ch 13](../13-sampling-and-constrained-decoding/index.md) · L1 and L2.

### `f-topk` · top-k, a lid

<div class="math-display">
$$
p_i = 0 \quad \text{unless } z_i \text{ is among the } k \text{ largest}
$$
</div>

What it tells you: a count, so it binds on every step identically - forty candidates whether the model is certain or guessing. It is the stage that protects against a long tail and the stage that cannot protect against a flat distribution.

Where: [Ch 13](../13-sampling-and-constrained-decoding/index.md) · L1.

### `f-topp` · top-p, a cut

<div class="math-display">
$$
S = \text{the smallest set with} \sum_{i \in S} p_i \ge p_{\text{target}}, \qquad p_i = 0 \ \text{for} \ i \notin S
$$
</div>

What it tells you: the size of the surviving set is a property of the distribution, not of the configuration - twenty-one candidates on one step and one on a step where the model is certain. Two samplers configured with both knobs are saying "at most forty, and stop once you have covered 95 percent".

Where: [Ch 13](../13-sampling-and-constrained-decoding/index.md) · L1.

### `f-penalty` · the repetition penalty

<div class="math-display">
$$
z_i := \begin{cases} z_i / \rho & z_i > 0 \\ z_i \cdot \rho & z_i \le 0 \end{cases} \quad \text{for every token already in the prefix}
$$
</div>

What it tells you: it divides a positive logit and multiplies a negative one, so the effect is always "push this token down" without changing its sign - and it is the reason a penalty of exactly 1.0 must move zero logits, which is what the chapter's replay checks. (*textbook fact*; the chapter names the stage, orders it, and reports the count of logits it moved.)

Where: [Ch 13](../13-sampling-and-constrained-decoding/index.md) · L1 and L2.

### `f-grammar` · the grammar mask

<div class="math-display">
$$
z_i = -\infty \quad \text{when the grammar state forbids token } i
$$
</div>

What it tells you: a grammar is not a post-filter - it is one more mask over the vocabulary, applied before the draw, so an invalid token has zero probability rather than being caught afterwards. The cost is one pass over 151,936 candidates per step, which is why the mask has to be precomputed per grammar state.

Where: [Ch 13](../13-sampling-and-constrained-decoding/index.md) · L5.

## 8. The graph and the allocator

### `f-fusion-bytes` · what a fusion saves

<div class="math-display">
$$
\text{activation bytes} = \text{passes} \times n \times \text{bytes per element}
$$
</div>

What it tells you: two computing nodes (`Mul(Silu(x), y)`) become one executed node (the original `Silu` stays as an unexecuted orphan), so two of the five passes per element disappear - the chapter's bill is 40 percent of the row's bytes for the gated activation. What it is *worth* is a different question: the same rewrite is 1.07x on an exponential and 1.65x on a compare, because the first kernel was never waiting on memory. Bytes saved is not time saved.

Where: [Ch 15](../15-ops-nodes-and-fusion/index.md) · L3 and L5.

### `f-class-round` · the size-class ladder

<div class="math-display">
$$
c(n) = \begin{cases} 1\ \text{KiB} & n \le 1\ \text{KiB} \\ 2^{\lceil \log_2 n \rceil} & n \le 16\ \text{KiB} \\ \left\lceil n / 16\ \text{KiB} \right\rceil \cdot 16\ \text{KiB} & \text{above that} \end{cases}
$$
</div>

What it tells you: the allocator hands out classes, not bytes. Powers of two below the grain make the many small decode buffers cheap to share; multiples of the grain above it cap a prefill buffer's waste at one grain instead of up to a factor of two.

Where: [Ch 17](../17-allocation-liveness-and-offload/index.md) · L3.

### `f-arena-waste` · fragmentation, as a ratio

<div class="math-display">
$$
\text{allocated} = \sum_b c(n_b) \ge \sum_b n_b, \qquad \text{overhead} = \frac{\text{allocated}}{\sum_b n_b}
$$
</div>

What it tells you: the overhead is not an accident to be eliminated but a quantity to be reported - the chapter's run holds 3.00 MiB against 2.05 MiB of demand, and the number belongs in the gate's output, not in a reader's head.

Where: [Ch 17](../17-allocation-liveness-and-offload/index.md) · L3.

### `f-budget` · the offload budget

<div class="math-display">
$$
B = \begin{cases} B_{\text{explicit}} & \text{an override was set} \\ \frac{3}{4} F & F \ \text{was reported free} \\ \infty & \text{the query failed} \end{cases}
$$
</div>

What it tells you: three states, not two. A failed device query is not a zero-budget device: treating it as one turns a broken accounting call into a total outage of a machine that may be perfectly usable. An explicit override is a measurement the caller chose, so it wins without a note.

Where: [Ch 17](../17-allocation-liveness-and-offload/index.md) · L4.

### `f-plane` · the eight optional weight planes, and the one cap they share

<div class="math-display">
$$
\begin{aligned}
\text{cap} &= F_{\text{start}} - W_{\text{raw}} - \lfloor F_{\text{start}} / 4 \rfloor,\\
\text{size}(\text{plane}) &= \begin{cases} \text{od} \cdot \text{dpl}_{\text{row}} & q6_K\ \text{decode} \\ \text{od} \cdot \text{id} & q6_K\ W_{\text{exp}} \\ (\text{id}/32) \cdot \text{od} \cdot 8 & W_{\text{dsc}} \\ \text{od} \cdot \text{nb} \cdot 34 & q8_0\ \text{split or kmajor} \\ \text{od} \cdot \text{nb} \cdot 48 & q8_0\ \text{pad48} \end{cases}
\end{aligned}
$$
</div>

What it tells you: every plane's bytes are linear in the tensor's rows, and each is a stated fraction of the weight it is derived from - a `dsc` pair adds 8 bytes per 32 weights (a quarter of a byte each), the Q8_0 padded block adds 14 bytes per 34, and the `q6k_exp` expansion is one byte per weight - so the optional set is not a fixed overhead but something that grows with the file, and it has to be budgeted rather than assumed small. The budget is sized once per load from the free bytes at load start, minus the raw weights queued behind them, minus a quarter of that free memory; every plane is then admitted only while `used + need` stays inside the cap, so an early plane cannot make a later raw weight miss its room. The reserve denominator is free rather than total because a unified-memory device under page-cache pressure can show far less free than its total.

Where: [Ch 17](../17-allocation-liveness-and-offload/index.md) · L4 for the cap; the eight classes and their gates are tabulated in [Ch 24](../24-cuda-the-kernel-ladder/index.md) · L5.

## 9. Devices

### `f-launch` · the launch geometry

<div class="math-display">
$$
\text{blocks} = \left\lceil \frac{N}{\text{threads per block}} \right\rceil, \qquad \text{warps per block} = \frac{\text{threads per block}}{32}, \qquad \text{threads per block} \le 1024
$$
</div>

What it tells you: three numbers decide everything else about a launch, and the ceiling is a refusal rather than a clamp. Warps per block is the schedulable quantity: one warp per block leaves nothing to switch to when the warp stalls on memory.

Where: [Ch 22](../22-cuda-the-machine/index.md) · L2.

### `f-gbs` · bandwidth, as measured

<div class="math-display">
$$
\text{GB/s} = \frac{\text{bytes moved}}{\text{elapsed seconds} \times 10^{9}}
$$
</div>

What it tells you: every bandwidth number in the book is this division, and the interesting column is the ratio to the machine's streaming peak - a kernel at a fifth of the stream is telling you where it is stuck, which a wall-clock time alone cannot.

Where: [Ch 22](../22-cuda-the-machine/index.md) · L3 and L4.

### `f-mma` · a tensor-core fragment multiply

<div class="math-display">
$$
\text{one fragment MMA} = 16 \times 16 \times 16 = 4096\ \text{MACs}
$$
</div>

What it tells you: the unit of work on the f16 path is a 16x16x16 multiply-accumulate executed by a warp, with fragments distributed across its lanes - which is why the prefill kernel's layouts look nothing like the scalar reference, and why the 16x ceiling in the tiling measurement is a ceiling and not a promise.

Where: [Ch 24](../24-cuda-the-kernel-ladder/index.md) · L4.

### `f-online-softmax` · the incremental softmax

<div class="math-display">
$$
m' = \max(m,\ \max_j x_j), \qquad l' = e^{m - m'}\, l + \sum_j e^{x_j - m'}, \qquad o' = \frac{e^{m - m'}\, l\, o + \sum_j e^{x_j - m'}\, v_j}{l'}
$$
</div>

What it tells you: the two statistics of `f-softmax` can be carried from block to block, rescaling the running output by the factor the new maximum implies. That is what lets attention never materialise the score row - the equation behind every flash-style kernel in Chapter 25, and the reason the score matrix's size stops being the constraint.

Where: [Ch 25](../25-cuda-attention-kv-and-graphs/index.md) · L1.

### `f-in-flight` · bytes that must be in flight

<div class="math-display">
$$
\text{bytes in flight} \approx \text{bandwidth} \times \text{latency}
$$
</div>

What it tells you: why a GPU needs thousands of threads, as a number rather than an adjective. At the machine's 247 GB/s and a 500-800 cycle DRAM latency, sixty-odd kilobytes must be outstanding; one thread with one load has four bytes of it. Little's law applied to one memory path, and the reason occupancy is a first-class quantity rather than a style.

Where: [Part 5](../part5-devices/index.md) · L1; the two inputs are [Ch 22](../22-cuda-the-machine/index.md)'s measurements.

### `f-sectors` · what a request actually moves

<div class="math-display">
$$
\text{sectors touched} = \left|\{\text{distinct 32-byte spans the request falls in}\}\right|, \qquad \text{waste} = 32 \times \text{sectors touched} - \text{useful bytes}
$$
</div>

What it tells you: the difference between a coalesced request and a full one. Thirty-two lanes at stride 2 span 256 bytes and use 128, so eight sectors are paid for and half the traffic is thrown away - while every request remains coalesced. The word "coalesced" is a claim about requests; this equation is the claim about traffic.

Where: [Part 5](../part5-devices/index.md) · L4; the coalesced case this book's kernels all live in is [Ch 22](../22-cuda-the-machine/index.md) · L4.

## 10. Proving it

### `f-tolerance` · the comparison class

<div class="math-display">
$$
\text{pass}(a,b) =
\begin{cases}
a = b & \text{bitwise: same-shape gate} \\
|a - b| \le \tau_{\text{backend}} & \text{named cross-shape class} \\
\text{refused} & \text{no bar named}
\end{cases}
$$
</div>

What it tells you: a tolerance is a decision written down, not a default. The two bars are mutually exclusive: bitwise equality for same-shape gates, or one of the named cross-shape classes $\tau_{\text{backend}} = 1.0$ on CUDA, 0.1 on Metal, 0 on CPU; a comparison with neither bar named is refused, because "no bar configured" would otherwise read as a pass. Token ids never take the tolerance arm. (*textbook fact* for the case form; the chapter owns the named classes and the ledger of which comparison uses which.)

Where: [Ch 27](../27-correctness-the-identity-gate/index.md) · L3, with the comparison ledger under *Comparison classes*.

### `f-ab-median` · interleaved A/B and the noise floor

<div class="math-display">
$$
r_i = \frac{B_i}{A_i}, \qquad
\hat{r} = \operatorname{median}_{i=1..n}(r_i), \qquad
\text{floor} = \max_j A^{(0)}_j - \min_j A^{(0)}_j
$$
</div>

What it tells you: A and B alternate inside one measurement window, so the window's drift is shared by both members of every pair and cancels in the ratio. The noise floor is the spread of unchanged runs ($A^{(0)}$) in that same window, not a universal constant: it was ±7-12% under the old cold-start protocol and tightened to ±0.1-0.5 tok/s after the time-budgeted warmup. A delta below the floor is inconclusive.

Where: [Ch 28](../28-speed-you-can-defend/index.md) · L3 and L4.

### `f-speedup-interval` · a speedup quoted with its spread

<div class="math-display">
$$
\begin{aligned}
S &= \hat{r} = \operatorname{median}_i\left(B_i/A_i\right),\\
S_{\min} &= \min_i r_i,\quad S_{\max} = \max_i r_i,\\
\text{separated} &\iff \min_i B_i > \max_j A_j
\end{aligned}
$$
</div>

What it tells you: a speedup is a distribution, not a point - print every per-round ratio and quote the centre with its range, or the pre-registered bar the result was tested against. Record 77's headline form asks for distribution separation (the new build's minimum above the baseline's maximum), and a bar chosen after seeing the result is not a gate.

Where: [Ch 28](../28-speed-you-can-defend/index.md) · L4.

## 11. Serving and speculation

### `f-spec-yield` · expected committed tokens per verification round

<div class="math-display">
$$
E(d) = 1 + p_1 + p_1 p_2 + \dots + \prod_{j=1}^{d} p_j
$$
</div>

What it tells you: one token arrives as the bonus (or the first rejected row), so every round commits at least one. The per-depth acceptance probabilities are conditional: $p_j$ is the chance draft token $j$ survives given that tokens $1 \dots j-1$ were accepted, which is why acceptance collapses with depth on prose and stays flat on code. The adaptive controller estimates $p_j$ online with a smoothed beta mean.

Where: [Ch 29](../29-serving-and-speculation/index.md) · L5.

### `f-spec-breakeven` · when a round pays

<div class="math-display">
$$
\begin{aligned}
\text{cost}(d) &= V(d+1) + d\,t_{\text{draft}},\\
\text{speedup}(d) &= E(d)\,C_T(1) / \text{cost}(d),\\
\text{break-even}:&\ E(d)\,C_T(1) > \text{cost}(d)
\end{aligned}
$$
</div>

What it tells you: a verify forward at $nt = d+1$ ($V$) plus $d$ draft steps must cost less than the serial steps the round replaces ($E(d)$ times the decode step $C_T(1)$). The depth is an argmax over $d$, capped at $d = 7$ for the bitwise identity band; the same pair can pay on code at $d = 8$ and lose on prose when acceptance collapses.

Where: [Ch 29](../29-serving-and-speculation/index.md) · L5.

## By chapter

Every written chapter, and the one part page, with which equations it owns. A chapter with no entry is a chapter of mechanisms, not of formulas - which is a property of the chapter, not a gap in this page.

| Chapter | Equations |
|---|---|
| [Part 5 · The machine, before the API](../part5-devices/index.md) | `f-in-flight`, `f-sectors` |
| [1 · One Token at a Time](../01-one-token-at-a-time/index.md) | `f-loop`, `f-intensity`, `f-ridge`, `f-ceiling`, `f-bpw` |
| [2 · The File Is the Model](../02-the-file-is-the-model/index.md) | `f-file`, `f-blob-align`, `f-tensor-bytes` |
| [3 · Tensors, Strides, and Bytes](../03-tensors-strides-and-bytes/index.md) | `f-offset`, `f-row` |
| [4 · Quantized Blocks: The Base Formats](../04-quantized-blocks-the-base-formats/index.md) | `f-scale-overhead`, `f-q4-0`, `f-q4-1`, `f-q5`, `f-q8-act` |
| [5 · K-Quants and Byte Identity](../05-k-quants-and-byte-identity/index.md) | `f-q4k`, `f-q6k` |
| [6 · The Dot Product Is the Engine](../06-the-dot-product-contract/index.md) | `f-dot-quant` |
| [7 · SIMD Dispatch in Anger](../07-simd-dispatch-in-anger/index.md) | `f-dp4a` |
| [8 · GEMV, GEMM, and the Thread Pool](../08-gemv-gemm-and-the-thread-pool/index.md) | `f-macs` |
| [9 · Vector Ops and the Precision Ledger](../09-vector-ops-and-precision/index.md) | `f-rmsnorm`, `f-rope-theta`, `f-rope-pair`, `f-softmax`, `f-silu`, `f-swiglu` |
| [10 · Attention and the KV Cache by Hand](../10-attention-and-kv-by-hand/index.md) | `f-attention`, `f-causal`, `f-gqa`, `f-kv-bytes` |
| [11 · The Tokenizer](../11-the-tokenizer/index.md) | none - a merge loop is an algorithm, not a formula |
| [12 · Chat Templates](../12-chat-templates/index.md) | none - a template is a program |
| [13 · Sampling and Constrained Decoding](../13-sampling-and-constrained-decoding/index.md) | `f-temperature`, `f-topk`, `f-topp`, `f-penalty`, `f-grammar` |
| [14 · From Imperative Loop to Declarative Graph](../14-the-declarative-graph/index.md) | none |
| [15 · Ops, Nodes, and Fusion](../15-ops-nodes-and-fusion/index.md) | `f-fusion-bytes` |
| [16 · Backend Assignment and the Registry](../16-backend-assignment-and-registry/index.md) | none |
| [17 · Allocation: Liveness, Arena, and Offload](../17-allocation-liveness-and-offload/index.md) | `f-class-round`, `f-arena-waste`, `f-budget`, `f-plane` |
| [18 · The KV Cache Subsystem](../18-the-kv-cache-subsystem/index.md) | `f-region` |
| [19 · Architectures as Graph Construction](../19-architectures-as-graph-construction/index.md) | `f-head-dim` |
| [20 · The Engine Loop](../20-the-engine-loop/index.md) | none |
| [21 · Metal: The First Backend](../21-metal-the-first-backend/index.md) | none |
| [22 · CUDA I: What Kind of Machine a GPU Is](../22-cuda-the-machine/index.md) | `f-launch`, `f-gbs` |
| [23 · CUDA II: The Rust-CUDA Seam](../23-cuda-the-rust-seam/index.md) | none |
| [24 · CUDA III: The Kernel Ladder](../24-cuda-the-kernel-ladder/index.md) | `f-mma` |
| [25 · CUDA IV: Attention, KV, and CUDA Graphs on Device](../25-cuda-attention-kv-and-graphs/index.md) | `f-online-softmax` |
| [26 · CUDA V: The Optimization Campaign](../26-the-optimization-campaign/index.md) | none |
| [27 · Correctness: The Identity Gate](../27-correctness-the-identity-gate/index.md) | `f-tolerance` |
| [28 · Speed You Can Defend](../28-speed-you-can-defend/index.md) | `f-ab-median`, `f-speedup-interval` |
| [29 · Serving, and the Speculation Trade](../29-serving-and-speculation/index.md) | `f-spec-yield`, `f-spec-breakeven` |

## Reading

- [roofline] Williams, Waterman and Patterson, *Roofline: an insightful visual performance model* - CACM 52(4), 2009. The model behind `f-ridge`.
- [ggml-quant] GGML quantization formats - the block layouts and bit arithmetic in section 3, read against the reference implementation rather than recalled.
- [online-softmax] Milakov and Gimelshein, *Online normalizer calculation for softmax* - arXiv:1805.02867. The recurrence in `f-online-softmax`.
- [fa2] Dao, *FlashAttention-2* - arXiv:2307.08691. Why the recurrence is what a device kernel is built around, in Chapter 25.
- [gqa] Ainslie et al., *GQA: training generalized multi-query transformer models* - arXiv:2305.13245. The cache division in `f-kv-bytes`.
- [pmpp] Hwu, Kirk and El Hajj, *Programming Massively Parallel Processors* - the launch geometry and bandwidth arithmetic in section 9.
- [conventions](conventions.md) - the rules a page carrying maths is checked against, including the wrapper this page uses.
