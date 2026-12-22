# Chapter 24 · CUDA III: The Kernel Ladder

> - **Compute tier**: ⚠️ needs an NVIDIA GPU; every kernel here is a re-implementation you can run on rented time
> - **Status**: written - seven kernels are compiled, checked against a host reference and timed on a GB10 by `scripts/ladder/ladder.cu`, including the q4_0 pair that carries a real model and the int8 MMA prefill rung; what is *not* here is attention (Chapter 25) or the campaign that chooses between these kernels under load (Chapter 26)
> - **Build step S24**: Four kernels in order: elementwise, dequantize-and-gather, a shared-tiled f16 GEMM plus the tensor-core fragment declarations the engine uses, and an integer matmul for prefill plus a matrix-vector path for decode.
> - **Rule of this book**: Attention kernels are Chapter 25. This chapter is the matmul family, and the ladder is cumulative: each rung is written only after the previous one passes the identity gate.

## First, the gist

The matmul ladder is the core of a GPU inference engine, and it is climbed in a fixed order. Elementwise and gather kernels teach the memory hierarchy on work where arithmetic does not hide anything. A tiled **GEMM** (general matrix multiply) then shows why shared memory exists: a tile of the weight matrix is loaded once and reused by many threads. The last rung is the one that matters for inference: the weights are quantized on disk, so the kernel dequantizes inside the multiply - integer arithmetic, tensor-core instructions, and one scale correction - with a matrix-matrix version for prefill and a matrix-vector version for decode.

Every rung here is measured **and checked**, because a fast wrong kernel is worse than a slow right one:

<!-- facts: ladder.ladder-kernels -->
| Rung | Shape | Time | GFLOP/s | Max abs diff | Tolerance | Passes |
|---|---|---|---|---|---|---|
| `eltwise_relu` | 32 Mi floats | 1,114 us | 0.0 | 0.0e+00 | 0e+00 | yes |
| `gather_embed` | 32 rows x 1024 | 4 us | 0.0 | 0.0e+00 | 0e+00 | yes |
| `gemm_naive` | 512 x 512 x 512 | 161 us | 1,666.0 | 0.0e+00 | 2e-03 | yes |
| `gemm_tiled` | 512 x 512 x 512 | 117 us | 2,291.3 | 0.0e+00 | 2e-03 | yes |
| `gemm_naive_2048` | 2,048 x 2,048 x 2,048 | 9,654 us | 1,779.6 | - | not checked | timing only |
| `gemm_tiled_2048` | 2,048 x 2,048 x 2,048 | 7,085 us | 2,424.9 | - | not checked | timing only |
| `gemv_q4_decode` | 4096 x 4096, M=1 | 252 us | 133.4 | 0.0e+00 | 5e-03 | yes |
| `gemm_q4_prefill16` | 4096 x 4096, M=16 | 1,688 us | 318.1 | 0.0e+00 | 5e-03 | yes |
| `gemm_q4_q8_mma_prefill16` | 4096 x 4096, M=16 (int8 mma) | 110 us | 4,896.7 | 0.0e+00 | 5e-03 | yes |

Every rung is compared with a host reference before it is timed, and the deviation is printed beside the speed. The deviations are exactly zero here, which is worth explaining rather than celebrating: the test data is small integer multiples, and both paths sum in the same order, so there is nothing for the two to disagree about. On real weights the same comparison lands in the 1e-5 range and the tolerance column is what decides - which is why it is a column and not a sentence.
<!-- /facts -->

Two of those columns are the chapter. **GFLOP/s** says how hard the kernel is working; **max abs diff** says whether its answer is the answer. A ladder climbed without the second column is a ladder of kernels that might all be consistently wrong.

<figure class="book-figure">{{#include ../figures/24-ladder.svg}}</figure>

*Figure 24.1 - the ladder as five rungs, with the reuse each one gains, the shape that selects it, and what each rung is actually bound by on the machine measured here.*

<figure class="book-figure">{{#include ../figures/24-tiling.svg}}</figure>

*Figure 24.2 - shared-memory tiling: one tile of the weight matrix loaded once and used by every thread in the block, and the reuse factor as arithmetic rather than as an adjective.*

## What you'll be able to do

- Implement a tiled GEMM and show the shared-memory reuse with counts, not adjectives.
- Write an integer matmul over quantized weights that passes the CPU identity gate, and a matrix-vector sibling for decode.
- Choose the right kernel for a shape (1 token, 5 tokens, 2000 tokens) from measured numbers.

## Lessons

- [ ] 1. Elementwise and gather: the kernels where memory hierarchy is the whole lesson
- [ ] 2. Dequantize inside the multiply: why an engine never materializes floats
- [ ] 3. Shared memory tiling: the tile arithmetic that decides reuse
- [ ] 4. Tensor cores: fragments, layouts, and the f16 path that prefill uses
- [ ] 5. The integer matmul: prefill with matrix-matrix, decode with matrix-vector, and the small-M problem

### Lesson 1 · Elementwise and gather

These two rungs exist because they cannot hide anything. An elementwise kernel reads N values, computes one thing, writes N values: there is no reuse, no tiling, nothing to overlap with, so its time is its byte count over the bandwidth and nothing else. That makes it the honest baseline for everything after it.

<!-- code: src/cuda/kernels/ops_elementwise.cu::silu_f32@e004e97 -->
```cpp
__global__ void silu_f32(float* y, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float v = y[tid];
    y[tid] = v / (1.0f + expf(-v));
}
```
<!-- /code -->

That `silu_f32` kernel is the engine's gated-activation kernel, not the rung this ladder instruments. The rung actually measured here is plain ReLU - `facts/ladder.json` calls it `eltwise_relu`, and `scripts/ladder/ladder.cu` runs `k_relu` - at **1,114 us** for 32 Mi floats, within 3 per cent of Chapter 22's 1,084 us for the same buffer. **The arithmetic vanished into the memory time.** That is the whole lesson of the rung, and it recurs at every level: on this machine, a kernel that streams data is a bandwidth measurement with some instructions attached, and the instructions only start to matter once you have removed the streaming.

A **gather** is the same shape with an indirection. The embedding lookup copies `n_rows` rows out of a table the size of the vocabulary:

| | `gather_embed`, 32 rows x 1024 |
|---|---|
| Bytes moved | 2 x 128 KiB - read 32 rows, write 32 rows |
| Measured | 4 us |
| Why it is worth its own rung | it is the only kernel in a decode step that *cannot* be prefetched, because the row to read is decided by the token |

That 4 us is why nobody optimises the embedding lookup, and why it is the first place to check when a model's first token is mysteriously slow: the cost is not the copy, it is the dependency.

### Lesson 2 · Dequantize inside the multiply

a quantized model's weights are bytes, and the temptation is to make them floats once, in a dequantisation pass, and then run an ordinary GEMM. Every serious engine refuses, and the reason is arithmetic rather than taste: a 4096 x 4096 weight matrix is 32 MiB as f16 (64 MiB as f32, which is what a materialised f32 copy is) and 9 MiB as q4_0, so materialising a float copy costs about seven times the memory traffic *before* the multiply starts (and still 3.6x if the copy is f16), and on a decode step the multiply is already the memory bottleneck.

The unpacking is where the art is. A q4_0 block holds 32 values in 16 bytes plus one f16 scale, so two values share a byte and the low nibble of one is the high nibble of the other. Doing that per value would be eight shifts and masks per four values; doing it four bytes at a time is one mask. This is the decode kernel's inner loop (`mmvq`, the matrix-vector family that returns in Lesson 5):

<!-- code: src/cuda/kernels/mmvq_multi.cu::q4_k_q8_mmvq_multi@e004e97 -->
```cpp
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(x8 + 4);
                int dot = 0, sx = 0;
                #pragma unroll
                for (int v = 0; v < 8; v++) {
                    const uint32_t w = qw[v];
                    const int n = lo ? (int)(w & 0x0F0F0F0F) : (int)((w >> 4) & 0x0F0F0F0F);
                    const int xa = (int)xw[v];
                    dot = __dp4a(n, xa, dot);
                    sx  = __dp4a(0x01010101, xa, sx);
```
<!-- /code -->

`0x0F0F0F0F` is the whole trick: a 32-bit word holds four *bytes*, each holding two nibbles, so one mask keeps the low nibble of every byte and `>> 4` keeps the high one - eight values unpacked per iteration, four of them per instruction. In this decode kernel the multiply is `__dp4a`, a dot product of four int8 pairs into an int32, which is exactly what four unpacked nibbles times four int8 activations needs.

The measured cost of doing it this way, on a real shape:

<!-- facts: ladder.ladder-kernels -->
| Rung | Shape | Time | GFLOP/s | Max abs diff | Tolerance | Passes |
|---|---|---|---|---|---|---|
| `eltwise_relu` | 32 Mi floats | 1,114 us | 0.0 | 0.0e+00 | 0e+00 | yes |
| `gather_embed` | 32 rows x 1024 | 4 us | 0.0 | 0.0e+00 | 0e+00 | yes |
| `gemm_naive` | 512 x 512 x 512 | 161 us | 1,666.0 | 0.0e+00 | 2e-03 | yes |
| `gemm_tiled` | 512 x 512 x 512 | 117 us | 2,291.3 | 0.0e+00 | 2e-03 | yes |
| `gemm_naive_2048` | 2,048 x 2,048 x 2,048 | 9,654 us | 1,779.6 | - | not checked | timing only |
| `gemm_tiled_2048` | 2,048 x 2,048 x 2,048 | 7,085 us | 2,424.9 | - | not checked | timing only |
| `gemv_q4_decode` | 4096 x 4096, M=1 | 252 us | 133.4 | 0.0e+00 | 5e-03 | yes |
| `gemm_q4_prefill16` | 4096 x 4096, M=16 | 1,688 us | 318.1 | 0.0e+00 | 5e-03 | yes |
| `gemm_q4_q8_mma_prefill16` | 4096 x 4096, M=16 (int8 mma) | 110 us | 4,896.7 | 0.0e+00 | 5e-03 | yes |

Every rung is compared with a host reference before it is timed, and the deviation is printed beside the speed. The deviations are exactly zero here, which is worth explaining rather than celebrating: the test data is small integer multiples, and both paths sum in the same order, so there is nothing for the two to disagree about. On real weights the same comparison lands in the 1e-5 range and the tolerance column is what decides - which is why it is a column and not a sentence.
<!-- /facts -->

252 us to read 9.5 MB is about **38 GB/s** - fifteen per cent of the machine's streaming rate, which Chapter 22 measured at 247 GB/s. The gap is not the unpacking arithmetic; it is the access pattern. One thread per row means the 32 lanes of a warp are reading 32 different rows, exactly the `gemv_row` shape Chapter 22 measured at 64 per cent of stream. A real `mmvq` kernel fixes that with a different assignment - several threads per row, or a warp per row with a strided walk - and this chapter's rung is deliberately the naive version so the number it produces is the size of the problem.

### Lesson 3 · Shared memory tiling

A GEMM's inner loop is `C[i][j] += A[i][k] * B[k][j]`. A naive kernel gives each thread one output element, so for a T x T block of outputs the same T rows of A and T columns of B are read T times each - from global memory. Shared memory exists to make that read once.

The tile arithmetic, which is the part to write down before the code: with a TILE x TILE block, each element loaded into shared memory feeds **TILE** multiply-accumulates, so the number of global loads drops by a factor of TILE and the ceiling on the speedup is TILE. For a 16 x 16 tile that ceiling is 16x. The measurement:

<!-- facts: ladder.ladder-tiling -->
| f16 GEMM, naive against 16 x 16 tiled | Time | GFLOP/s | Speedup |
|---|---|---|---|
| 512 cubed - operands about 1 MB, L2-resident | 161 -> **117 us** | 1,666 -> 2,291 | **1.37x** |
| 2,048 cubed - operands about 24 MB, past most of the cache | 9,654 -> **7,085 us** | 1,780 -> 2,425 | **1.36x** |

Both rows land near **1.36x**, against a ceiling of 16x, and the honest reading is that this instrument does not isolate what tiling is worth. Reason: all four kernels give each thread exactly one output element, so the arithmetic intensity is 1 - one multiply-accumulate per pair of loads - and at that intensity the shared-memory tile saves the same fraction whatever the problem size, because L2 was already absorbing the difference. A production GEMM (the engine's `mmq_nt_kernel`, and `gemm_wmma` before it) gives each thread a whole sub-tile of outputs held in registers, which is what turns a 16 x 16 shared tile into a reuse factor in the hundreds.
<!-- /facts -->

**Both rows land near 1.36x, against a ceiling of 16x** - and the honest reading is that *this instrument does not isolate what tiling is worth*. The reason is in the kernels, not the machine: all four give each thread exactly **one** output element, so the arithmetic intensity is one multiply-accumulate per pair of loads. At that intensity the shared tile saves the same fraction at any problem size, because the loads it saves were already being served by L2 - and the 2,048-cubed row proves it, since making the problem eight times larger left the speedup where it was.

What a production GEMM does differently is give each thread a *sub-tile* of outputs held in registers, so one load of a shared-memory value feeds eight or sixteen multiply-accumulates instead of one. That is what `mmq_nt_kernel`'s double-buffered arena below is for, and it is why a real kernel's reuse factor is in the hundreds while this chapter's is sixteen. The tile arithmetic is still the right thing to write down first - it just needs to be applied to a kernel that has been written to collect on it.

The engine's own tiling is bigger, and the comment says why:

<!-- code: src/cuda/kernels/mmq_int8.cu::mmq_nt_kernel@e004e97 -->
```cpp
    extern __shared__ int mmq_sh[];
    int* qa = mmq_sh;                                   // [2][KD][BI*WS]
    int* qb = qa + 2 * KD * (MMQ_BI * MMQ_WS);      // [2][KD][BJ*WS]
    int* ssa = qb + 2 * KD * (MMQ_BJ * MMQ_WS);     // [2][KD][BI]
    float* sda = reinterpret_cast<float*>(ssa + 2 * KD * MMQ_BI);
    float* sds = sda + 2 * KD * MMQ_BI;             // [2][KD][BJ]
    float* sds1 = sds + 2 * KD * MMQ_BI;            // q6_K: second 16-sub
    float* sdm = sds1 + 2 * KD * MMQ_BI;
```
<!-- /code -->

One `extern __shared__` arena, hand-partitioned into seven views over a double buffer of `KD` 32-k chunks - the
weight staging, the activation and its sums, and three scale views that carry the K-quant families' second
16-sub-block and dmin terms. `KD` is a template parameter rather than a constant: at the baseline the launcher
picks the staging depth per device (`mmq_config::pick_kd`, 4 or 8 chunks, with `MINFER_MMQ_KD` to force one) and
instantiates both, so one source covers 128-k and 256-k staging. The comment above records the measurement that
justified the layout: 32-k chunks per sync exposed the full global-load latency every chunk; eight chunks per
buffer amortise it eight times. That is the same argument as this lesson's, at a scale where the dividend is
real.

**Tiling is not free.** Each `__syncthreads()` is a rendezvous for the whole block, and the double buffer exists so the rendezvous overlaps the next load. A tiled kernel with a barrier in the wrong place can be *slower* than the naive one - which is why the rung is measured rather than asserted.

### Lesson 4 · Tensor cores

Everything so far uses ordinary CUDA cores: one multiply-accumulate per thread per instruction. A **tensor core** performs a small matrix multiply as one instruction - on this generation, a 16 x 16 x 16 f16 operation per warp per instruction - which is why the f16 path exists at all.

The cost is that the operands have to be in a **fragment**: an opaque, architecture-defined spread of a matrix across the 32 lanes of a warp. You do not index a fragment; you load it, use it in an `mma_sync`, and store it. The declarations are where that shape becomes visible:

<!-- code: src/cuda/kernels/gemm_wmma.cu::gemm_f16_nt_kernel_t@e004e97 -->
```cpp
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[4];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[2][ODC];
```
<!-- /code -->

Three facts in three lines. The template arguments are the *instruction shape* (16 x 16 x 16) and the layouts: A is stored row-major, B column-major - "NT" in the kernel's name - so the fragment loads match how the matrix is already laid out and the shared-memory staging does not have to transpose. And the accumulator is `float` while the inputs are `__half`: the instruction multiplies halves and accumulates in f32, which is why a tensor-core GEMM is more accurate than an f16 GEMM would be in principle.

The arrays are the second fact: `fa[4]`, `fb[2]`, `fc[2][ODC]` - the kernel keeps several fragments live per warp so that consecutive `mma_sync`s have their operands already loaded, and the register pressure that creates is what `__launch_bounds__` is trading against. **This is what a warp-level matrix instruction buys and demands**: one instruction for 4,096 multiply-accumulates (8,192 FLOPs), in exchange for giving up control over where the operands live.

One rung down, the measured `gemm_tiled` result was **2,291 GFLOP/s** on a 512-cubed problem, from a scalar shared-tiled f16 kernel that spends most of its time loading. A properly blocked tensor-core GEMM on this part reaches an order of magnitude more, because at 512 cubed there is not enough work to hide anything - the same lesson as Lesson 3, one rung up. This chapter quotes the engine's fragment declarations but its instrument does not time an f16 tensor-core GEMM; the tensor-core rung it does measure is the int8 MMA in Lesson 5 (4,896.7 GFLOP/s).

### Lesson 5 · The integer matmul, and the small-M problem

At this point the ladder has all its pieces, and the last rung is the one an engine actually runs: integer weights, integer activations, and the shape deciding which kernel to launch. The two shapes are two different instructions as well: decode is a `__dp4a` loop over four int8 pairs, prefill is an int8 tensor-core MMA with an f32 rescale per block.

The decode sibling is the `__dp4a` loop you met in Lesson 2, with two accumulators per output - one dot product and one activation sum:

<!-- code: src/cuda/kernels/mmvq_multi.cu::q4_k_q8_mmvq_v2_multi@e004e97 -->
```cpp
                #pragma unroll
                for (int v = 0; v < 8; v++) {
                    const uint32_t wv = ws[v];
                    const int xa_v = (int)xa[v], xb_v = (int)xb[v];
                    dota = __dp4a((int)(wv & 0x0F0F0F0F), xa_v, dota);
                    sxa  = __dp4a(0x01010101, xa_v, sxa);
                    dotb = __dp4a((int)((wv >> 4) & 0x0F0F0F0F), xb_v, dotb);
                    sxb  = __dp4a(0x01010101, xb_v, sxb);
                }
```
<!-- /code -->

Four accumulators - two dots and two sums - because a quantized dot product needs the sum of the activations as well as the dot: the weight's per-block scale cannot be applied until the block is done, and the activation's own scale is folded in through the sum. `sxa`/`sxb` are that sum, computed with `__dp4a` against a vector of ones because it is one instruction rather than a widening loop.

Then the shape. The same packed weights, at one token and at sixteen:

<!-- facts: ladder.ladder-shapes -->
| q4_0 4096 x 4096 weights | Time | Per token | Weights read |
|---|---|---|---|
| decode, M = 1 | 252 us | **252 us** | 9.5 MB |
| prefill, M = 16 | 1,688 us | **105 us** | 9.7 MB |
| per-token ratio | | **0.42x** | |

Sixteen tokens at once cost **0.42x of one token per token**, so the batch paid: the same weight bytes were unpacked once and used sixteen times. That is the whole economy of a prefill kernel, and it is a *loop-order* property, not a hardware one - unpack the q4_0 block outside the activation loop and the cost is amortised; unpack it inside and batching looks pointless. The first version of this instrument had the loops the wrong way round and reported 0.97x: the wrong number is easy to produce, and the right one requires knowing which loop the unpacking belongs outside of.
<!-- /facts -->

**And the engine's two families amortise different things**, which is what makes them two families rather than one with a flag: `mmvq` amortises the weight *fetch* across a warp, `mmq` amortises the *unpack* across a block of activations. Batching pays to exactly the extent that the expensive per-weight work - fetch, unpack, scale - sits outside the activation loop.

The first version of this instrument had the loops the other way round and produced **0.97x**, which reads as "batching does not help" and is the kind of wrong answer a measurement hands you when the kernel looks innocent. It is worth keeping for that reason: a kernel with transposed loops still returns the right answer, still passes the identity gate, and still produces a number worth acting on - in the wrong direction.

**The prefill family is not a bigger `__dp4a` loop; it is int8 tensor-core MMA.** The inner instruction of the engine's prefill GEMM at the pinned baseline is one PTX `mma`:

<!-- code: src/cuda/kernels/common.cuh::mmq_mma_k32@e004e97 -->
```cpp
static __device__ __forceinline__ void mmq_mma_k32(int* d, const int* a, const int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
```
<!-- /code -->

That name is the whole numeric contract: `m16n8k32` is a 16-token by 8-row output tile from a 32-element inner dimension, and `s8.s8.s32` multiplies int8 pairs into int32 accumulators. The kernel wraps the instruction in two levels of tiling - 64 tokens by 64 rows per block, two fragments each way per 32-k chunk - and hands two A fragments and two B fragments to it:

<!-- code: src/cuda/kernels/mmq_int8.cu::mmq_nt_kernel@e004e97 -->
```cpp
            #pragma unroll
            for (int nh = 0; nh < 2; nh++)
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    if constexpr (KSPLIT == 1) {
                        mmq_mma_k32(clow[nh][h], a[h], b[nh]);
                    } else {
                        mmq_mma_k16(clow[nh][h], a[h], b[nh][0]);
                        mmq_mma_k16(chigh[nh][h], a[h] + 2, b[nh][1]);
                    }
                }
// ...
            const float da_q[4] = {
                sdat[i0w +  lane / 4], sdat[i0w + 8 + lane / 4],
                sdat[i0w + 16 + lane / 4], sdat[i0w + 24 + lane / 4],
            };
            const float sa_q[4] = {
                (float)ssat[i0w +  lane / 4], (float)ssat[i0w + 8 + lane / 4],
                (float)ssat[i0w + 16 + lane / 4], (float)ssat[i0w + 24 + lane / 4],
            };
            float dsv[2][8], dsv1[2][8], dmv[2][8];
            #pragma unroll
            for (int nh = 0; nh < 2; nh++)
                #pragma unroll
                for (int jj = 0; jj < 8; jj++) {
                    dsv[nh][jj] = sdst[j0w + nh * 8 + jj];
                    dsv1[nh][jj] = sds1t[j0w + nh * 8 + jj];
                    dmv[nh][jj] = sdmt[j0w + nh * 8 + jj];
                }
// ...
                        const float da = da_q[h * 2 + (l >> 1)];
                        const float sa = sa_q[h * 2 + (l >> 1)];
                        const int jj = (lane & 3) * 2 + (l & 1);
                        const int idx = nh * 8 + h * 4 + l;
                        if constexpr (KSPLIT == 1) {
                            sum[idx] += da * dsv[nh][jj] * (float)clow[nh][h][l];
                            if (HAS_OFF) sum[idx] += da * dmv[nh][jj] * sa;
                        } else {
                            sum[idx] += da * dsv[nh][jj] * (float)clow[nh][h][l];
                            sum[idx] += da * dsv1[nh][jj] * (float)chigh[nh][h][l];
                        }
```
<!-- /code -->

The elisions skip a comment line between the MMA loop and the rescale, and the three enclosing loop headers before the final block (`for (int nh = 0; nh < 2; nh++)`, `for (int h = 0; h < 2; h++)` and `for (int l = 0; l < 4; l++)` at the rescale level); every quoted line is in the source in this order. Read the last block as the accounting of one quantized block: `clow` is the int32 sum of 32 products, `da` is the activation block's scale, `dsv` is the weight block's scale, and the rescale happens in f32. Inside the block the sum is exact and associative - integer addition is - so the only rounding is in the f32 scale product and in accumulating `sum[...]` across k-blocks. `HAS_OFF` is the rank-1 correction for the min-carrying formats: a K-quant's nibbles stay unsigned, so the weight is $d s \cdot q - d_{\min} m$, and the constant offset times the activation block sum (`sa`) restores the value. That is what "int8 GEMM" means here: exact integer sums per block, f32 block scales, weights still read in their on-disk format (no f16 dequantisation pass), activations quantised to q8_0 once per launch. It is also where the tolerance class comes from - integer sums per block are exact, but the f32 rescale is not the CPU q8_0 dot path's association. `q6_K` is the same kernel with `KSPLIT = 2`: two `m16n8k16` calls with separate int accumulators, because its scales live on 16-element sub-blocks.

The same weights and shape, measured in this chapter's instrument once through the scalar unpack-and-dot loop and once through this instruction:

<!-- facts: ladder.ladder-mma -->
| Prefill at 4096 x 4096, M = 16 | Time | GFLOP/s | Max abs diff | Tolerance | Passes |
|---|---|---|---|---|---|
| scalar unpack-and-dot (rung 5) | 1,688 us | 318.1 | 0.0e+00 | 5e-03 | yes |
| int8 MMA `m16n8k32` + f32 rescale | 110 us | 4,896.7 | 0.0e+00 | 5e-03 | yes |

The two rows read the same q4_0 weight bytes at the same shape; the second quantises the activations to q8_0 blocks and sends the product through `mma.m16n8k32`, then rescales the int32 accumulator in f32 per 32-k block. The MMA row is **15.4x faster** than this chapter's scalar loop - not a comparison with the engine's kernel, which tiles and stages this shape further.

Both deviations are zero against a host reference built from the same bytes: the int32 sum inside a block is exact, and the f32 block rescale reproduces the host's order, which is why the comparison class beside it is a named tolerance rather than a byte claim.
<!-- /facts -->

**The launch is a gate on the shape and the dtype.** The engine's prefill decision is not "bigger than a warp" but a short predicate over `nt`, the inner dimension, the tensor type and the device's capability:

<!-- code: src/cuda/methods/dispatch.rs::matmul_f32_ptr_layout@e004e97 -->
```rust
        let small_m_gemm = crate::config::get().small_m_gemm && nt >= 2;
        if (nt >= 9 || small_m_gemm)
            && id % 32 == 0
            && !Self::no_prefill_gemm()
            && matches!(
                ttype,
                TensorType::Q4_0
// ...
                    | TensorType::Q6_K
            )
        {
            if self.mmq_active() {
// ...
                return self.prefill_mmq(wptr, ttype, x, out, od, id, nt, padded_q6k, ksplit_req);
            }
            return self.prefill_gemm_f16(wptr, ttype, x, out, od, id, nt, padded_q6k);
        }
```
<!-- /code -->

and the gate inside it is `mmq_active()`:

<!-- code: src/cuda/methods/policy.rs::mmq_active@e004e97 -->
```rust
    pub fn mmq_active(&self) -> bool {
        self.tier_mmq && Self::mmq_enabled()
    }
```
<!-- /code -->

Two elisions in the dispatch excerpt: the middle six of the eight quantized tensor types the predicate accepts (Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K - the two kept lines bound the list), and the auto-ksplit request line inside the `mmq_active()` branch (it derives a split factor from `nt`; `prefill_mmq` takes it as the last argument). So the engine starts the int8 MMA at **9 tokens** (`MINFER_SMALL_M_GEMM` can lower that to 2 as an experiment, not the default), only when `id % 32 == 0` suits the 32-element inner dimension, and only when `mmq_active()` is true - which needs the resolved tier's MMQ flag, present on sm_80 and newer because that is where the int8 `mma` exists. An unset `MINFER_MMQ` is the int8 path by default (the r60 promotion); `MINFER_MMQ=0` is what selects `prefill_gemm_f16`, the f16 `wmma` GEMM of Lesson 4. So the f16 tensor-core GEMM is the **escape hatch**, not the next rung up. The gate's small end is the same geometric fact from the other side: the instruction's M tile is 16 tokens, so a one-token decode cannot use it - which is why decode stays on the MMVQ family.

Which gives the threshold the chapter asks for - the engine's table at the pinned baseline, not this chapter's instrument:

| Shape | Kernel the engine runs | Why |
|---|---|---|
| 1 token, 1 request | `mmvq` (matrix-vector) | bandwidth-bound: read each weight once, use it once |
| 2-8 tokens, one request | multi-token `mmvq` | the batch is below the MMA's 16-token M tile; the engine's gate is `nt >= 9`, and the instrument's M = 1 / M = 16 pair measures the unpack economy on its own loop, not this threshold |
| 9 or more tokens (prefill) | `mmq` - int8 tensor-core MMA (`m16n8k32`, s8 x s8 -> s32) with a per-32-k-block f32 rescale; activation quantised to q8_0 once per GEMM, weights from the 48-byte padded plane when it is admitted and raw bytes otherwise | enough reuse per load to hide the raw-byte staging behind the int8 MMA pipe, and M = 16 is the tile's floor |
| the escape hatch, not the scale path | `prefill_gemm_f16` (the f16 `wmma` GEMM of Lesson 4) | selected by `MINFER_MMQ=0` or by the gate above failing - never by "large enough" alone |

**One kernel, three weight faces.** The `m16n8k32` body above is the same instruction at every rung of this lesson,
but what it reads underneath has three forms at the baseline, and the shape of a number changes with them: the
**raw** GGUF block (34 bytes for Q8_0, 144 for Q4_K) read in place; the **48-byte padded Q8_0 plane** (`q80_pad48`,
#955) - the 34-byte block zero-padded to three 16-byte granules in a chunk-major layout, so the payload, the
block start and a row stride are all 16-byte aligned and `cp.async`/`ldmatrix` are legal, which the plain 34-byte
stride is not for half the rows; and **36-byte activation blocks** for the same GEMM (#977), the q8_0 activation
without its unused sum term, quantised once per GEMM and since #1002 produced inside the RMSNorm/SwiGLU kernel
rather than by a separate pass. The padded plane is a pure permutation of the raw one (its packing has a bijection
test), it is default-on for the Q8_0 arm at the baseline, and every face keeps a raw fallback - which is why three
layouts can live under one instruction without changing a token id. The nearby K-quant planes are governed by a
narrower rule: a Q5_K `W_dsc` plane is admitted only for a MatMul consumer and stays opt-in (ADR-0085), and the
q4_K `W_dsc` plane is admitted for q4_K and only q4_K, by two gates that both have to hold - the type, because a
q4_0 payload has q4_K's exact bytes-per-element ratio and only the type gate refuses it, and the payload length,
which must be *equal* to `od * (id / 256) * 144` rather than merely long enough, so a future shorter payload is
refused instead of read past the tensor (ADR-0035). Each optional plane is admitted by the free-memory rule of
Chapter 17.

Those three faces are the Q8_0 arm's story, and the K-quant arms carry their own derived faces. The complete set at
the baseline is **eight classes**, and the exhaustive list is the eight `plane_budget_ok` tags in
`src/cuda/methods/weights.rs`. Every one of them is a cache or a pre-expansion copy, never a requirement: the raw
bytes serve any consumer when a plane is absent. Read `id` as the GGUF `ne[0]` (input width), `od` as the `ne[1]`
(output rows), `nb = id / 32`, `nbe = ceil(id / 256)` and `dpl_row = (nbe * 210 + 15) & ~15`; sizes are in bytes.

| Plane | Layout and purpose | Size | Consumer | Default and gate |
|---|---|---|---|---|
| `q6k_dpl` | Q6_K decode dense split plane: the row's `ql`, `qh`, `sc` and `d` fields packed per row and 16-byte aligned, which removes the 14 dead pad bytes of the 224-byte row | `od * dpl_row` | q6_K decode MMVQ | on; `MINFER_Q6K_DPL=0` off; `id % 256 == 0` |
| `q6k_exp` | Q6_K prefill pre-expanded centred int8 `W_exp`, one byte per element, so B staging becomes a plain `cp.async` copy | `od * id` | q6_K prefill NB-BT staging | on; `MINFER_MMQ_Q6K_NB=0` or `MINFER_MMQ_Q6K_EXP=0` off; `id % 256 == 0` |
| `q6k_dsc` | Q6_K prefill `d` and `sc` pair plane: two f32 per 32 weights | `(id / 32) * od * 8` | q6_K prefill NB-BT staging | on; rides the `q6k_exp` gate; `id % 256 == 0`, `od % 2 == 0` |
| `q4k_dsc` | q4_K prefill `d` and `sc` pair plane: two f32 per 32 weights | `(id / 32) * od * 8` | q4_K prefill raw-NB BT | on; `MINFER_MMQ_Q4K_DSC=0` off; `od % 2 == 0` and the two gates of ADR-0035 |
| `q5k_dsc` | Q5_K prefill `d` and `sc` pair plane: two f32 per 32 weights | `(id / 32) * od * 8` | Q5_K prefill raw-NB, DSC arm, MatMul weights only | **off** - opt-in `MINFER_MMQ_Q5K_DSC=1`; `id % 256 == 0`, `od % 2 == 0`; ADR-0085 |
| `q80_p32` | Q8_0 decode split pair: 32-byte payload plus 2-byte scale per 34-byte block, in two buffers | `od * nb * 34` | q8_0 decode MMVQ | on for `id >= 2048`; `MINFER_NO_Q80_P32=1` off; `id % 32 == 0` |
| `q80_kmajor` | The same 34-byte blocks permuted chunk-major, so B staging is chunk-contiguous | `od * nb * 34` | q8_0 prefill B staging, when `q80_pad48` is absent | effectively off: pad48 wins; registers only with `MINFER_MMQ_Q80_PAD48=0` |
| `q80_pad48` | The 34-byte block zero-padded to 48 and chunk-major, so payload, block start and row stride all sit on 16 bytes | `od * nb * 48` | q8_0 panel prefill | on; `MINFER_MMQ_Q80_PAD48=0` off, which falls back to `q80_kmajor` when allowed and to raw otherwise |


<figure class="book-figure">{{#include ../figures/24-planes.svg}}</figure>

*Figure 24.3 - the eight optional weight planes are one weight row repacked eight ways: q6_K's dense split row, its one-byte-per-weight expansion and its f32 pair; the pair plane q4_K and q5_K share under two different admission rules; and q8_0's split, permuted and padded blocks, with pad48 and kmajor as alternatives rather than additions. Every byte count in it is a layout definition at the pinned baseline, and two of the eight are off by default.*

Read the last column rather than the class names. Two of the eight are off by default and for different reasons:
`q5k_dsc` is opt-in because its gain did not clear the bar across consumers (ADR-0085), while `q80_kmajor` is off
only because `q80_pad48` does the same job better - the two are alternatives, and pad48 being switched off is what
lets kmajor register, with the raw bytes at the end of that chain. `q80_p32` is registered independently of that
choice, `q6k_dsc` rides the `q6k_exp` gate rather than owning one, and every Q8_0 plane needs `id % 32 == 0` for
the same 32-element inner dimension as the MMA above. What all eight share is the accounting: each is charged
against one per-load cap rather than checked one at a time (Chapter 17), and each is a ledger entry freed with the
weight it was derived from. The size arithmetic behind the third column is `f-plane` in [the formula
index](../appendix/formulas.md).

The thresholds are not universal - they are properties of the machine, the dtype and the kernel, which is why compiling and timing your own ladder is the only way to get yours, and why the one above is the engine's to state, not this instrument's.

Two places take this kernel further without duplicating it here: `docs/cuda_optimization_steps/08-r1-int8-mmq-prefill-gemm.md` (why the in-block integer sum is exact, why M = 16 makes the two families geometric rather than a policy choice, the int8 throughput gear) and `docs/LLAMA-CPP-MMQ-ANALYSIS.md` section 6 (the loop, the per-32-k rescale and the min-offset term).

## The ladder

Filled in, with the shape and the bound for each rung:

| Kernel | Shape | Bound by | Measured | Passes the identity gate? |
|---|---|---|---|---|
| elementwise | 32 Mi floats | bandwidth | 1,114 us | yes (exact) |
| gather / embedding | 32 x 1024 | dependency, not bandwidth | 4 us | yes (exact) |
| tiled f16 GEMM | 512 cubed | latency hiding (L2-resident) | 117 us, 2,291 GFLOP/s | yes (0 deviation) |
| int8 matmul (prefill, scalar loop) | 4096 x 4096, M=16 | unpacking, amortised across 16 rows | 1,688 us | yes |
| int8 MMA (prefill, `m16n8k32` + rescale) | 4096 x 4096, M=16 | integer MMA pipe, per-block f32 rescale | 110 us, 4,897 GFLOP/s | yes (0 deviation) |
| matrix-vector (decode) | 4096 x 4096, M=1 | strided reads, 38 GB/s | 252 us | yes |

## Project

**Build step S24 · climb one rung at a time.** Each kernel is written against the previous rung's output, and the CPU path is the oracle for all of them. Skipping a rung does not save time; it moves the debugging into a larger kernel.

Record the shape, the tile size and the throughput for every kernel. A number without a shape is not a measurement.

## Deliverable

- Four kernels, each with a shape-annotated measurement and an identity test
- A table naming the kernel your engine chooses per shape, and the threshold where it switches
- One kernel's profiler reading, quoted, with the bottleneck it names

## How you know you passed

- Every kernel matches the CPU oracle at the tolerance your precision ledger allows.
- The tile arithmetic predicts the observed speedup within a factor you can explain.
- The dispatch threshold is measured, not copied from another engine's documentation.

<!-- facts: ladder.provenance -->
*`scripts/ladder/ladder.cu`; compiles seven kernels - elementwise, gather, naive f16 GEMM, tiled f16 GEMM, q4_0 GEMV at M=1, the same q4_0 weights at M=16, and the same weights and shape through the int8 tensor-core MMA with q8_0 activations - and checks each against a host reference from the same bytes before timing it; 20 runs; per-kernel milliseconds, GFLOP/s, the maximum absolute deviation from the reference and the tolerance it is compared against, plus the tile arithmetic, the per-token cost at both shapes and the scalar-loop versus int8-MMA comparison at M=16. Command: see [the provenance index](../appendix/provenance.md#ladder). Raw numbers: `facts/ladder.json`.*
<!-- /facts -->

## Reading

- code: `src/cuda/kernels/ops_elementwise.cu`, `gemm_wmma.cu`, `mmq_int8.cu`, `mmq_raw.cu`, `mmq_bt_q6k.cu`, `mmvq_q6k.cu`, `mmvq_multi.cu`, `src/cuda/kernels/common.cuh`, `src/cuda/methods/dispatch.rs`, `src/cuda/methods/policy.rs`, `src/cuda/methods/weights.rs::plane_budget_ok` at the book's [pinned baseline](../appendix/baseline.md)
- docs: `docs/cuda_tutorial/03-kernels-elementwise.md`, `04-kernels-matmul.md` (the audit of these two chapters is in [the CUDA docs audit](../appendix/cuda-docs-audit.md))
- docs: `docs/cuda_optimization_steps/08-r1-int8-mmq-prefill-gemm.md` for the int8 MMA mechanism and the M = 16 floor
- docs: `docs/MEMORY-POLICY-DESIGN.md` section 1.1 for the eight optional weight planes (the catalog this chapter tabulates), `docs/CUDA-BACKEND-DESIGN.md` for the registration and the ledger
- docs: `docs/LLAMA-CPP-MMQ-ANALYSIS.md` for the reference implementation's design (section 6 for the MMQ loop and rescale), `docs/CUDA-TECH-PRIMER.md` for terms
- [pmpp] Kirk and Hwu, *Programming Massively Parallel Processors* (4th edition, 2022) - no arXiv ID (book), chapters on tiling and on tensor cores

## Backfill

- [x] Question 1: Where does the time go? (compute-bound or bandwidth-bound, and how do I tell?) - every rung in this chapter is labelled with its bound, and Lesson 5 shows the two shapes of the same kernel landing on different sides of the line.
- [x] Question 2: Why are the weights bytes instead of floats? (what quantization buys and costs) - Lesson 2: 9 MB instead of 64 MB, materialised never, unpacked with one mask per four values and multiplied with `__dp4a` on the decode path; Lesson 5: the same bytes read raw by the int8 `mma` on the prefill path.
- [x] Question 3: Where does the boundary between the engine and the device live? (graph, backend seam, dispatch) - Lesson 5's dispatch table: the graph emits one matmul and the backend picks the kernel from the shape and dtype through `src/cuda/methods/dispatch.rs::matmul_f32_ptr_layout`, which is Chapter 16's `supports_op` earning its keep.
- [x] Question 4: How do I know it is correct, and how do I know it is faster? (identity gate, measurement) - the deviation and tolerance columns beside every timing, and the two shapes that showed a loop order is worth 2.4x while a tile is worth 1.36x in a kernel written to collect on neither.
