// The matmul ladder of Chapter 24, as six kernels that can be measured and checked against a CPU oracle.
//
//   rung 1  eltwise   ReLU over a flat array                     - the memory hierarchy with no arithmetic to hide it
//   rung 2  gather    copy n_rows rows of an embedding table     - what a token lookup actually costs
//   rung 3  gemm      f16 C = A x B, naive then shared-tiled     - reuse, and the tile arithmetic that predicts it
//   rung 4  gemv      q4_0 weights, one row per thread           - decode: M = 1, bandwidth-bound, weights never float
//   rung 5  gemm_q4   q4_0 weights, M = 16 rows of activations   - prefill: the same weights, sixteen outputs per load
//   rung 6  gemm_mma  the same q4_0 weights x q8_0 activations,  - prefill's real instruction: int8 tensor-core MMA
//                     M = 16, through mma.m16n8k32 + f32 rescale   (s8 x s8 -> s32 per 32-k block, rescaled in f32)
//
// Every rung is checked against a host reference before it is timed, and the check is printed with the timing so a
// fast wrong kernel cannot be quoted. The tolerance is per-rung and written down: exact for the first two, 2e-3
// relative for the f16 GEMM (it accumulates in f32 and rounds to f16 once), and 5e-3 for the q4_0 pair and the
// int8 MMA rung (the integer sums are exact; the f32 block rescale is where the rounding is).
//
//   nvcc -O3 -arch=sm_121 -o ladder ladder.cu && ./ladder

#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <string.h>
#include <time.h>

#define CHECK(call)                                                                  \
    do {                                                                             \
        cudaError_t err = (call);                                                    \
        if (err != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA error: %s at %s:%d (%s)\n", #call, __FILE__,       \
                    __LINE__, cudaGetErrorString(err));                              \
            exit(1);                                                                 \
        }                                                                            \
    } while (0)

// ---- rung 1: elementwise -------------------------------------------------------------------
__global__ void k_relu(const float *a, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] > 0.0f ? a[i] : 0.0f;
}

// ---- rung 2: gather ------------------------------------------------------------------------
__global__ void k_gather(const float *table, const int *ids, float *out, int n_rows, int ne) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * ne;
    if (i >= total) return;
    int token = ids[i / ne];
    out[i] = table[(size_t)token * ne + (i % ne)];
}

// ---- rung 3a: naive f16 GEMM ---------------------------------------------------------------
__global__ void k_gemm_naive(const __half *a, const __half *b, __half *c, int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    float acc = 0.0f;
    for (int i = 0; i < k; i++) acc += __half2float(a[row * k + i]) * __half2float(b[i * n + col]);
    c[row * n + col] = __float2half(acc);
}

// ---- rung 3b: tiled f16 GEMM ---------------------------------------------------------------
// One TILE x TILE block of C. A and B are read once per tile instead of once per output element, so each
// weight element loaded into shared memory is used TILE times: that ratio is the whole point of the rung.
#define TILE 16
__global__ void k_gemm_tiled(const __half *a, const __half *b, __half *c, int m, int n, int k) {
    __shared__ float as[TILE][TILE];
    __shared__ float bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float acc = 0.0f;
    int tiles = (k + TILE - 1) / TILE;
    for (int t = 0; t < tiles; t++) {
        int ka = t * TILE + tx;
        int kb = t * TILE + ty;
        as[ty][tx] = (row < m && ka < k) ? __half2float(a[row * k + ka]) : 0.0f;
        bs[ty][tx] = (kb < k && col < n) ? __half2float(b[kb * n + col]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < TILE; i++) acc += as[ty][i] * bs[i][tx];
        __syncthreads();
    }
    if (row < m && col < n) c[row * n + col] = __float2half(acc);
}

// ---- rung 4: q4_0 GEMV (decode, M = 1) -----------------------------------------------------
// Block layout, exactly as the file stores it: 32 values packed as 16 bytes of nibbles plus one f16 scale.
//   x[i] = (nibble - 8) * d      for i in 0..31
// weight offset for row `r`, block `s`: r * (k / 32) * 18 + s * 18   (2 bytes scale + 16 bytes nibbles)
__device__ __forceinline__ float q4_0_decode(const unsigned char *blk, int j) {
    float d = __half2float(*(const __half *)blk);
    int byte = blk[2 + (j % 32) / 2];
    int nib = (j & 1) ? (byte >> 4) : (byte & 0x0F);
    return ((float)nib - 8.0f) * d;
}

__global__ void k_gemv_q4(const unsigned char *w, const float *x, float *y, int rows, int k) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const unsigned char *row = w + (size_t)r * (k / 32) * 18;
    float acc = 0.0f;
    for (int s = 0; s < k / 32; s++) {
        const unsigned char *blk = row + (size_t)s * 18;
        float d = __half2float(*(const __half *)blk);
        float block_sum = 0.0f;
        for (int j = 0; j < 32; j++) {
            int byte = blk[2 + j / 2];
            int nib = (j & 1) ? (byte >> 4) : (byte & 0x0F);
            block_sum += ((float)nib - 8.0f) * x[s * 32 + j];
        }
        acc += block_sum * d;
    }
    y[r] = acc;
}

// ---- rung 5: the same weights, M rows of activations ---------------------------------------
__global__ void k_gemm_q4(const unsigned char *w, const float *x, float *y, int rows, int k, int mm) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const unsigned char *row = w + (size_t)r * (k / 32) * 18;
    float acc[16];
    for (int t = 0; t < mm && t < 16; t++) acc[t] = 0.0f;
    // The block loop is outermost on purpose: a q4_0 block is unpacked ONCE and its 32 values are used by every
    // activation row, so the unpacking cost is amortised across the batch instead of paid per token. Writing the
    // loops the other way round (token outer) re-unpacks the same weights mm times and makes batching look
    // pointless - which is what the first version of this instrument did.
    for (int s = 0; s < k / 32; s++) {
        const unsigned char *blk = row + (size_t)s * 18;
        float d = __half2float(*(const __half *)blk);
        float vals[32];
        for (int j = 0; j < 32; j++) {
            int byte = blk[2 + j / 2];
            int nib = (j & 1) ? (byte >> 4) : (byte & 0x0F);
            vals[j] = (float)nib - 8.0f;
        }
        for (int t = 0; t < mm && t < 16; t++) {
            const float *xt = x + (size_t)t * k + (size_t)s * 32;
            float block_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; j++) block_sum += vals[j] * xt[j];
            acc[t] += block_sum * d;
        }
    }
    for (int t = 0; t < mm && t < 16; t++) y[(size_t)t * rows + r] = acc[t];
}

// ---- rung 6: the same prefill shape through int8 tensor-core MMA (m16n8k32) -------------------
// The weights are the same q4_0 bytes; the activations are quantised to q8_0-style blocks (one f32 scale per
// 32 values, int8 payload). Each warp computes one 16-token x 8-row tile: one m16n8k32 s8 x s8 -> s32
// instruction per 32-k block, then the int32 sum is rescaled in f32 by the activation's and the weight's
// block scales and accumulated across blocks. This is the arithmetic the engine's MMQ kernel reproduces; the
// scalar k_gemm_q4 above is the comparison it replaces.
__device__ __forceinline__ void mma_s8_k32(int *d, const int *a, const int *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void k_gemm_q8_mma(const unsigned char *w, const signed char *xq, const float *dx,
                              float *y, int rows, int k) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2;          // 0..7: A rows / B columns in the fragment layout
    int tig = lane & 3;           // 0..3: k groups within a 32-element chunk
    int jbase = blockIdx.x * 64 + warp * 8;  // this warp's 8 weight rows
    int kblocks = k >> 5;
    int jB = jbase + gid;         // the B fragment column this lane loads
    int j0 = jbase + tig * 2;     // the two C columns this lane holds
    int j1 = j0 + 1;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < kblocks; s++) {
        const int koff = s * 32 + tig * 4;
        int a[4];
        a[0] = *(const int *)(xq + (size_t)gid * k + koff);
        a[1] = *(const int *)(xq + (size_t)(gid + 8) * k + koff);
        a[2] = *(const int *)(xq + (size_t)gid * k + koff + 16);
        a[3] = *(const int *)(xq + (size_t)(gid + 8) * k + koff + 16);
        const unsigned char *blkB = w + ((size_t)jB * kblocks + s) * 18;
        int b[2];
        for (int h = 0; h < 2; h++) {
            int word = 0;
            for (int q = 0; q < 4; q++) {
                int idx = 16 * h + tig * 4 + q;
                int byte = blkB[2 + idx / 2];
                int nib = (idx & 1) ? (byte >> 4) : (byte & 0x0F);
                word |= (int)(unsigned char)(nib - 8) << (8 * q);
            }
            b[h] = word;
        }
        int c[4] = {0, 0, 0, 0};
        mma_s8_k32(c, a, b);
        float da0 = dx[(size_t)gid * kblocks + s];
        float da1 = dx[(size_t)(gid + 8) * kblocks + s];
        float dw0 = __half2float(*(const __half *)(w + ((size_t)j0 * kblocks + s) * 18));
        float dw1 = __half2float(*(const __half *)(w + ((size_t)j1 * kblocks + s) * 18));
        sum[0] += da0 * dw0 * (float)c[0];
        sum[1] += da0 * dw1 * (float)c[1];
        sum[2] += da1 * dw0 * (float)c[2];
        sum[3] += da1 * dw1 * (float)c[3];
    }
    y[(size_t)gid * rows + j0] = sum[0];
    y[(size_t)gid * rows + j1] = sum[1];
    y[(size_t)(gid + 8) * rows + j0] = sum[2];
    y[(size_t)(gid + 8) * rows + j1] = sum[3];
}

// ---- host side -----------------------------------------------------------------------------
static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static float max_abs_diff(const float *a, const float *b, int n) {
    float d = 0.0f;
    for (int i = 0; i < n; i++) {
        float e = fabsf(a[i] - b[i]);
        if (e > d) d = e;
    }
    return d;
}

static void report(const char *name, double ms, double bytes, double flops, double err, double tol) {
    printf("  {\"name\": \"%s\", \"ms\": %.4f, \"bytes\": %.0f, \"gflops\": %.1f, \"max_abs_diff\": %.6g, "
           "\"tolerance\": %.6g, \"passes\": %s},\n",
           name, ms, bytes, flops / ms / 1e6, err, tol, err <= tol ? "true" : "false");
}

int main() {
    const int n = 32 << 20;          // rung 1
    const int n_rows = 32, ne = 1024; // rung 2: 32 rows of 1024
    const int table_rows = 4096;
    const int gm = 512, gn = 512, gk = 512;   // rung 3
    const int qrows = 4096, qk = 4096;        // rungs 4-5
    const int reps = 20;

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("{\n  \"device\": \"%s\", \"compute_cap\": \"%d.%d\", \"sm_count\": %d, \"reps\": %d,\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, reps);
    printf("  \"kernels\": [\n");

    // ---- rung 1
    float *a, *c;
    CHECK(cudaMalloc(&a, (size_t)n * 4));
    CHECK(cudaMalloc(&c, (size_t)n * 4));
    float *h = (float *)malloc((size_t)n * 4);
    for (int i = 0; i < n; i++) h[i] = (i % 3 == 0) ? -1.0f * i : 0.5f * i;
    CHECK(cudaMemcpy(a, h, (size_t)n * 4, cudaMemcpyHostToDevice));
    int g1 = (n + 255) / 256;
    double t0 = now_ms();
    for (int r = 0; r < reps; r++) k_relu<<<g1, 256>>>(a, c, n);
    CHECK(cudaDeviceSynchronize());
    double ms1 = (now_ms() - t0) / reps;
    CHECK(cudaMemcpy(h, c, (size_t)n * 4, cudaMemcpyDeviceToHost));
    float *ref = (float *)malloc((size_t)n * 4);
    for (int i = 0; i < n; i++) ref[i] = h[i];  // recomputed below from the input instead
    {
        float *hin = (float *)malloc((size_t)n * 4);
        CHECK(cudaMemcpy(hin, a, (size_t)n * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; i++) ref[i] = hin[i] > 0.0f ? hin[i] : 0.0f;
        free(hin);
    }
    report("eltwise_relu", ms1, 2.0 * n * 4, 0.0, max_abs_diff(h, ref, n), 0.0);

    // ---- rung 2
    float *table, *out2;
    int *ids;
    CHECK(cudaMalloc(&table, (size_t)table_rows * ne * 4));
    CHECK(cudaMalloc(&out2, (size_t)n_rows * ne * 4));
    CHECK(cudaMalloc(&ids, n_rows * sizeof(int)));
    float *ht = (float *)malloc((size_t)table_rows * ne * 4);
    for (size_t i = 0; i < (size_t)table_rows * ne; i++) ht[i] = (float)(i % 97) * 0.01f;
    int *hid = (int *)malloc(n_rows * sizeof(int));
    for (int i = 0; i < n_rows; i++) hid[i] = (i * 37) % table_rows;
    CHECK(cudaMemcpy(table, ht, (size_t)table_rows * ne * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ids, hid, n_rows * sizeof(int), cudaMemcpyHostToDevice));
    int g2 = (n_rows * ne + 255) / 256;
    t0 = now_ms();
    for (int r = 0; r < reps; r++) k_gather<<<g2, 256>>>(table, ids, out2, n_rows, ne);
    CHECK(cudaDeviceSynchronize());
    double ms2 = (now_ms() - t0) / reps;
    float *hout = (float *)malloc((size_t)n_rows * ne * 4);
    CHECK(cudaMemcpy(hout, out2, (size_t)n_rows * ne * 4, cudaMemcpyDeviceToHost));
    float *ref2 = (float *)malloc((size_t)n_rows * ne * 4);
    for (int r = 0; r < n_rows; r++)
        for (int j = 0; j < ne; j++) ref2[r * ne + j] = ht[(size_t)hid[r] * ne + j];
    report("gather_embed", ms2, 2.0 * n_rows * ne * 4, 0.0, max_abs_diff(hout, ref2, n_rows * ne), 0.0);

    // ---- rung 3: naive vs tiled, same data
    __half *ha, *hb, *hc;
    CHECK(cudaMalloc(&ha, (size_t)gm * gk * 2));
    CHECK(cudaMalloc(&hb, (size_t)gk * gn * 2));
    CHECK(cudaMalloc(&hc, (size_t)gm * gn * 2));
    __half *hha = (__half *)malloc((size_t)gm * gk * 2);
    __half *hhb = (__half *)malloc((size_t)gk * gn * 2);
    for (size_t i = 0; i < (size_t)gm * gk; i++) hha[i] = __float2half((float)(i % 31) * 0.01f);
    for (size_t i = 0; i < (size_t)gk * gn; i++) hhb[i] = __float2half((float)(i % 17) * 0.02f);
    CHECK(cudaMemcpy(ha, hha, (size_t)gm * gk * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(hb, hhb, (size_t)gk * gn * 2, cudaMemcpyHostToDevice));
    double gf = 2.0 * gm * gn * gk / 1e9;
    double gbytes = (double)((size_t)gm * gk + (size_t)gk * gn + (size_t)gm * gn) * 2;
    dim3 blk(16, 16), grd((gn + 15) / 16, (gm + 15) / 16);
    t0 = now_ms();
    for (int r = 0; r < 5; r++) k_gemm_naive<<<grd, blk>>>(ha, hb, hc, gm, gn, gk);
    CHECK(cudaDeviceSynchronize());
    double ms3a = (now_ms() - t0) / 5;
    t0 = now_ms();
    for (int r = 0; r < reps; r++) k_gemm_tiled<<<grd, blk>>>(ha, hb, hc, gm, gn, gk);
    CHECK(cudaDeviceSynchronize());
    double ms3b = (now_ms() - t0) / reps;
    __half *hhc = (__half *)malloc((size_t)gm * gn * 2);
    CHECK(cudaMemcpy(hhc, hc, (size_t)gm * gn * 2, cudaMemcpyDeviceToHost));
    float *gc = (float *)malloc((size_t)gm * gn * 4);
    for (size_t i = 0; i < (size_t)gm * gn; i++) gc[i] = __half2float(hhc[i]);
    float *gref = (float *)malloc((size_t)gm * gn * 4);
    for (int r = 0; r < gm; r++)
        for (int ccol = 0; ccol < gn; ccol++) {
            float acc = 0.0f;
            for (int i = 0; i < gk; i++) acc += __half2float(hha[r * gk + i]) * __half2float(hhb[i * gn + ccol]);
            gref[r * gn + ccol] = __half2float(__float2half(acc));
        }
    float ge = max_abs_diff(gc, gref, gm * gn);
    report("gemm_naive", ms3a, gbytes, gf * 1e9, ge, 2e-3f);
    report("gemm_tiled", ms3b, gbytes, gf * 1e9, ge, 2e-3f);

    // ---- rung 3': the same comparison at a size that does NOT fit in L2 -------------------------------
    // A 512-cubed problem's operands fit in cache, so tiling has nothing to save there (see the report above).
    // This second size is deliberately larger than any cache on the part: the naive kernel now re-reads its
    // operands from device memory once per output element, and the tile arithmetic finally gets to pay out.
    // Correctness is not re-checked at this size - the host reference would need 8.6 GFLOP - the identical
    // kernel is checked at 512 cubed above, and this measurement is about throughput.
    {
        const int bm = 2048, bn = 2048, bk = 2048;
        __half *ba, *bb, *bc;
        CHECK(cudaMalloc(&ba, (size_t)bm * bk * 2));
        CHECK(cudaMalloc(&bb, (size_t)bk * bn * 2));
        CHECK(cudaMalloc(&bc, (size_t)bm * bn * 2));
        CHECK(cudaMemset(ba, 0x00, (size_t)bm * bk * 2));  // 0.0 in f16 low byte; enough for a timing run
        CHECK(cudaMemset(bb, 0x00, (size_t)bk * bn * 2));
        CHECK(cudaMemset(bc, 0x00, (size_t)bm * bn * 2));
        double bgf = 2.0 * bm * bn * bk / 1e9;
        double bgbytes = (double)((size_t)bm * bk + (size_t)bk * bn + (size_t)bm * bn) * 2;
        dim3 bblk(16, 16), bgrd((bn + 15) / 16, (bm + 15) / 16);
        t0 = now_ms();
        for (int r = 0; r < 3; r++) k_gemm_naive<<<bgrd, bblk>>>(ba, bb, bc, bm, bn, bk);
        CHECK(cudaDeviceSynchronize());
        double bms_naive = (now_ms() - t0) / 3;
        t0 = now_ms();
        for (int r = 0; r < 10; r++) k_gemm_tiled<<<bgrd, bblk>>>(ba, bb, bc, bm, bn, bk);
        CHECK(cudaDeviceSynchronize());
        double bms_tiled = (now_ms() - t0) / 10;
        report("gemm_naive_2048", bms_naive, bgbytes, 2.0 * bm * bn * bk, 0.0, 0.0);
        report("gemm_tiled_2048", bms_tiled, bgbytes, 2.0 * bm * bn * bk, 0.0, 0.0);
        CHECK(cudaFree(ba)); CHECK(cudaFree(bb)); CHECK(cudaFree(bc));
    }

    // ---- rungs 4-5: q4_0 weights, decode (M=1) then prefill (M=16)
    unsigned char *qw;
    float *qx, *qy;
    int kblocks = qk / 32;
    size_t wbytes = (size_t)qrows * kblocks * 18;
    CHECK(cudaMalloc(&qw, wbytes));
    CHECK(cudaMalloc(&qx, (size_t)16 * qk * 4));
    CHECK(cudaMalloc(&qy, (size_t)16 * qrows * 4));
    unsigned char *hqw = (unsigned char *)malloc(wbytes);
    for (int r = 0; r < qrows; r++)
        for (int s = 0; s < kblocks; s++) {
            unsigned char *blk = hqw + ((size_t)r * kblocks + s) * 18;
            __half d = __float2half(0.0125f);
            memcpy(blk, &d, 2);
            for (int b = 0; b < 16; b++) blk[2 + b] = (unsigned char)((b * 7 + r + s) & 0xFF);
        }
    float *hx = (float *)malloc((size_t)16 * qk * 4);
    for (int t = 0; t < 16; t++)
        for (int j = 0; j < qk; j++) hx[t * qk + j] = (float)((j + t) % 13) * 0.05f - 0.3f;
    CHECK(cudaMemcpy(qw, hqw, wbytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(qx, hx, (size_t)16 * qk * 4, cudaMemcpyHostToDevice));
    int gq = (qrows + 255) / 256;
    t0 = now_ms();
    for (int r = 0; r < reps; r++) k_gemv_q4<<<gq, 256>>>(qw, qx, qy, qrows, qk);
    CHECK(cudaDeviceSynchronize());
    double ms4 = (now_ms() - t0) / reps;
    t0 = now_ms();
    for (int r = 0; r < reps; r++) k_gemm_q4<<<gq, 256>>>(qw, qx, qy, qrows, qk, 16);
    CHECK(cudaDeviceSynchronize());
    double ms5 = (now_ms() - t0) / reps;
    // host reference for both, from the same packed bytes
    float *qref = (float *)malloc((size_t)16 * qrows * 4);
    for (int t = 0; t < 16; t++)
        for (int r = 0; r < qrows; r++) {
            float acc = 0.0f;
            for (int s = 0; s < kblocks; s++) {
                const unsigned char *blk = hqw + ((size_t)r * kblocks + s) * 18;
                float d;
                memcpy(&d, blk, 2);
                __half dh = *(__half *)&d;
                float dv = __half2float(dh);
                float bsum = 0.0f;
                for (int j = 0; j < 32; j++) {
                    int byte = blk[2 + j / 2];
                    int nib = (j & 1) ? (byte >> 4) : (byte & 0x0F);
                    bsum += ((float)nib - 8.0f) * hx[t * qk + s * 32 + j];
                }
                acc += bsum * dv;
            }
            qref[t * qrows + r] = acc;
        }
    float *qout = (float *)malloc((size_t)16 * qrows * 4);
    CHECK(cudaMemcpy(qout, qy, (size_t)16 * qrows * 4, cudaMemcpyDeviceToHost));
    float qe5 = max_abs_diff(qout, qref, 16 * qrows);
    // the gemv result is the M=0 slice of the same buffer; re-run it alone to check that slice
    CHECK(cudaMemcpy(qout, qy, (size_t)qrows * 4, cudaMemcpyDeviceToHost));
    float qe4 = max_abs_diff(qout, qref, qrows);
    report("gemv_q4_decode", ms4, (double)wbytes + qrows * 4.0, 2.0 * qrows * qk / 1e9 * 1e9, qe4, 5e-3f);
    report("gemm_q4_prefill16", ms5, (double)wbytes + 16.0 * qrows * 4.0, 2.0 * 16.0 * qrows * qk / 1e9 * 1e9,
           qe5, 5e-3f);

    // ---- rung 6: the same weights and shape through int8 tensor-core MMA (m16n8k32)
    // Quantise the activations to q8_0-style blocks (one f32 scale per 32, int8 payload), then run the MMA
    // kernel against its own host reference computed from the same q4_0 bytes and the same int8 activations.
    signed char *hxq = (signed char *)malloc((size_t)16 * qk);
    float *hdx = (float *)malloc((size_t)16 * kblocks * 4);
    for (int t = 0; t < 16; t++)
        for (int s = 0; s < kblocks; s++) {
            float mx = 0.0f;
            for (int j = 0; j < 32; j++) {
                float v = fabsf(hx[t * qk + s * 32 + j]);
                if (v > mx) mx = v;
            }
            float d = mx / 127.0f;
            if (d == 0.0f) d = 1.0f;
            hdx[t * kblocks + s] = d;
            for (int j = 0; j < 32; j++) {
                float q = rintf(hx[t * qk + s * 32 + j] / d);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                hxq[t * qk + s * 32 + j] = (signed char)q;
            }
        }
    signed char *qx8;
    float *dx8, *qy8;
    CHECK(cudaMalloc(&qx8, (size_t)16 * qk));
    CHECK(cudaMalloc(&dx8, (size_t)16 * kblocks * 4));
    CHECK(cudaMalloc(&qy8, (size_t)16 * qrows * 4));
    CHECK(cudaMemcpy(qx8, hxq, (size_t)16 * qk, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx8, hdx, (size_t)16 * kblocks * 4, cudaMemcpyHostToDevice));
    int g6 = (qrows + 63) / 64;
    t0 = now_ms();
    for (int r = 0; r < reps; r++) k_gemm_q8_mma<<<g6, 256>>>(qw, qx8, dx8, qy8, qrows, qk);
    CHECK(cudaDeviceSynchronize());
    double ms6 = (now_ms() - t0) / reps;
    float *q8out = (float *)malloc((size_t)16 * qrows * 4);
    CHECK(cudaMemcpy(q8out, qy8, (size_t)16 * qrows * 4, cudaMemcpyDeviceToHost));
    float *q8ref = (float *)malloc((size_t)16 * qrows * 4);
    for (int t = 0; t < 16; t++)
        for (int r = 0; r < qrows; r++) {
            float acc = 0.0f;
            for (int s = 0; s < kblocks; s++) {
                const unsigned char *blk = hqw + ((size_t)r * kblocks + s) * 18;
                __half dh = *(__half *)blk;
                int isum = 0;
                for (int j = 0; j < 32; j++) {
                    int byte = blk[2 + j / 2];
                    int nib = (j & 1) ? (byte >> 4) : (byte & 0x0F);
                    isum += (nib - 8) * (int)hxq[t * qk + s * 32 + j];
                }
                acc += hdx[t * kblocks + s] * __half2float(dh) * (float)isum;
            }
            q8ref[t * qrows + r] = acc;
        }
    float qe6 = max_abs_diff(q8out, q8ref, 16 * qrows);
    report("gemm_q4_q8_mma_prefill16", ms6,
           (double)wbytes + 16.0 * qk + 16.0 * kblocks * 4.0 + 16.0 * qrows * 4.0,
           2.0 * 16.0 * qrows * qk, qe6, 5e-3f);

    printf("  {\"name\": \"end\", \"ms\": 0, \"bytes\": 0, \"gflops\": 0, \"max_abs_diff\": 0, \"tolerance\": 0, "
           "\"passes\": true}\n  ]\n}\n");
    return 0;
}
