// FAST MODE ONLY: a vision tower's products with F16 weights on the tensor cores, and what its attention needs to go
// through flash.cu, both for sm_80 (RTX 30 series) or later. `tools/build_cuda_kernels.sh` compiles this file for compute_80;
// tenslib loads it only where the driver accepts it, and runs the tower in the exact mode's way otherwise (forward.cu).
//
// THIS FILE IS NOT BOUND TO THE CPU'S BITS, but the products are near them. The tensor cores multiply F16 values, so each
// activation is given to them in two: the nearest half, and the nearest half of what that leaves, 22 significant bits together.
// Each product of two halves is exact in 32 bits, and the sums are in 32 bits, in the tensor cores' order. Each row is first
// multiplied by the power of two that brings its largest value into 2^14 .. 2^15, and its outputs divided by it: nothing
// overflows F16, small rows keep their bits, and the scaling itself rounds nothing.
//
// DECISION: two halves, where llama.cpp takes one on NVIDIA GPUs. The towers magnify rounding. NemoChonk Nano's embeddings of a
// picture of 672 x 480 pixels against the exact mode's, the relative difference at the median and the worst (RTX 5060 Ti,
// 2026-12-26): these products 4e-5 and 4e-3, with one half 6e-3 and 1.4; with flash.cu's attention in 32-bit sums, two halves
// 1e-3 and 0.2, llama.cpp's on the same GPU 5e-2 and 3.2. A picture of 1344 x 960: 1.8 s, with one half 1.2, exact 5.5.
//
// vision_pack_f16(x, y, scales, n, cols)
//     y[0][r][c] = F16(x[r][c] * 2^s), y[1][r][c] = F16(what that leaves), scales[r] = 2^-s, for the row's s; a row with an
//     infinity or NaN, or of zeros, has s = 0. Grid ceil(n / 4), 128 threads: a warp a row.
//
// vision_product_f16(w, x, scales, y, cols, n, rows)
//     y[t * rows + r] = scales[t] * the sum over c of w[r][c] * (x[0][t][c] + x[1][t][c]). `w`: rows of cols halves; `x`:
//     vision_pack_f16's. The shape of tensmath-cuda's linear_bf16_mma: blocks of 8 warps take 128 weight rows by 64 patches,
//     64 columns at a time, one chunk copied into shared memory while the one before is multiplied. Grid (ceil(n / 64),
//     ceil(rows / 128)), PRODUCT_SHARED bytes of dynamic shared memory; cols a multiple of 8, the columns past the last being
//     zeros. (Blocks of 64 rows took 2.1 s where these take 1.8; the bits are the same.)
//
// vision_heads(src, stride, off, dst, turns, n, heads, d, dp, part, half)
//     vision_by_head (forward.cu) into the layout flash.cu reads, [n][heads][dp], each head of d values followed by dp - d
//     zeros (flash.cu has no heads of 72); as F16 with `half`, for keys and values. A thread a pair of the padded head.
//
// vision_narrow(src, dst, count, d, dp)
//     `count` heads of dp values to d.

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

static __device__ __forceinline__ u32 shared_address(const void* p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

// To the nearest half, ties to even.
static __device__ __forceinline__ u16 to_half(float v) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

static __device__ __forceinline__ float from_half(u16 h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

// Four 8 x 8 matrices of halves: thread i gives the address of row i % 8 of matrix i / 8.
static __device__ __forceinline__ void ldsm4(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(shared_address(p)));
}

// c += A B: products of halves, sums in 32 bits.
static __device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 16 bytes from global to shared memory, of which `bytes` (16 or 0) are read and the rest are zeros; committed as a group
// per stage, and cp_wait<N> waits until at most N groups are in flight.
static __device__ __forceinline__ void cp16(void* dst, const void* src, u32 bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared_address(dst)), "l"(src), "r"(bytes)
                 : "memory");
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
static __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

extern "C" __global__ void __launch_bounds__(128)
vision_pack_f16(const float* x, u16* y, float* scales, u32 n, u32 cols) {
    u32 lane = threadIdx.x % 32, r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= n) return;
    const float* from = x + (u64)r * cols;
    u16 *to = y + (u64)r * cols, *rest = y + (u64)(n + r) * cols;
    float largest = 0.0f;
#pragma unroll 8
    for (u32 c = lane; c < cols; c += 32) {
        float v = fabsf(from[c]);
        largest = v <= largest ? largest : v;  // a NaN becomes the largest, and then stays or gives way to a number
    }
    for (u32 o = 16; o > 0; o /= 2) {
        float other = __shfl_xor_sync(0xffffffffu, largest, o);
        largest = other <= largest ? largest : other;
    }
    // The largest's exponent e, 2^e <= largest < 2^(e + 1): s = 14 - e, kept where 2^s and 2^-s are normal numbers.
    int e = (int)((__float_as_uint(largest) >> 23) & 0xffu) - 127, s = e == 128 || largest == 0.0f ? 0 : 14 - e;
    s = s > 120 ? 120 : s < -120 ? -120 : s;
    float up = __uint_as_float((u32)(s + 127) << 23);
    if (lane == 0) scales[r] = __uint_as_float((u32)(127 - s) << 23);
#pragma unroll 8
    for (u32 c = lane; c < cols; c += 32) {
        float v = from[c] * up;
        u16 near = to_half(v);
        to[c] = near;
        rest[c] = to_half(v - from_half(near));
    }
}

// Weight rows, patches and columns of a block at a time, and a shared row of columns, padded so that ldmatrix meets no bank
// conflict.
#define TM 128
#define TN 64
#define TK 64
#define SK (TK + 8)
extern "C" __global__ void __launch_bounds__(2 * TM)
vision_product_f16(const u16* w, const u16* x, const float* scales, float* y, u32 cols, u32 n, u32 rows) {
    constexpr int T = 2 * TM, WP = TM * TK / 8 / T, XP = TN * TK / 8 / T;
    // Two stages of the weights' chunk and of the activations'.
    extern __shared__ __align__(16) u16 smem[];
    auto ws = [&](u32 st) { return smem + st * TM * SK; };
    auto xs = [&](u32 st, u32 p) { return smem + 2 * TM * SK + (2 * st + p) * TN * SK; };
    const u32 tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const u32 r0 = blockIdx.y * TM, t0 = blockIdx.x * TN, wr = (warp / 2) * 32, wt = (warp % 2) * 32;
    const u32 chunks = (cols + TK - 1) / TK;

    auto issue = [&](u32 c) {
        if (c < chunks) {
            const int st = c % 2;
#pragma unroll
            for (int j = 0; j < WP; j++) {
                u32 i = tid + T * j, row = i / (TK / 8), at = 8 * (i % (TK / 8)), k = c * TK + at;
                bool in = r0 + row < rows && k < cols;
                cp16(ws(st) + row * SK + at, in ? w + (u64)(r0 + row) * cols + k : w, in ? 16 : 0);
            }
#pragma unroll
            for (int j = 0; j < XP; j++) {
                u32 i = tid + T * j, tok = i / (TK / 8), at = 8 * (i % (TK / 8)), k = c * TK + at;
                bool in = t0 + tok < n && k < cols;
#pragma unroll
                for (int p = 0; p < 2; p++)
                    cp16(xs(st, p) + tok * SK + at, in ? x + (u64)(p * n + t0 + tok) * cols + k : x, in ? 16 : 0);
            }
        }
        cp_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    issue(0);
    for (u32 c = 0; c < chunks; c++) {
        cp_wait<0>();
        __syncthreads();
        issue(c + 1);
        const u16* wsc = ws(c % 2);
#pragma unroll
        for (int kk = 0; kk < TK; kk += 16) {
            u32 a[2][4];
#pragma unroll
            for (int i = 0; i < 2; i++)
                ldsm4(a[i], &wsc[(wr + 16 * i + (lane % 8) + 8 * ((lane / 8) % 2)) * SK + kk + 8 * (lane / 16)]);
#pragma unroll
            for (int jp = 0; jp < 4 * 2; jp += 2) {
                int j = jp % 4;
                const u16* xsc = xs(c % 2, jp / 4);
                u32 b[4];
                ldsm4(b, &xsc[(wt + 8 * j + (lane % 8) + 8 * (lane / 16)) * SK + kk + 8 * ((lane / 8) % 2)]);
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    mma(acc[i][j], a[i], b[0], b[1]);
                    mma(acc[i][j + 1], a[i], b[2], b[3]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                u32 r = r0 + wr + 16 * i + g + 8 * (e / 2), tok = t0 + wt + 8 * j + 2 * t + (e % 2);
                if (r < rows && tok < n) y[(u64)tok * rows + r] = acc[i][j][e] * scales[tok];
            }
}

extern "C" __global__ void vision_heads(const float* src, u64 stride, u32 off, void* dst, const float* turns, u32 n,
                                        u32 heads, u32 d, u32 dp, u32 part, u32 half) {
    u64 id = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u32 pairs = d / 2, padded = dp / 2;
    if (id >= (u64)n * heads * padded) return;
    u32 j = id % padded;
    u64 ph = id / padded;
    u32 h = ph % heads, p = ph / heads;
    // The pair's two places in the head: as vision_by_head's, and past the head its padding.
    u32 hp = part / 2, a = j < pairs ? (j / hp) * part + j % hp : 2 * j, b = j < pairs ? a + hp : a + 1;
    float x = 0.0f, y = 0.0f;
    if (j < pairs) {
        const float* from = src + (u64)p * stride + off + (u64)h * d;
        x = from[a], y = from[b];
        if (turns) {
            float c = turns[((u64)p * pairs + j) * 2], s = turns[((u64)p * pairs + j) * 2 + 1], u = x;
            x = u * c - y * s;
            y = u * s + y * c;
        }
    }
    u64 to = ph * dp;
    if (half) {
        ((u16*)dst)[to + a] = to_half(x), ((u16*)dst)[to + b] = to_half(y);
    } else {
        ((float*)dst)[to + a] = x, ((float*)dst)[to + b] = y;
    }
}

extern "C" __global__ void vision_narrow(const float* src, float* dst, u64 count, u32 d, u32 dp) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * d) dst[i] = src[i / d * dp + i % d];
}
