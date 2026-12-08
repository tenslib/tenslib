// FAST MODE ONLY: a prompt's attention in one pass on the tensor cores (flash attention), which needs sm_80
// (RTX 30 series) or later. `tools/build_cuda_kernels.sh` compiles this file for compute_80; tenslib loads it
// only where the driver accepts it, and computes attention in the exact mode's way otherwise (forward.cu).
//
// THIS FILE IS NOT BOUND TO THE CPU'S BITS. It computes `Model::attention` (scores kq_scale * dot(q, k) over
// each token's visible run of cached tokens, their softmax, the weighted sum of V) as llama.cpp's tensor-core
// kernel does by default, with less rounding than it:
//
//   Q              rounded to f16 once (the cache's K and V are f16 already)                 llama.cpp: the same
//   scores         Q*K on the tensor cores, products of f16, sums in f32                       the same
//   softmax        online: a running maximum m and sum l per row, in f32; exp as 2^x           the same
//                  (ex2.approx) of scores scaled by kq_scale*log2(e)
//   weights        exp(s - m) rounded to f16 for the tensor cores; l sums them unrounded       the same
//   weighted V     on the tensor cores, sums in f32, scaled by exp(m_old - m_new) when the     F16 sums (half2)
//                  maximum grows; divided by l at the end
//
// The order of every sum is also the kernel's own, so the fast mode's prompts are not the exact mode's bits
// (docs/modes.md); `attention_gives_the_bits_of_the_cpu` holds this kernel to the CPU's values within
// the rounding above. A token that sees nothing gets zeros, as on the CPU.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cuda/fattn-mma-f16.cuh flash_attn_ext_f16
//
// LAYOUT OF A LAUNCH. Rows are (token, query head) units of one KV head's group: unit u is token u / group,
// query head kv * group + u % group. A block of 4 warps takes ROWS = 64 units of KV head blockIdx.y, a warp 16
// of them, and the cached tokens from the least lo of its units to the greatest hi, KT at a time. Shared
// memory holds the block's Q (f16) and one or two stages of a tile of K and V (with two, the next one copied by
// cp.async while one is computed; see FLASH below), rows padded by 8 halves so that ldmatrix meets no bank
// conflict. Per tile each warp computes its 16 x KT scores (S = Q K^T), masks those outside each row's
// run, updates m and l, and adds P V into its 16 x D outputs, which stay in registers. A warp none of whose
// rows sees a tile skips it.
//
// Fragments of mma.m16n8k16 (g = lane / 4, t = lane % 4): A (16 x 16) a0 = A[g][2t..2t+1], a1 = A[g+8][..],
// a2 = A[g][2t+8..], a3 = A[g+8][2t+8..]; B (16 x 8) b0 = B[2t..2t+1][g], b1 = B[2t+8..2t+9][g]; C (16 x 8)
// c0, c1 = C[g][2t..2t+1], c2, c3 = C[g+8][2t..2t+1]. S's C fragments of two neighbouring tiles of 8 keys are
// P's A fragment of those 16 keys, so P never leaves the registers.
//
// attention_flash_d<D>(q, kc, vc, range, out, n, n_head, n_head_kv, scale2)
//     q: n tokens of n_head heads of D floats; kc, vc: the layer's cache, f16, a cached token's n_head_kv * D
//     values together; range: lo, hi of each token (u32); out: as q. scale2 = kq_scale * log2(e). Grid
//     (ceil(n * group / 64), n_head_kv), blocks of 128 threads, flash_shared_bytes(D) of dynamic shared
//     memory. D is 64, 80, 96, 128 or 256. With `has_sinks` (gpt-oss), each head's sink sinks[h] joins the
//     softmax as one more logit with no value, after the keys (the order of kernels::softmax_with_sink's sum).

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define ROWS 64
#define THREADS 128
// -infinity, written out (no system headers here).
#define NEG_INF __int_as_float(0xff800000u)

static __device__ __forceinline__ u32 shared_address(const void* p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

// Four 8 x 8 matrices of halves from shared memory: thread i gives the address of row i % 8 of matrix i / 8
// and receives two halves of each (row i / 4, columns 2 (i % 4), + 1); `.trans`: of each matrix transposed.
static __device__ __forceinline__ void ldsm4(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(shared_address(p)));
}
static __device__ __forceinline__ void ldsm4_trans(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(shared_address(p)));
}

// c += A B on the tensor cores: products of f16, sums in f32.
static __device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two floats rounded to f16 (to nearest), `lo` in the low half.
static __device__ __forceinline__ u32 halves(float lo, float hi) {
    u32 r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

static __device__ __forceinline__ float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <int D, int KT, int ST>
static __device__ __forceinline__ void flash(const float* q, const u16* kc, const u16* vc, const u32* range,
                                             float* out, u32 n, u32 n_head, u32 n_head_kv, float scale2,
                                             const float* sinks, u32 has_sinks) {
    constexpr int S = D + 8;  // a shared row, in halves
    extern __shared__ __align__(16) u16 smem[];
    u16* qs = smem;               // [ROWS][S]
    u16* ks0 = qs + ROWS * S;      // ST stages of [KT][S] keys,
    u16* vs0 = ks0 + ST * KT * S;  // and of values
    __shared__ u32 bounds[2];
    const u32 group = n_head / n_head_kv, kv = blockIdx.y, kvw = n_head_kv * D;
    const u32 first = blockIdx.x * ROWS, units = n * group;
    const u32 tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;

    // The block's queries, rounded to f16; rows past the last unit are zeros.
    for (u32 i = tid; i < ROWS * D / 2; i += THREADS) {
        u32 r = i / (D / 2), x = 2 * (i % (D / 2)), un = first + r;
        float a = 0.0f, b = 0.0f;
        if (un < units) {
            const float* src = q + ((u64)(un / group) * n_head + kv * group + un % group) * D + x;
            a = src[0];
            b = src[1];
        }
        *(u32*)&qs[r * S + x] = halves(a, b);
    }
    if (tid == 0) {
        bounds[0] = 0xffffffffu;
        bounds[1] = 0;
    }
    __syncthreads();
    // This thread's two rows, g and g + 8 of its warp's 16, and the runs they see.
    const u32 row0 = first + warp * 16 + g, row1 = row0 + 8;
    u32 lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
    if (row0 < units) {
        lo0 = range[2 * (row0 / group)];
        hi0 = range[2 * (row0 / group) + 1];
    }
    if (row1 < units) {
        lo1 = range[2 * (row1 / group)];
        hi1 = range[2 * (row1 / group) + 1];
    }
    // The warp's keys and the block's: the least lo and greatest hi of runs that are not empty.
    u32 wlo = min(lo0 < hi0 ? lo0 : 0xffffffffu, lo1 < hi1 ? lo1 : 0xffffffffu);
    u32 whi = max(lo0 < hi0 ? hi0 : 0u, lo1 < hi1 ? hi1 : 0u);
    for (u32 o = 16; o > 0; o /= 2) {
        wlo = min(wlo, __shfl_xor_sync(0xffffffffu, wlo, o));
        whi = max(whi, __shfl_xor_sync(0xffffffffu, whi, o));
    }
    if (lane == 0 && wlo < whi) {
        atomicMin(&bounds[0], wlo);
        atomicMax(&bounds[1], whi);
    }
    __syncthreads();
    const u32 k_lo = bounds[0], k_hi = bounds[1];

    float o[D / 8][4];
#pragma unroll
    for (int j = 0; j < D / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;

    // A tile's keys and values copied into stage b with cp.async, 16 bytes at a time (a row starts at a multiple
    // of 8 halves); rows past the block's keys are zeros, so that a weight of 0 meets a finite value. The next
    // tile is copied while one is computed: loaded and then waited for, a tile held up the block every time (with
    // heads of 256, Nsight: most of the time waiting on memory, 4 warps on a multiprocessor).
    auto load = [&](u32 k0, u32 b) {
        const u32 kn = min((u32)KT, k_hi - k0);
        for (u32 i = tid; i < KT * D / 8; i += THREADS) {
            u32 r = i / (D / 8), x = 8 * (i % (D / 8));
            bool in = r < kn;
            u64 at = in ? (u64)(k0 + r) * kvw + (u64)kv * D + x : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared_address(&ks0[(b * KT + r) * S + x])),
                         "l"(kc + at), "r"(in ? 16 : 0)
                         : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared_address(&vs0[(b * KT + r) * S + x])),
                         "l"(vc + at), "r"(in ? 16 : 0)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (ST == 2 && k_lo < k_hi) load(k_lo, 0);
    u32 stage = 0;
    for (u32 k0 = k_lo; k0 < k_hi; k0 += KT, stage = ST == 2 ? stage ^ 1u : 0u) {
        const u32 kn = min((u32)KT, k_hi - k0);
        if (ST == 1) {
            // One stage: everyone is done with the tile before, then this one is copied and waited for.
            __syncthreads();
            load(k0, 0);
        }
        // This tile arrived; with two stages everyone is also done with the other (computed in the round before).
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (ST == 2 && k0 + KT < k_hi) load(k0 + KT, stage ^ 1u);
        const u16* ks = ks0 + stage * KT * S;
        const u16* vs = vs0 + stage * KT * S;
        if (k0 >= whi || k0 + kn <= wlo) continue;

        // S = Q K^T for the warp's 16 rows and the tile's KT keys.
        float s[KT / 8][4];
#pragma unroll
        for (int j = 0; j < KT / 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
            u32 a[4];
            ldsm4(a, &qs[(warp * 16 + (lane % 8) + 8 * ((lane / 8) % 2)) * S + kk + 8 * (lane / 16)]);
#pragma unroll
            for (int j = 0; j < KT / 8; j += 2) {
                u32 b[4];
                ldsm4(b, &ks[(j * 8 + (lane % 8) + 8 * (lane / 16)) * S + kk + 8 * ((lane / 8) % 2)]);
                mma(s[j], a, b[0], b[1]);
                mma(s[j + 1], a, b[2], b[3]);
            }
        }
        // Scaled to base 2, masked, and the rows' new maxima (the 4 threads of a row agree).
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int j = 0; j < KT / 8; j++) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                u32 key = k0 + 8 * j + 2 * t + e;
                float v0 = key >= lo0 && key < hi0 ? s[j][e] * scale2 : NEG_INF;
                float v1 = key >= lo1 && key < hi1 ? s[j][2 + e] * scale2 : NEG_INF;
                s[j][e] = v0;
                s[j][2 + e] = v1;
                mx0 = fmaxf(mx0, v0);
                mx1 = fmaxf(mx1, v1);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        // A row that has seen nothing yet keeps m = -inf: no weight, nothing to rescale.
        const float keep0 = mx0 == NEG_INF ? 1.0f : exp2_fast(m0 - mx0);
        const float keep1 = mx1 == NEG_INF ? 1.0f : exp2_fast(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int j = 0; j < KT / 8; j++) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                float p0 = s[j][e] == NEG_INF ? 0.0f : exp2_fast(s[j][e] - m0);
                float p1 = s[j][2 + e] == NEG_INF ? 0.0f : exp2_fast(s[j][2 + e] - m1);
                s[j][e] = p0;
                s[j][2 + e] = p1;
                sum0 += p0;
                sum1 += p1;
            }
        }
        // l is this thread's share of its rows' sums; the four shares are added at the end.
        l0 = l0 * keep0 + sum0;
        l1 = l1 * keep1 + sum1;
#pragma unroll
        for (int j = 0; j < D / 8; j++) {
            o[j][0] *= keep0;
            o[j][1] *= keep0;
            o[j][2] *= keep1;
            o[j][3] *= keep1;
        }
        // O += P V: P's fragments are S's (header), V's come transposed from its rows.
#pragma unroll
        for (int kk = 0; kk < KT; kk += 16) {
            const int c = kk / 8;
            u32 a[4] = {halves(s[c][0], s[c][1]), halves(s[c][2], s[c][3]), halves(s[c + 1][0], s[c + 1][1]),
                        halves(s[c + 1][2], s[c + 1][3])};
#pragma unroll
            for (int j = 0; j < D / 8; j += 2) {
                u32 b[4];
                ldsm4_trans(b, &vs[(kk + (lane % 8) + 8 * ((lane / 8) % 2)) * S + j * 8 + 8 * (lane / 16)]);
                mma(o[j], a, b[0], b[1]);
                mma(o[j + 1], a, b[2], b[3]);
            }
        }
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    // The sink, a last logit with no value: in base 2 (the scores are), unscaled by kq_scale.
    float k0 = 1.0f, k1 = 1.0f;
    if (has_sinks) {
        const float log2e = 1.4426950408889634f;
        float sk0 = row0 < units ? sinks[kv * group + row0 % group] * log2e : NEG_INF;
        float sk1 = row1 < units ? sinks[kv * group + row1 % group] * log2e : NEG_INF;
        float n0 = fmaxf(m0, sk0), n1 = fmaxf(m1, sk1);
        k0 = m0 == NEG_INF ? 0.0f : exp2_fast(m0 - n0);
        k1 = m1 == NEG_INF ? 0.0f : exp2_fast(m1 - n1);
        l0 = l0 * k0 + (sk0 == NEG_INF ? 0.0f : exp2_fast(sk0 - n0));
        l1 = l1 * k1 + (sk1 == NEG_INF ? 0.0f : exp2_fast(sk1 - n1));
    }
    const float r0 = l0 > 0.0f ? k0 / l0 : 0.0f, r1 = l1 > 0.0f ? k1 / l1 : 0.0f;
    if (row0 < units) {
        float* dst = out + ((u64)(row0 / group) * n_head + kv * group + row0 % group) * D;
#pragma unroll
        for (int j = 0; j < D / 8; j++) {
            dst[8 * j + 2 * t] = o[j][0] * r0;
            dst[8 * j + 2 * t + 1] = o[j][1] * r0;
        }
    }
    if (row1 < units) {
        float* dst = out + ((u64)(row1 / group) * n_head + kv * group + row1 % group) * D;
#pragma unroll
        for (int j = 0; j < D / 8; j++) {
            dst[8 * j + 2 * t] = o[j][2] * r1;
            dst[8 * j + 2 * t + 1] = o[j][3] * r1;
        }
    }
}

#define FLASH(D, KT, ST)                                                                                        \
    extern "C" __global__ void __launch_bounds__(THREADS)                                                      \
        attention_flash_d##D(const float* q, const u16* kc, const u16* vc, const u32* range, float* out, u32 n, \
                             u32 n_head, u32 n_head_kv, float scale2, const float* sinks, u32 has_sinks) {      \
        flash<D, KT, ST>(q, kc, vc, range, out, n, n_head, n_head_kv, scale2, sinks, has_sinks);               \
    }

// ST stages of K and V: two (the next tile copied while one is computed) where one block fills a
// multiprocessor's shared memory anyway, heads of 128 and 256 (tiles of 16 keys for 256, so that two stages
// fit); one where a second stage would leave room for fewer blocks: heads of 64 to 96 were slower with two
// (gpt-oss's 64: 87 -> 107 us, Phi-3.5's 96: 106 -> 160), heads of 128 and 256 faster (Llama-3.1-8B 201 ->
// 190, Spark-X2.5 129 -> 119).
FLASH(64, 64, 1)
FLASH(80, 64, 1)
FLASH(96, 64, 1)
FLASH(128, 64, 2)
FLASH(256, 16, 2)
