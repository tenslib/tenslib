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
// Heads of 128, 256 and 512 round more, by the owner's choice (2026-12-11: faster, "if it doesn't affect accuracy too
// much"), and still keep more than llama.cpp in their sums:
//
//   scores         runs of 32 values summed in f16 on the tensor cores, the runs added in f32; a tile with a score
//                  of SCORE_LIMIT or more (or not finite) computed again with f32 sums        llama.cpp: f32 sums
//   weighted V     heads of 128 (flash_regs): the sums of 4 tiles (128 keys) in f16, then     F16 sums throughout
//                  added to the f32 outputs; heads of 256 and 512: f32 as above
//
// The order of every sum is also the kernel's own, so the fast mode's prompts are not the exact mode's bits
// (docs/modes.md); `attention_gives_the_bits_of_the_cpu` holds this kernel to the CPU's values within
// the rounding above. A token that sees nothing gets zeros, as on the CPU.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cuda/fattn-mma-f16.cuh flash_attn_ext_f16
//
// HEADS OF 512 (gemma-4's global layers): flash_pair, below, warps in pairs that each compute half of every score
// once. (First, 2026-12-11, flash<512, 256> computed every score twice, for each half of the outputs; before that,
// those layers went the exact way, every score written out: 0.76 of 1.60 s of a 16,328-token prompt of gemma-4-E2B.)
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
//     memory. D is 64, 80, 96, 128, 256 or 512. With `has_sinks` (gpt-oss), each head's sink sinks[h] joins the
//     softmax as one more logit with no value, after the keys (the order of kernels::softmax_with_sink's sum).

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define ROWS 64
#define THREADS 128
// -infinity, written out (no system headers here).
#define NEG_INF __int_as_float(0xff800000u)
// The largest |q.k| the f16 runs of the scores are trusted with (flash_regs's header; a run of that size is rounded
// to 8 at most, 2^-10 of it): a tile with a score of at least this, an infinity or NaN is computed again with f32 sums.
// The models measured have scores in the tens or low hundreds.
#define SCORE_LIMIT 8192.0f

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

// ldsm4 and ldsm4_trans from a shared-memory address already converted (shared_address), so that a loop's fixed
// offsets fold into the instruction: converting each address inside the loops (inline assembly the compiler cannot
// see through) cost more instructions than the products (flash_regs, Nsight Compute: 360 M integer and move
// instructions against 64 M mma).
static __device__ __forceinline__ void ldsm4_at(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
static __device__ __forceinline__ void ldsm4_trans_at(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// c += A B on the tensor cores: products of f16, sums in f32.
static __device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two floats rounded to f16 (to nearest), `lo` in the low half.
static __device__ __forceinline__ void mma_h(u32* c, const u32* a, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void add_halves(float* o, const u32* h) {
    float x0, x1, x2, x3;
    asm("{ .reg .f16 l, u; mov.b32 {l, u}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, u; }" : "=f"(x0), "=f"(x1) : "r"(h[0]));
    asm("{ .reg .f16 l, u; mov.b32 {l, u}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, u; }" : "=f"(x2), "=f"(x3) : "r"(h[1]));
    o[0] += x0;
    o[1] += x1;
    o[2] += x2;
    o[3] += x3;
}

// mma_h with C = 0.
static __device__ __forceinline__ void mma_h0(u32* c, const u32* a, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};"
        : "=r"(c[0]), "=r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0u));
}

// The f16 fragment `h` as f32 (mma's layout).
static __device__ __forceinline__ void set_halves(float* o, const u32* h) {
    asm("{ .reg .f16 l, u; mov.b32 {l, u}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, u; }" : "=f"(o[0]), "=f"(o[1]) : "r"(h[0]));
    asm("{ .reg .f16 l, u; mov.b32 {l, u}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, u; }" : "=f"(o[2]), "=f"(o[3]) : "r"(h[1]));
}

// Two pairs of halves multiplied, lane by lane (round to nearest).
static __device__ __forceinline__ u32 mul_halves(u32 a, u32 b) {
    u32 r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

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

// With KEEP a token sees only some of its run: of every 4 keys (block b is keys 4 b .. 4 b + 3) those whose bit is set, bit b % 32
// of keep[token * words + b / 32]. A tile no row of a warp sees any of is passed over.
template <int D, int DV, int KT, int ST, bool KEEP = false>
static __device__ __forceinline__ void flash(const float* q, const u16* kc, const u16* vc, const u32* range,
                                             float* out, u32 n, u32 n_head, u32 n_head_kv, float scale2,
                                             const float* sinks, u32 has_sinks, const u32* keep = 0, u32 words = 0) {
    static_assert(!KEEP || KT <= 32, "a tile's bits are in one word");
    constexpr int S = D + 8;    // a shared row of Q or K, in halves
    constexpr int SV = DV + 8;  // and of V
    extern __shared__ __align__(16) u16 smem[];
    u16* qs = smem;               // [ROWS][S]
    u16* ks0 = qs + ROWS * S;      // ST stages of [KT][S] keys,
    u16* vs0 = ks0 + ST * KT * S;  // and of [KT][SV] values
    const u32 vofs = blockIdx.z * DV;  // the first value of the head this block's outputs are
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
    const u32 k_lo = KEEP && bounds[0] < bounds[1] ? bounds[0] / KT * KT : bounds[0], k_hi = bounds[1];
    // The tiles every row of the warp sees whole need no mask (from the greatest lo to the least hi of its rows).
    u32 flo = row0 < units ? lo0 : 0u, fhi = row0 < units ? hi0 : 0xffffffffu;
    if (row1 < units) {
        flo = max(flo, lo1);
        fhi = min(fhi, hi1);
    }
    for (u32 o = 16; o > 0; o /= 2) {
        flo = max(flo, __shfl_xor_sync(0xffffffffu, flo, o));
        fhi = min(fhi, __shfl_xor_sync(0xffffffffu, fhi, o));
    }
    // Heads of 256 and 512 sum the scores in f16 runs of 32 values, the runs added in f32, as flash_regs does (its
    // header), with the same check for a run beyond f16's range. The weighted sums stay f32 here: f16 tile sums would
    // need DV / 4 more registers, which these heads do not have.
    constexpr bool RUNS = D >= 256;
    // Addresses once, so that the loops' offsets fold into the instructions (ldsm4_at's comment): the warp's Q
    // fragments, the lanes' key and value rows, stage 0.
    const u32 qa = shared_address(qs) + 2 * ((warp * 16 + (lane % 8) + 8 * ((lane / 8) % 2)) * S + 8 * (lane / 16));
    const u32 kla = shared_address(ks0) + 2 * (((lane % 8) + 8 * (lane / 16)) * S + 8 * ((lane / 8) % 2));
    const u32 vla = shared_address(vs0) + 2 * (((lane % 8) + 8 * ((lane / 8) % 2)) * SV + 8 * (lane / 16));

    float o[DV / 8][4];
#pragma unroll
    for (int j = 0; j < DV / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;

    // A tile's keys and values copied into stage b with cp.async, 16 bytes at a time (a row starts at a multiple
    // of 8 halves); rows past the block's keys are zeros, so that a weight of 0 meets a finite value. The next
    // tile is copied while one is computed: loaded and then waited for, a tile held up the block every time (with
    // heads of 256, Nsight: most of the time waiting on memory, 4 warps on a multiprocessor).
    auto load = [&](u32 k0, u32 b) {
        const u32 kn = min((u32)KT, k_hi - k0);
        if constexpr (THREADS % (D / 8) == 0 && THREADS % (DV / 8) == 0) {
            // A thread copies the same columns of rows cr, cr + RSTEP, ... of every tile: its bases once.
            constexpr u32 RK = THREADS / (D / 8), RV = THREADS / (DV / 8);
            const u32 crk = tid / (D / 8), xk = 8 * (tid % (D / 8)), crv = tid / (DV / 8), xv = 8 * (tid % (DV / 8));
            const u16* kg = kc + (u64)(k0 + crk) * kvw + (u64)kv * D + xk;
            const u16* vg = vc + (u64)(k0 + crv) * kvw + (u64)kv * D + vofs + xv;
            const u32 ksh = shared_address(ks0) + 2 * ((b * KT + crk) * S + xk);
            const u32 vsh = shared_address(vs0) + 2 * ((b * KT + crv) * SV + xv);
#pragma unroll
            for (u32 c = 0; c < KT * D / 8 / THREADS; c++) {
                const bool in = crk + c * RK < kn;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(ksh + 2 * c * RK * S),
                             "l"(in ? kg + (u64)(c * RK) * kvw : kc), "r"(in ? 16 : 0)
                             : "memory");
            }
#pragma unroll
            for (u32 c = 0; c < KT * DV / 8 / THREADS; c++) {
                const bool in = crv + c * RV < kn;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(vsh + 2 * c * RV * SV),
                             "l"(in ? vg + (u64)(c * RV) * kvw : vc), "r"(in ? 16 : 0)
                             : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else {
        for (u32 i = tid; i < KT * D / 8; i += THREADS) {
            u32 r = i / (D / 8), x = 8 * (i % (D / 8));
            bool in = r < kn;
            u64 at = in ? (u64)(k0 + r) * kvw + (u64)kv * D + x : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared_address(&ks0[(b * KT + r) * S + x])),
                         "l"(kc + at), "r"(in ? 16 : 0)
                         : "memory");
        }
        for (u32 i = tid; i < KT * DV / 8; i += THREADS) {
            u32 r = i / (DV / 8), x = 8 * (i % (DV / 8));
            bool in = r < kn;
            u64 at = in ? (u64)(k0 + r) * kvw + (u64)kv * D + vofs + x : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared_address(&vs0[(b * KT + r) * SV + x])),
                         "l"(vc + at), "r"(in ? 16 : 0)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        }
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
        const u32 ka = kla + 2 * stage * KT * S, va = vla + 2 * stage * KT * SV;
        if (k0 >= whi || k0 + kn <= wlo) continue;
        // The tile's blocks of 4 keys that the thread's two rows keep, and whether the warp's rows keep them all.
        constexpr u32 EVERY = KEEP ? (1u << (KT / 4)) - 1u : 0u;
        u32 kept0 = EVERY, kept1 = EVERY;
        bool whole = true;
        if (KEEP) {
            const u32 b = k0 / 4;
            kept0 = row0 < units ? (keep[(u64)(row0 / group) * words + b / 32] >> (b % 32)) & EVERY : 0u;
            kept1 = row1 < units ? (keep[(u64)(row1 / group) * words + b / 32] >> (b % 32)) & EVERY : 0u;
            if (!__any_sync(0xffffffffu, (kept0 | kept1) != 0u)) continue;
            whole = __all_sync(0xffffffffu, kept0 == EVERY && kept1 == EVERY);
        }

        // S = Q K^T for the warp's 16 rows and the tile's KT keys.
        float s[KT / 8][4];
        auto scores32 = [&]() {
#pragma unroll
            for (int j = 0; j < KT / 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < D; kk += 16) {
                u32 a[4];
                ldsm4_at(a, qa + 2 * kk);
#pragma unroll
                for (int j = 0; j < KT / 8; j += 2) {
                    u32 b[4];
                    ldsm4_at(b, ka + 2 * (j * 8 * S + kk));
                    mma(s[j], a, b[0], b[1]);
                    mma(s[j + 1], a, b[2], b[3]);
                }
            }
        };
        if constexpr (RUNS) {
            u32 hc[KT / 8][2];
#pragma unroll
            for (int kk = 0; kk < D; kk += 16) {
                u32 a[4];
                ldsm4_at(a, qa + 2 * kk);
#pragma unroll
                for (int j = 0; j < KT / 8; j += 2) {
                    u32 b[4];
                    ldsm4_at(b, ka + 2 * (j * 8 * S + kk));
                    if ((kk / 16) % 2 == 0) {
                        mma_h0(hc[j], a, b[0], b[1]);
                        mma_h0(hc[j + 1], a, b[2], b[3]);
                    } else {
                        mma_h(hc[j], a, b[0], b[1]);
                        mma_h(hc[j + 1], a, b[2], b[3]);
                    }
                }
                if ((kk / 16) % 2 == 1) {
#pragma unroll
                    for (int j = 0; j < KT / 8; j++) {
                        if (kk / 16 == 1) {
                            set_halves(s[j], hc[j]);
                        } else {
                            add_halves(s[j], hc[j]);
                        }
                    }
                }
            }
            bool bad = false;
#pragma unroll
            for (int j = 0; j < KT / 8; j++)
                bad |= !(fabsf(s[j][0]) < SCORE_LIMIT) || !(fabsf(s[j][1]) < SCORE_LIMIT) ||
                       !(fabsf(s[j][2]) < SCORE_LIMIT) || !(fabsf(s[j][3]) < SCORE_LIMIT);
            if (__any_sync(0xffffffffu, bad)) scores32();
        } else {
            scores32();
        }
        // Scaled to base 2, masked (only where some row of the warp does not see the whole tile), and the rows' new
        // maxima (the 4 threads of a row agree).
        float mx0 = m0, mx1 = m1;
        if (whole && k0 >= flo && k0 + KT <= fhi) {
#pragma unroll
            for (int j = 0; j < KT / 8; j++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    s[j][e] *= scale2;
                    s[j][2 + e] *= scale2;
                    mx0 = fmaxf(mx0, s[j][e]);
                    mx1 = fmaxf(mx1, s[j][2 + e]);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < KT / 8; j++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    u32 key = k0 + 8 * j + 2 * t + e;
                    const u32 bit = (key - k0) / 4;
                    const bool sees0 = !KEEP || ((kept0 >> bit) & 1u), sees1 = !KEEP || ((kept1 >> bit) & 1u);
                    float v0 = key >= lo0 && key < hi0 && sees0 ? s[j][e] * scale2 : NEG_INF;
                    float v1 = key >= lo1 && key < hi1 && sees1 ? s[j][2 + e] * scale2 : NEG_INF;
                    s[j][e] = v0;
                    s[j][2 + e] = v1;
                    mx0 = fmaxf(mx0, v0);
                    mx1 = fmaxf(mx1, v1);
                }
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
        // Multiplying by 1 changes nothing: the outputs are rescaled only where some row of the warp has a new
        // maximum (keep is then below 1), the same values with far fewer multiplications (they were 90 M
        // instructions of a launch of heads of 512).
        if (__any_sync(0xffffffffu, keep0 != 1.0f || keep1 != 1.0f)) {
#pragma unroll
            for (int j = 0; j < DV / 8; j++) {
                o[j][0] *= keep0;
                o[j][1] *= keep0;
                o[j][2] *= keep1;
                o[j][3] *= keep1;
            }
        }
        // O += P V: P's fragments are S's (header), V's come transposed from its rows.
#pragma unroll
        for (int kk = 0; kk < KT; kk += 16) {
            const int c = kk / 8;
            u32 a[4] = {halves(s[c][0], s[c][1]), halves(s[c][2], s[c][3]), halves(s[c + 1][0], s[c + 1][1]),
                        halves(s[c + 1][2], s[c + 1][3])};
#pragma unroll
            for (int j = 0; j < DV / 8; j += 2) {
                u32 b[4];
                ldsm4_trans_at(b, va + 2 * (kk * SV + j * 8));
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
        float* dst = out + ((u64)(row0 / group) * n_head + kv * group + row0 % group) * D + vofs;
#pragma unroll
        for (int j = 0; j < DV / 8; j++) {
            dst[8 * j + 2 * t] = o[j][0] * r0;
            dst[8 * j + 2 * t + 1] = o[j][1] * r0;
        }
    }
    if (row1 < units) {
        float* dst = out + ((u64)(row1 / group) * n_head + kv * group + row1 % group) * D + vofs;
#pragma unroll
        for (int j = 0; j < DV / 8; j++) {
            dst[8 * j + 2 * t] = o[j][2] * r1;
            dst[8 * j + 2 * t + 1] = o[j][3] * r1;
        }
    }
}

// ---- heads of 64 to 128: Q in registers, two blocks a multiprocessor, the next tile's scores ahead -------------
//
// flash_regs<D, KT, W> computes what flash<D, D, KT, ST> does, for heads small enough that a warp keeps its 16 rows of
// Q as mma fragments in registers (D / 16 x 4 = 32 registers for 128); W warps a block. Built for heads of 128 (Llama,
// Qwen, Mistral, Phi-4), 2026-12-11, measured step by step on an RTX 5060 Ti. flash<128> held 87 KB of shared memory
// (Q and two stages of 64 keys), so
// one block of 4 warps a multiprocessor: the tensor pipe busy 56% of the cycles (llama.cpp's kernel: 79%) and every
// product summed in f32, at half the tensor cores' rate. Here, each step kept for its measurement (Llama-3.1-8B
// Q4_K_M, a prompt of 16,328 tokens, tokens/s; llama.cpp 2,926):                                    2,390 before
//
//   - Q passes through shared memory once, into registers; shared memory then holds two stages of KT = 32 keys and
//     values, 35 KB: two blocks a multiprocessor (__launch_bounds__(128, 2)). Keys run a tile ahead of values: while
//     this tile's softmax and P V are computed, the next tile's scores are (independent instructions, interleaved by
//     the compiler). Keys are copied two tiles ahead, values one, in separate groups. The f32 outputs are rescaled
//     only when a row's maximum grows, and a tile every row of the warp sees whole is not masked.           2,572
//   - P V summed in f16 over 4 tiles, then added to the f32 outputs (a tile's sum is at most KT weights of 1 or less
//     times a value; llama.cpp keeps its whole sum in f16).                                               2,632
//   - Every shared-memory and global address computed once (ldsm4_at): the loops' offsets fold into the
//     instructions. Before, 360 M integer and move instructions ran beside 64 M mma in one launch.          2,725
//   - Scores in f16 runs of 32 values, added in f32 (QRUN); a tile with a score of SCORE_LIMIT or more, an infinity or
//     NaN (a run beyond f16's range, or large enough to lose much to rounding) is caught after each tile and its
//     scores computed again with f32 sums (test: flash_scores_beyond_f16_take_f32). KL divergence from the exact mode on WikiText-2 (the last 512 of 8,192
//     tokens, Llama; of 1,024, Phi-4-mini): 1.169e-3 and 6.234e-3, against 1.169e-3 and 6.219e-3 with f32 sums.
//     Tried and dropped: Q scaled down before its rounding (by kq_scale * log2(e), or by 1/8), to give the runs
//     room: 2 to 5% more KL on Llama, 4 to 10% on Phi-4-mini; and the scale folded into the exp's multiply-add
//     (exp2(s * c - m * c)): 7% more on Phi-4-mini. So the scores are scaled first, as before.             2,800
//
// Tried and dropped as well: blocks of 8 warps, tiles of 16, 48 or 64 keys, one stage (all slower); f16 P V summed
// every tile or every 2 (1 to 2% slower than every 4).
//
// Copies, as groups in commit order: before the loop K0 + V0, K1, V1; in round i, K(i + 2) after the first barrier
// (K(i) is no longer read: its scores were computed in round i - 1) and V(i + 2) after the second (V(i) is done).
// At the first barrier of round i the newest group is V(i + 1), so waiting for all but one gives K(i + 1) and V(i).
template <int D, int DV, int KT, int W>
static __device__ __forceinline__ void flash_regs(const float* q, const u16* kc, const u16* vc, const u32* range,
                                                  float* out, u32 n, u32 n_head, u32 n_head_kv, float scale2,
                                                  const float* sinks, u32 has_sinks) {
    constexpr int S = D + 8, SV = DV + 8;  // a shared row of keys (and Q), and of values, in halves
    constexpr int NROWS = 16 * W, NTH = 32 * W;  // W warps of 16 rows each
    // The scores' f16 runs of QRUN steps of 16 values, and the tiles of P V summed in f16 before they are added to o
    // (header: measured, and why they are safe).
    constexpr int QRUN = 2, FOLD = 4;
    extern __shared__ __align__(16) u16 smem[];
    u16* ks0 = smem;           // 2 stages of [KT][S] keys,
    u16* vs0 = smem + 2 * KT * S;  // and of [KT][SV] values
    __shared__ u32 bounds[2];
    const u32 group = n_head / n_head_kv, kv = blockIdx.y, kvw = n_head_kv * D;
    const u32 first = blockIdx.x * NROWS, units = n * group;
    const u32 tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    // The scores are q.k; c turns them into base-2 logits inside each exp (a fused multiply-add), and m is kept in
    // the scores' units. (Q scaled down before its rounding, by kq_scale * log2(e) or by 1/8, to give the f16 runs
    // room, cost accuracy: the KL divergence from the exact mode rose 2 to 5% on Llama-3.1-8B and 4 to 10% on
    // Phi-4-mini. An overflowing run is caught below instead.)
    const float c = scale2;

    // The block's queries, rounded to f16, through shared memory into each warp's fragments.
    u16* qs = smem;  // NROWS rows of S: within the stages' memory, or the launch gives that much (graph.rs)
    for (u32 i = tid; i < NROWS * D / 2; i += NTH) {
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
    u32 qf[D / 16][4];
#pragma unroll
    for (int kk = 0; kk < D; kk += 16)
        ldsm4(qf[kk / 16], &qs[(warp * 16 + (lane % 8) + 8 * ((lane / 8) % 2)) * S + kk + 8 * (lane / 16)]);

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
    u32 wlo = min(lo0 < hi0 ? lo0 : 0xffffffffu, lo1 < hi1 ? lo1 : 0xffffffffu);
    u32 whi = max(lo0 < hi0 ? hi0 : 0u, lo1 < hi1 ? hi1 : 0u);
    u32 flo = row0 < units ? lo0 : 0u, fhi = row0 < units ? hi0 : 0xffffffffu;
    if (row1 < units) {
        flo = max(flo, lo1);
        fhi = min(fhi, hi1);
    }
    for (u32 o = 16; o > 0; o /= 2) {
        wlo = min(wlo, __shfl_xor_sync(0xffffffffu, wlo, o));
        whi = max(whi, __shfl_xor_sync(0xffffffffu, whi, o));
        flo = max(flo, __shfl_xor_sync(0xffffffffu, flo, o));
        fhi = min(fhi, __shfl_xor_sync(0xffffffffu, fhi, o));
    }
    if (lane == 0 && wlo < whi) {
        atomicMin(&bounds[0], wlo);
        atomicMax(&bounds[1], whi);
    }
    // Also: every warp has its Q fragments before the stages' copies overwrite qs.
    __syncthreads();
    const u32 k_lo = bounds[0], k_hi = bounds[1];

    float o[DV / 8][4];
#pragma unroll
    for (int j = 0; j < DV / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;
    // The f16 sums of the last FOLD tiles' P V, not yet added to o.
    u32 h[DV / 8][2];
#pragma unroll
    for (int j = 0; j < DV / 8; j++) h[j][0] = h[j][1] = 0u;
    int pending = 0;

    // Tile k0's keys (or values) into stage b, 16 bytes at a time; rows past the block's keys are zeros. A tile past
    // k_hi copies nothing; its group is committed all the same, so the counting above holds.
    // A thread copies the same columns of rows cr, cr + RSTEP, ... of every tile: its addresses once.
    static_assert(NTH % (D / 8) == 0 && NTH % (DV / 8) == 0, "a thread's columns are the same in every round of copies");
    constexpr u32 RK = NTH / (D / 8), RV = NTH / (DV / 8);  // the rows a round of copies takes
    const u32 crk = tid / (D / 8), xk = 8 * (tid % (D / 8)), crv = tid / (DV / 8), xv = 8 * (tid % (DV / 8));
    const u16* kg = kc + (u64)crk * kvw + (u64)kv * D + xk;
    const u16* vg = vc + (u64)crv * kvw + (u64)kv * D + xv;
    const u32 ksh = shared_address(ks0) + 2 * (crk * S + xk), vsh = shared_address(vs0) + 2 * (crv * SV + xv);
    // One row of a tile: row `row` from `src`, or zeros past the block's keys; nothing past the tile, whose rows need not
    // be whole rounds of copies.
    auto load_keys = [&](u32 k0, u32 b) {
        if (k0 < k_hi) {
            const u32 kn = min((u32)KT, k_hi - k0);
            const u16* src = kg + (u64)k0 * kvw;
#pragma unroll
            for (u32 c = 0; c < (KT + RK - 1) / RK; c++) {
                const u32 row = crk + c * RK;
                if (KT % RK != 0 && row >= KT) break;
                const bool in = row < kn;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(ksh + 2 * (b * KT + c * RK) * S),
                             "l"(in ? src + (u64)(c * RK) * kvw : kg), "r"(in ? 16 : 0)
                             : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto load_values = [&](u32 k0, u32 b) {
        if (k0 < k_hi) {
            const u32 kn = min((u32)KT, k_hi - k0);
            const u16* src = vg + (u64)k0 * kvw;
#pragma unroll
            for (u32 c = 0; c < (KT + RV - 1) / RV; c++) {
                const u32 row = crv + c * RV;
                if (KT % RV != 0 && row >= KT) break;
                const bool in = row < kn;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(vsh + 2 * (b * KT + c * RV) * SV),
                             "l"(in ? src + (u64)(c * RV) * kvw : vg), "r"(in ? 16 : 0)
                             : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // The lanes' ldmatrix addresses of key and value tiles, stage 0, before the fixed offsets.
    const u32 kld = shared_address(ks0) + 2 * (((lane % 8) + 8 * (lane / 16)) * S + 8 * ((lane / 8) % 2));
    const u32 vld = shared_address(vs0) + 2 * (((lane % 8) + 8 * ((lane / 8) % 2)) * SV + 8 * (lane / 16));
    // S = Q K^T of stage b's keys for the warp's 16 rows.
    auto scores = [&](float (*sc)[4], u32 b) {
        const u32 ka = kld + 2 * b * KT * S;
        // Each run of QRUN steps (32 values) summed in f16, the runs added in f32.
        u32 hc[KT / 8][2];
#pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
#pragma unroll
            for (int j = 0; j < KT / 8; j += 2) {
                u32 bf[4];
                ldsm4_at(bf, ka + 2 * (j * 8 * S + kk));
                if ((kk / 16) % QRUN == 0) {
                    mma_h0(hc[j], qf[kk / 16], bf[0], bf[1]);
                    mma_h0(hc[j + 1], qf[kk / 16], bf[2], bf[3]);
                } else {
                    mma_h(hc[j], qf[kk / 16], bf[0], bf[1]);
                    mma_h(hc[j + 1], qf[kk / 16], bf[2], bf[3]);
                }
            }
            if ((kk / 16) % QRUN == QRUN - 1) {
#pragma unroll
                for (int j = 0; j < KT / 8; j++) {
                    if (kk / 16 == QRUN - 1) {
                        set_halves(sc[j], hc[j]);
                    } else {
                        add_halves(sc[j], hc[j]);
                    }
                }
            }
        }
        // A run beyond f16's range gives an infinity (or, two of them meeting, NaN), and a large one loses too much to
        // rounding: a tile with a score of SCORE_LIMIT or more, an infinity or NaN (for which |x| < limit is false) is
        // computed again with f32 sums.
        bool bad = false;
#pragma unroll
        for (int j = 0; j < KT / 8; j++)
            bad |= !(fabsf(sc[j][0]) < SCORE_LIMIT) || !(fabsf(sc[j][1]) < SCORE_LIMIT) ||
                   !(fabsf(sc[j][2]) < SCORE_LIMIT) || !(fabsf(sc[j][3]) < SCORE_LIMIT);
        if (__any_sync(0xffffffffu, bad)) {
#pragma unroll
            for (int j = 0; j < KT / 8; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < D; kk += 16) {
#pragma unroll
                for (int j = 0; j < KT / 8; j += 2) {
                    u32 bf[4];
                    ldsm4_at(bf, ka + 2 * (j * 8 * S + kk));
                    mma(sc[j], qf[kk / 16], bf[0], bf[1]);
                    mma(sc[j + 1], qf[kk / 16], bf[2], bf[3]);
                }
            }
        }
    };
    const auto sees = [&](u32 k0) { return k0 < whi && k0 + KT > wlo; };

    if (k_lo < k_hi) {
        load_keys(k_lo, 0);
        load_values(k_lo, 0);  // K0 and V0 as two groups (the counting needs no more than "all but one")
        load_keys(k_lo + KT, 1);
        load_values(k_lo + KT, 1);
        asm volatile("cp.async.wait_group 2;" ::: "memory");  // K0 and V0
        __syncthreads();
    }
    float sa[KT / 8][4], sb[KT / 8][4];
    if (k_lo < k_hi && sees(k_lo)) scores(sa, 0);
    // One round: tile k0 of stage `stage`, whose scores are in s, and the next tile's scores into sn. The rounds go in
    // pairs with s and sn swapping roles, so that no scores are copied.
    auto round = [&](float (*s)[4], float (*sn)[4], u32 k0, u32 stage) {
        const u32 next = k0 + KT;
        // K of the next tile and V of this one have arrived; and everyone is past the round before.
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        load_keys(next + KT, stage);  // K two tiles ahead, into the stage whose keys are done
        const bool here = sees(k0);
        if (next < k_hi && sees(next)) scores(sn, stage ^ 1u);
        if (here) {
            float mx0 = m0, mx1 = m1;
            const bool full = k0 >= flo && k0 + KT <= fhi;
            if (full) {
#pragma unroll
                for (int j = 0; j < KT / 8; j++) {
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        s[j][e] *= c;
                        s[j][2 + e] *= c;
                        mx0 = fmaxf(mx0, s[j][e]);
                        mx1 = fmaxf(mx1, s[j][2 + e]);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < KT / 8; j++) {
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        u32 key = k0 + 8 * j + 2 * t + e;
                        float v0 = key >= lo0 && key < hi0 ? s[j][e] * c : NEG_INF;
                        float v1 = key >= lo1 && key < hi1 ? s[j][2 + e] * c : NEG_INF;
                        s[j][e] = v0;
                        s[j][2 + e] = v1;
                        mx0 = fmaxf(mx0, v0);
                        mx1 = fmaxf(mx1, v1);
                    }
                }
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            // The outputs are rescaled only where some row of the warp has a new maximum.
            if (__any_sync(0xffffffffu, mx0 > m0 || mx1 > m1)) {
                const float keep0 = mx0 == NEG_INF ? 1.0f : exp2_fast(m0 - mx0);
                const float keep1 = mx1 == NEG_INF ? 1.0f : exp2_fast(m1 - mx1);
                l0 *= keep0;
                l1 *= keep1;
#pragma unroll
                for (int j = 0; j < DV / 8; j++) {
                    o[j][0] *= keep0;
                    o[j][1] *= keep0;
                    o[j][2] *= keep1;
                    o[j][3] *= keep1;
                }
                if (pending) {
                    const u32 k0h = halves(keep0, keep0), k1h = halves(keep1, keep1);
#pragma unroll
                    for (int j = 0; j < DV / 8; j++) {
                        h[j][0] = mul_halves(h[j][0], k0h);
                        h[j][1] = mul_halves(h[j][1], k1h);
                    }
                }
                m0 = mx0;
                m1 = mx1;
            }
            // The weights as P's fragments. A masked score of a row that has seen nothing yet would give
            // exp2(-inf - -inf), NaN: only masked tiles look for it (a whole tile's rows have all seen keys).
            u32 a[KT / 16][4];
            auto weights = [&](bool masked) {
#pragma unroll
                for (int c2 = 0; c2 < KT / 8; c2 += 2) {
                    float p[2][4];
#pragma unroll
                    for (int x = 0; x < 2; x++) {
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            p[x][e] = masked && s[c2 + x][e] == NEG_INF ? 0.0f : exp2_fast(s[c2 + x][e] - m0);
                            p[x][2 + e] =
                                masked && s[c2 + x][2 + e] == NEG_INF ? 0.0f : exp2_fast(s[c2 + x][2 + e] - m1);
                            l0 += p[x][e];
                            l1 += p[x][2 + e];
                        }
                    }
                    a[c2 / 2][0] = halves(p[0][0], p[0][1]);
                    a[c2 / 2][1] = halves(p[0][2], p[0][3]);
                    a[c2 / 2][2] = halves(p[1][0], p[1][1]);
                    a[c2 / 2][3] = halves(p[1][2], p[1][3]);
                }
            };
            if (full) {
                weights(false);
            } else {
                weights(true);
            }
            // O += P V, the sums of FOLD tiles in f16, then added to the f32 outputs.
            const u32 va = vld + 2 * stage * KT * SV;
#pragma unroll
            for (int kk = 0; kk < KT; kk += 16) {
#pragma unroll
                for (int j = 0; j < DV / 8; j += 2) {
                    u32 bf[4];
                    ldsm4_trans_at(bf, va + 2 * (kk * SV + j * 8));
                    mma_h(h[j], a[kk / 16], bf[0], bf[1]);
                    mma_h(h[j + 1], a[kk / 16], bf[2], bf[3]);
                }
            }
            if (++pending == FOLD) {
#pragma unroll
                for (int j = 0; j < DV / 8; j++) {
                    add_halves(o[j], h[j]);
                    h[j][0] = h[j][1] = 0u;
                }
                pending = 0;
            }
        }
        // Everyone is done with this tile's values before the stage takes the tile after next.
        __syncthreads();
        load_values(next + KT, stage);
    };
    for (u32 k0 = k_lo; k0 < k_hi; k0 += 2 * KT) {
        round(sa, sb, k0, 0);
        if (k0 + KT < k_hi) round(sb, sa, k0 + KT, 1);
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    if (pending) {
#pragma unroll
        for (int j = 0; j < DV / 8; j++) add_halves(o[j], h[j]);
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float k0s = 1.0f, k1s = 1.0f;
    if (has_sinks) {
        const float log2e = 1.4426950408889634f;
        float sk0 = row0 < units ? sinks[kv * group + row0 % group] * log2e : NEG_INF;
        float sk1 = row1 < units ? sinks[kv * group + row1 % group] * log2e : NEG_INF;
        float n0 = fmaxf(m0, sk0), n1 = fmaxf(m1, sk1);
        k0s = m0 == NEG_INF ? 0.0f : exp2_fast(m0 - n0);
        k1s = m1 == NEG_INF ? 0.0f : exp2_fast(m1 - n1);
        l0 = l0 * k0s + (sk0 == NEG_INF ? 0.0f : exp2_fast(sk0 - n0));
        l1 = l1 * k1s + (sk1 == NEG_INF ? 0.0f : exp2_fast(sk1 - n1));
    }
    const float r0 = l0 > 0.0f ? k0s / l0 : 0.0f, r1 = l1 > 0.0f ? k1s / l1 : 0.0f;
    if (row0 < units) {
        float* dst = out + ((u64)(row0 / group) * n_head + kv * group + row0 % group) * DV;
#pragma unroll
        for (int j = 0; j < DV / 8; j++) {
            dst[8 * j + 2 * t] = o[j][0] * r0;
            dst[8 * j + 2 * t + 1] = o[j][1] * r0;
        }
    }
    if (row1 < units) {
        float* dst = out + ((u64)(row1 / group) * n_head + kv * group + row1 % group) * DV;
#pragma unroll
        for (int j = 0; j < DV / 8; j++) {
            dst[8 * j + 2 * t] = o[j][2] * r1;
            dst[8 * j + 2 * t + 1] = o[j][3] * r1;
        }
    }
}

#define FLASH_REGS(D, KT, W, BLOCKS)                                                                             \
    extern "C" __global__ void __launch_bounds__(32 * W, BLOCKS)                                                \
        attention_flash_d##D(const float* q, const u16* kc, const u16* vc, const u32* range, float* out, u32 n, \
                             u32 n_head, u32 n_head_kv, float scale2, const float* sinks, u32 has_sinks) {      \
        flash_regs<D, D, KT, W>(q, kc, vc, range, out, n, n_head, n_head_kv, scale2, sinks, has_sinks);           \
    }


// ---- heads of 512 (gemma-4's global layers): warps in pairs, each half of the scores once ----------------------
//
// flash_pair<KT> computes what flash<512, 256, KT, 1> did, without its double work: there each block computed all 512
// values of every score, for one half of the outputs (grid z 2), so every score was computed twice; and Q (64 rows of
// 512) filled shared memory, one block of 4 warps a multiprocessor. Here a block has 8 warps in 4 pairs; the two warps
// of a pair take the same 16 rows, warp h of the pair (h = warp / 4) the values 256 h .. 256 h + 255 of Q and K for
// the scores and of V for the outputs. A warp keeps its half of its rows' Q in registers (16 x 64 halves: 64
// registers); shared memory holds two stages of KT keys and values (all 512 values of each), Q only while it is staged.
//
// Each warp computes its half of the scores (f16 runs of 32 values added in f32, as flash_regs) and puts it in shared
// memory; after the pair's own barrier (bar.sync 1 + row group, 64 threads), each adds the two halves as half 0 + half 1,
// so both warps hold the same scores to the bit and agree on everything after them (maxima, weights, the f32
// fallback). Then each warp adds P V for its 256 outputs (f32 sums: its 128 outputs a thread leave no registers for
// f16 tile sums). The exchange alternates between two buffers by tile, so one barrier a tile serves.
//
// Measured (gemma-4-E2B Q5_K_M, RTX 5060 Ti, tokens/s, against flash<512, 256> with the same score runs): prompts of
// 7,294 tokens 18,307 -> 19,827, 14,674: 15,602 -> 17,704, 29,434: 10,968 -> 14,334 (llama.cpp 21,680, 18,767,
// 14,453). The KL divergence from the exact mode moved within what two such kernels give (they differ only in how
// sixteen runs are grouped in their sum): median 0.0027 -> 0.0024 and 0.0063 -> 0.0065 on two stretches of 16,384
// tokens of WikiText-2, the 90th percentile 0.117 -> 0.122 and 0.108 -> 0.114.
template <int D, int DV, bool LATENT, int KT, int PAIRS = 4, bool PART = false>
static __device__ __forceinline__ void flash_pair(const float* q, const u16* kc, const u16* vc, const u32* range,
                                                  float* out, u32 n, u32 n_head, u32 n_head_kv, float scale2,
                                                  const float* sinks, u32 has_sinks, u32 parts = 1, u32 span = 0) {
    constexpr int H = D / 2, HV = DV / 2, S = D + 8, NROWS = 16 * PAIRS, NTH = 64 * PAIRS, ST = 2;
    constexpr int VAT = LATENT ? D - DV : 0;  // where the values begin in their shared rows
    constexpr int XS = 32 * (KT / 8) * 4;  // a warp's half of its scores, in floats
    extern __shared__ __align__(16) u16 smem[];
    u16* ks0 = smem;                // ST stages of [KT][S] keys,
    u16* vs0 = LATENT ? ks0 : smem + ST * KT * S;  // and of values: the same rows, where a key holds its value
    float* xs = (float*)(smem + (LATENT ? 1 : 2) * ST * KT * S);  // [2][2 PAIRS warps][XS] the halves of the scores
    __shared__ u32 bounds[2];
    const u32 group = n_head / n_head_kv, kv = blockIdx.y, kvw = n_head_kv * D;
    const u32 first = blockIdx.x * NROWS, units = n * group;
    const u32 tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const u32 rg = warp % PAIRS, h = warp / PAIRS, partner = warp < PAIRS ? warp + PAIRS : warp - PAIRS;

    // The block's queries, rounded to f16, through shared memory into each warp's fragments of its half.
    u16* qs = smem;
    for (u32 i = tid; i < NROWS * D / 2; i += NTH) {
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
    u32 qf[H / 16][4];
    {
        const u32 qa = shared_address(qs) + 2 * ((rg * 16 + (lane % 8) + 8 * ((lane / 8) % 2)) * S + h * H + 8 * (lane / 16));
#pragma unroll
        for (int kk = 0; kk < H; kk += 16) ldsm4_at(qf[kk / 16], qa + 2 * kk);
    }

    const u32 row0 = first + rg * 16 + g, row1 = row0 + 8;
    u32 lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
    if (row0 < units) {
        lo0 = range[2 * (row0 / group)];
        hi0 = range[2 * (row0 / group) + 1];
    }
    if (row1 < units) {
        lo1 = range[2 * (row1 / group)];
        hi1 = range[2 * (row1 / group) + 1];
    }
    u32 wlo = min(lo0 < hi0 ? lo0 : 0xffffffffu, lo1 < hi1 ? lo1 : 0xffffffffu);
    u32 whi = max(lo0 < hi0 ? hi0 : 0u, lo1 < hi1 ? hi1 : 0u);
    u32 flo = row0 < units ? lo0 : 0u, fhi = row0 < units ? hi0 : 0xffffffffu;
    if (row1 < units) {
        flo = max(flo, lo1);
        fhi = min(fhi, hi1);
    }
    for (u32 o = 16; o > 0; o /= 2) {
        wlo = min(wlo, __shfl_xor_sync(0xffffffffu, wlo, o));
        whi = max(whi, __shfl_xor_sync(0xffffffffu, whi, o));
        flo = max(flo, __shfl_xor_sync(0xffffffffu, flo, o));
        fhi = min(fhi, __shfl_xor_sync(0xffffffffu, fhi, o));
    }
    if (lane == 0 && wlo < whi) {
        atomicMin(&bounds[0], wlo);
        atomicMax(&bounds[1], whi);
    }
    // Also: every warp has its Q fragments before the stages' copies overwrite qs.
    __syncthreads();
    // With PART a block takes `span` of the keys, the blockIdx.z-th run of them.
    const u32 k_lo = PART && bounds[0] < bounds[1] ? bounds[0] + blockIdx.z * span : bounds[0];
    const u32 k_hi = PART ? min(bounds[1], k_lo + span) : bounds[1];

    float o[HV / 8][4];
#pragma unroll
    for (int j = 0; j < HV / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;

    // Copies: a thread takes the same columns of rows cr, cr + RSTEP, ... of every tile, keys and values alike, where a
    // row is a divisor of the block's threads; else (576) the pieces of a tile one after another.
    auto piece = [&](const u16* from, u16* to, u32 k0, u32 b, u32 kn, u32 row, u32 x) {
        const bool in = row < kn;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(shared_address(to) + 2 * ((b * KT + row) * S + x)),
                     "l"(in ? from + (u64)(k0 + row) * kvw + (u64)kv * D + x : from), "r"(in ? 16 : 0)
                     : "memory");
    };
    auto load = [&](u32 k0, u32 b) {
        const u32 kn = min((u32)KT, k_hi - k0);
        if constexpr (NTH % (D / 8) == 0) {
            constexpr u32 RSTEP = NTH / (D / 8), COPIES = KT * D / 8 / NTH;
            static_assert(COPIES * NTH == KT * D / 8, "whole rounds of copies");
            const u32 cr = tid / (D / 8), x0 = 8 * (tid % (D / 8));
#pragma unroll
            for (u32 c = 0; c < COPIES; c++) {
                piece(kc, ks0, k0, b, kn, cr + c * RSTEP, x0);
                if (!LATENT) piece(vc, vs0, k0, b, kn, cr + c * RSTEP, x0);
            }
        } else {
#pragma unroll
            for (u32 c = 0; c < (KT * D / 8 + NTH - 1) / NTH; c++) {
                const u32 i = tid + c * NTH;
                if (i >= KT * D / 8) break;
                piece(kc, ks0, k0, b, kn, i / (D / 8), 8 * (i % (D / 8)));
                if (!LATENT) piece(vc, vs0, k0, b, kn, i / (D / 8), 8 * (i % (D / 8)));
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // The lanes' ldmatrix addresses, stage 0: keys from value h * H on, values from h * H on.
    const u32 kla = shared_address(ks0) + 2 * (((lane % 8) + 8 * (lane / 16)) * S + h * H + 8 * ((lane / 8) % 2));
    const u32 vla = shared_address(vs0) + 2 * (((lane % 8) + 8 * ((lane / 8) % 2)) * S + VAT + h * HV + 8 * (lane / 16));
    auto pair_barrier = [&]() { asm volatile("bar.sync %0, 64;" ::"r"(1 + rg) : "memory"); };

    if (k_lo < k_hi) load(k_lo, 0);
    u32 stage = 0, parity = 0;
    for (u32 k0 = k_lo; k0 < k_hi; k0 += KT, stage ^= 1u) {
        const u32 kn = min((u32)KT, k_hi - k0);
        // This tile arrived; everyone is done with the other stage (computed in the round before).
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k0 + KT < k_hi) load(k0 + KT, stage ^ 1u);
        if (k0 >= whi || k0 + kn <= wlo) continue;  // both warps of a pair have the same rows: both go on, or neither
        const u32 ka = kla + 2 * stage * KT * S, va = vla + 2 * stage * KT * S;

        // This warp's half of the scores; with `exact`, f32 sums (the fallback).
        float s[KT / 8][4];
        auto half_scores = [&](bool exact) {
            if (exact) {
#pragma unroll
                for (int j = 0; j < KT / 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
#pragma unroll
                for (int kk = 0; kk < H; kk += 16) {
#pragma unroll
                    for (int j = 0; j < KT / 8; j += 2) {
                        u32 b[4];
                        ldsm4_at(b, ka + 2 * (j * 8 * S + kk));
                        mma(s[j], qf[kk / 16], b[0], b[1]);
                        mma(s[j + 1], qf[kk / 16], b[2], b[3]);
                    }
                }
                return;
            }
            u32 hc[KT / 8][2];
#pragma unroll
            for (int kk = 0; kk < H; kk += 16) {
#pragma unroll
                for (int j = 0; j < KT / 8; j += 2) {
                    u32 b[4];
                    ldsm4_at(b, ka + 2 * (j * 8 * S + kk));
                    if ((kk / 16) % 2 == 0) {
                        mma_h0(hc[j], qf[kk / 16], b[0], b[1]);
                        mma_h0(hc[j + 1], qf[kk / 16], b[2], b[3]);
                    } else {
                        mma_h(hc[j], qf[kk / 16], b[0], b[1]);
                        mma_h(hc[j + 1], qf[kk / 16], b[2], b[3]);
                    }
                }
                if ((kk / 16) % 2 == 1) {
#pragma unroll
                    for (int j = 0; j < KT / 8; j++) {
                        if (kk / 16 == 1) {
                            set_halves(s[j], hc[j]);
                        } else {
                            add_halves(s[j], hc[j]);
                        }
                    }
                }
            }
        };
        // The pair's halves exchanged, then added as half 0 + half 1 in both warps.
        auto exchange = [&]() {
            float* mine = xs + (parity * 2 * PAIRS + warp) * XS + lane;
            const float* theirs = xs + (parity * 2 * PAIRS + partner) * XS + lane;
#pragma unroll
            for (int j = 0; j < KT / 8; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) mine[32 * (4 * j + e)] = s[j][e];
            pair_barrier();
#pragma unroll
            for (int j = 0; j < KT / 8; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float other = theirs[32 * (4 * j + e)];
                    s[j][e] = h == 0 ? s[j][e] + other : other + s[j][e];
                }
            parity ^= 1u;
        };
        half_scores(false);
        exchange();
        bool bad = false;
#pragma unroll
        for (int j = 0; j < KT / 8; j++)
            bad |= !(fabsf(s[j][0]) < SCORE_LIMIT) || !(fabsf(s[j][1]) < SCORE_LIMIT) ||
                   !(fabsf(s[j][2]) < SCORE_LIMIT) || !(fabsf(s[j][3]) < SCORE_LIMIT);
        if (__any_sync(0xffffffffu, bad)) {  // the same scores in both warps: both take it, or neither
            half_scores(true);
            exchange();
        }

        float mx0 = m0, mx1 = m1;
        if (k0 >= flo && k0 + KT <= fhi) {
#pragma unroll
            for (int j = 0; j < KT / 8; j++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    s[j][e] *= scale2;
                    s[j][2 + e] *= scale2;
                    mx0 = fmaxf(mx0, s[j][e]);
                    mx1 = fmaxf(mx1, s[j][2 + e]);
                }
            }
        } else {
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
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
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
        l0 = l0 * keep0 + sum0;
        l1 = l1 * keep1 + sum1;
        if (__any_sync(0xffffffffu, keep0 != 1.0f || keep1 != 1.0f)) {
#pragma unroll
            for (int j = 0; j < HV / 8; j++) {
                o[j][0] *= keep0;
                o[j][1] *= keep0;
                o[j][2] *= keep1;
                o[j][3] *= keep1;
            }
        }
#pragma unroll
        for (int kk = 0; kk < KT; kk += 16) {
            const int c = kk / 8;
            u32 a[4] = {halves(s[c][0], s[c][1]), halves(s[c][2], s[c][3]), halves(s[c + 1][0], s[c + 1][1]),
                        halves(s[c + 1][2], s[c + 1][3])};
#pragma unroll
            for (int j = 0; j < HV / 8; j += 2) {
                u32 b[4];
                ldsm4_trans_at(b, va + 2 * (kk * S + j * 8));
                mma(o[j], a, b[0], b[1]);
                mma(o[j + 1], a, b[2], b[3]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if constexpr (PART) {
        // The span's maximum (as a natural logarithm), the sum of its weights and the weighted values, a row of DV + 2 a unit and
        // span, which attention_decode_combine (forward.cu) merges.
        const float ln2 = 0.69314718055994531f;
        auto write = [&](u32 row, float m, float l, int e0) {
            if (row >= units) return;
            float* dst = out + ((u64)row * parts + blockIdx.z) * (DV + 2);
            if (h == 0 && t == 0) {
                dst[0] = m == NEG_INF ? m : m * ln2;
                dst[1] = l;
            }
            dst += 2 + h * HV;
#pragma unroll
            for (int j = 0; j < HV / 8; j++) {
                dst[8 * j + 2 * t] = o[j][e0];
                dst[8 * j + 2 * t + 1] = o[j][e0 + 1];
            }
        };
        write(row0, m0, l0, 0);
        write(row1, m1, l1, 2);
        return;
    }
    float k0s = 1.0f, k1s = 1.0f;
    if (has_sinks) {
        const float log2e = 1.4426950408889634f;
        float sk0 = row0 < units ? sinks[kv * group + row0 % group] * log2e : NEG_INF;
        float sk1 = row1 < units ? sinks[kv * group + row1 % group] * log2e : NEG_INF;
        float n0 = fmaxf(m0, sk0), n1 = fmaxf(m1, sk1);
        k0s = m0 == NEG_INF ? 0.0f : exp2_fast(m0 - n0);
        k1s = m1 == NEG_INF ? 0.0f : exp2_fast(m1 - n1);
        l0 = l0 * k0s + (sk0 == NEG_INF ? 0.0f : exp2_fast(sk0 - n0));
        l1 = l1 * k1s + (sk1 == NEG_INF ? 0.0f : exp2_fast(sk1 - n1));
    }
    const float r0 = l0 > 0.0f ? k0s / l0 : 0.0f, r1 = l1 > 0.0f ? k1s / l1 : 0.0f;
    if (row0 < units) {
        float* dst = out + ((u64)(row0 / group) * n_head + kv * group + row0 % group) * DV + h * HV;
#pragma unroll
        for (int j = 0; j < HV / 8; j++) {
            dst[8 * j + 2 * t] = o[j][0] * r0;
            dst[8 * j + 2 * t + 1] = o[j][1] * r0;
        }
    }
    if (row1 < units) {
        float* dst = out + ((u64)(row1 / group) * n_head + kv * group + row1 % group) * DV + h * HV;
#pragma unroll
        for (int j = 0; j < HV / 8; j++) {
            dst[8 * j + 2 * t] = o[j][2] * r1;
            dst[8 * j + 2 * t + 1] = o[j][3] * r1;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1)
    attention_flash_d512(const float* q, const u16* kc, const u16* vc, const u32* range, float* out, u32 n, u32 n_head,
                         u32 n_head_kv, float scale2, const float* sinks, u32 has_sinks) {
    flash_pair<512, 512, false, 16>(q, kc, vc, range, out, n, n_head, n_head_kv, scale2, sinks, has_sinks);
}

// Latent attention (deepseek2). Heads of 192 whose values are 128 (DeepSeek-V2 and V3 from `attn_kv_b`; the cache pads the values'
// rows with zeros to 192, which are not read), out rows of 128; and the rows of 576 that every head shares (GLM-4.7-Flash, from
// `attn_k_b` and `attn_v_b`): 64 rotated values and the latent, whose 512 are the value too, read once from the keys' cache (`vc` is
// not read); out rows of 512.
extern "C" __global__ void __launch_bounds__(96, 2)
    attention_flash_d192_v128(const float* q, const u16* kc, const u16* vc, const u32* range, float* out, u32 n, u32 n_head,
                              u32 n_head_kv, float scale2, const float* sinks, u32 has_sinks) {
    flash_regs<192, 128, 32, 3>(q, kc, vc, range, out, n, n_head, n_head_kv, scale2, sinks, has_sinks);
}
extern "C" __global__ void __launch_bounds__(256, 1)
    attention_flash_d576_v512(const float* q, const u16* kc, const u16* vc, const u32* range, float* out, u32 n, u32 n_head,
                              u32 n_head_kv, float scale2, const float* sinks, u32 has_sinks) {
    flash_pair<576, 512, true, 16>(q, kc, vc, range, out, n, n_head, n_head_kv, scale2, sinks, has_sinks);
}

// The same for a few tokens (writing, or checking guesses): 32 rows of Q in blocks of 4 warps, blockIdx.z a span of the keys, so that one
// token's 20 heads fill the card; rows of 512 + 2 for each span, for attention_decode_combine.
extern "C" __global__ void __launch_bounds__(128, 2)
    attention_flash_part_d576_v512(const float* q, const u16* kc, const u16* vc, const u32* range, float* part, u32 n, u32 n_head,
                                   u32 n_head_kv, float scale2, u32 parts, u32 span) {
    flash_pair<576, 512, true, 16, 2, true>(q, kc, vc, range, part, n, n_head, n_head_kv, scale2, 0, 0, parts, span);
}

#define FLASH(D, DV, KT, ST)                                                                                    \
    extern "C" __global__ void __launch_bounds__(THREADS)                                                      \
        attention_flash_d##D(const float* q, const u16* kc, const u16* vc, const u32* range, float* out, u32 n, \
                             u32 n_head, u32 n_head_kv, float scale2, const float* sinks, u32 has_sinks) {      \
        flash<D, DV, KT, ST>(q, kc, vc, range, out, n, n_head, n_head_kv, scale2, sinks, has_sinks);           \
    }

// ST stages of K and V: two (the next tile copied while one is computed) where one block fills a
// multiprocessor's shared memory anyway, heads of 128 and 256 (tiles of 16 keys for 256, so that two stages
// fit); one where a second stage would leave room for fewer blocks: heads of 64 to 96 were slower with two
// (gpt-oss's 64: 87 -> 107 us, Phi-3.5's 96: 106 -> 160), heads of 128 and 256 faster (Llama-3.1-8B 201 ->
// 190, Spark-X2.5 129 -> 119).
FLASH(64, 64, 64, 1)
FLASH(80, 80, 64, 1)
FLASH(96, 96, 64, 1)
FLASH_REGS(128, 32, 4, 2)
FLASH(256, 256, 16, 2)
// Heads of 128 with every sum in 32 bits, as the sizes above have them: for a vision tower's attention (vision_fast.cu), which
// magnifies what flash_regs rounds more.
extern "C" __global__ void __launch_bounds__(THREADS)
    attention_flash_f32_d128(const float* q, const u16* kc, const u16* vc, const u32* range, float* out, u32 n, u32 n_head,
                             u32 n_head_kv, float scale2, const float* sinks, u32 has_sinks) {
    flash<128, 128, 32, 2>(q, kc, vc, range, out, n, n_head, n_head_kv, scale2, sinks, has_sinks);
}

// ---- qwen4exp's sparse attention (QSA): the choice of keys, and heads of 256 that see only those ------------------
//
// The cached tokens form blocks of 4. Each complete block has a pooled key: the mean of its tokens' raw keys, normed and rotated
// (steps of forward.cu between qsa_pool and the store). A token scores the blocks complete at or before it, the sum over its
// `heads` index queries of max(q . pooled, 0) times `scale`, and sees the `top` best (all where there are no more; of equal scores the
// lower block first) and the unfinished block it is in. Model::qsa_keep is the CPU's; the sums here are in another order, so a
// near-tie may fall the other way.
// UPSTREAM llama.cpp b13810 src/models/qwen4exp.cpp llama_model_qwen4exp::graph::build_qsa_sel, build_qsa_mask

static __device__ __forceinline__ float widen(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// Rounds x to f16's values in place (the cache of raw keys holds f16), `count` of them.
extern "C" __global__ void qsa_round(float* x, u64 count) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x[i]));
    x[i] = widen(h);
}

// out[b][j] = the mean of raw[4 b .. 4 b + 3][j], added in order: `blocks` rows of d values.
extern "C" __global__ void qsa_pool(const float* raw, float* out, u32 d, u64 count) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const u64 b = i / d, j = i % d;
    const float* at = raw + 4 * b * d + j;
    out[i] = (((at[0] + at[d]) + at[2 * d]) + at[3 * d]) * 0.25f;
}

// Token t (rank first + t) in blockIdx.x: its scores into `scores` (row t of `width`), then its bits into keep (row t of `words`).
#define QSA_THREADS 128
extern "C" __global__ void __launch_bounds__(QSA_THREADS)
    qsa_choose(const float* q, const u16* pooled, float* scores, u32* keep, u32 heads, u32 d, u32 first, u32 top, float scale,
               u32 width, u32 words) {
    const u32 t = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const u32 rank = first + t, seen = (rank + 1) / 4;
    const float* mine = q + (u64)t * heads * d;
    float* row = scores + (u64)t * width;
    u32* bits = keep + (u64)t * words;
    __shared__ u32 counted[2];
    // Every block, or the unfinished one alone where there is none.
    if (seen > top) {
        for (u32 b = warp; b < seen; b += QSA_THREADS / 32) {
            float sum = 0.0f;
            for (u32 h = 0; h < heads; h++) {
                float dot = 0.0f;
                for (u32 j = lane; j < d; j += 32) dot += mine[h * d + j] * widen(pooled[(u64)b * d + j]);
#pragma unroll
                for (u32 o = 16; o > 0; o /= 2) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                sum += fmaxf(dot, 0.0f) * scale;
            }
            if (lane == 0) row[b] = sum;
        }
        __syncthreads();
    }
    // The top-th greatest score, by halving the range of its bits (scores are 0 or more, so their bits are in their order): the
    // greatest value that `top` scores reach.
    u32 lo = 0, hi = 0x7f800000u;
    const u32* sb = (const u32*)row;
    u32 above = 0, equal = 0;
    if (seen > top) {
        while (hi - lo > 1) {
            const u32 mid = lo + (hi - lo) / 2;
            u32 reach = 0;
            for (u32 b = tid; b < seen; b += QSA_THREADS) reach += sb[b] >= mid;
#pragma unroll
            for (u32 o = 16; o > 0; o /= 2) reach += __shfl_xor_sync(0xffffffffu, reach, o);
            if (tid == 0) counted[0] = 0;
            __syncthreads();
            if (lane == 0) atomicAdd(&counted[0], reach);
            __syncthreads();
            if (counted[0] >= top) {
                lo = mid;
            } else {
                hi = mid;
            }
            __syncthreads();
        }
        for (u32 b = tid; b < seen; b += QSA_THREADS) {
            above += sb[b] > lo;
            equal += sb[b] == lo;
        }
        if (tid == 0) counted[0] = counted[1] = 0;
        __syncthreads();
        atomicAdd(&counted[0], above);
        atomicAdd(&counted[1], equal);
        __syncthreads();
        above = counted[0];
        equal = counted[1];
    }
    // The bits, a word at a time; the unfinished block's is set, and the token's run ends where the token does.
    for (u32 w = tid; w < words; w += QSA_THREADS) {
        u32 word = 0;
        for (u32 i = 0; i < 32; i++) {
            const u32 b = 32 * w + i;
            if (b == seen || (b < seen && (seen <= top || sb[b] > lo || (above + equal == top && sb[b] == lo)))) word |= 1u << i;
        }
        bits[w] = word;
    }
    // More blocks at the last score than are wanted: the lowest of them, one thread in order (seldom, and mostly scores of 0).
    if (seen > top && above + equal > top) {
        __syncthreads();
        if (tid == 0) {
            u32 left = top - above;
            for (u32 b = 0; b < seen && left > 0; b++) {
                if (sb[b] == lo) {
                    bits[b / 32] |= 1u << (b % 32);
                    left--;
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(THREADS)
    attention_flash_d256_kept(const float* q, const u16* kc, const u16* vc, const u32* range, float* out, u32 n, u32 n_head,
                              u32 n_head_kv, float scale2, const u32* keep, u32 words) {
    flash<256, 256, 16, 2, true>(q, kc, vc, range, out, n, n_head, n_head_kv, scale2, 0, 0, keep, words);
}
