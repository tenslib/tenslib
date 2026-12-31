//! # A model's own steps on the GPU, whichever it is
//!
//! The steps of a forward pass that belong to models rather than to arithmetic in general (attention over the KV
//! cache, a mixture's routing, the recurrent blocks, inkling2_loop's and the vision towers' steps), as traits the GPU
//! of the build implements: NVIDIA's in `cuda/graph.rs`, Apple's in `metal/`. The pass calls them through these
//! traits, so that its code is the same for both; the types they name (`Gpu`, `GpuBuffer`, `GpuKv`, ...) are the
//! build's GPU's (`kernels::gpu`).
//!
//! DECISION 2026-12-15 (the maintainers'): the declarations moved here from `cuda/graph.rs` unchanged, with the plain
//! data types they take (`TopChoice`, `MoeRoute`, `KvRope`); each GPU's implementation stays with its kernels.

use crate::error::Result;
use crate::kernels::Matrix;
use crate::kernels::gpu::pool::PooledBuffer;
// `Gpu` for the documentation's links.
#[allow(unused_imports)]
use crate::kernels::gpu::Gpu;
use crate::kernels::gpu::{GpuBuffer, GpuKv, GpuVec, GpuWeights};

/// What [`Gpu::top_logits`] chooses: the best logits with their ids, best first, and the logits of the ids
/// asked for as well.
pub(crate) type TopChoice = (Vec<(u32, f32)>, Vec<f32>);

/// How [`Gpu::moe_route`] turns router logits into experts and weights: `Model::route`'s rules from the
/// model's configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MoeRoute {
    /// 0: the softmax over the experts; 1: the sigmoid of each logit; 2: gpt-oss's SOFTMAX_WEIGHT (chosen by
    /// the raw logits, weighted by the softmax over the chosen ones).
    pub gating: u32,
    /// The chosen weights divided by their sum (with the floor).
    pub renormalise: bool,
    /// The chosen weights divided by (their sum + the floor) instead (inkling2_loop's `sum + 1e-20`).
    pub add_floor: bool,
    /// Then multiplied by this unless it is 1.
    pub weights_scale: f32,
    /// More than 1: the experts are chosen within the best `n_group_used` groups.
    pub n_groups: usize,
    /// The groups kept.
    pub n_group_used: usize,
}

/// RoPE for [`GraphGpu::kv_rotate_store`], as [`Gpu::rope_qk`] takes it: the cos and sin table `cs` from element
/// `cs_at` (a row of `n_rot / 2` pairs per token), `n_rot` values of each head rotated, `neox` pairs, and the query's
/// scale after it (Gemma 3, Phi-3), if any.
// Parts of it are not on Apple GPUs yet.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct KvRope<'a> {
    pub(crate) cs: &'a GpuBuffer,
    pub(crate) cs_at: usize,
    pub(crate) n_rot: usize,
    pub(crate) neox: bool,
    pub(crate) q_scale: Option<f32>,
}

/// A model's own steps on a [`Gpu`].
// Parts of it are not on Apple GPUs yet.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) trait GraphGpu {
    /// Rows `ids` of the matrix `m` as float32 values into `dst` from element `at`: decoded on the GPU from the
    /// rows' stored bytes where it decodes `m`'s format (`kernels::stored_rows`, [`Gpu::decode_stored`]), else
    /// decoded on the CPU and copied over.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if `dst` is too small or the driver fails; reading the weights' bytes as for `kernels::rows`.
    fn decode_rows(&self, m: &crate::kernels::Matrix, ids: &[u32], dst: &mut GpuBuffer, at: usize) -> Result<()>;

    /// Whether the fast mode's prompt attention of heads of `d` values runs as flash attention here (`flash.cu`,
    /// from [`FLASH_FROM`] tokens on), which writes out no scores.
    fn flash_takes(&self, d: usize) -> bool;

    /// Whether [`Gpu::latent_flash`] is here for rows of `d` values and values of `dv`.
    fn latent_flash_takes(&self, d: usize, dv: usize) -> bool;

    /// FAST MODE ONLY: [`Gpu::attention`] in one pass on the tensor cores (`flash.cu`) for latent attention, whose values
    /// are shorter than its keys: `out` gets rows of `dv` values, `n * n_head` of them. The cache's rows are `d` values a key head,
    /// F16: for (192, 128) `vc` holds the values and zeros after them; for (576, 512) the value is the last 512 of
    /// `kc`'s row, and `vc` is not read; that one takes any number of tokens (fewer than
    /// [`FLASH_FROM`] must each see one or more), the others [`FLASH_FROM`] or more. Rounded as the fast mode's attention is (`flash.cu`'s header).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::attention`], and [`Error::Unsupported`] where [`Gpu::latent_flash_takes`] says no.
    #[allow(clippy::too_many_arguments)]
    fn latent_flash(
        &self,
        q: &GpuBuffer,
        kc: &GpuBuffer,
        vc: &GpuBuffer,
        ranges: &[(usize, usize)],
        bounds: &GpuBuffer,
        bounds_at: usize,
        out: &mut GpuBuffer,
        heads: (usize, usize),
        shape: (usize, usize),
        kq_scale: f32,
    ) -> Result<()>;

    /// FAST MODE ONLY: the gate, and with it the gated embedding, of `Model::ple_block` for `n` tokens of `hc` streams of `d` values
    /// (`shape`), into `gated`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn ple_gate(
        &self,
        key: &GpuBuffer,
        query: &GpuBuffer,
        value: &GpuBuffer,
        gated: &mut GpuBuffer,
        n: usize,
        shape: (usize, usize),
    ) -> Result<()>;

    /// The convolution of `Model::ple_block` over `full` (`hist` rows of `width` values, then the call's `n`) and its sum into the
    /// streams `r`: `taps` taps a channel, `apart` rows between them.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    fn ple_conv(
        &self,
        full: &GpuBuffer,
        gated: &GpuBuffer,
        conv: &GpuVec,
        r: &mut GpuBuffer,
        n: usize,
        width: usize,
        taps: (usize, usize),
    ) -> Result<()>;

    /// Whether qwen4exp's sparse attention (QSA) runs here on the tensor cores: [`Gpu::qsa_pool`], [`Gpu::qsa_choose`] and
    /// [`Gpu::attention_kept`], for blocks of 4 tokens and heads of 256 values.
    fn qsa_takes(&self) -> bool;

    /// FAST MODE ONLY: the raw keys of tokens rounded to F16's values in place (`count` values of `raw` from element `at`),
    /// then the mean of each block of 4 rows of `d` values, `blocks` of them from element `from`, into `out`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`], and [`Error::Unsupported`] where [`Gpu::qsa_takes`] says no.
    fn qsa_pool(
        &self,
        raw: &mut GpuBuffer,
        rounded: (usize, usize),
        from: usize,
        out: &mut GpuBuffer,
        blocks: usize,
        d: usize,
    ) -> Result<()>;

    /// FAST MODE ONLY: for `n` tokens, the first at rank `first`, the blocks of 4 cached tokens each sees: of the blocks complete at
    /// or before it the `top` whose pooled keys (`pooled`, F16 rows of `d` values) score best against its index queries
    /// (`q`; `shape`: how many a token, of `d` values), and its own unfinished one; as bits, a row of `words` u32 a token.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::qsa_pool`].
    #[allow(clippy::too_many_arguments)]
    fn qsa_choose(
        &self,
        q: &GpuBuffer,
        pooled: &GpuBuffer,
        n: usize,
        first: usize,
        shape: (usize, usize),
        top: usize,
        scale: f32,
        words: usize,
    ) -> Result<PooledBuffer>;

    /// FAST MODE ONLY: [`Gpu::attention`] of heads of 256 values on the tensor cores, where a token sees only the blocks of 4 keys
    /// whose bits `keep` sets ([`Gpu::qsa_choose`]).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::qsa_pool`].
    #[allow(clippy::too_many_arguments)]
    fn attention_kept(
        &self,
        q: &GpuBuffer,
        kc: &GpuBuffer,
        vc: &GpuBuffer,
        ranges: &[(usize, usize)],
        bounds: (&GpuBuffer, usize),
        out: &mut GpuBuffer,
        heads: (usize, usize),
        kq_scale: f32,
        keep: (&GpuBuffer, usize),
    ) -> Result<()>;

    /// A KV cache with one layer per entry of `widths`, each of that many values per token (0 for
    /// a layer that stores nothing), and room for `capacities[il]` tokens in layer il (a window layer kept to its
    /// window has fewer). `None` when it does not fit the budget.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the driver fails.
    ///
    /// `recurrent`, when given, marks the layers that keep a recurrent state instead of keys and
    /// values, with the sizes of that state in f32 values (convolution history, state matrices).
    fn new_kv(
        &self,
        widths: &[usize],
        capacities: &[usize],
        recurrent: Option<(&[bool], usize, usize, bool)>,
        types: (crate::model::kv_cache::CacheType, crate::model::kv_cache::CacheType),
    ) -> Result<Option<GpuKv>>;

    /// The `count` best of the `n` logits at the start of `x`, best first (the order of `f32::total_cmp`,
    /// and lower ids first among logits of the same bits), each with its id; and the logits of the ids in
    /// `also`, in their order. They are what the same selection over all the logits on the host gives,
    /// without copying the others there. `None`, and nothing done, where this does not serve: a `count` of
    /// 0 or more than [`TOP_MOST`], few logits, an id in `also` that is not one; and `None` when more than
    /// a few hundred logits tie around the `count`-th. Waits for the kernels queued before it.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if `x` is short or the driver fails.
    fn top_logits(&self, x: &GpuBuffer, n: usize, count: usize, also: &[u32]) -> Result<Option<TopChoice>>;

    /// Stores `rows` rows of `width` floats of `src` (from element 0) as `ty` into `dst` from row `dst_row` (a quantised
    /// cache's rows, laid out as `CacheType::row_bytes` says).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn kv_store_quant(
        &self,
        src: &GpuBuffer,
        dst: &mut GpuBuffer,
        dst_row: usize,
        rows: usize,
        width: usize,
        ty: crate::model::kv_cache::CacheType,
    ) -> Result<()>;

    /// A quantised cache's rotation and store in one launch, as [`Gpu::fwht`] of `q` (rows of `qw`, in place) and of
    /// `k` in chunks of `rot_k`, of `v` in chunks of `rot_v`, then [`GraphGpu::kv_store_quant`] of `k` and `v` (rows of
    /// `kvw`) as `types` into `kd` and `vd` from row `dst_row`: the same bits. `k` and `v` are left as they were.
    /// With `rope` ([`KvRope`]: chunks of `rot_k` must be whole heads), first [`Gpu::rope_qk`] of `q` and `k` and the
    /// query's scale, as those kernels compute them: the same bits as the three launches.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    ///
    /// # Panics
    ///
    /// For arguments that are not as described (a caller's error): chunks of a power of two from 32 to 1,024 that
    /// divide the rows, `rot_v <= rot_k`.
    #[allow(clippy::too_many_arguments)]
    fn kv_rotate_store(
        &self,
        q: &mut GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        stores: (&mut GpuBuffer, &mut GpuBuffer),
        dst_row: usize,
        rows: usize,
        widths: (usize, usize),
        rotations: (usize, usize),
        types: (crate::model::kv_cache::CacheType, crate::model::kv_cache::CacheType),
        rope: Option<KvRope<'_>>,
    ) -> Result<()>;

    /// Rows `first .. rows` of `width` values of `src` (a quantised cache of type `ty`) as half precision, in a new
    /// buffer of `rows` rows laid out as the cache is (row r at r * width), its rows before `first` left unwritten:
    /// the attention reads no row before the least start of its tokens' runs, so a sliding window's layer converts
    /// its window, not the whole cache.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn kv_dequant_half(
        &self,
        src: &GpuBuffer,
        first: usize,
        rows: usize,
        width: usize,
        ty: crate::model::kv_cache::CacheType,
    ) -> Result<PooledBuffer>;

    /// The rows of `src` (rows of `width`) listed in `idx` (`rows` u32 values from element `idx_at` of
    /// `idx`, which holds them as f32 bits), copied in that order to the start of `dst`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    fn gather_rows(
        &self,
        src: &GpuBuffer,
        dst: &mut GpuBuffer,
        idx: &GpuBuffer,
        idx_at: usize,
        rows: usize,
        width: usize,
        src_rows: usize,
    ) -> Result<()>;

    /// `Model::moe`'s sum: for each of `n` tokens, its `k` expert outputs (rows of `width` of `g`,
    /// at the rows listed in `rows`) times their experts' down scales and then their weights, added in
    /// order from 0, into `out`. `rows`, `weights` and the scales are `n * k` values each, from elements
    /// `rows_at`, `weights_at` and `weights_at + n * k` of `table` (the rows as u32 bits).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    fn moe_combine(
        &self,
        out: &mut GpuBuffer,
        g: &GpuBuffer,
        table: &GpuBuffer,
        rows_at: usize,
        weights_at: usize,
        n: usize,
        k: usize,
        width: usize,
        bias: Option<(&GpuBuffer, &GpuVec)>,
    ) -> Result<()>;

    /// `Model::route` for `n` tokens on the GPU (`moe_route` in forward.cu): from the router's logits `p` (`n *
    /// n_expert` values from `p_at`, made the probabilities in place), the `k` experts of each token into
    /// `ids` (u32, from `ids_at`), and into `table` what [`Gpu::moe_combine`] reads: from `rows_at` the
    /// slots' rows (`t k + s`), from `weights_at` their weights, then their experts' down scales
    /// (`down_scales`, or 1).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`], and [`Error::Unsupported`] for more than 1024 experts or more chosen than
    /// there are.
    #[allow(clippy::too_many_arguments)]
    fn moe_route(
        &self,
        p: &mut GpuBuffer,
        p_at: usize,
        n: usize,
        n_expert: usize,
        k: usize,
        rule: MoeRoute,
        bias: Option<&GpuVec>,
        down_scales: Option<&GpuVec>,
        ids: &mut GpuBuffer,
        ids_at: usize,
        table: &mut GpuBuffer,
        rows_at: usize,
        weights_at: usize,
        floor: f32,
    ) -> Result<()>;

    /// spark2_5's head gate: `a[i] *= sigmoid(g[i / d])` for `count` values of `a`, heads of `d` values,
    /// one gate value per head.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn head_gate(&self, a: &mut GpuBuffer, g: &GpuBuffer, count: usize, d: usize) -> Result<()>;

    /// nemotron_h_moe's convolution output: `y = silu(y + b[c])` for `count` values of rows of `width`, `b` one
    /// value per column, in place on `y`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn bias_silu(&self, y: &mut GpuBuffer, b: &GpuVec, width: usize, count: usize) -> Result<()>;

    /// The steps of qwen4exp's mixer between its two products (`Model::hc_mix`): of each of `n` tokens' `lr + hc` values `y`,
    /// times `inv`, the first `lr` through silu into `lo`, the rest into `inject`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn hc_split(
        &self,
        y: &GpuBuffer,
        lo: &mut GpuBuffer,
        inject: &mut GpuBuffer,
        n: usize,
        sizes: (usize, usize),
        inv: f32,
    ) -> Result<()>;

    /// `Gpu::sigmoid_mul` of the streams `g` by `gate`, then the mean over the streams (`Model::hc_mix`): `out[t][j]`
    /// is the sum in stream order of the gated `g[t][s][j]`, times `inv`, for `n` tokens of `(hc, d)` streams and values. What is in `g` afterwards is not defined.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn hc_gate_mean(
        &self,
        g: &mut GpuBuffer,
        gate: &GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        sizes: (usize, usize),
        inv: f32,
    ) -> Result<()>;

    /// qwen4exp's `Model::hc_combine`, in place on the streams `r` (`n` tokens of `hc` streams of `d` values): stream
    /// s of token t adds `o[t]` times `2 * sigmoid(inject[t][s])`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn hc_combine(
        &self,
        r: &mut GpuBuffer,
        o: &GpuBuffer,
        inject: &GpuBuffer,
        n: usize,
        hc: usize,
        d: usize,
    ) -> Result<()>;

    /// `kernels::silu` on the first `count` values of `x`, in place.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn silu_inplace(&self, x: &mut GpuBuffer, count: usize) -> Result<()>;

    /// `nemotron_h::relu2` on the first `count` values of `x`, in place.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn relu_sqr(&self, x: &mut GpuBuffer, count: usize) -> Result<()>;

    /// `nemotron_h::ssm_scan` and the skip after it (`Model::nemotron_mamba`) for the tokens `t0 .. t0 + n` of the
    /// rows given (one at a time where the state after each is kept): x, B and C from the
    /// convolution's output `xbc` (rows of `ch`: the `heads * p` x values, then B's and C's `groups * ns` each), dt
    /// from column `dt_at` of the input projection's rows `zx` (rows of `zw`) plus `dt_bias`; `a` and `d` one value
    /// per head; `sizes` is (heads, p, groups, ns). Writes `y` (rows of `heads * p`) and leaves the last token's
    /// state in `state`, laid out as [head][state value][row of the head] (the CPU's [head][row][state value]
    /// transposed in each head).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    fn mamba2_scan(
        &self,
        xbc: &GpuBuffer,
        zx: &GpuBuffer,
        dt_bias: &GpuVec,
        a: &GpuVec,
        d: &GpuVec,
        state: &mut GpuBuffer,
        y: &mut GpuBuffer,
        n: usize,
        sizes: (usize, usize, usize, usize),
        ch: usize,
        zw: usize,
        dt_at: usize,
        t0: usize,
    ) -> Result<()>;

    /// bailingmoe3's KDA gates (`Model::kda_attention`), in place: the decay factor of each of the `count_f`
    /// values of `f` (`heads * s` per token: `exp(sigmoid((f + dt) * a) * lower)`, `dt` per channel, `a` per head),
    /// and the sigmoid of each of the `count_beta` values of `beta`.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if `f` or `beta` is short or the driver fails.
    #[allow(clippy::too_many_arguments)]
    fn kda_gates(
        &self,
        f: &mut GpuBuffer,
        beta: &mut GpuBuffer,
        dt: &GpuVec,
        a: &GpuVec,
        heads: usize,
        s: usize,
        lower: f32,
        count_f: usize,
        count_beta: usize,
    ) -> Result<()>;

    /// The delta rule of a KDA block (`gated_delta` of `model/recurrent.rs` with a decay per key channel) for `n`
    /// tokens: q, k and v of `hv` heads of `s` values from `conv` (rows of `width`), the factors `decay` (`hv * s`
    /// per token) and `beta` (`hv` per token), the `hv` state matrices updated in place, the output into `out`
    /// (`hv * s` per token). Tokens `at .. at + n` of the call's rows; the states after each token into slots
    /// `first ..` of `snap` where given.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::gated_delta`].
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_kda(
        &self,
        conv: &GpuBuffer,
        decay: &GpuBuffer,
        beta: &GpuBuffer,
        state: &mut GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        hv: usize,
        s: usize,
        width: usize,
        snap: Option<(&mut GpuBuffer, usize)>,
        at: usize,
    ) -> Result<()>;

    /// `beta = sigmoid(beta)` and `alpha = softplus(alpha + dt[h]) * a[h]`, in place, for `count`
    /// values of `heads` heads per token.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    fn ssm_gates(
        &self,
        beta: &mut GpuBuffer,
        alpha: &mut GpuBuffer,
        dt: &GpuVec,
        a: &GpuVec,
        heads: usize,
        count: usize,
    ) -> Result<()>;

    /// `conv_window` (`model/recurrent.rs`), then silu when `silu` (qwen35's linear attention; lfm2 has none): `n` rows of `width` of `x` with the
    /// `taps - 1` rows of history in `state`, which becomes the new history; into `y`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`], and [`Error::Unsupported`] for more taps than [`MAX_CONV`].
    #[allow(clippy::too_many_arguments)]
    fn ssm_conv(
        &self,
        x: &GpuBuffer,
        state: &mut GpuBuffer,
        w: &GpuVec,
        y: &mut GpuBuffer,
        n: usize,
        width: usize,
        taps: usize,
        silu: bool,
        snap: Option<(&mut GpuBuffer, usize)>,
    ) -> Result<()>;

    /// The history [`Gpu::ssm_conv`] of `x` (rows of `width`) on `state` leaves after token `t` (`taps - 1` rows), into
    /// `dst` from element `dst_at`; before `ssm_conv` changes `state`. For a checkpoint inside a call
    /// (`KvCache::checkpoint_within`). Copies, so exact.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    fn conv_history_at(
        &self,
        x: &GpuBuffer,
        state: &GpuBuffer,
        dst: &mut GpuBuffer,
        dst_at: usize,
        t: usize,
        width: usize,
        taps: usize,
    ) -> Result<()>;

    /// The gated delta step of a linear-attention block for `n` tokens (from two tokens on, for a state of
    /// 128, with four threads to a column): q, k and v from `conv`
    /// (rows of `width`), the log decay `g` and `beta` (`hv` per token), the state matrices of the
    /// `hv` value heads (`s` by `s` each) updated in place, the output into `out` (`hv * s` per token).
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`], and [`Error::Unsupported`] for a state larger than [`MAX_STATE`].
    #[allow(clippy::too_many_arguments)]
    fn gated_delta(
        &self,
        conv: &GpuBuffer,
        g: &GpuBuffer,
        beta: &GpuBuffer,
        state: &mut GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        hv: usize,
        hk: usize,
        s: usize,
        width: usize,
        fast: bool,
        snap: Option<(&mut GpuBuffer, usize)>,
        at: usize,
    ) -> Result<()>;

    /// The visible runs of [`Gpu::attention`] as the kernel reads them: `lo` and `hi` of each token,
    /// as 32-bit integers, ready to be copied to the GPU with the rest of a call's inputs.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a position beyond 2^32.
    fn attention_bounds(ranges: &[(usize, usize)]) -> Result<Vec<u32>>;

    /// Whether [`Gpu::attention`] reads a quantised cache directly for `n` tokens of heads of `d` values, `group` query
    /// heads to a key head: the fast mode's decode kernels (fewer than `FLASH_FROM` tokens; heads of 32, 64 or 128
    /// values, or of 256 or 512 with groups of at most 8, `attention_decode_wide_d<d>`).
    fn reads_quantised(fast: bool, n: usize, d: usize, group: usize) -> bool;

    /// `Model::attention` for `n = ranges.len()` tokens: queries `q` (from element `q_at`), one
    /// layer's cache `kc` and `vc`, the visible run of cached tokens of each token (`ranges`, also
    /// on the GPU as [`Gpu::attention_bounds`] in `bounds` from element `bounds_at`), into `out` (from
    /// `out_at`). The same bits as the CPU (`attention_gives_the_bits_of_the_cpu`), in three steps: the scores,
    /// their softmax and the weighted sum. For fewer than 16 tokens `attention_scores` and `attention_softmax`
    /// (forward.cu). For prompts, where the GPU has exact.cu and heads are a multiple of 32: the queries and keys
    /// put in lane order (`attention_lanes_queries`, `attention_lanes_keys`), the scores as products
    /// (`attention_scores_stream` for heads of at most 128 values, `attention_scores_exact` above) and the
    /// softmax a warp per row (`attention_softmax_rows`, rows of at most 2,048); without exact.cu,
    /// `attention_scores_tiled` and `attention_softmax`. The weighted sum, for any number of tokens, by
    /// `attention_values_lanes` for a few and `attention_values_block_*` for more.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`], and [`Error::Unsupported`] for a head larger than [`MAX_HEAD`] or a head
    /// size that is not a multiple of 8.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        q: &GpuBuffer,
        q_at: usize,
        kc: &GpuBuffer,
        vc: &GpuBuffer,
        ranges: &[(usize, usize)],
        bounds: &GpuBuffer,
        bounds_at: usize,
        out: &mut GpuBuffer,
        out_at: usize,
        n_head: usize,
        n_head_kv: usize,
        d: usize,
        kq_scale: f32,
        fast: bool,
        sinks: Option<&GpuVec>,
        kv_type: crate::model::kv_cache::CacheType,
    ) -> Result<()>;

    /// The last two steps of [`Gpu::attention`] on scores already written (`stride` floats a (token, head) row,
    /// the visible runs in `bounds`): their softmax, with the sinks where given (`kernels::softmax_with_sink`, else
    /// `kernels::softmax`), in place, then the weighted sum of the values into `out`. For a pass that computes its
    /// own scores (inkling2_loop's, with its relative-position bias). `cached` is the end of the longest run.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::attention`].
    #[allow(clippy::too_many_arguments)]
    fn attention_weigh(
        &self,
        bounds: &GpuBuffer,
        bounds_at: usize,
        scores: &mut PooledBuffer,
        stride: usize,
        vc: &GpuBuffer,
        cached: usize,
        out: &mut GpuBuffer,
        out_at: usize,
        shape1: (usize, usize, usize, usize),
        sinks: Option<&GpuVec>,
    ) -> Result<()>;
}

/// inkling2_loop's steps on a [`Gpu`].
pub(crate) trait InklingGpu {
    /// inkling.rs `mix` for `n` tokens (rows `t0 ..` of each state) and `nq` queries of `embd` values: `out` gets
    /// `nq` columns of `n` rows each, column j at `j * n * embd` (so that each query's result is one run). `states`
    /// holds `count` normalised states, `stride` floats apart, the current one last.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for more than [`INK_MIX_MAX`] states; as for [`Gpu::rms_norm`] otherwise.
    #[allow(clippy::too_many_arguments)]
    fn ink_mix(
        &self,
        states: &GpuBuffer,
        count: usize,
        stride: usize,
        t0: usize,
        n: usize,
        query: &GpuBuffer,
        nq: usize,
        embd: usize,
        out: &mut GpuBuffer,
    ) -> Result<()>;

    /// inkling.rs `clipn` of `rows * heads` heads of `width` values of `x` (from element `x_at`), in place: times
    /// `scale` first (`heads * width` values, one row's) where given, and times `tau[t]` (`rows` values) after where
    /// given.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    fn ink_clip(
        &self,
        x: &mut GpuBuffer,
        x_at: usize,
        scale: Option<&GpuBuffer>,
        tau: Option<&GpuBuffer>,
        rows: usize,
        heads: usize,
        width: usize,
        limit: f32,
    ) -> Result<()>;

    /// inkling.rs `convolve` of `n` rows of `width` values of `x` into `out` (both from their starts), with the
    /// kernel ([width, nc]), the input-dependent taps of `heads` heads where given ([n, heads, nc]), and the history
    /// of the last `nc - 1` inputs at element `hist_at` of `hist`, which is updated. With `snaps` (a buffer of copies of
    /// `hist`'s buffer, each `stride` floats, and the first copy for this call), the history after each token goes to
    /// the copies, one a token, at the same element: the window of states a speculative check can go back to.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for more than [`MAX_CONV`] taps; as for [`Gpu::rms_norm`] otherwise.
    #[allow(clippy::too_many_arguments)]
    fn ink_conv(
        &self,
        x: &GpuBuffer,
        kernel: &GpuBuffer,
        taps: Option<(&GpuBuffer, usize)>,
        hist: &mut GpuBuffer,
        hist_at: usize,
        out: &mut GpuBuffer,
        n: usize,
        width: usize,
        nc: usize,
        snaps: Option<(&mut GpuBuffer, usize, usize)>,
    ) -> Result<()>;

    /// inkling.rs `control`'s last step for `count` values: `forget = cur - tanh(forget) * cur + tanh(gain) * msg`,
    /// each buffer from its start except `msg`, from element `msg_at`.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    fn ink_control(
        &self,
        forget: &mut GpuBuffer,
        cur: &GpuBuffer,
        gain: &GpuBuffer,
        msg: &GpuBuffer,
        msg_at: usize,
        count: usize,
    ) -> Result<()>;

    /// inkling.rs `attend`'s scores for `n` tokens of `n_head` heads: `dot(q, k) / sqrt(d)` plus the
    /// relative-position bias `r . rel_bias[e] - sink`, or `0 - sink` for a distance at or past `extent`, into
    /// `scores` (`stride` floats a (token, head) row, as [`Gpu::attention_weigh`] reads them). `cpos` holds the
    /// cached tokens' positions and `pos` the tokens' (u32 bits), `bounds` their visible runs; `cached` is the end
    /// of the longest run.
    ///
    /// # Errors
    ///
    /// As for [`Gpu::rms_norm`].
    #[allow(clippy::too_many_arguments)]
    fn ink_scores(
        &self,
        q: &GpuBuffer,
        kc: &GpuBuffer,
        r: &GpuBuffer,
        sink: &GpuBuffer,
        rel_bias: &GpuBuffer,
        positions: &GpuBuffer,
        cpos_at: usize,
        pos_at: usize,
        bounds_at: usize,
        scores: &mut GpuBuffer,
        shape2: (usize, usize, usize, usize),
        shape3: (usize, usize, usize, usize),
    ) -> Result<()>;
}

/// The vision towers' steps on a [`Gpu`].
// Parts of it are not on Apple GPUs yet.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) trait VisionGpu {
    /// A copy of `matrix`'s weights for one use, in the staging memory (given back when dropped), where the GPU has a
    /// kernel for its format.
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] if the GPU has no room for the copy.
    fn stage_matrix(self: &std::sync::Arc<Self>, matrix: &Matrix) -> Result<Option<GpuWeights>>;

    /// `x = x + bias[i % width]` for `count` values.
    fn vision_add_bias(&self, y: &mut GpuBuffer, bias: &GpuBuffer, count: usize, width: usize) -> Result<()>;

    /// The tower's layer norm of `rows` rows of `width` values of `x` into `y`, with weight `w` and bias `b`.
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] for a buffer too small.
    #[allow(clippy::too_many_arguments)]
    fn vision_layer_norm(
        &self,
        x: &GpuBuffer,
        y: &mut GpuBuffer,
        w: &GpuBuffer,
        b: &GpuBuffer,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()>;

    /// `rms_norm` of `rows` rows of `width` values of `x` into `y` with weights `w` (a plain buffer of `width`
    /// floats).
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] for a buffer too small.
    fn vision_rms_norm_to(
        &self,
        x: &GpuBuffer,
        y: &mut GpuBuffer,
        w: &GpuBuffer,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()>;

    /// `rms_norm` of `rows` rows of `width` values in place with weights `w` (a plain buffer of `width` floats).
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] for a buffer too small.
    fn vision_rms_norm(&self, x: &mut GpuBuffer, w: &GpuBuffer, rows: usize, width: usize, eps: f32) -> Result<()>;

    /// `x = x + y` for `count` values.
    fn vision_add(&self, x: &mut GpuBuffer, y: &GpuBuffer, count: usize) -> Result<()>;

    /// `y = clamp(x, low, high)` for `count` values.
    fn vision_clamp(&self, x: &GpuBuffer, y: &mut GpuBuffer, count: usize, low: f32, high: f32) -> Result<()>;

    /// `x = clamp(x, low, high)` in place for `count` values.
    fn vision_clamp_in_place(&self, x: &mut GpuBuffer, count: usize, low: f32, high: f32) -> Result<()>;

    /// The tower's GELU in place for `count` values.
    fn vision_gelu_tanh(&self, x: &mut GpuBuffer, count: usize) -> Result<()>;

    /// [`super::geglu_erf`]: `g = gelu(g) * u` with the exact GELU, in place on `g`, for `count` values.
    fn geglu_erf(&self, g: &mut GpuBuffer, u: &GpuBuffer, count: usize) -> Result<()>;

    /// [`super::gelu_exact`], in place for `count` values.
    fn vision_gelu_exact(&self, x: &mut GpuBuffer, count: usize) -> Result<()>;

    /// `geglu`: `g = gelu(g) * u` in place on `g`, for `count` values.
    fn vision_geglu(&self, g: &mut GpuBuffer, u: &GpuBuffer, count: usize) -> Result<()>;

    /// The `n` rows of `src` (`stride` values apart, the head `h` of a row from value `off + h * d`) laid out by
    /// head into `dst` ([heads, n, d]), turned by `turns` (per patch, `d / 2` pairs of cos and sin) where given,
    /// in parts of `part` values (`vision_by_head` in forward.cu).
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] for a buffer too small.
    #[allow(clippy::too_many_arguments)]
    fn vision_by_head(
        &self,
        src: &GpuBuffer,
        stride: usize,
        off: usize,
        dst: &mut GpuBuffer,
        turns: Option<&GpuBuffer>,
        n: usize,
        heads: usize,
        d: usize,
        part: usize,
    ) -> Result<()>;

    /// Attention of every one of `n` patches over all of them, for `heads` heads of `d` values (`q`, `k` and `v` laid
    /// out by head, [heads, n, d]): scores `dot / divisor`, their softmax, and the weighted sum of the values, into
    /// `out` ([n, heads * d]). A tile of queries at a time, so that the scores of a tile fit.
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] if the GPU runs out of memory.
    #[allow(clippy::too_many_arguments)]
    fn vision_attention(
        &self,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        heads: usize,
        d: usize,
        divisor: f32,
    ) -> Result<()>;

    /// [`Gpu::vision_attention`] with the most floats of scores a tile may take given (a test makes it small, to
    /// run several tiles).
    #[allow(clippy::too_many_arguments)]
    fn vision_attention_in_tiles(
        &self,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        heads: usize,
        d: usize,
        divisor: f32,
        score_floats: usize,
    ) -> Result<()>;
}
