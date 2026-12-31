//! The model's steps (`kernels::steps`) on an Apple GPU. Those a dense model's pass needs are being ported from the
//! NVIDIA side's (`cuda/graph.rs`) a few at a time, each the CPU's bits; the others say they are not here yet, and
//! a model that needs one stays on the CPU (`Model::enable_gpu_forward`).

#![allow(unused_variables)]

use tensmath_metal::pool::PooledBuffer;
use tensmath_metal::{Gpu, GpuBuffer, GpuVec, GpuWeights};

use super::{GpuKv, MoeRoute, TopChoice, not_yet, u32_of};
use crate::error::Result;
use crate::kernels::Matrix;
use crate::kernels::steps::{GraphGpu, InklingGpu, KvRope, VisionGpu};

impl GraphGpu for Gpu {
    fn decode_rows(&self, m: &crate::kernels::Matrix, ids: &[u32], dst: &mut GpuBuffer, at: usize) -> Result<()> {
        Ok(self.upload_f32(&crate::kernels::rows(m, ids)?, dst, at)?)
    }

    fn flash_takes(&self, d: usize) -> bool {
        false
    }

    fn latent_flash_takes(&self, d: usize, dv: usize) -> bool {
        false
    }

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
    ) -> Result<()> {
        Err(not_yet("latent attention on the tensor units"))
    }

    fn ple_gate(
        &self,
        key: &GpuBuffer,
        query: &GpuBuffer,
        value: &GpuBuffer,
        gated: &mut GpuBuffer,
        n: usize,
        shape: (usize, usize),
    ) -> Result<()> {
        Err(not_yet("the n-gram step"))
    }

    fn ple_conv(
        &self,
        full: &GpuBuffer,
        gated: &GpuBuffer,
        conv: &GpuVec,
        r: &mut GpuBuffer,
        n: usize,
        width: usize,
        taps: (usize, usize),
    ) -> Result<()> {
        Err(not_yet("the n-gram step"))
    }

    fn qsa_takes(&self) -> bool {
        false
    }

    fn qsa_pool(
        &self,
        raw: &mut GpuBuffer,
        rounded: (usize, usize),
        from: usize,
        out: &mut GpuBuffer,
        blocks: usize,
        d: usize,
    ) -> Result<()> {
        Err(not_yet("sparse attention on the tensor units"))
    }

    fn qsa_choose(
        &self,
        q: &GpuBuffer,
        pooled: &GpuBuffer,
        n: usize,
        first: usize,
        heads: (usize, usize),
        top: usize,
        scale: f32,
        words: usize,
    ) -> Result<PooledBuffer> {
        Err(not_yet("sparse attention on the tensor units"))
    }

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
    ) -> Result<()> {
        Err(not_yet("sparse attention on the tensor units"))
    }

    fn new_kv(
        &self,
        widths: &[usize],
        capacities: &[usize],
        recurrent: Option<(&[bool], usize, usize, bool)>,
        types: (crate::model::kv_cache::CacheType, crate::model::kv_cache::CacheType),
    ) -> Result<Option<GpuKv>> {
        GpuKv::new(self, widths, capacities, recurrent, types)
    }

    fn top_logits(&self, x: &GpuBuffer, n: usize, count: usize, also: &[u32]) -> Result<Option<TopChoice>> {
        Ok(None)
    }

    fn kv_store_quant(
        &self,
        src: &GpuBuffer,
        dst: &mut GpuBuffer,
        dst_row: usize,
        rows: usize,
        width: usize,
        ty: crate::model::kv_cache::CacheType,
    ) -> Result<()> {
        super::kv::store(self, src, dst, dst_row, rows, width, ty)
    }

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
    ) -> Result<()> {
        Err(not_yet("kv_rotate_store"))
    }

    fn kv_dequant_half(
        &self,
        src: &GpuBuffer,
        first: usize,
        rows: usize,
        width: usize,
        ty: crate::model::kv_cache::CacheType,
    ) -> Result<PooledBuffer> {
        super::kv::dequant_half(self, src, first, rows, width, ty)
    }

    fn gather_rows(
        &self,
        src: &GpuBuffer,
        dst: &mut GpuBuffer,
        idx: &GpuBuffer,
        idx_at: usize,
        rows: usize,
        width: usize,
        src_rows: usize,
    ) -> Result<()> {
        super::moe::gather_rows(self, src, dst, idx, idx_at, rows, width, src_rows)
    }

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
    ) -> Result<()> {
        super::moe::moe_combine(self, out, g, table, rows_at, weights_at, n, k, width, bias)
    }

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
    ) -> Result<()> {
        super::moe::moe_route(
            self,
            p,
            p_at,
            n,
            n_expert,
            k,
            rule,
            bias,
            down_scales,
            ids,
            ids_at,
            table,
            rows_at,
            weights_at,
            floor,
        )
    }

    fn head_gate(&self, a: &mut GpuBuffer, g: &GpuBuffer, count: usize, d: usize) -> Result<()> {
        super::recurrent::head_gate(self, a, g, count, d)
    }

    fn bias_silu(&self, y: &mut GpuBuffer, b: &GpuVec, width: usize, count: usize) -> Result<()> {
        super::recurrent::bias_silu(self, y, b, width, count)
    }

    fn hc_split(
        &self,
        y: &GpuBuffer,
        lo: &mut GpuBuffer,
        inject: &mut GpuBuffer,
        n: usize,
        (lr, hc): (usize, usize),
        inv: f32,
    ) -> Result<()> {
        self.copy_cols(y, lr + hc, 0, 1, lo, lr, 0, lr, n, false)?;
        self.copy_cols(y, lr + hc, lr, 1, inject, hc, 0, hc, n, false)?;
        self.scale(inject, 0, n * hc, inv)?;
        self.scale(lo, 0, n * lr, inv)?;
        self.silu_inplace(lo, n * lr)
    }

    fn hc_gate_mean(
        &self,
        g: &mut GpuBuffer,
        gate: &GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        (hc, d): (usize, usize),
        inv: f32,
    ) -> Result<()> {
        self.sigmoid_mul(g, 0, gate, 0, n * hc * d)?;
        super::recurrent::hc_mean(self, g, out, n, hc, d, inv)
    }

    fn hc_combine(
        &self,
        r: &mut GpuBuffer,
        o: &GpuBuffer,
        inject: &GpuBuffer,
        n: usize,
        hc: usize,
        d: usize,
    ) -> Result<()> {
        super::recurrent::hc_combine(self, r, o, inject, n, hc, d)
    }

    fn silu_inplace(&self, x: &mut GpuBuffer, count: usize) -> Result<()> {
        super::recurrent::silu_inplace(self, x, count)
    }

    fn relu_sqr(&self, x: &mut GpuBuffer, count: usize) -> Result<()> {
        super::recurrent::relu_sqr(self, x, count)
    }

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
    ) -> Result<()> {
        super::recurrent::mamba2_scan(self, xbc, zx, dt_bias, a, d, state, y, n, sizes, ch, zw, dt_at, t0)
    }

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
    ) -> Result<()> {
        super::recurrent::kda_gates(self, f, beta, dt, a, heads, s, lower, count_f, count_beta)
    }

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
    ) -> Result<()> {
        super::recurrent::gated_delta_kda(self, conv, decay, beta, state, out, (n, hv, s, width), snap, at)
    }

    fn ssm_gates(
        &self,
        beta: &mut GpuBuffer,
        alpha: &mut GpuBuffer,
        dt: &GpuVec,
        a: &GpuVec,
        heads: usize,
        count: usize,
    ) -> Result<()> {
        super::recurrent::ssm_gates(self, beta, alpha, dt, a, heads, count)
    }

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
    ) -> Result<()> {
        super::recurrent::ssm_conv(self, x, state, w, y, n, width, taps, silu, snap)
    }

    fn conv_history_at(
        &self,
        x: &GpuBuffer,
        state: &GpuBuffer,
        dst: &mut GpuBuffer,
        dst_at: usize,
        t: usize,
        width: usize,
        taps: usize,
    ) -> Result<()> {
        super::recurrent::conv_history_at(self, x, state, dst, dst_at, t, width, taps)
    }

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
    ) -> Result<()> {
        let _ = fast;
        super::recurrent::gated_delta(self, conv, g, beta, state, out, (n, hv, hk, s, width), snap, at)
    }

    fn attention_bounds(ranges: &[(usize, usize)]) -> Result<Vec<u32>> {
        ranges
            .iter()
            .map(|&(lo, hi)| Ok([u32_of(lo)?, u32_of(hi)?]))
            .collect::<Result<Vec<[u32; 2]>>>()
            .map(|b| b.concat())
    }

    fn reads_quantised(fast: bool, n: usize, d: usize, group: usize) -> bool {
        false
    }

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
    ) -> Result<()> {
        let shape = (n_head, n_head_kv, d);
        super::attention::attention(
            self, q, q_at, kc, vc, ranges, bounds, bounds_at, out, out_at, shape, kq_scale, sinks, kv_type,
        )
    }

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
    ) -> Result<()> {
        super::attention::attention_weigh(
            self,
            bounds,
            bounds_at,
            scores.buffer(),
            stride,
            vc,
            cached,
            out,
            out_at,
            shape1,
            sinks,
        )
    }
}

impl InklingGpu for Gpu {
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
    ) -> Result<()> {
        super::inkling::ink_mix(self, states, count, stride, t0, n, query, nq, embd, out)
    }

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
    ) -> Result<()> {
        super::inkling::ink_clip(self, x, x_at, scale, tau, rows, heads, width, limit)
    }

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
    ) -> Result<()> {
        super::inkling::ink_conv(self, x, kernel, taps, hist, hist_at, out, n, width, nc, snaps)
    }

    fn ink_control(
        &self,
        forget: &mut GpuBuffer,
        cur: &GpuBuffer,
        gain: &GpuBuffer,
        msg: &GpuBuffer,
        msg_at: usize,
        count: usize,
    ) -> Result<()> {
        super::inkling::ink_control(self, forget, cur, gain, msg, msg_at, count)
    }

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
    ) -> Result<()> {
        super::inkling::ink_scores(
            self, q, kc, r, sink, rel_bias, positions, cpos_at, pos_at, bounds_at, scores, shape2, shape3,
        )
    }
}

impl VisionGpu for Gpu {
    fn stage_matrix(self: &std::sync::Arc<Self>, matrix: &Matrix) -> Result<Option<GpuWeights>> {
        matrix.stage_on(self)
    }

    fn vision_add_bias(&self, y: &mut GpuBuffer, bias: &GpuBuffer, count: usize, width: usize) -> Result<()> {
        super::vision::add_bias(self, y, bias, count, width)
    }

    fn vision_layer_norm(
        &self,
        x: &GpuBuffer,
        y: &mut GpuBuffer,
        w: &GpuBuffer,
        b: &GpuBuffer,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        super::vision::layer_norm(self, x, y, w, b, rows, width, eps)
    }

    fn vision_rms_norm_to(
        &self,
        x: &GpuBuffer,
        y: &mut GpuBuffer,
        w: &GpuBuffer,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        super::vision::rms_norm(self, x, y, w, rows, width, eps)
    }

    fn vision_rms_norm(&self, x: &mut GpuBuffer, w: &GpuBuffer, rows: usize, width: usize, eps: f32) -> Result<()> {
        super::vision::rms_norm(self, x, x, w, rows, width, eps)
    }

    fn vision_add(&self, x: &mut GpuBuffer, y: &GpuBuffer, count: usize) -> Result<()> {
        Ok(self.add(x, 0, y, 0, count)?)
    }

    fn vision_clamp(&self, x: &GpuBuffer, y: &mut GpuBuffer, count: usize, low: f32, high: f32) -> Result<()> {
        super::vision::clamp(self, x, y, count, low, high)
    }

    fn vision_clamp_in_place(&self, x: &mut GpuBuffer, count: usize, low: f32, high: f32) -> Result<()> {
        super::vision::clamp(self, x, x, count, low, high)
    }

    fn vision_gelu_tanh(&self, x: &mut GpuBuffer, count: usize) -> Result<()> {
        super::vision::gelu_tanh(self, x, count)
    }

    fn geglu_erf(&self, g: &mut GpuBuffer, u: &GpuBuffer, count: usize) -> Result<()> {
        super::vision::geglu_erf(self, g, u, count)
    }

    fn vision_gelu_exact(&self, x: &mut GpuBuffer, count: usize) -> Result<()> {
        super::vision::gelu_exact(self, x, count)
    }

    fn vision_geglu(&self, g: &mut GpuBuffer, u: &GpuBuffer, count: usize) -> Result<()> {
        Ok(self.gate(g, 0, u, 0, count, Some((2.0 / std::f32::consts::PI).sqrt()))?)
    }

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
    ) -> Result<()> {
        super::vision::by_head(self, src, stride, off, dst, turns, n, heads, d, part)
    }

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
    ) -> Result<()> {
        super::vision::attention_in_tiles(self, q, k, v, out, n, heads, d, divisor, super::vision::SCORE_FLOATS)
    }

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
    ) -> Result<()> {
        super::vision::attention_in_tiles(self, q, k, v, out, n, heads, d, divisor, score_floats)
    }
}
