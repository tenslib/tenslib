//! deepseek2's latent attention on the GPU, as `Model::latent_attention` and `Model::absorbed_attention`.

use super::*;

impl Model {
    /// [`Model::latent_attention`] on the GPU, step for step and with the same bits: deepseek2's attention
    /// for the `n` tokens of `h` (the block's normed input), before `attn_output`, into `out` (`n * n_head *
    /// d_v` values). The query and key heads are laid out with the rotated part first and the values
    /// padded to `d_k` (`Gpu::copy_cols`), then RoPE, the cache and the attention are those of every block.
    /// `rope`: the cos/sin table, its first element for these tokens, the tokens' visible runs and their
    /// bounds' first element (as `forward_gpu` passes them to `Gpu::attention`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn latent_attention_on_gpu(
        &self,
        gpu: &kernels::gpu::Gpu,
        m: &crate::model::Mla,
        gb: &GpuBlock,
        h: &crate::kernels::gpu::GpuBuffer,
        out: &mut crate::kernels::gpu::pool::PooledBuffer,
        n: usize,
        il: usize,
        start: usize,
        kv: &mut kernels::gpu::GpuKv,
        kq_scale: f32,
        rope: (&crate::kernels::gpu::GpuBuffer, usize, &[(usize, usize)], usize),
    ) -> Result<()> {
        let c = &self.config;
        let ml = c.mla.expect("a latent-attention block has its sizes");
        let (cs, cs_at, ranges, bounds_at) = rope;
        let (heads, dk, dn, dr, dv, lora) = (c.n_head, ml.d_k, ml.d_nope, ml.d_rope, ml.d_v, ml.kv_lora_rank);
        let rows = n * heads;
        // The query: attn_q, or attn_q_a, its norm, then attn_q_b.
        let mut qq = gpu.scratch(rows * dk)?;
        let mut linears = gb.qkv.iter();
        // attn_q_a (or attn_q) and attn_kv_a read the same rows: made ready (packed, in the fast mode) once.
        let mut input = FastInput::new(self, h, 0, c.n_embd, n);
        match &m.q_a {
            Some((a, _)) => {
                let rank = ml.q_lora_rank;
                let mut t = gpu.scratch(n * rank)?;
                self.linear_on_gpu_from(gpu, a, linears.next().expect("attn_q_a"), &mut input, t.buffer_mut(), 0)?;
                let norm = gb.q_norm.as_ref().expect("the query compression's norm");
                gpu.rms_norm_in_place(t.buffer_mut(), 0, norm, n, rank, c.eps)?;
                self.linear_on_gpu(gpu, &m.q, linears.next().expect("attn_q_b"), t.buffer(), n, qq.buffer_mut(), 0, 0)?;
            }
            None => {
                self.linear_on_gpu_from(gpu, &m.q, linears.next().expect("attn_q"), &mut input, qq.buffer_mut(), 0)?
            }
        }
        // The latent, normed, and the shared rotated key part.
        let mut ckv = gpu.scratch(n * (lora + dr))?;
        self.linear_on_gpu_from(gpu, &m.kv_a, linears.next().expect("attn_kv_a_mqa"), &mut input, ckv.buffer_mut(), 0)?;
        drop(input);
        let mut latent = gpu.scratch(n * lora)?;
        gpu.copy_cols(ckv.buffer(), lora + dr, 0, 1, latent.buffer_mut(), lora, 0, lora, n, false)?;
        let norm = gb.k_norm.as_ref().expect("the latent's norm");
        gpu.rms_norm_in_place(latent.buffer_mut(), 0, norm, n, lora, c.eps)?;
        let kv_b = match &m.kv {
            crate::model::MlaKv::Decompressed(kv_b) => kv_b,
            crate::model::MlaKv::Absorbed { k_b, v_b } => {
                let parts = (qq.buffer(), ckv.buffer(), latent.buffer());
                return self.absorbed_attention_on_gpu(gpu, k_b, v_b, parts, out, n, il, start, kv, kq_scale, rope);
            }
        };
        let mut kvb = gpu.scratch(rows * (dn + dv))?;
        self.linear_on_gpu(gpu, kv_b, linears.next().expect("attn_kv_b"), latent.buffer(), n, kvb.buffer_mut(), 0, 0)?;
        // Q and K heads [rotated, unrotated]; V heads [values, zeros].
        let (mut q, mut k, mut v) = (gpu.scratch(rows * dk)?, gpu.scratch(rows * dk)?, gpu.scratch(rows * dk)?);
        gpu.copy_cols(qq.buffer(), dk, dn, 1, q.buffer_mut(), dk, 0, dr, rows, false)?;
        gpu.copy_cols(qq.buffer(), dk, 0, 1, q.buffer_mut(), dk, dr, dn, rows, false)?;
        gpu.copy_cols(ckv.buffer(), lora + dr, lora, heads, k.buffer_mut(), dk, 0, dr, rows, false)?;
        gpu.copy_cols(kvb.buffer(), dn + dv, 0, 1, k.buffer_mut(), dk, dr, dn, rows, false)?;
        gpu.copy_cols(kvb.buffer(), dn + dv, dn, 1, v.buffer_mut(), dk, 0, dv, rows, true)?;
        gpu.rope_qk(q.buffer_mut(), k.buffer_mut(), cs, cs_at, n, heads, heads, dk, dr, false)?;
        let kvw = heads * dk;
        let (kd, vd) = (&mut kv.k[il], &mut kv.v[il]);
        gpu.kv_store2(k.buffer(), v.buffer(), kd, vd, start * kvw, n * kvw)?;
        if self.flash_attention(dk, n) {
            // The fast mode's prompts: one pass on the tensor cores, whose output rows are the values alone.
            let (kc, vc, out) = (&kv.k[il], &kv.v[il], out.buffer_mut());
            return gpu.latent_flash(
                q.buffer(),
                kc,
                vc,
                ranges,
                cs,
                bounds_at,
                out,
                (heads, heads),
                (dk, dv),
                kq_scale,
            );
        }
        let mut a = gpu.scratch(rows * dk)?;
        let fast = self.precision == crate::model::Precision::Fast;
        gpu.attention(
            q.buffer(),
            0,
            &kv.k[il],
            &kv.v[il],
            ranges,
            cs,
            bounds_at,
            a.buffer_mut(),
            0,
            heads,
            heads,
            dk,
            kq_scale,
            fast,
            None,
            Default::default(),
        )?;
        gpu.copy_cols(a.buffer(), dk, 0, 1, out.buffer_mut(), dv, 0, dv, rows, false)?;
        Ok(())
    }

    /// [`Model::absorbed_attention`] on the GPU, step for step and with the same bits, from the query `qq`,
    /// `attn_kv_a_mqa`'s output `ckv` and the normed latent (`parts`): per head the unrotated query through
    /// its rows of `attn_k_b` (a product of a row range, laid out into the head's place), the [rotated key,
    /// latent] rows, the attention of every head at once over the one key head (each head's values are its own
    /// sums, so they are those of the CPU, which takes them so too), then per head its output's latent part through
    /// its rows of `attn_v_b`.
    ///
    /// DECISION: every head in one call: the score kernel shares a group out over its blocks itself, and the values
    /// kernel takes chunks narrower than a halving where a group needs them. The alternative, a few heads at a time
    /// (four of 576 values, the score kernel's room for queries), takes several calls of the three attention
    /// kernels and their copies a block; on a model with 20 heads, generation is about a fifth faster in one call.
    /// Models with fewer heads, and prompts, run at the same speed either way.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn absorbed_attention_on_gpu(
        &self,
        gpu: &kernels::gpu::Gpu,
        k_b: &kernels::Matrix,
        v_b: &kernels::Matrix,
        parts: (&crate::kernels::gpu::GpuBuffer, &crate::kernels::gpu::GpuBuffer, &crate::kernels::gpu::GpuBuffer),
        out: &mut crate::kernels::gpu::pool::PooledBuffer,
        n: usize,
        il: usize,
        start: usize,
        kv: &mut kernels::gpu::GpuKv,
        kq_scale: f32,
        rope: (&crate::kernels::gpu::GpuBuffer, usize, &[(usize, usize)], usize),
    ) -> Result<()> {
        let c = &self.config;
        let ml = c.mla.expect("a latent-attention block has its sizes");
        let (qq, ckv, latent) = parts;
        let (cs, cs_at, ranges, bounds_at) = rope;
        let (heads, dk, dn, dr, dv, lora) = (c.n_head, ml.d_k, ml.d_nope, ml.d_rope, ml.d_v, ml.kv_lora_rank);
        let row = dr + lora;
        let kb = Weights { matrix: k_b, gpu: k_b.on_gpu()?.map(HeldWeights::Once) };
        let vb = Weights { matrix: v_b, gpu: v_b.on_gpu()?.map(HeldWeights::Once) };
        // q: per head [rotated, the unrotated part through attn_k_b].
        let mut q = gpu.scratch(n * heads * row)?;
        gpu.copy_cols(qq, dk, dn, 1, q.buffer_mut(), row, 0, dr, n * heads, false)?;
        // One token: the heads' products in one launch each, the heads as a mixture's experts are (slot h reads
        // head h's input and rows), the arithmetic of one token's product, so the same bits as head by head.
        // Head by head, a generated token took about 90 launches a block.
        let fast = self.precision == crate::model::Precision::Fast;
        let ids = self.gpu_forward.as_deref().and_then(|g| g.head_ids.as_ref()).map(|v| v.buffer());
        let one = n == 1 && kb.gpu.is_some() && vb.gpu.is_some() && ids.is_some();
        let heads_product = |w: &kernels::gpu::GpuWeights,
                             expert_rows: usize,
                             x: &crate::kernels::gpu::GpuBuffer,
                             cols: usize,
                             dst: &mut crate::kernels::gpu::GpuBuffer|
         -> Result<()> {
            let ids = ids.expect("one token");
            if fast && let Some(packing) = w.fast_packing() {
                let packed = gpu.pack(x, 0, heads, cols, packing)?;
                return Ok(gpu.product_fast_moe(
                    w,
                    heads,
                    expert_rows,
                    0,
                    expert_rows,
                    ids,
                    0,
                    heads,
                    &packed,
                    true,
                    dst,
                    0,
                    None,
                    false,
                )?);
            }
            if fast && let Some(rewrite) = w.fast_rewrite() {
                let rounded = gpu.rewrite(x, 0, heads, cols, rewrite)?;
                return Ok(gpu.product_one_moe(
                    w,
                    heads,
                    expert_rows,
                    0,
                    expert_rows,
                    ids,
                    0,
                    heads,
                    rounded.buffer(),
                    0,
                    cols,
                    dst,
                    0,
                    None,
                    false,
                )?);
            }
            Ok(gpu.product_one_moe(
                w,
                heads,
                expert_rows,
                0,
                expert_rows,
                ids,
                0,
                heads,
                x,
                0,
                cols,
                dst,
                0,
                None,
                false,
            )?)
        };
        if one {
            let (mut nope, mut absorbed) = (gpu.scratch(heads * dn)?, gpu.scratch(heads * lora)?);
            gpu.copy_cols(qq, dk, 0, 1, nope.buffer_mut(), dn, 0, dn, heads, false)?;
            heads_product(kb.gpu.as_deref().expect("checked"), lora, nope.buffer(), dn, absorbed.buffer_mut())?;
            gpu.copy_cols(absorbed.buffer(), lora, 0, 1, q.buffer_mut(), row, dr, lora, heads, false)?;
        }
        let mut q_nope = gpu.scratch(n * dn)?;
        for hd in (0..heads).filter(|_| !one) {
            gpu.copy_cols(qq, heads * dk, hd * dk, 1, q_nope.buffer_mut(), dn, 0, dn, n, false)?;
            let mut input = FastInput::new(self, q_nope.buffer(), 0, dn, n);
            let (at, stride) = (hd * row + dr, heads * row);
            product_into(gpu, &mut input, &kb, hd * lora, lora, q.buffer_mut(), at, stride, None, false, 1.0)?;
        }
        // One cached row per token: [rotated key, latent]; the value row the latent and zeros.
        let (mut k, mut v) = (gpu.scratch(n * row)?, gpu.scratch(n * row)?);
        gpu.copy_cols(ckv, lora + dr, lora, 1, k.buffer_mut(), row, 0, dr, n, false)?;
        gpu.copy_cols(latent, lora, 0, 1, k.buffer_mut(), row, dr, lora, n, false)?;
        gpu.copy_cols(latent, lora, 0, 1, v.buffer_mut(), row, 0, lora, n, true)?;
        gpu.rope_qk(q.buffer_mut(), k.buffer_mut(), cs, cs_at, n, heads, 1, row, dr, false)?;
        let (kd, vd) = (&mut kv.k[il], &mut kv.v[il]);
        gpu.kv_store2(k.buffer(), v.buffer(), kd, vd, start * row, n * row)?;
        let few = fast && self.latent_flash_for_few(n, start + n, row, lora);
        if few || self.flash_attention(row, n) {
            // The fast mode: one pass on the tensor cores, its output rows the latent alone, then as below.
            let mut og = gpu.scratch(n * heads * lora)?;
            let (kc, vc, shape) = (&kv.k[il], &kv.v[il], (row, lora));
            gpu.latent_flash(q.buffer(), kc, vc, ranges, cs, bounds_at, og.buffer_mut(), (heads, 1), shape, kq_scale)?;
            if one {
                let vb = vb.gpu.as_deref().expect("checked");
                return heads_product(vb, dv, og.buffer(), lora, out.buffer_mut());
            }
            let mut o_h = gpu.scratch(n * lora)?;
            for hd in 0..heads {
                gpu.copy_cols(og.buffer(), heads * lora, hd * lora, 1, o_h.buffer_mut(), lora, 0, lora, n, false)?;
                let mut input = FastInput::new(self, o_h.buffer(), 0, lora, n);
                let dst = out.buffer_mut();
                product_into(gpu, &mut input, &vb, hd * dv, dv, dst, hd * dv, heads * dv, None, false, 1.0)?;
            }
            return Ok(());
        }
        // The attention of every head, then each head's latent through attn_v_b.
        let at_once = heads;
        let (mut og, mut o_h) = (gpu.scratch(n * at_once * row)?, gpu.scratch(n * lora)?);
        // One token: every head's attention output in one buffer, a group's at its heads' place.
        let mut o_all = if one { Some(gpu.scratch(heads * row)?) } else { None };
        for first in (0..heads).step_by(at_once) {
            // Every head at once (`at_once`): the attention reads the queries where they are.
            let width = at_once * row;
            let (kc, vc) = (&kv.k[il], &kv.v[il]);
            let (og_buf, og_at) = match o_all.as_mut() {
                Some(all) => (all.buffer_mut(), first * row),
                None => (og.buffer_mut(), 0),
            };
            gpu.attention(
                q.buffer(),
                first * row,
                kc,
                vc,
                ranges,
                cs,
                bounds_at,
                og_buf,
                og_at,
                at_once,
                1,
                row,
                kq_scale,
                fast,
                None,
                Default::default(),
            )?;
            if o_all.is_some() {
                continue;
            }
            for i in 0..at_once {
                let hd = first + i;
                gpu.copy_cols(og.buffer(), width, i * row, 1, o_h.buffer_mut(), lora, 0, lora, n, false)?;
                let mut input = FastInput::new(self, o_h.buffer(), 0, lora, n);
                let dst = out.buffer_mut();
                product_into(gpu, &mut input, &vb, hd * dv, dv, dst, hd * dv, heads * dv, None, false, 1.0)?;
            }
        }
        if let Some(all) = o_all {
            let mut latents = gpu.scratch(heads * lora)?;
            gpu.copy_cols(all.buffer(), row, 0, 1, latents.buffer_mut(), lora, 0, lora, heads, false)?;
            heads_product(vb.gpu.as_deref().expect("checked"), dv, latents.buffer(), lora, out.buffer_mut())?;
        }
        Ok(())
    }
}
