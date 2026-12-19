//! Rows by index and mixtures of experts on an Apple GPU (`moe.metal`): NVIDIA's kernels' arithmetic.

use tensmath_metal::{Gpu, GpuBuffer};

use super::attention::kernels;
use super::u32_of;
use crate::error::Result;

/// Row `r` of `dst` is row `idx[r]` (from element `idx_at` of `idx`) of `src`, `rows` rows of `width`. The caller
/// promises every index is below `src_rows`.
#[allow(clippy::too_many_arguments)]
pub(super) fn gather_rows(
    gpu: &Gpu,
    src: &GpuBuffer,
    dst: &mut GpuBuffer,
    idx: &GpuBuffer,
    idx_at: usize,
    rows: usize,
    width: usize,
    src_rows: usize,
) -> Result<()> {
    src.check_range(0, 4 * src_rows * width)?;
    dst.check_range(0, 4 * rows * width)?;
    idx.check_range(4 * idx_at, 4 * rows)?;
    if rows * width == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    let count = rows * width;
    let mut bytes = u32_of(width)?.to_le_bytes().to_vec();
    bytes.extend(u32_of(count)?.to_le_bytes());
    // SAFETY: gather_rows(src, dst, idx, GatherShape), a thread a value: it writes dst[0 .. rows * width] and reads
    // idx[0 .. rows] from the offset and src rows idx[r], all inside (checked above) as long as every index is below
    // `src_rows`, which the caller promises (token numbers below n, src holding n rows).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "gather_rows",
            [count.div_ceil(256), 1, 1],
            [256, 1, 1],
            &[(src, 0), (dst, 0), (idx, 4 * idx_at)],
            &bytes,
        )?)
    }
}

/// Model::moe's last step (`moe_combine`): each token's sum over its k experts, in the order chosen, of the expert's
/// output row (by `table`'s rows from `rows_at`) times its down scale and weight (from `weights_at`); with `bias`, each
/// expert row first takes its expert's bias (gpt-oss).
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_combine(
    gpu: &Gpu,
    out: &mut GpuBuffer,
    g: &GpuBuffer,
    table: &GpuBuffer,
    rows_at: usize,
    weights_at: usize,
    n: usize,
    k: usize,
    width: usize,
    bias: Option<(&GpuBuffer, &tensmath_metal::GpuVec)>,
) -> Result<()> {
    out.check_range(0, 4 * n * width)?;
    g.check_range(0, 4 * n * k * width)?;
    table.check_range(4 * rows_at, 4 * n * k)?;
    table.check_range(4 * weights_at, 8 * n * k)?;
    if n * width == 0 {
        return Ok(());
    }
    let (ids, bias_buffer, has_bias) = match bias {
        Some((ids, b)) => {
            ids.check_range(0, 4 * n * k)?;
            (ids, &b.buffer, true)
        }
        None => (g, g, false),
    };
    let lib = kernels(gpu)?;
    let mut bytes = Vec::with_capacity(16);
    for v in [k, width, n * width, usize::from(has_bias)] {
        bytes.extend(u32_of(v)?.to_le_bytes());
    }
    // SAFETY: moe_combine(out, g, rows, w, s, ids, bias, CombineShape), a thread a value: it writes out[0 .. n * width],
    // reads n * k rows, weights and scales of the table (checked), rows of g below n * k (the callers' row numbers index
    // the n * k expert outputs: checked long enough), and with a bias ids of those rows (checked) and bias at ids[row] *
    // width + j (the callers' ids are experts the bias holds `width` values for).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "moe_combine",
            [(n * width).div_ceil(256), 1, 1],
            [256, 1, 1],
            &[
                (out, 0),
                (g, 0),
                (table, 4 * rows_at),
                (table, 4 * weights_at),
                (table, 4 * (weights_at + n * k)),
                (ids, 0),
                (bias_buffer, 0),
            ],
            &bytes,
        )?)
    }
}

/// Model::route on the GPU (`moe_route`): the k experts each of the `n` tokens uses, from the router's logits in `p`
/// (from element `p_at`, made the probabilities in place), into `ids` (from `ids_at`) and `table` (rows from
/// `rows_at`, weights and down scales from `weights_at`).
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_route(
    gpu: &Gpu,
    p: &mut GpuBuffer,
    p_at: usize,
    n: usize,
    n_expert: usize,
    k: usize,
    rule: crate::kernels::steps::MoeRoute,
    bias: Option<&tensmath_metal::GpuVec>,
    down_scales: Option<&tensmath_metal::GpuVec>,
    ids: &mut GpuBuffer,
    ids_at: usize,
    table: &mut GpuBuffer,
    rows_at: usize,
    weights_at: usize,
    floor: f32,
) -> Result<()> {
    use crate::error::Error;
    if rule.n_groups > 64 || (rule.n_groups > 1 && !n_expert.is_multiple_of(rule.n_groups)) {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("{n_expert} experts in {} groups on the GPU (at most 64 groups)", rule.n_groups),
        });
    }
    if n_expert > 1024 || k > n_expert {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("{k} of {n_expert} experts on the GPU (at most 1024)"),
        });
    }
    p.check_range(4 * p_at, 4 * n * n_expert)?;
    ids.check_range(4 * ids_at, 4 * n * k)?;
    table.check_range(4 * rows_at, 4 * n * k)?;
    table.check_range(4 * weights_at, 8 * n * k)?;
    if bias.is_some_and(|b| b.len() < n_expert) || down_scales.is_some_and(|s| s.len() < n_expert) {
        return Err(Error::Unsupported { path: Default::default(), detail: "a bias and a scale an expert".into() });
    }
    if n * k == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    let renormalise = if rule.add_floor { 2 } else { usize::from(rule.renormalise) };
    let mut bytes = Vec::with_capacity(52);
    for v in [n, n_expert, k, rule.gating as usize, usize::from(bias.is_some()), usize::from(down_scales.is_some())] {
        bytes.extend(u32_of(v)?.to_le_bytes());
    }
    bytes.extend(u32_of(rows_at)?.to_le_bytes());
    bytes.extend(u32_of(weights_at)?.to_le_bytes());
    bytes.extend(floor.to_le_bytes());
    bytes.extend(u32_of(renormalise)?.to_le_bytes());
    bytes.extend(rule.weights_scale.to_le_bytes());
    bytes.extend(u32_of(rule.n_groups)?.to_le_bytes());
    bytes.extend(u32_of(rule.n_group_used)?.to_le_bytes());
    let threads = n_expert.next_multiple_of(32);
    let (bias_buffer, scales_buffer) = (bias.map_or(&*p, |b| &b.buffer), down_scales.map_or(&*p, |s| &s.buffer));
    // SAFETY: moe_route(p, bias, down_scales, ids, table, RouteShape), a threadgroup a token of a thread an expert in
    // whole SIMD groups (n_expert at most 1024; n_groups at most 64, dividing n_expert: checked above): it reads and
    // writes n * n_expert floats of p from the offset, writes n * k ids and, in table, n * k values from rows_at and 2 n
    // k from weights_at (all inside, checked above), and reads bias[e] and down_scales[e] for e < n_expert only when
    // flagged (checked long enough).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "moe_route",
            [n, 1, 1],
            [threads, 1, 1],
            &[(&*p, 4 * p_at), (bias_buffer, 0), (scales_buffer, 0), (&*ids, 4 * ids_at), (&*table, 0)],
            &bytes,
        )?)
    }
}
