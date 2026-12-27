//! # Resizing an image as transformers does
//!
//! The image processors of the vision models resize with torchvision's antialiased bicubic filter on 8-bit
//! pixels, which is PyTorch's `upsample_bicubic2d_aa` for `uint8`: a separable filter with 16-bit integer weights,
//! across each row first and then down each column, the result of each pass rounded to 8 bits.
//!
//! ```text
//!   [H, W, 3] u8 --rows: W -> W'--> [H, W', 3] u8 --columns: H -> H'--> [H', W', 3] u8
//!                 (a pass whose size does not change is left out, rounding and all)
//! ```
//!
//! For one output position along an axis of `n_in` values resized to `n_out`:
//!
//! ```text
//!   scale   = n_in / n_out                          support = 2 * max(scale, 1)
//!   center  = scale * (i + 0.5)
//!   first   = max(trunc(center - support + 0.5), 0)
//!   count   = min(trunc(center + support + 0.5), n_in) - first
//!   w_j     = cubic((j + first - center + 0.5) / max(scale, 1)),  then divided by their sum
//! ```
//!
//! with Keys' cubic for a = -0.5. The weights of the whole axis are then scaled by `2^p`, where `p` is the
//! largest precision (at most 22) at which the axis's largest weight still fits 16 bits, and rounded half away
//! from zero. A value of the result is `clamp((sum_j v_j * w_j + 2^(p-1)) >> p, 0, 255)`.
//!
//! This is the path PyTorch takes with AVX2. PyTorch's plain path differs from it in one case, a result one pixel
//! wide. Compared with torch 2.15.0 and 2.11.0 on 108 images of 54 pairs of sizes, enlarging and reducing: every
//! byte the same.
//!
//! A fixed-point bicubic in the manner of Pillow is a different filter and is not here.

// UPSTREAM pytorch v2.15.0 aten/src/ATen/native/UpSampleKernel.cpp _compute_indices_min_size_weights_aa,
// _compute_indices_int16_weights_aa, upsample_bicubic2d_aa
// UPSTREAM pytorch v2.15.0 aten/src/ATen/native/cpu/UpSampleKernelAVXAntialias.h: the pass order and rounding
// UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd-image.cpp img_tool::resize_pillow: llama.cpp's own filter
// The maintainers compare these filters with Pillow's and torchvision's on the test image below.

/// Keys' cubic convolution kernel with a = -0.5 (PyTorch's `bicubic_aa_filter`).
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// The weights of one output position: the first input value they apply to, and one weight for it and each of
/// the values after it.
struct Taps {
    first: usize,
    weights: Vec<i32>,
}

/// The integer weights of every output position of an axis resized from `n_in` to `n_out`, and their precision
/// (the number of bits a sum of products is shifted by).
fn axis_taps(n_in: usize, n_out: usize, filter: Filter) -> (Vec<Taps>, u32) {
    let scale = n_in as f64 / n_out as f64;
    let reach = if filter == Filter::Bicubic { 2.0 } else { 3.0 };
    let support = if scale >= 1.0 { reach * scale } else { reach };
    let most = support.ceil() as usize * 2 + 1;
    let inverse = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut largest = 0.0f64;
    let exact: Vec<(usize, Vec<f64>)> = (0..n_out)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            // `as i64` truncates toward zero, as the C cast does.
            let first = ((center - support + 0.5) as i64).max(0) as usize;
            let end = ((center + support + 0.5) as i64).min(n_in as i64);
            let count = (end - first as i64).clamp(0, most as i64) as usize;
            // The cubic's sources multiply by the inverse scale and Lanczos's divide by the scale, which can differ in the
            // last bit.
            let weight = |away: f64| match filter {
                Filter::Bicubic => cubic(away * inverse),
                _ => lanczos(away / scale.max(1.0)),
            };
            let mut weights: Vec<f64> = (0..count).map(|j| weight((j + first) as f64 - center + 0.5)).collect();
            // Summed in order, as the source does: the order decides the last bit.
            let total = weights.iter().fold(0.0, |sum, w| sum + w);
            if total != 0.0 {
                for w in &mut weights {
                    *w /= total;
                    largest = largest.max(*w);
                }
            }
            (first, weights)
        })
        .collect();
    let mut precision = if filter == Filter::LanczosPillow { 22 } else { 0 };
    while precision < 22 && ((0.5 + largest * f64::from(1u32 << (precision + 1))) as i64) < (1 << 15) {
        precision += 1;
    }
    let taps = (exact.into_iter())
        .map(|(first, weights)| {
            let weights = (weights.iter())
                .map(|w| {
                    let scaled = w * f64::from(1u32 << precision);
                    (if scaled < 0.0 { scaled - 0.5 } else { scaled + 0.5 }) as i32
                })
                .collect();
            Taps { first, weights }
        })
        .collect();
    (taps, precision)
}

/// The filter a picture is resized with, each widened by the scale where it is reduced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Filter {
    /// torchvision's bicubic for 8-bit pictures: weights of 16 bits.
    Bicubic,
    /// torchvision's Lanczos (a = 3) for them, the same way.
    Lanczos,
    /// Pillow's Lanczos: weights of 22 bits after the point.
    LanczosPillow,
}

/// The Lanczos window of size 3 at `x`.
fn lanczos(x: f64) -> f64 {
    // The weights are rounded to 22 bits at most, so the last bit of the platform's sine does not matter.
    let sinc = |v: f64| if v == 0.0 { 1.0 } else { (v * std::f64::consts::PI).sin() / (v * std::f64::consts::PI) };
    if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 }
}

/// One value of the result: the weighted sum of `values` (every `step`-th of them from `start`), rounded and
/// held to 8 bits.
fn tap(values: &[u8], start: usize, step: usize, weights: &[i32], precision: u32) -> u8 {
    let mut sum: i64 = 1 << (precision - 1);
    for (j, &weight) in weights.iter().enumerate() {
        sum += i64::from(values[start + j * step]) * i64::from(weight);
    }
    (sum >> precision).clamp(0, 255) as u8
}

/// Resizes 8-bit pixels (`height` rows of `width` pixels of `channels` values each) to `to_height` rows of
/// `to_width`, with torchvision's antialiased bicubic filter.
///
/// # Panics
///
/// If `pixels` is not `height * width * channels` values, or a size is zero.
pub fn resize_bicubic_aa(
    pixels: &[u8],
    height: usize,
    width: usize,
    channels: usize,
    to_height: usize,
    to_width: usize,
) -> Vec<u8> {
    resize(pixels, height, width, channels, to_height, to_width, Filter::Bicubic)
}

/// [`resize_bicubic_aa`] with a filter of choice.
///
/// # Panics
///
/// As [`resize_bicubic_aa`].
pub(crate) fn resize(
    pixels: &[u8],
    height: usize,
    width: usize,
    channels: usize,
    to_height: usize,
    to_width: usize,
    filter: Filter,
) -> Vec<u8> {
    assert_eq!(pixels.len(), height * width * channels, "the pixels are not height x width x channels");
    assert!(height > 0 && width > 0 && to_height > 0 && to_width > 0, "an image side of zero");
    // Across each row.
    let rows = if to_width == width {
        pixels.to_vec()
    } else {
        let (taps, precision) = axis_taps(width, to_width, filter);
        let mut out = vec![0u8; height * to_width * channels];
        for (y, row) in out.chunks_exact_mut(to_width * channels).enumerate() {
            let from = &pixels[y * width * channels..(y + 1) * width * channels];
            for (x, taps) in taps.iter().enumerate() {
                for c in 0..channels {
                    row[x * channels + c] = tap(from, taps.first * channels + c, channels, &taps.weights, precision);
                }
            }
        }
        out
    };
    if to_height == height {
        return rows;
    }
    // Down each column.
    let (taps, precision) = axis_taps(height, to_height, filter);
    let stride = to_width * channels;
    let mut out = vec![0u8; to_height * stride];
    for (row, taps) in out.chunks_exact_mut(stride).zip(&taps) {
        for (x, value) in row.iter_mut().enumerate() {
            *value = tap(&rows, taps.first * stride + x, stride, &taps.weights, precision);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest;

    /// The test image the filters are compared on: made by a formula, so that only the hash of each result need
    /// be kept here.
    fn pattern(height: usize, width: usize) -> Vec<u8> {
        let mut pixels = Vec::with_capacity(height * width * 3);
        for y in 0..height {
            for x in 0..width {
                for c in 0..3 {
                    pixels.push(((x * 31 + y * 17 + c * 101 + (x * y % 7) * 13 + (x ^ y) * 3) % 256) as u8);
                }
            }
        }
        pixels
    }

    /// torch's results for the pattern at some sizes (torch 2.15.0, `torch.nn.functional.interpolate` on uint8
    /// with mode bicubic and antialias, which is what torchvision's resize calls): enlarged, reduced, each axis
    /// alone, a single row and column, and sizes whose supports are cut at the edges.
    #[test]
    fn resizing_gives_torchs_bytes() {
        let cases: &[(usize, usize, usize, usize, &str)] = &[
            (64, 96, 224, 320, "a73bd877bd79b606e9b4045acb9747e49caacae8eaf36c1e4d05bc99d5c49bdb"),
            (333, 500, 320, 512, "20e04b468f5e3d1b227aa035271cfc719458a1660ee8ee192bbc5824e87b0d72"),
            (100, 100, 37, 211, "1a2ffdaa46a9cb0a1d4fa5c07ce08959fb7efad79915e973c7f14b1d9ff0f9de"),
            (50, 300, 50, 123, "ce6056da19b8c85d6b936203f6fb459ba80ce9287d81772c8541f86c1d9998a0"),
            (77, 31, 200, 31, "b1465c2a0b554cb118735c05fe300ec6209328fd5e2f4c3d5512a92b323caa89"),
            (9, 9, 300, 300, "cfb5331802165108f9bd075773004fdb223363ae7681757986c2ae35e4fdec9f"),
            (700, 500, 64, 96, "351bc5cccbdf49ff1c1ee9bc333a50196203558410663061c5ecfab0948e9537"),
            (5, 7, 4, 9, "7ed1d8eec8761b1954d42b80b715b9e1b4b1c324a965926d75cf09f317b7a392"),
            (1, 50, 32, 64, "0d252c9f51a6a437a5d54bcbd84f2a356ca5b146be4c252ffc256205593da123"),
            (300, 1, 64, 32, "c85615f99113d8ddb32ddd7c92c9d90e5845cf1034be086ae987911b9eaa38c8"),
        ];
        for &(height, width, to_height, to_width, expected) in cases {
            let resized = resize_bicubic_aa(&pattern(height, width), height, width, 3, to_height, to_width);
            let hash: String = sha2::Sha256::digest(&resized).iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(hash, expected, "{height}x{width} to {to_height}x{to_width}");
        }
        // The same size is the same image.
        assert_eq!(resize_bicubic_aa(&pattern(8, 9), 8, 9, 3, 8, 9), pattern(8, 9));
    }
}
