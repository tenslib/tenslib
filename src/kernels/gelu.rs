//! # The exact GELU as a gate, the same bits on every device
//!
//! ```text
//!   gelu(x) = x * Phi(x)        Phi: the normal distribution's integral, (1 + erf(x / sqrt(2))) / 2
//! ```
//!
//! tensmath's `gelu_erf` works in float64, which Apple's GPUs do not have. This one is defined in float32 operations that
//! all three devices share (sums, products, one division, the defined `exp`), each rounded as written:
//!
//! ```text
//!   a = |x|      t = 1 / (1 + 0.3 a)      q = P(t) * exp(-0.5 a a)      the tail 1 - Phi(a)
//!   gelu(x) = x - x q   for x >= 0,       x q   for x < 0
//! ```
//!
//! `P` is a polynomial of degree 8 fitted to `(1 - Phi(a)) exp(a a / 2)` for a from 0 to 14.5, where the tail leaves
//! float32's range; the fit is within 6e-8 of it, relatively. Over -14 to 14 the result is within 2.4e-7 of the exact
//! value, and within 5e-7 of it relatively for x > 0. (The tanh form, [`super::geglu`], is up to 5e-4 away.)
//!
//! The GPUs' kernels, `geglu_erf` in `cuda/graph/forward.cu` and `metal/vision.metal`, are these operations.

use super::{math, pool};

/// `t`'s factor.
const C: f32 = 0.3;
/// `P`'s coefficients, highest power first.
const P: [f32; 9] = [
    0.038_407_57,
    -0.169_308_3,
    0.228_953_42,
    -0.076_841_444,
    0.142_766_43,
    0.094_585_404,
    0.121_945_37,
    0.119_484_19,
    7.373_144_4e-6,
];

/// `g = gelu(g) * u`, the exact GELU of the gate times the up values, in place on `g`.
pub fn geglu_erf(g: &mut [f32], u: &[f32]) {
    debug_assert_eq!(g.len(), u.len());
    gelu_with(g, |i, gelu| gelu * u[i]);
}

/// `x = gelu(x)` in place, the exact GELU: [`geglu_erf`] without the second factor.
pub fn gelu_exact(x: &mut [f32]) {
    gelu_with(x, |_, gelu| gelu);
}

/// `x[i] = finish(i, gelu(x[i]))` for every i, over the thread pool.
fn gelu_with(x: &mut [f32], finish: impl Fn(usize, f32) -> f32 + Sync) {
    const PER_TASK: usize = 2048;
    /// Values a run: their exponentials stay on the stack.
    const RUN: usize = 256;
    pool::global().for_each_chunk_mut(x, PER_TASK, |task, piece| {
        let mut e = [0.0f32; RUN];
        for (run, values) in piece.chunks_mut(RUN).enumerate() {
            let e = &mut e[..values.len()];
            for (e, x) in e.iter_mut().zip(values.iter()) {
                let a = x.abs();
                *e = -0.5 * a * a;
            }
            math::exp_slice(e);
            for (i, (x, e)) in values.iter_mut().zip(e.iter()).enumerate() {
                let t = 1.0 / (1.0 + C * x.abs());
                let q = P[1..].iter().fold(P[0], |q, p| q * t + p) * e;
                *x = finish(task * PER_TASK + run * RUN + i, if *x < 0.0 { *x * q } else { *x - *x * q });
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Within 3e-7 of the float64 GELU everywhere, and the values that need no approximation.
    #[test]
    fn the_float32_gelu_is_the_exact_one() {
        let x: Vec<f32> = (-60_000..=60_000).map(|i| i as f32 * 2.5e-4).collect();
        let (mut got, mut want) = (x.clone(), x.clone());
        geglu_erf(&mut got, &vec![1.0; x.len()]);
        crate::kernels::gelu_erf(&mut want);
        for ((x, got), want) in x.iter().zip(&got).zip(&want) {
            let limit = 3e-7f32.max(want.abs() * 5e-7);
            assert!((got - want).abs() <= limit, "gelu({x}) = {got}, not {want}");
        }
        let mut ends = [0.0f32, -0.0, 40.0, -40.0, f32::NAN];
        geglu_erf(&mut ends, &[2.0; 5]);
        assert_eq!(ends[..4], [0.0, 0.0, 80.0, 0.0]);
        assert!(ends[4].is_nan());
    }
}
