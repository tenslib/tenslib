//! DeepSeek-V4.1's Engram keys, computed from a directory as DeepseekV41Model computes them: the bucket sizes and
//! offsets, the n-gram multipliers (numpy's generator, written out as steps) and the token map (each token's decoded
//! text, normalized).
//!
//! numpy's generator is reproduced here (SeedSequence, PCG64 and the bounded integer draw), so that the multipliers
//! come out as the converter's do without Python.

use super::*;

const M32: u64 = u32::MAX as u64;

fn is_prime(n: u64) -> bool {
    if n < 2 || n.is_multiple_of(2) {
        return n == 2;
    }
    let mut d = 3;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// The bucket sizes: per Engram layer, per n-gram order from 2 to the maximum, per head, the next prime above the
/// previous one, starting above `engram_vocab_size - 1` for each order, and never one already used; flattened in
/// that order.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek41.py engram_primes
pub(super) fn sizes(layers: usize, max_ngram: usize, heads: usize, vocab: u64) -> Vec<u64> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for _ in 0..layers {
        for _ in 0..max_ngram.saturating_sub(1) {
            let mut cur = vocab - 1;
            for _ in 0..heads {
                let mut c = cur + 1;
                while !is_prime(c) || seen.contains(&c) {
                    c += 1;
                }
                cur = c;
                seen.insert(c);
                out.push(c);
            }
        }
    }
    out
}

/// Each bucket table's offset: the sum of the sizes before it.
pub(super) fn offsets(sizes: &[u64]) -> Vec<u64> {
    sizes.iter().scan(0u64, |acc, &s| Some(std::mem::replace(acc, *acc + s))).collect()
}

/// numpy's `SeedSequence(seed).generate_state(n, uint64)`, for a seed below 2^64.
fn seed_sequence_words(seed: u64, n: usize) -> Vec<u64> {
    let mut entropy = Vec::new();
    let mut s = seed;
    loop {
        entropy.push(s & M32);
        s >>= 32;
        if s == 0 {
            break;
        }
    }
    let mut hc: u64 = 0x43B0_D7E5;
    let mut hashmix = |v: u64| {
        let mut v = v ^ hc;
        hc = hc.wrapping_mul(0x931E_8875) & M32;
        v = v.wrapping_mul(hc) & M32;
        v ^ (v >> 16)
    };
    let mix = |x: u64, y: u64| {
        let r = 0xCA01_F9DDu64.wrapping_mul(x).wrapping_sub(0x4973_F715u64.wrapping_mul(y)) & M32;
        r ^ (r >> 16)
    };
    let mut pool: Vec<u64> = (0..4).map(|i| hashmix(entropy.get(i).copied().unwrap_or(0))).collect();
    for a in 0..4 {
        for b in 0..4 {
            if a != b {
                let h = hashmix(pool[a]);
                pool[b] = mix(pool[b], h);
            }
        }
    }
    for &e in entropy.iter().skip(4) {
        for p in pool.iter_mut() {
            let h = hashmix(e);
            *p = mix(*p, h);
        }
    }
    let mut hb: u64 = 0x8B51_F9DD;
    let words: Vec<u64> = (0..2 * n)
        .map(|i| {
            let mut v = pool[i % 4] ^ hb;
            hb = hb.wrapping_mul(0x58F3_8DED) & M32;
            v = v.wrapping_mul(hb) & M32;
            v ^ (v >> 16)
        })
        .collect();
    (0..n).map(|i| words[2 * i] | (words[2 * i + 1] << 32)).collect()
}

/// numpy's PCG64: a 128-bit LCG with the XSL-RR output, and the buffered 32-bit halves of `next32`.
struct Pcg64 {
    state: u128,
    inc: u128,
    half: Option<u64>,
}

impl Pcg64 {
    const MULT: u128 = (2_549_297_995_355_413_924u128 << 64) | 4_865_540_595_714_422_341u128;

    fn new(seed: u64) -> Self {
        let s = seed_sequence_words(seed, 4);
        let initstate = (u128::from(s[0]) << 64) | u128::from(s[1]);
        let initseq = (u128::from(s[2]) << 64) | u128::from(s[3]);
        let mut g = Pcg64 { state: 0, inc: (initseq << 1) | 1, half: None };
        g.step();
        g.state = g.state.wrapping_add(initstate);
        g.step();
        g
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
    }

    fn next64(&mut self) -> u64 {
        self.step();
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        x.rotate_right(rot)
    }

    fn next32(&mut self) -> u64 {
        if let Some(h) = self.half.take() {
            return h;
        }
        let v = self.next64();
        self.half = Some(v >> 32);
        v & M32
    }
}

/// `numpy.random.default_rng(seed).integers(low, high, size, int64)`, with Lemire's bounded draw on 32-bit halves
/// for a range under 2^32 - 1 and on 64-bit outputs above.
fn numpy_integers(seed: u64, low: u64, high: u64, size: usize) -> Vec<u64> {
    let mut g = Pcg64::new(seed);
    let rng = high - 1 - low;
    let lemire32 = |g: &mut Pcg64| -> u64 {
        let ex = rng + 1;
        let mut m = g.next32() * ex;
        if m & M32 < ex {
            let t = (M32 - rng) % ex;
            while m & M32 < t {
                m = g.next32() * ex;
            }
        }
        m >> 32
    };
    let lemire64 = |g: &mut Pcg64| -> u64 {
        let ex = u128::from(rng) + 1;
        let mut m = u128::from(g.next64()) * ex;
        if (m as u64 as u128) < ex {
            let t = (u128::from(u64::MAX) - u128::from(rng)) % ex;
            while (m as u64 as u128) < t {
                m = u128::from(g.next64()) * ex;
            }
        }
        (m >> 64) as u64
    };
    (0..size)
        .map(|_| {
            low + if rng == 0 {
                0
            } else if rng < M32 {
                lemire32(&mut g)
            } else if rng == M32 {
                g.next32()
            } else if rng < u64::MAX {
                lemire64(&mut g)
            } else {
                g.next64()
            }
        })
        .collect()
}

/// The n-gram hash multipliers: for each Engram layer, `max_ngram` odd multipliers from the generator seeded with
/// 10007 times the layer's id, below 2 * bound with bound = (2^63 - 1) // compressed_vocab // 2, so that a token id
/// times a multiplier cannot overflow int64.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek41.py engram_multipliers
pub(super) fn multipliers(layer_ids: &[u64], max_ngram: usize, compressed_vocab: u64) -> Vec<u64> {
    let bound = ((i64::MAX as u64 / compressed_vocab.max(1)) / 2).max(1);
    layer_ids.iter().flat_map(|&lid| numpy_integers(10007 * lid, 0, bound, max_ngram)).map(|x| x * 2 + 1).collect()
}

/// The compressed token map. Each token id is decoded alone (special tokens kept); its key is the token's own string
/// where that text holds U+FFFD, else the text normalized as below (or the text itself, when that is empty). Tokens
/// with equal keys share a compressed id, numbered in order of first appearance. Returns the map and the number of
/// compressed ids.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek41.py engram_compressed_token_map
pub(super) fn token_map(root: &Path) -> Result<(Vec<i32>, u64)> {
    let path = root.join("tokenizer.json");
    let tokenizer = tenstok::hf::HfTokenizer::from_file(&path)?;
    let normalizer = serde_json::json!({"type": "Sequence", "normalizers": [
        {"type": "NFKC"}, {"type": "NFD"}, {"type": "StripAccents"}, {"type": "Lowercase"},
        {"type": "Replace", "pattern": {"Regex": "[ \t\r\n]+"}, "content": " "},
        {"type": "Replace", "pattern": {"Regex": "^ $"}, "content": "\u{e000}"},
        {"type": "Strip", "strip_left": true, "strip_right": true},
        {"type": "Replace", "pattern": {"String": "\u{e000}"}, "content": " "}]});
    let mut ids: HashMap<String, i32> = HashMap::new();
    let mut lookup = Vec::with_capacity(tokenizer.n_vocab());
    for t in 0..tokenizer.n_vocab() as u32 {
        let text = String::from_utf8_lossy(&tokenizer.decode(&[t], false, true)).into_owned();
        let key = if text.contains('\u{fffd}') {
            tokenizer.token_text(t).unwrap_or_default().to_string()
        } else {
            let normalized = tenstok::hf::HfTokenizer::normalize_str(&normalizer, &text, &path)?;
            if normalized.is_empty() { text } else { normalized }
        };
        let next = ids.len() as i32;
        lookup.push(*ids.entry(key).or_insert(next));
    }
    Ok((lookup, ids.len() as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The small DeepSeek-V4.1 directory's sizes (engram_vocab_size 50, two heads): the converter's file holds
    /// 53, 59, 61, 67, ... for its first layer.
    #[test]
    fn primes_and_offsets() {
        assert_eq!(sizes(1, 3, 2, 50), [53, 59, 61, 67]);
        assert_eq!(offsets(&[53, 59, 61]), [0, 53, 112]);
    }

    /// numpy 2.5.4's `default_rng(seed).integers(low, high, n, dtype=int64)`, on both of Lemire's paths and the exact
    /// 2^32 - 1 range, and the small DeepSeek-V4.1 directory's multipliers as the converter wrote them (layers 1 and 4,
    /// n-grams of 4, its tokenizer's 99092 compressed ids).
    #[test]
    fn numpy_draws() {
        assert_eq!(numpy_integers(10007, 0, 1000, 6), [149, 823, 619, 51, 547, 386]);
        assert_eq!(numpy_integers(0, 0, (1 << 32) - 1, 3), [3653403230, 2735729614, 2195314464]);
        assert_eq!(numpy_integers((1 << 40) + 7, 5, 1 << 40, 3), [912388923445, 280710990239, 169094680328]);
        assert_eq!(
            multipliers(&[1, 4], 4, 99092),
            [
                76632096046245,
                4839876093313,
                35959672319349,
                73987337458391,
                82260218638837,
                5037792023067,
                73653454411355,
                18954862957863
            ]
        );
    }
}
