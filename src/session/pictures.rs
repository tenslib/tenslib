//! # Pictures in a prompt
//!
//! A prompt is a list of token ids. A picture's embeddings ([`crate::vision`]) are no tokens, yet they take
//! places in the prompt, and the session's cache of earlier results is found again by comparing prompts. So each
//! place a picture takes gets an id of its own kind, which says which picture and which of its embeddings:
//!
//! ```text
//!   ... <|vision_start|> <|image_pad|> <|vision_end|> ...          the prompt as the tokenizer gives it
//!   ... <|vision_start|> P(3,0) P(3,1) ... P(3,69) <|vision_end|>  with picture 3's 70 embeddings placed
//!
//!   P(slot, index) = 0x8000_0000 | slot << 16 | index              no vocabulary has ids this large
//! ```
//!
//! The same picture gets the same slot while the session holds it, so a conversation's next request finds its
//! picture's results in the cache as it finds its tokens'. [`forward`] runs such a prompt: tokens through the
//! embedding table, a picture's places with its embeddings and their rotary positions.
//!
//! This follows transformers: the chat template writes one `<|image_pad|>` between `<|vision_start|>` and
//! `<|vision_end|>`, the processor repeats it once for each embedding, and the model puts the picture's embeddings
//! in place of those tokens' embeddings. On a grid, with p the position right after `<|vision_start|>`, the
//! embedding at row r and column c of the merged grid gets the rotary positions (p, p + r, p + c).
//!
//! This module does not compute embeddings (the projector does) and knows nothing of chat templates.

// UPSTREAM transformers v5.22.2 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLModel.get_placeholder_mask,
// Qwen3VLModel.get_vision_position_ids

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::model::{Logits, Model, kv_cache::KvCache};
use crate::vision::{Embeddings, Placing, Projector, image::Image};

/// The ids from here on stand for places of pictures.
pub(super) const FIRST: u32 = 0x8000_0000;
/// The most embeddings a picture may have, and the most pictures a session holds at once.
const PLACES: usize = 1 << 16;
const SLOTS: usize = 1 << 15;

/// A picture the session holds: the image, to know it again, and its embeddings.
#[derive(Debug)]
struct Picture {
    image: Arc<Image>,
    embeddings: Embeddings,
    placing: Placing,
}

/// The pictures of a session's conversation, each in a slot.
#[derive(Debug, Default)]
pub(super) struct Pictures {
    slots: Vec<Option<Picture>>,
}

/// The tokens before and after a picture's places, where the chat template writes none itself (`Projector::around`).
pub(super) type Around = (Option<u32>, Option<u32>);

fn unsupported(detail: String) -> Error {
    Error::Unsupported { path: Default::default(), detail }
}

/// Which picture's place an id is: the slot and the embedding's index. `None` for a token.
pub(super) fn place(id: u32) -> Option<(usize, usize)> {
    (id >= FIRST).then(|| (((id - FIRST) >> 16) as usize, (id & 0xffff) as usize))
}

impl Pictures {
    /// The slots of `images`, in their order: each one's slot if the session holds it already, else a new slot
    /// with its embeddings from `projector`. Pictures that neither `kept` (the cached prompt) nor `images` use
    /// are let go first.
    pub(super) fn slots_of(
        &mut self,
        images: &[Arc<Image>],
        projector: &Projector,
        kept: &[u32],
    ) -> Result<Vec<usize>> {
        let mut used = vec![false; self.slots.len()];
        for (slot, _) in kept.iter().filter_map(|&id| place(id)) {
            used[slot] = true;
        }
        for (slot, used) in self.slots.iter_mut().zip(&used) {
            let wanted = slot.as_ref().is_some_and(|held| images.iter().any(|image| **image == *held.image));
            if !used && !wanted {
                *slot = None;
            }
        }
        images
            .iter()
            .map(|image| {
                let held = |slot: &Option<Picture>| slot.as_ref().is_some_and(|held| *held.image == **image);
                if let Some(slot) = self.slots.iter().position(held) {
                    return Ok(slot);
                }
                let started = std::time::Instant::now();
                let embeddings = projector.embed(image)?;
                log::info!(
                    "a picture of {} x {} pixels: {} x {} embeddings in {:.2} s",
                    image.width,
                    image.height,
                    embeddings.rows,
                    embeddings.cols,
                    started.elapsed().as_secs_f64()
                );
                if embeddings.rows * embeddings.cols > PLACES {
                    return Err(unsupported("the picture is too large: more than 65,536 embeddings".into()));
                }
                let picture = Some(Picture { image: Arc::clone(image), embeddings, placing: projector.placing() });
                match self.slots.iter().position(Option::is_none) {
                    Some(free) => {
                        self.slots[free] = picture;
                        Ok(free)
                    }
                    None if self.slots.len() < SLOTS => {
                        self.slots.push(picture);
                        Ok(self.slots.len() - 1)
                    }
                    None => Err(unsupported("too many pictures in one conversation".into())),
                }
            })
            .collect()
    }

    /// `tokens` with each `placeholder` token replaced by the places of the next picture of `slots`, between
    /// the tokens `begin` and `end` where the template does not write a picture's begin and end itself. With `whole`,
    /// every picture must have its placeholder; without, the tokens may be the start of a prompt and stop before
    /// some.
    pub(super) fn placed(
        &self,
        tokens: &[u32],
        placeholder: u32,
        (begin, end): Around,
        slots: &[usize],
        whole: bool,
    ) -> Result<Vec<u32>> {
        let found = tokens.iter().filter(|&&token| token == placeholder).count();
        if found > slots.len() || (whole && found != slots.len()) {
            return Err(unsupported(format!(
                "the prompt has {found} places for pictures, and {} pictures were given",
                slots.len()
            )));
        }
        let mut next = slots.iter();
        let mut out = Vec::with_capacity(tokens.len());
        for &token in tokens {
            match (token == placeholder).then(|| next.next()).flatten() {
                Some(&slot) => {
                    let embeddings = &self.slots[slot].as_ref().expect("a slot just filled").embeddings;
                    let places = embeddings.rows * embeddings.cols;
                    out.extend(begin);
                    out.extend((0..places).map(|index| FIRST | (slot as u32) << 16 | index as u32));
                    out.extend(end);
                }
                None => out.push(token),
            }
        }
        Ok(out)
    }
}

/// `tokens` cut into passes of about `size` tokens. With `whole`, a cut never falls inside a picture's run of
/// places: the pass is longer instead, so that a picture's rows are always one pass, as a model that reads a picture
/// in both directions needs (`Model::picture_block_end`).
pub(super) fn chunks(tokens: &[u32], size: usize, whole: bool) -> Vec<&[u32]> {
    let size = size.max(1);
    let (mut out, mut rest) = (Vec::new(), tokens);
    while !rest.is_empty() {
        let mut end = size.min(rest.len());
        // The next place continues the picture of the one before it: take the rest of the run.
        let continues = |at: usize| match (place(rest[at - 1]), place(rest[at])) {
            (Some((slot, i)), Some((next, j))) => slot == next && i + 1 == j,
            _ => false,
        };
        if whole {
            while end < rest.len() && continues(end) {
                end += 1;
            }
        }
        out.push(&rest[..end]);
        rest = &rest[end..];
    }
    out
}

/// `tokens` cut into what [`forward`] runs in a call each: a run of text, or of one picture's places that follow one another.
pub(super) fn pieces(tokens: &[u32]) -> Vec<&[u32]> {
    tokens
        .chunk_by(|&a, &b| match (place(a), place(b)) {
            (None, None) => true,
            (Some((slot, index)), Some(next)) => next == (slot, index + 1),
            _ => false,
        })
        .collect()
}

/// The model's forward pass over `tokens`, which follow what `cache` holds and may hold pictures' places:
/// tokens run as tokens, and each run of one picture's places with those embeddings, at the rotary positions
/// the picture's first place gave them. Returns the logits after the last.
pub(super) fn forward(model: &Model, cache: &mut KvCache, pictures: &Pictures, tokens: &[u32]) -> Result<Logits> {
    if !tokens.iter().any(|&id| id >= FIRST) {
        return model.forward_logits(tokens, cache);
    }
    let mut logits = None;
    let mut rest = tokens;
    while let Some(&first) = rest.first() {
        let Some((slot, from)) = place(first) else {
            let run = rest.iter().position(|&id| id >= FIRST).unwrap_or(rest.len());
            logits = Some(model.forward_logits(&rest[..run], cache)?);
            rest = &rest[run..];
            continue;
        };
        // The places of this picture that follow one another.
        let run = (rest.iter().enumerate()).take_while(|&(i, &id)| place(id) == Some((slot, from + i))).count();
        let held = (pictures.slots.get(slot).and_then(Option::as_ref))
            .filter(|held| from + run <= held.embeddings.rows * held.embeddings.cols && from <= cache.len())
            .ok_or_else(|| unsupported("a picture of the conversation is no longer held".into()))?;
        let embeddings = &held.embeddings;
        // Where the picture began: the rotary position its first place had. On a grid every place shares it
        // and adds its row and column; in a line each place is the next position.
        // Qwen3-VL places its pictures on the grid as Qwen3.5 does.
        // UPSTREAM transformers v5.22.2 models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLModel.get_vision_position_ids
        let start = cache.rope_at(cache.len() - from);
        let rope: Vec<[usize; 4]> = (from..from + run)
            .map(|index| match held.placing {
                Placing::Grid => [start, start + index / embeddings.cols, start + index % embeddings.cols, 0],
                Placing::Line => [start + index, start + index, start + index, 0],
            })
            .collect();
        let values = &embeddings.values[from * embeddings.width..(from + run) * embeddings.width];
        logits = Some(model.forward_embeddings(values, &rope, cache)?);
        rest = &rest[run..];
    }
    logits.ok_or_else(|| unsupported("no tokens to run".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt of text, a picture of 5 places in slot 2, text, and a picture of 3 places in slot 3.
    fn prompt() -> Vec<u32> {
        let place = |slot: u32, i: u32| FIRST | (slot << 16) | i;
        let mut ids = vec![1, 2, 3];
        ids.extend((0..5).map(|i| place(2, i)));
        ids.extend([4, 5]);
        ids.extend((0..3).map(|i| place(3, i)));
        ids
    }

    /// A pass's pieces are its texts and its pictures, in order: each is one call of the model.
    #[test]
    fn a_pass_is_cut_between_text_and_pictures() {
        let of = |slot: u32, index: u32| FIRST | slot << 16 | index;
        let tokens = [1, 2, of(0, 0), of(0, 1), of(1, 0), 3, of(2, 5), of(2, 6), 4, 5];
        let found: Vec<usize> = pieces(&tokens).iter().map(|piece| piece.len()).collect();
        assert_eq!(found, [2, 2, 1, 1, 2, 2]);
        assert_eq!(pieces(&[7, 8, 9]), [&[7, 8, 9]]);
        assert!(pieces(&[]).is_empty());
    }

    #[test]
    fn passes_keep_a_picture_whole_when_asked() {
        let ids = prompt();
        let lens = |size, whole| chunks(&ids, size, whole).iter().map(|c| c.len()).collect::<Vec<_>>();
        // Cut anywhere without the rule: fixed sizes. With it, a cut inside a picture waits for its end.
        assert_eq!(lens(4, false), [4, 4, 4, 1]);
        assert_eq!(lens(4, true), [8, 5]);
        assert_eq!(lens(5, true), [8, 5]);
        assert_eq!(lens(3, true), [3, 5, 5]);
        assert_eq!(lens(100, true), [13]);
        // Everything is covered once, in order.
        assert_eq!(chunks(&ids, 4, true).concat(), ids);
    }

    fn held(rows: usize, cols: usize) -> Option<Picture> {
        let image = Arc::new(Image { width: 1, height: 1, rgb: vec![0; 3], alpha: None });
        let embeddings = Embeddings { rows, cols, width: 2, values: vec![0.0; rows * cols * 2] };
        Some(Picture { image, embeddings, placing: Placing::Grid })
    }

    /// A picture's placeholder token becomes one id for each of its embeddings, which say the slot and the index;
    /// tokens stay as they are. Every picture needs its place in a whole prompt, and a prompt's start may stop
    /// before some.
    #[test]
    fn pictures_take_their_places() {
        let pictures = Pictures { slots: vec![held(1, 2), None, held(2, 2)] };
        let placed = pictures.placed(&[5, 9, 6, 9, 7], 9, (None, None), &[2, 0], true).unwrap();
        let of = |slot: u32, index: u32| FIRST | slot << 16 | index;
        assert_eq!(placed, [5, of(2, 0), of(2, 1), of(2, 2), of(2, 3), 6, of(0, 0), of(0, 1), 7]);
        assert_eq!(place(placed[4]), Some((2, 3)));
        assert_eq!(place(7), None);
        assert!(pictures.placed(&[5, 9], 9, (None, None), &[2, 0], true).is_err());
        assert_eq!(pictures.placed(&[5, 9], 9, (None, None), &[2, 0], false).unwrap().len(), 5);
        assert!(pictures.placed(&[9, 9, 9], 9, (None, None), &[2, 0], false).is_err());
        // Where the template writes only the picture's place, its begin and end tokens go around it.
        assert_eq!(pictures.placed(&[5, 9], 9, (Some(1), Some(2)), &[0], true).unwrap(), [5, 1, of(0, 0), of(0, 1), 2]);
        // Or its end token alone (Mistral's).
        assert_eq!(pictures.placed(&[5, 9], 9, (None, Some(2)), &[0], true).unwrap(), [5, of(0, 0), of(0, 1), 2]);
    }
}
