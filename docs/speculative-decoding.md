# Guessing ahead (speculative decoding)

A model writes one token at a time, and each one means reading the whole model from memory. If something quicker can guess the next
few tokens, the model can check them all in one go, which costs little more than working out one.

**The reply is still the model's own.** Each token is drawn from the model's own probabilities, just as it would be without
guessing, and a guess is only kept if it's the token that was drawn. The first wrong guess, and everything after it, is thrown away.

There are four ways to guess. Only one is used at a time: a draft model or Gemma 4 assistant if you give one, then the model's MTP
block, then the conversation itself.

| Way | How to turn it on | Good for |
|---|---|---|
| A smaller model | `SessionOptions::draft` | a big, slow model with a small one from the same family |
| A Gemma 4 assistant | `SessionOptions::draft` | Gemma 4 |
| The model's own MTP block | `SessionOptions::mtp` | Qwen 3.5, 3.6 and Qwen4 files that have one |
| The conversation itself (prompt lookup) | `SessionOptions::lookup` | editing code or text, quoting |

## A smaller model

The two models must share a vocabulary. The small one guesses up to `max_tokens` tokens (3 by default).

Llama-3.1-8B with Llama-3.2-1B guessing, or Qwen3.5-4B with Qwen3.5-0.8B, writes about one and a half times as fast.

It isn't used, and a warning says why, when it would be slower or can't work:

- the small model is more than a quarter of the big one's size
- it has another vocabulary, or doesn't fit wholly on the graphics card
- the big model is an MoE whose experts don't all fit on the card beside it, as checking several tokens then means reading several
  tokens' experts on the processor
- it's exact mode with part of the work on the processor, where checking several tokens costs about as much as working them out
- the big model keeps a running state (Qwen 3.5, LFM2) and that's in the computer's memory

## A Gemma 4 assistant

Google makes small helper models for Gemma 4 (`google/gemma-4-E2B-it-assistant` and others). As GGUF files they're called
`gemma4-assistant`, and some come in a model's repository as an "MTP" file. Give one of those as the draft (`DraftOptions`): Google's
original folder can't be read yet.

An assistant has no memory of its own. It looks at the big model's, along with what that model made of the last token
(`model::Assistant`), so it's small and quick. On a graphics card, the whole of the big model must be there.

gemma-4-E2B-it (Q8_0, on an RTX 5060 Ti) writes 15 to 50% faster in fast mode with one or two guesses at a time, and with one, about
60% of the guesses are right. In exact mode it's slower.

## The model's own MTP block

Some Qwen 3.5, 3.6 and Qwen4 files have an extra block made for guessing (multi-token prediction). Set `SessionOptions::mtp` to how
many tokens it should guess: 3 is a good choice. If the block comes as a separate file, such as `mtp-Qwen4-35B-A3B-Q8_0.gguf`, give
that as the draft instead.

Qwen3.5-4B (Q8_0, on an RTX 5060 Ti) goes from 82 tokens a second to between 97 and 145 in fast mode, depending on how predictable
the reply is. In exact mode it's anywhere from 10% slower to a third faster.

It needs a graphics card. It isn't used when some of an MoE model's experts are in the computer's memory (Qwen4-35B-A3B on a 16 GB
card went from 59 tokens a second to between 47 and 65), or beside a draft model. It isn't worth it on very small models such as
Qwen3.5-0.8B.

In the code it's `model::MtpHead`: a model of one block with its own cache, given each token along with the big model's hidden state
from the position before (for Qwen4, all of its residual streams). I checked its guesses round by round against a reference
implementation.

## The conversation itself

This looks for the last place the same few tokens came up, and guesses that what followed will follow again. It costs nothing to
try. Where a reply repeats something it's two to three times as fast, and elsewhere about the same.

It's off by default in the library (tensrun turns it on). It isn't used in the same cases as a smaller model.

## Is it really the same reply?

- **In exact mode, always.**
- **In fast mode, not always.** The results can change very slightly with how many tokens are worked out together, so the wording can
  come out a little different where two words were about as likely as each other.
- **A model too big for the card** has less room when there's a draft model beside it, so a bit more of it runs on the processor,
  which rounds differently. Give both runs the same `gpu_weight_bytes` if you want to compare them.
