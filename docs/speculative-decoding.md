# Speculative decoding

`SessionOptions::draft` gives a session a smaller model with the same vocabulary (`DraftOptions`). The draft
proposes up to `max_tokens` tokens (3 by default), each its most likely; the session's model checks them all in
one call, and the sampler draws each position's token from the model's own probabilities in turn, exactly as it
would without a draft, keeping the proposals while they are what it draws. The first token that differs becomes the
next token, and both models' caches go back to the tokens kept.

So the reply is the model's own, token for token, with any sampling settings; only the speed changes. It pays where
the model is slow to step and the draft guesses it well: for example Llama-3.1-8B drafted by Llama-3.2-1B, or
Qwen3.5-4B by Qwen3.5-0.8B, generate about one and a half times as fast.

## Exactly the same reply

- **In the exact mode**, always: a token's logits do not depend on the tokens computed with it.
- **In the fast mode**, on dense models. A mixture of experts' products differ a little with the tokens computed
  together, as a prompt's do with where it is cut. And a model larger than the GPU has less room beside its
  draft, so a few more of its matrices stay on the CPU, which rounds differently; its reply matches the reply
  without a draft when both are given the same `gpu_weight_bytes`.

Models with a recurrent state (Qwen 3.5, LFM2) keep their states after each token of a check in GPU memory, and go
back to the state after the tokens kept; nothing is computed differently.

## When it is not used

With a warning saying why, where it would be slower or cannot work:

- a draft of more than a quarter of the model's size (its steps cost what it saves);
- a mixture of experts whose experts do not all fit on the GPU beside the draft (checking several tokens reads
  several tokens' experts on the CPU);
- the exact mode with products on the CPU (exact CPU products of several tokens cost about as much as each alone);
- a model with a recurrent state held in CPU memory;
- a draft with another vocabulary, or one that does not fit wholly on the GPU.

## Other drafters

Whatever proposes the tokens, the check is the same, so the reply is the model's own
in each case. Only one drafter is used at a time: a draft model or a Gemma 4 assistant, else the MTP block, else
prompt lookup.

**Prompt lookup** (`SessionOptions::lookup`, off by default; a program may turn it on for every request, as tensrun
does): the tokens that followed the last time the reply's latest few tokens appeared in the conversation are
proposed. It costs nothing to propose, so it pays wherever a reply repeats what is already there (editing code or
text, quoting): two to three times as fast there, about as fast elsewhere. Not used under the same conditions as a
draft model.

**The model's own MTP block** (`SessionOptions::mtp`, the number of tokens to draft, 3 a good choice): Qwen 3.5, 3.6
and Qwen4 files may keep a multi-token-prediction block after their language blocks (`nextn_predict_layers` 1;
converted from the publisher's directory, or published as "MTP" files). It is run as a model of one block
(`model::MtpHead`, on the model's GPU) with its own cache, fed each token with the model's hidden state of the
position before (for Qwen4, all its residual streams); each draft is cut to the room left in the context and in the
reply's token limit. Its drafts were checked round by round against a reference implementation's, on the models checked.
The head may also come as a file of its own beside the model (the head's block, the embedding and the output, as
unsloth publishes `mtp-Qwen4-35B-A3B-Q8_0.gguf`): given as the draft (`DraftOptions`), it drafts the same way. Room is
kept on the GPU for the head where the whole model fits beside it. On Qwen3.5-4B (Q8_0, a mid-range RTX 50 series
GPU) it makes generation in the fast mode 15% to 75% faster, depending on how predictable the reply is (79 tokens/s
alone, 91 to 140 with it); in the exact mode, where a check of several tokens costs more, from 10% slower to a third
faster. On a model as small as Qwen3.5-0.8B a step costs too little for it to pay. It needs the GPU (the model's
recurrent state is kept after each token of a check there), is not used where some of a mixture's experts are on the
CPU (a check then reads each token's experts there: Qwen4-35B-A3B on a 16 GB GPU went from 59 tokens/s to 47 to 65),
and is not used beside a draft model.

**A Gemma 4 assistant** (given as the draft: `DraftOptions`): Google publishes small assistant models beside Gemma 4
(`google/gemma-4-E2B-it-assistant` and others; `gemma4-assistant` GGUF files, converted from the publisher's
directory or shipped in a model's repository as an "MTP" file). An assistant has no cache of its own: its few blocks
compute a query only and attend to the model's own stored keys and values, fed with the model's embedding of a token
and its hidden state of the position before (`model::Assistant`). Every draft step is at the same position, and
nothing is kept between rounds. It runs where the model's cache is (on the GPU, the whole model must be there), with
the model's mode. On gemma-4-E2B-it (Q8_0, a mid-range RTX 50 series GPU) it makes generation in the fast mode about
25% faster with one proposal at a time, about 58% of them kept; in the exact mode a check of several tokens of so
small a model costs nearly what it saves, and generation is slower.
