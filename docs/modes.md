# Exact and fast modes

Most of the work in running a model is multiplying big tables of numbers. tenslib can do that two ways, and you choose with
`SessionOptions::precision`.

- **Fast (the default)** rounds one side to 8-bit whole numbers first, because processors and graphics cards are much quicker with
  those.
- **Exact** doesn't round, and always adds things up in the same order. You get the same answer on any device, down to the last
  bit.

Use exact when you need a result you can repeat anywhere: tests, comparing models, checking one machine against another. Use fast
for everything else.

| | Exact | Fast |
|---|---|---|
| The same reply on every device (with the same seed) | yes, even with a model split between the card and the processor | not always: each device repeats itself, but two devices can differ |
| How far from exact | | scores move by about 0.2 to 1.2 on most models, 2 to 4 on some (gemma-3-1b, Phi-3.5 mini), and up to 7 on an MoE model |
| Reading a prompt | several times slower | on a graphics card, several times faster than exact. On the processor, 1.4 to 2.3 times |
| Writing a reply | close to fast | |

## Why the replies can differ

A model gives every possible next word a score, and usually one is well ahead. Sometimes two are nearly tied, and then a tiny
difference decides which one you get. After that, the two replies go their own ways.

MoE models make this stronger, because the choice of experts is also made by close scores. On gemma-4-26B-A4B the two modes can
pick different experts, and so different words.

Neither reply is wrong, but exact is the one to measure against, as it doesn't round at all.

The rest of this page is the detail, for anyone who wants to know exactly what gets rounded.

## The exact mode

Every product is the plain float32 one: the activations times the exactly decoded weights, added up in one fixed order. All the
processor code (AVX2, NEON and plain) and all the graphics card code keeps to that order.

Two things needed extra care:

- **`exp` and `tanh`** are tenslib's own (`kernels::math`), because the usual libraries don't agree on the last bit.
- **Attention** is normally described without saying which order to add things in, so tenslib fixes one. The weighted sum of the
  values (`kernels::dot::weighted_sum`) keeps 32 running sums. Sum k adds the keys whose place in the cache is k mod 32, with a
  fused multiply-add, and then the 32 are combined in the same tree as the dot product.

So a reply depends only on the model, what you ask, and the sampling settings. The device, the split, the number of threads, and
whether a prompt is read in one go or several make no difference.

## The fast mode

### What happens to each kind of weight

| Weights | What fast mode does |
|---|---|
| Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, MXFP4, Q2_K, Q3_K, IQ4_XS, IQ4_NL, and the IQ3, IQ2, IQ1 and TQ formats | rounds the activations to 8-bit integers, in blocks of 32 or 256 values, and multiplies whole numbers. Each block is then scaled in float32 |
| Q4_1, Q5_1 | the same, with each block's sum kept beside it (a packing called Q8_1) |
| NVFP4, Q1_0, Q2_0 | rounds the activations in blocks of 32 as for Q8_0, turns them back into floats, and multiplies by the decoded weights |
| BF16 | rounds the activations to bfloat16 (to nearest, ties to even), then multiplies |
| F32, F16 | the same as exact |

On an NVIDIA card there's a whole-number kernel for each format for up to 15 tokens at a time. From 16 tokens, RTX 30 series cards
and later use their tensor cores. Older cards do the exact product there.

### Where a graphics card differs from the processor

Every processor gives the same bits as every other, and so do the tensor cores for the whole-number products. The differences are:

- **Fewer than 16 tokens at a time** (writing a reply, or checking guesses): the card adds the same numbers in a different order,
  and some rounded values can land one step away.
- **BF16 from 16 tokens** (RTX 30 series and later, rows of a multiple of 64 values): the tensor cores add in their own order.
- **Attention over a prompt**, which is rounded to f16 on the card (below).

After a prompt, the two devices' scores differ by about as much as fast and exact do (0.2 to 3.8 on the models I've measured).

### Attention on the card

For a prompt of 16 tokens or more, on an RTX 30 series card or later, with heads of 64, 80, 96, 128, 192 (DeepSeek-V2), 256
or 512 values, or GLM-4.7-Flash's shared rows of 576:

- the query and the softmax weights are rounded to f16, and the values are added up in f32
- with heads of 128 or more, the scores are added in f16 in runs of 32 values, and the runs in f32. If a score reaches 8,192,
  that tile is worked out again in f32
- with heads of 128 or 192, the weighted values are added in f16 over 128 keys at a time, and then in f32

With fewer tokens (heads of 32, 64 or 128 values) it's all f32, but GLM-4.7-Flash's rows are done as above for any number of
tokens once the conversation has 450. On the processor, and for other head sizes, it's the exact attention.

### Pictures on the card

The part of a model that looks at pictures magnifies rounding more than the rest, so it's rounded less. On an RTX 30 series card or
later:

- products with F16 weights (what most picture files hold) split each activation into two f16 parts, which together keep nearly all
  of it. On a NemoChonk picture, that alone moves the result by about 4 parts in 100,000. Other weights are done exactly
- attention rounds the query, the keys, the values and the softmax weights to f16, and adds everything up in f32

The result is typically within 1 part in 1,000 of exact. Over 2,745 questions about pictures, 18 answers went from right to wrong, and
18 from wrong to right. Older cards, the processor and Macs do pictures exactly in both modes.

### Qwen 3.5's linear attention

This is normally worked out one token at a time, and still is on the processor, while writing, and on older cards. For prompts of 64
tokens or more on RTX 30, 40 and 50 series cards (with 16 key heads), it's done 16 tokens at a time on the tensor cores, with each
number split into two bfloat16 parts. That stays within 2e-6 (root mean square) of doing it a token at a time.

### Qwen 4's sparse attention

Ten of Qwen4-35B-A3B's layers pick 512 blocks of four earlier tokens to look at, once a conversation is longer than 2,048 tokens. For
prompts on RTX 30 series cards and later, the card does the picking and then the attention as above; while writing, the processor picks.
Where two blocks score almost the same, the two can pick differently. Over 12 texts of 4,096 tokens, fast mode is as close to exact as it
was before the card did this (a KL divergence of 0.0035, and 0.0037 before).
