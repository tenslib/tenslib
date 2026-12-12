# Exact and fast modes

tenslib computes a model's matrix products in one of two ways, chosen with `SessionOptions::precision`
(`tenslib::model::Precision`). Everything else (attention in the exact mode, the samplers,
the norms, recurrent states, speculative decoding) gives the same results in both.

## In short

| | exact | fast (the default) |
|---|---|---|
| a product is | the float32 product of the activations with the decoded weights, summed in one defined order | the activations rounded to 8-bit integers per block of 32 or 256 values, integer products summed per block and scaled in float32 |
| the same reply on every device (with the same seed) | yes, bit for bit: on the CPU, on the GPU, and with a model split between them | not always: each device repeats its own results, but the CPU's and the GPU's can differ (below) |
| how far from exact | | logits move by about 0.2 to 1.2 on most models, 2 to 4 on some (gemma-3-1b, Phi-3.5 mini) and up to 7 on a mixture of experts; greedy text can part where two tokens are nearly tied |
| speed | generation close to the fast mode's; prompts several times slower | on the GPU, prompts several times faster than exact; on the CPU, prompts 1.4 to 2.3 times faster (AVX2 integer products), generation about the same |

The fast mode is the default. Choose **exact** when results must be reproducible and the same everywhere (tests,
comparisons, a model split between devices).

## The exact mode

Every product is one definition and nothing else: the dot product of `kernels::dot`, the float32 product of the
activations with the exactly decoded weights, whose order of sums every CPU kernel (AVX2, NEON, plain) and every GPU
kernel keeps. `exp` and `tanh` are tenslib's own (`kernels::math`), because neither the CPU's library nor the GPU's
pins down their last bit. Where a network's description leaves the order of float32 operations open (attention),
tenslib fixes one and keeps it on every device: the weighted sum of attention's values
(`kernels::dot::weighted_sum`) takes 32 running sums, sum k adding the keys whose position in the cache is k mod 32
with a fused multiply-add, then the dot product's tree. So a reply depends only
on the model, the input and the sampling settings: not on the device, the placement, the number of threads, or
whether a prompt is read in one call or several.

## The fast mode

### Which products it covers

Every product with quantised or BF16 weights, on both devices and however the model is placed:

- **Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, MXFP4, Q2_K, Q3_K, IQ4_XS, IQ4_NL and the IQ3, IQ2, IQ1 and TQ formats**:
  integer products. On the CPU with AVX2 or NEON for all of them (and a plain version for other CPUs that gives
  the same bits). On the GPU, an integer kernel per format for up to 15 tokens, and the tensor cores (RTX 30
  series and later) from 16 tokens, which give the CPU's bits.
- **NVFP4, Q1_0 and Q2_0**: the packed activations, decoded, times the decoded weights.
- **BF16 weights**: the activations rounded to bfloat16 first, then the product. On the GPU from 16 tokens (RTX 30
  series and later, rows of a multiple of 64 values) the tensor cores add the products in their own order, so not
  the CPU's bits.
- **Q4_1 and Q5_1**: the exact product in both modes (their packing, Q8_1, is not implemented).
- **F32 and F16 weights**: no packing; the same as exact.

### The CPU and the GPU

The fast product's order of sums is defined once (`kernels::packed`): every CPU gives its bits, and so do the GPU's
tensor-core products. Elsewhere the GPU differs:

- its products of fewer than 16 tokens (generating, a draft's check) add the same terms in an order of their own,
  which can move some packed values by a step;
- a prompt's attention on the GPU runs on the tensor cores with f16 rounding (below).

So after a prompt the two devices' logits differ by about as much as fast and exact do (0.2 to 3.8 on the models
measured). On the CPU a prompt gives the same bits in one call or in parts.

### What it rounds

What changes the results is the packing of the activations, the integer products and the scaling of each block;
how they are computed (decoding in registers, the tiles, a block decoded and summed in one step for one token)
changes no bit.

| | the fast mode |
|---|---|
| the order of the float sums | the order `kernels::packed` defines, on the CPU and in the GPU's tensor-core products; the GPU's products of fewer than 16 tokens have an order of their own |
| NVFP4, Q1_0, Q2_0 | the activations packed in blocks of 32 (as for Q8_0), decoded, times the decoded weights |
| Q4_1, Q5_1 weights | the exact product |
| BF16 weights | the activations rounded to bfloat16 (to nearest, ties to even, NaN made quiet), then the product; on the GPU from 16 tokens, the tensor cores' order of sums |
| attention | on the CPU, and for heads of other sizes: the exact attention. A prompt on the GPU (16 tokens or more, RTX 30 series and later, heads of 64, 80, 96, 128, 256 or 512 values): the query and the softmax weights rounded to f16 on the tensor cores, the values summed in f32; with heads of 128, 256 and 512, the scores summed in f16 runs of 32 values, each run added in f32 (a tile with a score of 8,192 or more is computed again in f32), and with heads of 128 the weighted values in f16 over 128 keys, added in f32. Fewer tokens on the GPU (heads of 32, 64 or 128 values): all in f32 |
| gated delta rule (Qwen3.5's linear attention) | the recurrence token by token on the CPU, for generation and on older GPUs. Prompts of 64 tokens or more on RTX 30, 40 and 50 series GPUs with 16 key heads: chunks of 16 tokens on the tensor cores, every operand split into two bfloat16 parts, within 2e-6 (root mean square) of the token-by-token steps |
| the rounding of the 8-bit packing | one rounding rule on every device |
| 16 tokens or more on a GPU older than the RTX 30 series | the exact product |
| the GPU as a whole | the CPU's arithmetic, so that the fast mode means one thing on every device |

Where the fast mode takes the exact product, a reply mixes the two.

## A note on near ties

Both modes are faithful to a definition, but they are different definitions, and a model's choice of the next
token can turn on a small difference. A mixture of experts amplifies one, since its router picks experts by close
scores: on gemma-4-26B-A4B the two modes can choose different experts, and so different most likely tokens. The
exact mode is the reference: no rounding of the activations at all.
