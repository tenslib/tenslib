# Changelog

## 0.6.7

- **Converting: an importance matrix can say how a matrix's inputs move together** (`<name>.in_directions`, beside llama-imatrix's sums; llama-quantize passes over them).
  IQ4_NL and Q2_0 tensors are then written so that their errors cancel in the products (tensmath 0.2.2's `quant::correct`). Llama-3.2-1B-Instruct in IQ4_NL, with 64
  directions: a mean KL divergence from the original of 0.031 in place of 0.046, and the file is made faster (9 seconds in place of 17 on a Core i7-10700K).
  `ImportanceMatrix::directions_for`, `directions_len`.
- **Fixed: Nemotron-H models whose config lists its blocks as letters** (`hybrid_override_pattern`: Nemotron Cascade 3) were converted, and read from their
  folder, as if they had 4 blocks. A converted file could not be loaded.
- Converting: Q2_0 with an importance matrix uses it. Before, such a file was the same as without one, as llama-quantize's is.

## 0.6.6

- **2-bit (Q2_0) weights are much faster in the fast mode**, on NVIDIA GPUs, Macs and processors: their products are whole-number products now, like
  the other formats'. Tokens a second before and after on an RTX 5060 Ti, Nemotron Cascade 3 in 10.4 GB with most of its experts in Q2_0 (with the
  change below): written 103 and 177, a prompt of 3,579 tokens 1,650 and 4,810; with 7 GiB of GPU memory free 67 and 103, 1,140 and 3,350. Ternary-Bonsai-2-9B
  on an M6 Mac mini: written 9.7 and 17.
- **Nemotron models write faster on an NVIDIA GPU**: the Mamba-2 step of one token takes 8 us a layer where it took 41. Nemotron 3.5 Lightning UD-Q4_K_M,
  much of it in system memory: 3 to 5% faster.
- The fast mode's results with Q2_0 weights change in their last bits, and are as close to the exact mode's as they were. The exact mode's results are the
  same.

## 0.6.5

- **Mixtures of experts read long prompts much faster on an NVIDIA GPU that does not hold all of them.** The experts a block lacks are copied
  while the GPU works on those it has, and the next block's while it finishes this one. A token's values are also rounded once for all of its
  experts, where each expert's copy was rounded by itself; that helps a mixture that fits, too. Tokens a second before and after, fast mode, an RTX 5060 Ti,
  prompts of 3,500 to 3,900 tokens: gemma-4-26B-A4B IQ4_XS with 7 GiB free 1,680 and 2,500, with 12 GiB 2,650 and 3,360; Qwen3.5-35B-A3B Q4_K_M with
  13 GiB 1,880 and 2,760; Qwen3-30B-A3B Q4_K_M with 15 GiB 2,670 and 3,180; gpt-oss-20b, which fits, 4,950 and 5,140. Over 74 cases of model and
  memory one is slower: NemoChonk-Nano with 7 GiB, 600 and 570. The fast mode's wording can differ from 0.6.4's for the same prompt, as it can between two amounts of
  free memory: the prompt is cut into other parts.
- **Qwen4-35B-A3B reads long prompts nearly three times as fast, and writes faster**: its sparse attention and its n-gram step ran on the
  processor, and run on the GPU for prompts in the fast mode (RTX 30 series or later). UD-Q3_K_XL with 15 GiB free: a prompt of 3,874 tokens 950 and 2,750,
  written 80 and 86. Qwen3.5's mixtures write 3 to 4% faster.
- **Nemotron 3.5 Lightning reads long prompts almost twice as fast**: its Mamba-2 layers keep their state in the GPU's registers from the first token to
  the last. UD-Q4_K_M with 15 GiB free, 3,580 tokens: 1,000 and 1,900.
- A prompt read block by block on a GPU with none of its memory left was given up, for that session, when a sliding-window model's cache (Gemma's) moved its rows and
  asked for memory to do it; the rows move in place.
- Docs: a Gemma 4 assistant has to be a GGUF file; its original folder can't be read yet.
- The exact mode's results are the same.

## 0.6.4

- **GLM-4.7-Flash, DeepSeek-V2 and Ling 3.0 read long prompts much faster** in the fast mode on an RTX 30 series card or later: their attention runs on
  the tensor cores, as other models' does. Tokens a second before and after, Q4_K_M files on an RTX 5060 Ti: GLM-4.7-Flash, a prompt of 3,857
  tokens, 740 and 1,735 with 11 GiB free, 860 and 2,180 with 15; DeepSeek-V2-Lite, 3,571 tokens, 2,900 and 6,010; Ling-3.0-tiny, 3,872 tokens,
  6,070 and 9,880. GLM-4.7-Flash also writes faster after a long prompt: 56 and 76 with 15 GiB free. The exact mode's results are the same.

## 0.6.3

- **Converting a model needs much less memory** (`convert`): each tensor is read, renamed, converted and written before the next, a mixture's
  experts a block at a time. Before, a Llama's attention matrices and every mixture's experts were rearranged first, all of them at
  once. The files are the same, byte for byte. Qwen3.5-35B-A3B from its 67 GB folder: 24.3 GB of memory before, 3.2 GB now.
- The API gains `convert::Source`: a model folder opened for conversion, whose tensors can be given new values as each is converted (`Source::convert`'s
  `change`): a merge of two models, for example, with no folder of its own in between. `Source::choices` lists the tensors whose format a
  plan chooses, with the model's own name for each.

## 0.6.2

- **Inkling-2-Mini is a good deal faster on an NVIDIA GPU that does not hold all of it.** Its repeated layers' experts go to the GPU first, the
  experts in use are kept there (as other mixtures' are), and a long prompt is read block by block. Its attention also took most of a long
  prompt's time, and takes a tenth of that now. UD-Q4_K_M, RTX 5060 Ti with 10 GiB free, tokens a second before and after: written 18 and 35, a
  prompt of 4,059 tokens 100 and 665. The exact mode's results are the same.
- **gpt-oss is much faster on an NVIDIA GPU that does not hold all of it**: its experts are kept on the GPU as they are used, and copied in for a
  prompt, as other mixtures' are. gpt-oss-20b on an RTX 5060 Ti with 9 GiB free, tokens a second before and after: written 52 and 121, a prompt of
  3,919 tokens 413 and 3,468. The exact mode's results are the same.
- **Nemotron 3.5 Lightning reads long prompts about twice as fast** on an NVIDIA GPU that does not hold all of it: block by block, so that the
  experts left off the GPU are copied once and not for every part. UD-Q4_K_M on an RTX 5060 Ti 16 GB, 3,580 tokens: 488 tokens a second and
  now 1,000. The exact mode's results are the same.
- **Macs read prompts and check guesses much faster in many cases** (tensmath-metal 0.2.1). On an M5 or later, a few tokens at a time: giving a
  text back with changes, gemma-4-E2B Q8_0 on an M6, 68 tokens a second and now 118, and guessing ahead no longer slows new writing. On an M1 to M4,
  every prompt, but for Q4_K, Q4_1 and Q5_1 weights, was read hardly faster than a reply is written, and is now read many times as fast; there prompt lookup
  guesses only after 12 tokens in a row that were in the conversation before. (Those Macs' figures are from an M6 with its newer matrix units
  turned off.)
- Docs: in the fast mode guessing ahead can change the wording of any model's reply a little, not only a mixture's.

## 0.6.1

- **Pictures for Muse Glimmer** (`muse-glimmer`, 1.5 and 1.0), with its projector file or from its Hugging Face directory, on the processor, NVIDIA GPUs
  and Macs, the same bits on all three. A picture of 672 x 480 pixels takes about a second on an RTX 5060 Ti and 8 on an M6. (1.0's was
  not run.)
- **Prompt lookup proposes up to 48 tokens at once in the fast mode** (`LOOKUP_TOKENS`, was 14), after 12 tokens in a row that were in the
  conversation before. Giving a text back with changes, RTX 5060 Ti, tokens a second before and after: gemma-4-26B IQ4_XS 259 to 440,
  Llama-3.1-8B 209 to 346. The exact mode keeps its 14.
- **Fixed: prompt lookup was used by mixtures with some of their experts off the GPU, and made them slower** (since 0.4.0's stores of
  experts): Qwen3-30B-A3B Q4_K_M giving a text back 92 tokens a second, and 121 without it, as it is now.
- **Spark X2.5 follows its publisher's model more closely**: its feed-forward uses the exact GELU, where it was the usual
  approximation. Replies can differ in places from before. The results are still the same on the processor, NVIDIA GPUs and Macs.
- **NemoChonk sees a transparent picture on white**, as its publisher's own code has it, and not on whatever colour the file holds
  under the transparency (often black).
- **Words with accents and other scripts are cut as the vocabularies mean** (tenstok 0.4.1), for Mistral's, gpt-oss's, Kimi K2's and about
  twenty other kinds.
- On Windows a model downloaded over an SSH connection was not found again, where Developer Mode is on: Windows follows no symbolic
  links there. It is a hard link then.
- **A download is checked while it arrives**, so there is no wait at its end. One that was interrupted and goes on in a later run is
  still read through once.

## 0.6.0

- **NemoChonk Nano** (`nemochonk`, also called Mistral 5 Nano), from GGUF files. It runs on the processor, on
  NVIDIA GPUs, with as many of its experts on the GPU as fit and long prompts read block by block, and on a Mac's GPU where
  the whole model fits. In the exact mode the results are the same on all of them. RTX 5060 Ti 16 GB, fast mode, the
  UD-IQ2_XXS file (25 GB): a prompt of 3,963 tokens read at about 805 tokens a second, and replies written at 45 to 60.
  Pictures work with the projector file published beside the model (`mmproj-F16.gguf`), on all three: with it on that card a
  picture of 320 x 224 pixels takes 0.6 seconds, one of 912 x 672 about 1. The MTP file is not used yet.
- **Pictures for Qwen4** (`qwen4exp`), with the projector file published beside the model (`mmproj-F16.gguf`), on the processor, on
  NVIDIA GPUs and on a Mac.
- **Pictures are read faster on an NVIDIA GPU**, in both modes. The picture part's attention reads its keys and values once for
  many patches, and Qwen's mergers run on the GPU too: the exact mode's results are the same bits. The fast mode now has a way of
  its own for them on an RTX 30 series card or later, on the tensor cores: close to the exact values, and as good at 2,745
  questions about pictures (18 answers turned from right to wrong, and 18 from wrong to right). RTX 5060 Ti, a picture of 1344 x 960
  pixels, seconds before, exact and fast: Qwen3.5-0.8B 1.9, 0.6 and 0.3; Qwen3-VL-8B 7.3, 2.8 and 0.9.
- **Small pictures run on the GPU too**, from 64 patches where it was 512, on NVIDIA GPUs and on a Mac: one of 320 x 224 pixels
  takes Qwen3-VL-8B 0.2 seconds where it took 1.1.
- **A chat with a picture in it is no longer read again from the start at every turn** by models that keep a running state
  (Qwen3.5, Qwen4, NemoChonk): only what is new is read, as without pictures.
- **Replies of mixture-of-experts models too large for an NVIDIA GPU are written faster**, most of all with little GPU memory. An
  expert that the GPU did not hold was copied there each time one was wanted, and the copies kept the link busy. Now it is copied
  only where it was used more of late than one the GPU holds: a third to an eighth of the copies. RTX 5060 Ti, fast mode, tokens a
  second before and after: LFM2.5-8B-A1B Q4_K_M with 2.5 GB for it 41 to 105, with 4 GB 161 to 208; Qwen3-30B-A3B Q4_K_M with 6 GB
  33 to 68; GLM-4.7-Flash with 7 GB 21 to 40; gemma-4-26B Q4_0 with 6 GB 50 to 62, and unchanged with 10 GB. In the fast mode a
  reply can differ from before, as it depends on what the GPU holds; the exact mode's are the same.
- **Models that pick which tokens to look at (Qwen4, NemoChonk) are faster in long chats** wherever that attention runs on the
  processor: in the exact mode, and always on a Mac. NemoChonk in the exact mode on an RTX 5060 Ti, a prompt of 3,963 tokens: 115
  to 291 tokens a second. The results are the same bits.
- **Long prompts are read faster at more sizes of GPU memory** by mixtures too large for the GPU: up to a quarter of the
  experts' room is set aside for them, where it was a tenth, and nothing where a tenth was not enough. RTX 5060 Ti, fast
  mode, prompts of 3,900 tokens: gemma-4-26B-A4B IQ4_XS with 6 GB free 520 to 1,543, Q4_K_M with 7 GB 415 to 1,282. Replies
  there are written up to 8% more slowly than without it.
- **Fixed: on Windows a downloaded model was stored twice**, unless Developer Mode was on, and copying it took minutes after the
  download. It is stored once now. (What an earlier release left twice stays: the file in the cache's `blobs` folder is the spare.)
- **Downloads say when they are checking the file** they have received (`Progress::Checking`), which looked like a hang at 99%.
- **Fixed: a download of an open model failed ("access refused") where the computer held an expired Hugging Face token.** It is
  tried again without the token, and the user is told.
- **Fixed: Inkling-2-Mini could leave the GPU for the CPU in a long prompt** when the GPU was full: the memory its pass takes
  was counted at less than half.
- **Fixed: Nemotron 3.5 Lightning and Inkling-2-Mini were slow where they don't fit on an NVIDIA GPU** (0.4.0 and 0.5.0).
  Room was set aside for stores of their experts, but the stores were never made, and most of the GPU stood empty. Nemotron
  has its stores now, and its long prompts copy the experts in ahead of their use; Inkling-2, whose experts can't be kept
  that way, uses the room for whole blocks again. RTX 5060 Ti 16 GB, fast mode, tokens a second before and after: Nemotron
  UD-Q4_K_M (25 GB) written 21 to 50, a prompt of 3,580 tokens 187 to 540; Inkling-2 UD-Q4_K_M with 10 GB for it, written
  12.7 to 21.3. The exact mode's replies are unchanged. In the affected versions, `ExpertStore::Off` avoids it.

## 0.5.0

- **Long prompts to Qwen4 (qwen4exp) are read block by block**, as other models' have been since 0.4.1, where the model
  does not fit on an NVIDIA GPU. RTX 5060 Ti, fast mode, a prompt of 3,874 tokens to Qwen4-35B-A3B (UD-Q3_K_XL), tokens a
  second before and after: 224 to 817 with 7 GiB of the GPU free, 308 to 939 with 11 GiB.
- **The next turn of a chat with Qwen4 reads only what is new.** The whole conversation was read again every turn (4,143
  tokens in a test, now 273).
- **Long prompts to other mixtures are faster at sizes of GPU memory where they had gained nothing.** The stores of
  experts took nearly all the memory, and none was left to read a prompt block by block. Some is now set aside when the
  model is loaded, in the fast mode: gemma-4-26B Q4_K_M with 8 GiB free 458 to 1,369, with 12 GiB 757 to 1,892;
  Qwen3.5-35B-A3B Q4_K_M with 11 GiB free 534 to 1,649. The stores are at most a tenth smaller, and generation up to 12%
  slower (most often under 5%). `SessionOptions::expert_store` with a size of your own sets nothing aside. In 66 cases (12
  models, 3 to 15.3 GiB free) no prompt is slower than in 0.4.2.
- In the fast mode a reply can differ from 0.4.2's where a prompt is cut into other parts. Exact-mode results are unchanged.

## 0.4.2

- **Fixed: 0.4.1 could read a long prompt more slowly than 0.4.0** where little of an NVIDIA GPU was left beside a model
  much too large for it: gemma-4-26B Q4_K_M with 7 GiB free, 249 tokens a second against 411. Reading block by block
  was chosen where it copied nearly as much as calls do, and could fill the GPU to its last MiB. It is now weighed by
  what it copies, with a margin, and calls are used where it saves little. In 61 cases (11 models, 3 to 15.3 GiB free)
  no prompt is slower than in calls, and 50 are 1.2 to 4.7 times as fast. In a few cases with little room the margin
  gives up a gain 0.4.1 had.
- **Fixed: parts of a prompt too short to be worth copying experts for** were computed by the CPU, when the point from
  which copying pays was measured again after the parts had been cut.
- **Fixed: a long prompt could leave the GPU for the CPU while memory kept for reuse was still there** (all versions;
  Qwen3.5-35B-A3B Q4_K_M with 11 GiB free: 54 tokens a second, now about 470). That memory is given back first.
- **Fixed: an error in place of a reply** where another program took the last of the GPU's memory just before a model's
  first prompt: the session goes on on the CPU, as it does when memory runs out later.

## 0.4.1

- **Long prompts are faster where a model does not fit on an NVIDIA GPU.** A prompt was run in calls of up to 1,024
  tokens, each copying in every weight that stayed in CPU memory. Now the calls are the parts of one pass, which takes
  all of them through a block before the next block, and the block's weights are copied once. RTX 5060 Ti, fast mode,
  prompts of 3,482 tokens, tokens a second before and after: gemma-4-26B with 7 GiB of the GPU free 869 to 2,135, with
  11 GiB 1,186 to 2,377, with 15 GiB 1,641 to 2,535. Mixtures and dense models: Qwen3-30B-A3B 426 to 1,513 with 8 GiB
  for its weights, Llama-3.1-8B 1,806 to 2,852 with 3 GiB (2,650 tokens). The exact mode gains less, and nothing where
  its arithmetic is what takes the time. Generation, placement and prompts of one call are as before.
  The copies are kept in GPU memory that is free when the prompt begins; where that is short the parts are smaller, and
  a fast-mode reply can then differ from 0.4.0's, as it can with any other cut of a prompt. Exact-mode results are
  unchanged. Not for qwen4exp, inkling2_loop, nemotron_h_moe, gemma4's E2B and E4B, or gpt-oss, which are read as
  before. `TENSLIB_BY_BLOCK=0` in the environment turns it off.
- **A long prompt being read stops sooner when it is cancelled** (such models only): within a block rather than a call.
  What was read of it is then read again by the next request.

## 0.4.0

- **Stores of experts on an NVIDIA GPU, for mixtures whose experts do not all fit**
  (`SessionOptions::expert_store`: `ExpertStore::Auto`, the default, `Off`, or `Bytes`). Each block whose experts are
  in CPU memory gets room on the GPU for some of them; when generating, the GPU computes the chosen experts it
  holds and the CPU the others, and an expert the CPU computed takes the place of the one unused longest (its copy
  queued on a second stream). The placement chooses between whole blocks and stores by the cost it predicts for a
  token, and the stores take no more GPU memory than whole blocks would have. A prompt's call copies in the
  experts the stores lack, and reads the rest from them. RTX 5060 Ti (16 GB), fast mode, generation in tokens a
  second without and with: Qwen3-30B-A3B Q4_K_M 78 to 143, Qwen3.5-35B-A3B Q4_K_M 62 to 93, Qwen4-35B-A3B Q3_K_XL
  65 to 80, gemma-4-26B Q4_K_M 84 to 114, Q8_0 28 to 71; prompts between 4% faster and 11% slower. Exact-mode
  results are unchanged (the same kernels, rows and order; a row the CPU computed is the row the GPU would have). In
  the fast mode a row's last bits follow the device that computed it, so a reply can depend on which experts the
  stores held. Not made for experts with biases or scales of their own (gpt-oss), nor on Apple GPUs, where the
  memory is shared. `SessionOptions` has a new public field: a breaking change for code that builds it without
  `..Default::default()`.
- **qwen4exp and inkling2_loop replied on the GPU again with default settings.** Their GPU passes read an F16 KV cache
  alone, and 0.3.0 took the fast mode's default 8-bit cache for them, so every reply on the GPU failed ("keeps its keys
  and values in F16 only"); the default is now F16 for these two, as for the others that cannot take it.

## 0.3.0

- **Faster prompts with Q4_1 and Q5_1 weights in the fast mode**, on the CPU, NVIDIA GPUs and Apple GPUs: their
  activations are packed (tensmath 0.2.0's Q8_1) and multiplied with integer products, where they were the exact
  product. Gemma 4 26B's files have them (its `ffn_down` is 2,112 columns wide, which no K format fits): its prompts on
  an RTX 5060 Ti are 7 to 9% faster; generation is unchanged. Fast-mode results with those formats change in their
  last bits, as the fast mode's arithmetic is that packing's.
- **Gemma 4's experts in CPU memory are copied to the GPU for a long prompt**, as other mixtures' are; the CPU computed
  them for every prompt. Gemma 4 26B Q4_K_M on a 16 GB card: a 459-token prompt 1,056 to 1,175 tokens a second in the
  fast mode, 323 to 588 in the exact mode.
- **Gemma 4 12B from its Hugging Face directory** (`gemma-4-12B-it`, the `gemma4_unified` model type): read and
  converted as the other Gemma 4 sizes are, with its suppressed tokens (`tokenizer.ggml.suppress_tokens`) kept.
- **DFlash2 draft models** (Muse Glimmer 1.5's, published beside it): a draft of several tokens in one pass, whose rows
  are walked by the draft's selector. `model::Dflash` reads DSpark and DFlash2 files (`model::Dspark` stays as another
  name for it). The forward passes of the models without a pass of their own keep the hidden states a draft reads.
  Used, as DSpark drafts are, in the fast mode with the model and its draft wholly on one GPU.
- Built on tensmath 0.2.0, tensmath-cuda 0.3.0, tensmath-metal 0.2.0, tensmem 0.12.0, tensformats 0.4.0, tenstok 0.4.0
  and tenschat 0.5.0, whose types tenslib's API carries: breaking.

## 0.2.1

- **A mixture of experts larger than the GPU could run out of GPU memory on a long prompt**, and the reply then went on
  on the CPU, many times more slowly (0.2.0; for example Gemma 4 26B's Q4_K_M on a 16 GB card, with prompts of about
  650 tokens or more). Placing such a model measures how fast weights copy to the GPU, and the measurement's copy of the
  largest matrix stayed in GPU memory, unaccounted for; 0.2.0's smaller cache for Gemma's sliding-window layers let one
  more block of experts onto the GPU, and the working memory a long prompt needs no longer fitted. The copy is given
  back once measured. Generation is a little faster there too (Gemma 4 26B Q4_K_M: 75.8 to 79.3 tokens a second).
- A call that runs out of GPU memory part-way (another program took some) is tried once more on the GPU, with its
  kept buffers given back, before the session moves to the CPU.

## 0.2.0

- **Apple GPUs** (the feature `metal`, on a Mac with Apple silicon): the whole forward pass on the Mac's GPU through
  tensmath-metal, for the dense models, mixtures of experts, latent attention, the linear-attention and convolution
  families (Qwen 3.5, LFM2, Nemotron-H and the rest) and the picture towers. `DeviceChoice::Metal` asks for it; `Auto`
  takes it in a build with `metal` alone. As on NVIDIA GPUs, the exact mode gives the CPU's bits.
- **Less GPU memory for Gemma 3 and Gemma 4**: their sliding-window layers keep only the tokens they can see (the
  window, one call and a margin) in GPU memory, rather than the whole context. Gemma 4 12B at an 8,192-token context
  takes about 1 GB less (12B Q4_K_M: 8.9 to 7.9 GiB in use). Replies are unchanged, bit for bit: the rows kept stay in
  order. Going back further than the rows kept (a re-rendered conversation that shares only an early part) runs the
  prompt again, unless a checkpoint lies before it; sessions take one at the end of each prompt's stable part.
- **Converting** (`convert`): a Hugging Face directory to a GGUF file in one pass, with no intermediate file.
  - `convert_with` takes an importance matrix (`convert::imatrix`: the GGUF form and the older `.dat` form), for the
    formats that use one; `convert_with_keys` adds descriptive `general.*` keys of the caller's own.
  - `Recipe`: a mix of formats as text, `kind [@ blocks] = FORMAT` lines (the first matching rule wins), a default,
    and an optional `file_type = NAME` line for the file's `general.file_type`.
  - `convert::presets`: the standard quantisation presets (Q4_K_M, IQ4_XS and the rest) as rules, each tensor's format
    in a preset, with per-tensor overrides (`plan_formats`), as a recipe (`preset_recipe`); the formats the rules
    always set (`forced_format`) stand over any plan, so that a recipe's file is the one the common tools make from
    the same choices, byte for byte.
  - `plan_file`: the file `convert` would write (metadata, each tensor's name, dimensions and format) without writing
    it, in seconds for a large mixture.
  - The tokenizer keys of a Hugging Face directory for Gemma 4, Phi-3 and Llama 2 style `tokenizer.json` files, beside
    the byte-level BPE and SentencePiece ones.
- `DeviceChoice` has the variant `Metal` (a breaking change for an exhaustive `match`).
- Built on tensmath 0.1.4, tensmath-cuda 0.2.9, tensmath-metal 0.1.0, tensmem 0.11.3, tensformats 0.3.5, tenstok
  0.3.5 and tenschat 0.4.4.

## 0.1.1

- `Session::notes`: things about a model worth knowing that need nothing done, apart from `Session::warnings`. That a
  Hugging Face directory's config.json was completed from tenslib's table of transformers' defaults, and that a
  tokenizer has tokens past the embedding's rows (Gemma's text models), are notes now: as warnings they made a working
  model look broken.
- Quieter by default: what needs nothing done is a note, not a warning: how a file was written (bytes a vocabulary
  lacks, an index that lists tensors differently, a missing quantization version, special-token names not in the
  vocabulary, a split pattern run as a regular expression), the greedy setting of a model's generation config, and
  choices the summary shows already (a context made smaller so that the model fits, experts or weights kept on the CPU).
  Warnings no longer start with a rule's id.
- A drafter's file (DFlash, EAGLE-3) opened as a model says that it is a draft model, to give as its model's draft,
  instead of naming an unsupported architecture.
- Built on tensmath-cuda 0.2.8, tensmem 0.11.2, tensformats 0.3.4, tenstok 0.3.4 and tenschat 0.4.3 (was 0.2.7,
  0.11.1, 0.3.3, 0.3.3 and 0.4.2).

## 0.1.0

The full library, after the early releases: the models themselves (many families, dense and mixtures of experts,
from GGUF files and Hugging Face directories), on the CPU and NVIDIA GPUs, in a fast mode and an exact mode that gives
the same bits on every device; chat sessions with sampling, tool calls and constrained output; pictures, embeddings
and reranking; speculative decoding. The modules of the early releases keep their names.

- Downloads from the Hugging Face Hub (`hub`, the `hub` feature): a repository name resolved to its GGUF file or
  model directory, fetched into the Hugging Face cache shared with huggingface_hub (resumed, checked against the
  Hub's identity of each file), a cached copy found without the network. Moved here from tensrun, so that programs
  and the Python and Node bindings share it.

- A model whose sizes would make a weight matrix with a dimension of 0 (a `feed_forward_length` of 0, say) is refused
  when it loads; it loaded, and failed when run.
- `hub::Hub::stop_when`: a flag that stops a download (between files, and after each mebibyte), keeping what arrived
  to be resumed; `hub::Error::Stopped`.

Speed and memory, among the rest:

- A 4-bit prompt mode (`Model::set_fp4_prompts`, `SessionOptions::fp4_prompts`) on top of the fast mode: on an RTX
  50 series GPU, the products of NVFP4 and MXFP4 weights in calls of at least 32 tokens (reading a prompt), the
  experts of a mixture included, pack their activations to the weights' format and run on the 4-bit tensor cores;
  generation and draft checks keep 8 bits. On an RTX 5060 Ti, Llama-3.1-8B NVFP4 prompts 2,377 -> 6,099 tokens/s
  and gpt-oss-20b (MXFP4 experts) 4,842 -> 6,256. A reply after a prompt read so moves the next-token distribution
  from the exact one by a KL divergence of 0.0015 on the 8B (0.0002 for the fast mode) and 0.051 on gpt-oss (0.036
  for the fast mode). Off unless asked for. Tensors a file marks with `general.tensor_extra.prec_a4` false keep 8
  bits (`Matrix::a4`).
- Draft tables (`draft_table`): a model's most frequent next token after a few tokens, learnt from its own replies,
  proposed where prompt lookup has nothing and checked by the model, so the reply is its own. Read from the model
  file's metadata, a `.tdt` file beside it or a file named in `SessionOptions::draft_table`; a table for another
  vocabulary is passed over. About 1.2 times as fast on Llama 3 models, 1.1 on Gemma 4 E2B and Phi-4-mini. The fast
  mode only.
- Draft tables learnt from use (`SessionOptions::learn_drafts`, off by default): each reply added to a table kept in a
  file the caller names, written in the background and readable by the user alone.
- Grammar drafts: the text a grammar leaves no choice about (a tool call's keys, its punctuation) proposed for the
  model to check.
- A prompt cache (`SessionOptions::prompt_cache_bytes`, `prompt_cache_dir`): conversations a session moves on from
  kept in memory and, where a prompt's beginning comes back, on disk; a request that begins as one did starts from it.
- A KV cache of 8-bit values by default in the fast mode where the caller prefers it (`cache_types_preferred`), at
  half the memory; quantised caches read directly by the decoding kernels, and stored in one launch.
- The fast mode's prompt attention for heads of 128 (Llama, Qwen, Mistral, Phi-4) rebuilt: the queries in registers,
  two blocks a multiprocessor, the next tile's scores computed during this tile's softmax, addresses computed once,
  and sums in f16 where they are short enough to keep their accuracy (added in f32). Long prompts on an RTX 5060 Ti:
  Llama-3.1-8B 1.17 times as fast at 16,000 tokens and 1.26 at 32,000, Phi-4-mini 1.21 and 1.31, the replies' distance
  from the exact mode unchanged.
- The CPU's part of a long prompt: each token's run of visible cache found by binary search, not by scanning the cache
  (a cost that grew with the square of the prompt): gemma-4-E2B's long prompts 1.2 times as fast.
- Feed-forwards with gate and up in one matrix (Phi-3, Phi-4): a prompt's swiglu and its packing for the down
  projection in one pass, as the dense feed-forwards already had: the same bits, Phi-4-mini's prompts 2 to 3% faster.
- A quantised cache read as F16 for a prompt's attention (`kv_dequant_half`) 8 values a thread with one 16-byte store:
  the same values, long prompts 1 to 4% faster (gemma-4-E2B at 14,000 tokens 4%).
- A quantised cache's rotation and store (`kv_rotate_store`) with butterflies between the lanes of a warp and each block
  of 32 values quantised by a warp together: the same bytes, prompts 1 to 3% faster (Phi-4-mini, gemma-4-E2B, Llama).
- Gemma 4's heads of 512: warps in pairs, each computing half of every score once (the scores were computed twice), and
  twice the warps on a multiprocessor: long prompts of gemma-4-E2B up to 1.3 times as fast.
- Replies after long contexts with heads of 256 and 512 (Gemma 3 and 4): the fast mode's decoding reads a quantised
  cache directly for them too (`attention_decode_wide_d<d>`, one block for the query heads sharing a key head, spans
  of 32 to 128 keys by how many there are), where each generated token converted the cache to F16 from its first row,
  even for a sliding window's layer. gemma-4-E2B after 29,000 tokens generates 127 tokens a second (50 before), after
  14,700 141 (100), after 3,600 149 (142). A quantised cache converted to F16 elsewhere (prompts, mixed types) is
  converted from the least visible row on, not from row 0.
- Replies after long contexts where 2 or 3 query heads share a key head (Phi-4-mini's 24 on 8): the grouped decode
  kernel, which reads each key head's cache once for all its query heads, compiled for those groups too (it took 4
  to 8, so they read the cache once per query head). Phi-4-mini after 32,700 tokens 74 tokens a second (60 before),
  after 16,300 103 (89).
- Dependent launches for the generation step's own kernels (the cache's rotation and store, the decode attention and
  its merge, the conversion to F16, the embedding rows and the sampling's top-k), with tensmath-cuda's: on GPUs of
  compute capability 9.0 and later each kernel's launch overlaps the end of the one before. Generation 1 to 2.5%
  faster: gemma-4-E2B 162 tokens a second after 400 tokens (158), Phi-4-mini 159 (157.5), Llama-3.1-8B 82.1 (81.1).
- RoPE and the query's scale in the quantised cache's rotation-and-store launch (`kv_rotate_store`), where its chunks
  are whole heads and nothing comes between: Q and K read and written once instead of twice, two launches fewer a
  layer. The same values. Phi-4-mini's prompts 0.7% faster and its generation 1.4% (160.4 -> 162.7 tokens a second),
  Llama-3.1-8B's prompts 0.3 to 0.8%. `TENSLIB_ROPE_IN_STORE=0` keeps them apart.
- Gemma 4's heads of 256 and 512: the outputs rescaled only when a maximum grows, addresses computed once, and the
  scores in f16 runs of 32 added in f32; long prompts up to 1.08 times as fast, the distance from the exact mode
  unchanged.
- Gemma 4's global layers (heads of 512) take the fast mode's flash attention on the GPU for prompts, where they
  wrote out every score: long prompts 1.3 times as fast at 8,000 tokens, 1.9 at 30,000 (gemma-4-E2B, RTX 5060 Ti).

## 0.0.3

- `chat`: chat templates rendered for a model, and tool calls (tenschat 0.4).

## 0.0.2

- `tokenizer`: a model's tokenizer from a GGUF file or a Hugging Face directory (tenstok 0.3).

## 0.0.1

The first public release: an early one, which gathers the tenslib libraries published so far under the names the
full library gives them.

- `formats`, `canonical`, `error` (with `Error` and `Result`): model files read into one description (tensformats
  0.3).
- `grammar`: GBNF grammars and JSON schemas (tensgrammar 0.2).
- `dtype`, `quant`: the number formats of model weights and their decoders (tensmath 0.1).
