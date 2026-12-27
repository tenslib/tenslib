# What tenslib can run

## Models

These all run on the processor and with a graphics card, in both modes. In exact mode the results are the same on each.

A few are far too big for my computers. For those I made a tiny model with random weights and the same structure, and checked that
instead. They're marked with a star.

| Models | GGUF | Hugging Face folder |
|---|---|---|
| Llama 2 and 3 (3.1, 3.2), Mistral, Mixtral, TinyLlama, SmolLM2 | yes | yes |
| Qwen2, Qwen2.5, Qwen3, Qwen3-30B-A3B | yes | yes |
| Qwen 3.5, with and without experts | yes | yes |
| Qwen3-Next, Qwen3-Coder-Next * | yes | yes |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next | yes | not yet |
| Qwen2.5-VL, Qwen3-VL (dense) | yes | yes |
| Gemma 3 (text), Gemma 4 | yes | yes |
| Phi-3 mini, Phi-3.5 mini, Phi-4 mini | yes | yes |
| gpt-oss-20b | yes | yes |
| DeepSeek-V2, V2-Lite, GLM-4.7-Flash | yes | yes |
| DeepSeek-V3, R1, Kimi K2 (not tried) | yes | not yet |
| DeepSeek-V4, V4.1 and GLM-5.3-Flash * | yes | yes |
| LFM2, LFM2.5, LFM3 | yes | yes |
| Granite 3 and 4 (dense) | yes | yes |
| Muse Glimmer, Nemotron 3.5 Lightning (text) | yes | yes |
| NemoChonk Nano, also called Mistral 5 Nano | yes | not yet |
| Inkling-2-Mini | yes | yes |
| SmolLM3, Spark X2.5, K2-Horizon (dense), Mellum2, Flint, Ling 3.0 | yes | yes |
| Hunyuan dense (Hy-MT2-7B, for translating) | yes | yes |
| **For embeddings and reranking:** Qwen3-Embedding, BERT (bge), XLM-RoBERTa (bge-m3, bge-reranker-v2-m3), nomic-embed-text | yes | yes |

\* Checked on a tiny model, as the real one is too big for my computers.

"Yes" doesn't mean every file of it works. The [details for each model](#details-for-each-model) are further down.

**Pictures** work with Qwen4-35B-A3B, NemoChonk Nano, Muse Glimmer 1.5, Qwen 3.5, Qwen3-VL, Qwen2.5-VL and Gemma 4 (E2B, E4B and the larger ones), using a projector file or the Hugging Face folder.
Audio and video don't work yet.

## Files

### GGUF

Every GGUF number format works: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, the K formats (Q2_K to Q6_K), MXFP4, NVFP4 and F8_E4M3 (with their
`.scale` tensors, for a whole tensor or for each expert), and the IQ and TQ formats. That's 27 block formats.

On a graphics card the weights stay as they are in the file (except Q1_0 and Q2_0), so a model takes up about as much memory as its file.

If a model is split into parts (`...-00001-of-00003.gguf`), open the first and the others are found by name. If they're called something else, as in
Ollama's store, list them in `SessionOptions::parts`.

**PrismML's Bonsai files** (such as Ternary-Bonsai-2-9B-Q2_0) store some weights folded, with a Hadamard transform. These work for llama, qwen3, qwen35,
qwen3next and lfm3 models. They run on the processor, with the matrix products on the graphics card. Folded experts, and PrismML's own number formats
(PQ2_0, PTQ1_0 and the others), don't work yet.

### Hugging Face folders

A folder with `config.json`, `*.safetensors`, and `tokenizer.json` or `tokenizer.model` is read as it is, with no converting. Sampling settings and stop
tokens come from `generation_config.json`, as in transformers.

- **Already quantised folders** (bitsandbytes, GPTQ, AWQ) don't work. The exceptions are gpt-oss (MXFP4) and Inkling-2 (NVFP4 and MXFP8), and the FP8
  ones of DeepSeek-V4, V4.1 and GLM-5.3-Flash.
- **Folders that hold several models in one** only work for Qwen 3.5, Gemma 4, Qwen3-VL and Qwen2.5-VL.
- **Large MoE models can need disk space.** Some folders store every expert separately, and tenslib needs them joined up. If that would take more than half
  of your free memory, it writes them to temporary files in `~/.cache/tenslib` (or `$XDG_CACHE_HOME/tenslib`). For Qwen3-30B-A3B that's 57 GB. The space is
  given back when the model closes.
- **Qwen3-Reranker-0.6B** works as a reranker, with `Session::rerank`.

### Files that break the rules

Normally a file has to follow its format properly, or it's refused. `ReadOptions` lets you accept ones that don't, where they can still be read, and you get
a warning. Small oddities in the vocabulary, such as a special token number that's out of range, only ever give a warning.

## Tokenizers

- **In GGUF files:** BPE with every GGUF pre-tokenizer (all 64 of them: Llama 3, Qwen, DeepSeek, Mistral's Tekken and the rest), SentencePiece (Llama 2),
  Unigram (bge-m3) and WordPiece (BERT). The rwkv, plamo2 and hybriddna kinds don't work, and are refused when you load the model.
- **In Hugging Face folders:** a `tokenizer.json` with a BPE model, along with the settings in the files beside it, or a SentencePiece `tokenizer.model`.
  The embedding models in the table also work with their WordPiece or Unigram ones.

## Chat templates

The model's own template is used. It runs in a sandbox, so it can't reach your files, other programs or the network.

## Sampling

You can combine temperature (and dynamic temperature), top-k, top-p, min-p, typical, top-n-sigma, XTC, mirostat, adaptive-p, and the repeat, frequency and
presence penalties, and set a seed. DRY and infill aren't there yet.

## Conversations

A `Session` remembers the conversation, so each new turn only reads what's new. Models that keep a running state (Qwen 3.5, LFM2) can't rewind it, so it's
saved after each prompt. A new turn then only reads the last reply and your new message.

## Details for each model

This is for when you want to know exactly what's covered, or you're working on the code. The names in brackets are the ones GGUF files use
(`general.architecture`).

### Qwen

- **Qwen2 and Qwen3** (`qwen2`, `qwen3`, `qwen3moe`): nothing unusual. Qwen3-30B-A3B has experts in every block.
- **Qwen2.5-VL** (`qwen2vl`): checked on the 3B. Its picture part looks at the picture in windows.
- **Qwen3-VL** (`qwen3vl`): checked on the 8B. Some of what the picture part sees is added into the model's first blocks (DeepStack).
- **Qwen 3.5** (`qwen35`, `qwen35moe`): most blocks use linear attention, which keeps a running state instead of remembering every token.
  Models built on it work too.
- **Qwen3-Next** (`qwen3next`): Qwen 3.5's blocks, with key heads shared between value heads. Older files, from before `ssm_in` was split in
  two, give the same results as newer ones. The MTP block isn't read from a Hugging Face folder.
- **Qwen4-35B-A3B and Qwen3.8-Flash-Next** (`qwen4exp`): Qwen 3.5's blocks with several additions.
  - Several copies of the hidden state side by side, mixed at each step (hyper-connections).
  - Attention that picks which tokens to look at (QSA), and a table of word patterns (PLE). Choosing the tokens and looking up the table
    are done on the processor, and so is QSA's attention in exact mode.
  - The cache is always 16-bit on a graphics card.
  - The MTP block can guess ahead, from the model's file or one of its own.
  - Pictures work, using the projector file published beside it. With the same picture values in a tiny model, the scores were within 3e-5
    of a reference implementation.
  - I checked Qwen4-35B-A3B with the UD-Q3_K_XL file. Qwen3.8-Flash-Next is 360 GB at full size, so its results were checked on a tiny model.
    The real one does run, as a 1-bit file (UD-IQ1_S) on a 16 GB card.

### DeepSeek and GLM

- **DeepSeek-V2 and GLM-4.7-Flash** (`deepseek2`): checked on the real models. DeepSeek-V3, R1 and Kimi K2 are built the same way, so their GGUF
  files should work, but I haven't been able to try one. From Hugging Face folders, DeepSeek-V3's FP8 files and the OCR and vision versions
  don't work yet. GLM-4.7-Flash's MTP block does.
- **DeepSeek-V4** (`deepseek4`), **V4.1** (`deepseek41`) and **GLM-5.3-Flash** (`glm5-next`):
  - They run on the processor, and a graphics card can help with the matrix products. Text only, and the MTP block isn't used.
  - The folders as published work. They store weights in FP8, which are turned into Q8_0 for V4, BF16 for V4.1 (which loses nothing) and F32
    for GLM. The FP4 experts of V4 and V4.1 become MXFP4.
  - On the tiny models, the scores were within 3e-6 of a reference implementation for V4 and V4.1, and 1.2e-5 for GLM, over a 222-token prompt.
  - What's inside, for the curious. **V4:** four copies of the hidden state, a sliding window plus compressed older rows picked by an indexer, and
    experts chosen by score or from a table of tokens. **V4.1:** the same with the copies read one step later, and a hashed table of word
    patterns (Engram). **GLM-5.3-Flash:** four copies averaged at the end, a mix of linear and latent attention, and an indexer that picks
    positions.

### Others

- **Gemma 4** (`gemma4`): includes the 26B A4B, which has experts.
- **gpt-oss** (`gpt-oss`): the MXFP4 experts in the Hugging Face folder are rearranged the way GGUF has them, with no change to the values.
- **LFM2 and LFM2.5** (`lfm2`, `lfm2moe`): with and without experts. They use short convolutions with a small running state.
- **Ling 3.0** (`bailingmoe3`): mostly linear attention, with latent attention in every fourth block, and experts.
- **Muse Glimmer** (`muse-glimmer`): checked on the 30B at 4 bits, and a tiny model.
  - Pictures work, using the projector file published beside it or the Hugging Face folder (1.5 checked; 1.0's picture part is written
    but not run). A 672 x 480 picture takes about 1 second on my RTX 5060 Ti and 8 on an M6. It read 21 of 23 pieces of writing in
    made-up pictures.
- **Nemotron 3.5 Lightning** (`nemotron_h_moe`): a mix of Mamba-2, attention and expert blocks. The cache is always 16-bit on a graphics card.
  Files whose experts take a smaller (latent) input are refused for now.
- **NemoChonk Nano** (`nemochonk`): 95 billion weights, with 512 small experts in most blocks, of which 10 are used for each token.
  - Most blocks keep a running state (a "delta product", three updates a token). The other eight use attention, and past 2,048 tokens a
    small indexer picks which 2,048 to look at. The picking is done on the processor, and so is that attention in exact mode, and
    always on a Mac.
  - It runs on an NVIDIA card with as many experts there as fit. On a Mac it runs on the GPU if the whole model fits, so you'd need about
    32 GB for the smallest file. My Mac has 16 GB, so I checked it there with tiny models and with the first 12 blocks of the real one.
  - The cache is always 16-bit on a graphics card.
  - Thinking and tool calls work. How hard it thinks is set with `reasoning_effort`: `low`, `high` (what you get if you don't say) or `max`.
  - Pictures work, using the projector file published beside it. This picture part is a big one: on my RTX 5060 Ti a 912 x 672 picture takes
    about 1 second. With the same picture values in a tiny model, the scores were within 3e-5 of a reference implementation.
  - The MTP file isn't used yet.
  - I checked the real model with the UD-IQ2_XXS file, and its scores on tiny models.
- **Inkling-2-Mini** (`inkling2_loop`): 128 experts, and 12 layers that are run three times over. It runs on a graphics card with as many experts
  there as fit. From a Hugging Face folder the NVFP4 experts are kept as they are, and the MXFP8 ones are decoded.
- **Hunyuan dense** (`hunyuan-dense`): Llama's blocks, with the query and key norms after the rotary positions.

### Embeddings and reranking

The BERT family (`bert`, `nomic-bert`, `nomic-bert-moe`) runs through `tenslib::encoder::Encoder`. These don't chat. The matrix products run on a
graphics card, and the rest on the processor.

- **Checked on** bge-small-en-v1.5, bge-m3, bge-reranker-v2-m3, nomic-embed-text-v1.5 and nomic-embed-text-v2-moe.
- **Hugging Face folders** need safetensors weights, and a WordPiece `tokenizer.json` or a `sentencepiece.bpe.model`.
- **nomic-embed-text-v2-moe** has eight experts, two of them used, in every second block. GGUF files of it leave out the experts' bias. The
  Hugging Face folder has it, and uses the exact GELU, so its results are closer to the original.
