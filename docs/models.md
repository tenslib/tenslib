# What tenslib can run

## Models

These all run on the processor and with a graphics card, in both modes. In exact mode the results are the same on each.

A few are far too big for my computers. For those I made a tiny model with random weights and the same structure, and compared that with a
reference implementation. The table says which.

| architecture | models | GGUF | Hugging Face directory |
|---|---|---|---|
| llama | Llama 2, Llama 3 (3.1, 3.2), Mistral, Mixtral (mixture of experts), TinyLlama, SmolLM2 | yes | yes |
| qwen2 | Qwen2, Qwen2.5 | yes | yes |
| qwen3 | Qwen3 | yes | yes |
| qwen3moe | Qwen3 with experts in every block (Qwen3-30B-A3B) | yes | yes |
| qwen2vl | Qwen2.5-VL (checked on Qwen2.5-VL-3B): qwen2's blocks with multi-section RoPE, and pictures through its projector file (a tower with window attention); RMSNorm with the file's epsilon | yes | yes, with its own tower (Qwen2_5_VLForConditionalGeneration) |
| qwen3vl | Qwen3-VL (dense; checked on Qwen3-VL-8B): qwen3's blocks with Qwen 3.5's multi-section RoPE, and pictures through its projector file (or the directory's own tower), whose DeepStack features the first blocks add | yes | yes |
| qwen35, qwen35moe | Qwen 3.5, dense (linear attention with a recurrent state) and with experts, and models built on them | yes | yes |
| bert, nomic-bert, nomic-bert-moe | Encoders that make embeddings, with no chat (`tenslib::encoder::Encoder`; the products of the blocks on the GPU, the rest on the CPU): BERT (bge-small-en-v1.5; WordPiece), XLM-RoBERTa on the same graph (bge-m3, and the reranker bge-reranker-v2-m3 with its classification head; SentencePiece Unigram), nomic-bert (nomic-embed-text-v1.5; RoPE, gated feed-forward) and nomic-bert-moe (nomic-embed-text-v2-moe: eight experts, two used, in every second block; from a GGUF file without the publisher's experts' bias, which GGUF files leave out; from the publisher's directory with that bias and the exact GELU) | yes | BERT, XLM-RoBERTa and Nomic BERT encoders and rerankers (safetensors weights; a WordPiece `tokenizer.json` or a `sentencepiece.bpe.model`) |
| qwen4exp | Qwen4-35B-A3B (checked on its UD-Q3_K_XL file) and Qwen3.8-Flash-Next (360 GB in BF16, so checked on a small random model only): qwen35moe's blocks with hyper-connections (several residual streams, a mixer in place of each norm), QSA sparse attention and PLE n-gram embeddings; on a GPU the pass runs there but QSA's choice and attention and PLE's block, which run on the CPU, and with an F16 cache; its MTP block drafts (from the model's file or a file of its own); no pictures | yes | not yet |
| qwen3next | Qwen3-Next (80B-A3B, Qwen3-Coder-Next): qwen35moe's blocks with its key heads shared by consecutive value heads. Checked on a small random model with the structure (no real checkpoint fits a desktop GPU); files written before the split of `ssm_in` are read too (the same bits as a newer file) | yes | yes (read without the MTP head: its tensors are left out) |
| deepseek2 | DeepSeek-V2 and V2-Lite, and the DeepSeek-V3 class (checked on GLM-4.7-Flash; DeepSeek-V3, R1 and Kimi K2 use the same graph): multi-head latent attention, routed and shared experts | yes | DeepSeek-V2 and V2-Lite, and GLM-4.7-Flash with its MTP block; not yet DeepSeek-V3's FP8 checkpoints or the OCR and VL variants |
| gpt-oss | gpt-oss-20b: attention sinks, window attention, MXFP4 experts | yes | yes (its MXFP4 experts repacked into GGUF's layout) |
| gemma3 | Gemma 3 (text) | yes | yes |
| gemma4 | Gemma 4 (text), including the 26B A4B mixture of experts | yes | yes |
| phi3 | Phi-3 mini, Phi-3.5 mini, Phi-4 mini | yes | yes |
| lfm2, lfm2moe | LFM2 and LFM2.5, dense and with experts (short convolutions with a small recurrent state) | yes | yes |
| lfm3 | LFM3 | yes | yes |
| spark2_5 | Spark X2.5 | yes | yes |
| granite | Granite 3 and 4 (dense) | yes | yes |
| smollm3 | SmolLM3 | yes | yes |
| k2-horizon | K2-Horizon (dense) | yes | yes |
| mellum | Mellum2 | yes | yes |
| flint | Flint | yes | yes |
| bailingmoe3 | Ling 3.0: mostly linear-attention (KDA) blocks, every fourth latent attention, with experts | yes | yes |
| hunyuan-dense | Hunyuan dense (Hy-MT2-7B, a translation model): llama's blocks with the Q and K norms after RoPE | yes | yes |
| inkling2_loop | Inkling-2-Mini (Thinking Machines; 128 experts, NVFP4): no RoPE (a learned relative-position bias), short convolutions, attention over depth in place of the residual stream, and a core of 12 layers run three times. Its own pass runs on the GPU (or the CPU), with as many experts there as fit; a GGUF file with NVFP4 experts. Its chat format, with thinking and tool calls, is tenschat's | yes | yes: its NVFP4 experts kept and repacked, its MXFP8 ones decoded |
| deepseek4 | DeepSeek-V4 (Flash, Pro; far larger than this project's machines, so checked on a small random model of its structure, against a reference implementation: logits within 3e-6 over a 222-token prompt): four copies of the hidden state mixed by hyper-connections, attention over a sliding window plus compressed rows chosen by a lightning indexer, sinks, grouped low-rank output, experts routed by sqrt(softplus) or a token-hash table with a clamped SwiGLU; runs on the CPU (its products may use the GPU), text only, no MTP drafting | yes | yes: the published FP8 checkpoint (its FP8 weights dequantized and held as Q8_0) and its FP4 experts (repacked into MXFP4) |
| deepseek41 | DeepSeek-V4.1 (Flash; checked the same way on a small random model, logits within 3e-6 of the reference over a 222-token prompt): deepseek4's blocks with the copies read one sublayer late, compressed rows made in listed source blocks and chosen by listed indexers within candidate blocks, and Engram's hashed n-gram embeddings; runs on the CPU (its products may use the GPU), text only | yes | yes: the published FP8 checkpoint (dequantized to BF16, exactly), its FP4 experts (MXFP4) and its Engram tables and keys, computed from the checkpoint |
| glm5-next | GLM-5.3-Flash (checked on a small random model of its structure, against a reference implementation: logits within 1.2e-5 over a 222-token prompt): four hyper-connection copies read out by their mean, KDA linear-attention blocks and latent-attention blocks without RoPE over the positions a k-pool indexer selects, sigmoid-routed experts with clamped SwiGLU; runs on the CPU (its products may use the GPU), text only, no MTP drafting | yes | yes, the published FP8 checkpoint too (its FP8 weights dequantized to F32) |
| muse-glimmer | Muse Glimmer (text; checked on Muse-Glimmer-30B at 4 bits and on a small random model of its structure): window blocks with RoPE and full blocks without positions, a sigmoid output gate, norms after both sublayers | yes | yes |
| nemotron_h_moe | Nemotron 3.5 Lightning (text): Mamba-2, attention and mixture-of-experts blocks, one sublayer each; no positions in the attention blocks; squared-ReLU experts chosen by sigmoid scores. Files with latent expert inputs are refused for now; on the GPU the cache's keys and values are F16 | yes | yes |

**Pictures** work with Qwen 3.5, Qwen3-VL, Qwen2.5-VL and Gemma 4 (E2B, E4B and the larger ones), using a projector file or the Hugging Face folder.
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
  ones in the table.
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
