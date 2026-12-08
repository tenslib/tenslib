# Notices

tenslib is under the MIT licence or the Apache License 2.0, at your option (LICENSE-MIT, LICENSE-APACHE). It gives
the results of other projects' model runtimes and converters, follows the code of some of them, and holds tables
made from their data. Their notices below go with it.

## llama.cpp

A GGUF file runs here as llama.cpp (https://github.com/ggml-org/llama.cpp) runs it: the hyperparameters each
architecture reads and their defaults, the tensors it loads, and the network it computes (`src/model/`,
`src/encoder/`, `src/vision/`, the GPU kernels in `src/kernels/cuda/graph/`). The fast mode's packing of activations
is ggml's. A Hugging Face directory is described in GGUF's terms as llama.cpp's converter (`convert_hf_to_gguf.py`,
its `conversion/` package and `gguf-py`) would describe it (`src/model/hf_checkpoint/`). The code is this library's
own; each place cites the llama.cpp commit, file and function it follows. Two tables are made from llama.cpp's
source: `src/generated/hf_convert.rs` (which converter class handles each model, the GGUF names of the config keys
and of each tensor, the names it drops or strips) and `src/generated/file_types.rs` (the names of
`general.file_type`'s codes). `src/model/hf_checkpoint/tensors.rs` holds the text of the chat template llama.cpp's
converter writes for a Qwen3 reranker (`QWEN3_RERANK_TEMPLATE`, Qwen's instruction for the model), because a
reranker read from its directory must be prompted with exactly that text. llama.cpp's licence:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The lookup tables of ggml's number formats that the arithmetic reads are in the libraries tenslib is built on, each
with this notice in its own NOTICE.md: tensmath (the CPU) and tensmath-cuda (the GPU).

## transformers

Pictures and Hugging Face directories follow transformers (https://github.com/huggingface/transformers, Apache
License 2.0): a picture is resized with its filters, and a vision tower read from a directory runs as its model code
does. `src/generated/hf_convert.rs` holds the default values transformers' configuration classes give the
keys a `config.json` may leave out, and the list of model types it registers, read from transformers' source, so that
a directory gives the hyperparameters transformers would. The code is this library's own and cites the version and
files it follows. The Apache License 2.0 is in LICENSE-APACHE.
