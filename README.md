# tenslib

A Rust library for running large language models on your own machine: on the CPU (x86-64 or ARM, Linux or macOS),
an NVIDIA GPU (Linux) or a Mac's Apple silicon GPU (Metal). It reads model files (GGUF, safetensors and Hugging Face
directories), tokenises text, renders chat templates, runs the network, samples tokens and keeps a chat session,
with tool calls, constrained output, pictures and embeddings.

- **Fast, or reproducible to the bit.** The fast mode, the default, rounds the activations to 8-bit blocks for
  speed. The exact mode gives the same reply, bit for bit, on the CPU, on an NVIDIA or Apple GPU and with a model
  split between them, for tests and comparisons.
- **Many model families**: Llama, Qwen 2 to 3.5, Gemma 3 and 4, Phi, DeepSeek-V2, gpt-oss, LFM2, Ling 3.0 and
  others, dense and mixtures of experts, in every GGUF number format ([docs/models.md](docs/models.md)).
- **Models larger than the GPU** run with part of their weights in CPU memory, the split chosen by predicted speed
  ([docs/gpu.md](docs/gpu.md)).
- **Speculative decoding** with a smaller draft model, the model's own MTP block (Qwen 3.5, 3.6 and Qwen4) or prompt
  lookup, giving the same reply faster ([docs/speculative-decoding.md](docs/speculative-decoding.md)).
- **Nothing extra to install** for GPU support: no CUDA toolkit or Xcode, and a GPU build still runs on machines
  without one.

## The libraries it is built from

tenslib is built from smaller libraries, each its own repository with its own checks and releases, so that each can
be used on its own. tenslib re-exports them under short module names (`tenslib::formats`, `tenslib::tokenizer`,
`tenslib::chat`, ...).

| library | what it is |
|---|---|
| [tensmath](https://github.com/tensmath/tensmath) | the CPU arithmetic: the number formats, block formats decoded, dot products in a defined order, the thread pool (AVX2 and NEON) |
| [tensmath-cuda](https://github.com/tensmath/tensmath-cuda) | the same arithmetic on NVIDIA GPUs, the kernels compiled to PTX, and the GPU itself through the driver |
| [tensmath-metal](https://github.com/tensmath/tensmath-metal) | the same arithmetic on Apple GPUs, through Metal |
| [tensmem](https://github.com/tenslib/tensmem) | memory on the CPU (buffers, mapped files) and the GPU, and the list of devices |
| [tensformats](https://github.com/tenslib/tensformats) | model files (GGUF, safetensors, Hugging Face directories) read into one form, and the error type the libraries share |
| [tensgrammar](https://github.com/tenslib/tensgrammar) | GBNF grammars and their matcher, and JSON schemas turned into grammars |
| [tenstok](https://github.com/tenslib/tenstok) | tokenizers: GGUF vocabularies and `tokenizer.json` |
| [tenschat](https://github.com/tenslib/tenschat) | chat templates and tool calling |
| **tenslib** (this one) | the models (every architecture, on the CPU or the GPU, and the KV cache), sessions, sampling, speculative decoding, pictures, embeddings |

## Quick start

```toml
[dependencies]
tenslib = { version = "0.2", features = ["cuda"] }   # or "metal" on a Mac with Apple silicon
```

```rust no_run
use std::io::Write;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use tenslib::session::{Session, SessionOptions};

fn main() -> Result<(), tenslib::error::Error> {
    // A GGUF file or a Hugging Face directory. The defaults: the fast mode, the first GPU if there is one,
    // the model's own chat template and sampling settings, and a new random seed.
    let mut session = Session::open(Path::new("model.gguf"), SessionOptions::default())?;
    for warning in session.warnings() {
        eprintln!("warning: {warning}");
    }
    let cancel = AtomicBool::new(false); // set it from another thread to stop a reply early
    let (_reply, stats) = session.reply("Why is the sky blue?", Some(256), &cancel, |text| {
        print!("{text}");
        let _ = std::io::stdout().flush();
    })?;
    eprintln!("\n{} tokens in {:.1} s", stats.generated_tokens, stats.generate_seconds);
    // The session keeps the conversation: the next `reply` continues it.
    Ok(())
}
```

`SessionOptions` also sets the mode (`precision`), the device, the context length, sampling, a draft model, how much
GPU memory to use, and a function told how far loading has got (`progress`). Replies are sampled with a new random
seed each time by default, so they vary. For the same reply every time, set a seed (`options.sampling.seed = 42`),
or `temperature = 0.0` for the most likely token at each step; `tenslib::sampling::fresh_seed()` gives a new one,
for a request of its own. The `examples/` directory has three small programs: `generate` (one reply, sampled with a
new seed each run, which it prints), `tokenize` and `logits`.

`Session::reply` continues one conversation. A program that serves requests, each with its own conversation and
settings, uses `Session::generate` with a `Request`: a list of messages (or plain text, or token ids), optional
sampler settings for that request alone (its own sampler, started from its seed), a token limit and stop texts.
The `Completion` it returns has the text, why it ended (`Finish`: the model's end of turn, a stop text, the limit,
cancelled) and the token counts, with how many prompt tokens came from the cache: where a prompt starts with the
tokens of the request before, their results are reused.

**Text that must have a form.** A `Request` can carry a grammar (`Request::grammar`): only tokens the grammar
allows are drawn, and the model's turn ends only where the grammar is complete. `grammar::Grammar::parse` reads
GBNF grammars, and `Grammar::from_json_schema` makes the grammar of the JSON a schema allows
(tensgrammar).

**Tools and response formats.** A chat API's request (its messages, `tools`, `tool_choice`, a JSON schema for the
answer) is made ready by `Session::prepare_chat`: the prompt, and the reply's `chat::format::Format`, which knows
how this model's family writes its reasoning and its tool calls. `Session::chat_request` gives the `Request` to
generate from (the format's grammar, which for tools wakes only when a call begins, and not while the model is still
reasoning; `Request::reasoning_budget` ends the reasoning after so many tokens), and `Format::parse`, or a
`ReplyStream` fed each piece, reads the reply into reasoning, answer and tool calls.

```rust no_run
use std::path::Path;
use std::sync::atomic::AtomicBool;

use tenslib::chat::format::ToolChoice;
use tenslib::chat::request::ChatInputs;
use tenslib::session::{Session, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut session = Session::open(Path::new("model.gguf"), SessionOptions::default())?;
    let tools = serde_json::json!([{"type": "function", "function": {
        "name": "get_weather", "description": "The weather in a city now",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
    let messages = serde_json::json!([{"role": "user", "content": "What is the weather in Paris?"}]);
    let prepared = session.prepare_chat(&ChatInputs {
        messages: &messages,
        tools: &tools,
        tool_choice: ToolChoice::Auto, // or Required, or None; `allowed_tools` limits the calls to some functions
        allowed_tools: None,
        parallel_tool_calls: None,
        json_schema: None, // or the JSON schema the answer must fit
        extract_reasoning: true,
        enable_thinking: None, // None: the template's own default
        variables: &serde_json::Map::new(),
    })?;
    let request = session.chat_request(&prepared)?;
    let reply = session.generate(&request, &AtomicBool::new(false), |_| {})?;
    let message = prepared.format.parse(&reply.text, false)?;
    for call in &message.tool_calls {
        println!("{}({})", call.name, call.arguments); // get_weather({"city":"Paris"})
    }
    println!("{}", message.content);
    Ok(())
}
```

A model whose chat template has no place for tools gets them all the same, in a generic form: the tools as text in
the system message, and the reply held to an envelope that is a call or the answer. How each model writes its calls
is learned from its own chat template (tenschat). `Session::thinking` says whether a model reasons when a request
does not say, as its template shows.

Chat templates are rendered with Jinja2's meaning, as transformers runs them. Who places the start token of a
rendered conversation depends on where the model comes from: the template alone for a Hugging Face directory, as in
transformers; the vocabulary for a GGUF file (a start token the template wrote is taken off first,
so it is there once).

## Pictures

A model with a vision tower takes pictures in its prompt. The tower is a second file, the model's *projector*
(often named `mmproj-*.gguf`), or, for a model read from its Hugging Face directory, the directory itself, whose vision
weights are made into a projector in memory (`vision::directory`). So far Qwen3.5's and Qwen3-VL's kind (Qwen3-VL's
with its DeepStack features), Qwen2.5-VL's (window attention) and Gemma 4's (E2B, E4B and the
larger models, whose pictures their window layers read in both directions) are supported.

```rust,no_run
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use tenslib::chat::format::ToolChoice;
use tenslib::chat::request::ChatInputs;
use tenslib::session::{Session, SessionOptions};
use tenslib::vision::image::Image;

# fn main() -> Result<(), Box<dyn std::error::Error>> {
// The projector file, or the model's own directory where it holds the tower.
let options = SessionOptions { projector: Some("mmproj-F32.gguf".into()), ..SessionOptions::default() };
let mut session = Session::open(Path::new("Qwen3.5-0.8B-Q8_0.gguf"), options)?;
let picture = Arc::new(Image::decode(&std::fs::read("photo.png")?)?);
// A message's content as parts: the picture's place, then the question.
let messages = serde_json::json!([{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": "What is in this picture?"}]}]);
let variables = serde_json::Map::new();
let prepared = session.prepare_chat(&ChatInputs {
    messages: &messages,
    tools: &serde_json::Value::Null,
    tool_choice: ToolChoice::Auto,
    allowed_tools: None,
    parallel_tool_calls: None,
    json_schema: None,
    extract_reasoning: true,
    enable_thinking: None,
    variables: &variables,
})?;
let mut request = session.chat_request(&prepared)?;
request.images = vec![picture];
let reply = session.generate(&request, &AtomicBool::new(false), |text| print!("{text}"))?;
# let _ = reply;
# Ok(())
# }
```

A picture is read (PNG, or JPEG with the zune-jpeg decoder; turned as its EXIF orientation says), resized with
transformers' filter (the same bytes as torchvision's gives), run through the tower, and its embeddings take the
place the chat template marks, with the positions the model was trained with. What size it is resized to follows
where the model comes from: the publisher's settings for a model read from its Hugging Face directory, the projector
file's settings for a GGUF file (`SessionOptions::picture_sizes` chooses the other). Checked against transformers
running the publisher's own model: the same answer, token for token, on the test pictures. The tower's blocks run on
the GPU when the session does, in the same bits as on the CPU (a 1344 x 960 picture, 1,260 embeddings: 1.9 s,
against 25 s on the CPU); the language model reads the embeddings on the GPU as it reads text. Not yet: audio and
video.

## Exact and fast

<!-- speed:tenslib modes -->
| | exact | fast (the default) |
|---|---|---|
| arithmetic | every product and sum in float32, in one defined order, with the weights decoded exactly | before each product with quantised weights the activations are rounded to 8-bit integers in blocks of 32 or 256 values and multiplied as integers; with BF16 weights they are rounded to bfloat16; on the GPU, a prompt's attention rounds to f16, and Qwen 3.5's prompts use a chunked delta rule on RTX 30 series and later cards ([docs/modes.md](docs/modes.md) lists them all) |
| the same reply on every device (with the same seed) | yes, bit for bit | each device repeats its own results, but the CPU's and the GPU's can differ |
| speed (a mid-range RTX 50 series GPU (16 GB) and an 8-core 10th-generation Intel desktop CPU) | the reference the fast mode is measured against | on the GPU, generation 12% faster than exact (-1% to 63%) and prompts 4.4 times as fast (1.0 to 8.7), median of 26 models; on the CPU, generation 1% faster (-2% to 13%) and prompts 1.7 times as fast (0.9 to 2.3), median of 8 |
<!-- speed:end -->

Logits in the fast mode differ from the exact mode's by about 0.2 to 1.2 on most models, so greedy text can part
where two tokens are nearly tied. [docs/modes.md](docs/modes.md) has the details.

## Building

```bash
cargo build --release                     # CPU only
cargo build --release --features cuda     # with NVIDIA GPU support (needs no CUDA toolkit)
cargo build --release --features metal    # with Apple GPU support, on a Mac with Apple silicon (needs no Xcode)
cargo build --release --features hub      # with downloads from the Hugging Face Hub (tenslib::hub)
```

It needs Rust 1.99 or later. An NVIDIA GPU needs an RTX 20 series card or later and a driver from 525.60 or later
([docs/gpu.md](docs/gpu.md)); an Apple GPU, a Mac with Apple silicon.

## Model files

tenslib reads GGUF files, safetensors and Hugging Face model directories as their publishers ship them: a
directory runs straight from its `config.json` and weights, with no conversion step and nothing written to disk.
Its tokenizer, chat template, sampling defaults and pictures are the model's own. Each architecture is checked
against reference implementations on real model files. NOTICE.md credits the work this library builds on.

With the `hub` feature, `tenslib::hub` downloads a model by its repository name (`Qwen/Qwen3-0.6B-GGUF:Q8_0`: the
GGUF file of that quantization, every part of a split one, or a whole model directory) into the Hugging Face cache,
in the layout huggingface_hub writes, so the two share their downloads; each file is checked against the identity
the Hub gives, and a model already in the cache opens without the network.

## Alternatives

[llama.cpp](https://github.com/ggml-org/llama.cpp) is the most widely used engine for GGUF files, on more kinds of
hardware than tenslib (Vulkan, ROCm). In Rust, [mistral.rs](https://github.com/EricLBuehler/mistral.rs) and
[candle](https://github.com/huggingface/candle) run many of the same models. For serving many users on large GPUs,
[vLLM](https://github.com/vllm-project/vllm) and similar servers batch requests together, which tenslib does not.

## Checks

`make check`: formatting, clippy, docs and tests. CI runs the same for each push and pull request. After changing a
GPU kernel (`src/kernels/cuda/graph/*.cu`), `tools/build_cuda_kernels.sh` compiles them again. The comment standard
is in [COMMENTING.md](COMMENTING.md).

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.

The lookup tables of ggml's formats that the kernels read are in tensmath and tensmath-cuda, with ggml's notice
(their NOTICE.md).
