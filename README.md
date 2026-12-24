# tenslib

A Rust library for running language models on your own computer. Give it a model file, and it does the rest: reading the
file, turning text into tokens, running the model and writing the reply.

It works on Linux, macOS and Windows, using your processor, an NVIDIA graphics card, or the graphics in an Apple silicon Mac.

If you just want to chat with a model, you want [tensrun](https://github.com/goldnode/tensrun), which is built on this.

- **Lots of models:** Llama, Qwen (2 to 4), Gemma 3 and 4, Phi, DeepSeek, gpt-oss, LFM2 and more, in every GGUF number format.
  [The full list](docs/models.md).
- **GGUF files and Hugging Face folders,** read as they are, with no converting first.
- **Models too big for your graphics card** still run, with the rest in your computer's memory. [How that works](docs/gpu.md).
- **Tools, JSON answers, pictures and embeddings.**
- **Guessing ahead,** which gets you the same reply sooner. [The ways it can](docs/speculative-decoding.md).
- **Two modes:** a fast one, and an exact one that gives the same answer on every device, down to the last bit.
  [What the difference is](docs/modes.md).
- **Nothing extra to install:** no CUDA toolkit and no Xcode. A program built for graphics cards still runs on a computer
  without one.

## Why this exists

I started it to learn how these models work, by building all the parts myself. It's still a spare time project, and learning
is still the point.

## Quick start

```toml
[dependencies]
tenslib = { version = "0.4", features = ["cuda"] }   # or "metal" on a Mac with Apple silicon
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

`SessionOptions` is where you choose the mode, the device, how much text the model can remember, sampling, a draft model, and
how much of the graphics card's memory to use.

Replies are different each time. For the same one every time, set a seed (`options.sampling.seed = 42`), or set `temperature`
to 0.0 to always take the most likely word.

There are three small programs to start from in `examples/`: `generate`, `tokenize` and `logits`.

## Serving requests

`Session::reply` carries on one conversation. If you're writing a server, where every request has its own conversation and
settings, use `Session::generate` with a `Request`. That holds the messages (or plain text, or token ids), and can have its own
sampling, token limit and stop texts.

You get back a `Completion`, with the text, why it stopped, and the token counts. If a prompt starts the same way as the one
before, that part isn't read again.

## Making the model stick to a format

Give a `Request` a grammar (`Request::grammar`) and the model can only write what the grammar allows.
`grammar::Grammar::parse` reads GBNF, and `Grammar::from_json_schema` makes a grammar from a JSON schema.

## Tools

`Session::prepare_chat` takes a chat request the way OpenAI's API writes it (messages, `tools`, `tool_choice`, a JSON schema)
and gets it ready for your model:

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

Every family of models writes its tool calls differently. tenslib works out how from the model's own chat template. If the
template has no place for tools, the model is told about them in plain text instead, so they still work.

A few more things you might need:

- `ReplyStream` reads a reply as it's written, and splits it into thinking, answer and tool calls.
- `Request::reasoning_budget` stops the model thinking after so many tokens.
- `Session::thinking` tells you if a model thinks first when nobody says.

## Pictures

Some models can look at pictures: Qwen3.5, Qwen3-VL, Qwen2.5-VL and Gemma 4 so far. With a GGUF model that takes a second file,
the projector (often called `mmproj-*.gguf`). A Hugging Face folder already has that part in it.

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

It reads PNG and JPEG. On the test pictures it gives the same answers as Hugging Face's transformers, token for token. The
graphics card helps a lot here: a 1344 x 960 picture takes 1.9 seconds, against 25 on the processor.

Pictures are resized the way the model's files say. A GGUF file and the original folder can disagree about that, and
`SessionOptions::picture_sizes` lets you choose which to follow.

Audio and video aren't supported yet.

## Exact and fast

<!-- speed:tenslib modes -->
| | exact | fast (the default) |
|---|---|---|
| arithmetic | every product and sum in float32, in one defined order, with the weights decoded exactly | before each product with quantised weights the activations are rounded to 8-bit integers in blocks of 32 or 256 values and multiplied as integers; with BF16 weights they are rounded to bfloat16; on the GPU, a prompt's attention rounds to f16, and Qwen 3.5's prompts use a chunked delta rule on RTX 30 series and later cards ([docs/modes.md](docs/modes.md) lists them all) |
| the same reply on every device (with the same seed) | yes, bit for bit | each device repeats its own results, but the CPU's and the GPU's can differ |
| speed (a mid-range RTX 50 series GPU (16 GB) and an 8-core 10th-generation Intel desktop CPU) | the reference the fast mode is measured against | on the GPU, generation 12% faster than exact (-1% to 63%) and prompts 4.4 times as fast (1.0 to 8.7), median of 26 models; on the CPU, generation 1% faster (-2% to 13%) and prompts 1.7 times as fast (0.9 to 2.3), median of 8 |
<!-- speed:end -->

The rounding in fast mode moves the model's scores by about 0.2 to 1.2 on most models. You'd rarely notice, but where two words
were almost equally likely it may pick the other one. [docs/modes.md](docs/modes.md) has the details.

## Building

```bash
cargo build --release                     # CPU only
cargo build --release --features cuda     # with NVIDIA GPU support (needs no CUDA toolkit)
cargo build --release --features metal    # with Apple GPU support, on a Mac with Apple silicon (needs no Xcode)
cargo build --release --features hub      # with downloads from the Hugging Face Hub (tenslib::hub)
```

You need Rust 1.99 or later. An NVIDIA card needs to be an RTX 20 series or later, with a driver from 525.60 on.

## Model files

Hugging Face folders run straight from their `config.json` and weights, using the model's own tokenizer, chat template and
sampling settings. A few large mixture-of-experts models need temporary files while they're open, which
[docs/models.md](docs/models.md) explains.

With the `hub` feature, `tenslib::hub` downloads a model by name (`Qwen/Qwen3-0.6B-GGUF:Q8_0`). It uses the same cache as
Hugging Face's own tools, so nothing gets downloaded twice, and every file is checked. A model you already have opens without
going online.

One detail, if you compare token ids with other programs: the start token comes from the chat template for a Hugging Face
folder, and from the vocabulary for a GGUF file. Either way it's there once.

## The libraries underneath

tenslib is made of smaller libraries that you can also use on their own:

| Library | What it does |
|---|---|
| [tensmath](https://github.com/tensmath/tensmath) | the arithmetic, on the processor |
| [tensmath-cuda](https://github.com/tensmath/tensmath-cuda) | the same arithmetic on NVIDIA graphics cards |
| [tensmath-metal](https://github.com/tensmath/tensmath-metal) | the same arithmetic on Apple silicon |
| [tensmem](https://github.com/tenslib/tensmem) | memory, on the processor and the graphics card |
| [tensformats](https://github.com/tenslib/tensformats) | reading model files |
| [tensgrammar](https://github.com/tenslib/tensgrammar) | grammars and JSON schemas |
| [tenstok](https://github.com/tenslib/tenstok) | turning text into tokens and back |
| [tenschat](https://github.com/tenslib/tenschat) | chat templates and tool calls |
| **tenslib** | the models themselves, sampling, guessing ahead, pictures and embeddings |

You can reach most of them through tenslib too (`tenslib::formats`, `tenslib::tokenizer`, `tenslib::chat` and so on).

## Alternatives

- [llama.cpp](https://github.com/ggml-org/llama.cpp) is what most people use for GGUF files, and it runs on more kinds of
  hardware (Vulkan and ROCm, for example).
- [mistral.rs](https://github.com/EricLBuehler/mistral.rs) and [candle](https://github.com/huggingface/candle) are also in Rust,
  and run many of the same models.
- [vLLM](https://github.com/vllm-project/vllm) and similar are for serving lots of people at once from big graphics cards.
  tenslib answers one request at a time.

## Working on it

`make check` runs everything: formatting, clippy, docs and tests. If you change a CUDA kernel (`src/kernels/cuda/graph/*.cu`),
run `tools/build_cuda_kernels.sh` to compile them again. How comments are written is in [COMMENTING.md](COMMENTING.md), and
[NOTICE.md](NOTICE.md) credits the work this builds on.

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
