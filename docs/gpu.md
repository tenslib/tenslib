# Running on an NVIDIA GPU

## Requirements

- Built with the `cuda` feature. It needs no CUDA toolkit: the compiled kernels are in the repository, and the
  NVIDIA driver's library is opened when the program runs. A program built with the feature runs on a machine
  without a GPU, on the CPU. Without the feature no GPU code is compiled.
- An NVIDIA GPU of the RTX 20 series or later, and a driver from 525.60 (December 2022) or later. The fast mode's
  tensor-core products and prompt attention need the RTX 30 series or later; older cards compute those exactly.

Choose the device with `SessionOptions::device` (`DeviceChoice`: `Auto`, the default, takes the first GPU when there
is one; `Cpu`; `Cuda(n)`). The reply is the same on every device in the exact mode.

## When the model fits

The whole forward pass runs on the GPU, with the weights in their stored format (a Q4_K_M model takes about its
file size) and the KV cache there too. Every GPU kernel returns the bits of the CPU code it replaces, so the
results are the CPU's.

qwen4exp differs: its pass runs on the CPU, with only its matrix products on the GPU.

When the caller has not chosen a context length, `Session::open` makes it smaller (to no less than 2048 tokens)
if that lets the whole model and its cache fit, and says so in `Session::warnings`. A context the caller chose is
kept, with a note of the size that would fit.

## When the model does not fit

- **A mixture of experts** keeps the experts of some of its blocks in CPU memory:
  everything else, and as many blocks' experts as fit, go to the GPU, and the pass still runs there. For a few
  tokens the CPU computes those blocks' experts; for a long prompt they are copied to the GPU a slice at a time.
- **A dense model** keeps the whole pass on the GPU when its cache fits: the matrices that do not fit stay in CPU
  memory and are *streamed*, copied to the GPU ahead of their use for a prompt, and computed by the CPU when
  generating token by token.
- Where the cache does not fit either, as many matrices as fit go to the GPU and only their products are computed
  there.

In the first two ways a prompt longer than one call is read **block by block** on an NVIDIA GPU: every part of it goes
through a block before any goes on to the next, so that the weights the block has in CPU memory are copied to the GPU
once for the whole prompt rather than once for every call. The copies are kept in memory that is free when the prompt
begins; where there is too little, the parts are made smaller, or the prompt is read in calls. The results are those of
the same parts read in calls. Models with a pass of their own (qwen4exp, inkling2_loop, nemotron_h_moe) are read in
calls. `TENSLIB_BY_BLOCK=0` in the environment turns it off, to compare.

Between these ways, and running on the CPU alone, tenslib chooses by predicted speed (`tenslib::plan`): while the
model loads it measures this machine's rates on the model's own matrices (about 50 to 100 ms), predicts each way's
speed, and takes another way than the default rules' where it is predicted to be clearly faster. `Session::plan`
reports the ways, their predicted speeds and the rates.

`SessionOptions::gpu_weight_bytes` limits the GPU memory given to weights; the rest stay on the CPU.

## Memory

- Weights are packed into one block of GPU memory, and 512 MiB of the GPU is kept back for working memory.
- While weights are copied to the GPU, several threads read the file ahead of the copy, no more than 1 GiB ahead:
  loading takes about half the time it took with the copy reading the file itself (Llama-3.1-8B Q4_K_M 4.7 to
  2.1 s, Qwen3-30B-A3B 14.6 to 7.9 s, on a mid-range RTX 50 series GPU reading from an NVMe disk).
- Weights of a mapped file that were copied to the GPU stay in the operating system's page cache where there is
  memory for it, so that the next load of the model reads memory and not the disk (Inkling-2-Mini Q4_K_M, 16 GiB,
  from a SATA SSD: 26 s the first time, 3 s after). They stay when all of the model's weights fit in the memory
  available (the kernel's figure for what can be taken without swapping; within a container, under its limit)
  with a reserve left for everything else: a quarter of the memory, at least 4 GiB. Otherwise they are dropped
  from the cache as they are copied, so that a machine whose memory does not hold the whole file keeps the part the
  CPU reads. The pages kept are the file's own, unchanged: the system drops them first whenever another program
  needs the memory.
- Weights left in CPU memory are read in while the session opens, on several threads, unless they are more than the
  memory available (they are then read as they are used). The same goes for a model on the CPU alone.
- `SessionOptions::progress` is told each step of loading: a matrix copied to the GPU, or a part of the weights
  read into CPU memory, with the bytes done and in all.
- A session gives all its GPU memory back when it is dropped.

## When another program takes GPU memory

A session is placed by the GPU memory that is free when it opens. Another program can take memory after that:

- **Working memory is held.** The session holds the working memory its placement planned (up to 384 MiB, and
  the room for copies of streamed weights) from the start, so another program cannot take it. Its own working
  memory gets it back as it needs it, and holds it again after each reply. `TENSLIB_HOLD_WORKING_MEMORY=0` holds
  nothing, for a GPU shared with programs that should have that memory.
- **While a model is placed**, a matrix that no longer fits on the GPU stays on the CPU, as for a model too large.
- **Part-way through a reply**, if the GPU still runs out of memory, the session moves to the CPU and carries on:
  it gives up its GPU memory and its draft model, computes the conversation so far again on the CPU, and continues
  the reply from where it was, more slowly. In the exact mode the reply is the one the GPU would have given; in the
  fast mode it can differ from that point on, as the two devices' replies can anyway.
- **Back to the GPU.** Before each later reply the session looks at the GPU's free memory (a look costs nothing)
  and goes back where the model fits with a margin kept free (512 MiB and a tenth of the weights and cache), placed
  as when it opened, then computes the conversation again there. A return that does not last eight replies
  doubles the wait before the next (2, 4, 8 ... up to 64 replies), since moving back costs a few seconds; one that
  lasts starts the waits again from the next reply. The draft model is not brought back.

Each of these is logged through the `log` crate (`lib.rs`, "Logging"): moving to the CPU and back at warn level,
the rest at info and debug. A program chooses which to show by the logger it installs.
