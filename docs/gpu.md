# Running on an NVIDIA graphics card

## What you need

- tenslib built with the `cuda` feature. You don't need the CUDA toolkit, and the program still runs on a computer without a
  graphics card (it uses the processor).
- An RTX 20 series card or later, with a driver from 525.60 (December 2022) or later. Fast mode is at its best from the RTX 30
  series on. On an RTX 20 it reads prompts with the exact arithmetic instead, which is slower.

`SessionOptions::device` chooses the device. `Auto`, the default, uses the first graphics card if there is one.

## When the model fits

Everything runs on the card. A Q4_K_M model takes up about as much of its memory as the file does on disk, plus room for the
conversation.

If you didn't choose a context length, and a shorter one would let the whole model fit, `Session::open` makes it shorter (never
below 2048 tokens) and tells you in `Session::warnings`. If you did choose one, it keeps yours and tells you what would have fitted.

With Qwen4 (qwen4exp) and NemoChonk (nemochonk), a couple of small steps still run on the processor. [models.md](models.md) says which.

## When it doesn't fit

What happens depends on the model:

- **Mixture-of-experts (MoE) models:** everything but the experts goes on the card, and as many of those as fit. The processor
  works out the rest while writing. For a long prompt they're copied to the card a slice at a time.
- **Other models:** what doesn't fit stays in the computer's memory. It's copied to the card as needed for a prompt, and worked
  out by the processor while writing.
- **When even the conversation's cache doesn't fit:** the card only does the matrix products it has room for, and the processor
  does everything else.

There's usually more than one way to split a model, so tenslib measures how fast your computer is while it loads (50 to 100 ms)
and picks the one it expects to be quickest. `Session::plan` shows what it considered.

`SessionOptions::gpu_weight_bytes` limits how much of the card's memory the weights may use.

### Long prompts, block by block

A model is a stack of blocks, and a long prompt is too big to go through in one go. The obvious way is to send each part of the
prompt through the whole stack in turn, but then everything that doesn't fit on the card has to be copied over again for every
part.

So tenslib does it the other way round. Every part goes through the first block, then every part goes through the second, and so
on, and each block's weights are only copied once. The results are the same as sending the same parts through in turn.

It needs some free memory on the card for the copies. With an MoE model in fast mode, tenslib sets some aside when it loads, if that
takes no more than a quarter of the room it would have used for experts. If there isn't enough, the parts get smaller, or it goes back
to the obvious way. Inkling-2 (inkling2_loop) and Nemotron (nemotron_h_moe) always use the obvious way for now. To compare the two,
`TENSLIB_BY_BLOCK=0` in the environment turns this off.

## Memory

- **On the card:** 512 MiB is kept free to work in. A session gives all its memory back when it's dropped.
- **Loading:** several threads read the file ahead of the copy to the card (up to 1 GiB ahead), which takes about half the time.
  On an RTX 5060 Ti with an NVMe disk, Llama-3.1-8B Q4_K_M went from 4.7 to 2.1 seconds, and Qwen3-30B-A3B from 14.6 to 7.9.
- **Loading it again:** if there's plenty of memory, the file stays in the system's cache, so the next load is much quicker.
  Inkling-2-Mini (16 GiB, on a SATA SSD) takes 26 seconds the first time and 3 after that. "Plenty" means the weights fit in the
  memory that's free, with a quarter of the total (at least 4 GiB) to spare. The system takes this memory back whenever another
  program needs it.
- **What stays off the card** is read in while the session opens, if there's room for it. If not, it's read as it's used.
- **Showing progress:** `SessionOptions::progress` is called at each step, with how many bytes are done and how many there are.

## When another program wants the card's memory

tenslib decides what goes where when the session opens. If things change after that:

- **It keeps hold of its working memory** (up to 384 MiB, and the room for copies), so another program can't take it halfway
  through. Set `TENSLIB_HOLD_WORKING_MEMORY=0` if you'd rather share.
- **If memory runs short while it's loading,** whatever no longer fits stays in the computer's memory.
- **If it runs out during a reply,** the session moves to the processor and carries on from the same place, only slower. In
  exact mode the reply is the one you'd have had anyway. In fast mode it can differ from there on.
- **It goes back to the card** before a later reply, once there's room to spare (512 MiB and a tenth of the model's size). If it
  gets pushed off again within eight replies, it waits twice as long before the next try (up to 64 replies), as moving takes a few
  seconds. A draft model doesn't come back.

It logs all of this through the `log` crate: moving to the processor and back are warnings, and the rest is info or debug.
