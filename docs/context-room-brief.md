# Brief: the context room on one A6000 (s98)

Status: approved by the operator on 2026-12-15 (s98). Measured from the draft PR's head, by his wish, before any merge.

**The question.** On one A6000, how large can each context be when one loaded model serves two contexts, each with its own KV cache?
This is what WeaverAgent's s95 builds: one model and one adapter loaded once, one context at scale 0 (the base) and one at the adapter's scale, each with its own cache, never re-set, one request at a time.
Today the model is our Granite 4.2 30B Q8_0 (the sealed s80 file, read only). The Granite 4.1 8B waits for a later run.

**CR-INSTRUMENT.** `llama-server` cannot make two contexts over one model: its slots share one context.
- A small C++ program, `scripts/context_room/room.cpp`, links the static libraries of our llama.cpp CUDA build at `e21cdc11a` (the s80 build, the one the grader uses).
  It loads the model once and makes one or two contexts from it.
  It attaches the adapter, once, to the second context only, at scale 1. The first context has no adapter.
- Each probe is one process. It writes one JSON line and the engine's own log.
- The driver, `scripts/context_room.py`, uses the standard library only. It builds the program outside the repository and runs the probes.
  The build record keeps the binary's sha256, the library commit and the compiler.

**CR-CARD.** Card 1 only: the A6000 at bus 02:00.0, with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES` set to its index.
- The other card runs the forward stage (s96). Nothing here touches it.
- Before each probe the driver refuses a card that shows a compute process. It never waits in a loop.
- The engine log must show the device on that bus.

**CR-SETTINGS.** As s80's QM-FIT:
- every layer on the GPU, with no fitting step;
- flash attention on;
- one sequence per context;
- a batch of 2,048 and a micro-batch of 512, the server's defaults.

The cache type applies to K and V alike: f16 or q8_0.

**CR-FIT.** For each series, find the largest size per context on a grid of 1,024 tokens from 4,096 to 131,072 (the trained context; no RoPE scaling).
- Probe the maximum first. If it fails, probe 4,096. Then bisect between the largest size that passes and the smallest that fails.
- A probe passes when every context allocates and completes a 512-token prefill, the contexts one after the other.
- Only a memory failure counts as a "no": a `cudaMalloc` or CUDA "out of memory" error in the engine log. Any other failure stops the series.
- Confirm the result: one full prefill that fills the window, in each context, one after the other.
  If it fails, the series is reported as it stands, with no stepping down and no retry.

**CR-FIT-FULL.** A departure from QM-FIT, for series 4 only, on the Planner's word of 2026-12-15.
- Why: at 66,560 per context, both q8_0 contexts passed the 512-token probe, then the confirming full prefill ran out of memory.
  The CUDA memory pool grows with the tokens in a q8_0 cache under flash attention, and a short probe does not reach that growth.
- So the test at every bisection step is the full prefill of both contexts, one after the other. The grid, the order and the "no" rule are those of CR-FIT.
- The size found is confirmed by its own step. No separate confirm runs.

**CR-SERIES.** Four series:

| Series | Contexts | Cache |
|---|---|---|
| 1 | one | f16 (the anchor against s80's 73,728) |
| 2 | one | q8_0 |
| 3 | two, equal sizes, the adapter on the second | f16 |
| 4 | two, equal sizes, the adapter on the second | q8_0 |

The adapter is granite-s81-a epoch 1, the F32 GGUF of s81.

**CR-TEXT.** The prefill text is s80's fixed text (QM-TEXT): the files listed in `config/gguf-measure.toml`, joined in order, tokenized by the model's own vocab and repeated for a long window.

**CR-ISOLATION.** Does the adapter on one context change the other's output?
- Take 32 greedy tokens from a fixed prompt (the first 64 tokens of the fixed text) in each context of a two-context load, with the f16 cache at 4,096.
- Do the same in a plain base load: one context, no adapter loaded.
- Compare the token ids of the base context with the plain load's. The adapter context's ids are recorded too.

**CR-RECORD.** For each probe, the record gives:
- the size, the result and the commit;
- GPU memory in use, from CUDA in the probe after each step, and the peak from `nvidia-smi` during the probe;
- as the engine's log states them: the model buffer, each context's KV buffer and compute buffers, and the adapter buffer.

**CR-WATCH.** The forward stage comes first.
- The driver compares the forward run's per-call token rates, in its server log, before and during the measurement.
- A change of more than 5% stops the measurement and is reported.
