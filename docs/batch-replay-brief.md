# Brief: batching and replay on one A6000 (s101, goal g19 stage S1)

Status: approved by the Planner on 2026-12-15 (s101). The prompt set (BR-PROMPTS) is the Planner's amendment of the same day.

**The question.** Before any batching design, measure on one A6000 with our llama.cpp build:
- Run-to-run: is one prompt's output the same, bit for bit, every time?
- Solo shape: does the output move with the micro-batch size, the prefill chunking, or a cache that already holds other tokens?
- Same-scale co-batching: when k streams share one context and one batch, is each stream's output bitwise equal to the same stream run solo? What do the tokens per second do, per stream and in total?
- The same with the STE adapter attached at scale 1 to the whole context.

Nothing here has been measured on the A6000s before. The predictions it tests come from the pinned source: kernel choice moves with the token count, and the KV view pads to 256 cells. So co-batched rows are expected to differ from solo rows.

**BR-INSTRUMENT.** `llama-server` cannot give the logits of every position, or hold a fixed co-batch. So:
- A small C++ program, `scripts/batch_probe/batch.cpp`, links the static libraries of a llama.cpp CUDA build.
  - It loads the model once and makes one context.
  - It runs the prompts as one stream each: one after the other (solo), or as k sequences of one context, all in each batch (cobatch).
- Each step is one process. It writes one JSON line, one JSON line per logit row, and the engine's own log.
- The driver, `scripts/batch_probe.py`, uses the standard library, the grader's own prompt rule and s98's card and watch helpers (`scripts/context_room.py`). It builds the program outside the repository, renders the prompts, and runs the plans.

**BR-BUILD.** The first build is the grader's: `e21cdc11a` (b8783, the s80 build).
- The build record keeps the binary's sha256, the library commit, the library build directory and the compiler.
- The library tree is an argument. When WeaverAgent #798 (llama.cpp v1.1.1) merges, the same probe is built against that tree and the same plans run into new run directories.
  - The adapter stays granite-s81-a epoch 1, so the two builds compare on the same adapter.

**BR-HASH.** For every output row, the probe hashes the f32 logits (n_vocab floats, their raw bytes) with sha256.
- The probe carries its own sha256. At build time it is checked against Python's `hashlib`, on fixed strings and on 1 MiB of random bytes.

**BR-CARD.** Card 1 only: the A6000 at bus 02:00.0, with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES` set to its index.
- The other card runs the forward stage (s96). Nothing here touches it.
- Before each step the driver checks the card: no compute process, and under 100 MiB in use. If the card is busy, the plan stops cleanly before that step, with the status "waited".
  - It never stops a step it has started. It never waits in a loop or retries by itself.
  - A later command with `--resume` takes the plan up again at that step.
- The engine log must show the device on that bus.

**BR-SETTINGS.** As the grader's server:
- the grader's base GGUF (Granite 4.2 30B Q8_0, checked against its pinned sha256);
- every layer on the GPU;
- flash attention on;
- f16 KV cache;
- a batch of 2,048 and a micro-batch of 512 (the reference shape).

Other settings:
- Each stream has a window of 2,048 cells: n_ctx is k x 2,048, with kv_unified false unless a step says otherwise.
- Every run generates 128 tokens. End-of-text is ignored, so every stream has the same length.
- The weights exist only as Q8_0, so S1's "each precision" is Q8_0 here.

**BR-PROMPTS.** The grader's own pass C prompts for 16 heldout rows. The to_ste prompts of pass B are about 14,600 tokens: 16 of them do not fit one card.
- Rows: heldout rows of run 002 (base-1), by row id. A row is used when its prompt plus 128 tokens fits the window.
- System message: the pinned to_english prompt. User message: `<<<TEXT\n` + the row's B + `\nTEXT>>>`, the grader's rule.
- Rendered by `llama-server`'s `/apply-template` at the library build, as the grader does it.
  - That server runs on no card (`CUDA_VISIBLE_DEVICES` empty, no GPU layers). Only its template and tokenize endpoints are used.
- Prompt 0 is the fixed prompt of M1 and M2. Stream i is always prompt i.
- One to_ste prompt (pass B of the first row) for M1-STE.
- The prompt texts stay in the run directory. The report gives row ids, token counts and hashes.

**BR-COMPARE.** How a step is compared with its reference:
- A reference is a solo run's dump: every logit row as f32 bytes, and the tokens it fed.
- Each row is compared bitwise. A row that differs also gets its largest absolute difference.
- The decode is forced to the reference's tokens. So every row compares like with like, even after a difference.
- Each row's own argmax is recorded too. The first argmax that differs from the reference's next token is where a free greedy run would part from it.
- Every comparison asks for outputs at the same positions on both sides. llama.cpp drops unneeded output rows before the last layer, so "every position" and "the last position only" are different graphs. M2 measures that effect itself.

**BR-PLANS.**

| Plan | What | Reference |
|---|---|---|
| smoke | prompts 0 and 1 solo, then cobatch k 1 and k 2, 16 tokens | its own solo step |
| M1A | prompt 0, 20 repeats in one process, the cache cleared between | repeat 0 |
| M1B | prompt 0, 20 processes, the model loaded each time | process 0 |
| M1-STE | the to_ste prompt (window 16,384), 20 repeats in one process, the last prompt row and the generated rows | repeat 0, by hash |
| M2 | prompt 0: n_ubatch 1, 8, 64, 256, 512, 2,048; prefill in calls of 1, 7, 64, 512 tokens; 1,000 tokens of prompt 1 held in another sequence, or held and then removed, each with kv_unified false and true; outputs at the last position only. 3 repeats each | M2's own solo reference |
| M3 | cobatch, no adapter, k = 1, 2, 3, 4, 5, 8, 9, 16. M3A: each stream prefills alone, then all decode together. M3B: prefill packed together, then decode together. 4 repeats each, the first a warm-up for timing | the 16 prompts solo |
| M4 | M3 with the adapter attached at scale 1 to the context | the 16 prompts solo, with the adapter |

Each solo reference uses the same output positions as the steps compared with it.

**BR-RECORD.**
- For each step:
  - its settings, the exit and the result;
  - per repeat and stream: rows compared, rows equal, the first differing row, the first argmax parting, the largest difference, NaN rows;
  - the decode and prefill seconds;
  - the peak from `nvidia-smi`, and the commit.
- Timing covers `llama_decode` and the synchronize only. Hashing and comparing are outside it.
- The tables give the tokens per second for each k, in total and per stream, from the median of the timed repeats, and the gain over k 1.

**BR-WATCH.** The forward stage comes first.
- The driver compares the forward run's per-call decode rate, in its server log, before and during the plan (s98's CR-WATCH).
- A change of more than 5% stops the plan and is reported.
