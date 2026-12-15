# Report: batching and replay on one A6000 (s101, goal g19 stage S1)

Measured on 2026-12-15 from 17:10 to 18:14 UTC on the draft PR's branch, by `scripts/batch_probe.py`.
- The smoke step and M1 to M3, and M4's first step, ran at `06c15c4a0dda11ee52815ff52affe3f9148eca73`.
- The rest of M4 ran at `4abc3a960fef9405fa773aa5d642c5175484bc28`, after the watch change below. The probe binary was the same throughout.

The clauses are in [`batch-replay-brief.md`](batch-replay-brief.md).

## Inputs

- **Model:** Granite 4.2 30B Q8_0, the grader's base, sha256 `bd4d72b3377da4ab95b192575e4cd01d2babeb7042a1ebfa1e0e4d5345f5f888`. Vocabulary 100,352.
- **Adapter (M4 only), at scale 1 on the whole context:** granite-s81-a epoch 1 F32 GGUF, sha256 `f54bea56572e1be1adbd8ddbb9389fb126f32fb15019fb59b70eb3afe1e76d14`. LoRA buffer 536 MiB.
- **Library:** the static llama.cpp CUDA build at `e21cdc11a0461d8b0cbd28cc356d993bf6be7282` (b8783, the grader's build).
- **Probe program:** `batch`, sha256 `2719c5807cf7222c238633df598ec6b6b3acb69b94232222e76d8a2869512570`. It builds with no warnings, and its sha256 matches Python's `hashlib`.
  - The first build was replaced after the smoke step: it counted the argmax parting on prompt rows too. That was fixed in `06c15c4a`.
- **Card:** one RTX A6000, the second card in PCI order. The forward stage ran on the other card throughout.
- **Settings:** every layer on the GPU, flash attention on, f16 cache, a batch of 2,048, a micro-batch of 512 unless varied, and 2,048 cells per stream. 128 generated tokens, greedy. The decode is forced to the reference's tokens whenever a reference is given.
- **Prompts:** the grader's pass C prompts (to_english, the B text of run 002, base-1) for heldout rows t001 to t016, rendered by `/apply-template` at the same build.
  - Token counts: 487, 600, 392, 614, 207, 246, 228, 221, 281, 210, 255, 212, 196, 227, 334, 188.
  - Prompt 0 is t001.
  - M1-STE used t001's pass B prompt (to_ste), 14,863 tokens.
- **Why not the to_ste prompts on the grid:** in the forward runs, pass B and pass D prompts measure 14,577 to 14,991 tokens. Sixteen streams would need about 237,000 cells; one f16 context on this card holds 73,728 (s98).

## M1: run-to-run

| Plan | What | Repeats equal to the first | Rows |
|---|---|---|---|
| M1A | prompt 0, 20 repeats in one process, the cache cleared between | 19 / 19 | 11,666 / 11,666 bitwise |
| M1B | prompt 0, 20 processes, the model loaded each time | 19 / 19 | 614 / 614 bitwise in each |
| M1-STE | the to_ste prompt, 20 repeats in one process, the last prompt row and the generated rows | 19 / 19 | equal sha256 at every row |

No NaN. On this card and build, the same prompt in the same shape gives the same f32 logits every time, in one process and across processes.

The grader gives the same result on its own (s100, no GPU work). Its two base runs (base-1 and base-2) are byte-identical at all 600 calls of 150 rows: B, C, D, both grades, the reply lengths and the generated token counts.

## M2: solo shape (prompt 0, 3 repeats per variant)

The reference shape is a micro-batch of 512 and the whole prompt in one call. Each variant's 3 repeats were identical to each other.

| Variant | Rows equal / compared | First differing row | Max abs diff | Greedy parting in 128 tokens |
|---|---|---|---|---|
| n_ubatch 1 | 0 / 1,842 | 0 | 10.38 | none |
| n_ubatch 8 | 0 / 1,842 | 0 | 13.64 | none |
| n_ubatch 64 | 0 / 1,842 | 0 | 11.32 | none |
| n_ubatch 256 | 0 / 1,842 | 0 | 13.29 | none |
| n_ubatch 512 (the reference shape) | 1,842 / 1,842 | none | 0 | none |
| n_ubatch 2,048 | 1,842 / 1,842 | none | 0 | none |
| calls of 1 token | 0 / 1,842 | 0 | 10.38 | none |
| calls of 7 tokens | 0 / 1,842 | 0 | 13.64 | none |
| calls of 64 tokens | 0 / 1,842 | 0 | 11.32 | none |
| calls of 512 tokens | 1,842 / 1,842 | none | 0 | none |
| 1,000 tokens held in another sequence, kv_unified false | 1,842 / 1,842 | none | 0 | none |
| the same, kv_unified true | 72 / 1,842 | 24 | 11.49 | none |
| held, then removed, kv_unified false | 1,842 / 1,842 | none | 0 | none |
| held, then removed, kv_unified true | 1,842 / 1,842 | none | 0 | none |
| outputs at the last position only | 381 / 384 | 486 (the last prompt row) | 0.0247 | none |

- **n_ubatch 2,048 equals 512:** the 487-token prompt fits in one micro-batch of either size.
- **The micro-batch shape decides:** calls of 1, 7 and 64 tokens give the same figures as micro-batches of 1, 8 and 64.
- **The cache:** another sequence moves the rows only in a unified cache. In a split cache, and after the tokens are removed, nothing moves.
- **Outputs at the last position only:** only the last prompt row differs, by at most 0.025, and the generated rows are bitwise equal. This is the output-row effect (BR-COMPARE), on that one row.

## M3 and M4: same-scale co-batching

Each step ran 4 repeats; every step's repeats were identical to each other. Rows are compared with the 16 prompts run solo, with the same settings and the same adapter state.

- M3A and M4A: each stream prefills alone, then every stream decodes in each call.
- M3B and M4B: the prefill is packed together.

### Bitwise against solo

| k | M3A rows equal | M3B rows equal | M4A rows equal | M4B rows equal | First differing row (A) | Greedy parting, first row (M3A / M3B / M4A / M4B) |
|---|---|---|---|---|---|---|
| 1 | 2,456 / 2,456 | 2,456 / 2,456 | 2,456 / 2,456 | 2,456 / 2,456 | none | none |
| 2 | 5,016 / 5,364 | 640 / 5,364 | 5,016 / 5,364 | 640 / 5,364 | 640 | none / none / none / 501 |
| 3 | 5,916 / 7,440 | 640 / 7,440 | 5,916 / 7,440 | 640 / 7,440 | 392 | none / none / none / 501 |
| 4 | 8,372 / 10,404 | 512 / 10,404 | 8,372 / 10,404 | 512 / 10,404 | 392 | none |
| 5 | 9,200 / 11,740 | 512 / 11,740 | 9,200 / 11,740 | 512 / 11,740 | 207 | 615 / none / none / 501 |
| 8 | 11,980 / 16,044 | 844 / 16,044 | 11,980 / 16,044 | 664 / 16,044 | 207 | 271 / 271 / 268 / 282 |
| 9 | 13,104 / 17,676 | 512 / 17,676 | 13,104 / 17,676 | 512 / 17,676 | 207 | 271 / 274 / 268 / 238 |
| 16 | 19,592 / 27,720 | 724 / 27,720 | 19,592 / 27,720 | 512 / 27,720 | 188 | 248 / 191 / 232 / 232 |

- **k 1** is bitwise equal to solo, with and without the adapter.
- **A form (prefill alone):** the prompt rows are equal and the generated rows differ.
  - From k 3, every stream differs from its first decode row.
  - At k 2, stream 0 stayed bitwise equal for all 128 tokens. Stream 1 (600 tokens) parted at row 640, its 41st generated row.
  - M4A's counts equal M3A's at every k. The adapter does not change which rows co-batching moves.
- **B form (packed prefill):** the rows differ from the prompt's first row, as M2's micro-batch result predicts.
- **Greedy tokens:**
  - Without the adapter, no stream's greedy token parted from solo within 128 tokens up to k 4 in either form.
  - With the adapter, the packed prefill parted already at k 2 (row 501, the 15th generated token of prompt 0).
  - From k 5 or k 8, streams part in both forms.
- **The largest absolute logit difference per step** in M3 and M4 ranges from 0.51 to 10.37 (raw logits, not probabilities). It is measured on rows where the decode is forced to the reference's tokens.

### Throughput (decode tokens per second, the median of the 3 timed repeats; prefill seconds include all-row logits)

| k | M3A total | M3A per stream | M3A gain over k 1 | M4A total | M4A per stream | M4A gain over k 1 | M3B gain | M4B gain |
|---|---|---|---|---|---|---|---|---|
| 1 | 21.21 | 21.21 | 1.00 | 18.31 | 18.31 | 1.00 | 1.00 | 1.00 |
| 2 | 41.21 | 20.61 | 1.94 | 35.21 | 17.60 | 1.92 | 1.94 | 1.94 |
| 3 | 60.33 | 20.11 | 2.84 | 50.01 | 16.67 | 2.73 | 2.82 | 2.77 |
| 4 | 78.77 | 19.69 | 3.71 | 66.15 | 16.54 | 3.61 | 3.62 | 3.71 |
| 5 | 96.93 | 19.39 | 4.57 | 82.87 | 16.57 | 4.53 | 4.57 | 4.54 |
| 8 | 110.46 | 13.81 | 5.21 | 98.73 | 12.34 | 5.39 | 5.15 | 5.37 |
| 9 | 143.63 | 15.96 | 6.77 | 126.23 | 14.03 | 6.89 | 6.64 | 6.71 |
| 16 | 241.72 | 15.11 | 11.40 | 211.30 | 13.21 | 11.54 | 11.19 | 11.21 |

- **The gain at k 2** is 1.94 without the adapter and 1.92 with it. **At k 4** it is 3.71 and 3.61.
- **The adapter's own cost at k 1** is 0.86 of the base's decode rate (18.31 against 21.21).
- **Per-stream speed** holds within 10% of k 1 up to k 5, then falls to 0.65 to 0.77 of k 1.
- **k 8 is slower per stream than k 9,** with and without the adapter (13.81 against 15.96, and 12.34 against 14.03). This is measured and not explained here.
- **Peak memory on the card** (`nvidia-smi`): 30,322 MiB solo, 38,008 MiB at k 16, and 38,600 MiB at k 16 with the adapter.

## The watch, and one stop

- **The forward stage's per-call decode rate moved:**
  - M1A, M1B, M1-STE, M2 and M3: -1.4%, +0.7%, -0.7%, -0.5% and +0.3%;
  - M4: -1.4%.
- **One stop:** M4 first stopped after its first step, on -13.8%.
  - The watch (s98's method) pooled every forward run's calls. Its "before" calls were the base runs', and its "during" calls the next run's, which carries an adapter. The stop came from that arm change, not from this card.
  - The watch now compares each call only with earlier like-length calls of the same run (`4abc3a96`). A test covers an arm change. M4 then resumed at its second step.
- **The adapter's own cost to the forward run's decode, apart from this measurement:** run 004 (granite-r1-epoch-2) decodes at 0.841 of run 003 (the base) on the same rows.
  - This is the median over its first 60 calls, with equal prompt lengths; the range is 0.795 to 0.846.
  - It is 0.8405 for the calls made while this measurement ran and 0.8407 for the rest.

## Against S1's falsifiers, on e21cdc11

| S1 falsifier | Measured |
|---|---|
| Run-to-run fails: no batching under any replay policy | Run-to-run holds, bitwise, in one process and across processes. |
| Co-batch bitwise equal to solo: SCL-5 is stricter than needed | Not equal from k 2 (one stream at k 2 held), with and without the adapter. A batch is deterministic as a batch: every repeat of a step was identical. |
| Small gain at k 2: not worth a fork | The gain at k 2 is 1.94 (1.92 with the adapter). At k 4 it is 3.71 (3.61). |

## Next

When WeaverAgent #798 (llama.cpp v1.1.1) merges, the same plans run again from a build against that tree, with the same prompts and the same adapter. The records stay on the machine, outside the repository.
