# Report: the context room on one A6000 (s98)

Measured on 2026-12-15, from the draft PR's head by the operator's wish: the four series and the isolation check from 14:59 to 15:11 UTC at `50db53026ec041d020f991b8448d7eec4fa62935`, and series 4 again from 15:13 to 15:31 UTC at `e0634a26e01536d13ef1309697cb7c1461a8b40f`, all by `scripts/context_room.py`.
The clauses are in [`context-room-brief.md`](context-room-brief.md).

## Inputs

- **Model:** Granite 4.2 30B Q8_0 (the sealed s80 file), sha256 `bd4d72b3377da4ab95b192575e4cd01d2babeb7042a1ebfa1e0e4d5345f5f888`.
- **Adapter, on the second context only, at scale 1:** granite-s81-a epoch 1 F32 GGUF, sha256 `f54bea56572e1be1adbd8ddbb9389fb126f32fb15019fb59b70eb3afe1e76d14`.
- **Probe program:** `room`, sha256 `26b867a93e763a6d195da6eae3fce249454a6b50b3d964dd8ce773906b7c2d18`.
  It links the static llama.cpp CUDA build at `e21cdc11a` (the s80 build). That build is not the SPU's build: CCCL 3.5.0 is outside the SPU's window.
- **Fixed text (QM-TEXT):** sha256 `0f834c691ce5c8bdf907871df9b421620a255afad4ce46c9e233742b5a5a868f`, 51,595 tokens, repeated for longer windows.
- **Card:** one RTX A6000, 49,140 MiB, the second card in PCI order. The forward stage ran on the other card throughout.

## Results

Each size is per context, on the 1,024-token grid from 4,096 to 131,072.
Buffers are as the engine's log states them, at the confirming load.

| Series | Contexts | Cache | Largest size per context | Full prefill confirmed | KV MiB per context | CUDA compute MiB per context | GPU in use at the end, CUDA (MiB) |
|---|---|---|---|---|---|---|---|
| 1 | 1 | f16 | 73,728 | yes | 18,432 | 312.01 | 48,322 |
| 2 | 1 | q8_0 | 131,072 (the grid's top) | yes | 17,408 | 408.09 | 47,892 |
| 3 | 2, adapter on the second | f16 | 34,816 | yes | 8,704 / 8,704 | 288.01 / 288.01 | 48,134 |
| 4 | 2, adapter on the second | q8_0 | 64,512 (CR-FIT-FULL, see below) | yes, at every step | 8,568 / 8,568 | 341.09 / 341.09 | 48,430 |

- **Shared by every series:** the model buffer, 29,250.52 MiB. Series 3 and 4 add a LoRA buffer of 536 MiB.
- **Series 1 equals s80's 73,728** with the server, as it should.
- **Series 4 first ran under QM-FIT:**
  - At 66,560 per context both contexts allocated and passed the 512-token probe, with 48,402 MiB in use.
  - The confirming full prefill of context 1 then failed with a CUDA out-of-memory error while the CUDA memory pool grew (`cuMemCreate`).
  - The compute scratch of a q8_0 cache under flash attention grows with the tokens already in the cache, and a 512-token probe does not reach that growth.
- **Series 4 was then rerun alone under CR-FIT-FULL**, a departure from QM-FIT on the Planner's word: the full prefill of both contexts was the test at every bisection step.
  - It ran from `e0634a26e01536d13ef1309697cb7c1461a8b40f`, 15:13 to 15:31 UTC.
  - 64,512 per context passed both full prefills (94.1 s and 106.8 s). 65,536 ran out of memory in the full prefill.

  | Size per context | Full prefill of both contexts | GPU in use at the end (MiB) |
  |---|---|---|
  | 35,840 | passed | 40,422 |
  | 51,200 | passed | 44,714 |
  | 59,392 | passed | 47,002 |
  | 63,488 | passed | 48,146 |
  | 64,512 | passed | 48,430 |
  | 65,536 | out of memory | - |
  | 67,584 | out of memory at allocation | - |

- **Prefill time of the confirms:**

  | Series | Prefill | Seconds |
  |---|---|---|
  | 1 | 73,728 tokens | 108.5 |
  | 2 | 131,072 tokens | 277.2 |
  | 3 | 34,816 + 34,816 tokens | 39.1 + 46.5 |
  | 4 | 64,512 + 64,512 tokens | 94.1 + 106.8 |

## Isolation (CR-ISOLATION)

32 greedy tokens from the first 64 tokens of the fixed text, with the f16 cache at 4,096:
- **The base context beside the adapter context equals a plain base load:** all 32 token ids are the same.
- **The adapter context differs from the plain load from the third token on**, as an adapter should.

So the adapter attached to one context does not change the other context's output.

## Watch (CR-WATCH)

The forward stage's decode rate during the measurement, against the calls before it with a like prompt length:
- the four series: 35 calls compared against 365, median change +2.5%;
- the series 4 rerun: 53 calls against 406, median change -0.6%.

Both are inside the 5% limit.

## Notes

- **Probe peaks from nvidia-smi:** it samples once a second, so it misses most 3-second probes. The CUDA figures in the table come from the probe itself.
- **The first launch** (output kept as evidence) stopped on a driver bug after its first probe. That bug is fixed in `50db530`.
