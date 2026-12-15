# Report: the context room on one A6000 (s98)

Measured on 2026-12-15 from 14:59 to 15:11 UTC, by `scripts/context_room.py` at `50db53026ec041d020f991b8448d7eec4fa62935` (the draft PR's head, by the operator's wish).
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
| 4 | 2, adapter on the second | q8_0 | 66,560 passed the probe | **no** | 8,840 / 8,840 | 283.09 / 283.09 | out of memory |

- **Shared by every series:** the model buffer, 29,250.52 MiB. Series 3 and 4 add a LoRA buffer of 536 MiB.
- **Series 1 equals s80's 73,728** with the server, as it should.
- **Series 4, reported as it stands (CR-FIT):**
  - At 66,560, both contexts allocated and passed the 512-token probe: 48,402 MiB in use.
  - The confirming full prefill of context 1 then failed with a CUDA out-of-memory error, while the CUDA memory pool grew (`cuMemCreate`).
  - The compute scratch of a q8_0 cache under flash attention grows with the tokens already in the cache. A 512-token probe does not reach that growth.
  - So 66,560 is an upper bound, not a result. The largest size that passes a full prefill is not measured.
- **Prefill time of the confirms:**

  | Series | Prefill | Seconds |
  |---|---|---|
  | 1 | 73,728 tokens | 108.5 |
  | 2 | 131,072 tokens | 277.2 |
  | 3 | 34,816 + 34,816 tokens | 39.1 + 46.5 |

## Isolation (CR-ISOLATION)

32 greedy tokens from the first 64 tokens of the fixed text, with the f16 cache at 4,096:
- **The base context beside the adapter context equals a plain base load:** all 32 token ids are the same.
- **The adapter context differs from the plain load from the third token on**, as an adapter should.

So the adapter attached to one context does not change the other context's output.

## Watch (CR-WATCH)

The forward stage's decode rate during the measurement, against the calls before it with a like prompt length:
- 35 calls compared against 365;
- median change +2.5%, inside the 5% limit.

## Notes

- **Probe peaks from nvidia-smi:** it samples once a second, so it misses most 3-second probes. The CUDA figures in the table come from the probe itself.
- **The first launch** (output kept as evidence) stopped on a driver bug after its first probe. That bug is fixed in `50db530`.
