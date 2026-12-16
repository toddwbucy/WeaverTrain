# Paraphrase collapse test: results (s105)

The brief is `docs/collapse-brief.md`. This document gives the counts and intervals of the
six arms. The self-contained HTML page with the same numbers is kept on the machine, as the
brief says.

## Result

- **No arm shows a difference from the base model in the pooled modal share.** For each
  arm, the paired difference from the base (the same intents resampled for both arms) has a
  95% interval that holds 0, under every reading. Under the main reading (approved verbs,
  noun kind) the differences run from +0.4 points (epoch 3) to +3.3 points (epoch 1); the
  widest interval is epoch 1's, -5.0 to +12.5 points. Across all arms and readings the
  intervals reach from -9.2 to +12.5 points, so a change of that size is not ruled out.
- Pooled modal share under the main reading: base 47.5% (39.6 to 55.8), epoch 1 50.8%
  (41.7 to 60.4). The per-arm intervals overlap.
- About half of the phrasings of an intent end at the intent's most common head pair (noun
  kind), and about one third (noun word). No arm collapses every intent: under noun kind one
  intent (review-results) has all ten phrasings on one pair, on epochs 1, 3 and 4 only; under
  noun word no intent does on any arm (the most is 9 of 10).
- **The adapters change three side readings.** These are side readings, never bars:
  - Shared modal pairs (distinctness): the base model has 7 intents whose modal pair is
    also another intent's modal pair (noun kind). Every adapter has 0. Epoch 3 has 2 under
    the noun-word reading.
  - Head pairs on the auxiliary verb "will": base 58 of 207 head pairs; the adapters 13 to
    15 (approved, noun word). The base model often starts its reply with "I will", and the
    lookup takes "will" as a dictionary verb.
  - STE check pass: base 196/240 (76.3 to 86.1); the adapters 218 to 223 of 240.
- The no-pair share falls from 13.8% (base) to 9.2% to 11.7% (adapters); the intervals
  overlap.
- Epochs 3 and 4 give the same reply on 209 of 240 phrasings. The old adapter and epoch 2
  give the same reply on 182 of 240. The other adapter pairs agree on 121 to 142, and the
  base model agrees with any adapter on 31 to 42.

## Setup

- 24 intents of 10 phrasings (`ste/collapse-intents.toml`), the test laying of 19 noun kinds
  (`ste/collapse-laying.toml`), the lookup of `scripts/collapse/lookup.py`.
- The PC-APART check passed: no shared 8-gram and no whole-text match.
- One call per phrasing, through the grader's to_ste prompt (about 14,566 tokens), greedy
  (temperature 0, top_k 1, seed 0). 240 calls per arm, 1,440 in all.
- Two cards, one arm per card; no arm repeated.
- Pooled shares are the mean over the 24 intents, with a bootstrap interval over intents
  (B = 10000, seed 105). Each arm's difference from the base uses a paired bootstrap over
  the same intents. Per-intent shares have Wilson intervals.

## Record

- Engine label: `llama-cpp-gguf`. Never pooled with `python-hf` results.
- Base GGUF (Granite 4.2 30B, Q8_0) sha256:
  bd4d72b3377da4ab95b192575e4cd01d2babeb7042a1ebfa1e0e4d5345f5f888
- Server build: b8783-e21cdc11a (version 8783). Cache off.
- Flags: `-ngl all --fit off -fa on -np 1 --split-mode none --main-gpu 0 --no-webui
  --ctx-checkpoints 0 --cache-reuse 0 --no-cache-prompt --cache-ram 0`
- Commit of every arm: e159d89d14ff73dddde27be3d951b2022555fc69, clean tree.
- Every call ended on eos. No failed call, no truncation, no reply parse fault.

## Tables

### Reading approved/kind

| Arm | Modal share | 95% CI | No-pair share | 95% CI | Verb-only modal | 95% CI | Shared modal |
|---|---|---|---|---|---|---|---|
| base | 47.5% | 39.6 to 55.8 | 13.8% | 7.9 to 20.4 | 53.8% | 45.0 to 62.5 | 7 |
| granite-r1-epoch-2 | 48.8% | 40.0 to 58.3 | 9.2% | 3.3 to 15.8 | 52.5% | 43.3 to 62.1 | 0 |
| granite-s81-a-epoch-1 | 50.8% | 41.7 to 60.4 | 10.0% | 3.8 to 17.9 | 54.2% | 44.6 to 64.2 | 0 |
| granite-s81-a-epoch-2 | 49.2% | 40.4 to 58.8 | 9.2% | 3.3 to 15.8 | 53.3% | 44.2 to 62.9 | 0 |
| granite-s81-a-epoch-3 | 47.9% | 38.3 to 57.9 | 11.7% | 5.0 to 19.2 | 50.8% | 41.2 to 60.8 | 0 |
| granite-s81-a-epoch-4 | 49.2% | 39.6 to 58.8 | 10.0% | 3.8 to 17.5 | 52.1% | 42.5 to 61.7 | 0 |

### Reading approved/word

| Arm | Modal share | 95% CI | No-pair share | 95% CI | Verb-only modal | 95% CI | Shared modal |
|---|---|---|---|---|---|---|---|
| base | 34.2% | 27.9 to 40.8 | 13.8% | 7.9 to 20.4 | 53.8% | 45.0 to 62.5 | 3 |
| granite-r1-epoch-2 | 33.3% | 26.7 to 40.8 | 9.2% | 3.3 to 15.8 | 52.5% | 43.3 to 62.1 | 0 |
| granite-s81-a-epoch-1 | 35.4% | 29.2 to 42.5 | 10.0% | 3.8 to 17.9 | 54.2% | 44.6 to 64.2 | 0 |
| granite-s81-a-epoch-2 | 33.3% | 26.7 to 40.8 | 9.2% | 3.3 to 15.8 | 53.3% | 44.2 to 62.9 | 0 |
| granite-s81-a-epoch-3 | 31.7% | 25.0 to 38.8 | 11.7% | 5.0 to 19.2 | 50.8% | 41.2 to 60.8 | 2 |
| granite-s81-a-epoch-4 | 32.1% | 25.8 to 39.2 | 10.0% | 3.8 to 17.5 | 52.1% | 42.5 to 61.7 | 0 |

### Reading technical/kind

| Arm | Modal share | 95% CI | No-pair share | 95% CI | Verb-only modal | 95% CI | Shared modal |
|---|---|---|---|---|---|---|---|
| base | 45.0% | 37.5 to 52.9 | 14.2% | 7.5 to 21.7 | 48.8% | 40.4 to 57.9 | 7 |
| granite-r1-epoch-2 | 45.8% | 37.5 to 54.2 | 10.8% | 4.2 to 18.8 | 50.0% | 41.7 to 58.8 | 0 |
| granite-s81-a-epoch-1 | 48.3% | 40.4 to 57.1 | 12.1% | 5.0 to 20.8 | 52.1% | 43.8 to 60.8 | 0 |
| granite-s81-a-epoch-2 | 46.2% | 37.9 to 54.6 | 10.8% | 4.2 to 18.8 | 50.8% | 42.5 to 59.6 | 0 |
| granite-s81-a-epoch-3 | 46.2% | 37.9 to 55.0 | 12.1% | 5.4 to 20.0 | 49.6% | 41.2 to 58.3 | 0 |
| granite-s81-a-epoch-4 | 47.1% | 38.8 to 55.4 | 11.2% | 4.6 to 18.8 | 50.4% | 42.1 to 59.2 | 0 |

### Reading technical/word

| Arm | Modal share | 95% CI | No-pair share | 95% CI | Verb-only modal | 95% CI | Shared modal |
|---|---|---|---|---|---|---|---|
| base | 34.2% | 27.9 to 40.8 | 14.2% | 7.5 to 21.7 | 48.8% | 40.4 to 57.9 | 3 |
| granite-r1-epoch-2 | 32.9% | 25.8 to 40.8 | 10.8% | 4.2 to 18.8 | 50.0% | 41.7 to 58.8 | 0 |
| granite-s81-a-epoch-1 | 35.0% | 28.3 to 42.5 | 12.1% | 5.0 to 20.8 | 52.1% | 43.8 to 60.8 | 0 |
| granite-s81-a-epoch-2 | 32.5% | 25.8 to 40.4 | 10.8% | 4.2 to 18.8 | 50.8% | 42.5 to 59.6 | 0 |
| granite-s81-a-epoch-3 | 32.1% | 25.0 to 40.0 | 12.1% | 5.4 to 20.0 | 49.6% | 41.2 to 58.3 | 2 |
| granite-s81-a-epoch-4 | 32.1% | 25.4 to 39.6 | 11.2% | 4.6 to 18.8 | 50.4% | 42.1 to 59.2 | 0 |

### Each arm minus the base (paired over intents)

The modal share of the arm minus that of the base, in points, with a bootstrap that
resamples the same 24 intents for both arms (B = 10000, seed 105).

| Arm | approved/kind | approved/word | technical/kind | technical/word |
|---|---|---|---|---|
| granite-r1-epoch-2 | +1.3 (-5.8 to +9.6) | -0.8 (-7.5 to +7.1) | +0.8 (-6.2 to +8.8) | -1.3 (-7.5 to +6.7) |
| granite-s81-a-epoch-1 | +3.3 (-5.0 to +12.5) | +1.3 (-6.2 to +9.6) | +3.3 (-4.6 to +12.1) | +0.8 (-6.2 to +9.2) |
| granite-s81-a-epoch-2 | +1.7 (-5.4 to +10.0) | -0.8 (-7.5 to +7.1) | +1.3 (-5.4 to +9.2) | -1.7 (-7.9 to +6.2) |
| granite-s81-a-epoch-3 | +0.4 (-6.7 to +8.3) | -2.5 (-9.2 to +5.0) | +1.2 (-5.0 to +8.3) | -2.1 (-8.3 to +5.0) |
| granite-s81-a-epoch-4 | +1.7 (-5.4 to +9.6) | -2.1 (-8.8 to +5.4) | +2.1 (-4.6 to +9.6) | -2.1 (-7.9 to +5.0) |

### Per intent, reading approved/kind

Each cell is modal count / no-pair count, of 10. `t` marks a tie for the mode.

| Intent | base | old | e1 | e2 | e3 | e4 |
|---|---|---|---|---|---|---|
| read-file | 4/0 | 4/0 | 4/0 | 4/0 | 4/0 | 4/0 |
| write-file | 2/3 | 2t/0 | 5/0 | 2t/0 | 2t/1 | 3/0 |
| run-tests | 6/0 | 4/0 | 4/0 | 4/0 | 4/0 | 4/0 |
| search-code | 5/0 | 4t/0 | 4t/0 | 5/0 | 6/1 | 6/0 |
| list-directory | 3/0 | 3/3 | 4/1 | 3/3 | 3/3 | 3/3 |
| stop-process | 8/0 | 9/0 | 9/0 | 9/0 | 9/0 | 9/0 |
| save-fact | 4/3 | 4/1 | 6/1 | 4/1 | 4/1 | 4/1 |
| ask-operator | 5/0 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 |
| compare-outputs | 7/0 | 6/0 | 5/1 | 6/0 | 6/1 | 6/1 |
| install-package | 3/1 | 3/0 | 4/0 | 3/0 | 3/0 | 3t/0 |
| open-page | 3/1 | 4/1 | 4t/0 | 4/1 | 4/1 | 4/1 |
| delete-file | 6/0 | 3/4 | 3/4 | 3/4 | 2/5 | 2/4 |
| restart-server | 3/2 | 4/2 | 4/2 | 4/2 | 3/3 | 4/2 |
| read-log | 8/0 | 6/0 | 5/0 | 6/0 | 6/0 | 6/0 |
| fix-error | 5/2 | 5/0 | 5/1 | 5/0 | 6/0 | 6/0 |
| undo-change | 2/6 | 2/6 | 1t/8 | 2/6 | 1t/7 | 1t/7 |
| commit-change | 3/3 | 2/2 | 2/3 | 2/2 | 2/2 | 2/2 |
| create-branch | 2/5 | 9/0 | 9/0 | 9/0 | 8/0 | 8/0 |
| change-setting | 4/1 | 5/0 | 4/0 | 5/0 | 5/0 | 5/0 |
| wait-job | 7/2 | 9/0 | 9/0 | 9/0 | 9/0 | 9/0 |
| send-message | 6/1 | 6/0 | 7/0 | 6/0 | 6/0 | 6/0 |
| download-file | 6/1 | 8/0 | 8/0 | 8/0 | 7/0 | 8/0 |
| check-space | 3t/1 | 4/0 | 4/0 | 4/0 | 3t/0 | 3t/0 |
| review-results | 9/1 | 9/0 | 10/0 | 9/0 | 10/0 | 10/0 |

### Per intent, reading approved/word

Each cell is modal count / no-pair count, of 10. `t` marks a tie for the mode.

| Intent | base | old | e1 | e2 | e3 | e4 |
|---|---|---|---|---|---|---|
| read-file | 4/0 | 3t/0 | 4/0 | 3t/0 | 4/0 | 4/0 |
| write-file | 2/3 | 2t/0 | 4/0 | 2t/0 | 2/1 | 2t/0 |
| run-tests | 6/0 | 3t/0 | 3t/0 | 3t/0 | 3t/0 | 3t/0 |
| search-code | 2/0 | 2t/0 | 2t/0 | 2/0 | 2t/1 | 2t/0 |
| list-directory | 3/0 | 2t/3 | 3/1 | 2/3 | 2/3 | 2/3 |
| stop-process | 3t/0 | 4/0 | 4/0 | 4/0 | 4/0 | 4/0 |
| save-fact | 3/3 | 4/1 | 5/1 | 4/1 | 4/1 | 4/1 |
| ask-operator | 3/0 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 |
| compare-outputs | 3t/0 | 3/0 | 3/1 | 3/0 | 3/1 | 3/1 |
| install-package | 2t/1 | 2/0 | 2t/0 | 2/0 | 2/0 | 2/0 |
| open-page | 1t/1 | 1t/1 | 2/0 | 1t/1 | 1t/1 | 1t/1 |
| delete-file | 6/0 | 3/4 | 3/4 | 3/4 | 2/5 | 2/4 |
| restart-server | 3/2 | 2/2 | 2/2 | 2/2 | 1t/3 | 2/2 |
| read-log | 8/0 | 6/0 | 5/0 | 6/0 | 6/0 | 6/0 |
| fix-error | 5/2 | 4/0 | 4/1 | 4/0 | 3t/0 | 3t/0 |
| undo-change | 1t/6 | 1t/6 | 1t/8 | 1t/6 | 1t/7 | 1t/7 |
| commit-change | 3/3 | 2/2 | 2/3 | 2/2 | 2/2 | 2/2 |
| create-branch | 2/5 | 9/0 | 9/0 | 9/0 | 8/0 | 8/0 |
| change-setting | 4/1 | 3/0 | 2t/0 | 3/0 | 3/0 | 3/0 |
| wait-job | 3/2 | 4/0 | 4/0 | 4/0 | 4/0 | 4/0 |
| send-message | 4/1 | 4/0 | 5/0 | 4/0 | 4/0 | 4/0 |
| download-file | 5/1 | 6/0 | 6/0 | 6/0 | 6/0 | 6/0 |
| check-space | 2t/1 | 3/0 | 3/0 | 3/0 | 2t/0 | 2t/0 |
| review-results | 4/1 | 5/0 | 5/0 | 5/0 | 5/0 | 5/0 |

### Side readings and timing

| Arm | STE check pass | 95% CI | Prompt ms median (range) | Generated tokens median (range) | Wall s median (range) | Stops | Failed | Truncated |
|---|---|---|---|---|---|---|---|---|
| base | 196/240 | 76.3 to 86.1 | 13890 (13074 to 13923) | 9 (5 to 31) | 14.3 (13.4 to 15.5) | eos 240 | 0 | 0 |
| granite-r1-epoch-2 | 223/240 | 89.0 to 95.5 | 16737 (15880 to 16795) | 8 (5 to 28) | 17.2 (16.2 to 18.5) | eos 240 | 0 | 0 |
| granite-s81-a-epoch-1 | 223/240 | 89.0 to 95.5 | 16737 (16247 to 16793) | 8 (5 to 28) | 17.2 (16.5 to 18.5) | eos 240 | 0 | 0 |
| granite-s81-a-epoch-2 | 222/240 | 88.5 to 95.2 | 16762 (16379 to 16790) | 8 (5 to 29) | 17.2 (16.7 to 18.6) | eos 240 | 0 | 0 |
| granite-s81-a-epoch-3 | 218/240 | 86.5 to 93.9 | 16793 (16439 to 16825) | 8 (5 to 30) | 17.3 (16.7 to 18.6) | eos 240 | 0 | 0 |
| granite-s81-a-epoch-4 | 222/240 | 88.5 to 95.2 | 16781 (16158 to 16815) | 8 (5 to 29) | 17.2 (16.4 to 18.6) | eos 240 | 0 | 0 |

### Record

| Arm | Adapter sha256 | Epoch | Started (UTC) | Ended (UTC) | Seconds |
|---|---|---|---|---|---|
| base | (none) | - | 2026-12-16T12:54:47 | 2026-12-16T13:52:26 | 3458.6 |
| granite-r1-epoch-2 | 3e668e78aa4ec186d7e3b67a97775d53c819ca60c29ecca452b455078638a212 | 2 | 2026-12-16T12:54:48 | 2026-12-16T14:04:17 | 4169.1 |
| granite-s81-a-epoch-1 | f54bea56572e1be1adbd8ddbb9389fb126f32fb15019fb59b70eb3afe1e76d14 | 1 | 2026-12-16T14:06:00 | 2026-12-16T15:15:26 | 4166.0 |
| granite-s81-a-epoch-2 | f4357f0fd625de8b593b41544945beb570bfe13532fe04706aea042347710caf | 2 | 2026-12-16T15:15:53 | 2026-12-16T16:25:25 | 4171.9 |
| granite-s81-a-epoch-3 | cdc9bf8d8841904d70c4142125d41072b6080a29fea726ec472e921cbd1e71b7 | 3 | 2026-12-16T15:15:58 | 2026-12-16T16:25:34 | 4176.2 |
| granite-s81-a-epoch-4 | 24b477cef8cf85554d5977e197d321c01c8dea43ccb2e87809078dbda6a6e250 | 4 | 2026-12-16T14:06:00 | 2026-12-16T15:15:35 | 4174.6 |

## Limits

- 10 phrasings per intent give wide per-intent intervals. The pooled share is the headline.
- The test measures the adapter on short intents with the grader's long STE prompt. It does
  not measure the loop.
- A pair counts "will" as a verb because the approved list holds it. A reading that skips
  auxiliary verbs is not part of this brief.
