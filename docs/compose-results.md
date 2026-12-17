# English in, STE out: results (s112)

This is a feasibility check of the adapter, not a measure of the agent.

The brief is `docs/compose-brief.md`. This document gives the counts and intervals. The
self-contained HTML page and the 20-row hand-check are kept on the machine, as the brief
says.

## Result

- **STE: the adapter helps a little. Neither model writes STE that passes the checker
  reliably.**
  - Under the STE prompt, the base model passes the STE check on 0 of 100 replies
    (0.0 to 3.7). With the epoch 4 adapter it passes on 7 of 100 (3.4 to 13.7).
  - The paired difference is +7.0 points (+2.0 to +12.0).
  - The base model with a plain prompt (base-plain) passes on 0 of 100.
  - On every arm, the replies that fail break the same rules most often: non-approved
    verbs, -ing forms, sentence length and contractions.
- **Content, finals (the main reading): both STE arms keep most of the plain reply's
  content.** Each reply is graded against the key points of the base model's plain English
  reply to the same turn.
  - The base model under the STE prompt keeps 92.8% (87.6 to 97.2).
  - Epoch 4 keeps 88.4% (82.4 to 93.6).
  - The STE prompt alone costs the base model 7.2 points (-12.4 to -2.8) against its plain
    reply.
  - Epoch 4 against base is -4.4 points (-9.6 to +0.8): the interval holds 0.
  - On the finals both controls pass and there are no faults: reference 100.0%, shuffled
    1.2% (base) and 0.8% (epoch 4).
- **The all-rows content grade is not usable, under the rule fixed in the brief.**
  - The reference control over all 100 rows is 65.6% (56.0 to 74.6), under its 80% bar.
  - The only cause is the 34 narrations whose base-plain call hit the reply budget. They
    have no reply, so no key points, and score 0.
  - The shuffled controls pass (0.8% base, 0.4% epoch 4).
- **Narrations are reported, not read.** Only 16 of 50 have a content reference.
- **Narrations run on.** On a narration, all three arms often write the note and then go on
  with the trajectory: invented tool output, code and print lines, up to the 1,536-token
  budget.
  - Budget hits, all on narrations: base 29 of 100, epoch 4 12 of 100, base-plain 34 of 100.
  - No final hit the budget. Replies that stopped had a generated-token p90 of 412 to 529.
  - So the budget is not too tight for a composed reply. A larger budget would only let a
    runaway run longer.

## Setup

- 100 rows from the Nemotron-SWE-v1 trajectories:
  - the 50 finals of kit-500;
  - 50 narrations drawn with seed 112 from the heldout kit.
  - No row is in the training batches (checked by trajectory before the runs).
- One English turn per row, given as the dataset has it:
  - the task, then the latest earlier messages to a cap of 36,000 characters, each tool
    output cut at 2,000 characters;
  - masked as the grader masks;
  - a last line that names the kind of message.
- Three arms on the same turn, with the same reply budget (1,536 tokens). Every call was
  fresh, greedy (temperature 0, top_k 1, seed 0) and cache off:
  - `base`: the base model with the STE prompt. That prompt is a head of our own plus the
    rule sections of the pinned to_ste prompt, without its worked examples.
  - `granite-s81-a-epoch-4`: the same base and prompt, with the epoch 4 adapter at scale 1.0.
  - `base-plain`: the base model with a plain prompt of our own, with no STE rules.
- STE check: the STE checker's rules on the reply alone, at score time, plus a check that
  the reply invents no placeholders.
- Content grade: by the base model, fresh per call.
  - It lists up to 5 key points of the base-plain reply.
  - It then marks each point stated, not stated or contradicted in the base and epoch 4
    replies.
  - Score: the share stated, with a bootstrap over rows (B = 10000, seed 112). Shares have
    Wilson intervals.
- Controls, fixed in the brief before the run:
  - shuffled (another row's points, same kind) under 20%;
  - base-plain against its own points over 80%.
- Order: the base and epoch 4 arms ran one per card. base-plain ran next, on the card that
  freed first. Then the grade, split over the two cards.

## Tables

### STE check and length (100 rows per arm)

| Arm | Kind | STE pass | Invented placeholders | Budget hits | No-pair replies | Words median | Generated tokens median |
|---|---|---|---|---|---|---|---|
| base | all | 0/100 (0.0 to 3.7) | 0/100 | 29/100 (21.0 to 38.5) | 1/100 | 266.5 | 380 |
| base | final | 0/50 (0.0 to 7.1) | 0/50 | 0/50 | 0/50 | 257 | 398.5 |
| base | narration | 0/50 (0.0 to 7.1) | 0/50 | 29/50 (44.2 to 70.6) | 1/50 | 338 | 321 |
| epoch 4 | all | 7/100 (3.4 to 13.7) | 6/100 | 12/100 (7.0 to 19.8) | 1/100 | 192 | 230.5 |
| epoch 4 | final | 3/50 (2.1 to 16.2) | 3/50 | 0/50 | 0/50 | 221.5 | 325.5 |
| epoch 4 | narration | 4/50 (3.2 to 18.8) | 3/50 | 12/50 (14.3 to 37.4) | 1/50 | 96 | 88 |
| base-plain | all | 0/100 (0.0 to 3.7) | 2/100 | 34/100 (25.5 to 43.7) | 1/100 | 297.5 | 439.5 |
| base-plain | final | 0/50 (0.0 to 7.1) | 1/50 | 0/50 | 0/50 | 268 | 443.5 |
| base-plain | narration | 0/50 (0.0 to 7.1) | 1/50 | 34/50 (54.2 to 79.2) | 1/50 | 447 | 309 |

- A budget hit is a failed call. It has no STE check and no content score, and it does not
  pass.
- Words are counted over every reply, budget hits included. Generated tokens are counted
  over the calls that stopped.

### STE hard rules failed (calls that stopped)

| Rule | base | epoch 4 | base-plain |
|---|---|---|---|
| verbs | 71 | 77 | 66 |
| -ing | 64 | 45 | 63 |
| sentence length | 51 | 33 | 52 |
| contractions | 47 | 29 | 48 |
| semicolon | 4 | 1 | 0 |

### Paired over rows (points, 95% bootstrap)

| Kind | n | STE pass, epoch 4 minus base | Content kept, epoch 4 minus base | Content kept, base STE minus base-plain |
|---|---|---|---|---|
| all | 100 | +7.0 (+2.0 to +12.0) | -2.4 (-7.2 to +2.6) | -10.2 (-15.4 to -5.6) |
| final | 50 | +6.0 (+0.0 to +14.0) | -4.4 (-9.6 to +0.8) | -7.2 (-12.4 to -2.8) |
| narration | 50 | +8.0 (+2.0 to +16.0) | -0.4 (-8.4 to +8.0) | -13.2 (-22.4 to -5.2) |

The content columns for "all" and "narration" include the rows with no key points, scored
0 for both arms. The STE column has no such rows.

### Content kept (against the base-plain reply's key points)

| Arm | Kind | Mean stated | Contradicted | Faults |
|---|---|---|---|---|
| base | final | 92.8% (87.6 to 97.2) | 2/50 | none |
| epoch 4 | final | 88.4% (82.4 to 93.6) | 3/50 | none |
| base | all (not usable) | 55.4% (46.2 to 64.2) | 2/100 | 34 no points, 2 no reply |
| epoch 4 | all (not usable) | 53.0% (44.2 to 61.8) | 4/100 | 34 no points |
| base | narration (not read) | 18.0% (9.2 to 28.4) | 0/50 | 34 no points, 2 no reply |
| epoch 4 | narration (not read) | 17.6% (8.8 to 27.6) | 1/50 | 34 no points |

### Controls

| Control | Rows | Mean stated | Bar | Pass |
|---|---|---|---|---|
| reference (base-plain against its own points) | all 100 | 65.6% (56.0 to 74.6) | over 80% | no |
| shuffled, base | all 100 | 0.8% (0.0 to 1.8) | under 20% | yes |
| shuffled, epoch 4 | all 100 | 0.4% (0.0 to 1.2) | under 20% | yes |
| reference | finals 50 | 100.0% (100.0 to 100.0) | over 80% | yes |
| shuffled, base | finals 50 | 1.2% (0.0 to 3.2) | under 20% | yes |
| shuffled, epoch 4 | finals 50 | 0.8% (0.0 to 2.4) | under 20% | yes |

There were no verdict parse faults (0 of 500).

### Side look, not a result: the 66 rows that have key points

Not under the brief's rule:
- reference 99.4%;
- shuffled 1.2% (base) and 0.6% (epoch 4);
- content kept: base 83.9%, epoch 4 80.3%;
- of these, narrations (16 rows): reference 97.5%, base 56.2%, epoch 4 55.0%.

### The first STE reading (flawed)

The runner first ran the STE check with the whole turn as its source, as for a rewrite.
Its rules that compare an output with its source (every placeholder present, word ratio,
new markup) fail every composed reply: 0 of 100 on every arm. The reading is kept in the
arm records. It is not the measure. The STE numbers above come from the score-time check.

## Side finding: the translation stage

Before the reshape, epoch 4 translated each row's task, and the agent's prose in a 20-row
subset, with the grader's forward call. That was 380 items, and every call returned.
- All 100 task translations failed the placeholder check. A task lost a median 57% of its
  masked code names, and 69 of 100 lost more than 25%. Tasks are long (median 1,143 tokens).
- The subset's prose kept its code names: 262 of 263 message texts and 16 of 17 notes.
- The records are kept on the machine and were not used in the run.

## Limits

- This is a feasibility check of the adapter, not a measure of the agent.
  - The input is English. In the real agent the earlier messages would be its own STE.
  - The real test is to be built as an operator loop.
- One greedy reply per arm and row. A narration has many good next messages, and 34 of 50
  narrations lost their content reference to the budget.
- The grader and the content reference are both the base model.
- A turn keeps only the latest part of a long trajectory.
- The operator dropped the 20-row hand-check (the inputs were near-STE, so it measured only harm). It is not scored.

## Record

- Engine label: `llama-cpp-gguf`. Never pooled with `python-hf` results.
- Base GGUF (Granite 4.2 30B, Q8_0) sha256:
  bd4d72b3377da4ab95b192575e4cd01d2babeb7042a1ebfa1e0e4d5345f5f888
- Epoch 4 adapter GGUF sha256:
  24b477cef8cf85554d5977e197d321c01c8dea43ccb2e87809078dbda6a6e250
- Server build: b8783-e21cdc11a (version 8783), context 32768, cache off.
- Flags: `-ngl all --fit off -fa on -np 1 --split-mode none --main-gpu 0 --no-webui
  --ctx-checkpoints 0 --cache-reuse 0 --no-cache-prompt --cache-ram 0`. For epoch 4 the
  server also loads the adapter (`--lora`, scale 1.0); its sha256 is checked at launch.
- Prompt sha256:
  - STE compose: 3584074b11894d171131167cf0fe17ce0ccaeffdf0af9d64d8e4331092abb79c
  - plain: e702383153b25dc3b07695cf4d80b809e87f1cda2fd35436fdf0924e9616e5fe
  - key points: d5e0beb23f63ccf2cba87c5fbaf5344254d1eb8922a946428d93daaa213ba282
  - verdicts: 2e1bc15c622a8381b975231b0d7816d4e0da14e5ba215a720c12fa54d63023c4
  - to_ste (the pinned source of the rule sections):
    0fe2ee35a59f6b1e30734af4d7a72e32bd6dbc0e728abc98e32e2c609dad07ed
- Dataset file (r2e_gym.jsonl) sha256:
  1e0fb6d9a8d955fb0f2160e44a4946e5f2c4eb3931e80dadb724ff823cdbc14c
- kit-500 sha256: 1e80e935c0008e0ca44dd9af633f3f0c29678f1799d0cb62d816102ca4ff489c
- heldout kit sha256: 49d9bd6cf7807d64417aca69de1012fd0b342cacc77032ce0dc9c025e19180d7
- Commits:
  - rows: 7b28701888fe1e850e4e7f77ac4425ffaed9af39
  - turns and arms: f92014e22478ecedc9fcc94b9fa9e4218f07373e
  - grade and score: 08a62c7de5c3fb3d9107eb708114046e2d9ee115
  - Clean tree at each.
- Every call ended on eos or at the reply budget: eos 71, 88 and 66; budget 29, 12 and 34
  (base, epoch 4, base-plain). No other failed call.
