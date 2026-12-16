# Spec: the grader, the STE adapter's report card

**Status:** draft. **Version:** 0.2. **Date:** 2026-12-14.
**Parent:** [`docs/grader-agent-brief.md`](grader-agent-brief.md). **PRD:** [`docs/grader-agent-PRD.md`](grader-agent-PRD.md).

Clause names, file paths, keys and code spans are technical names.
"Must" and "never" are requirements. A clause marked **OPEN** needs something the platform does not provide yet.

## 0. Scope and design

**GRADER-DESIGN.** The operator's approved design (2026-12-14): an agent is a model, one fixed loop, and a database the operator manages.
- The agent works inside in STE. The STE adapter translates plain English in, and translates the answer back out.
- Classification is a plain lookup on STE text (approved verbs plus domain words). No classifier model is part of this design.

**GRADER-SCOPE.** The grader is the first job the agent runs on itself, and the report card of the STE adapter.
- It is not new machinery. It is the fixed loop over the rows of a table in agent state.
- Per pass, for each row, the loop:
  1. puts the row's input into a clear context;
  2. translates;
  3. writes the result to the row's next column;
  4. clears the context.
- After the last translation pass, the context is cleared once more and the agent grades every row. Each grade is stored as a column.

The grader does not train, merge, export or change any model file. WeaverTrain does that.

**GRADER-ENGINE.** Every result carries the engine label `llama-cpp-gguf` and the base model's GGUF sha256.
Results are never pooled or compared as one series with `python-hf` results.

**GRADER-STE-TEXT.** The approved word list and the forward system prompt derive from ASD-STE100, whose owner reserves reproduction.
- They are installed as agent state only.
- They never enter a public repository, a report body or a log that leaves the appliance.
- Records name them by sha256 only.

## 1. Handover from WeaverTrain

**GRADER-BASE.** The base model is the sealed Q8_0 of `ibm-granite/granite-4.2-30b` at revision `9e668ce1c538387ef24d3644e9b0606647762636`.
- GGUF sha256: `bd4d72b3377da4ab95b192575e4cd01d2babeb7042a1ebfa1e0e4d5345f5f888`.
- Derived tree: `4022bccb793a5afd78b4b7f6e1d90fe880594dfab146f6b32b660fb9a82f6bc5`.
- The KV cache stays f16.

**GRADER-ADAPTER.** Each adapter arrives as one **F32 LoRA GGUF**.
- WeaverTrain exports it from a sealed PEFT tree with llama.cpp's `convert_lora_to_gguf.py` at `e21cdc11a0461d8b0cbd28cc356d993bf6be7282`, keeping F32 tensors.
- A sealed handover manifest goes with each file. It records:
  - the GGUF sha256;
  - the PEFT tree hash;
  - the training run's tree hash;
  - the epoch and the stage (forward, or stage two);
  - the base GGUF sha256 it applies to.
- The model server loads it and selects it per request.
- The agent verifies the file against the manifest before the first use, and stops if they differ.

The first adapters:
- **Old adapter:** Granite R1 epoch 2, GGUF sha256 `3e668e78aa4ec186d7e3b67a97775d53c819ca60c29ecca452b455078638a212`, PEFT tree `9d94de6cfd724aad49e6320030e19cbbc7f14bc5a414ef62be586a1b092a2998`.
- **New adapters:** the four epochs of the s81 forward run, then the epochs of stage two.

## 2. Samples

**GRADER-SAMPLES.** Each row of the sample table belongs to one sample set. Every set is installed with its sha256.

| Set | Rows | Source | Identity |
|---|---|---|---|
| `heldout` | 100 | The forward held-out set: IDs `t001` to `t100`, the 100-segment kit. Fixed, source seed 2030. | input sha256 `b72e736069c4b05936460478f68c9b4fb9c167e3ae4f37d85d8489024a288af8` |
| `training_sample` | 50 | 50 sources of the 200 training pairs, seed 2034. They measure fit, not quality. | ordered IDs sha256 `e186c3bdbd87bff4a2a2585301e7e8277526226b95282f9d4536e94cdfaa1fd9` |
| `reverse_pool` | 400 | The 500-segment kit minus every trajectory UUID of the 100-segment kit. | kit sha256 `1e80e935c0008e0ca44dd9af633f3f0c29678f1799d0cb62d816102ca4ff489c` |
| `existing` | 900 | The operator's choice (2026-12-14): the two batch-200 source sets and the 500-segment kit. The batch sets hold 200 trajectories each, with 6,931 and 6,922 eligible segments. So the set takes one narration or final segment per batch trajectory, drawn with a fixed seed, plus the 500 kit segments: 400 + 500 rows. | batch-200 source sha256 `de201c0f342be8a12ff376b81b87d1e8078e8bb8dc874a56b3fc1a6d4f9c890e`; batch-200-2 source sha256 `4214931200cefdd05977c0d0cbfcb69376f205d4da07c423fe955d6fd4b7f5b4`; kit sha256 `1e80e935c0008e0ca44dd9af633f3f0c29678f1799d0cb62d816102ca4ff489c`; seed and drawn IDs recorded at install |
| `conversations` | operator's choice | The harder set: from the operator's own Claude Code conversations. Typed messages are kind `typed`, and test the messy way in. Model replies are kind `reply`, and test the clean internal text. | recorded at install |

The `conversations` set is an input that the operator supplies and installs. It never enters a repository, a report body or a pull request.

The `existing` set overlaps other sets:
- The batch sets contain the 200 training pairs' trajectories, so those rows measure fit, not quality.
- The kit contains `heldout` and `reverse_pool`.

A segment that is in two sets keeps one `row_id` and is tagged with each set. The bars read only `heldout` and the reverse held-out pairs.

**GRADER-DISJOINT.** No trajectory UUID of `heldout` ever becomes a reverse training pair.
The agent checks this by UUID before it seals reverse pairs. Row numbers or segment IDs alone are not enough.

Every row carries:
- its ID, set, kind (narration, final, typed or reply), and the trajectory UUID where it has one;
- the masked text with its `[[Cn]]` placeholders and the code map;
- its length bin.

## 3. State

**GRADER-STATE.** State is the platform's SQLite store with a declared schema.
- Each table has typed columns (text, integer, boolean, json) and one key.
- Install state fills the input tables before the first run. A large table travels in parts of at most 61,440 bytes.
- Each installed table carries the sha256 of its content. The first turn checks these against the handover manifest.

**GRADER-TABLES.** Installed ("in") and loop-written ("out") tables:

| Table | Key | Columns (type) | Kind |
|---|---|---|---|
| `ste_words` | `word` | `word` text, `part` text, `status` text (approved, forbidden, domain), `note` text | in |
| `risky_words` | `word` | `word` text (plain English), `ste_verbs` json, `rows` json, `count` integer, `source` text (grader or typed_logs), `confirmed_by` text, `confirmed_at` text | out, confirmed rows only (GRADER-RISKY) |
| `prompts` | `name` | `name` text (to_ste, to_english, grade), `sha256` text, `text` text | in |
| `adapters` | `name` | `name` text, `gguf_sha256` text, `peft_tree` text, `run_tree` text, `epoch` integer, `stage` text, `base_sha256` text | in, extended per handover |
| `samples` | `row_id` | `row_id` text, `set` text, `kind` text, `uuid` text, `a_text` text, `code_map` json, `length_bin` integer | in |
| `runs` | `run_id` | `run_id` text, `adapter` text (null for the base), `sets` json, `hops` integer, `prompts` json, `decode` json, `started_at` text, `ended_at` text, `status` text | out |
| `bounce` | `run_id, row_id`, stored as `bounce_id` | `bounce_id` text, `run_id` text, `row_id` text, `a` text, `b` text, `c` text, `d` text, `e` json (later hops), `finish` json, `checks` json, `grade_ac` text, `grade_ac_reason` text, `grade_bd` json, `settle` text, `gap` boolean | out, one column per pass |
| `review_items` | `item_id` | `item_id` text (opaque), `kind` text, `texts` json, `marks` json, `agent_grade` json | out |
| `review_key` | `item_id` | `item_id` text, `bounce_id` text, `arm` text, `epoch` integer | out, sealed |
| `verdicts` | `verdict_id` | `verdict_id` text, `item_id` text, `verdict` text (correct or incorrect), `reason` text, `note` text, `at` text | out, append-only |
| `reverse_pairs` | `pair_id` | `pair_id` text, `row_id` text, `uuid` text, `ste` text, `english` text, `bounce_id` text, `split` text | out, sealed |
| `results` | `name` | `name` text, `value` json | out |

The design's sample table, columns A to E, is `bounce`. Its key holds the run, so one sample row has one bounce row per adapter under test.

**GRADER-QUERIES.** Named read-only queries:

| Query | Returns |
|---|---|
| `pass_todo` | Rows of a run whose next column is still empty. |
| `next_ungraded` | The first review item, in the fixed shuffled order, that has no verdict. |
| `item_after_verdict` | One item's marks and agent grade. It returns nothing until that item has a verdict. |
| `progress` | Graded count and total, per review batch. |
| `arm_counts` | Accepted, Correct and Incorrect counts per arm, through `review_key`. Only after grading closes. |
| `bar_inputs` | The numbers each bar reads. |
| `gaps` | Rows with `gap` true, with their A and B text and the words that changed. |
| `diagnostic` | Failures grouped by set, kind, length bin, placeholder count, checker rule, settle class and drift kind. |
| `agreement` | A 2x2 table of agent grade against the person's verdict. |

## 4. Passes

**GRADER-PASS.** A run builds the columns in order, one pass per column. Each pass covers every row of the run before the next pass starts.

| Pass | Writes | Input in context | Prompt | Adapter |
|---|---|---|---|---|
| 1 | B | A only | `to_ste` | the adapter under test |
| 2 | C | B only | `to_english` | the adapter under test |
| 3 | D | C only | `to_ste` | the adapter under test |
| 4 and on | E, ... | the previous column only | alternate `to_english` and `to_ste` | the adapter under test |
| grade | grades | per GRADER-GRADE | `grade` for A against C only | the base, no adapter |

A base-model run (R0) uses no adapter in passes 1 and on.
- `runs.hops` sets the number of translation passes. The default is 3 (B, C, D).
- A run that adds hops writes E and later columns into `bounce.e`.

**GRADER-CLEAR.** The model context is cleared between passes and between rows.
- No KV cache, prompt cache or slot state carries over from another call.
- A pass sees only its own input column. It never sees A when it writes C or D, and never sees B when it grades A against C.

**OPEN 1:** the platform does not yet clear the context between passes on one agent. It must give a call a fresh context: no prompt cache and no shared slot.

**OPEN 2:** the fixed loop does not yet write one column per pass. It must write one column of a row per call, and run a pass over all rows before the next pass.

**GRADER-CALL.** Each translation call has one system message, the prompt named by sha256, and one user message.
- The user message is the text between `<<<TEXT` and `TEXT>>>` lines, as in training.
- Thinking is off: the reply starts after an empty `<think></think>`.

**GRADER-DECODE.** Decode greedily:
- one candidate, no sampling;
- reply budget `min(8192, len(input) // 2 + 256)`, in characters of the masked input;
- the prompt plus the budget must fit in 32,768 tokens, or the call stops before it starts.

Keep the first output only. Never repair it or choose a later one.
An empty output, or an output stopped by the budget, is a failure. It is recorded in `finish`, and later passes of that row are skipped.

**OPEN 3:** the decoding controls the model server exposes (greedy, budget, stop strings), and token counts, so the loop can check the 32,768-token limit before a call.

## 5. Checks (no model)

**GRADER-CHECK.** On every translated column, without a model call:
1. **STE,** on B and D (and later STE columns). The checker with the approved word list and the checker bundle `e21370fcd140a4bb5e7a0d2dd415c58d8ecead9333a9e730adb66ab96e7a851c`, limits 20 and 25 words. Approved word list sha256: `c622bc230bc0c29512ef16990f527bf32a5ffaffbe955f73751251a7e5ab4693`.
2. **Placeholders.** Every `[[Cn]]` of A appears once in each column, in the same order.
3. **Data.** Every number, version, path, identifier and quoted literal of A outside the placeholders appears unchanged.
4. **Not empty,** and not a copy of the column's input.
5. **No wrapper:** no `<<<TEXT`, `TEXT>>>`, role or think text.

**Accepted:** B is accepted when all five checks pass on B.

**What the checks cannot see:** meaning, intent, tone, or a fact restated wrongly in other words.

**OPEN 4:** whether the loop can carry the STE checker as a module, or must reimplement it. A reimplementation must give the same result as WeaverTrain's checker on a fixed test set that WeaverTrain hands over.

## 6. Grades

**GRADER-GRADE.** After the last translation pass, the context is cleared once more. Then the agent grades every row.

**A against C: the anchor.**
- A model call with the `grade` prompt. It sees only A and C, both plain English, never B or D.
- It answers with one verdict: faithful, minor drift, meaning changed or data altered.
- It adds a one-line reason, and a drift kind: omission, addition, changed fact, changed intent, data altered, or none.
- Translation is judged on intent and meaning, never word for word.

**B against D: mechanical, no model.**
- Normalize both STE strings: whitespace and case, with placeholders kept as tokens.
- Then compare: exact match, and the word-level differences as a list of the words removed and added.
- No model judges meaning here.
- **This is not a bar.** It shows whether the STE is stable after one return trip.

**D against E and later: settle or drift.**
- `settle` is `settled` when two STE columns of the same row match after normalization, and `drifting` when each hop changes them.

**GRADER-GAP.** A row whose STE settles fast (B matches D) but whose A against C grade is not faithful lost its meaning in the first hop: STE could not say it.
- `gap` is true for those rows.
- The `gaps` query lists them with A, B and the words involved.
- These rows map the gaps in the vocabulary table for the operator.

**GRADER-ANCHOR.** A consistent error can make B and D match while the meaning is gone. So:
- A against C stays the anchor;
- B against D never passes a row by itself.

**GRADER-BLINDSPOTS.** The report states these limits:
- The grade comes from the same base model that translated.
- Two errors can cancel: the forward drifts and the return drifts back, so A against C can look faithful.
- The A-against-C grade never sees B, so it cannot see an STE error that was repaired on the way back.

## 7. Human checks

**GRADER-AGREE.** A person checks the agent's grades:
- a fixed-seed sample of about 50 rows, drawn from the graded rows of the run under test, balanced by set and length bin;
- the person sees A and C, and grades Correct or Incorrect with a note, before the agent's grade is shown.

Agreement between the person and the agent is a reported number of its own: the 2x2 table and the share that agree.

It does not replace GRADER-REVIEW.

**GRADER-REVIEW.** The operator's full hand review from his s81 picks stands beside the agreement sample.
- **Forward, after the forward runs:** every accepted held-out B of the old adapter and of the picked forward epoch, about 126.
- **Final, after stage two:**
  - every reverse held-out answer of the picked stage-two epoch and of the base, 200;
  - every accepted forward held-out B of that epoch, about 63.
  - The old adapter's forward verdicts are reused. Its outputs are greedy and do not change.

That is about 389 answers in all. No sample replaces any of them.

**GRADER-BLIND.**
- Each review item has an opaque ID drawn with a fixed seed. The ID carries no arm, adapter or epoch.
- Items from the arms are mixed in a fixed shuffled order.
- `review_key` holds the map, and is never shown while grading is open.

**GRADER-SHEET.** The operator grades in Weaver Web, one item per screen.
- **Texts:**
  - Forward: A and B.
  - Reverse: the original English (the known good), the STE the model saw, and C, side by side.
  - Agreement sample: A and C.
- **Type:** large, plain, from local fonts only, with short lines and high contrast.
- **Controls:**
  - two buttons, **Correct** and **Incorrect**;
  - under Incorrect, optional reasons: minor drift, meaning lost, data altered, still STE, STE source lost meaning;
  - one note box per item;
  - Previous and Next, keyboard keys, and a progress line.
- **Hidden until graded:** the deterministic marks and the agent's grade appear only after a verdict for that item is saved (`item_after_verdict`).
- **Nothing external:** no outside scripts, fonts or addresses.

**GRADER-VERDICT.** Each click and each note change is written at once to `verdicts`, with a time.
- The latest entry per item counts, and older entries stay.
- Reopening goes to `next_ungraded`.
- Grading closes when every item has a verdict. Only then do `arm_counts` and the report read `review_key`.

**GRADER-SOURCE-FAULT.** A reverse item marked "STE source lost meaning" leaves the reverse score. The report counts these items apart.

**OPEN 5:** whether Weaver Web can hide fields until a verdict is saved, show one item per screen, and write each click at once.

## 8. Stages and picks

**GRADER-STAGE-FORWARD.**
- Runs: the base x2 (for the decode margin), the old adapter x1, and each new forward epoch x1.
- Sets: `heldout` and `training_sample`, with hops 3.
- Pick one forward epoch: the most accepted B on `heldout`, with a tie going to the earlier epoch. The rule decides only what is reviewed.

**GRADER-REVERSE-DATA.**
1. The picked forward epoch runs on `reverse_pool` with hops 3.
2. A row becomes a reverse pair when:
   - B is accepted;
   - C passes checks 2 to 5;
   - the A-against-C grade is faithful or minor drift.
   The pair is B as source and A as the known good.
3. Rows left out are named in the record.
4. Split with a fixed seed, balanced by length bin, into 100 reverse held-out and the rest training.
5. Seal `reverse_pairs` with the seed, the bins and the ID lists.

The agent grade filters training pairs only. It never filters held-out items, and it is never a bar.

**GRADER-STAGE-TWO.**
- When the stage-two epochs arrive, run each epoch on `heldout` (forward) and on the reverse held-out pairs (reverse, starting at B), and the base with `to_english` x2 on the reverse held-out pairs.
- Pick **one** epoch for both directions, because the deliverable is one adapter: the most accepted forward B plus reverse C passing checks 2 to 5, with a tie going to the earlier epoch.

A reverse row starts at B: its B is the sealed STE, its A is the known good, and pass 1 is skipped.

## 9. Bars

**GRADER-BAR-FORWARD** (the operator's bar). The forward direction of the new adapter passes when both hold:
1. **Accepted count:** its accepted B count on `heldout` is at least the old adapter's count minus the Q8 decode margin. The margin is the absolute difference between the two base runs.
2. **No rise in errors:** in the blind review, its count of Incorrect verdicts is no higher than the old adapter's. This count leaves out Incorrect verdicts whose only reason is minor drift, so it counts wrong meaning and data altered, as the operator worded the bar. Minor drift is reported apart. The operator confirmed this reading on 2026-12-14. On 2026-12-16 at 13:42 UTC the operator ruled that "no higher" is read through GRADER-INTERVAL: the bar passes when the 95% interval of the difference in Incorrect rates, new minus old, reaches zero or below. The raw count comparison is reported beside it, never a bar. The ruling covers this bar only, not GRADER-BAR-REVERSE.

It applies to the picked forward epoch, and again to the picked stage-two epoch.

**GRADER-BAR-REVERSE** (the operator's bar, 2026-12-14). The reverse direction passes when all hold:
1. **Checks:** its count of reverse held-out C that pass checks 2 to 5 is at least the base's count minus the reverse margin. The reverse margin comes from the base's two runs.
2. **No more errors:** its share of Incorrect verdicts is no higher than the base's.
3. **Floor:** at most 10% of its reviewed reverse answers are Incorrect.

**GRADER-INTERVAL.** Every count goes with its 95% interval. At about 63 answers per arm, a 10% Incorrect rate is known to about +/-7 points, and a difference between two arms to about +/-10 points.
"No rise" means "no rise these counts can show".

No string-overlap score is a bar. B against D, settle and agreement are reported, never bars.

## 10. Further uses of the same pairs

**GRADER-RISKY.** The `risky_words` table is filled from the A-to-B pairs of graded rows:
- Each plain-English word or phrase of A is mapped to the STE verb that B used for it, where the A-against-C grade was not faithful, or the row is a gap.
- The table counts how often each mapping appears, and names the rows.
- The live loop uses it as a tripwire on raw input: a risky word in a typed message marks that turn for care.
- **Alignment (the operator's choice, 2026-12-14):** the words of A that are absent from `ste_words`, beside the verbs of B that are absent from A. Each such pairing is a candidate row.
- **A second source of candidates:** the operator's own typed messages in his Claude Code session logs. Model replies are never used.
  - The mining runs where the logs live, under the operator.
  - The logs are an input the operator supplies, like the `conversations` set. No log text enters a repository, a report body or a pull request.
- **A person confirms each new row** before it enters `risky_words`. Only confirmed rows enter the agent's state. Candidates and their confirmations are kept with the confirming person and time.

**GRADER-LIVE-BD.** The live loop runs the B-against-D comparison of GRADER-GRADE on every turn's outbound text:
- B is the STE answer, C is its plain-English translation, and D is C translated back to STE.
- A mismatch holds the answer and goes on the trace (operator's ruling, 2026-12-14): the answer is not sent, and the trace records B, C, D and the differences.
- This runs the same normalization and comparison code as the grader, with no model judgment.

## 11. Report and handing back

**GRADER-REPORT.** The report reads only state. It gives:
- each bar, with counts, margin, interval and pass or fail;
- accepted counts per run and epoch, and checker defects by rule;
- the review counts per arm after grading closes, and the source-fault count;
- the agent grades: A against C per set and kind, B against D matches, settle classes, and gap rows;
- the agreement number from GRADER-AGREE;
- the diagnostic groupings;
- the identities of every input, adapter and prompt by sha256, and the engine label.

It contains no ASD-STE100 text and no text from the `conversations` set.

**GRADER-HANDBACK.** The sealed `reverse_pairs` go to WeaverTrain with a manifest that names, for each pair:
- the run and the adapter that made it;
- its checks and its A-against-C grade;
- its split, and the seed.

WeaverTrain verifies the manifest before it builds stage-two training data.

**OPEN 6:** how a sealed table leaves the appliance for WeaverTrain.

## 12. Open items

| No. | What the platform or the operator must provide |
|---|---|
| 1 | A fresh model context per call, with the context cleared between passes on one agent: no prompt cache, no shared slot. |
| 2 | The fixed loop writes one column per pass, and finishes a pass over all rows before the next pass. |
| 3 | Decoding controls (greedy, budget, stop strings) and token counts before a call. |
| 4 | The STE checker inside the loop, as a module or as a reimplementation that matches on a fixed test set. |
| 5 | Weaver Web hides fields until a verdict is saved, shows one item per screen, and saves each click at once. |
| 6 | A sealed table leaves the appliance for WeaverTrain. |
| 7 | The ASD-STE100-derived tables install locally and never reach a public repository. |
| 8 | Closed 2026-12-14: the `existing` set is the two batch-200 source sets and the 500-segment kit (GRADER-SAMPLES). |
| 9 | Closed 2026-12-14: the alignment and the person's confirmation per row (GRADER-RISKY). |
