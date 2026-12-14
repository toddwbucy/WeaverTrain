# Spec: the grader agent for the STE adapter

**Status:** draft. **Version:** 0.1. **Date:** 2026-12-14.
**Parent:** [`docs/grader-agent-brief.md`](grader-agent-brief.md). **PRD:** [`docs/grader-agent-PRD.md`](grader-agent-PRD.md).

Clause names, file paths, keys and code spans are technical names.
"Must" and "never" are requirements. A clause marked **OPEN** needs an answer from the platform before the loop is built.

## 0. Scope

**GRADER-SCOPE.** The grader agent evaluates LoRA adapters of Granite 4.2 30B that translate between technical English and ASD-STE100 STE, in both directions.
- It runs frozen lists through the model, checks every output, has the operator grade every answer it must grade, applies the bars, and reports.
- It also makes the reverse pairs that WeaverTrain trains on in its second stage.
- It does not train, merge, export or change any model file.

**GRADER-ENGINE.** Every result carries the engine label `llama-cpp-gguf` and the base model's GGUF sha256.
Results are never pooled or compared as one series with `python-hf` results.

**GRADER-STE-TEXT.** The approved word list and the forward system prompt derive from ASD-STE100, whose owner reserves reproduction.
- They are installed on the appliance as state.
- They never enter a public repository, a report body or a log that leaves the appliance.
- Records name them by sha256 only.

## 1. Handover from WeaverTrain

**GRADER-BASE.** The base model is the sealed Q8_0 of `ibm-granite/granite-4.2-30b` at revision `9e668ce1c538387ef24d3644e9b0606647762636`.
- GGUF sha256: `bd4d72b3377da4ab95b192575e4cd01d2babeb7042a1ebfa1e0e4d5345f5f888`.
- Derived tree: `4022bccb793a5afd78b4b7f6e1d90fe880594dfab146f6b32b660fb9a82f6bc5`.
- The model server loads only this file as the base. The KV cache stays f16.

**GRADER-ADAPTER.** Each adapter arrives as one **F32 LoRA GGUF**.
- WeaverTrain exports it from a sealed PEFT tree with llama.cpp's `convert_lora_to_gguf.py` at `e21cdc11a0461d8b0cbd28cc356d993bf6be7282`, keeping F32 tensors.
- A sealed handover manifest goes with each file. It records:
  - the GGUF sha256;
  - the PEFT tree hash;
  - the training run's tree hash;
  - the epoch and the stage (forward, or stage two);
  - the base GGUF sha256 it applies to.
- The agent verifies the file against the manifest before it loads it. It stops if they differ.

The first adapters:
- **Old adapter:** Granite R1 epoch 2, GGUF sha256 `3e668e78aa4ec186d7e3b67a97775d53c819ca60c29ecca452b455078638a212`, PEFT tree `9d94de6cfd724aad49e6320030e19cbbc7f14bc5a414ef62be586a1b092a2998`.
- **New adapters:** the four epochs of the s81 forward run.

**GRADER-INPUTS.** WeaverTrain hands over these frozen inputs, each with its sha256:

| Input | Content | Identity |
|---|---|---|
| Forward held-out | 100 segments, IDs `t001` to `t100` (the 100-segment kit) | input sha256 `b72e736069c4b05936460478f68c9b4fb9c167e3ae4f37d85d8489024a288af8`; source seed 2030 |
| Training sample | 50 sources from the 200 training pairs, seed 2034 | ordered IDs sha256 `e186c3bdbd87bff4a2a2585301e7e8277526226b95282f9d4536e94cdfaa1fd9` |
| Reverse source pool | The 500-segment kit minus every trajectory UUID of the 100-segment kit (the forward held-out set): 400 segments | kit sha256 `1e80e935c0008e0ca44dd9af633f3f0c29678f1799d0cb62d816102ca4ff489c` |
| Forward system prompt | The folded STE prompt | sha256 `0fe2ee35a59f6b1e30734af4d7a72e32bd6dbc0e728abc98e32e2c609dad07ed` |
| Checker bundle | Limits and checks | sha256 `e21370fcd140a4bb5e7a0d2dd415c58d8ecead9333a9e730adb66ab96e7a851c` |
| Approved word list | Checker lexicon | sha256 `c622bc230bc0c29512ef16990f527bf32a5ffaffbe955f73751251a7e5ab4693` |
| Reverse system prompt | New, short. Approved by the operator before use | sha256 recorded at approval |
| Compare prompt | New, short. Approved by the operator before use | sha256 recorded at approval |

Every segment carries:
- its ID, trajectory UUID and kind (narration or final report);
- the masked text with `[[Cn]]` placeholders, and the code map;
- its length bin.

**GRADER-DISJOINT.** No trajectory UUID of the forward held-out set is ever in reverse training.
The agent checks this by UUID before it seals the reverse pairs. Row numbers or segment IDs alone are not enough.

## 2. State

**GRADER-STATE.** State is the platform's SQLite store with a declared schema.
- Each table has typed columns (text, integer, boolean, json) and one key.
- Install state fills the input tables before the first run. A large table travels in parts of at most 61,440 bytes.
- Each table carries a `sha256` of its installed content. The agent checks these against the handover manifest on its first turn.

**GRADER-TABLES.** The agent needs these tables. "In" tables are installed. "Out" tables are written by the loop.

| Table | Key | Columns (type) | Kind |
|---|---|---|---|
| `ste_words` | `word` | `word` text, `part` text, `status` text (approved or forbidden), `note` text | in |
| `prompts` | `name` | `name` text (forward, reverse, compare), `sha256` text, `text` text | in |
| `segments` | `id` | `id` text, `uuid` text, `kind` text, `text` text, `code_map` json, `length_bin` integer, `set` text (heldout, training_sample, reverse_pool) | in |
| `adapters` | `name` | `name` text, `gguf_sha256` text, `peft_tree` text, `run_tree` text, `epoch` integer, `stage` text, `base_sha256` text | in, extended per handover |
| `bars` | `name` | `name` text, `rule` json | in |
| `runs` | `run_id` | `run_id` text, `adapter` text (null for the base), `direction` text, `set` text, `prompt_sha256` text, `decode` json, `started_at` text, `ended_at` text, `status` text | out |
| `outputs` | `output_id` | `output_id` text, `run_id` text, `segment_id` text, `text` text, `tokens` integer, `finish` text, `seconds` text | out |
| `checks` | `output_id` | `output_id` text, `ste_pass` boolean, `ste_defects` json, `placeholders_kept` boolean, `data_kept` boolean, `not_empty` boolean, `not_copy` boolean, `no_wrapper` boolean, `accepted` boolean | out |
| `roundtrip` | `rt_id` | `rt_id` text, `segment_id` text, `forward_output` text, `reverse_output` text, `verdict` text, `reason` text, `drift_kind` text | out |
| `review_items` | `item_id` | `item_id` text (opaque), `direction` text, `english` text, `ste` text, `back` text, `marks` json, `self_grade` json | out |
| `review_key` | `item_id` | `item_id` text, `output_id` text, `arm` text, `epoch` integer | out, sealed |
| `verdicts` | `verdict_id` | `verdict_id` text, `item_id` text, `verdict` text (correct or incorrect), `reason` text, `note` text, `at` text | out, append-only |
| `reverse_pairs` | `pair_id` | `pair_id` text, `segment_id` text, `uuid` text, `ste` text, `english` text, `forward_output_id` text, `split` text | out, sealed |
| `results` | `name` | `name` text, `value` json | out |

**GRADER-QUERIES.** These named read-only queries serve Weaver Web and the report:

| Query | Returns |
|---|---|
| `next_ungraded` | The first review item, in the fixed shuffled order, that has no verdict. |
| `item_after_verdict` | One item's marks and self-grade. It returns nothing until that item has a verdict. |
| `progress` | Graded count and total, per review batch. |
| `arm_counts` | Accepted, Correct and Incorrect counts per arm, through `review_key`. Only after grading closes. |
| `bar_inputs` | The numbers each bar reads. |
| `diagnostic` | Failures grouped by kind, length bin, placeholder count, checker rule and drift kind. |
| `agreement` | A 2×2 table of self-grade against the person's verdict. |

## 3. Model calls

**GRADER-CALL.** Every model call names its adapter, or no adapter for the base. It also names its prompt by sha256, one system message and one user message.
- The user message is the text between `<<<TEXT` and `TEXT>>>` lines, as in training.
- Thinking is off: the reply starts after an empty `<think></think>`, as in training.

**GRADER-DECODE.** Decode greedily, as in the R1 scoring:
- one candidate, no sampling;
- reply budget `min(8192, len(masked_input) // 2 + 256)`, in characters of the masked input;
- the prompt plus the budget must fit in 32,768 tokens, or the call stops before it starts.

Keep the first output only. Never repair it or choose a later one.
An empty output, or an output stopped by the budget, is a failure.

**GRADER-FRESH.** Each call starts from a fresh context:
- No KV cache, prompt cache or slot state carries over from another call.
- The three passes of the round trip never share a context.

**OPEN 1:** how the model server guarantees this: a per-request flag, a fresh slot, or a new server per pass.

**OPEN 2:** the decoding controls the server exposes: greedy decoding, the budget, stop strings, and per-token data to record near-ties.

**OPEN 3:** token counts per call, and a tokenizer check of the 32,768-token limit before the call.

## 4. Checks

**GRADER-CHECK.** For every output, without a model call:
1. **STE.** The checker with the approved word list and the checker bundle. Its limits are 20 words for an instruction and 25 for any other sentence. This applies to forward outputs only.
2. **Placeholders.** Every `[[Cn]]` of the input appears in the output, once each, in the same order.
3. **Data.** Every number, version, path, identifier and quoted literal outside the placeholders appears unchanged.
4. **Not empty,** and not a copy of the input.
5. **No wrapper:** no `<<<TEXT`, `TEXT>>>`, role or think text in the output.

A forward output is **accepted** when all five pass. A reverse output passes when checks 2 to 5 pass.

**What the checks cannot see:** meaning, intent, tone, or a fact restated wrongly in other words. The person judges those.

**OPEN 4:** whether the loop program can carry the STE checker as a Python module, or must reimplement it. A reimplementation must give the same result on a fixed test set that WeaverTrain hands over.

## 5. The loop

**GRADER-LOOP.** The loop is one Python program, run turn by turn.
- Each step reads its inputs from state, writes its results to state, and marks itself done before the next step starts.
- A step that fails stops the loop and records the failure. It does not retry by itself.

| Step | What it does | Model calls |
|---|---|---|
| 1. Install check | Verify table hashes and adapter files against the handover. | none |
| 2. Forward runs | On the held-out set and the training sample: the base ×2 (R0, for the margin), the old adapter ×1, each new epoch ×1. | one per segment per run; adapter as named, forward prompt |
| 3. Checks | GRADER-CHECK on every output. | none |
| 4. Forward pick | Pick one new epoch: the most accepted held-out outputs, with a tie going to the earlier epoch. The rule decides only what is reviewed. | none |
| 5. Forward review | Build the review items, then wait for the person. | none |
| 6. Forward bar | GRADER-BAR-FORWARD. | none |
| 7. Reverse data | Translate the reverse pool with the picked epoch, check, run the round trip, then seal and split the reverse pairs. Hand them to WeaverTrain. | forward: picked adapter. Reverse: the base with the reverse prompt. Compare: the base |
| 8. Stage-two runs and pick | When the stage-two epochs arrive: forward on the forward held-out set, reverse on the reverse held-out set, each epoch, and the base with the reverse prompt ×2. Pick **one** epoch for both directions, because the deliverable is one adapter: the most forward accepted outputs plus reverse outputs that pass the checks, with a tie going to the earlier epoch. | one per segment per run |
| 9. Round trip | GRADER-ROUNDTRIP on the reverse held-out set, for the picked stage-two epoch. | three per segment |
| 10. Final review | Reverse items for the picked epoch and the base, and forward items for the picked epoch, which is the final adapter. Then wait for the person. | none |
| 11. Bars and report | Both bars, the diagnostic, agreement, then the report. | none |

**GRADER-SPLIT.** The reverse pairs split with a fixed seed into 100 held-out and the rest training.
- The split is balanced by length bin.
- The seed, the bins and the resulting ID lists are recorded with the seal.

## 6. The round trip (diagnostic only)

**GRADER-ROUNDTRIP.** Three passes per segment, each in a fresh context (GRADER-FRESH):
1. **Forward:** English to STE, with the forward prompt and the adapter under test. The checker still judges this STE.
2. **Reverse:** that STE to English, with the reverse prompt and the adapter under test. The call sees only the STE. In step 7, before any reverse training, this pass uses the base without an adapter.
3. **Compare:** the base without an adapter, with the compare prompt.
   - The call sees only the original English and the back-translation, never the STE.
   - It returns one verdict: faithful, minor drift, meaning changed or data altered.
   - It returns a one-line reason, and a drift kind: omission, addition, changed fact, changed intent, data altered, or none.

**GRADER-SELFGRADE-USE.** The compare verdict is used:
- as information per epoch;
- as one filter on reverse **training** pairs only: a pair whose round trip says "meaning changed" or "data altered" is left out, and the record names it.

It is never a bar, never replaces the person, and never filters held-out items.

**GRADER-BLINDSPOTS.** The report states these limits:
- The model grades work of its own base model.
- Two errors can cancel: the forward drifts and the reverse drifts back.
- The compare pass does not see the STE, so it cannot see an STE error that was repaired on the way back.

## 7. Human review

**GRADER-REVIEW.** The review is full:
- **Forward, step 5:** every accepted held-out answer of the old adapter and of the picked forward epoch.
- **Final, step 10:**
  - every held-out reverse answer of the picked stage-two epoch and of the base;
  - every accepted forward held-out answer of the picked stage-two epoch.
  The old adapter's verdicts from step 5 are reused for the final forward bar. Its outputs are greedy and do not change.

At R1's rates that is:
- about 126 answers in step 5;
- about 263 answers in step 10 (200 reverse and about 63 forward);
- about 389 answers in all.

The person grades all of them. No sample replaces any of them.

**GRADER-BLIND.**
- Each review item has an opaque ID drawn with a fixed seed. The ID carries no arm, adapter or epoch.
- Items from the arms are mixed in a fixed shuffled order.
- `review_key` holds the map, and Weaver Web never shows it while grading is open.

**GRADER-SHEET.** Weaver Web shows one item per screen.
- **Texts:**
  - Forward: the original English and the STE.
  - Reverse: the original English (the known good), the STE the model saw, and the back-translation, side by side.
- **Type:** large, plain, from local fonts only, with short lines and high contrast.
- **Controls:**
  - two buttons, **Correct** and **Incorrect**;
  - under Incorrect, optional reasons: minor drift, meaning lost, data altered, still STE, STE source lost meaning;
  - one note box per item;
  - Previous and Next, keyboard keys, and a progress line.
- **Hidden until graded:** the deterministic marks and the self-grade appear only after a verdict for that item is saved (`item_after_verdict`).
- **Nothing external:** no outside scripts, fonts or addresses.

**GRADER-VERDICT.** Each click and each note change is written at once to `verdicts`, with a time.
- The latest entry per item counts, and older entries stay.
- Reopening goes to `next_ungraded`.
- Grading closes when every item has a verdict. Only then do `arm_counts` and the report read `review_key`.

**GRADER-SOURCE-FAULT.** A reverse item marked "STE source lost meaning" leaves the reverse score, because the source, not the reverse, lost the meaning.
The report counts these items apart.

**OPEN 5:** whether Weaver Web can hide fields until a verdict is saved, show one item per screen, and write each click at once.

## 8. Bars

**GRADER-BAR-FORWARD** (the operator's bar). The forward direction of the new adapter passes when both hold:
1. **Accepted count:** its accepted held-out count is at least the old adapter's count minus the Q8 decode margin. The margin is the absolute difference between the two base (R0) runs.
2. **No rise in errors:** in the blind review, its count of Incorrect verdicts is no higher than the old adapter's. This count leaves out Incorrect verdicts whose only reason is minor drift, so it counts wrong meaning and data altered, as the operator worded the bar. Minor drift is counted and reported apart.

The operator confirms this reading of his two buttons against his bar's wording.

The bar applies to the picked forward epoch, and again to the final adapter after stage two.

**GRADER-BAR-REVERSE** (proposed; the operator confirms it). The reverse direction passes when all hold:
1. **Checks:** its count of held-out outputs that pass the checks is at least the base's count minus the reverse margin. The reverse margin comes from the base's two reverse runs.
2. **No more errors:** its share of Incorrect verdicts is no higher than the base's.
3. **Optional floor:** at most 10% Incorrect, if the operator keeps it.

**GRADER-INTERVAL.** Every count goes with its 95% interval. At about 63 answers per arm, a 10% Incorrect rate is known to about ±7 points, and a difference between two arms to about ±10 points.
The report says that "no rise" means "no rise these counts can show".

## 9. Report

**GRADER-REPORT.** The report reads only state. It gives:
- each bar, with counts, margin, interval and pass or fail;
- accepted counts per run and epoch, and checker defects by rule;
- the review counts per arm after grading closes, and the source-fault count;
- the round-trip diagnostic grouped as in `diagnostic`;
- agreement between the self-grade and the person, as information;
- the identities of every input, adapter and prompt by sha256, and the engine label.

It contains no ASD-STE100 text.

## 10. Handing back

**GRADER-HANDBACK.** The sealed `reverse_pairs` go to WeaverTrain with a manifest that names:
- the forward run and the adapter that made each pair;
- the checks it passed;
- its round-trip verdict;
- the split, and the seed.

WeaverTrain verifies the manifest before it builds stage-two training data.

**OPEN 6:** how a sealed table leaves the appliance for WeaverTrain.

## 11. Open items

| No. | Question for the platform |
|---|---|
| 1 | How does a model call start in a fresh context (no prompt cache, no shared slot)? |
| 2 | Which decoding controls does the server expose (greedy, budget, stop strings, per-token data)? |
| 3 | Can the loop get token counts and check the 32,768-token limit before a call? |
| 4 | Can the loop program carry the STE checker as a module? |
| 5 | Can Weaver Web hide fields until a verdict is saved, show one item per screen, and save each click at once? |
| 6 | How does a sealed table leave the appliance? |
| 7 | Where do the ASD-STE100-derived tables live so that they never reach a public repository? |
