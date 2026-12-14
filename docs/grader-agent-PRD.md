# PRD: the grader agent for the STE adapter

**Date:** 2026-12-14. **Status:** draft. **Parent:** [`docs/grader-agent-brief.md`](grader-agent-brief.md).
**Spec:** [`docs/grader-agent-Spec.md`](grader-agent-Spec.md).

Clause names, file paths, keys and code spans are technical names.

## 1. Problem

WeaverTrain trains one LoRA adapter on Granite 4.2 30B. The adapter translates technical English into ASD-STE100 Simplified Technical English (STE) and back.
We must know, with evidence, whether each adapter is good enough to use in the loop:
- Does the forward output obey STE?
- Do the meaning, the intent and every datum survive in both directions?
- Is a new adapter at least as good as the adapter it replaces?

Today this evaluation is a set of WeaverTrain scripts and a separate grader session. The operator ruled that it becomes the first loop agent on the platform.
The agent runs the lists through the model, checks each output, gives the person a clear page to grade, and reports.

## 2. Users

- **The operator (Todd)** grades every answer by hand in Weaver Web and reads the report. He reads with dyslexia in mind: large plain type, short lines, one item at a time, no clutter.
- **WeaverTrain** hands over adapters and frozen inputs, and receives the sealed reverse pairs for its second training stage.
- **The loop builder** builds the agent from the Spec.

## 3. Goals

1. **Run every evaluation from installed state,** with the same base model the loop uses: our sealed Q8_0, with the adapter that the request names.
2. **Check every output deterministically.**
   - STE rules: the checker and the approved word list.
   - Placeholders, numbers and identifiers kept.
   - No empty output and no copy of the input.
3. **Show every answer to the person,** in full, for Correct or Incorrect and a note.
   - The model's own grade and the arm stay hidden until the person grades that item.
   - Each click is saved at once, so the review can stop and resume.
4. **Apply the bars the operator picked,** with their margins and intervals, and say pass or fail per direction.
5. **Run the round trip** as a diagnostic:
   - English to STE;
   - STE to English;
   - a compare of the two English texts.
   Each pass is in a fresh context. The round trip shows where the adapter fails, so training can focus there.
6. **Make the reverse pairs** from accepted forward outputs, seal them, and hand them to WeaverTrain.
7. **Keep every record:** inputs by hash, every output, every check, every verdict and every note.

## 4. Non-goals

- Training, merging or exporting adapters. WeaverTrain does that.
- Changing the base model.
- A string-overlap score (BLEU, chrF or similar) as a bar. Translation is judged on intent and meaning, never word for word.
- Using the round-trip self-grade as a bar, or in place of the person.
- Pooling these results with `python-hf` results. The engine label is `llama-cpp-gguf`.

## 5. The two directions

**Forward (English to STE).**
- The input is one technical English text from an agent record, with code masked as `[[Cn]]` placeholders.
- The output must obey STE and keep the meaning and every placeholder.
- The bar compares the new adapter with the old one, Granite R1 epoch 2.

**Reverse (STE to English).**
- The input is an accepted STE translation.
- The output must be fluent technical English with the same intent, meaning and data as the original English.
- The original English is the known good.
- The bar compares the adapter with the untrained base model under the same reverse prompt.

## 6. Flows

**Flow A: forward evaluation.**
1. WeaverTrain hands over four epoch adapters.
2. The agent runs the base model (twice, for the decode margin), the old adapter and the four epochs on the forward held-out set and the training sample.
3. It checks every output, and picks one epoch by a fixed rule.
4. The person grades every accepted answer of the old adapter and of the picked epoch.
5. The agent applies the forward bar and reports.

**Flow B: reverse data.**
1. The picked forward adapter translates the reverse source pool. That is the 500-segment kit minus the 100 forward held-out segments, by trajectory UUID: 400 segments.
2. The agent checks the outputs, runs the round trip, and keeps the pairs that pass.
3. It splits them into reverse training and reverse held-out with a fixed seed, seals them, and hands them to WeaverTrain.

**Flow C: reverse and final evaluation.**
1. WeaverTrain hands over the stage-two epochs.
2. The agent runs both directions on their held-out sets, and the base model on the reverse held-out set.
3. It runs the round trip.
4. The person grades every reverse answer of the picked epoch and of the base, and the forward answers again for the final adapter.
5. The agent applies both bars and reports.

## 7. The review page

The page is one item per screen, in Weaver Web.

**For a forward item:** the original English and the STE.

**For a reverse item:**
- the original English (the known good);
- the STE the model saw;
- the back-translation.

**The texts:** side by side, large plain type, short lines.

**Controls:**
- two buttons, **Correct** and **Incorrect**;
- under Incorrect, optional reasons: minor drift, meaning lost, data altered, still STE, the STE source lost meaning;
- a note box on every item;
- Previous and Next, keyboard keys, and a progress line ("41 of 150").

**What stays hidden:**
- The deterministic marks and the model's self-grade appear only after the person saves a verdict on that item.
- The arm, the adapter and the epoch stay hidden until grading closes.

## 8. What success looks like

- The operator grades a full review in one or more sittings and loses no verdict.
- The report gives each bar with its counts, margin, interval and result, and the operator can trace any number to its items.
- The diagnostic shows which kinds of text, rules and drift fail most.
- WeaverTrain receives sealed reverse pairs it can verify by hash.

## 9. Open items for the platform

These come from the Spec. Each needs an answer from the platform before the loop is built:
1. **Fresh contexts.** Can the model server run a call in a fresh context, with no prompt cache and no shared slot?
2. **Decoding controls.** Greedy decoding, the token limit, stop strings, and per-token data for ties.
3. **Tokens.** Token counts per call, and a tokenizer check for the 32,768-token limit.
4. **The checker.** Can the loop program carry the STE checker as a module, or must it be rewritten?
5. **Hidden fields.** Can Weaver Web hide fields until a verdict is saved, and show one item per screen?
6. **Handing data back.** How do sealed records leave the appliance for WeaverTrain?
7. **Restricted content.** The word list and the forward prompt derive from ASD-STE100. They must install locally and never enter a public repository.
