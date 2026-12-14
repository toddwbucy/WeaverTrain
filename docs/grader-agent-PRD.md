# PRD: the grader, the STE adapter's report card

**Date:** 2026-12-14. **Status:** draft. **Parent:** [`docs/grader-agent-brief.md`](grader-agent-brief.md).
**Spec:** [`docs/grader-agent-Spec.md`](grader-agent-Spec.md).

Clause names, file paths, keys and code spans are technical names.

## 1. The design it fits

The operator approved the agent design on 2026-12-14: an agent is a model, one fixed loop, and a database the operator manages.
- The agent works inside in ASD-STE100 Simplified Technical English (STE).
- The STE LoRA adapter, trained by WeaverTrain on Granite 4.2 30B, translates plain English in and translates the answer back out.
- Classification is a plain lookup on STE text: approved verbs plus domain words.

## 2. Problem

The whole agent depends on one adapter that translates both ways without losing meaning. We must know, with evidence:
- Does the STE obey the rules?
- Do the intent, the meaning and every datum survive the trip into STE and back?
- Is a new adapter at least as good as the one it replaces?
- Where does STE fail to say what plain English says?

## 3. What the grader is

The grader is the first job the agent runs on itself. It is not new machinery: it is the fixed loop over the rows of one table in agent state.

**The table,** in the operator's words:
- "Column A is the source sentence in plain English."
- "Column B is A translated into STE100."
- "Column C is B translated back into plain English."
- "Column D is C translated into STE again."
- "Column E continues the bounce if we want more hops."

**How it runs:**
- Each column is built in its own pass, and the model context is cleared between passes.
- Then the context is cleared once more, and the agent grades every row.

**The grades:**
- **A against C is the anchor:** did the meaning survive, judged in plain English?
- **B against D** compares two STE strings mechanically. No model judges meaning.
- **D to E and on:** does the STE settle, or drift?
- **Gap rows:** a row that settles fast but misses A lost its meaning in the first hop, because STE could not say it. These rows map the gaps in the vocabulary.
- A consistent error can make B and D match while the meaning is gone, so A against C stays the anchor.

## 4. Users

- **The operator (Todd)** manages the database, supplies samples, grades by hand in Weaver Web, and reads the report. He reads with dyslexia in mind: large plain type, short lines, one item at a time, no clutter.
- **WeaverTrain** hands over adapters and frozen inputs, and receives sealed reverse pairs for its second training stage.
- **The loop builder** builds the passes, grades and pages from the Spec.

## 5. Goals

1. **Bounce every sample row** A -> B -> C -> D (and on, if asked), one pass per column, with a cleared context each time. Use the sealed Q8_0 base and the adapter under test.
2. **Check every column without a model:**
   - STE rules on B and D;
   - placeholders, numbers and identifiers kept;
   - no empty output, no copy, no wrapper text.
3. **Grade every row:**
   - A against C, by the model, on meaning and intent;
   - B against D, mechanically;
   - settle or drift;
   - gap rows.
4. **Have a person check the grades** on a sample of about 50 rows, and report the agreement as its own number.
5. **Keep the operator's full hand review** beside the agreement sample:
   - Correct or Incorrect and a note per answer;
   - the agent's grade hidden until he grades;
   - saved as he goes.
6. **Apply the bars the operator picked,** with margins and intervals.
7. **Make the reverse pairs** for the second training stage, seal them, and hand them back.
8. **Feed two live uses from the same pairs:**
   - the risky-words table, a tripwire on raw input. Candidate rows also come from the operator's own typed messages in his session logs, mined under him. A person confirms each row before it enters.
   - the B-against-D comparison on every turn's outbound text.

## 6. Non-goals

- Training, merging or exporting adapters.
- A classifier model.
- A string-overlap score (BLEU, chrF or similar) as a bar. Translation is judged on intent and meaning, never word for word.
- B against D, settle, or the agent's own grade as a bar, or in place of the person.
- Pooling with `python-hf` results.

## 7. Samples

| Set | Rows | Purpose |
|---|---|---|
| Forward held-out | 100 | The frozen set the bars read. |
| Training sample | 50 | Fit, not quality. |
| Reverse pool | 400 | The 500-segment kit minus the 100 forward held-out segments, by trajectory UUID. Source of the reverse pairs. |
| Existing samples | 900 | The two batch-200 source sets (one segment per trajectory, fixed seed) and the 500-segment kit, named by their pinned digests. |
| Conversations | the operator's choice | A harder set from the operator's own Claude Code conversations. His typed messages test the messy way in. The model's replies test the clean internal text. |

The operator supplies the conversations set. It never enters a repository or a report.

## 8. Flows

**Flow A: forward.**
1. WeaverTrain hands over the four forward epochs.
2. The grader bounces the held-out set and the training sample for:
   - the base, twice, for the decode margin;
   - the old adapter (Granite R1 epoch 2);
   - each new epoch.
3. It picks one epoch by a fixed rule.
4. The operator reviews every accepted B of the old adapter and the picked epoch.
5. The forward bar is applied.

**Flow B: reverse pairs.**
1. The picked epoch bounces the reverse pool.
2. A row whose B is accepted, whose C passes the data checks, and whose A against C is faithful or minor drift becomes a pair: B as source, A as the known good.
3. The pairs are split, sealed and handed back.

**Flow C: stage two.**
1. WeaverTrain hands over the stage-two epochs.
2. The grader runs both directions and the base, and picks one epoch for both directions.
3. The operator reviews the reverse answers and the forward answers again.
4. Both bars are applied.

**Flow D: agreement.** For any run, a fixed-seed sample of about 50 rows goes to the person:
- A and C, Correct or Incorrect, and a note;
- the agent's grade is shown only after he grades.

## 9. The review page

The review page is in Weaver Web, one item per screen.
- **Texts:**
  - Forward: A and B.
  - Reverse: the known good English, the STE, and C.
  - Agreement: A and C.
- **Type:** large plain type, short lines, side by side.
- **Controls:**
  - **Correct** and **Incorrect**, with optional reasons under Incorrect: minor drift, meaning lost, data altered, still STE, STE source lost meaning;
  - a note box on every item;
  - Previous and Next, keyboard keys, and a progress line.
- **Hidden:**
  - The deterministic marks and the agent's grade appear only after the verdict is saved.
  - The arm and the epoch stay hidden until grading closes.
- **Saving:** each click is saved at once.

## 10. What success looks like

- The operator grades a full review in one or more sittings and loses no verdict.
- The report gives each bar with counts, margin, interval and result.
- It gives the agreement number, and the gap rows that show where STE cannot say what plain English says.
- WeaverTrain receives sealed reverse pairs it can verify by hash.
- The risky-words table and the live B-against-D check use the same code as the grader.

## 11. What the platform must provide that does not exist yet

1. Clearing the model context between passes on one agent: a fresh context per call, with no prompt cache and no shared slot.
2. A fixed loop that writes one column per pass, over all rows, before the next pass.
3. Decoding controls and token counts.
4. The STE checker inside the loop.
5. Weaver Web fields hidden until a verdict is saved, one item per screen, each click saved at once.
6. A way for a sealed table to leave the appliance.

The operator answered his four questions on 2026-12-14. The Spec writes them in: the existing sample set, both bars, and the risky-word alignment with a person confirming each row.

The Spec lists the platform items as OPEN items.
