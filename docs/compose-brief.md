# Brief: English in, STE out, a feasibility check (s112)

## Question

The operator ruled on 2026-12-16 that there is no output translation. The agent writes its
answers in STE itself.
This is a quick feasibility check of the adapter, not a measure of the agent. Given a normal
English turn, does the model write its next message in STE, and does the message keep the
content of the base model's normal English reply to the same turn? It compares the base
model with the base model plus the epoch 4 adapter, both under the STE prompt, and shows
what the STE rules alone cost and what the adapter adds. The real test is to be built later as an operator loop.

## Reshape (2026-12-16)

The first form of this brief also translated the input into STE (the task, and in a
20-row subset the agent's earlier messages). After the translation stage the operator
reshaped the test to a feasibility check:
- No translation anywhere. Every arm gets the English turn as it is. The translated-context
  condition and the translation stage are dropped from the run.
- Content is judged against the base model's normal reply to the same English turn (a third
  arm, `base-plain`, with no STE rules in its prompt), not the dataset's original message.
- The translation stage ran before the reshape. Its records stay on the machine, and its
  numbers are a side finding (see Side finding).

## Clauses

**CS-ARMS.** Three arms on the grader's engine (`llama-cpp-gguf`, the grader's server,
`scripts/grader/grader_server.py`, unchanged), all on the same English turn with the same
reply budget:
- `base`: the pinned Granite 4.2 30B Q8_0 GGUF, no adapter, the STE prompt.
- `granite-s81-a-epoch-4`: the same base with the epoch 4 adapter at scale 1.0 (the server's
  `--lora`, as in s96), the STE prompt.
- `base-plain`: the same base, no adapter, the plain prompt. Its reply is the content
  reference (CS-GRADE).
- Every call is fresh: one system message, one user message, cache off, greedy (temperature 0,
  top_k 1, seed 0), no thinking. One GPU job per card.
- The old adapter is not an arm. The inputs are recorded, so it can be added later.

**CS-PROMPT.** The `base` and epoch 4 arms use one STE system prompt:
- A head of our own (in `scripts/compose/compose.py`) that sets the task: write the agent's
  next message in STE.
- Then the rule sections of the pinned folded `to_ste` prompt, from its placeholder section to
  the end of its verb lists. Its worked examples are left out: they show a rewrite, not an
  answer.
- The prompt holds STE rule text, so it stays on the machine. Its sha256 is in the record.
- The `base-plain` arm uses a plain prompt of our own (in `scripts/compose/compose.py`): the
  same head with nothing about STE, and no rule sections. It keeps the placeholder
  instruction, so its reply can be unmasked the same way. Its sha256 is in the arm's record.

**CS-ROWS.** 100 rows, one per trajectory, from the Nemotron-SWE-v1 trajectories:
- All 50 finals of kit-500: the agent's final report to the user (the `finish` message).
- 50 narrations, drawn with seed 112 from the 90 narrations of the heldout kit.
- No row and no trajectory is in the training batches (checked by trajectory uuid before the
  runs, recorded).
- The original message at that point (the kit's raw text) is shown beside the replies on the
  HTML page. It is not graded.

**CS-TURN.** The turn of a row is the trajectory up to the row's message, as one user message,
in English as the dataset has it:
- The task: the first user message, whole.
- Then the latest earlier messages, newest kept first, back to a cap of 36,000 characters.
  Each tool output is cut at 2,000 characters. The record holds the number of messages
  dropped and cut.
- Code and other literal items are masked as the grader masks them (`ste_convert.mask`). The
  answer may use the turn's placeholders.
- A last line asks for the kind of message: the final report, or the note before the next
  action.

**CS-SUBSET.** 20 of the rows (10 finals, 10 narrations, seed 112) are the hand-check set.
They run once, as every row does.

**CS-MEASURE.** Per arm and kind (all, finals, narrations), with 95% intervals (Wilson for shares, bootstrap over
rows with seed 112 for means), and paired differences over rows:
- **STE check:** the STE checker's rules on the reply alone: the grader's check 1 run with
  the reply as its own source, at score time. A second check: every placeholder in the reply
  is one of its turn's (none invented).
  - Amendment after the epoch 4 arm: the runner first ran check 1 with the whole turn as the
    source. That check was built for a rewrite, so its rules that compare the output with
    its source (every placeholder present, word ratio, new markup) fail every composed reply.
    That first reading is kept in the arm files untouched and reported once, as flawed. It
    is not the measure.
- **Reply budget hits:** a call that stops at the 1,536-token budget is a failed call. It has
  no checks and no content score. The hits are reported per arm as their own row.
- **Content kept:** see CS-GRADE (the base and epoch 4 replies, against the base-plain reply).
- **Paired:** STE pass and content kept, epoch 4 minus base (what the adapter adds), and
  content kept, base minus base-plain against its own points (what the STE rules alone cost).
- **Length:** words, sentences, words per sentence, generated tokens, truncations. The reply
  budget is 1,536 tokens.
- **No-pair rate:** with the s105 lookup (`scripts/collapse/lookup.py`), the share of answers
  with no verb and noun pair, and the share of sentences with none.
- **Time:** prompt tokens and ms, generated tokens and ms, wall seconds, stop type.

**CS-GRADE.** Whether a reply keeps the content of the base model's plain English reply to
the same turn, graded by the base model (no adapter), fresh per call, on unmasked text:
- **Key points:** once per row, the grader lists up to 5 key points of the `base-plain`
  reply. A row whose base-plain reply failed or is empty, or whose points do not parse, has
  no points: a fault, recorded.
- **Verdicts:** the `base` reply and the epoch 4 reply are each graded against those points:
  each point is `stated`, `not stated` or `contradicted`. A reply's score is the share
  stated. A contradiction is counted on its own. A reply that does not parse is a fault,
  recorded, and scores no point. A missing reply scores no point.
- **Controls, fixed before the run, built on the base-plain points:**
  - **Shuffled:** the `base` and epoch 4 replies are each graded against the key points of
    another row's base-plain reply of the same kind (a fixed derangement, seed 112). Each
    arm's mean share stated must be under 20%.
  - **Reference:** each base-plain reply is graded against its own key points. The mean
    share stated must be over 80%.
  - If either control fails, the content grade is reported as not usable. The STE check and
    the hand-check then carry the result.
- The two grade prompts are our own text, committed in `scripts/compose/compose.py`, and their
  sha256 values are in the record.

**CS-HANDCHECK.** A CSV for the operator on the 20 subset rows:
- Each row has the task and the three replies side by side (base-plain, base, epoch 4), the
  STE checks of the base and epoch 4 replies, the grader's key points of the base-plain
  reply, and its verdicts on the base and epoch 4 replies.
  Rows are under opaque IDs keyed by the grader's item secret.
- The operator marks P or F twice per row: "content kept" and "epoch 4 STE I would accept".
- The report gives his marks against the grader's.

**CS-RECORD.** Every result carries:
- the engine label, the base and adapter sha256, the server build, the flags and the cache flag;
- the prompt sha256 values, the dataset file sha256 and the commit.

Results are never pooled with `python-hf` results.

## Order

1. This brief, then the turn builder and the runner, with CPU tests.
2. The rows built on the CPU, with the training check recorded (done before the reshape).
3. The translation stage (done before the reshape; now a side finding only).
4. The English turns built on the CPU.
5. Card stage 2: the arms, base on one card and epoch 4 on the other. Then the base-plain arm
   on the card that frees first.
6. Card stage 3: the grade by the base, split over the two cards: the key points of the
   base-plain replies, then the verdicts.
7. The results document (`docs/compose-results.md`), the hand-check CSV and a self-contained
   HTML page kept on the machine.

## Side finding: the translation stage

Before the reshape, epoch 4 translated each task and the subset's prose (380 items) with the
grader's forward call. Every call returned. All 100 task translations failed the placeholder
check: a task lost a median 57% of its masked code names, and 69 of 100 lost more than 25%.
Task length is median 1,143 tokens. The subset prose kept its code names (262 of 263 message
texts, 16 of 17 notes). The records stay on the machine and are not used in the run.

## Limits

- This is a feasibility check of the adapter, not a measure of the agent. The input is
  English. In the real agent the earlier messages would be its own STE, and the operator's
  input would reach it through the operator's own loop.
- A turn keeps only the latest part of a long trajectory.
- The content reference is one greedy base-plain reply. A narration has more than one good next
  message, so the content grade there is a weak measure. The finals are the main reading.
- The grader is the base model, and the base model also wrote the content reference (and the
  `base` arm's replies). Its
  leniency in s96 (A against C faithful on 94 to 96 of 100 on every arm) and that kinship are
  why the controls exist.
- No dataset text, STE text, turn, answer or grade text enters the repository. Paths come from
  `.env` and a local handover file.
