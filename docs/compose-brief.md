# Brief: the model composes its answer in STE (s112)

## Question

The operator ruled on 2026-12-16 that there is no output translation. The agent writes its
answers in STE itself. The only translation left is English input into STE.
This test measures whether the model, given a turn, writes a good answer directly in STE.
It compares the base model with the base model plus the epoch 4 adapter.

## Clauses

**CS-ARMS.** Two arms on the grader's engine (`llama-cpp-gguf`, the grader's server,
`scripts/grader/grader_server.py`, unchanged):
- `base`: the pinned Granite 4.2 30B Q8_0 GGUF, no adapter.
- `granite-s81-a-epoch-4`: the same base with the epoch 4 adapter at scale 1.0 (the server's
  `--lora`, as in s96).
- Every call is fresh: one system message, one user message, cache off, greedy (temperature 0,
  top_k 1, seed 0), no thinking. One GPU job per card.
- The old adapter is not an arm. The inputs are recorded, so it can be added later.

**CS-PROMPT.** Both arms use one STE system prompt:
- A head of our own (in `scripts/compose/compose.py`) that sets the task: write the agent's
  next message in STE.
- Then the rule sections of the pinned folded `to_ste` prompt, from its placeholder section to
  the end of its verb lists. Its worked examples are left out: they show a rewrite, not an
  answer.
- The prompt holds STE rule text, so it stays on the machine. Its sha256 is in the record.

**CS-ROWS.** 100 rows, one per trajectory, from the Nemotron-SWE-v1 trajectories:
- All 50 finals of kit-500: the agent's final report to the user (the `finish` message).
- 50 narrations, drawn with seed 112 from the 90 narrations of the heldout kit.
- No row and no trajectory is in the training batches (checked by trajectory uuid before the
  runs, recorded).
- The reference of a row is the original message at that point (the kit's raw text).

**CS-TURN.** The turn of a row is the trajectory up to the row's message, as one user message:
- The task: the first user message, whole.
- Then the latest earlier messages, newest kept first, back to a cap of 36,000 characters.
  Each tool output is cut at 2,000 characters. The record holds the number of messages
  dropped and cut.
- Code and other literal items are masked as the grader masks them (`ste_convert.mask`). The
  answer may use the turn's placeholders.
- A last line asks for the kind of message: the final report, or the note before the next
  action.

**CS-TRANSLATE.** The task is the operator's message, so it reaches the arms in STE:
- Epoch 4 translates each row's task through the grader's forward call (the `to_ste` prompt,
  masked, the grader's budget), once.
- The translation, its call record and its STE check are recorded. Both arms get the same
  text. A failed call keeps the English task, and the record says so.
- Amendment after the translation stage: a task whose translation fails the placeholder
  check also keeps its English, recorded per row with the reason. In that stage all 100
  task translations failed the check: a task lost a median 57% of its masked code names,
  and 69 of 100 lost more than 25%. Task length is median 1,143 tokens. The damaged
  translations are kept on the machine as their own finding. The subset prose kept its
  code names (262 of 263 message texts, 16 of 17 notes). The same gate covers it: a
  message text or note whose translation fails the placeholder check keeps its English,
  recorded with the reason.

**CS-SUBSET.** The agent's earlier messages stay in English for all 100 rows (a limit). A
subset of 20 rows (10 finals, 10 narrations, seed 112) runs a second time, both arms, with
the agent's own prose in the kept window (message text and `think` notes) translated by
epoch 4 in the same way. Tool output and code stay as they are. The window is the same in
both conditions. The subset's two conditions are reported side by side. The subset is also
the hand-check set.

**CS-MEASURE.** Per arm and condition, with 95% intervals (Wilson for shares, bootstrap over
rows with seed 112 for means), and the epoch 4 minus base difference, paired over rows:
- **STE check:** the grader's check 1 on the answer.
- **Key points:** see CS-GRADE.
- **Length:** words, sentences, words per sentence, generated tokens, truncations. The reply
  budget is 1,536 tokens.
- **No-pair rate:** with the s105 lookup (`scripts/collapse/lookup.py`), the share of answers
  with no verb and noun pair, and the share of sentences with none.
- **Time:** prompt tokens and ms, generated tokens and ms, wall seconds, stop type.

**CS-GRADE.** Whether the answer answers the turn, graded by the base model (no adapter),
fresh per call, on unmasked text:
- **Key points:** once per row, the grader lists up to 5 key points of the reference.
- **Verdicts:** per answer, each key point is `stated`, `not stated` or `contradicted`. The
  answer's score is the share stated. A contradiction is counted on its own. A reply that does
  not parse is a fault, recorded, and scores no point.
- **Controls, fixed before the run:**
  - **Shuffled:** each arm's answer is graded against the key points of another row of the
    same kind (a fixed derangement, seed 112). The mean share stated must be under 20%.
  - **Reference:** each reference is graded against its own key points. The mean share stated
    must be over 80%.
  - If either control fails, the key-point grade is reported as not usable. The STE check and
    the hand-check then carry the result.
- The two grade prompts are our own text, committed in `scripts/compose/compose.py`, and their
  sha256 values are in the record.

**CS-HANDCHECK.** A CSV for the operator on the 20 subset rows:
- Each row has the STE task, the reference, both arms' answers under opaque IDs keyed by the
  grader's item secret, and the grader's key points and verdicts.
- The operator marks P or F twice per answer: "answers the turn" and "STE I would accept".
- The report gives his marks against the grader's.

**CS-RECORD.** Every result carries:
- the engine label, the base and adapter sha256, the server build, the flags and the cache flag;
- the prompt sha256 values, the dataset file sha256 and the commit.

Results are never pooled with `python-hf` results.

## Order

1. This brief, then the turn builder and the runner, with CPU tests.
2. The rows and turns built on the CPU, with the training check recorded.
3. Card stage 1: the translations by epoch 4, two servers, one per card.
4. Card stage 2: the arms, base on one card and epoch 4 on the other.
5. Card stage 3: the grade by the base, split over the two cards.
6. The results document (`docs/compose-results.md`), the hand-check CSV and a self-contained
   HTML page kept on the machine.

## Limits

- The task reaches the arms in English on every row where its translation failed the
  placeholder check (CS-TRANSLATE). The test then measures an STE reply composed from an
  English task.
- The agent's earlier messages are English in the main condition. In the real agent they would
  be its own STE. The subset measures the effect.
- A turn keeps only the latest part of a long trajectory.
- A narration has more than one good next message, so its key-point score is a weak measure.
  The finals are the main reading.
- The grader is the base model. Its leniency in s96 (A against C faithful on 94 to 96 of 100 on
  every arm) is why the controls exist.
- No dataset text, STE text, turn, answer or grade text enters the repository. Paths come from
  `.env` and a local handover file.
