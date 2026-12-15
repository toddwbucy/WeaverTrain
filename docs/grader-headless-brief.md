# Brief: the headless grader (s96)

**Date:** 2026-12-15. **Parent:** `docs/decisions.md`, entry "the grader is built twice over one program (s96)".
**Spec:** [`docs/grader-agent-Spec.md`](grader-agent-Spec.md), version 0.2.

Clause names, file paths, keys and code spans are technical names.

## Purpose

The grader of the Spec is built twice over the same program.
WeaverTrain builds it now and runs it headless on one A6000.
Later the loop agent runs the same program on the suite's engine, and its results must land within the noise of these.
So the results of this build are the reference that the agent stack is tested against.

The program follows the Spec. Where the Spec names a table, a column, a query or a clause, the program uses that name.
This brief adds only what the Spec leaves to the platform: the model server, the files, and the hand checks without a front end.

## Clauses

**HG-PROGRAM.** One Python program in `scripts/grader/`, run turn by turn.
- One invocation does one turn and exits. The next turn resumes from state.
- It imports nothing from `src/weaver_train` and no third-party package: no torch, peft or transformers.
- It runs with the system `python3 -I`, not the training environment.
- It imports the STE checker, `scripts/ste_check.py`, unchanged, as a module (the Spec's OPEN 4).
  The checker needs the Python standard library and its word lists: the local approved word list and the committed `ste/*.toml` files.
- A test enforces the import set.

**HG-STATE.** State is one SQLite file, with the Spec's tables and columns (GRADER-TABLES) and named queries (GRADER-QUERIES).
- The state file stays on the machine that runs the program. It is never committed.
- `install` fills the input tables from a local handover file and records the sha256 of each table's content in `results`.
  Every later turn checks those hashes first, and stops if one differs.
- `abandon` marks an unfinished run abandoned, with the reason. It is never resumed, picked or reviewed, and the report shows it.
- `handover` appends a later handover's adapter rows (stage two) to an installed state.
  Rows already installed must come back unchanged. The adapters table is sealed again, and the record keeps the hash before and after.
- A segment in two sets keeps one row (GRADER-SAMPLES). Its `set` column holds the set names joined by commas, in the order `heldout`, `training_sample`, `reverse_pool`, `existing`, `conversations`.

**HG-SAMPLES.** `scripts/grader_samples.py` builds the sample file that `install` reads.
It is WeaverTrain's side of the handover, and may use the repository's masking code.
- `heldout` and `training_sample` come from the frozen R1 kits, unchanged: masked text, code map and length bin.
  Their input hashes must equal the Spec's.
- `reverse_pool` and the kit part of `existing` are the 500-segment kit, masked with `ste_convert.mask`.
  On the 100 segments the two kits share, the masked text and the code map must equal the frozen 100-segment kit's.
- The batch part of `existing` draws one segment per batch trajectory with the seed in `config/grader.toml`.
- A row's ID is its ID in the first set that holds it, in the order `heldout`, `training_sample`, `reverse_pool`, `existing`.

**HG-SERVER.** Every model call goes to `llama-server` over HTTP, from llama.cpp at `e21cdc11a0461d8b0cbd28cc356d993bf6be7282`, built with CUDA (the s80 build).
This build is not the SPU's build: CCCL 3.5.0 is outside the SPU's window. Every record says so.
- **One server per arm:** the base alone, or the base with one adapter through `--lora`. A server never holds two adapters.
- One slot, a 32,768-token context, every layer on one GPU, flash attention on, an f16 KV cache.
- **One request per forward pass.** No batching of any kind.
- **Greedy:** temperature 0, the top-k sampler alone with k = 1, and a fixed seed.
- **The prompt cache is a flag, off by default.**
  - Off: the server runs with `--no-cache-prompt`, and each request sends `cache_prompt: false`.
    Every call must prefill its whole prompt: the server's `prompt_n` must equal the prompt's token count, or the turn stops.
    The count uses the completion's tokenizing rule (special tokens added and parsed), so a reused first token cannot pass.
  - On: the slot keeps the longest common prefix of the previous call on the same server, which holds at least the system prompt.
    Adapters still never mix, because each server holds one arm.
  - The run records the flag.
- **The GPU** is chosen by its PCI bus, from `.env`. The program refuses a card that runs a compute process.
  The server log must show the model on that bus.
- **Thinking off:** the rendered prompt must end with an empty think block.
- The program verifies the base GGUF and each adapter GGUF by sha256 before the first use in a run.
  Before each later server start, it checks that the file's size and modification time have not changed.
- **A reply-parse fault is recovered, nothing else (GRADER-REPLY-FAULT).**
  At this build the server runs a chat parse over every final completion reply.
  On malformed UTF-8 in the model's own output, that parse fails at position 0 and the server answers HTTP 500.
  The message carries the whole generated text, with the malformed bytes as U+FFFD.
  - Seen on the forward stage's first run: on t004 the base wrote the first three bytes of an emoji, then the text "89" where the byte 0x89 belonged.
  - The program recovers the text only from an HTTP 500 whose message begins "Failed to parse input at pos 0: ", only on build `b8783-e21cdc11a`, and only when the text holds a U+FFFD.
  - This call's lines in the server log must agree: one prompt count, one generated count and one release line;
    `truncated = 0`; the release's token count equals the prompt plus the generated tokens less one;
    and the generated count below the budget, which with no stop strings means the call ended on the EOS.
  - The recovered text, re-tokenized, must be within one token per U+FFFD of the generated count less the EOS.
    An exact count cannot hold, because U+FFFD tokenizes apart from the bytes the model wrote.
  - Anything else stops the run. The full-prefill check still applies.
  - The call is marked `reply_parse_fault`, and the report counts such calls per run and per arm.
    The checks judge the recovered text as it is: a model that broke an emoji is judged on what it wrote.

**HG-PROMPTS.** The `to_english` and `grade` prompts are plain English, with no ASD-STE100 text.
They are committed in `scripts/grader/prompts/` and pinned by sha256 in `config/grader.toml`.
The `to_ste` prompt is the frozen folded prompt. It is installed from the machine by sha256 and never committed.

**HG-GRADE.** The grade reply is three lines: `VERDICT:`, `DRIFT:` and `REASON:`.
A reply that does not parse is recorded as `unparsed`, with its text. It is never repaired or asked again.

**HG-CHECKS.** The five checks of GRADER-CHECK, without a model:
1. **STE:** `ste_check.check` with limits 20 and 25, plus the R1 guard against copied examples, large growth or loss, and invented markup.
   The guard is carried in the program, and a test proves it gives the same result as `ste_convert.Converter.guard`.
2. **Placeholders:** each `[[Cn]]` of A once, in A's order.
   The STE checker's own placeholder rule ignores order. Both results are recorded.
3. **Data:** every glued literal of A (R1's rule), and every number outside list markers, appears unchanged.
4. **Not empty,** and not a copy of the column's input.
5. **No wrapper:** no `<<<TEXT`, `TEXT>>>`, chat role marker or think tag.

**HG-REVIEW.** The hand checks use plain CSV files, with no front end.
- `review-out` writes the items with their opaque IDs, the texts, and empty `verdict`, `reasons` and `note` columns.
  The agent's grade and the marks are not in the file.
- An opaque ID is keyed by a secret in the machine's `.env` and by the row, so it does not follow the order of the runs. Without the secret, an ID does not name its arm.
- A batch keeps the runs it was made from. A later `review-out` of that batch with other runs is refused.
- The operator fills `verdict` with `correct` or `incorrect`, optional reasons from the Spec's list, and a note.
- `review-in` appends each filled row to `verdicts` with the time. A row whose verdict, reasons and note equal the latest entry adds nothing.
- The agreement number and the 2x2 table come from the `agreement` query.
  The agent's "minor drift" counts as Correct, as in the operator's forward bar (his ruling of 2026-12-15, `agree_minor_drift`).
- The review files hold sample text. They stay on the machine and are never committed.

**HG-RECORD.** Every result carries the engine label `llama-cpp-gguf`, the base GGUF sha256, the server build, the flags and the cache flag.
Results are never pooled with `python-hf` results.
- Each run records the commit and the sha256 of every file the program and the checker read: the program, the prompts, `scripts/ste_check.py`, the four `ste/*.toml` files, the word list, the checker bundle and `config/grader.toml`.
  A pass whose files differ from the run's stops.
- A pick, a bar or a review batch compares only runs that share the decode settings, the cache flag, the server flags, the prompts and the code. It refuses others.

## Order

1. A draft PR with this brief, the program, the prompts and the tests. The Planner reviews it.
2. On the Planner's go, from the merged commit: install, then the forward stage (GRADER-STAGE-FORWARD).
3. The reverse data and stage two follow the Spec.

## Limits

- No ASD-STE100 text, sample text, review file or state file enters the repository.
- No host, address or account appears in a committed file. Paths come from `.env` and a local handover file.
