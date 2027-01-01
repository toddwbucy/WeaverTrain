# Brief: the coding agent's baseline (s121)

**Date:** 2026-12-19. **Parent:** hub goal g20, the first working agent, a coding agent.
The plan was accepted on 2026-12-19, with the scorer "A plus base". The operator added
BigCodeBench-Hard and asked for thinking off and on, on both benchmarks. The weekend notes add the
full BigCodeBench. The addendum's answers (2026-12-19) cover the evaluation environment, our own
executor for BigCodeBench, the complete split and the thinking-on budget.

Clause names, file paths, keys and code spans are technical names.

## Purpose

The base model runs headless on a Python benchmark scored by its own tests. Its score is the
baseline the coding agent is measured against later. In s122 the agent runs the same benchmark
through the gate on our engine, once with a docs lookup on a failed run and once without.
Nothing is trained here.

## Clauses

**CB-BENCH.** HumanEval+ (EvalPlus): 164 Python function problems. Each problem is a signature
with a docstring, and each has its own test program.
- **Source:** the Hugging Face dataset `evalplus/humanevalplus` at revision
  `d32357cf319e50e9c8d8dab5ea876c72b0fd321b` (`config/benchmarks.toml`,
  `manifests/sources/humanevalplus.json`). Every file is checked against HF's own digest.
- **Snapshot:** `humanevalplus-2026-12-19` (`config/snapshots.toml`,
  `manifests/snapshots/humanevalplus-2026-12-19.json`). It is frozen from the parquet, which is
  the split the dataset card configures, uploaded 2024-05-01. The repository also holds an older
  `test.jsonl` (2024-01-22). In that file, 163 of the 164 test programs differ.
- **One benchmark is one entry** under `[benchmarks.<name>]` in `config/codebench.toml`. It names
  the snapshot, the prompt, entry-point and test fields, and the call that runs the test. A
  second benchmark of the same shape is a new entry, not new code.

**CB-BCB.** BigCodeBench v0.1.4: Hard (148 tasks) and the full set (1140), each task with its
own `unittest` suite.
- **Sources:** HF `bigcode/bigcodebench-hard` at `298d2cc7b96612e15e47313c3603ee124cee0c1f` and
  `bigcode/bigcodebench` at `b74c0d0bf70d2c0bc459be537895cca163007f1a`, the v0.1.4 split only.
- **Snapshots:** `bigcodebench-hard-2026-12-19` and `bigcodebench-2026-12-19`.
- **The prompt:** the "complete" split's `complete_prompt` (signature and docstring, the same shape
  as HumanEval+), under the same instruction. BigCodeBench's own chat codegen uses that
  instruction too.
- **The call:** load `TestCases`, run the suite, and pass only if every test passes, as the
  official `unsafe_execute` does. The failing tests' names and last lines go to the record.
- **Limits and variables:** the official ones, which are each benchmark's own `[sandbox]` and
  `env`:
  - 240 s of wall clock and CPU per task (`TIMEOUT_LIMIT`), 30 GiB of address space, 10 MiB of
    stack;
  - `TZ=UTC`, `TF_CPP_MIN_LOG_LEVEL=3`, `TF_ENABLE_ONEDNN_OPTS=0`, and `MPLBACKEND=Agg` for a
    headless matplotlib;
  - 1024 processes, because threads count, and tensorflow's pools pass 64. The official harness
    sets no cap.
- **Not official:** as for HumanEval+, this is our own executor. The numbers are compared only with
  our own later runs.

**CB-BCB-ENV.** BigCodeBench's programs run under their own evaluation environment, never the
training venv.
- **The project:** `envs/codebench-bcb/` (pyproject plus `uv.lock`, CPython 3.10.22, as the
  official image).
- **The pins:** the official `Requirements/requirements-eval.txt` at bigcode-project/bigcodebench
  `09dd993f`, with repeated lines dropped. The lock covers Linux x86_64 only.
- **One difference from the pins:** `setuptools==79.0.1`. The official image's base,
  python:3.10-slim (docker-library/python `7cc547b3`), ships that version, and uv venvs leave
  setuptools out. Without it, the lock pulled in 84.2.1 as a dependency, and that version has no
  `pkg_resources`, which BigCodeBench/227 needs. That base image's Python is 3.10.22, the same as
  ours.
- **The install:** `uv sync --frozen --no-install-project` into
  `$WEAVER_TRAIN_CODEBENCH_BCB_ENV`, with the interpreter at `$WEAVER_TRAIN_CODEBENCH_BCB_PYTHON`.
  169 packages, 2.8 GB with the interpreter.
- **The record:** `scripts/codebench/bcb_env.py fingerprint` makes both trees read-only and hashes
  every file and link. `manifests/environments/codebench-bcb.json` holds the tree hash, the counts
  and the project files' hashes. The full listing lies read-only beside the environment.
- **Every use:** `validate`, `sandbox-check` and `score` run `bcb_env.py verify` (a full sha256)
  before any program runs.
- **No network at run time.** A task whose canonical solution needs the network, or data the
  environment lacks, fails validation and is excluded with its reason (CB-EXCLUDE).

**CB-CONTAMINATION.** HumanEval was published in 2021 and HumanEval+ in 2023. Both predate the
model's training, so the absolute score is not evidence of capability. Only the
agent-minus-baseline difference is read, as for the Rust snapshot (`docs/decisions.md`,
2026-10-31). Both runs share the same contamination.

**CB-BASE-TESTS.** The base number comes from the original HumanEval tests:
- **Source:** HF `openai/openai_humaneval` at revision `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`.
- **Snapshot:** `openai-humaneval-2026-12-19`, joined to HumanEval+ by task_id. Every entry point
  must match.
- **How it runs:** the same program body, with the base test and `check(<entry point>)` in place of
  the HumanEval+ test.
- **Prompt:** both scores use the HumanEval+ prompt. It differs from the original only in
  HumanEval/115, EvalPlus's docstring fix.

**CB-EXCLUDE.** A task that no solution can pass in this source is not scored.
- **HumanEval/32** is excluded. Its test calls `_poly(*candidate(*inp), inp)`, which unpacks the
  float that `find_zero` returns, so every solution raises `TypeError`. This holds in both files
  at the pinned revision.
- **BigCodeBench:** 25 of the full set's 1140 tasks are excluded, 6 of them in Hard's 148. Each has
  its reason in the config:
  - 8 need the network: 1005, 101, 1012, 1038, 1040, 176, 314, 590.
  - 17 need nltk data that the environment lacks, and nltk downloads it at run time: 177, 290,
    332, 334, 376, 383, 633, 635, 655, 658, 726, 734, 806, 808, 849, 940, 1109.
  - Hard keeps 142 tasks, and the full set keeps 1115.
- Both HumanEval+ scores, HumanEval+ and base, are out of 163 tasks. The exclusion and its reason are in the
  config and in the record. Its base test is sound, but the task is not generated.

**CB-BASE.** Granite 4.2 30B at Q8_0: our sealed GGUF, with no adapter.
- sha256 `bd4d72b3377da4ab95b192575e4cd01d2babeb7042a1ebfa1e0e4d5345f5f888`, derived tree
  `4022bccb…`, IBM revision `9e668ce1…`.
- The next agent's model is this model at this quantization, so the baseline measures what the
  agent starts from.
- `generate` hashes the full file against the config and the derived manifest before any server
  starts.

**CB-ENGINE.** The engine is our pinned llama.cpp: `llama-server` from the s80 CUDA build,
`b8783-e21cdc11a`.
- It carries the grader's caveat: CCCL 3.5.0, our build, not the SPU's.
- The engine label is `llama-cpp-gguf`. It is never pooled with `python-hf`.

**CB-SERVER.** The server is the grader's (`scripts/grader/grader_server.py`), unchanged.
- **Per card:** one server, one slot, every layer on the card, the prompt cache off.
- **Guards:** the idle-card guard runs before each start, and the log must show the build and
  the card.
- **Cards:** they come from `WEAVER_TRAIN_CODEBENCH_GPU_BUSES`. Task *i* goes to card *i mod n*.
  If one card fails, the others stop at their next task, and the pass is not written.

**CB-CALL.** One user message and one greedy completion per problem.
- **Render:** the server's own chat template renders the message, with the thinking pick
  (CB-THINK). The render's end is checked against that pick.
- **Prompt cache:** off. The server's `prompt_n` must equal the prompt's token count.
- **Reply-parse fault:** the grader's recovery (GRADER-REPLY-FAULT) applies, on this build only.

**CB-PROMPT.** The prompt is EvalPlus's instruction for chat models (evalplus 0.3.1):
"Please provide a self-contained Python script that solves the following problem in a markdown
code block:", then the stripped task prompt in a plain fence.
- As in EvalPlus, there is no system message.
- EvalPlus also prefills the assistant's turn. We do not, because the agent gets no prefilled
  reply.

**CB-DECODE.** Greedy (temperature 0, top-k 1, seed 0), 1 sample per problem, pass@1.
- **Thinking off:** 1024 new tokens for HumanEval+, context 8192. BigCodeBench, Hard and full,
  takes 1280 (`budget` in its config entry), which is its own generator's default at the pinned
  commit (`bigcodebench/generate.py`, `max_new_tokens = 1280`). Todd's pick, 2026-12-20. A first
  Hard run at 1024 cut about 18 % of its replies; it is kept in the store and marked superseded.
- **Thinking on:** 32768 new tokens, context 40960 (proposed, so that no answer is cut short; one
  card holds 73728).
- A reply that reaches its budget is marked, and still scored.

**CB-THINK.** Each benchmark is measured with thinking off and with thinking on.
- **The pick:** `generate --thinking off|on`. It is fixed in the run's `RUN.json` at its first
  pass, so the determinism pass cannot differ. The config's `enable_thinking` stays false as the
  default.
- **The render:** with thinking on, the template opens the think block (the render ends
  `<think>\n`).
- **The answer:** as in IBM's `granite_thinking_parser` (DeepSeek-R1's rule), the reasoning ends at
  the first `</think>`, and the answer is the rest with its leading newlines dropped. A reply with
  no closing tag is a `no_reply`.
- **Cut replies:** each pass reports how many replies were cut at the budget.

**CB-EXTRACT.** The code is taken from the reply by a fixed rule, in this order:
1. the first fenced block that defines the entry point;
2. else the first python-tagged block;
3. else the first fenced block;
4. else an unclosed fence at the end of the reply;
5. else the whole reply.

The rule used is recorded per task, and every raw reply is kept.

**CB-ASSEMBLE.** How the program is put together:
- If the code defines the entry point, the program is the prompt's preamble (its text before the
  entry point's `def`: imports and given helpers), then the code. `from __future__ import` lines at
  the start of the code stay first, before the preamble: Python takes them nowhere else.
- If it does not, the code completes the prompt.
- Either way, the test follows. That makes `solution.py`.
- A separate runner, `program.py`, executes `solution.py` as a module named `__cb_solution__`,
  never as `__main__`, so a reply's own `if __name__ == "__main__":` block does not run. This is
  the effect EvalPlus's sanitizer has. Then it runs the call, `check(<entry point>)`, in that
  module.
- **The verdict:** any exception from either step is caught, and the runner prints a sentinel
  line. The sentinel carries a nonce drawn after generation. The nonce stands in no file, argument
  or variable that the program can read: the runner gets it on stdin before the reply's code runs.
- **One limit stays.** The reply's code and the test run in the runner's process. Code that
  searches that process's memory can find the nonce and print a pass.

**CB-SCORE.** **This is our own executor, not the official EvalPlus one.** Its numbers are compared
only with our own later runs on the same snapshot, never with published EvalPlus scores.

Each program runs once in the sandbox on the HumanEval+ test, and once more on the base test.
- **Statuses:** `pass`, `fail` (an `AssertionError` from the test), `error:<type>`, `timeout`,
  `killed:<signal>`, `exit:<code>` (no sentinel), and `no_reply`.
- **The HumanEval+ test:** the dataset's own test program. It holds the original HumanEval inputs
  and the EvalPlus inputs, with the expected outputs and EvalPlus's float tolerance written in. It
  gives the HumanEval+ result.
- **The base test:** the original HumanEval test (CB-BASE-TESTS). It gives the base result.
- **Time:** each program has a wall-clock limit of 60 s (CB-SANDBOX). EvalPlus's own per-input
  limits, scaled from the canonical solution's time, are not applied, so a slow but correct
  solution passes here.

**CB-SANDBOX.** The generated code runs only in the sandbox (`scripts/codebench/sandbox.py`,
`scripts/codebench/sandbox_init.py`). It uses `unshare` with a user, network, mount, PID, IPC and
host-name namespace.
- **No network.** The program has only a loopback interface, and it is down.
- **File system:** the program sees only its own folder and what it needs to run. The sandbox builds
  a new root for each program from a list of what is let in, and changes into it:
  - one throwaway folder per problem, the only place the program can write. It is deleted afterwards;
  - the interpreter's folders (its prefix and its base prefix, with the links that lead to them) and
    the system's programs and libraries under `/usr`, all read-only;
  - an `/etc` with the loader's files, the time zone, and a `passwd`, `group`, `nsswitch.conf` and
    `hosts` that the sandbox writes; its own `/proc`; a `/dev` with `null`, `zero`, `full`, `random`
    and `urandom`;
  - a private `/tmp` (256 MiB) and `/dev/shm` (64 MiB): fresh, empty tmpfs mounts that go with the
    sandbox. Some BigCodeBench tasks write to `/tmp`, and multiprocessing needs `/dev/shm`. A work
    folder under `/tmp` is refused.
  - Nothing else of the machine's file system is in the new root.
  - The sandbox refuses to run if the mounts are not exactly the expected ones, if any mount but the
    folder, `/tmp`, `/dev/shm` and the device files is writable, if the root holds a name that is not
    expected, or if a write probe outside the folder works.
  - The sandbox's first process says how a run ended, on a file that the program never holds: a
    refusal, the program's exit status, or the signal that ended it. A refusal stops the scoring, and
    so does a sandbox that says nothing. A program that ends with status 9 by itself gets `exit:9`,
    and one that ends itself with status 130 gets `exit:130`, not `killed:SIGINT`.
  - The program owns its folder, so what stands in it after the run is the program's choice. The
    scorer reads stdout and stderr from the files that it opened itself before the program started,
    and does not open their names again. Any other file that a program leaves is opened with no link
    followed and no waiting, and only if it is a plain file. The folder is removed with no link
    followed, also when the program has taken the rights off a folder in it.
- **Limits** (`prlimit`):
  - 4 GiB of address space;
  - 60 s of CPU (soft; the hard limit is 65 s);
  - 64 processes, 64 MiB per file, 256 open files, no core dumps;
  - 60 s of wall clock per problem, after which the whole process group is killed.
- **Environment:** empty but PATH, HOME (the folder), TMPDIR (the private `/tmp`, as the official
  harness's temporary folders lie in `/tmp`), LANG, `PYTHONHASHSEED=0`
  and one BLAS thread. No GPU is visible, and stdin is empty.
- **Interpreter:** the repository's own Python, with `-s -B`. Its Python and numpy versions are
  recorded. It does not run with `-I`, which would make it ignore `PYTHONHASHSEED`. The runner takes
  its own folder off the import path, as `-I` did.
- **Per benchmark:** a benchmark may name its own limits (`[benchmarks.<name>.sandbox]`), its own
  variables (`env`) and its own interpreter (`python_env`, an evaluation environment). The
  repository's venv is the default.
- **Capabilities:** the program runs with every capability dropped for good, through `setpriv`:
  an empty bounding set, no inheritable or ambient capabilities, `no_new_privs`, and locked
  `noroot` securebits.
  - Namespace root with its capabilities could remount the read-only mounts writable. Found
    2026-12-19 by our own probe, before any model code ran.
  - A nested user namespace does not get round this. `unshare -U -m -r` is refused, because it
    cannot write the uid map. After the raw `unshare(2)`, the remount gets EPERM, because the
    kernel locks the flags of mounts inherited from the outer namespace.
- **Self-test:** `sandbox-check` runs probes for network, writes, memory, CPU, wall clock,
  processes, GPU visibility, what is let in, the private `/tmp` and `/dev/shm`, multiprocessing,
  capabilities, remounts, a nested namespace and the main-block rule, with the benchmark's own
  limits and interpreter. The memory and process probes go past the run's own limits. `score` runs it first and stops on any miss.

**CB-VALIDATE.** Before any generation, the canonical solutions run through the same sandbox.
Every one must pass except the excluded tasks, and each excluded task must still fail. Every scored
task's canonical solution must also pass its base test.
`generate` refuses a run without a good validation and a sandbox check.

**CB-RUN.** Two passes. The second pass checks that greedy decoding gives byte-identical
replies.
- **The time a pass takes:** with thinking off, about 40 minutes for HumanEval+ on the two A6000s
  (measured: a mean of about 530 new tokens, 25 s per task per card), plus a few minutes to score.

**CB-CARDS.** From configuration 2's repeat pass on, every repeat pass runs with the card split
turned. Pass k takes the card list turned by k-1, so with two cards each problem runs on the other
card from its first pass. This was Todd's request (2026-12-19). The determinism check then shows
that the two A6000s give the same replies, not only that one card repeats itself.
- **What each pass records:** each card's bus, nvidia-smi index, serial and UUID. The UUID names
  the physical card. The committed record keeps the bus, the index and the UUID, and the serial
  stays in the run store.
- **What each reply records:** its card, and from 2026-12-19 its generated token ids.
- **The report:** it says how many problems ran on another card, and lists every reply that
  differs, with its first differing token, or its first differing character for a pass from
  before token capture.
- **A reply that differs between the cards is a finding, not a fault.** The run goes on.
- **Configuration 1** ran both passes on the same cards. Its record says so and it is not rerun.

**CB-SUBSET.** A repeat pass may cover only the problems that are also in another benchmark's
snapshot (`generate --subset BENCH`). Configuration 6, full BigCodeBench with thinking on, repeats
only the Hard problems, as Todd picked (2026-12-19). That is 142 problems: the 148 Hard tasks less
the 6 excluded, with prompts identical in both snapshots. The determinism check, the scores and
the record cover the problems both passes ran.

**CB-RECORD.** What is kept, and where.
- **Run store:** `$WEAVER_TRAIN_CODEBENCH_STORE/<run>/`, not in git. It holds:
  - `RUN.json`: validation, sandbox probes and program versions;
  - per pass: the replies with timings, the scores, `pass.json` (base hash, server facts, code
    identity) and each card's server log.
- **Committed:**
  - `manifests/measurements/<name>.json`, written by `report --record`. It holds no paths: the
    engine, build, base hash, snapshot tree, decode settings, code identity, sandbox limits and
    probes, pass@1, statuses, timing, the determinism check and each task's status. A pass gets a
    summary only when it holds one score for each reply and no task twice; a scoring that was cut
    short gets none.
  - a results document, `docs/codebench-results.md`.

## Commands

    set -a; . ./.env; set +a
    python scripts/codebench/codebench.py sandbox-check RUN
    python scripts/codebench/codebench.py validate RUN
    python scripts/codebench/codebench.py generate RUN --pass 1 --thinking off   # GPU
    python scripts/codebench/codebench.py score RUN --pass 1
    python scripts/codebench/codebench.py report RUN --record NAME

The CPU tests are in `tests/test_codebench.py`. They use a stub server; the sandbox tests run
the real sandbox.
