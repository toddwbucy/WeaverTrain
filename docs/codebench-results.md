# The coding agent's baseline: results (s121)

The brief is `docs/codebench-brief.md`. This document gives the pass@1 of the base model on
each of the six configurations, the checks behind the numbers, and what s122 needs in order to
compare the agent with them. The committed records are in `manifests/measurements/`, one per
configuration (listed at the end).

## Result

**Correction, 2027-01-01.** BigCodeBench/176 is no longer scored: it looks up the names of live
internet addresses, and a run has no network. Without it the full set has 1115 tasks.
Configuration 5 is then 569 of 1115, 51.0% (48.1 to 54.0), and configuration 6 is 664 of 1115,
59.6% (56.6 to 62.4). Every number below stands as it was reported, with 1116 tasks. On the
same day all stored replies were scored a second time. Each of the six configurations gave the
same count; one task of configuration 5 was stopped beside a task that ran out of memory, and
passes when it runs alone. That scoring also showed a limit of scoring a reply once: a reply
that draws random numbers of its own can pass in one scoring and fail in the next. Among the
20,679 replies of the 67 passes that were scored again, 5 changed between the two scorings for
that reason. None of them is in these six configurations.

| # | benchmark | thinking | new-token cap | pass@1 (95% interval) | cut at the cap |
|---|---|---|---|---|---|
| 1 | HumanEval+ | off | 1024 | 143 / 163, 87.7% (81.8 to 91.9) | 5 |
| | base tests | | | 149 / 163, 91.4% (86.1 to 94.8) | |
| 2 | HumanEval+ | on | 32768 | 154 / 163, 94.5% (89.8 to 97.1) | 0 |
| | base tests | | | 161 / 163, 98.8% (95.6 to 99.7) | |
| 3 | BigCodeBench-Hard | off | 1280 | 42 / 142, 29.6% (22.7 to 37.5) | 18 |
| 4 | BigCodeBench-Hard | on | 32768 | 48 / 142, 33.8% (26.5 to 41.9) | 0 |
| 5 | BigCodeBench, full | off | 1280 | 570 / 1116, 51.1% (48.1 to 54.0) | 54 |
| 6 | BigCodeBench, full | on | 32768 | 664 / 1116, 59.5% (56.6 to 62.3) | 1 |

- **The intervals** are Wilson score intervals over the tasks.
- **Every repeat pass gave the same replies** as its first pass, so it gave the same score.
  Configuration 6's repeat covers the 142 Hard tasks only (CB-SUBSET), and scores 48.
- **Thinking on helps on every benchmark.** The paired change per task, against thinking off on
  the same tasks, is:

  | benchmark | gained | lost | net | exact sign test on the changed tasks |
  |---|---|---|---|---|
  | HumanEval+ | 14 | 3 | +11 | p = 0.013 |
  | BigCodeBench-Hard | 17 | 11 | +6 | p = 0.34 |
  | BigCodeBench, full | 177 | 83 | +94 | p = 5.5e-9 |

  - On the Hard set alone, a gain of this size is not shown to differ from chance.
- **The cost of thinking is time.**

  | | median new tokens per reply, off | on | generate time of one pass on two cards, off | on |
  |---|---|---|---|---|
  | HumanEval+ | 495 | 3021 | 0.6 h | 4.1 h |
  | BigCodeBench-Hard | 798 | 7368 | 0.8 h | 7.2 h |
  | BigCodeBench, full | 618 | 5626 | 5.0 h | 46.0 h |

  - Decoding runs at 20.5 to 21.2 tokens per second per card (the records give each pass), one request at a time.
- **Cut replies.**
  - With thinking off, the cut replies are long solutions that do not fit, not loops. Of the 54
    cut in configuration 5, 6 still pass.
  - With thinking on, one reply is cut: BigCodeBench/340, in configuration 6. Its reasoning used
    all 32,768 tokens without closing, so it has no answer and scores no_reply.

## Checks

- **Cards.** Each repeat pass ran with the two cards swapped (Todd, 2026-12-19), from
  configuration 2's pass 2 on. Every swapped pass gave the same replies on both cards, token for
  token:
  - configuration 2: 163 of 163
  - configurations 3 and 4: 142 of 142
  - configuration 5: 1116 of 1116
  - configuration 6: 142 of 142
  Configuration 1's two passes used the same card order, and also agree on all 163.
- **Across runs.** The 142 Hard tasks inside the full set gave the same replies as the Hard-only
  runs, from separate server starts, token for token:
  - configuration 5 against configuration 3: 142 of 142, 42 pass in both
  - configuration 6 against configuration 4: 142 of 142, 48 pass in both
- **Prompts.** Every prompt the server rendered (2,842, one per configuration and task) is
  reproduced byte for byte by the GGUF's own chat template, rendered with Jinja2 (trim_blocks
  and lstrip_blocks on). Each matches the prompt hash its reply line stores.
- **The sandbox.** Before every score, 16 probes pass. They cover network, writes outside the
  work folder, capabilities, remount, nested namespaces, private /tmp and /dev/shm,
  multiprocessing, memory, CPU, wall time and processes. No reply left its sandbox folder, and
  no run had a crash or a card error.
- **Validation.** Before generating, every canonical solution was run in the sandbox. All pass
  except the excluded tasks, and each excluded task still fails for its recorded reason.

## What s122 must hold the same

- **The engine.**
  - llama-server b8783-e21cdc11a, our CUDA build (CB-SERVER), engine label `llama-cpp-gguf`,
    never pooled with `python-hf`.
  - One server per card: `-np 1`, `-fa on`, prompt cache off, seed 0.
  - Context 8192 with thinking off and 40960 with thinking on.
- **The model:** the sealed Granite 4.2 30B Q8_0 (`manifests/derived/granite-4.2-30b-q8_0.json`),
  with no adapter.
- **Decoding:** greedy (temperature 0, top_k 1), with no stop strings.
  - The cap with thinking off is 1024 new tokens for HumanEval+ and 1280 for BigCodeBench.
  - The cap with thinking on is 32768.
- **The prompt:** one user message (CB-PROMPT) rendered by the model's own template, with
  `enable_thinking` set. There is no system message and no prefill.
- **The tasks:** the frozen snapshots of 2026-12-19, and the exclusion list in
  `config/codebench.toml`.
  - HumanEval+: 1 task excluded, HumanEval/32.
  - BigCodeBench-Hard: 6 excluded.
  - Full BigCodeBench: 24 excluded, 7 for the network and 17 for nltk data.
- **The scorer:** `codebench.py score`, in the same sandbox, with the same limits and the same
  BigCodeBench environment.

Only the agent-minus-baseline difference is read. The snapshots carry no task dates, and every
task predates the model's training cutoff, so contamination is not excluded.

## Records

| # | record | run |
|---|---|---|
| 1 | `codebench-humanevalplus-off-2026-12-19.json` | s121-humanevalplus-off |
| 2 | `codebench-humanevalplus-on-2026-12-19.json` | s121-humanevalplus-on |
| 3 | `codebench-bigcodebench-hard-off-2026-12-20.json` | s121-bigcodebench-hard-off-1280 |
| 4 | `codebench-bigcodebench-hard-on-2026-12-20.json` | s121-bigcodebench-hard-on |
| 5 | `codebench-bigcodebench-off-2026-12-20.json` | s121-bigcodebench-off |
| 6 | `codebench-bigcodebench-on-2026-12-21.json` | s121-bigcodebench-on |

- **What each record holds:**
  - the engine, build and base hash
  - the snapshot tree
  - the decode settings and the code identity, including the scoring code
  - the sandbox limits and probes
  - pass@1 and the statuses of each pass
  - timing
  - the cross-card check and the card of each task
  - each task's status
- The run store keeps the replies, the scores and the server logs, out of git.
- A first configuration 3 run at a 1024-token cap was stopped after 42 replies, when 8 of them
  had been cut. It was superseded, never scored, and is kept in the run store with a note. The
  1280 cap is Todd's pick, from BigCodeBench's own generator.
