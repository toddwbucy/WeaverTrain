# s121 against published numbers (s121)

This document puts the s121 baseline (`docs/codebench-results.md`) beside the numbers IBM and the
public leaderboards report. It says, for each benchmark and thinking setting, whether we agree.
All outside sources were read on 2026-12-23. "Measured" means computed by us from our own runs.
"Read" means taken from a source. Every inference is marked **(inference)**.

## Verdict

**Correction, 2027-01-01.** BigCodeBench/176 is no longer scored: it needs the network, and a
run has none. Without it our full-set numbers are 569 of 1115, 51.0% (48.1 to 54.0), with
thinking off, and 664 of 1115, 59.6% (56.6 to 62.4), with thinking on. Every number below
stands as it was reported, with 1116 tasks. No verdict changes.

| benchmark, thinking | our pass@1 (95% interval) | nearest outside number | verdict |
|---|---|---|---|
| HumanEval+, off | 87.7% (81.8 to 91.9) | Granite 4.1 30B instruct: 85.37 (model card) or 85.98 (blog), settings not stated | **no like-for-like number**. The nearest, for a sibling model, is inside our interval. |
| HumanEval+, on | 94.5% (89.8 to 97.1) | the same Granite 4.1 30B numbers. Granite 4.1 has no thinking mode. | **no like-for-like number**. The nearest is 8.5 to 9.1 points below our interval's centre and outside it. |
| BigCodeBench full, off | 51.1% (48.1 to 54.0) | Granite 4.1 30B instruct: 38.77, split not stated | **not in line**. The gap is 12.3 points, and no stated difference explains it. Leaderboard models of the same size class score 50.4 to 58.0 on the complete split. |
| BigCodeBench full, on | 59.5% (56.6 to 62.3) | none. The leaderboard's one 32B reasoning run (QwQ-32B w/ Reasoning) has no full-set score. | **no like-for-like number** |
| BigCodeBench-Hard, off | 29.6% (22.7 to 37.5) | no Granite number. The leaderboard's same-size range on the complete split is 19.6 to 33.8. | **no like-for-like number**. The size-class range overlaps our interval. |
| BigCodeBench-Hard, on | 33.8% (26.5 to 41.9) | no Granite number. QwQ-32B (w/ Reasoning), complete Hard: 28.4. | **no like-for-like number**. That number is inside our interval. |

**The three findings that matter most:**

1. **No outside source reports Granite 4.2 30B on HumanEval+ or BigCodeBench.** IBM's only
   number for these benchmarks is for Granite 4.1 30B. That is a separate instruct model
   post-trained from the same base, not a predecessor of 4.2. Neither leaderboard lists any
   Granite 4.x. So none of our six numbers has a like-for-like outside number.
2. **IBM states none of its evaluation settings.** Neither card nor blog gives the split, the
   decoding, the samples, the token cap, the precision or the harness for these numbers.
   - IBM's two pages disagree on Granite 4.1 30B: the model card gives HumanEval+ 85.37 and
     HumanEval 88.41, and the blog gives 85.98 and 89.63.
   - IBM recommends sampling at temperature 1.0 "across all tasks", and s121 is greedy.
3. **Our BigCodeBench full number with thinking off is 12.3 points above IBM's Granite 4.1
   number.** That is the one gap a stated difference does not explain.
   - It sits inside the range the leaderboard gives 24B to 34B instruct models on the complete
     split (50.4 to 58.0, measured from the leaderboard data).
   - **(inference)** IBM's 38.77 may come from the instruct split, where the same models score
     42.0 to 49.0. But IBM does not say which split it used.

## 1. IBM's own numbers and how they were made

| source (read 2026-12-23) | model | number | settings the source states |
|---|---|---|---|
| https://huggingface.co/ibm-granite/granite-4.2-30b (model card) | Granite 4.2 30B | LiveCodeBench v6 75.77. No HumanEval+ or BigCodeBench row. | "Evaluations are run with an evaluation framework based on NeMo Evaluator SDK." Nothing else about the evaluation. |
| https://huggingface.co/blog/ibm-granite/granite-4-2 | Granite 4.2 30B | LiveCodeBench v6 75.77, the figure captioned "Reasoning (pass@1)". No HumanEval+ or BigCodeBench number. | Not stated. Thinking on or off is not said for the table. |
| https://huggingface.co/ibm-granite/granite-4.1-30b (model card) | Granite 4.1 30B, instruct | HumanEval pass@1 88.41. HumanEval+ pass@1 85.37. BigCodeBench pass@1 38.77. | Only "pass@1". |
| https://huggingface.co/blog/ibm-granite/granite-4-1, "Instruct Model Benchmarks" | Granite 4.1 30B, instruct | HumanEval 89.63. HumanEval+ 85.98. BigCodeBench 38.77. | Only "pass@1". |
| https://github.com/ibm-granite/granite-4.2-language-models | Granite 4.2 | no number in text. The 30B comparison is an image, which was not read. | none |
| https://github.com/ibm-granite/granite-4.1-language-models | Granite 4.1 | no benchmark number | none |
| https://www.ibm.com/granite/docs/ | | The page returned no readable content. | |

- **What no IBM source states**, for any number above:
  - the BigCodeBench split (complete or instruct) and its set (full or Hard)
  - thinking on or off
  - greedy or sampling
  - the number of samples
  - the token cap
  - the precision during evaluation
  - the harness version
  - the prompt
  - the dataset version
- **The model:** the Granite 4.2 30B card names its base as Granite-4.1-30B-Base. Granite 4.1
  30B is a separate instruct model from that base.
- **The 4.2 card's sampling advice:** "Use temperature=1.0 and top_p=0.95 across all tasks and
  serving backends." It lists max_new_tokens 8192 with thinking and 2048 without, both as
  inference advice. It does not say that its evaluations used them.
- **(inference) The denominators.** The 4.1 numbers are exact fractions of whole benchmarks:
  - 85.37 = 140/164 and 85.98 = 141/164
  - 88.41 = 145/164 and 89.63 = 147/164
  - 38.77 = 442/1140
  So they appear to be scored on all 164 HumanEval tasks and all 1140 BigCodeBench tasks, with
  no exclusions. The two pages differ by one HumanEval+ task and two HumanEval tasks.

## 2. The public leaderboards

**BigCodeBench.** Read from the leaderboard page https://bigcode-bench.github.io/ and its data.
The data comes from the Hugging Face datasets bigcode/bigcodebench-results (commit 08ceb6b1) and
bigcode/bigcodebench-hard-results (commit 522a4533).

- **Its settings (read):** "calibrated Pass@1 using greedy decoding".
  - Hard is "a subset of ~150 BigCodeBench tasks", and full is "the full set of 1140
    BigCodeBench tasks".
  - Its notes link the data release v0.1.0. It does not state v0.1.4.
  - A prefill column marks whether the reply was prefilled. Reasoning runs are those without
    prefill.
  - No token cap is stated.
- **How current it is:** the newest row in both datasets is dated 2025-04-14. Both were last
  changed on 2025-04-17.
- **Granite:** no Granite 4.x is listed. The older Granite rows, complete / instruct:

  | model | full | Hard |
  |---|---|---|
  | Granite-Code-34B-Instruct | 44.4 / 36.1 | 15.5 / 14.2 |
  | Granite-Code-20B-Instruct | 42.0 / 34.0 | 10.1 / 11.5 |
  | Granite-3.0-8B-Instruct | 35.4 / 29.3 | 9.5 / 7.4 |

- **Open dense models of 24B to 34B (read, complete / instruct):**

  | model (listed name) | full | Hard |
  |---|---|---|
  | Qwen2.5-Coder-32B-Instruct | 58.0 / 49.0 | 33.8 / 27.7 |
  | DeepSeek-R1-Distill-Qwen-32B (prefilled) | 54.9 / 43.9 | 29.1 / 23.6 |
  | QwQ-32B-Preview | 54.4 / 44.6 | 28.4 / 25.0 |
  | QwQ-32B (w/ Reasoning, no prefill) | not listed | 28.4 / 29.7 |
  | Gemma-2-27B-Instruct | 52.5 / 42.8 | 22.3 / 17.6 |
  | Qwen2.5-32B-Instruct | 52.3 / 45.0 | 27.0 / 22.3 |
  | Sky-T1-32B-Flash | 51.2 / 45.1 | 27.7 / 25.7 |
  | DeepSeek-Coder-33B-Instruct | 51.1 / 42.0 | 20.9 / 17.6 |
  | Mistral-Small-24B-Instruct-2501 | 50.4 / 45.3 | 19.6 / 21.6 |
  | Gemma-3-27B-Instruct | not listed | 27.0 / 25.0 |

**EvalPlus.** Read from https://evalplus.github.io/leaderboard.html and its data,
https://evalplus.github.io/results.json.

- **Its settings (read):** "Evaluated using HumanEval+ version 0.1.10" and "ranked according to
  pass@1 using greedy decoding". The newest entries date from November 2024.
- **Granite:** no Granite model is listed.
- **Dense models of 32B to 34B (read, HumanEval / HumanEval+):**
  - Qwen2.5-Coder-32B-Instruct: 92.1 / 87.2
  - DeepSeek-Coder-33B-instruct: 81.1 / 75.0
  - WizardCoder-33B-V1.1: 79.9 / 73.2
  - Phind-CodeLlama-34B-v2: 71.3 / 67.1
  - Codestral-22B-v0.1, just below the size range: 79.9 / 73.8
- **(inference)** Every model on both leaderboards is at least 16 months older than Granite 4.2
  (released 2026-08-25). These rows show the range a model of this size reached in 2024 to 2025,
  not a bar for this model.

## 3. Our setup against theirs

| setting | s121 (measured) | IBM | BigCodeBench leaderboard | EvalPlus leaderboard |
|---|---|---|---|---|
| model | Granite 4.2 30B, Q8_0 GGUF | Granite 4.1 30B for these benchmarks | no Granite 4.x | no Granite |
| split | complete (BigCodeBench), the HumanEval prompt | not stated | complete and instruct | the HumanEval prompt |
| instruction | EvalPlus 0.3.1's chat instruction, no system message, no prefill | not stated | its own prompt, prefilled unless marked | its own prompt |
| thinking | off and on, both measured | not stated | reasoning runs marked by no prefill | none marked |
| decoding | greedy, temperature 0, top_k 1, seed 0, 1 sample | not stated. Sampling at temperature 1.0 is advised. | greedy | greedy |
| cap, thinking off | 1024 (HumanEval+), 1280 (BigCodeBench) | not stated | not stated | not stated |
| cap, thinking on | 32768 | not stated | not stated | not applicable |
| replies cut at the cap | 5, 18 and 54 with thinking off. 0, 0 and 1 with thinking on. | not stated | not stated | not stated |
| precision | Q8_0 (section 4) | not stated (the model is bf16) | as submitted | as submitted |
| tasks scored | 163 of 164, 142 of 148, 1116 of 1140 | (inference) all, from the fractions | all | all |
| excluded | HumanEval/32: its test cannot pass in the Hub copy. 6 Hard and 24 full BigCodeBench tasks need the network (7) or nltk data (17), which the sandbox lacks. | none (inference) | none | none |
| data version | humanevalplus Hub dataset at d32357cf (the card states no EvalPlus version). BigCodeBench v0.1.4. | not stated | release v0.1.0 linked | HumanEval+ 0.1.10 |
| engine | llama.cpp b8783 | NeMo Evaluator SDK based (LiveCodeBench) | as submitted | as submitted |

**The exclusions' share (measured).** Scored over every task, each excluded task counted first as
a fail and then as a pass, our numbers become:

| configuration | over all tasks, excluded as fails | excluded as passes |
|---|---|---|
| 1 | 87.2% (164 tasks) | 87.8% |
| 2 | 93.9% | 94.5% |
| 3 | 28.4% (148 tasks) | 32.4% |
| 4 | 32.4% | 36.5% |
| 5 | 50.0% (1140 tasks) | 52.1% |
| 6 | 58.2% | 60.4% |

None of these moves crosses a verdict above.

## 4. Q8_0 against bf16 (measured)

- **IBM's own Q8_0 against ours** (ibm-granite/granite-4.2-30b-GGUF at commit b9528693). Tensor by
  tensor, all 579 tensors are identical in name, type, shape and data sha256. Only
  general.basename and general.name differ. **(inference)** IBM converted the same bf16 weights
  to the same Q8_0 bytes. So our numbers are what IBM's published Q8_0 would give in the same
  engine.
- **Q8_0 against bf16 output** (`reports/2026-12-12-granite-q8.md` and
  `reports/2026-12-12-granite-q8-s80.md`):
  - Every Q8_0 tensor is within half a quantization step of the bf16 reference. The largest
    absolute error is 0.0209.
  - On a fixed text of 51,568 tokens the perplexity is 10.2956 +/- 0.2219 for Q8_0 and
    10.3111 +/- 0.2224 for bf16. The difference, 0.016, is well inside either error.
  - In greedy decoding, Q8_0 and bf16 part at a near tie, where the same two tokens are on top
    in swapped order with a gap under 0.15 in logprob. Before that point the top-5 tokens overlap
    by 0.97 to 1.00.
- **What this does not show.** No benchmark was run in bf16. The size of a precision gap on
  pass@1 is not measured.
  - **(inference)** A gap of that kind would show as replies that part at near ties, with
    pass@1 moving either way. It is unlikely to explain a 12-point gap.

## 5. The cap's share, thinking off (measured)

| configuration | pass@1 | cut | cut and passing | cut tasks left out | if every cut task passed | cut tasks that pass with thinking on |
|---|---|---|---|---|---|---|
| 1, HumanEval+ | 143/163, 87.7% | 5 | 0 | 143/158, 90.5% (84.9 to 94.2) | 148/163, 90.8% | 3 of 5 |
| 3, BigCodeBench-Hard | 42/142, 29.6% | 18 | 0 | 42/124, 33.9% (26.1 to 42.6) | 60/142, 42.3% | 4 of 18 |
| 5, BigCodeBench full | 570/1116, 51.1% | 54 | 6 | 564/1062, 53.1% (50.1 to 56.1) | 618/1116, 55.4% | 20 of 54 |

- **What the bounds mean:**
  - "Cut tasks left out" is the score with the cut tasks dropped from both counts.
  - "If every cut task passed" is an upper bound, never reached.
  - The last column shows that the cut tasks are harder than the rest: with thinking on and no
    cut, only 27 of the 77 pass. **(inference)** A larger cap would move these scores by much
    less than the upper bound.
- **With thinking on,** one reply in all is cut (configuration 6, BigCodeBench/340). Its
  reasoning never closed within 32768 tokens.
- **No bound crosses a verdict.** Our thinking-off BigCodeBench full number would still be
  above IBM's 38.77 at its lowest bound (50.0% over all 1140 tasks, excluded tasks as fails).

## Sources

All of these were read on 2026-12-23.

- https://huggingface.co/ibm-granite/granite-4.2-30b
- https://huggingface.co/blog/ibm-granite/granite-4-2
- https://huggingface.co/ibm-granite/granite-4.1-30b
- https://huggingface.co/blog/ibm-granite/granite-4-1
- https://github.com/ibm-granite/granite-4.2-language-models
- https://github.com/ibm-granite/granite-4.1-language-models
- https://www.ibm.com/granite/docs/
- https://bigcode-bench.github.io/
- https://huggingface.co/datasets/bigcode/bigcodebench-results, commit 08ceb6b15ecd9c0f7c82932e4e248208ffeeb9b4
- https://huggingface.co/datasets/bigcode/bigcodebench-hard-results, commit 522a45334d838a87b421ac96db27b2ef7fc165bb
- https://evalplus.github.io/leaderboard.html
- https://evalplus.github.io/results.json
- https://huggingface.co/datasets/evalplus/humanevalplus
- https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF, commit b9528693a048ec5dd5a93a5ffd08595e71aa66b7
