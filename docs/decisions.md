# Decisions

Operator rulings that set this project's direction, newest first. Each entry gives the
date, the decision and its reasoning as stated.

## 2026-12-15: the grader is built twice over one program (s96)

The operator approved a headless build of the grader:
- WeaverTrain builds the grader of the Spec now, as one program, and runs it headless on one A6000.
- Later the loop agent runs the same program on the suite's engine.
  Its results must land within the noise of WeaverTrain's, so WeaverTrain's results are the reference.
- This replaces the 2026-12-14 ruling that WeaverTrain does not build the score runner.

The operator's rules for the run:
- One request per forward pass, with no batching of any kind.
- Temperature 0 and a fixed seed for every call.
- One model server per arm (each adapter, and the base alone), with one slot.
  The prompt cache is a flag, off by default. The operator chooses before the full run.
- One A6000 only. The other card stays free for other work.
- The hand checks use a plain file: the program writes the items, the operator marks each one, and the program reads the file back.

[`docs/grader-headless-brief.md`](grader-headless-brief.md) gives the clauses.

## 2026-12-14: the grader agent is the first loop agent (s81)

The operator ruled on the s81 plan:
- **Run the forward training** (English to STE) with the Granite R1 regime and the frozen build.
- **Reverse source:** the forward adapter's accepted translations of the 500-segment kit give the reverse pairs (STE to English).
  The trajectories of the 100-segment kit are the forward held-out set, so they never become reverse training pairs.
- **One adapter** does both directions. A second stage trains it further on the reverse pairs.
- **The hand review is full,** not a sample.

The operator then ruled that the evaluation is the first loop agent, in his words:
"the part where we run it and we grade it and how well it's doing and evaluate it, that part is supposed to be our first agent."
- WeaverTrain writes the PRD and the Spec of that agent.
- The platform builds the loop.
- WeaverTrain does not build the score runner, the round-trip driver or the review page.
- WeaverTrain trains and seals the adapters, and hands each one over as an F32 LoRA GGUF.

Later the same day the operator approved the agent design: an agent is a model, one fixed loop, and a database the operator manages. The agent works inside in STE.
- The STE adapter translates plain English in and the answer back out.
- Classification is a plain lookup on STE text. The classifier adapter is out for now.
- The grader is the first job the agent runs on itself, over a sample table with columns A to E:
  - A: plain English;
  - B: STE;
  - C: back to English;
  - D: STE again;
  - E: more hops.
  Each column is built in its own pass, with the context cleared between passes.
- A against C is the anchor grade. B against D is a mechanical comparison.
- A person checks about 50 rows for agreement, beside the full hand review.

[`docs/grader-agent-brief.md`](grader-agent-brief.md) gives the scope.

## 2026-12-12: measure the sealed Q8_0 on CUDA (s80)

Step one is sealed: derived tree `4022bccb793a5afd78b4b7f6e1d90fe880594dfab146f6b32b660fb9a82f6bc5`
([report](../reports/2026-12-12-granite-q8.md)). The next step measures that Q8_0 on CUDA.
It measures the largest context window on one A6000 and on two, the decode speed at each, and a comparison with the unquantized model.
[`docs/granite-q8-measure-brief.md`](granite-q8-measure-brief.md) gives the clauses.

Rulings for this step (Planner, 18:10 UTC):
- **FP16 means the unquantized model.** It is the bf16 GGUF that step one's cross check made.
  Its sha256 is `082f9db8c5bf3fc25af2bf6475526b784d641f6cd453141d5319c5d2aaf1588b`. There is no F16 cast.
- **Seal the bf16 GGUF as a derived reference** before it is measured, with the measurement's `seal-reference` command.
- **No quantized KV cache.** The KV cache stays f16 in every row.
- **The CUDA build** is llama.cpp at the pinned commit, built with `NVCC_APPEND_FLAGS="-include cuda/iterator"` for the build command only.
  The source tree is not changed. CUDA 13.5 ships CCCL 3.5.0, and at this commit `argsort.cu` does not include `<cuda/iterator>`.
  The flag has the effect of upstream `8cef8201a1e0213662abbfcbcd3ff2eb773174df`.
  It is the setting WeaverAgent records for the SPU's own build. CCCL 3.5.0 is outside the window the SPU is built in, so this measures our Q8_0 on CUDA, not the SPU's exact build.

Rulings for the STE adapter step (s81), which waits for s80 and for the operator's quality bar:
- **The old adapter for comparison is Granite R1 epoch 2.** It is `granite-r1-epoch-2-f32.gguf`, sha256 `3e668e78aa4ec186d7e3b67a97775d53c819ca60c29ecca452b455078638a212` (Planner's rulings of 2026-12-02).
  Its PEFT tree is `9d94de6cfd724aad49e6320030e19cbbc7f14bc5a414ef62be586a1b092a2998` in the Granite R1 deposit.
- **The LoRA export keeps F32 tensors,** as the 2026-11-08 export did.
- The "equal or better" bar, its margin and the grader session go to the operator when s81 is next.

## 2026-12-12: our own Granite Q8_0 from IBM's signed safetensors

The operator ruled that the next loop agent uses a Q8_0 copy of Granite 4.2 30B, not FP16.
The reasons are memory room and a larger context window. A comparison of FP16 and Q8 comes later.
In the operator's words: "quantize our own version using Unsloth, and then use Unsloth to train the LoRa adapters as well. And then we have our own provenance chain."

The chain starts from `ibm-granite/granite-4.2-30b` at revision `9e668ce1c538387ef24d3644e9b0606647762636`.
This repository converts and quantizes it to Q8_0. Each step records its input digests, tool versions and settings.
Unsloth trains both adapters in bf16 on the same reference tree.
The STE adapter is trained again with the Granite R1 recipe. The classifier adapter is new.
Its training data needs a discussion with the operator before any work starts.

The operator also ruled on these items:
- **Converter:** llama.cpp's own `convert_hf_to_gguf.py` and `gguf-py`, at upstream commit `e21cdc11a0461d8b0cbd28cc356d993bf6be7282` (tag `b8783`).
  This is the commit the SPU loads. It runs on the unchanged reference tree. Unsloth stays the trainer.
- **Adapters:** train each adapter in bf16 on the reference tree. Export it as a llama.cpp LoRA with the same converter.
  Apply it over the single Q8_0.
- **Signature:** verify `model.sig` with `model-signing` against IBM's identity, and record the result.
- **Engine label:** GGUF artifacts and runs use `llama-cpp-gguf`. Do not pool them with `python-hf` results.
- **Agreement check:** compare the Q8_0 with the bf16 `python-hf` model in step one, in its own table.

The record names the converter commit and the SPU's llama-cpp-rs revisions:
`ecce255b` at the 2026-11-08 conversion and `bebe55d6` at hand-off.
`docs/granite-q8-brief.md` gives the step-one clauses. The real conversion starts only from a merged commit.

This entry replaces two earlier lines:
- In the 2026-11-07 cutover entry, "This ruling authorizes no R2 procedure, later model-family run, conversion or SPU load here."
  The Granite Q8_0 conversion and the LoRA export now occur here. SPU loading stays with WeaverAgent.
  R2 and later model families still have no approval.
- In the 2026-11-06 Granite target entry, "This opens no smaller Granite model, quantized model, …"
  The Q8_0 of the same Granite model is now approved. The other exclusions on that line stay.

Rulings made after the brief, on 2026-12-12:
- **RoPE line (operator, 06:12 UTC).** The converter line `WARNING:hf-to-gguf:Unknown RoPE type: default` is exempt only by that exact text, and only when the next line is exactly `INFO:hf-to-gguf:gguf: rope scaling type = NONE`.
  Any other warning still stops the conversion.
- **STE build (operator, 06:12 UTC).** The STE adapter retrains on the frozen Granite R1 build as it stands: the same 200 pairs, `train.jsonl` `e25a70cb`, copied and verified.
  There is no rebuild, so the missing pair tree is not needed.
- **Signing packages (Planner).** The signing environment adds `certifi==2026.11.20` and `pyOpenSSL==26.5.1`.
  The reason: `model-signing` 1.1.1 imports both packages without declaring them, and without them the verification stops at import.
  The toolchain is rebuilt in a new directory at run time.
- **Signer identity (operator, 13:17 UTC).** The chain trusts `Granite-sign@ibm.com` with the issuer `https://sigstore.verify.ibm.com/oauth2`, only for `ibm-granite/granite-4.2-30b` at revision `9e668ce1c538387ef24d3644e9b0606647762636`.
  It refuses any other signer.
  This is the identity in this revision's certificate. IBM's signing page names `granite.preview@ibm.com`, but that identity does not verify this `model.sig`.

All the open items of this entry are now ruled.

## 2026-11-07: finish Granite R1 and park R2 until the loop cutover

The [operator ruling][granite-cutover] keeps Granite R1 in its approved scope through the report.
Finish all four epochs, held-out scores, the fixed 50-pair diagnostic and the blind review.
The operator then selects one saved epoch adapter for the cutover, without a quality bar.
Misses are useful at this stage because they exercise the loop's refusal, retry, verb queue and miss records.

R2 is parked. It is not authorized, and no Spec text is drafted for it.
Its future data will come from the rebuilt Rust loop's verified rewrites and corrected misses.
The checker and meaning review select those records. This replaces the plan for more pairs from the Python build.

The training procedure is complete for this series after Granite R1.
Training stays in Python in this repository. The loop that produces training data is the part moving to Rust.
Nemotron R1-E4 remains the reference. Runs 2 through 4 of the earlier experiment list remain unauthorized.
The planned family order is dense, then standard MoE, then hybrid. Each later family needs its own ruling.

After the Granite R1 report, this repository supplies the chosen adapter and its manifest.
GGUF conversion and SPU loading belong to [WeaverAgent issue 435][granite-cutover-loop] and [issue 473][granite-cutover-load].
This ruling authorizes no R2 procedure, later model-family run, conversion or SPU load here.

[granite-cutover]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6708719438
[granite-cutover-loop]: https://github.com/toddwbucy/WeaverAgent/issues/435
[granite-cutover-load]: https://github.com/toddwbucy/WeaverAgent/issues/473

## 2026-11-07: use 32,768 Granite tokens and move one layer to GPU 0

The [operator ruling][granite-32k] follows the second memory attempt's failure during backward on GPU 1.
It sets `max_seq_length=32768` for the entire Granite series.
The memory check, training build, held-out and training plans, R1 and scores use that limit.
No sequence is cut, no prompt is shortened and no source is replaced.
The approved pairs, seven rank-16 targets, bf16, labels, decode rule and checkpoint policy stay unchanged.
The padding exemption and all other stop rules stay in force.
Keep both failed attempts unchanged.

Move one decoder layer from GPU 1 to GPU 0 for the memory check and R1.
The explicit map moves layer 32, keeping layers 0 through 32 on GPU 0 and 33 through 63 on GPU 1.
Embeddings stay on GPU 0. Final normalization, rotary embeddings and the output head stay on GPU 1.
Record the declared map and actual parameter devices in the memory and training records.
Check both before and after adapter attachment. R1 must match the satisfactory memory check.
Scores retain their balanced placement.

The ruling permits one new memory check after this change passes review and merges.
Before the PR is ready, report the largest held-out prompt plus reply budget in Granite tokens.
Stop before any retry if that total exceeds 32,768.
The [read-only audit][granite-context-audit] found a largest total of 16,233 and a longest training sequence of 15,492.
All 100 held-out requests and all 200 approved training sequences fit without truncation.
The operator still sets the R0 and R1 schedule after a satisfactory memory result.

[granite-32k]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6701149493
[granite-context-audit]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6701206118

## 2026-11-07: extend the Granite padding exemption to R1

The [operator ruling][granite-r1-padding] applies the same exact exemption to the Granite R1 training load.
Only the change from `<|im_end|>`, ID `100257`, to `<|fim_pad|>`, ID `100261`, for padding is exempt.
The end-of-turn ID stays `100257`. Every other failure or fallback still stops the procedure.
This closes note 1 of the PR 45 review-seat return.

The R1 training record must capture tokenizer, model and generation padding and end-of-turn IDs before and after loading.
Save and check each set before the next model operation and before the first optimizer step.
Check both sets again before a completed training record can supply an adapter score.
Keep captured values on failure, without an invented value when loading stops.
The memory check and R1 use the same ID checks. Labels still come only from assistant masks.

Record this ruling in GRANITE-VERIFY and grade the code before R1.
Review and merge the change before the pending memory retry so the sequence uses one clean merged commit.
The existing memory retry authorization and the operator's R0 and R1 scheduling gate stay unchanged.
The first stopped probe and all Nemotron evidence stay unchanged.

[granite-r1-padding]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6700496779

## 2026-11-07: permit the Granite padding-token substitution

The [operator ruling][granite-padding] permits one new memory check after the first attempt stopped.
Exempt only Unsloth's change from `<|im_end|>`, ID `100257`, to the existing `<|fim_pad|>`, ID `100261`, for padding.
Keep the end-of-turn token at ID `100257`.
The probe must record tokenizer, model and generation padding IDs before and after loading.
Record their end-of-turn IDs too. Stop if these values differ from the approved change.

Training labels come only from assistant masks, with one complete sequence per batch and no padding.
Scoring uses the native loader, without Unsloth. This ruling changes no label, decode or template rule.
Keep the first failed record, logs and hashes unchanged.
Review and merge this recording change and its Spec amendment before the new check.
Use its new clean merged commit for the successful check and all later Granite procedures.
Other failures and fallbacks still stop the procedure. A further retry needs a new operator instruction.
The operator sets the R0 and R1 schedule after a successful memory result.

[granite-padding]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6699693082

## 2026-11-06: use the verified bulk-store models directly

The [operator storage ruling][granite-store] permits direct model loads from the bulk store for this experimental series.
A separate fast-load copy is no longer a launch requirement.
Use the existing model-store setting in `.env` for Nemotron and Granite.
Keep publisher-digest verification, full manifest checks and read-only reference files.
Check the selected reference tree before and after each model procedure.
The failed cache setup record stays unchanged. No copy started and no model or local setting changed.
PR 44 changes GRANITE-MODEL and its dependent code together to apply this ruling.
Code review and merge still precede the Granite memory check.
All other procedure and stop rules stay unchanged.

[granite-store]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6697186384

## 2026-11-06: Granite uses rank 16 on attention and MLP projections

The [operator target ruling][granite-targets] selects rank 16 on q/k/v/o and gate/up/down for Granite.
Use `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj`.
Keep alpha 32 and dropout 0, with the same remaining recipe as Nemotron R1-E4.
The operator requested the same measurement after the completed Nemotron R1-E4 run.
Use four fresh epochs, the same 200 pair IDs and prompt A, with a cosine schedule across all four epochs.
Save and score each epoch on the frozen 100 sources and the fixed 50 training pairs.
Keep the fixed 30-source blind review, loss and learning-rate records, wall time and GPU peaks.
Granite has its own R0 before R1. Each model keeps its own tokens and results.

The target rule matches rank and recipe, not the trainable parameter count.
The full dense set calculates to 140,509,184 parameters at rank 16 from the pinned dimensions.
Check that count against the adapted model before training. This estimate is not a memory measurement.
Nemotron R1-E4 measured 6,648,832 trainable parameters. Its records stay unchanged.
Section 13 of `docs/lora-rewriter-Spec.md` records the Granite procedure before dependent code.

The [series ruling of 2026-11-05][granite-series] opened dense Granite beside Nemotron and approved its download.
Use `ibm-granite/granite-4.2-30b` at revision `9e668ce1c538387ef24d3644e9b0606647762636` in bf16.
Verify the downloaded tree against publisher digests, make a manifest and keep reference files read-only.
The loader, trainer, targets and thinking-off rendering need checks with a small dense model.
A LoRA memory probe at 49,152 tokens must pass before training.
Nemotron remains the only hybrid family under test and stays on the cutover path.
This opens no smaller Granite model, quantized model, new dataset, R2, shared-expert test or loop procedure.

[granite-targets]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6689076884
[granite-series]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6669853774

## 2026-11-06: continue R1-E4 after the driver-query SIGPIPE stop

The [operator ruling](https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6674307434) permits the unchanged verification to run again at the frozen R1-E4 commit.
The review seat reproduced the line-97 driver-query SIGPIPE race and recorded nvidia-smi exit status 141.
Continue at 49f985d158a87d79a6ddd83594f0ad5c936150f7 without a script or checkout change.
A repeat is permitted only at that line, in preflight before any of the eight checks, attributable to exit 141.
Every other failure still stops the procedure.
Record each repeat on issue 21 with the failed log hash, UTC times and result.
A repeat that passes supplies the fresh verification for its procedure.
Keep completed training, adapters and earlier scores unchanged.
Fix the script after R1-E4 in a separate code PR. That fix must not change R1-E4 records.

The [ordering direction](https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6674565177) puts blind batch preparation immediately after held-out epoch 4, before the next GPU procedure.
The executor prepares and posts the batch identity, grader directory and prompt and input hashes.
The review seat checks the directory. The operator opens the separate grader session and the review seat instructs it.
Training-sample scoring may proceed while the grader works. Other review rules stay unchanged.

## 2026-11-05: measure R1-E4 before R2

The operator directed one new four-epoch run named R1-E4 before R2.
The [exact task receipt on issue 21][rewriter-r1-four] records the instruction.
The [later amendment][rewriter-r1-four-loss] replaces step 4 with descriptive training measurements.
The [experiment-list ruling][rewriter-pre-r2-series] makes R1-E4 run 1, the reference for the planned sequence below.
The [meaning-review ruling][rewriter-r1-four-review] adds a blind review of all four R1-E4 epochs.
The [division-of-work ruling][rewriter-r1-four-review-seats] gives management of the grader to the review seat.
This repeat takes priority over the pending issue 36 conversion trial.

Use the same 200 pairs, their ordered-ID pin, seed 0 and approved folded prompt.
Start from the base model with a new adapter, as REWRITE-CONFIG requires.
Keep repair conversations outside training.
Only the epoch count changes from 2 to 4. All other training values stay unchanged.
The cosine schedule spans four epochs from the start, so this is a new curve.
It does not continue the old adapter or reproduce the old two-epoch schedule.

Save and verify all four epoch adapters, and score each on the frozen 100-segment plan.
Report accepted counts by kind and source-length bin, failures by rule, placeholders, empty outputs and token limits.
Compare each epoch against R0 pass 1 and original R1 epoch 2 under unchanged RUN-MARGIN.
Keep each epoch's outputs for the fixed 30-source sample, seed 2031.
After the four held-out scores, review those retained first outputs for meaning without new rewrite generation.
Apply REWRITE-REVIEW unchanged, including placeholder and literal checks before restoration and its four verdicts.
Use checker-accepted reviewed items for defect rates and retain unavailable items without replacements.
The review prompt remains `c18b9dea736f81fea6225d1e096e54a1d6d8840805085fb542c62b4a32f9e112`.
Use the approved separate `claude-opus-5-5` session and a fresh directory with only the prompt and blind input at preparation.

The executor prepares the batch and ingests the verdicts with the input, prompt and verdict SHA256 arguments.
The review seat checks the grader directory and its hashes, then gives the grader its instruction directly.
The review seat sends any format correction, checks the verdict file before its hash is recorded and audits the transcript.
It records each message with the grader on issue 21 and posts the grader record there for ingest.
That record retains the model ID, invocation, UTC times, transcript, corrections and all three file hashes.
Extend the review code for R1-E4 epochs 1 through 4, with tests and mutations for new rejection checks.
Report each epoch's verdict counts beside its STE scores, with the reviewed denominator and defect rates.
This review does not change the earlier R1 batch or its verdicts.
Ingest of the graded R1 batch `2847c781` remains separately authorized under REWRITE-REVIEW.

Record the full per-step loss curve, learning rate at each step and mean loss for each epoch.
Use one fixed 50-pair sample from the same 200 training pairs, with seed 2034.
Freeze its IDs, sequence and hash before training, and score every epoch on the same sample.
Show each training-sample STE rate beside its held-out score, with the gap in percentage points.
These training scores are a diagnostic, not an independent evaluation.
Do not label a cause. The cosine schedule decays to zero, so a flat final loss does not identify a cause.
Report the numbers and recommend nothing.

Inspect the pinned 30B read-only for each MoE layer's shared-expert MLP module names and dimensions.
Report the additional trainable parameter count if those linear modules received rank-16 LoRA adapters.
Count only added targets, without duplicates. This does not authorize that training test.

Report wall time and peak memory on each GPU, then stop.
Keep the earlier R1 curve and all original evidence unchanged in their existing deposits.
Use a new deposit and result note for the repeat, with events on issue 21.

Amend the Spec before the dependent configuration change and procedure.
Use a clean merged main commit for the new build, plan, training and scores.
Verify the same selected IDs, token counts and training bytes against the completed R1 build.
Apply the import-location, module-hash and clean-record checks to the new procedures.
Keep the trainer unchanged and finding E deferred.
The earlier producer discrepancy and its approval remain specific to the original adapter.

Fresh environment checks, GPU selection and stop rules still apply before each model procedure.
Only the existing graphics allocation and exact torchao-warning exceptions remain.
R2, loop use, new data and new downloads are outside this approval.
The earlier proposal for a test on about 100 training examples stays on hold.

Each later run changes one factor against run 1, under the designs below.
The planned sequence before R2 is:

1. Run 1, R1-E4, is the reference. It uses 200 pairs, four epochs and accumulation 8, for 100 optimizer steps.
   It starts from the base with a new adapter and retains the R1 targets and all other R1 values.
   Run 1 is authorized after PR 39 merges, subject to the implementation and procedure gates above.
2. Run 2, capacity, is not authorized. Its only change from run 1 would add the shared expert's MLP modules to LoRA.
   Use run 1's read-only module list and parameter count.
   Repeat REWRITE-MEMORY before this run because the trainable parameters change.
   The routed experts stay without adapters.
3. Run 3, data, is not authorized. It would use 400 pairs for two epochs, also 100 optimizer steps.
   Include every R1 pair and select the other 200 from the 3,383-pair set.
   The planned total length-bin counts are about 148, 120 and 132, at the kit's mix.
   Its Spec must state the selection rule and seed before the run.
   Each pair is seen twice instead of four times. Report that difference as part of the design.
4. Run 4, optimizer, is optional and not authorized. Its only change from run 1 would be the learning rate.
   The operator must set that value if this run is authorized.

Each authorized later run uses the same measurements as R1-E4.
Score every epoch on the frozen 100 segments, with counts by kind and source-length bin and failures by rule.
Include placeholder and token-limit failures.
Use a fixed 50-pair sample of that run's own training pairs, seed 2034, beside its held-out score.
For run 3, select that sample from all 400 pairs and state the rule in its Spec.
Keep per-step loss and learning rate, epoch mean losses, wall time and peak memory on each GPU.
Keep each epoch's outputs for the fixed 30-source review sample, seed 2031.

Compare later runs with run 1 at the same epoch under unchanged paired comparisons and RUN-MARGIN.
Report the numbers only, with no cause label or recommendation.
Do not claim a difference if the interval does not separate it from zero.
A few percentage points can be noise with 100 test segments.
Run 1 keeps the comparisons against R0 pass 1 and original R1 epoch 2 specified above.

After run 1's report, the operator decides which later runs to authorize and their order.
This planned sequence authorizes none of runs 2 through 4.
Each later run needs its own Spec text merged before it starts.
R2 remains unauthorized until the operator reads the results and gives an instruction.
R1-E4 meaning review is authorized above and uses R1's approved separate-grader route.
Meaning review for later runs still requires the operator's instruction.

[rewriter-r1-four]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6668124199
[rewriter-r1-four-loss]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6668140899
[rewriter-pre-r2-series]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6668296129
[rewriter-r1-four-review]: https://github.com/toddwbucy/WeaverTrain/pull/39#issuecomment-6668437190
[rewriter-r1-four-review-seats]: https://github.com/toddwbucy/WeaverTrain/pull/39#issuecomment-6668462707

## 2026-11-05: approve adapter reuse and keep trial text in the deposit

The [operator ruling on issue 36][rewriter-trial-ruling] settles both open trial questions.
The trial may use the unchanged R1 epoch 2 adapter with the provenance correction in [PR 38][rewriter-trial-correction].
Its tree is `05c86cd2d18faa5480836140c36a62f524fc418c6d7f24f27b53dc218e88d030`.
This permits the recorded difference between the original producer and training-data commits for that saved adapter.
Keep both identities and the old evidence unchanged.
New trial procedures still require imports from their run checkout and the proposed module-hash and clean-commit checks.

Keep the side-by-side source, base rewrite and adapter rewrite only in the bulk-store deposit.
The result note in `reports/` contains measurements, limits and hashes under unchanged REWRITE-RECORD.
Remove the proposed source-text exception and per-row license and notice requirements from REWRITE-TRIAL.
No notice retrieval or new download is authorized.

The Spec must merge before trial code.
Post the plan hash and obtain the review seat's grade before the first generation.
No meaning verdict, loop use, training or R2 is authorized. Other trial limits are unchanged.

[rewriter-trial-ruling]: https://github.com/toddwbucy/WeaverTrain/issues/36#issuecomment-6664629876
[rewriter-trial-correction]: https://github.com/toddwbucy/WeaverTrain/pull/38

## 2026-11-05: test the R1 epoch 2 adapter on new conversion segments

The operator authorized the Python trial in [issue 36][rewriter-trial].
Compare the untrained base and the R1 epoch 2 adapter on about 20 new segments.
Use narration and final reports from the pinned `nemotron-swe-v1` dataset.
Exclude whole trajectories from both conversion batches and both held-out kits.
Each candidate must pass the contamination filter against both frozen benchmark snapshots.
Freeze the selection, seed, method and hashes before generation.
The proposed plan defines exact JSON bytes and posts the file SHA256 separately from its manifest tree hash.

The current Spec has no clause for this trial. This docs PR proposes REWRITE-TRIAL to close that gap.
Its selection proposal uses 20 distinct trajectories, seed 2033, two final reports and 18 narration segments.
The source bins contain 7, 6 and 7 segments under the existing balance rule.
New trial code follows the Spec merge. The review seat grades the plan, code and result note.

Use the existing `python-hf` path in bf16, with the approved folded prompt and one first output per input.
The exact adapter tree, checks, budget, environment gate and stop rules are in REWRITE-TRIAL.
Keep all reference weights and saved adapters unchanged.
This trial uses the existing R1 training build and its original commit.
Keep those identities and the producer commit separate from the new merged trial commit in the trial plan.
Do not rebuild or edit the old training evidence to give it the trial commit.
The proposed trial must import repository modules from its run checkout and record their file hashes.
It must reject a new record with a dirty commit or a commit that differs from its launch.

The trial gives no meaning verdict and does not authorize loop use.
Blind batch `2847c781` remains the meaning gate.
REWRITE-RECONCILE, the seed record and deferred finding E still gate loop use.
No training, R2, repair, harness work or new download is authorized.
The earlier proposal to test about 100 training examples stays on hold.
Post each trial event on issue 36 and monitor that issue and each related PR for review updates.

[rewriter-trial]: https://github.com/toddwbucy/WeaverTrain/issues/36

## 2026-11-05: publish R0 and authorize R1 without repair conversations

The operator directed publication of the unchanged R0 report after the expected digest was corrected.
The [recorded ruling][rewriter-r1-go] permits only that transcription correction.
The report bytes and tested tree must match the values in the ruling.

R1 does not train on repair conversations. This closes that open cell for R1.
The decision on repair training moves to R2. R2 is not authorized.
The existing training rules already keep repair conversations outside training.

R1 is authorized after the R0 report is on main.
Use the approved 200 pairs, two epochs and seed 0.
Keep 2,938,741 tokens and 25,637 loss tokens per epoch and the approved ordered-ID pin.
No training value or data pin changes.

Repeat environment verification before each procedure.
Only the existing graphics and exact torchao-warning exceptions apply.
Other failures and fallback warnings still stop the procedure.
Under REWRITE-MEMORY, repeat the check if the environment, model, placement or training path changed.
Report wall time, peak memory on each GPU, the complete loss curve and both epoch scores.
Then stop. Finding E stays deferred and the trainer stays unchanged.

[rewriter-r1-go]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6658527439

## 2026-11-04: approve the separate meaning-review grader session

The operator approved the separate grader route and made the session ready.
The [recorded ruling][rewriter-grader-route] corrects the earlier proposal label.
The invocation route is approved. PR 33 must merge before production preparation.

Use a separate Claude Code session with fresh context and model `claude-opus-5-5`.
The grader is neither the executor nor the review seat.
Its working directory holds only `reviewer/prompt.md` and `reviewer/input.jsonl`
from a completed preparation batch.
It reads no repository file, issue, plan, pass record or deposit.
It writes one verdicts file in the pinned prompt's JSON line shape.

Keep the model ID, invocation and UTC start and end times in the run deposit.
Keep the prompt, input and verdicts hashes and the session transcript there too.
The ingest command verifies the prompt, input and verdict hashes from the deposit.
It checks order and fields before mapping verdicts back.
This route needs no API key in the run environment.
Production preparation still waits for the review code to merge.

[rewriter-grader-route]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6646130753

## 2026-11-04: continue R0 with the observed torchao warning

The operator directed the executor to proceed with R0 as planned.
The [continuation receipt][rewriter-torchao-go] records the instruction.
The operator assigned further investigation to Claude.
The [review seat's inspection][rewriter-torchao-inspection] identifies torchao as
the source of the skipped-extension warning.
That inspection does not prove that generation never uses torchao code.

Permit only the exact warning retained in the continuation receipt.
Keep it in the procedure log and retain the interrupted attempt unchanged.
This exception permits no dependency, kernel or precision change.
Other compatibility warnings, fallback warnings and failures still stop the procedure.
Repeat environment and GPU checks before each pass.
Use the unchanged clean run commit and verified plan, with fresh output directories.
R1 training still needs the operator's go after the complete R0 report.

[rewriter-torchao-go]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6645458811
[rewriter-torchao-inspection]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6645329767

## 2026-11-04: diagnose the first rewriter R0 failure before a retry

The first R0 invocation stopped during GPU setup before model loading.
The [failure record][rewriter-cuda-failure] keeps the failed procedure and its hash.
The operator authorized diagnosis and a focused draft fix PR.
The [executor receipt][rewriter-cuda-authority] records that instruction.

The fresh-process test reproduced the failure at the peak-memory reset.
The availability and device-count checks did not initialize the PyTorch allocator.
Under REWRITE-RECORD, initialize CUDA before the reset and before model loading.
An initialization failure must keep its failed record and stop before loading.
Test the real counters on both selected GPUs in a fresh process.
Keep the earlier failed directory and the pinned run checkout unchanged.

This ruling does not authorize a production retry or R1 training.
A fix must pass review and merge before the operator authorizes another R0 attempt.
Make a new build and plan at that merged commit before the attempt.
Keep finding E deferred and leave the trainer unchanged.

[rewriter-cuda-failure]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6642562384
[rewriter-cuda-authority]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6644333609

## 2026-11-04: allow the observed graphics allocations during rewriter R0

The operator lifted the GPU stop recorded before the first R0 pass.
The [executor receipt][rewriter-graphics-ruling] records the instruction.
The observed graphics process held 4 MiB on each selected A6000.
The operator said to ignore those allocations because they do not interfere.
The operator states that the monitors use GPU 2, while this work uses GPUs 0 and 1.

Keep the selected devices in PCI bus order from `.env`.
Check for other processes and repeat environment verification before each procedure.
This exception does not authorize stopping a service or ignoring another failure.
The earlier stop record stays in the evidence.
R1 training still needs the operator's go after the R0 report and repair-data ruling.

[rewriter-graphics-ruling]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6642511702

## 2026-11-04: bind builds to the plan and leave producer seals for later work

The operator directed the executor to fix item D and defer item E in PR 27.
The [executor receipt][rewriter-decision-de] records that instruction.
The items are from the [CodeRabbit review][rewriter-review-de] and
[review-seat return][rewriter-return-de]. This entry and the D fix share one commit.

Under REWRITE-RECORD, each build must have the same commit as the clean plan checkout.
Check the build record before the plan is made.
Check the adapter's training build before the model is loaded for its score.
Reject a build with a different revision or dirty state, or without a known commit.
Each path has its own rejection text and keeps no success manifest on failure.
Redo the R1 build from the clean plan commit before training.
That build uses the tokenizer and does not load model weights.

Item E stays later work. The trainer stays unchanged in PR 27.
The trainer's final `run.json` has no manifest that seals its bytes after training.
An edit before the first adapter score can change the producer claims.
The score's `run_sha256` records the bytes read at score time.
The report checks that hash for later changes, but cannot close the earlier interval.
Score each adapter soon after its authorized training procedure and keep the producer
record unchanged. This rule does not seal the interval before the first score.

The later change must write a training-output manifest after the final `run.json` write.
The scorer must check that manifest and use the captured producer bytes.
That change needs separate authority for the trainer and its tests.
No trainer change or new procedure is authorized by this deferral.

[rewriter-decision-de]: https://github.com/toddwbucy/WeaverTrain/pull/27#issuecomment-6640982784
[rewriter-review-de]: https://github.com/toddwbucy/WeaverTrain/pull/27#pullrequestreview-5774316449
[rewriter-return-de]: https://github.com/toddwbucy/WeaverTrain/pull/27#issuecomment-6639896839

## 2026-11-04: check the environment before each rewriter procedure

The [operator decision][rewriter-env-ruling] answers the
[executor request][rewriter-env-request] and item C in the
[CodeRabbit review][rewriter-env-review]. The [record directive][rewriter-env-record]
says to add this entry before PR 27 merges.

No environment check is added to the score code in PR 27.
`environment_sha256` stays the hash of `environment.lock`.
A code check is later work if a procedure shows an environment change.

Before each authorized `plan` and `run`, use
`scripts/setup-env.sh --only verify --reverify` from the run checkout.
This applies to R0 twice, then R1.
The command checks installed files and does the kernel checks again.
Do not use the `lock` stage alone. It does not do the kernel checks.
Record each verification check in the issue 21 log beside its procedure.
Record the commit, UTC time and result.
On a failure, stop and report.
Do not use `plan` or `run`, or score, until the operator rules.

Review item A adds no filter on `target_round`.
PAIR-TARGET keeps the final accepted target of each ID.
PAIR-REPAIRS holds back only repair conversations.
The approved pins and selections stay unchanged.

Each `plan` and `run` must use a clean, committed checkout at the plan's commit.
This follows requests 1, 3 and 5 of the combined review.
File the R0 report from a checkout other than the `run` checkout, or after the last
R1 score.

[rewriter-env-ruling]: https://github.com/toddwbucy/WeaverTrain/pull/27#issuecomment-6639297550
[rewriter-env-request]: https://github.com/toddwbucy/WeaverTrain/pull/27#issuecomment-6638467634
[rewriter-env-review]: https://github.com/toddwbucy/WeaverTrain/pull/27#pullrequestreview-5773404099
[rewriter-env-record]: https://github.com/toddwbucy/WeaverTrain/pull/27#issuecomment-6639327892

## 2026-11-04: use the approved prompt and resume the rewriter stack

The operator's [final prompt ruling][final-prompt] selects the approved folded
prompt for R0, R1 and R2 of the first rewriter series. Its SHA256 stays
`0fe2ee35a59f6b1e30734af4d7a72e32bd6dbc0e728abc98e32e2c609dad07ed`.
The first adapter starts the bootstrap. The loop can check and retry its misses.
The rules stay in the editable prompt. A shorter prompt is a later decision.

The A/B comparison is cancelled, including its separate measurement PR.
This supersedes [the comparison ruling][cancelled-ab] and
[the measurement directive][cancelled-measurement], except the empty-output rule.
The full-word candidate stays local as the record of the completed measurement.
It is not approved for use. Any return to it requires a new ruling.

PRs 27 through 30 resume their existing scope and review flow.
Close the review requests and pass the gates on each child.
The operator merges the children into the stack. Root PR 27 stays draft until
the combined review, then is undrafted once for the final review.
Only the operator merges. R0 uses A twice from merged main after the stack merges.
Complete the fixed 30-source meaning review with seed 2031 and the R0 report.
The repair-training cell stays open until that report.
R1 remains 200 pairs, two epochs and seed 0, followed by a stop and report.
R2 still waits for the operator's go.

The shared writer in PR 28 treats empty first outputs as absent after outer
whitespace removal. It omits them from scorer input, retains their raw records
and reports the empty count for each pass. The frozen scorer counts them as
missing in the denominator of 100. Truncated outputs remain withheld.
The Spec and its section 9 tests state this rule. The frozen checker is unchanged.

The [review reproduction][empty-reproduction] supplied 100 synthetic empty outputs.
The frozen scorer accepted three: t016, t040 and t083.
These were not observed model responses. No rewriter R0 pass had run.

[final-prompt]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6633945372
[cancelled-ab]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6632737374
[cancelled-measurement]: https://github.com/toddwbucy/WeaverTrain/issues/21#issuecomment-6633220971
[empty-reproduction]: https://github.com/toddwbucy/WeaverTrain/pull/28#issuecomment-6634079450

## 2026-11-04: local rewriter training precedes loop seed verification

The operator accepted [PR 26][rewriter-seed-timing] by merging it on 2026-11-04.
The merge is `57579afa7caf495c6cb987a33cb9c1fc83b36be6`.
The approved folded file and its section 11 hash suffice for local build, R0 and R1.
This supersedes the seeded-save-point requirement in the 2026-11-03 rewriter entry
for those local procedures and the build hold in [issue 17][build-hold].
Keep the older entry as the record of the earlier ruling.

The seed record and joint token check remain mandatory before loop use.
The seed must report the hash computed from inserted bytes, with the identities
required by REWRITE-RECONCILE. A mismatch stops loop use and needs an operator ruling.
Preserve the local records even if the later check does not pass.
This timing change allows local training work to proceed before the loop is ready.

R0 still runs twice, with meaning review before the repair-data decision and R1.
R1 remains 200 pairs for two epochs, followed by a stop and report.
R2 still needs the operator's instruction. No training values or data pins change.

[rewriter-seed-timing]: https://github.com/toddwbucy/WeaverTrain/pull/26
[build-hold]: https://github.com/toddwbucy/WeaverTrain/issues/17#issuecomment-6614461171

## 2026-11-03: the first adapter rewrites text with the full loop prompt

The operator's [ruling on issue 17][rewriter-ruling],
[answers for the new Spec][rewriter-answers] and
[later folded-layout ruling][rewriter-folded]
make the first adapter a rewriter. It converts English text into STE100 with approved
verbs. The loop makes a corpus for a later emitter fine-tune. This supersedes the
2026-11-01 reason against a rewriter and the 2026-11-02 choice of an emitter first.
The loop offers zero tools. Its registered-name list does not elect a tool.

The 387 converted trajectories, emitter Spec 0.3, code, R0/R1 records and deposits
stay unchanged. The new series uses narration and final-report pairs from the same
two accepted batches. No new Gemini text is allowed. Original masked inputs pair
with their final accepted targets, and each pair records its target round.
Only checker-passed targets qualify. They have not had meaning review.
Both held-out kits exclude all pairs with their trajectory UUIDs.

Use the full production prompt with all four examples inside one system message,
one user message with the wrapped masked input, then the target.
There are no separate example turns. The folded prompt has its own sha256.
The WeaverAgent workflow defines the fold, markers and exact repair user text.
The operator reviews the folded file before the seed.
WeaverTrain pins that file as data, with no code dependency on WeaverAgent.
Loss applies only to the final target span.
All examples are system text and get no loss.
The operator accepts the prompt cost. Do not shorten it for cost.
Read the system bytes from the seeded save point and check the complete message list.
Record the grouped target-generation instruction, single-text bundle and system hashes
as provenance, separately from the folded render identity.
A different saved prompt requires an operator decision.
Measure the folded prompt costs when the file is supplied. The old layout costs are
superseded for procedure sizing.

Balance source lengths to the kit mix: 37 below 200 characters, 30 from 200 through
499, and 33 at 500 or more. The new Spec gives exact counts and the selection seed.
The executor proposes R1 and R2 sizes from measured token costs for operator approval.
Keep all repair conversations separately. Whether R1 also trains on them remains
open until the new R0 report, and the operator can move that work to R2.

The order is a new Spec draft PR, new pair code after its merge, then rewriter R0
twice and R1, followed by a stop and report. R2 waits for the operator.
Use the frozen 100-segment rewrite kit and `ste_score.py` for first-attempt scores.
Use the approved rewrite meaning-review prompt from issue 15. Review text is for
evaluation only. The emitter and rewriter series are separate records.

The freeze lifts for new files and this decision entry only. Until issue 15's run
completes, keep its five reference scripts, `ste/`, kit and prompt unchanged.
`docs/lora-rewriter-Spec.md` is the new draft. It does not authorize code before merge.
The matching workflow changes remain in WeaverAgent. No organ amendment is required.

[rewriter-ruling]: https://github.com/toddwbucy/WeaverTrain/issues/17#issuecomment-6605286044
[rewriter-answers]: https://github.com/toddwbucy/WeaverTrain/issues/17#issuecomment-6608618052
[rewriter-folded]: https://github.com/toddwbucy/WeaverTrain/issues/17#issuecomment-6610000291

## 2026-11-03 UTC: authorize R1 after the storage hold

The operator directed R1 to start despite the reported storage condition.
The ruling is recorded on [run-log issue 7](https://github.com/toddwbucy/WeaverTrain/issues/7#issuecomment-6594815748).
The operator will handle drive maintenance and has a hot spare ready.
This clears the specific storage hold recorded before R1.
The existing failure stops and frozen training values still apply.
R1 remains 100 rows and 2 epochs. R2 and R3 remain with the operator.

## 2026-11-02: increase context to retain more held-out segments

The operator ruling is recorded in [run-log issue 7](https://github.com/toddwbucy/WeaverTrain/issues/7#issuecomment-6590725001).
Run tokenizer-only plans at 43,008 and 49,152 tokens, then measure one LoRA step at
49,152. Try 43,008 only if 49,152 does not fit. If neither fits, retain 36,864 and
report the failure. All 387 training rows already fit at 36,864.

- At 43,008, 69 segments qualify: 67 narration and 2 finish. There are 31 prefix exclusions.
- At 49,152, 80 segments qualify: 75 narration and 5 finish. There are 20 prefix exclusions.
- The 49,152-token step passed. Peak allocated memory was 36.55 GiB and 38.80 GiB on the 2 GPUs.
  Step time was 43.5 seconds. Full command wall time was 100.3584 seconds.
- Use 49,152 for the new R1 build, score plan and RECONCILE-FIELDS value.
  The training rows stay byte-identical. The SPU must serve at least this context length.
- Update RUN-CONFIG, RUN-MEMORY and the steps figure in a separate Spec PR.
  R0 waits for the context records. R1 still stops after 100 rows and 2 epochs.

The measurements are in `lora-context-probe-2026-11-02-3a7db9e` and
`lora-memory-2026-11-02-49152-3a7db9e` on the shared bulk store.
Their hashes are recorded on issue 7. The old 36,864-token records are preserved.

## 2026-11-02: approve the review prompt and use saved state for RECONCILE

The [operator ruling](https://github.com/toddwbucy/WeaverTrain/issues/7#issuecomment-6590790386)
approves `config/lora-review-prompt.md` and the SCORE-REVIEW path correction on PR 11.
The text proposed in comment 6587935968 is the starting prompt. The `ste/` tree stays unchanged.
Review verdicts remain evaluation records and never enter training data.

For RECONCILE-RENDER, read the loop's exact system-message bytes from the seeded save point.
Do not read them from the rules-prompt file on disk. Record their sha256 beside the template hash.
This follows the agent's state-loading rule in WeaverAgent issue 437, C5.
It adds evidence to RECONCILE-RECORD, not a sixth field to RECONCILE-FIELDS.
The joint check waits for the WeaverAgent loop.

The operator also confirmed that stopping the forgotten agent-test server was authorized.
For a later process that the executor did not start, stop it only on the operator's word.

## 2026-11-02: restate-then-solve is named "preface, then solve"

The [operator ruling][preface-ruling] of 2026-11-02 (Q4) was recorded on
[issue 2][preface-record] and stood there alone until 2027-01-01. It is copied here.

- Restate-then-solve, as rulings 6 and 9 of issue 2 use it, is renamed "preface, then
  solve". The model's first emission each turn is a preface, an STE100 statement of the
  input, and then the solution. Ruling 9's second bullet ("the model's first emission each
  turn is the STE restatement") reads with "preface" for "STE restatement".
- "Restatement" keeps its merged meaning in the WeaverAgent corpus, the repair: the model
  re-emits after the checker's notes (CLASS-9 of the state-management PRD, and Spec 02).
  That reverses the wording rule of the morning of 2026-11-02 that "restatement" means
  restate-then-solve only.
- Nothing in WeaverAgent's documents or code is renamed. The entry point of the preface is
  unchanged: it is not in the first adapter's training data, and it enters the conversion
  loop's rewrite turns at round 2 or later (rulings L and R, WeaverAgent issue 431).

[preface-ruling]: https://github.com/toddwbucy/WeaverAgent/issues/437#issuecomment-6580579071
[preface-record]: https://github.com/toddwbucy/WeaverTrain/issues/2#issuecomment-6580650687

## 2026-11-02: no more Gemini runs; the third STE batch is cancelled

Decision of the operator, given through the review seat on PR #5 and recorded in issue #6.
Do not use Gemini again. Do not spend more on Gemini. The third batch of 200
trajectories (seed 2033) is cancelled,
not paused. Its round 1 ran (5,985 of 6,930 segments passing, $19.23). Round 2 was
never submitted, because the submit hit Gemini's spend limit. Nothing from it is
training data. The Google API key is revoked: do not ask for it or use it.

- The 387 converted trajectories of the first two batches (196 + 191, $48.83) are the
  data for the first adapter (`docs/lora-training-Spec.md`).
- The next time the conversion loop runs, the operator's own model with the LoRA
  adapter replaces Gemini in stage 5.
- `scripts/ste_gemini.py` stays in the repository as the record of how the two batches
  were made. It is not to be run again.

## 2026-11-01: training data rewritten by Gemini, whole trajectories (first batch run)

The operator asked for a plan to convert whole trajectories with Gemini 4 Argon, in
place of the model rewriting its own data. Reason as stated in the discussion: a
rewriter LoRA would mean training a model to make the data to train the model. The
direct path answers first whether STE output helps the loop work.

- Base Nemotron cannot do the rewrite (10/60 on the comparison kit). On the
  100-segment kit, Gemini 4 Argon passed 99/100 after one repair, with 79 faithful,
  20 minor, 0 wrong and 1 data altered in meaning review, for $2.05.
- The unit is a whole trajectory: every narration and final segment converted, the
  issue text and tool output unchanged. Only rows of at most 32,768 tokens are used
  (the trainer's verified length); about 1 row in 10 qualifies.
- First batch: 200 trajectories (6,931 segments). On the operator's instruction it ran
  through the Gemini Batch API (half price) instead of opencode sessions, after a live
  check on the 100-segment kit (100/100 after one repair). Result: 196 of 200
  converted, $24.64 (`reports/2026-11-01-ste-batch-200.md`).
- This keeps the "rewritten to STE100 by the model itself" step of the 2026-10-31
  pipeline ruling open, for later or never; it is not replaced until ratified.

## 2026-11-01: "call" is not admitted; "should" has three senses

- **call** is not admitted as a technical verb. The mapping is fixed: call -> use
  ("the function calls [[C1]]" -> "the function uses [[C1]]"). It is in the rewriter
  rules, the thesaurus and `ste/fixed-mappings.toml`, and the checker's repair note
  gives "use" instead of the standard's alternatives.
- **should** has three senses:
  - advice -> "I recommend that" ("You should add a regression test." -> "I recommend
    that you add a test for the regression.");
  - expectation -> "I think that" ("This should fix the error." -> "I think that this
    change will repair the error.");
  - a requirement or a correct value ("X should be Y", "no error should be raised") ->
    "must" ("No error should be raised." -> "The code must not give an error.").
- **Still owed:** the four hedge forms ("possibly", "I think that", "this is an
  indication that", "examine if" / "find if") and the "I" exception stay candidates.
  They are used in the 500-segment run and listed as owed (`ste/usage-notes.md`).

## 2026-11-01: STE scope: narration and agent output only (candidate, pending ratification)

Only the agent's narration and output are converted to STE100. Issue text and
tool-call `think` fields stay exactly as they are. Reason as stated: the model reasons
freely and writes its instructions and output in STE; issue text is user input and
stays natural.

Effects, until ratified:

- The STE rewriter kit holds narration segments only. Issue and `think` segments
  are not scored.
- In a converted example, issue text and `think` fields stay byte-identical, like
  tool output already does. `scripts/ste_convert.py` still segments them; it changes
  when this is ratified.
- The 2026-11-01 rounds 1 and 2 scored issue and `think` segments too. Their results
  for those kinds are kept as a record and are not part of the rewriter choice.

## 2026-11-01: logical operators and SQL keywords in capitals are technical names

In prose, a logical operator or an SQL keyword is written in capitals and is a technical
name: AND, OR, NOT, XOR, TRUE, FALSE, NULL; SELECT, JOIN, DROP TABLE and the other
keywords in `ste/technical-names.toml`. The lowercase words keep their approved STE100
meanings, so the 2026-10-31 boolean ruling stands for the conjunctions: "If the file is
open and the lock is free" is plain prose, while "The filter uses AND" names the
operator. A technical name is not a verb ("Use SELECT to get the rows", not "select the
rows"), so the SQL verb rulings are needed only where text uses those words as verbs.
GRANT and REVOKE wait on the permission-scope ruling.

Capitals mean a technical name only for a listed word, or for a word that is not in
the dictionary (an acronym such as PPM or AWS), or for capitals copied from the source
text. Any other dictionary word in capitals fails the checker: the pilot passed "All
tests GO" and "OPERATE" because every all-capitals word counted as a technical name.

## 2026-10-31: keep Unsloth; its mamba-ssm file patch is a known modification

Importing Unsloth rewrites one installed mamba-ssm file (`docs/environment.md`, Known
gaps). The operator keeps Unsloth: the trainer is built on it, and the 32K LoRA step
fits with its gradient checkpointing. The modification is listed in
`config/known-modified-files.toml`, and the lock stage now hashes every installed file
against its RECORD entry, so any other change to a library file fails setup.

## 2026-10-31: STE100 technical verbs, SQL verbs and boolean names (candidate)

Rulings for the candidate scheme file `ste/ste100-scheme.candidate.json`
(`ste100-scheme/1` shape). Every entry stays candidate and unratified. The base is
WeaverAgent's verb dictionary v0.6, which this repository reads and does not modify.

Technical verbs:

- **run**: provisional. Sense: to execute a program, a test, or a command. Condition:
  execute must not already be an approved STE100 verb. If it is, stop and report, and do
  not admit run.
- **commit**: admitted. One sense: to make a set of changes permanent in a repository or
  a database. It covers both Git and SQL, since Git is a store of changes.
- **merge**: to combine branches, or to combine changes into a store. Whether SQL MERGE
  is the same act under this sense is to be checked and reported.
- **push**: to send changes to a remote repository.

SQL verbs, candidate set: select, insert, update, delete, join, create, drop, alter,
rollback. Add grant and revoke only if permission work is in scope; ask first.

Boolean terms get no special handling. and, or, not keep their approved STE100
meanings in prose. Inside code they are operators and are not checked. Deferred to the
conditions grammar under O02-1.

Synonym check before anything is admitted. For each new verb, search the STE100
approved-word list (the operator's local copy, path in `.env` as
`WEAVER_TRAIN_STE100_SOURCE`, nothing committed) and the existing dictionary for a word
with the same meaning. Report each verb as one of:

1. no overlap: admit;
2. an exact approved match exists: use the approved word, do not admit;
3. a near-synonym or shared meaning: list it, and the operator rules.

Also flag any new verb that is itself an approved everyday word, and say whether its
approved meaning fits the SQL sense. Flag rollback against git revert.

Owed by the operator, not decided here: the sentence limit (20 for all emissions, or 20
for instructions and 25 for descriptions).

## 2026-10-31: the data pipeline is the selection evaluation

The pipeline the operator laid out decides which training data is used: candidates
from NVIDIA's own sets are filtered against the benchmark snapshots
(`scripts/contamination.py`), rewritten to STE100 by the model itself, and checked. A
set enters training only through that evaluation.

Access and download limits, as ruled:

- `nvidia/Nemotron-SWE-v1` is downloaded first (done; 0 contamination hits against both
  snapshots).
- Gated pretraining sets: hold. Do not request access.
- The 2026 SFT sets (SFT-SWE-v2, SFT-SWE-v3, SFT-OpenCode-v1) are candidates:
  inventoried, not downloaded.
- Competitive-programming and math sets wait.
- Stop and ask before any download over 500 GB.
- The STE pilot stops after its first run and reports; no scale-up without the
  operator's go.

## 2026-10-31: vLLM in its own environment

The rewriting step serves the model with vLLM from a separate environment
(`vllm-serve/`, own `pyproject.toml`, `uv.lock` and `.venv`), so vLLM's torch and
transformers pins never touch the training environment's verified builds.

## 2026-10-31: Nemotron 3 Nano 30B only; Granite dropped

Historical scope: the [2026-11-05 ruling][granite-series] later added dense Granite 4.2 30B.
The retired Granite 4.0 hybrid below remains retired.

weaver-train now targets `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` only.
`ibm-granite/granite-4.0-h-small` is dropped from active configs and tests. Its bf16
weights and their manifest stay on disk, unchanged.

Reasoning:

- **Provenance.** NVIDIA publishes Nemotron's training data sources
  (`docs/nemotron-provenance.md`). That gives a basis for contamination checks and for
  judging what extra training the model needs.
- **Established methods only.** Standard LoRA on attention plus Mamba `in_proj`, the
  configuration the smoke test passed at 32K. No expert adapters and no
  `target_parameters` experiments.
- **Training data stays close to NVIDIA's own sets**, since the model was built on them.

This also settles the open Granite items: its Mamba LoRA coverage under Unsloth and its
32K memory limit no longer need a decision.

## 2026-10-31: the Rust snapshot is delta-only

`multi-swe-bench-rust-2026-10-31` predates the model's cutoffs, so its absolute scores
are not evidence of capability. Only the trained-minus-untrained difference is read,
since both runs share the same contamination (`docs/benchmarks.md`).

## 2026-10-31: per-layer device pin for split models

Split models get `pin_layer_devices`, a forward pre-hook per decoder layer, rather
than a library patch. It works around one unguarded mamba-ssm Triton launch
(`docs/environment.md`, Known gaps).
