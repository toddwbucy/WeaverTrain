# Brief: measure our Granite Q8_0 on CUDA (s80)

**Date:** 2026-12-12. **Parent:** `docs/decisions.md`, entry "measure the sealed Q8_0 on CUDA (s80)".

Clause names, file paths, keys and code spans are technical names.

## Purpose

Step one made our own Q8_0 of Granite 4.2 30B and sealed it ([report](../reports/2026-12-12-granite-q8.md)).
This step measures that file on the GPUs the loop agent uses:
- the largest context window on one A6000 and on two;
- the decode speed at fixed context lengths;
- a comparison with the unquantized model, which is the bf16 GGUF.

All results use the engine label `llama-cpp-gguf`.
They are never pooled with `python-hf` results.
The speed numbers measure this build, this driver and these cards. They are not properties of the model.

This step trains no adapter and changes no model file.
The only new artifact is the sealed bf16 reference. It is made from a file that already exists, and nothing is converted again.

## Clauses

**QM-TOOLS.** Build `llama-server` and `llama-perplexity` with CUDA from llama.cpp at `e21cdc11a0461d8b0cbd28cc356d993bf6be7282`.
This is the commit of step one and of the SPU.
- Build in a new build directory, from a checkout that is clean and at that commit.
- Set `NVCC_APPEND_FLAGS="-include cuda/iterator"` for the build command only, and patch no source file.
- Use GCC 15 as the host compiler, CUDA architecture 86, and the flags in `config/gguf-measure.toml`.
- Record the commit, the flags, the `nvcc` version, the CCCL version, the compilers, the driver, the GPUs and the binary hashes.

This build is not the SPU's build. CCCL 3.5.0 is outside the SPU's window.
Every record and report says so.

**QM-INPUT.** Before each command that reads a sealed file:
- verify the Q8_0 run directory against `manifests/derived/granite-4.2-30b-q8_0.json`;
- verify the bf16 reference against `manifests/derived/granite-4.2-30b-bf16.json`.

`toolchain` and `table` read no sealed file: one builds the tools, the other prints a stored
record. `seal-reference` verifies the Q8_0 run directory alone, since it makes the reference.

The files are read only. Nothing writes to a sealed directory.

**QM-REFERENCE.** `seal-reference` seals the bf16 GGUF from step one's cross check as a derived artifact.
It does not convert again.
- The file's sha256 must equal the `bf16_sha256` in the sealed Q8_0 record.
  The cross step must have completed with every tensor identical.
- The tensor check of step one runs on the file. Every BF16 and F32 tensor must equal the reference values after the same conversion.
  Metadata, pins, the chat template and the tensor count are checked as in Q8-CHECK, with `file_type` 32 (BF16).
- The file goes into a new directory in the derived store with its own record.
  The record names the reference input, the converter commit and the sealed Q8_0 run it came from.
- The directory is made read-only. Its tree manifest is committed as `manifests/derived/granite-4.2-30b-bf16.json`.

**QM-SERVER.** Every server run uses the same settings:
- all layers on the GPUs;
- `--fit off`, so that llama.cpp never shrinks the context or moves layers to the CPU;
- flash attention on, one slot, seed 0;
- an f16 KV cache;
- GPUs selected by PCI bus.

One card is GPU 0 with `--split-mode none`. Two cards are GPUs 0 and 1 with `--split-mode layer`.
The server log must show every layer offloaded. Otherwise the run stops.

**QM-FIT.** The fit is measured for three series: the Q8_0 on one card, the Q8_0 on two cards and the bf16 on two cards.
For each series, find the largest context window, on a grid of 1,024 tokens from 4,096 up to the model's trained context of 131,072:
- **Probe the maximum first.** Then bisect between the largest size that loads and the smallest that does not.
  A probe passes when the server loads and completes a short prefill.
- **Count only memory failures as a "no".** A probe that fails for any other reason stops the run.
- **Confirm the result.** Run one full prefill that fills the found window.
  If that prefill fails, the step fails and the result is reported as it stands. There is no stepping down and no retry.
- **Do not go past 131,072.** That would need RoPE scaling, which the model does not declare.

Record each probe's size, result, buffer sizes and the GPU memory in use.

**QM-SPEED.** For each series, measure at 4,096, 16,384, 32,768 and 65,536 tokens, and at its measured maximum.
Measure only the sizes that fit.
- Fill the window with the fixed text (QM-TEXT), then generate 256 tokens greedily with end-of-text ignored.
- Repeat 3 times per point. Record the median, the minimum and the maximum of prefill and decode tokens per second.
- The figures are the server's own timings.

**QM-COMPARE.** Compare the Q8_0 with the bf16 reference, both on two cards:
- **Prompts.** Use the 3 step-one prompts with reference token IDs, generating 64 tokens greedily with the top 5 at each step.
  Record identical tokens, the first divergence, the top-5 overlap before it, and both files' two top candidates at the divergence.
- **Long context.** Fill 32,768 tokens with the fixed text, then generate 64 tokens greedily. Compare as for the prompts.
- **Perplexity.** Run `llama-perplexity` with context 4,096 on the fixed text, for both files.

**QM-TEXT.** The fixed text is this repository's own documents, read at the run commit.
- The files are listed in `config/gguf-measure.toml` and joined in that order. The record gives each file's sha256 and the joined text's sha256.
- A long window repeats the joined text, and the record says so.
- No dataset is downloaded.

**QM-RECORD.** The measurement run directory holds:
- a record with the engine label `llama-cpp-gguf`, the merged commit and the build identity;
- the input tree hashes;
- each step's results and the server logs.

The record holds no host names and no box paths.
`seal` checks every file against the record, makes the directory read-only, and commits its tree manifest as `manifests/measurements/granite-4.2-30b-s80.json`.
The measurement is not a model artifact. It makes no entry in the derived store.

**QM-REPORT.** The report gives the fit table first, then the speed table, then the comparison.
It states the CCCL caveat beside the first number.

**QM-ORDER.** The order of work is:
1. this brief and the decisions entry;
2. the code, with unit tests that need no GPU;
3. review and a draft PR.

The measurement runs only from merged commits, in this order:
1. `toolchain` and `seal-reference`, from the merged commit of this code.
2. A draft PR with the new `manifests/derived/granite-4.2-30b-bf16.json` and the result of `seal-reference`. The operator merges it.
3. `fit`, `speed`, `compare` and `seal`, all from that new merged commit. The run records it.
4. A draft report PR with `manifests/measurements/granite-4.2-30b-s80.json` and the report.
A failure stops the run. Nothing is retried without the Planner's word.
