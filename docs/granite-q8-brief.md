# Brief: our own Granite 4.2 30B Q8_0, step one

**Date:** 2026-12-12. **Parent:** `docs/decisions.md`, entry of 2026-12-12.

Clause names, file paths, keys and code spans are technical names.

## Purpose

The next loop agent uses a Q8_0 copy of Granite 4.2 30B, not the bf16 weights.
Q8_0 gives more memory room and a larger context window.
This repository makes that Q8_0 itself, so the provenance chain is complete.
The chain starts at IBM's signed safetensors.
Each step records its input digests, tool versions and settings.

Step one makes the Q8_0 and checks it. Later steps train two adapters in bf16 with Unsloth.
These are the STE rewriter adapter and a new classifier adapter.
Each adapter becomes a llama.cpp LoRA, which is applied over the single Q8_0.
Step one does not include adapter training, classifier data, a CUDA load check or a loop procedure.

## Clauses

**Q8-INPUT.** The input is `ibm-granite/granite-4.2-30b` at revision `9e668ce1c538387ef24d3644e9b0606647762636`.
Verify the full tree against `manifests/models/granite-4.2-30b.json` before and after each procedure.
The converter reads the reference tree directly. Do not load and save the model again before conversion.
The reference files stay read-only.

**Q8-SIGN.** Verify `model.sig` with the `model-signing` tool before conversion.
Check it against the pinned signer identity and identity provider in `config/gguf-q8.toml`.
The pinned identity must come from an IBM statement, not from the signature bundle.
Record the tool version, the command, the result and the identity in the record.
Stop if the verification fails or if no identity is pinned.

**Q8-TOOLS.** The converter is llama.cpp's own `convert_hf_to_gguf.py` with its `gguf-py`.
Use upstream `ggml-org/llama.cpp` at commit `e21cdc11a0461d8b0cbd28cc356d993bf6be7282` (tag `b8783`).
That is the commit the SPU loads.
Install the converter in its own environment from that commit's requirements file.
Build the CPU binaries from source at the same commit with GCC 15.
Do not use prebuilt binaries or Unsloth's GGUF export for this step.
Record the commit, the file hashes, the environment freeze and the compiler versions.

**Q8-CONVERT.** Run the converter once with `--outtype q8_0`, with no importance matrix.
Write to a new directory outside the reference tree.
Every converter line at WARNING or ERROR level stops the procedure, unless `config/gguf-q8.toml` lists its exact text together with the exact line that must follow it.
Do not retry, change the output type or skip a tensor after a failure.

**Q8-CHECK.** Check the GGUF file on the CPU:
- The architecture, block count, scales, rope base and context length agree with the reference `config.json`.
- The BOS, EOS, UNK and padding IDs agree with the reference tokenizer files and the pins.
- The chat template hash is recorded and compared with the reference template.
- Each reference weight has exactly one GGUF tensor. The tensor count is the same on both sides.
- Each Q8_0 tensor is byte-equal to the reference quantization of the reference tensor.
- Each dequantized Q8_0 tensor is within the Q8_0 error bound of the reference tensor. This bound uses an independent calculation.
- Norms and other float tensors are equal to the reference values.

**Q8-LOAD.** Load the file with `llama-server` from the same commit, on the CPU only.
Use greedy decoding on the fixed prompts in `config/gguf-q8.toml`, with thinking off.
Send the prompt token IDs from the reference tokenizer.
Also compare llama.cpp's own tokenization of each prompt with the reference IDs.
Record the output, the token rate and the top five token probabilities at each position.

**Q8-AGREE.** The agreement check is part of step one. It has its own table.
Run the bf16 model on the `python-hf` engine, with teacher forcing on each llama.cpp output sequence.
Report top-1 agreement, top-5 overlap and the first divergence for each prompt.
Do not pool these results with any other engine's results.

**Q8-CROSS.** If disk space permits, also convert to bf16, then quantize with `llama-quantize` to Q8_0.
Report whether the tensor data agrees with the direct Q8_0. Do not assume that it agrees.

**Q8-RECORD.** The record has the engine label `llama-cpp-gguf`.
It names the converter commit and the SPU's llama-cpp-rs revisions:
`ecce255b` at the 2026-11-08 conversion and `bebe55d6` at hand-off.
It has no host names or box paths.
Commit the output tree manifest to `manifests/derived/`.

**Q8-ORDER.** First this brief and the decisions entry. Then the code, its CPU test on a tiny Granite stand-in, review and a draft PR.
The real conversion starts only from the merged commit.

## Open items

- **Ruled: RoPE line.** `WARNING:hf-to-gguf:Unknown RoPE type: default` is exempt by its exact text, only when the next line is exactly `INFO:hf-to-gguf:gguf: rope scaling type = NONE`.
  Any other warning still stops the conversion.
- **OPEN: signer identity.** IBM's signing page for Granite 4.2 and earlier names `granite.preview@ibm.com`.
  The certificate in this revision's `model.sig` names `Granite-sign@ibm.com`.
  Both use the identity provider `https://sigstore.verify.ibm.com/oauth2`.
  The identity in `config/gguf-q8.toml` stays empty until the operator picks.
  A diagnostic run on 2026-12-12 used `model-signing` 1.1.1 with `certifi` and `pyOpenSSL` added.
  With `Granite-sign@ibm.com`, the verification succeeded. With `granite.preview@ibm.com`, it failed with a mismatch of the certificate SAN.
  That run was a measurement outside the procedure. It is not a procedure result.
- **Ruled: signing packages.** `model-signing` 1.1.1 imports `certifi` and `pyOpenSSL` without declaring them, so `extra_packages` pins `certifi==2026.11.20` and `pyOpenSSL==26.5.1`.
- **Ruled: STE build.** The STE adapter retrains on the frozen Granite R1 build (`train.jsonl` `e25a70cb`). There is no rebuild.
- The classifier training data needs a discussion with the operator before any work starts.
