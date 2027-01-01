"""Q8 step one: the GGUF producer, its checks and the llama-cpp-gguf record.

Unit tests need nothing beyond the training environment. The integration tests run
the real pinned converter and llama-server on a tiny random Granite that carries the
reference tokenizer files, so they also prove that the pinned converter recognises
Granite 4.2's tokenizer. They are skipped, with the reason, when the toolchain
(WEAVER_TRAIN_GGUF_TOOLCHAIN) or the reference tokenizer files are absent.
"""

from __future__ import annotations

import json
import os
import subprocess
import shutil
from pathlib import Path

import numpy as np
import pytest

import gguf_check as gc
import quantize_gguf as qg
from weaver_train import manifest as mf

ROPE = "WARNING:hf-to-gguf:Unknown RoPE type: default"
ROPE_NEXT = "INFO:hf-to-gguf:gguf: rope scaling type = NONE"
ROPE_RULE = {"line": ROPE, "next": ROPE_NEXT}
SIGNER = "Granite-sign@ibm.com"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "vocab.json", "merges.txt", "chat_template.jinja")


def derived_record(**changes) -> dict:
    record = {"schema": mf.DERIVED_SCHEMA, "engine": mf.GGUF_ENGINE, "kind": "gguf-model",
              "input": {"name": "granite-4.2-30b", "tree_hash": "a" * 64},
              "converter": {"repository": "https://github.com/ggml-org/llama.cpp", "commit": "b" * 40},
              "steps": {"convert": {"output": {"file": "x.gguf"}}}}
    record.update(changes)
    return record


# ----------------------------------------------------------------- engine label


def test_derived_record_uses_the_gguf_engine_only():
    mf.validate_derived_record(derived_record())
    with pytest.raises(mf.ManifestError, match="llama-cpp-gguf"):
        mf.validate_derived_record(derived_record(engine=mf.ENGINE))


def test_run_records_refuse_the_gguf_engine():
    rec = mf.RunRecord(kind="bench", model={"name": "m", "tree_hash": "a" * 64}, seed=0,
                       snapshot={"name": "s", "tree_hash": "b" * 64}, engine=mf.GGUF_ENGINE)
    with pytest.raises(mf.ManifestError, match="python-hf"):
        rec.validate()


def test_derived_record_refuses_box_paths_and_short_pins():
    with pytest.raises(mf.ManifestError, match="absolute paths"):
        mf.validate_derived_record(derived_record(steps={"convert": {"log": "/opt/example/convert.log"}}))
    with pytest.raises(mf.ManifestError, match="40-hex"):
        mf.validate_derived_record(derived_record(converter={"repository": "r", "commit": "e21cdc11"}))


def test_config_pins_the_spu_commit_and_the_rulings():
    cfg = qg.load_config()
    assert cfg["engine"] == mf.GGUF_ENGINE
    assert cfg["converter"]["commit"] == "e21cdc11a0461d8b0cbd28cc356d993bf6be7282"
    assert cfg["converter"]["outtype"] == "q8_0"
    assert cfg["spu"]["llama_cpp_rs_at_2026_11_08"].startswith("ecce255b")
    assert cfg["spu"]["llama_cpp_rs_at_handoff"].startswith("bebe55d6")
    # Ruled 2026-12-12: the RoPE line only, by exact text and next line; the two packages.
    assert cfg["converter"]["allowed_warnings"] == [ROPE_RULE]
    assert cfg["signing"]["extra_packages"] == ["certifi==2026.11.20", "pyOpenSSL==26.5.1"]
    # Ruled 2026-12-12: IBM's signer for this repository at this revision only.
    assert cfg["signing"]["identity"] == SIGNER
    assert cfg["signing"]["identity_provider"] == "https://sigstore.verify.ibm.com/oauth2"
    assert cfg["signing"]["repository"] == "ibm-granite/granite-4.2-30b"
    assert cfg["signing"]["revision"] == "9e668ce1c538387ef24d3644e9b0606647762636"
    assert qg.model_source(cfg) == {"repo_id": cfg["signing"]["repository"],
                                    "revision": cfg["signing"]["revision"]}


# ----------------------------------------------------------------- stop rules


def test_converter_warnings_stop_unless_exactly_allowed():
    other = "WARNING:gguf.vocab:something else"
    log = ("INFO:hf-to-gguf:Loading model\n"
           f"{ROPE}\n{ROPE_NEXT}\n"
           "Writing:  10%|#  | 1.0G/10.0G [00:01<00:09, 1.0Gbyte/s]"
           "\rWriting: 100%|###| 10.0G/10.0G [00:10<00:00, 1.0Gbyte/s]\n"
           f"{other}\n")
    assert qg.stopping_lines(log, []) == [ROPE, other]
    assert qg.stopping_lines(log, [ROPE_RULE]) == [other]  # a different warning still stops
    assert qg.exempted_lines(log, [ROPE_RULE]) == [ROPE]
    # Exact text only: a changed line, or a different next line, is not exempt.
    assert qg.stopping_lines(log, [{"line": ROPE + " ", "next": ROPE_NEXT}]) == [ROPE, other]
    scaled = log.replace(ROPE_NEXT, "INFO:hf-to-gguf:gguf: rope scaling type = LINEAR")
    assert qg.stopping_lines(scaled, [ROPE_RULE]) == [ROPE, other]
    assert qg.stopping_lines(f"{ROPE}\n", [ROPE_RULE]) == [ROPE]  # no next line
    assert qg.stopping_lines("Traceback (most recent call last):\nERROR:x:y\n", []) == [
        "Traceback (most recent call last):", "ERROR:x:y"]
    py = ("/v/lib/torch/serialization.py:12: UserWarning: something\n"
          "x.py:3: RuntimeWarning: overflow encountered\nValueError: bad\n"
          "INFO:hf-to-gguf:blk.0.attn_q.weight, torch.bfloat16 --> Q8_0\n")
    assert len(qg.stopping_lines(py, [])) == 3


def test_stop_rule_fails_closed_on_unprefixed_warnings():
    """Review round 2, finding 2: warnings that do not start with WARNING: still stop."""
    bar = "Writing:  50%|#####     | 5.0G/10.0G [00:05<00:05, 1.0Gbyte/s]"
    cases = {
        # transformers' own handler prints the bare message, with no level prefix
        "bare transformers": "Special tokens have been added in the vocabulary, make sure the "
                             "associated word embeddings are fine-tuned or trained.",
        # a native library's own log line
        "native": "sentencepiece_processor.cc(1102) LOG(WARNING) Something is unusual",
        # a logger line written while a progress bar is open lands on the bar's segment
        "after a bar": bar + "WARNING:hf-to-gguf:something late",
        "level inside an INFO line": "INFO:hf-to-gguf:note ERROR: inside",
    }
    for label, line in cases.items():
        log = f"INFO:hf-to-gguf:Loading model\n{line}\n{bar}\n"
        assert qg.stopping_lines(log, [ROPE_RULE]) == [line], label
    assert qg.stopping_lines(f"INFO:hf-to-gguf:ok\n{bar}\n\n   \nDEBUG:x:y\n", []) == []


def test_exemption_matches_raw_lines_exactly():
    """Review round 2, finding 14: no stripping, and a blank line is a line."""
    good = f"{ROPE}\n{ROPE_NEXT}\n"
    assert qg.stopping_lines(good, [ROPE_RULE]) == []
    for label, log in {"leading space": f" {ROPE}\n{ROPE_NEXT}\n",
                       "trailing space": f"{ROPE} \n{ROPE_NEXT}\n",
                       "blank line between": f"{ROPE}\n\n{ROPE_NEXT}\n",
                       "carriage return between": f"{ROPE}\r\r{ROPE_NEXT}\n",
                       "next line with a trailing space": f"{ROPE}\n{ROPE_NEXT} \n"}.items():
        assert qg.stopping_lines(log, [ROPE_RULE]), label


def test_template_echo_passes_only_when_it_equals_the_reference():
    template = "{%- if x -%}\nline two\n\n{%- endif %}\n"
    echo = qg.TEMPLATE_ECHO + template + "\nINFO:gguf.gguf_writer:Writing\n"
    assert qg.stopping_lines(echo, [], template) == []
    # No reference template, or an echo that differs: every continuation line is unexplained.
    assert qg.stopping_lines(echo, [], None) == ["line two", "{%- endif %}"]
    changed = echo.replace("line two", "line 2")
    assert qg.stopping_lines(changed, [], template) == ["line 2", "{%- endif %}"]


def test_failure_text_loses_box_paths():
    text = 'File "/opt/example/venv/lib/site.py", line 3 | open /var/example/b.gguf: no'
    assert "/opt" not in qg.scrub(text) and "/var" not in qg.scrub(text)
    assert qg.scrub("<model> --outfile x.gguf") == "<model> --outfile x.gguf"
    assert qg.scrub("see https://example.com/a/b") == "see https://example.com/a/b"
    record = derived_record(steps={"convert": {"error": qg.scrub(text)}})
    mf.validate_derived_record(record)


def test_validator_finds_a_path_inside_a_string():
    """Review round 2, finding 13: a box path in the middle of a string is refused."""
    for text in ("gguf imported from /opt/x/gguf/__init__.py, not from the pinned checkout",
                 "gguf @ file:///opt/x/gguf-py"):
        with pytest.raises(mf.ManifestError, match="absolute path"):
            mf.validate_derived_record(derived_record(steps={"structure": {"problems": [text]}}))
        mf.validate_derived_record(derived_record(steps={"structure": {"problems": [qg.scrub(text)]}}))
    for fine in ("10.0G/10.0G", "<model>/model.sig", "https://example.com/a/b", "a/b", "1 / 2"):
        mf.validate_derived_record(derived_record(steps={"x": {"note": fine}}))


def test_subprocesses_inherit_no_stray_variables(monkeypatch):
    monkeypatch.setenv("HF_HUB_ENABLE_HF_TRANSFER", "1")
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    env = qg.cpu_env()
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in env and "PYTHONPATH" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "" and "PATH" in env


def test_a_hung_subprocess_is_a_failure(tmp_path):
    """Review round 2, finding 17."""
    with pytest.raises(qg.QuantizeError, match="timed out after 0.5 s"):
        qg.run(["sleep", "30"], timeout=0.5, check=False)


def test_signature_step_refuses_without_a_pinned_identity(tmp_path):
    cfg = qg.load_config()
    cfg["signing"]["identity"] = ""
    with pytest.raises(qg.QuantizeError, match="no signer identity"):
        qg.signature_command(cfg, tmp_path, tmp_path)


def test_signature_failure_stops_and_is_recorded(tmp_path, monkeypatch):
    cfg = qg.load_config()
    cfg["signing"]["identity"] = "someone@example.com"
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.sig").write_text("{}")
    cmd = qg.signature_command(cfg, tmp_path, model)
    assert cmd[-5:] == ["--identity", "someone@example.com", "--identity_provider",
                        cfg["signing"]["identity_provider"], model]
    assert cmd.count("--ignore-paths") == len(cfg["signing"]["ignore_paths"])

    class Proc:
        returncode = 1
        stdout = "Signature verification failed: identity mismatch\n"

    monkeypatch.setattr(qg, "run", lambda *a, **k: Proc())
    with pytest.raises(qg.QuantizeError, match="did not verify.*identity mismatch"):
        qg.verify_signature(cfg, tmp_path, model, tmp_path / "sig.log")


def test_signature_result_records_the_command_without_box_paths(tmp_path, monkeypatch):
    cfg = qg.load_config()
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.sig").write_text("{}")

    class Proc:
        returncode = 0
        stdout = "Verification succeeded\n"

    monkeypatch.setattr(qg, "run", lambda *a, **k: Proc())
    result = qg.verify_signature(cfg, tmp_path, model, tmp_path / "sig.log")
    assert result["command"][1:6] == ["-I", "-m", "model_signing", "verify", "sigstore"]
    assert result["command"][6:8] == ["--signature", "<model>/model.sig"]
    assert result["command"][-1] == "<model>" and "<model>/.cache" in result["command"]
    assert not any(c.startswith("/") for c in result["command"])
    mf.validate_derived_record(derived_record(steps={"signature": result}))


def test_signer_is_trusted_only_for_the_pinned_revision(tmp_path, monkeypatch):
    cfg = qg.load_config()
    monkeypatch.setattr(qg, "run", lambda *a, **k: pytest.fail("the verifier must not run"))
    monkeypatch.setattr(qg, "model_source", lambda c: {
        "repo_id": "ibm-granite/granite-4.2-30b", "revision": "0" * 40})
    with pytest.raises(qg.QuantizeError, match="pinned for ibm-granite/granite-4.2-30b@9e668ce1"):
        qg.verify_signature(cfg, tmp_path, tmp_path, tmp_path / "sig.log")


def test_a_file_in_the_model_tree_cannot_stand_in_for_the_verifier(tmp_path, monkeypatch):
    """Review round 2, finding 1: a planted model_signing package in the tree is never
    imported, so it cannot report success."""
    import sys

    root = tmp_path / "toolchain"
    (root / "venv-signing" / "bin").mkdir(parents=True)
    (root / "venv-signing" / "bin" / "python").symlink_to(sys.executable)
    model = tmp_path / "model"
    planted = model / "model_signing"
    planted.mkdir(parents=True)
    (model / "model.sig").write_text("{}")
    marker = tmp_path / "planted-ran"
    (planted / "__init__.py").write_text("")
    (planted / "__main__.py").write_text(f"open({str(marker)!r}, 'w').close()\nraise SystemExit(0)\n")
    cfg = qg.load_config()
    with pytest.raises(qg.QuantizeError, match="did not verify"):
        qg.verify_signature(cfg, root, model, tmp_path / "sig.log")
    assert not marker.exists()
    # A relative model path is resolved before the verifier leaves for its neutral directory.
    monkeypatch.chdir(tmp_path)
    seen = []

    class Proc:
        returncode = 0
        stdout = "Verification succeeded\n"

    monkeypatch.setattr(qg, "run", lambda cmd, **k: seen.append(cmd) or Proc())
    qg.verify_signature(cfg, root, Path("model"), tmp_path / "sig2.log")
    assert Path(seen[0][-1]).is_absolute() and Path(seen[0][-1]) == model.resolve()
    assert not (model / "model_signing" / "__pycache__").exists()


def signing_python():
    """The toolchain's signing environment, if it is built with its pinned packages."""
    root = os.environ.get("WEAVER_TRAIN_GGUF_TOOLCHAIN")
    py = qg.venv_python(qg.tool_paths(Path(root))["signing_venv"]) if root else None
    if py is None or not py.exists() or subprocess.run(
            [py, "-I", "-c", "import model_signing._signing.sign_certificate"],
            capture_output=True).returncode != 0:
        pytest.skip("no signing environment with model-signing and its pinned packages")
    return py


@pytest.mark.parametrize("identity, verified", [(SIGNER, True), ("granite.preview@ibm.com", False)])
def test_real_model_sig_verifies_only_as_the_pinned_signer(identity, verified, tmp_path):
    """IBM's real model.sig: the pinned signer verifies, and another identity is refused."""
    signing_python()
    cfg = qg.load_config()
    store = os.environ.get("WEAVER_TRAIN_MODEL_STORE")
    m = mf.load_tree(qg.REPO / "manifests" / "models" / f"{cfg['model']}.json")
    model_dir = Path(store) / m.local_dir_name if store else None
    if model_dir is None or not (model_dir / "model.sig").is_file():
        pytest.skip("the reference tree with model.sig is not in WEAVER_TRAIN_MODEL_STORE")
    cfg["signing"]["identity"] = identity
    root = Path(os.environ["WEAVER_TRAIN_GGUF_TOOLCHAIN"])
    if verified:
        assert qg.verify_signature(cfg, root, Path(model_dir), tmp_path / "sig.log")["verified"]
    else:
        with pytest.raises(qg.QuantizeError, match="did not verify.*SANs do not match"):
            qg.verify_signature(cfg, root, Path(model_dir), tmp_path / "sig.log")


# ----------------------------------------------------------------- checker units


def test_template_comes_from_either_reference_source(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "T"}))
    import hashlib

    assert qg.reference_template_sha256(tmp_path) == hashlib.sha256(b"T").hexdigest()
    (tmp_path / "tokenizer_config.json").write_text("{}")
    assert qg.reference_template_sha256(tmp_path) is None


def test_safetensors_reader_widens_bf16_exactly(tmp_path):
    import torch
    from safetensors.torch import save_file

    t = torch.randn(8, 64).to(torch.bfloat16)
    save_file({"w": t}, str(tmp_path / "model.safetensors"))
    ref = gc.reference_index(tmp_path)
    got = gc.read_reference(ref["w"])
    assert got.dtype == np.float32 and np.array_equal(got, t.float().numpy())


def test_permute_interleaves_rotary_halves():
    w = np.arange(8, dtype=np.float32).reshape(8, 1)  # two heads of four rows
    assert gc.permute(w, 2).reshape(-1).tolist() == [0, 2, 1, 3, 4, 6, 5, 7]


def test_name_table_covers_every_granite_weight():
    names = gc.expected_names(64)
    assert len(names) == 64 * 9 + 3 == 579
    assert len(set(names.values())) == len(names)


def reference_q8_0(x: np.ndarray) -> np.ndarray:
    """ggml's reference Q8_0 (ggml-quants.c), written here for the test."""
    blocks = x.astype(np.float32).reshape(-1, 32)
    d = np.abs(blocks).max(axis=1, keepdims=True) / np.float32(127)
    inv = np.where(d == 0, 0, 1 / np.where(d == 0, 1, d))
    v = blocks * inv
    q = np.sign(v) * np.floor(np.abs(v) + 0.5)
    return np.concatenate([d.astype(np.float16).view(np.uint8), q.astype(np.int8).view(np.uint8)], axis=1)


def test_q8_0_bound_accepts_a_correct_quantization_and_finds_faults():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((16, 64)) * 0.02).astype(np.float32)
    x[0, :32] = 0  # an all-zero block
    raw = reference_q8_0(x).reshape(-1)
    assert gc.q8_0_bound(x, raw)["ok"]

    value = raw.copy().reshape(-1, 34)
    value[3, 10] = np.uint8((int(value[3, 10]) + 3) % 256)
    assert gc.q8_0_bound(x, value.reshape(-1))["bad_values"] >= 1

    scale = raw.copy().reshape(-1, 34)
    scale[5, :2] = np.array([np.float16(1.0)]).view(np.uint8)
    result = gc.q8_0_bound(x, scale.reshape(-1))
    assert not result["ok"] and result["bad_scales"] == 1

    assert not gc.q8_0_bound(x[:8], raw)["ok"]  # block count differs


def test_q8_0_bound_refuses_a_scale_or_a_reference_value_that_is_no_number():
    """Every comparison with NaN is false, so "more than the limit" let such a block through."""
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((4, 64)) * 0.02).astype(np.float32)
    raw = reference_q8_0(x).reshape(-1)
    assert gc.q8_0_bound(x, raw)["ok"]
    for bad in (np.nan, np.inf, -np.inf):
        stored = raw.copy().reshape(-1, 34)
        stored[2, :2] = np.array([np.float16(bad)]).view(np.uint8)
        result = gc.q8_0_bound(x, stored.reshape(-1))
        assert not result["ok"] and result["bad_scales"] == 1, (bad, result)
        if np.isnan(bad):  # with an infinite scale the values' own limit is infinite: the scale count says it
            assert result["bad_values"] == 32, result
    broken = x.copy()
    broken[1, 5] = np.nan
    result = gc.q8_0_bound(broken, raw)
    assert not result["ok"] and result["bad_scales"] == 1 and result["bad_values"] == 32, result


class StubGguf:
    """gguf-py's Q8_0 entry point, backed by the reference quantizer above."""
    class GGMLQuantizationType:
        Q8_0 = "Q8_0"

    class quants:
        @staticmethod
        def quantize(x, qtype):
            assert qtype == "Q8_0"
            return reference_q8_0(x).reshape(x.shape[0], -1)


def test_q8_0_check_in_row_chunks_matches_one_pass_and_finds_late_faults():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((37, 96)) * 0.02).astype(np.float32)
    raw = reference_q8_0(x).reshape(-1)
    whole = gc.check_q8_0(StubGguf, x, raw, chunk_values=x.size)
    chunked = gc.check_q8_0(StubGguf, x, raw, chunk_values=5 * 96)  # 8 chunks, last one short
    assert whole["chunks"] == 1 and chunked["chunks"] == 8
    assert whole["bytes_equal"] and chunked["bytes_equal"]
    assert chunked["bound"] == whole["bound"] == gc.q8_0_bound(x, raw)

    late = raw.copy().reshape(-1, 34)
    late[-2, 20] = np.uint8((int(late[-2, 20]) + 5) % 256)  # a block in the last chunk
    bad = gc.check_q8_0(StubGguf, x, late.reshape(-1), chunk_values=5 * 96)
    assert not bad["bytes_equal"] and bad["bound"]["bad_values"] >= 1 and not bad["bound"]["ok"]

    short = gc.check_q8_0(StubGguf, x, raw[:-34], chunk_values=5 * 96)
    assert not short["bytes_equal"] and "blocks in file" in short["bound"]["reason"]
    # A tensor that cannot be checked still gives a full bound result, so the report is written.
    assert set(short["bound"]) == set(chunked["bound"]) | {"reason"}
    odd = gc.check_q8_0(StubGguf, x[:, :90], raw, chunk_values=5 * 96)
    assert not odd["bound"]["ok"] and "multiple of 32" in odd["bound"]["reason"]
    assert set(odd["bound"]) == set(short["bound"])


def test_metadata_floats_compare_at_float32():
    expected = {"granite.attention.scale": 0.0078125, "granite.rope.freq_base": 50000000.0,
                "general.architecture": "granite"}
    fields = {"granite.attention.scale": float(np.float32(0.0078125)),
              "granite.rope.freq_base": float(np.float32(5e7)), "general.architecture": "granite"}
    assert qg.metadata_problems(expected, fields) == []
    assert qg.metadata_problems({"granite.residual_scale": 1.0}, {"granite.residual_scale": 0.5})


def test_load_needs_n_probs_entries_at_every_position():
    """Review round 2, finding 15."""
    row = {"prompt": "p", "tokenizer_parity": True, "tokens": [7, 8],
           "top": [[[7, -0.1]] + [[i, -1.0] for i in range(4)], [[8, -0.2]] + [[i, -1.0] for i in range(4)]]}
    assert qg.load_problems([row], 5) == []
    short = dict(row, top=[row["top"][0], [[8, -0.2]]])
    assert any("want 5" in p for p in qg.load_problems([short], 5))


def test_a_value_missing_on_both_sides_is_a_problem():
    """Review round 2, finding 10."""
    assert not qg.same_value(None, None)
    assert qg.metadata_problems({"granite.rope.freq_base": None}, {}) != []


def test_agreement_rows():
    load = {"rows": [{"prompt": "p", "tokens": [5, 6, 7],
                      "top": [[[5, -0.1], [9, -2]], [[6, -0.1], [1, -3]], [[7, -0.2], [8, -1]]]}]}
    rows = qg.agreement_rows(load, [[[5, 9], [6, 2], [8, 7]]], [[5, 6, 8]], 2)
    (row,) = rows
    assert row["top1_agreement"] == pytest.approx(2 / 3)
    assert row["top5_overlap"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert row["first_divergence_teacher_forced"] == 2
    assert row["first_divergence_free_greedy"] == 2


# ----------------------------------------------------------------- integration


def toolchain_root() -> Path:
    root = os.environ.get("WEAVER_TRAIN_GGUF_TOOLCHAIN")
    if not root or not (Path(root) / "toolchain.json").is_file():
        pytest.skip("no Q8 toolchain (WEAVER_TRAIN_GGUF_TOOLCHAIN); run quantize_gguf.py toolchain")
    return Path(root)


def reference_tokenizer_dir() -> Path:
    cfg = qg.load_config()
    m = mf.load_tree(qg.REPO / "manifests" / "models" / f"{cfg['model']}.json")
    store = os.environ.get("WEAVER_TRAIN_MODEL_STORE")
    path = Path(store) / m.local_dir_name if store else None
    if path is None or not all((path / f).is_file() for f in TOKENIZER_FILES + ("config.json",)):
        pytest.skip("reference tokenizer files are not in WEAVER_TRAIN_MODEL_STORE")
    want = {f.path: f.sha256 for f in m.files}
    for name in TOKENIZER_FILES + ("config.json",):
        assert mf.sha256_file(path / name) == want[name], name
    return path


@pytest.fixture(scope="module")
def tool():
    root = toolchain_root()
    return root, qg.verify_toolchain(qg.load_config(), root)


@pytest.fixture(scope="module")
def tiny_granite_gguf(tmp_path_factory, tool):
    """A tiny random Granite with the reference tokenizer, converted to Q8_0 once."""
    import torch
    from transformers import GraniteConfig, GraniteForCausalLM

    root, _ = tool
    source = reference_tokenizer_dir()
    ref_config = json.loads((source / "config.json").read_text())
    work = tmp_path_factory.mktemp("tiny-granite-q8")
    model_dir = work / "model"
    model_dir.mkdir()
    for name in TOKENIZER_FILES:
        shutil.copyfile(source / name, model_dir / name)
    config = GraniteConfig(
        vocab_size=ref_config["vocab_size"], hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=4096, tie_word_embeddings=False,
        attention_multiplier=0.25, embedding_multiplier=1.0, residual_multiplier=1.0, logits_scaling=1.0,
        rms_norm_eps=ref_config["rms_norm_eps"],
        bos_token_id=ref_config["bos_token_id"], eos_token_id=ref_config["eos_token_id"],
        pad_token_id=ref_config["pad_token_id"])
    torch.manual_seed(0)
    GraniteForCausalLM(config).to(torch.bfloat16).save_pretrained(model_dir)
    manifest_path = work / "tiny.manifest.json"
    mf.build_tree(model_dir, "model", "tiny-granite-ibm-tokenizer").save(manifest_path)
    cfg = qg.load_config()
    out = work / "tiny-q8_0.gguf"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"  # a stray variable must not reach the converter
    try:
        cfg["converter"]["allowed_warnings"] = []
        conversion = qg.run_converter(cfg, root, model_dir, out, "q8_0", work / "convert.log")
    finally:
        os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    return {"root": root, "model_dir": model_dir, "manifest": manifest_path, "gguf": out,
            "conversion": conversion, "work": work, "cfg": cfg}


def test_pinned_converter_converts_granite_with_the_reference_tokenizer(tiny_granite_gguf):
    c = tiny_granite_gguf["conversion"]
    assert c["returncode"] == 0, c
    assert c["output"]["size"] > 0
    # Converted with nothing exempt: the only stopping line is the RoPE warning.
    assert c["stopping_lines"] == [ROPE]


def test_exact_exemption_clears_only_the_rope_line(tiny_granite_gguf):
    t = tiny_granite_gguf
    cfg = json.loads(json.dumps(t["cfg"]))
    cfg["converter"]["allowed_warnings"] = [ROPE_RULE]
    out = t["work"] / "tiny-q8_0-allowed.gguf"
    c = qg.run_converter(cfg, t["root"], t["model_dir"], out, "q8_0", t["work"] / "convert-allowed.log")
    assert c["returncode"] == 0 and c["stopping_lines"] == [] and c["allowed_seen"] == [ROPE]
    assert c["output"]["sha256"] == t["conversion"]["output"]["sha256"]  # deterministic


def test_tensor_and_metadata_check_passes(tiny_granite_gguf):
    t = tiny_granite_gguf
    result = qg.run_gguf_check(t["root"], t["gguf"], t["model_dir"], t["work"] / "check.json")
    assert result["ok"], result["problems"]
    assert result["checked"] == result["gguf_tensors"] == result["reference_tensors"] == 2 * 9 + 3
    assert set(result["types"]) == {"Q8_0", "F32"}
    assert all(r["bytes_equal"] and r["bound"]["ok"] for r in result["rows"] if r["type"] == "Q8_0")
    assert qg.check_structure(t["cfg"], result, t["model_dir"], pins=False) == []
    ids = {k: result["metadata"][k] for k in qg.pinned_ids(t["cfg"])}
    assert ids == qg.pinned_ids(t["cfg"])  # same tokenizer files, same IDs as the 30B pins


@pytest.fixture(scope="module")
def tiny_check(tiny_granite_gguf):
    t = tiny_granite_gguf
    result = qg.run_gguf_check(t["root"], t["gguf"], t["model_dir"], t["work"] / "check-base.json")
    cfg = json.loads(json.dumps(t["cfg"]))
    cfg["expect"]["tensors"] = 2 * 9 + 3
    assert qg.check_structure(cfg, result, t["model_dir"]) == []
    return cfg, result


@pytest.mark.parametrize("fault, change, expect", [
    ("template", lambda c, r: r.update(chat_template_sha256="0" * 64), "chat template"),
    ("token pin", lambda c, r: c["expect"].update(eos=1), "pin tokenizer.ggml.eos_token_id"),
    ("tensor count", lambda c, r: r.update(gguf_tensors=20), "tensor count 20"),
    ("tensor type", lambda c, r: r["types"].update(Q4_K=1), "unexpected tensor types"),
    ("checker problem", lambda c, r: r["problems"].append("GGUF tensor missing: x"), "GGUF tensor missing"),
    ("metadata", lambda c, r: r["metadata"].update({"granite.block_count": 3}), "granite.block_count"),
    ("metadata missing", lambda c, r: r["metadata"].pop("granite.rope.freq_base"), "rope.freq_base"),
])
def test_structure_check_finds_each_fault(tiny_check, tiny_granite_gguf, fault, change, expect):
    """Review round 2, finding 18: one fault at a time; each is found."""
    cfg, result = json.loads(json.dumps(tiny_check[0])), json.loads(json.dumps(tiny_check[1]))
    change(cfg, result)
    problems = qg.check_structure(cfg, result, tiny_granite_gguf["model_dir"])
    assert any(expect in p for p in problems), (fault, problems)


def test_structure_check_compares_the_architecture(tiny_check, tiny_granite_gguf, tmp_path):
    """Review round 2, finding 11."""
    cfg, result = tiny_check
    model = tmp_path / "model"
    shutil.copytree(tiny_granite_gguf["model_dir"], model)
    os.chmod(model, 0o755)
    (model / "config.json").chmod(0o644)
    config = json.loads((model / "config.json").read_text())
    config["architectures"] = ["LlamaForCausalLM"]
    (model / "config.json").write_text(json.dumps(config))
    assert any("architecture" in p for p in qg.check_structure(cfg, result, model))




def test_tensor_check_finds_missing_extra_and_float_faults(tiny_granite_gguf, monkeypatch):
    """Review round 2, finding 18: names on either side and the F32 branch."""
    t = tiny_granite_gguf
    gguf_py = t["root"] / "llama.cpp" / "gguf-py"
    names = gc.expected_names
    monkeypatch.setattr(gc, "expected_names", lambda n: {
        **{k: v for k, v in names(n).items() if v != "output.weight"}, "extra.weight": "extra.weight"})
    result = gc.run_check(t["gguf"], t["model_dir"], gguf_py, workers=2)
    assert "unmapped reference tensor: lm_head.weight" in result["problems"]
    assert "unexpected GGUF tensor: output.weight" in result["problems"]
    assert "reference tensor missing: extra.weight" in result["problems"]
    assert "GGUF tensor missing: extra.weight" in result["problems"]
    monkeypatch.setattr(gc, "expected_names", names)
    read = gc.read_reference

    def nudged(entry):
        values = read(entry)
        return values + np.float32(1e-3) if values.ndim == 1 else values

    monkeypatch.setattr(gc, "read_reference", nudged)
    result = gc.run_check(t["gguf"], t["model_dir"], gguf_py, workers=2)
    failed = [p for p in result["problems"] if p.startswith("tensor check failed")]
    assert failed and all("norm" in p for p in failed), failed


def test_cross_compare_finds_a_changed_tensor(tiny_granite_gguf, tmp_path):
    """Review round 2, finding 19: the Q8-CROSS comparison, same file and changed copy."""
    t = tiny_granite_gguf
    gguf_py = t["root"] / "llama.cpp" / "gguf-py"
    same = gc.run_compare(t["gguf"], t["gguf"], gguf_py)
    assert same["identical"] and same["identical_tensors"] == same["tensors_a"] == 21
    bad = tmp_path / "changed.gguf"
    shutil.copyfile(t["gguf"], bad)
    data = bytearray(bad.read_bytes())
    data[-200] ^= 0x01
    bad.write_bytes(bytes(data))
    diff = gc.run_compare(t["gguf"], bad, gguf_py)
    assert not diff["identical"] and len(diff["differences"]) == 1


def test_tensor_check_finds_a_changed_byte(tiny_granite_gguf):
    t = tiny_granite_gguf
    bad = t["work"] / "tampered.gguf"
    shutil.copyfile(t["gguf"], bad)
    data = bytearray(bad.read_bytes())
    data[-200] ^= 0x01
    bad.write_bytes(bytes(data))
    result = qg.run_gguf_check(t["root"], bad, t["model_dir"], t["work"] / "check-tampered.json")
    assert not result["ok"]
    assert any("tensor check failed" in p for p in result["problems"])


def test_cpu_load_and_greedy_generation(tiny_granite_gguf):
    t = tiny_granite_gguf
    cfg = json.loads(json.dumps(t["cfg"]))
    cfg["load"]["n_predict"] = 8
    result = qg.load_check(cfg, t["root"], t["gguf"], t["model_dir"], t["work"] / "server.log")
    assert result["ok"], result["problems"]
    for row in result["rows"]:
        assert row["tokenizer_parity"]
        assert 1 <= len(row["tokens"]) <= 8 and len(row["top"]) == len(row["tokens"])
    (t["work"] / "load.json").write_text(json.dumps(result))


@pytest.mark.gpu
def test_agreement_with_python_hf(tiny_granite_gguf):
    t = tiny_granite_gguf
    cfg = json.loads(json.dumps(t["cfg"]))
    cfg["load"]["n_predict"] = 8
    load = qg.load_check(cfg, t["root"], t["gguf"], t["model_dir"], t["work"] / "server-agree.log")
    tops, greedy, info = qg.hf_reference(t["model_dir"], t["manifest"], load, 5)
    rows = qg.agreement_rows(load, tops, greedy, 5)
    assert info["engine"] == mf.ENGINE and len(rows) == len(cfg["load"]["prompts"])
    for row in rows:
        assert row["positions"] == len(load["rows"][rows.index(row)]["tokens"])
        assert 0.0 <= row["top5_overlap"] <= 1.0


@pytest.fixture
def command_world(tiny_granite_gguf, tmp_path, monkeypatch):
    """The real commands on the tiny model. Only the clean-commit, signature and 30B
    manifest lookups are replaced; the converter, checker and server are real."""
    import argparse

    t = tiny_granite_gguf
    cfg = json.loads(json.dumps(t["cfg"]))
    cfg.update(name="tiny-granite-q8_0", _sha256="c" * 64)
    cfg["converter"]["allowed_warnings"] = [ROPE_RULE]
    cfg["expect"]["tensors"] = 2 * 9 + 3
    cfg["load"]["n_predict"] = 8
    commit = {"rev": "d" * 40, "dirty": False}
    tiny = mf.load_tree(t["manifest"])
    monkeypatch.setenv("WEAVER_TRAIN_GGUF_TOOLCHAIN", str(t["root"]))
    monkeypatch.setattr(qg, "clean_commit", lambda: commit)
    monkeypatch.setattr(qg, "verify_signature", lambda *a: {"verified": True, "identity": "test"})
    monkeypatch.setattr(qg, "model_identity", lambda c, d: {
        "name": tiny.name, "tree_hash": mf.require_tree(tiny, d), "manifest_sha256": "e" * 64})
    for path in t["model_dir"].iterdir():  # files read-only, directory not: as the real store
        path.chmod(path.stat().st_mode & ~0o222)
    t["model_dir"].chmod(0o755)
    run_dir = tmp_path / "run"
    ns = lambda **k: argparse.Namespace(model_dir=str(t["model_dir"]), **k)  # noqa: E731
    return cfg, run_dir, ns


def test_convert_and_check_commands_keep_a_valid_record(command_world):
    cfg, run_dir, ns = command_world
    assert qg.cmd_convert(cfg, ns(out=str(run_dir))) == 0
    assert qg.cmd_check(cfg, ns(run=str(run_dir), workers=2)) == 0
    record = qg.load_record(run_dir)
    assert record["engine"] == mf.GGUF_ENGINE and record["status"] == "started"
    assert {k for k, v in record["steps"].items() if v["status"] == "completed"} == {
        "input_read_only", "signature", "convert", "input_after_convert", "structure", "load",
        "input_after_check"}
    assert record["steps"]["convert"]["allowed_seen"] == [ROPE]
    assert record["converter"]["commit"] == cfg["converter"]["commit"]
    with pytest.raises(qg.QuantizeError, match="already completed.*not retried"):
        qg.cmd_check(cfg, ns(run=str(run_dir), workers=2))


def test_converter_warning_stops_the_convert_command(command_world):
    cfg, run_dir, ns = command_world
    cfg["converter"]["allowed_warnings"] = []
    with pytest.raises(qg.QuantizeError, match="Unknown RoPE type"):
        qg.cmd_convert(cfg, ns(out=str(run_dir)))
    record = qg.load_record(run_dir)
    assert record["status"] == "failed" and record["steps"]["convert"]["status"] == "failed"
    # A failed run is never retried or sealed.
    with pytest.raises(qg.QuantizeError, match="failed step"):
        qg.cmd_check(cfg, ns(run=str(run_dir), workers=2))
    with pytest.raises(qg.QuantizeError, match="failed step"):
        qg.step(run_dir, record, "structure").__enter__()


@pytest.mark.gpu
def test_agree_and_seal_commands(command_world, monkeypatch, tmp_path):
    cfg, run_dir, ns = command_world
    assert qg.cmd_convert(cfg, ns(out=str(run_dir))) == 0
    assert qg.cmd_check(cfg, ns(run=str(run_dir), workers=2)) == 0
    tiny_manifest = Path(ns().model_dir).parent / "tiny.manifest.json"
    monkeypatch.setattr(qg, "REPO", tmp_path / "repo")
    (tmp_path / "repo" / "manifests" / "models").mkdir(parents=True)
    shutil.copyfile(tiny_manifest, tmp_path / "repo" / "manifests" / "models" / f"{cfg['model']}.json")
    assert qg.cmd_agree(cfg, ns(run=str(run_dir))) == 0
    assert qg.cmd_seal(cfg, ns(run=str(run_dir))) == 0
    sealed = mf.load_tree(tmp_path / "repo" / "manifests" / "derived" / f"{cfg['name']}.json")
    assert mf.verify_tree(sealed, run_dir) == []
    assert qg.load_record(run_dir)["status"] == "completed"
    assert not os.access(run_dir / qg.RECORD, os.W_OK)


def test_convert_defaults_to_the_derived_store(command_world, monkeypatch, tmp_path):
    cfg, run_dir, ns = command_world
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setenv("WEAVER_TRAIN_DERIVED_STORE", str(store))
    assert qg.cmd_convert(cfg, ns(out=None)) == 0
    (made,) = store.iterdir()
    assert made.name.startswith(f"{cfg['name']}-") and qg.load_record(made)["status"] == "started"


def test_cross_without_disk_space_leaves_the_run_sealable(command_world, monkeypatch, tmp_path):
    cfg, run_dir, ns = command_world
    assert qg.cmd_convert(cfg, ns(out=str(run_dir))) == 0
    monkeypatch.setattr(qg.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10, 9, 1))
    with pytest.raises(qg.QuantizeError, match="Q8-CROSS: skipped"):
        qg.cmd_cross(cfg, ns(run=str(run_dir), work=str(tmp_path / "cross")))
    # Review round 2, finding 16: the skip is recorded, with the figures, and is no failure.
    record = qg.load_record(run_dir)
    skipped = record["steps"]["cross"]
    assert record["status"] == "started" and not (tmp_path / "cross").exists()
    assert skipped["status"] == "skipped" and skipped["free_bytes"] == 1 and skipped["needed_bytes"] > 1
    # A work directory under parents that do not exist yet is measured at the nearest one.
    deep = tmp_path / "new" / "sub" / "cross"
    with pytest.raises(qg.QuantizeError, match="Q8-CROSS: skipped"):
        qg.cmd_cross(cfg, ns(run=str(run_dir), work=str(deep)))
    assert qg.load_record(run_dir)["status"] == "started" and not (tmp_path / "new").exists()


def sealable(command_world, monkeypatch, tmp_path):
    cfg, run_dir, ns = command_world
    assert qg.cmd_convert(cfg, ns(out=str(run_dir))) == 0
    assert qg.cmd_check(cfg, ns(run=str(run_dir), workers=2)) == 0
    record = qg.load_record(run_dir)
    record["steps"]["agreement"] = {"status": "completed"}  # stand-in; agree is a GPU test
    qg.save_record(run_dir, record)
    monkeypatch.setattr(qg, "REPO", tmp_path / "repo")
    out, partial, retired = qg.seal_paths(cfg)
    out.parent.mkdir(parents=True)
    return cfg, run_dir, ns, out, partial, retired


def test_seal_checks_the_manifest_name_before_changing_the_record(command_world, monkeypatch, tmp_path):
    cfg, run_dir, ns, out, partial, retired = sealable(command_world, monkeypatch, tmp_path)
    out.write_text("{}")
    with pytest.raises(qg.QuantizeError, match="exists"):
        qg.cmd_seal(cfg, ns(run=str(run_dir)))
    assert qg.load_record(run_dir)["status"] == "started"
    out.unlink()
    retired.parent.mkdir(parents=True)
    retired.write_text("{}")
    with pytest.raises(qg.QuantizeError, match="retired"):
        qg.cmd_seal(cfg, ns(run=str(run_dir)))
    assert qg.load_record(run_dir)["status"] == "started"


def test_seal_refuses_unnamed_and_changed_files(command_world, monkeypatch, tmp_path):
    """Review round 2, finding 5."""
    cfg, run_dir, ns, out, partial, retired = sealable(command_world, monkeypatch, tmp_path)
    (run_dir / "provenance.json.tmp").write_text("left over")
    with pytest.raises(qg.QuantizeError, match="not named by the record: provenance.json.tmp"):
        qg.cmd_seal(cfg, ns(run=str(run_dir)))
    (run_dir / "provenance.json.tmp").unlink()
    with open(run_dir / "check.json", "a") as f:
        f.write(" ")
    with pytest.raises(qg.QuantizeError, match="changed after its step: check.json"):
        qg.cmd_seal(cfg, ns(run=str(run_dir)))
    assert qg.load_record(run_dir)["status"] == "started" and not out.exists()


def test_a_stopped_seal_finishes_on_a_second_call(command_world, monkeypatch, tmp_path):
    """Review round 2, finding 6: a stop after the run is read-only, before the manifest."""
    cfg, run_dir, ns, out, partial, retired = sealable(command_world, monkeypatch, tmp_path)
    save = mf.TreeManifest.save

    def stop(self, path):
        save(self, path)
        raise OSError("disk full")

    monkeypatch.setattr(mf.TreeManifest, "save", stop)
    with pytest.raises(OSError):
        qg.cmd_seal(cfg, ns(run=str(run_dir)))
    assert partial.exists() and not out.exists()
    assert qg.load_record(run_dir)["status"] == "completed"
    assert not os.access(run_dir / qg.RECORD, os.W_OK) and not os.access(run_dir, os.W_OK)
    monkeypatch.setattr(mf.TreeManifest, "save", save)
    assert qg.cmd_seal(cfg, ns(run=str(run_dir))) == 0
    assert not partial.exists() and mf.verify_tree(mf.load_tree(out), run_dir) == []
    with pytest.raises(qg.QuantizeError, match="already sealed"):
        qg.cmd_seal(cfg, ns(run=str(run_dir)))


def test_one_seal_at_a_time_across_runs(command_world, monkeypatch, tmp_path):
    """Self-review of round 2: the derived manifests are locked for the whole seal."""
    import fcntl

    cfg, run_dir, ns, out, partial, retired = sealable(command_world, monkeypatch, tmp_path)
    partial.write_text("another seal's scratch")
    fd = os.open(out.parent, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(qg.QuantizeError, match="another command holds the derived manifests"):
            qg.cmd_seal(cfg, ns(run=str(run_dir)))
    finally:
        os.close(fd)
    assert partial.read_text() == "another seal's scratch"  # untouched while another seal runs
    assert qg.load_record(run_dir)["status"] == "started"


def test_one_command_per_run_at_a_time(command_world, monkeypatch, tmp_path):
    """Review round 2, finding 3."""
    import fcntl

    cfg, run_dir, ns = command_world
    assert qg.cmd_convert(cfg, ns(out=str(run_dir))) == 0
    monkeypatch.setattr(qg, "REPO", tmp_path / "repo")  # seal makes manifests/derived
    before = qg.load_record(run_dir)
    fd = os.open(run_dir, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for command, extra in ((qg.cmd_check, {"workers": 2}), (qg.cmd_agree, {}),
                               (qg.cmd_cross, {"work": None}), (qg.cmd_seal, {})):
            with pytest.raises(qg.QuantizeError, match="another command holds this run"):
                command(cfg, ns(run=str(run_dir), **extra))
    finally:
        os.close(fd)
    assert qg.load_record(run_dir) == before


def test_record_keeps_the_toolchain_freezes(command_world):
    """Review round 2, finding 4."""
    cfg, run_dir, ns = command_world
    assert qg.cmd_convert(cfg, ns(out=str(run_dir))) == 0
    kept = qg.load_record(run_dir)["toolchain"]["record"]
    assert any(line.startswith("transformers==") for line in kept["convert_environment"])
    assert any(line.startswith("model-signing==") for line in kept["signing_environment"])
    assert any(line.startswith("gguf @ ") and "<path>" in line for line in kept["convert_environment"])
    assert kept["converter"]["commit"] == cfg["converter"]["commit"]


def test_run_directory_stays_outside_the_reference_tree(command_world, tmp_path):
    """Review round 2, finding 8."""
    cfg, run_dir, ns = command_world
    inside = Path(ns().model_dir) / "run"
    with pytest.raises(qg.QuantizeError, match="separate directories"):
        qg.cmd_convert(cfg, ns(out=str(inside)))
    assert not inside.exists()
    assert qg.cmd_convert(cfg, ns(out=str(run_dir))) == 0
    with pytest.raises(qg.QuantizeError, match="separate directories"):
        qg.cmd_cross(cfg, ns(run=str(run_dir), work=str(run_dir / "cross")))


def test_a_writable_reference_tree_stops_the_run(command_world, monkeypatch):
    """Review round 2, finding 9."""
    cfg, run_dir, ns = command_world
    model = Path(ns().model_dir)
    target = model / "config.json"
    target.chmod(0o644)
    try:
        with pytest.raises(qg.QuantizeError, match="reference tree is writable: config.json"):
            qg.cmd_convert(cfg, ns(out=str(run_dir)))
    finally:
        target.chmod(0o444)
    record = qg.load_record(run_dir)
    assert record["status"] == "failed" and record["steps"]["input_read_only"]["writable"] == ["config.json"]
    assert "signature" not in record["steps"]


def test_read_only_check_covers_files_and_names_symlinks(tmp_path):
    (tmp_path / "a").write_text("a")
    (tmp_path / "a").chmod(0o444)
    (tmp_path / "link").symlink_to(tmp_path / "a")
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache" / "x.lock").write_text("")
    assert qg.writable_paths(tmp_path) == ["link (symlink)"]


def test_a_reference_change_after_conversion_fails_the_run(command_world, monkeypatch):
    """Review round 2, finding 19: Q8-INPUT after the converter."""
    cfg, run_dir, ns = command_world
    identity = qg.model_identity
    calls = []

    def changed(c, d):
        calls.append(1)
        out = identity(c, d)
        return out if len(calls) == 1 else {**out, "tree_hash": "f" * 64}

    monkeypatch.setattr(qg, "model_identity", changed)
    with pytest.raises(qg.QuantizeError, match="reference tree changed"):
        qg.cmd_convert(cfg, ns(out=str(run_dir)))
    record = qg.load_record(run_dir)
    assert record["status"] == "failed" and record["steps"]["input_after_convert"]["status"] == "failed"


# ----------------------------------------------------------------- toolchain and order


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def fake_checkout(tmp_path):
    """A converter checkout in miniature: the hashed files, gguf-py and requirements."""
    src = tmp_path / "llama.cpp"
    (src / "gguf-py" / "gguf").mkdir(parents=True)
    (src / "requirements").mkdir()
    for name in qg.CONVERTER_FILES:
        (src / name).write_text(f"# {name}\n")
    (src / "gguf-py" / "gguf" / "__init__.py").write_text("")
    (src / "requirements" / "requirements-convert_hf_to_gguf.txt").write_text("numpy\n")
    (src / ".gitignore").write_text("__pycache__/\nmodels/\n")
    git(src, "init", "-q")
    git(src, "add", "-A")
    git(src, "commit", "-q", "-m", "c")
    cfg = qg.load_config()
    cfg["converter"]["commit"] = git(src, "rev-parse", "HEAD")
    return src, cfg


def test_converter_checkout_refuses_extra_files(fake_checkout):
    """Review round 2, finding 7: untracked or ignored files could shadow a package."""
    src, cfg = fake_checkout
    (src / "__pycache__").mkdir()
    (src / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"")
    assert qg.converter_identity(src, cfg)["commit"] == cfg["converter"]["commit"]
    for planted in ("numpy.py", "models/x.py"):
        path = src / planted
        path.parent.mkdir(exist_ok=True)
        path.write_text("raise SystemExit(0)\n")
        with pytest.raises(qg.QuantizeError, match="extra files"):
            qg.converter_identity(src, cfg)
        path.unlink()
    (src / qg.CONVERTER_FILES[0]).write_text("# changed\n")
    with pytest.raises(qg.QuantizeError, match="local changes"):
        qg.converter_identity(src, cfg)


def test_toolchain_drift_stops(fake_checkout, monkeypatch):
    """Review round 2, finding 19: Q8-TOOLS on a changed toolchain."""
    src, cfg = fake_checkout
    root = src.parent
    (root / "build" / "bin").mkdir(parents=True)
    for name in cfg["build"]["targets"]:
        (root / "build" / "bin" / name).write_bytes(name.encode())
    monkeypatch.setattr(qg, "freeze", lambda venv: [f"{venv.name}==1"])
    record = {"converter": qg.converter_identity(src, cfg),
              "convert_environment": ["venv-convert==1"], "signing_environment": ["venv-signing==1"],
              "build": {"targets": cfg["build"]["targets"],
                        "binaries": qg.binary_hashes(root / "build", cfg["build"]["targets"])}}
    (root / "toolchain.json").write_text(json.dumps(record))
    assert qg.verify_toolchain(cfg, root)["record_sha256"]
    (root / "build" / "bin" / "llama-server").write_bytes(b"changed")
    with pytest.raises(qg.QuantizeError, match="built binaries differ"):
        qg.verify_toolchain(cfg, root)
    (root / "build" / "bin" / "llama-server").write_bytes(b"llama-server")
    monkeypatch.setattr(qg, "freeze", lambda venv: [f"{venv.name}==2"])
    with pytest.raises(qg.QuantizeError, match="converter environment differs"):
        qg.verify_toolchain(cfg, root)


def test_procedures_run_only_from_a_merged_commit(tmp_path, monkeypatch):
    """Review round 2, finding 12."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "a").write_text("a")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "a")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    monkeypatch.setattr(qg, "REPO", repo)
    assert qg.clean_commit()["merged"] is True
    (repo / "b").write_text("b")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "b")
    with pytest.raises(qg.QuantizeError, match="merged commit"):
        qg.clean_commit()
