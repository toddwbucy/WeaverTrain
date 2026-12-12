"""s80: the CUDA measurement of the sealed Q8_0 (docs/granite-q8-measure-brief.md).

These tests need no GPU and no model: the bisection, the parsers, the comparison, the
record rules and the reference seal run on small stand-ins. The measurement itself runs
only from the merged commit.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pytest

import measure_gguf as mg
import quantize_gguf as qg
from weaver_train import manifest as mf

SERVER_LOG = """\
load_tensors: offloaded 65/65 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   416.50 MiB
load_tensors:        CUDA0 model buffer size = 14867.53 MiB
load_tensors:        CUDA1 model buffer size = 14382.98 MiB
llama_kv_cache:      CUDA0 KV buffer size =   528.00 MiB
llama_kv_cache:      CUDA1 KV buffer size =   496.00 MiB
sched_reserve:      CUDA0 compute buffer size =   284.04 MiB
"""


def measure_record(**changes) -> dict:
    record = {"schema": mf.MEASURE_SCHEMA, "engine": mf.GGUF_ENGINE, "kind": "gguf-measurement",
              "inputs": {"q8": {"name": "granite-4.2-30b-q8_0", "tree_hash": "a" * 64}},
              "toolchain": {"commit": "b" * 40}, "steps": {}}
    record.update(changes)
    return record


# ------------------------------------------------------------------ records


def test_measure_record_rules():
    mf.validate_measure_record(measure_record())
    with pytest.raises(mf.ManifestError, match="llama-cpp-gguf"):
        mf.validate_measure_record(measure_record(engine=mf.ENGINE))
    with pytest.raises(mf.ManifestError, match="tree_hash"):
        mf.validate_measure_record(measure_record(inputs={"q8": {"name": "x", "tree_hash": "short"}}))
    with pytest.raises(mf.ManifestError, match="toolchain.commit"):
        mf.validate_measure_record(measure_record(toolchain={"commit": "e21cdc11"}))
    with pytest.raises(mf.ManifestError, match="absolute paths"):
        mf.validate_measure_record(measure_record(steps={"fit": {"log": "/opt/x/server.log"}}))


def test_config_pins_the_step_one_commit_and_no_quantized_cache():
    cfg = mg.load_config()
    qcfg = qg.load_config()
    assert cfg["cuda"]["commit"] == qcfg["converter"]["commit"]
    assert cfg["engine"] == mf.GGUF_ENGINE == qcfg["engine"]
    assert cfg["q8"] == qcfg["name"]
    flags = [*cfg["server"]["flags"], *cfg["perplexity"]["flags"],
             *(f for layout in cfg["layouts"].values() for f in layout["flags"])]
    for banned in ("-ctk", "-ctv", "--cache-type-k", "--cache-type-v", "--rope-scaling", "--yarn-orig-ctx"):
        assert banned not in flags
    assert cfg["fit"]["max"] == 131072 and "caveat" in cfg


def test_server_command_puts_every_layer_on_the_gpus(tmp_path):
    cfg = mg.load_config()
    one = [str(c) for c in mg.server_command(cfg, tmp_path, tmp_path / "m.gguf", 8192, "one", 9)]
    two = [str(c) for c in mg.server_command(cfg, tmp_path, tmp_path / "m.gguf", 8192, "two", 9)]
    for cmd in (one, two):
        assert cmd[cmd.index("-ngl") + 1] == "all" and cmd[cmd.index("--fit") + 1] == "off"
        assert cmd[cmd.index("-c") + 1] == "8192" and cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert one[one.index("--split-mode") + 1] == "none"
    assert two[two.index("--split-mode") + 1] == "layer"
    assert mg.gpu_env("0")["CUDA_VISIBLE_DEVICES"] == "0"
    assert mg.gpu_env("0,1")["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


# ------------------------------------------------------------------ fit


@pytest.mark.parametrize("limit", [4096, 5120, 40960, 70656, 130048, 131072])
def test_search_finds_the_largest_passing_size(limit):
    sizes = mg.grid(mg.load_config())
    best, probed = mg.search(sizes, lambda n: n <= limit)
    assert best == limit
    assert probed[0] == 131072  # the maximum first
    assert len(probed) <= 2 + 7  # max, start, then a bisection of 125 sizes


def test_search_reports_nothing_when_the_smallest_fails():
    best, probed = mg.search([4096, 5120, 6144], lambda n: False)
    assert best is None and probed == [6144, 4096]


def test_grid_stays_on_the_trained_context():
    sizes = mg.grid(mg.load_config())
    assert sizes[0] == 4096 and sizes[-1] == 131072 and all(b - a == 1024 for a, b in zip(sizes, sizes[1:]))


def test_log_facts_reads_offload_and_buffers():
    facts = mg.log_facts(SERVER_LOG)
    assert facts["offloaded"] == [[65, 65]] and not facts["out_of_memory"]
    assert facts["buffers_mib"]["CUDA0 model"] == pytest.approx(14867.53)
    assert facts["buffers_mib"]["CUDA1 KV"] == pytest.approx(496.0)


@pytest.mark.parametrize("line", [
    "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 33000.00 MiB on device 0: cudaMalloc failed: out of memory",
    "llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache",
    "CUDA error: out of memory",
])
def test_memory_failures_are_recognised(line):
    assert mg.log_facts(line)["out_of_memory"]


def test_other_failures_are_not_memory_failures():
    assert not mg.log_facts("CUDA error: an illegal memory access was encountered")["out_of_memory"]
    assert not mg.log_facts("error loading model: missing tensor 'blk.0.attn_q.weight'")["out_of_memory"]


# ------------------------------------------------------------------ speed and text


def test_filler_repeats_the_text_to_the_window():
    assert mg.filler([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]
    assert mg.filler([1, 2, 3], 2) == [1, 2]
    with pytest.raises(qg.QuantizeError, match="no tokens"):
        mg.filler([], 4)


def test_speed_contexts_add_the_measured_maximum():
    cfg = mg.load_config()
    assert mg.speed_contexts(cfg, 70656) == [4096, 16384, 32768, 65536, 70656]
    assert mg.speed_contexts(cfg, 20480) == [4096, 16384, 20480]
    assert mg.speed_contexts(cfg, 65536) == [4096, 16384, 32768, 65536]


def test_fixed_text_is_the_listed_files_in_order():
    cfg = mg.load_config()
    text, ident = mg.fixed_text(cfg)
    assert list(ident["files"]) == cfg["text"]["files"]
    first = (mg.REPO / cfg["text"]["files"][0]).read_text()
    assert text.startswith(first) and len(ident["sha256"]) == 64


def test_summary_and_perplexity_parse():
    assert mg.summary([3.0, 1.0, 2.0]) == {"median": 2.0, "min": 1.0, "max": 3.0}
    match = mg.PERPLEXITY.search("[1]4.1,[2]4.3\nFinal estimate: PPL = 5.4321 +/- 0.0123\n")
    assert match and float(match.group(1)) == 5.4321 and float(match.group(2)) == 0.0123


# ------------------------------------------------------------------ compare


def run_of(tokens, tops):
    return {"tokens": tokens, "top": [[[t, -0.1 * i] for i, t in enumerate(top)] for top in tops]}


def test_compare_rows_identical():
    a = run_of([5, 6, 7], [[5, 1], [6, 2], [7, 3]])
    row = mg.compare_rows(a, a)
    assert row["identical"] and row["first_divergence"] is None and row["top5_overlap_before"] == 1.0


def test_compare_rows_divergence_reports_both_candidates():
    a = run_of([5, 6, 7], [[5, 1], [6, 2], [7, 3]])
    b = run_of([5, 2, 9], [[5, 9], [2, 6], [9, 3]])
    row = mg.compare_rows(a, b)
    assert not row["identical"] and row["first_divergence"] == 1
    assert row["top5_overlap_before"] == 0.5
    assert row["at_divergence"]["q8"][0][0] == 6 and row["at_divergence"]["bf16"][0][0] == 2


def test_compare_rows_length_difference_is_a_divergence():
    a = run_of([5, 6], [[5], [6]])
    b = run_of([5, 6, 7], [[5], [6], [7]])
    row = mg.compare_rows(a, b)
    assert not row["identical"] and row["first_divergence"] == 2


# ------------------------------------------------------------------ toolchain


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def test_source_identity_refuses_a_changed_checkout(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    git("init", "-q", cwd=src)
    (src / "argsort.cu").write_text("x\n")
    git("add", ".", cwd=src)
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "x", cwd=src)
    cfg = {"cuda": {"commit": git("rev-parse", "HEAD", cwd=src)}}
    assert mg.source_identity(cfg, src) == cfg["cuda"]["commit"]
    (src / "argsort.cu").write_text("#include <cuda/iterator>\nx\n")
    with pytest.raises(qg.QuantizeError, match="local changes"):
        mg.source_identity(cfg, src)
    git("checkout", "-q", "argsort.cu", cwd=src)
    (src / "extra.h").write_text("")
    with pytest.raises(qg.QuantizeError, match="extra files"):
        mg.source_identity(cfg, src)
    with pytest.raises(qg.QuantizeError, match="not " + "0" * 40):
        mg.source_identity({"cuda": {"commit": "0" * 40}}, src)


def test_cccl_version_from_the_toolkit_header(tmp_path):
    nvcc = tmp_path / "cuda" / "bin" / "nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("")
    cccl = tmp_path / "cuda" / "targets" / "x86_64-linux" / "include" / "cccl" / "cuda"
    (cccl / "std" / "__cccl").mkdir(parents=True)
    # As CUDA 13.5 lays it out: cuda/version only includes; the define is in version.h.
    (cccl / "version").write_text("#include <cuda/std/version>\n")
    header = cccl / "std" / "__cccl" / "version.h"
    header.write_text("#define CCCL_VERSION 3005000\n#define CCCL_MAJOR_VERSION (CCCL_VERSION / 1000000)\n")
    assert mg.cccl_version(nvcc) == "3.5.0"
    header.unlink()
    with pytest.raises(qg.QuantizeError, match="CCCL"):
        mg.cccl_version(nvcc)


def test_check_structure_takes_the_allowed_types(monkeypatch, tmp_path):
    result = {"rows": [{"ok": True}], "problems": [], "types": {"BF16": 450, "F32": 129},
              "metadata": {}, "gguf_tensors": 579}
    monkeypatch.setattr(qg, "expected_metadata", lambda cfg, d: {})
    monkeypatch.setattr(qg, "reference_template_sha256", lambda d: "t")
    result["chat_template_sha256"] = "t"
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["GraniteForCausalLM"]}))
    cfg = qg.load_config()
    assert any("unexpected tensor types" in p for p in qg.check_structure(cfg, result, tmp_path, pins=False))
    assert qg.check_structure(cfg, result, tmp_path, pins=False, types=("BF16", "F32")) == []


# ------------------------------------------------------------------ seal-reference


@pytest.fixture
def reference_world(tmp_path, monkeypatch):
    """A sealed stand-in Q8_0 run whose record names a small 'bf16' file in its cross work
    directory. The toolchain, model tree and tensor check are replaced; the hashing, the
    link, the record, the read-only state and the manifest are real."""
    cfg = mg.load_config()
    cfg["_sha256"] = "c" * 64
    store = tmp_path / "store"
    q8_dir = store / "q8-run1"
    q8_dir.mkdir(parents=True)
    (q8_dir / "granite-4.2-30b-q8_0.gguf").write_bytes(b"q8 bytes")
    cross = store / "q8-run1-cross"
    cross.mkdir()
    bf16 = cross / cfg["reference_file"]
    bf16.write_bytes(b"bf16 bytes")
    commit = {"rev": "d" * 40, "dirty": False, "merged": True}
    q8_record = {"schema": mf.DERIVED_SCHEMA, "engine": mf.GGUF_ENGINE, "kind": "gguf-model",
                 "name": cfg["q8"], "input": {"name": "granite-4.2-30b", "tree_hash": "a" * 64},
                 "converter": {"repository": "https://github.com/ggml-org/llama.cpp", "commit": "b" * 40},
                 "toolchain": {"record_sha256": "f" * 64}, "spu": {}, "commit": commit,
                 "status": "completed", "steps": {"cross": {
                     "status": "completed", "identical": True, "bf16_sha256": mf.sha256_file(bf16),
                     "ended_at": "2026-12-12T17:57:22+00:00"}}}
    qg.save_record(q8_dir, q8_record)
    derived = tmp_path / "manifests" / "derived"
    mf.build_tree(q8_dir, "derived", cfg["q8"], local_dir_name=q8_dir.name).save(derived / f"{cfg['q8']}.json")
    monkeypatch.setattr(mg, "DERIVED", derived)
    monkeypatch.setattr(mg, "REPO", tmp_path)
    monkeypatch.setenv("WEAVER_TRAIN_DERIVED_STORE", str(store))
    monkeypatch.setenv("WEAVER_TRAIN_GGUF_TOOLCHAIN", str(tmp_path / "tools"))
    monkeypatch.setattr(qg, "clean_commit", lambda: commit)
    monkeypatch.setattr(qg, "model_identity", lambda c, d: {"tree_hash": "a" * 64})
    monkeypatch.setattr(qg, "verify_toolchain", lambda c, r: {"record_sha256": "f" * 64})

    def fake_check(root, path, model_dir, out, workers=4):
        out.write_text(json.dumps({"checked": 579}) + "\n")
        return {"checked": 579, "types": {"BF16": 450, "F32": 129}}

    seen = {}

    def fake_structure(c, result, model_dir, *, pins=True, types=("Q8_0", "F32")):
        seen.update(file_type=c["expect"]["file_type"], types=types)
        return []

    monkeypatch.setattr(qg, "run_gguf_check", fake_check)
    monkeypatch.setattr(qg, "check_structure", fake_structure)
    ns = argparse.Namespace(file=None, model_dir=str(tmp_path / "model"))
    return cfg, store, bf16, derived, ns, seen


def test_seal_reference_seals_the_cross_file(reference_world):
    cfg, store, bf16, derived, ns, seen = reference_world
    assert mg.cmd_seal_reference(cfg, ns) == 0
    target = store / cfg["reference"]
    out = derived / f"{cfg['reference']}.json"
    m = mf.load_tree(out)
    assert mf.verify_tree(m, target) == []
    assert {f.path for f in m.files} == {cfg["reference_file"], "check.json", qg.RECORD}
    record = qg.load_record(target)
    assert record["status"] == "completed" and record["steps"]["convert"]["outtype"] == "bf16"
    assert record["steps"]["convert"]["output"]["sha256"] == mf.sha256_file(bf16)
    assert record["steps"]["convert"]["made_by"]["name"] == cfg["q8"]
    assert seen == {"file_type": 32, "types": ("BF16", "F32")}
    assert (target / cfg["reference_file"]).stat().st_ino == bf16.stat().st_ino  # linked, not copied
    assert not any(p.stat().st_mode & 0o222 for p in [target, *target.iterdir()])
    assert not (derived / f".{out.name}.partial").exists()
    with pytest.raises(qg.QuantizeError, match="already sealed"):
        mg.cmd_seal_reference(cfg, ns)


def test_seal_reference_refuses_a_file_that_is_not_the_recorded_one(reference_world):
    cfg, store, bf16, derived, ns, seen = reference_world
    bf16.write_bytes(b"other bytes")
    with pytest.raises(qg.QuantizeError, match="sha256"):
        mg.cmd_seal_reference(cfg, ns)
    assert not (store / cfg["reference"]).exists()
    assert not (derived / f"{cfg['reference']}.json").exists()


def test_seal_reference_refuses_a_changed_q8_run(reference_world):
    cfg, store, bf16, derived, ns, seen = reference_world
    (store / "q8-run1" / "granite-4.2-30b-q8_0.gguf").write_bytes(b"changed")
    with pytest.raises(mf.ManifestError, match="does not match"):
        mg.cmd_seal_reference(cfg, ns)
    assert not (store / cfg["reference"]).exists()


def test_seal_reference_needs_a_completed_identical_cross(reference_world):
    cfg, store, bf16, derived, ns, seen = reference_world
    q8_dir = store / "q8-run1"
    record = qg.load_record(q8_dir)
    record["steps"]["cross"] = {"status": "skipped", "reason": "disk space"}
    qg.save_record(q8_dir, record)
    mf.build_tree(q8_dir, "derived", cfg["q8"], local_dir_name=q8_dir.name).save(derived / f"{cfg['q8']}.json")
    with pytest.raises(qg.QuantizeError, match="cross check did not complete"):
        mg.cmd_seal_reference(cfg, ns)


# ------------------------------------------------------------------ seal and table


def finished_record(run_dir: Path) -> dict:
    files = {"text-ids.json": "[1, 2]\n", "server-fit.log": "fit\n", "server-speed.log": "speed\n",
             "server-compare.log": "compare\n", "compare.json": "{}\n", "text.txt": "text",
             "perplexity-q8.log": "p\n", "perplexity-reference.log": "p\n"}
    for name, body in files.items():
        (run_dir / name).write_text(body)
    h = lambda n: mf.sha256_file(run_dir / n)  # noqa: E731
    record = measure_record(
        name="granite-4.2-30b-s80", caveat="not the SPU's build", status="started",
        commit={"rev": "d" * 40, "dirty": False, "merged": True},
        text={"ids_sha256": h("text-ids.json")},
        steps={"fit": {"status": "completed", "log_sha256": h("server-fit.log"),
                       "series": {"q8-one": {"max_context": 70656, "probes": [{}, {}], "confirm": {"seconds": 300.0}}}},
               "speed": {"status": "completed", "log_sha256": h("server-speed.log"), "series": {"q8-one": [
                   {"context": 4096, "prefill_tok_s": mg.summary([900.0]), "decode_tok_s": mg.summary([20.0])}]}},
               "compare": {"status": "completed", "result_sha256": h("compare.json"),
                           "log_sha256": h("server-compare.log"), "text_sha256": h("text.txt"),
                           "perplexity_logs": {"q8": h("perplexity-q8.log"),
                                               "reference": h("perplexity-reference.log")},
                           "rows": [{"prompt": "p", "identical": True, "first_divergence": None,
                                     "top5_overlap_before": 1.0}],
                           "perplexity": {"q8": {"ppl": 5.0, "error": 0.1}, "reference": {"ppl": 4.9, "error": 0.1}}}})
    mg.save_record(run_dir, record)
    return record


def test_seal_measurement(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    record = finished_record(run_dir)
    monkeypatch.setattr(mg, "MEASUREMENTS", tmp_path / "manifests" / "measurements")
    monkeypatch.setattr(mg, "REPO", tmp_path)
    monkeypatch.setattr(qg, "clean_commit", lambda: record["commit"])
    cfg = mg.load_config()
    (run_dir / "stray.txt").write_text("x")
    with pytest.raises(qg.QuantizeError, match="not named by the record: stray.txt"):
        mg.cmd_seal(cfg, argparse.Namespace(run=str(run_dir)))
    (run_dir / "stray.txt").unlink()
    (run_dir / "compare.json").write_text("{\"changed\": 1}\n")
    with pytest.raises(qg.QuantizeError, match="changed after its step: compare.json"):
        mg.cmd_seal(cfg, argparse.Namespace(run=str(run_dir)))
    (run_dir / "compare.json").write_text("{}\n")
    assert mg.cmd_seal(cfg, argparse.Namespace(run=str(run_dir))) == 0
    m = mf.load_tree(tmp_path / "manifests" / "measurements" / f"{cfg['name']}.json")
    assert m.kind == "measurement" and m.source["engine"] == mf.GGUF_ENGINE and "caveat" in m.source
    assert mg.load_record(run_dir)["status"] == "completed"
    assert not any(p.stat().st_mode & 0o222 for p in [run_dir, *run_dir.iterdir()])


def test_table_puts_fit_then_speed_then_comparison(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    text = mg.table(finished_record(run_dir))
    assert text.startswith("Caveat:")
    assert text.index("Largest context") < text.index("Decode tok/s") < text.index("First divergence") \
        < text.index("Perplexity")
    assert "70,656" in text


def test_step_records_failure_and_refuses_a_retry(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    record = measure_record(status="started")
    mg.save_record(run_dir, record)
    with pytest.raises(qg.QuantizeError):
        with mg.step(run_dir, record, "fit"):
            raise qg.QuantizeError("QM-FIT: boom")
    saved = mg.load_record(run_dir)
    assert saved["status"] == "failed" and saved["steps"]["fit"]["status"] == "failed"
    with pytest.raises(qg.QuantizeError, match="failed"):
        mg.step(run_dir, saved, "speed").__enter__()
