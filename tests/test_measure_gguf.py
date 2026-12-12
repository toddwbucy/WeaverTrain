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
    tool = {"record_sha256": "f" * 64}
    record["toolchain"]["record_sha256"] = tool["record_sha256"]
    mg.save_record(run_dir, record)
    inputs = {"q8": {**record["inputs"]["q8"]}}
    monkeypatch.setattr(mg, "gather", lambda cfg: (None, tool, inputs, None))
    monkeypatch.setattr(mg, "public", lambda v: v)
    cfg = mg.load_config()
    inputs["q8"]["tree_hash"] = "9" * 64
    with pytest.raises(qg.QuantizeError, match="inputs changed"):
        mg.cmd_seal(cfg, argparse.Namespace(run=str(run_dir)))
    inputs["q8"]["tree_hash"] = record["inputs"]["q8"]["tree_hash"]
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


# ------------------------------------------------------------------ stub llama-server

STUB = r'''
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

here = Path(__file__).parent
control = json.loads((here / "stub.json").read_text())
args = sys.argv[1:]
port, ctx = int(args[args.index("--port") + 1]), int(args[args.index("-c") + 1])
starts = here / "starts.txt"
n = len(starts.read_text().splitlines()) if starts.exists() else 0
with open(starts, "a") as f:
    f.write(f"{ctx}\n")


def say(line):
    print(line, flush=True)


if control.get("bind_fail_first") and n == 0:
    say(f"couldn't bind HTTP server socket, hostname: 127.0.0.1, port: {port}")
    sys.exit(1)
if control.get("pinned_warning"):
    say("ggml_cuda_host_malloc: failed to allocate 512.00 MiB of pinned memory: out of memory")
oom_above = control.get("oom_above")
if oom_above is not None and ctx > oom_above:
    say("load_tensors:        CUDA0 model buffer size = 29000.00 MiB")
    say("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 33000.00 MiB on device 0: cudaMalloc failed: out of memory")
    sys.exit(1)
crash_above = control.get("crash_above")
if crash_above is not None and ctx > crash_above:
    for i in range(40):
        say(f"load_tensors: layer {i} assigned to device CUDA0")
    say("CUDA error: an illegal memory access was encountered")
    sys.exit(1)
say("load_tensors: offloaded 65/65 layers to GPU")
say("load_tensors:        CUDA0 model buffer size = 14867.53 MiB")
say(f"llama_kv_cache:      CUDA0 KV buffer size = {ctx / 4096 * 512:.2f} MiB")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send({"status": "ok"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        k, n_probs = req["n_predict"], req.get("n_probs", 0)
        top = n_probs - 1 if control.get("short_top") else n_probs
        probs = [{"id": 7, "logprob": -0.1, "top_logprobs": [{"id": 7 + j, "logprob": -0.1 * (j + 1)}
                                                              for j in range(top)]} for _ in range(k)]
        self.send({"tokens": [7] * k, "content": "x" * k, "completion_probabilities": probs if n_probs else [],
                   "timings": {"prompt_n": len(req["prompt"]) - control.get("prompt_short", 0),
                               "prompt_per_second": 900.0, "predicted_n": k, "predicted_per_second": 20.0}})


HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """A stand-in llama-server that loads, fails or answers as told, behind the real
    server(), probe, bisection, speed and comparison code. nvidia-smi is replaced."""
    import sys

    bin_dir = tmp_path / "build" / "bin"
    bin_dir.mkdir(parents=True)
    exe = bin_dir / "llama-server"
    exe.write_text(f"#!{sys.executable}\n{STUB}")
    exe.chmod(0o755)
    monkeypatch.setattr(mg, "gpus_idle", lambda cfg: {"compute_apps": 0, "memory_used_mib": {"0": 1.0, "1": 1.0}})
    monkeypatch.setattr(mg, "gpu_memory", lambda devices: [f"{devices}: 10 MiB"])
    cfg = mg.load_config()
    cfg["fit"].update(start=4096, step=1024, max=16384, probe_tokens=16)
    cfg["speed"].update(n_predict=4, repeats=2)

    def control(**c):
        (bin_dir / "stub.json").write_text(json.dumps(c))
        (bin_dir / "starts.txt").unlink(missing_ok=True)

    def starts():
        path = bin_dir / "starts.txt"
        return [int(x) for x in path.read_text().split()] if path.exists() else []

    control()
    return cfg, tmp_path / "build", tmp_path / "m.gguf", tmp_path / "server.log", control, starts


def run_fit(cfg, build, gguf, log):
    row, saves = {}, []
    mg.fit_series(cfg, build, gguf, "two", list(range(100)), log, row,
                  lambda: saves.append(json.loads(json.dumps(row))))
    return row, saves


def test_fit_counts_memory_failures_as_no_and_confirms(stub):
    cfg, build, gguf, log, control, starts = stub
    control(oom_above=10240)
    row, saves = run_fit(cfg, build, gguf, log)
    assert row["max_context"] == 10240 and row["confirm"]["status"] == "completed"
    assert row["confirm"]["prompt_tokens"] == 10240 - 8
    failed = [p for p in row["probes"] if not p["ok"]]
    assert failed and all(p["out_of_memory"] for p in failed)
    assert failed[0]["buffers_mib"] == {"CUDA0 model": 29000.0} and failed[0]["gpu_memory"]
    assert all("idle_before" in p for p in row["probes"])
    assert len(saves) >= len(row["probes"])  # written as they happen
    assert starts()[0] == 16384  # the maximum first


def test_fit_stops_on_a_failure_that_is_not_memory_and_keeps_the_probes(stub):
    cfg, build, gguf, log, control, starts = stub
    control(crash_above=10240, pinned_warning=True)  # a survived pinned warning is not the cause
    row, saves = {}, []
    with pytest.raises(qg.QuantizeError, match="other than memory"):
        mg.fit_series(cfg, build, gguf, "two", list(range(100)), log, row,
                      lambda: saves.append(json.loads(json.dumps(row))))
    assert row["probes"] and row["probes"][0]["ok"] is False and row["probes"][0]["out_of_memory"] is False
    assert saves[-1]["probes"] == row["probes"]


def test_a_pinned_warning_does_not_hide_a_real_memory_failure(stub):
    cfg, build, gguf, log, control, starts = stub
    control(oom_above=8192, pinned_warning=True)
    row, _ = run_fit(cfg, build, gguf, log)
    assert row["max_context"] == 8192


def test_busy_cards_stop_the_fit_and_are_never_a_no(stub, monkeypatch):
    cfg, build, gguf, log, control, starts = stub

    def busy(cfg):
        raise qg.QuantizeError("QM-SERVER: GPUs 0 and 1 are not idle")

    monkeypatch.setattr(mg, "gpus_idle", busy)
    row = {}
    with pytest.raises(qg.QuantizeError, match="not idle"):
        mg.fit_series(cfg, build, gguf, "two", list(range(100)), log, row, lambda: None)
    assert not any(p.get("ok") is False for p in row["probes"]) and starts() == []


def test_a_short_confirming_prefill_fails_with_the_result_kept(stub):
    cfg, build, gguf, log, control, starts = stub
    control(prompt_short=3)
    row = {}
    with pytest.raises(qg.QuantizeError, match="confirming prefill"):
        mg.fit_series(cfg, build, gguf, "two", list(range(100)), log, row, lambda: None)
    assert row["max_context"] == 16384 and row["confirm"]["status"] == "failed"


def test_a_taken_port_starts_the_server_again(stub):
    cfg, build, gguf, log, control, starts = stub
    control(bind_fail_first=True)
    row, _ = run_fit(cfg, build, gguf, log)
    assert row["max_context"] == 16384 and len(starts()) == 3  # failed bind, probe, confirm


def test_speed_point_checks_the_whole_prompt_every_repeat(stub):
    cfg, build, gguf, log, control, starts = stub
    point = mg.speed_point(cfg, build, gguf, "one", 4096, list(range(100)), log)
    assert point["repeats"] == 2 and point["decode_tok_s"]["median"] == 20.0 and "idle_before" in point
    control(prompt_short=1)
    with pytest.raises(qg.QuantizeError, match="prompt tokens evaluated"):
        mg.speed_point(cfg, build, gguf, "one", 4096, list(range(100)), log)


def test_greedy_requires_n_probs_entries_everywhere(stub):
    cfg, build, gguf, log, control, starts = stub
    with mg.server(cfg, build, gguf, 4096, "two", log) as srv:
        out = mg.greedy(srv, [1, 2, 3], 4, 5)
        assert len(out["tokens"]) == 4 and all(len(t) == 5 for t in out["top"])
    control(short_top=True)
    with mg.server(cfg, build, gguf, 4096, "two", log) as srv:
        with pytest.raises(qg.QuantizeError, match="not 5 top entries"):
            mg.greedy(srv, [1, 2, 3], 4, 5)


def test_the_server_is_stopped_when_the_block_fails(stub):
    cfg, build, gguf, log, control, starts = stub
    with pytest.raises(RuntimeError):
        with mg.server(cfg, build, gguf, 4096, "two", log) as srv:
            port = int(srv["base"].rsplit(":", 1)[1])
            raise RuntimeError("boom")
    assert not mg.port_in_use(port)


def test_sigterm_and_sighup_end_through_systemexit():
    import os
    import signal

    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        mg.stop_on_signals()
        for sig in (signal.SIGTERM, signal.SIGHUP):
            with pytest.raises(SystemExit) as e:
                os.kill(os.getpid(), sig)
                import time
                time.sleep(1)
            assert e.value.code == 128 + sig
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def test_gpus_idle_reads_both_cards_and_refuses_busy_ones(monkeypatch):
    cfg = mg.load_config()
    answers = {"--query-compute-apps=pid,process_name,used_memory": [],
               "--query-gpu=index,memory.used": ["0, 1 MiB", "1, 1 MiB"]}
    calls = []
    monkeypatch.setattr(mg, "smi", lambda args: calls.append(args) or answers[args[-1]])
    seen = mg.gpus_idle(cfg)
    assert seen["memory_used_mib"] == {"0": 1.0, "1": 1.0} and all(a[:2] == ["-i", "0,1"] for a in calls)
    answers["--query-gpu=index,memory.used"] = ["0, 1 MiB", "1, 900 MiB"]
    with pytest.raises(qg.QuantizeError, match="not idle"):
        mg.gpus_idle(cfg, wait=0)
    answers["--query-gpu=index,memory.used"] = ["0, 1 MiB", "1, 1 MiB"]
    answers["--query-compute-apps=pid,process_name,used_memory"] = ["123, llama-server, 30000 MiB"]
    with pytest.raises(qg.QuantizeError, match="1 compute processes"):
        mg.gpus_idle(cfg, wait=0)


def test_gpus_idle_waits_for_a_stopped_server_to_leave(monkeypatch):
    cfg = mg.load_config()
    readings = iter([["0, 30000 MiB", "1, 1 MiB"], ["0, 30000 MiB", "1, 1 MiB"], ["0, 1 MiB", "1, 1 MiB"]])
    monkeypatch.setattr(mg, "smi", lambda args: [] if "compute" in args[-1] else next(readings))
    monkeypatch.setattr(mg.time, "sleep", lambda s: None)
    seen = mg.gpus_idle(cfg, wait=30)
    assert seen["memory_used_mib"] == {"0": 1.0, "1": 1.0}


def test_gpu_memory_asks_for_the_series_devices(monkeypatch):
    calls = []
    monkeypatch.setattr(mg, "smi", lambda args: calls.append(args) or [])
    mg.gpu_memory("0")
    assert calls[0][:2] == ["-i", "0"]


def test_one_gpu_command_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setenv("WEAVER_TRAIN_MEASURE_STORE", str(tmp_path))
    with mg.gpu_lock():
        with pytest.raises(qg.QuantizeError, match="holds the GPUs"):
            with mg.gpu_lock():
                pass
    with mg.gpu_lock():
        pass


def test_a_backtrace_after_a_memory_failure_does_not_hide_it():
    log = ("CUDA error: out of memory\n  current device: 0, in function alloc at ggml-cuda.cu:96\n"
           "  cudaMalloc(&ptr, size)\nggml-cuda.cu:96: CUDA error\n"
           + "\n".join(f"#{i} 0x7f00 in ggml_abort () from libggml" for i in range(60))
           + "\n" + "\n".join(f"[New Thread 0x7f{i:02x} (LWP {i})]" for i in range(40)))
    assert mg.log_facts(log)["out_of_memory"]


def test_terminating_error_decides_memory_failures():
    early_oom = "cudaMalloc failed: out of memory\n" + "\n".join(f"line {i}" for i in range(40))
    assert not mg.log_facts(early_oom + "\nCUDA error: an illegal memory access was encountered")["out_of_memory"]
    assert mg.log_facts("x\ny\nCUDA error: out of memory")["out_of_memory"]
    assert not mg.log_facts("failed to allocate 512.00 MiB of pinned memory: out of memory\nCUDA error: "
                            "an illegal memory access was encountered")["out_of_memory"]


def test_source_identity_refuses_an_ignored_file(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    git("init", "-q", cwd=src)
    (src / ".gitignore").write_text("*.h\n")
    git("add", ".", cwd=src)
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "x", cwd=src)
    cfg = {"cuda": {"commit": git("rev-parse", "HEAD", cwd=src)}}
    mg.source_identity(cfg, src)
    (src / "iterator.h").write_text("")
    with pytest.raises(qg.QuantizeError, match="extra files"):
        mg.source_identity(cfg, src)


def test_a_taken_port_is_chosen_again(stub, monkeypatch):
    cfg, build, gguf, log, control, starts = stub
    chosen = [mg.qg.free_port(), mg.qg.free_port()]
    ports = iter(chosen)
    monkeypatch.setattr(mg.qg, "free_port", lambda: next(ports))
    monkeypatch.setattr(mg, "port_in_use", lambda port: port == chosen[0])
    proc, port, start = mg.launch(cfg, build, gguf, 4096, "two", log)
    mg.stop(proc)
    assert port == chosen[1]


def test_table_reports_a_fit_that_stopped(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    record = finished_record(run_dir)
    record["steps"]["fit"]["series"] = {
        "q8-one": {"probes": [{}], "max_context": None, "confirm": None},
        "q8-two": {"probes": [{}, {}], "max_context": 70656, "confirm": {"status": "failed", "reason": "x"}}}
    text = mg.table(record)
    assert "| q8-one | none | 1 | none |" in text and "| q8-two | 70,656 | 2 | failed |" in text


def test_sealed_gguf_refuses_a_writable_artifact(reference_world):
    cfg, store, bf16, derived, ns, seen = reference_world
    q8_dir = store / "q8-run1"
    with pytest.raises(qg.QuantizeError, match="is writable"):
        mg.sealed_gguf(cfg["q8"])
    for path in [*q8_dir.iterdir(), q8_dir]:
        path.chmod(path.stat().st_mode & ~0o222)
    try:
        assert mg.sealed_gguf(cfg["q8"])["tree_hash"]
    finally:
        q8_dir.chmod(0o755)


def test_reference_record_names_the_link(reference_world):
    cfg, store, bf16, derived, ns, seen = reference_world
    assert mg.cmd_seal_reference(cfg, ns) == 0
    link = qg.load_record(store / cfg["reference"])["steps"]["convert"]["link"]
    assert link == {"linked": True, "nlink": 2, "source_dir": "q8-run1-cross"}


def test_table_is_ascii(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    mg.table(finished_record(run_dir)).encode("ascii")


def test_toolchain_names_the_nvcc_it_records(tmp_path, monkeypatch):
    """The configure command passes the nvcc it found, so cmake cannot pick another."""
    cfg = mg.load_config()
    seen = []
    monkeypatch.setattr(mg, "source_identity", lambda c, s: c["cuda"]["commit"])
    monkeypatch.setattr(mg, "cccl_version", lambda nvcc: "3.5.0")
    monkeypatch.setattr(mg.shutil, "which", lambda name: f"/opt/cuda/bin/{name}")

    def fake_run(cmd, **k):
        seen.append([str(c) for c in cmd])
        raise qg.QuantizeError("stop after configure")

    monkeypatch.setattr(qg, "run", fake_run)
    (tmp_path / "tools" / "src").mkdir(parents=True)  # a kept checkout: no clone
    with pytest.raises(qg.QuantizeError, match="stop after configure"):
        mg.build_toolchain(cfg, tmp_path / "tools")
    assert "-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc" in seen[0]
