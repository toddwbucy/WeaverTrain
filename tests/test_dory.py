"""DORY (scripts/codebench/dory.py): s121's benchmarks on a second model, one loop level per card.
No model and no card: the server is a stub."""

from __future__ import annotations

import json
import struct
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts" / "codebench", REPO / "scripts" / "grader"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import grader_server as gs  # noqa: E402

S121 = cb.load_config()
CFG = dory.load_config()
COUNTS = {"input": 14, "recurrent": 24, "output": 14, "file_loops": 4, "max_loops": 4}
TASK = {"task_id": "Toy/0", "prompt": "def add(a, b):\n    \"\"\"Return a + b.\"\"\"\n", "entry_point": "add",
        "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n"}


def tasks(n):
    return [{**TASK, "task_id": f"Toy/{i:02d}", "prompt": TASK["prompt"] + f"# {i}\n"} for i in range(n)]


def log_text(loops: int, echo: int | None = None, mode: str = "per_loop", prefix: bool = True) -> str:
    """The lines of this build's log that the read-back uses, as the server writes them at -lv 4."""
    echo = loops if echo is None else echo
    stamp = "0.00.038.034 I " if prefix else ""
    return "\n".join([
        "0.00.001.695 I cmn  common_param: common_params_print_info: build 12891 (c7a200958) with GNU 15.3.1 for Linux x86_64",
        "0.00.037.515 I llama_model_loader: - kv  22:                            dory2.num_loops u32              = 4",
        f"0.00.038.015 I validate_override: Using metadata override (  int) 'dory2.num_loops' = {stamp}{echo}",
        f"0.00.038.051 I validate_override: Using metadata override (  str) 'dory2.recurrent_kv_cache_mode' = {stamp}{mode}",
        f"0.00.153.157 I print_info: n_layer               = {28 + 24 * loops}",
        f"0.00.153.157 I print_info: n_layer_all           = {28 + 24 * loops}",
        f"0.00.340.240 I llama_kv_cache: size =  384.00 MiB (  8192 cells,  {3 + 3 * loops} layers,  1/1 seqs), K (f16):  192.00 MiB",
        ""])


# ------------------------------------------------------------------ DORY-HOLD
def test_everything_but_the_model_and_the_engine_is_s121s():
    for table in ("decode", "prompt", "sandbox", "benchmarks"):
        assert CFG[table] == S121[table], table
    for key in dory.HELD_SERVER:
        assert CFG["server"][key] == S121["server"][key], key
    assert CFG["s121"] == {"engine": S121["engine"], "config_sha256": cb.sha256_file(cb.CONFIG)}


def test_the_engine_label_is_its_own():
    assert CFG["engine"] not in (S121["engine"], "python-hf")
    assert CFG["server"]["build_info"] != S121["server"]["build_info"]
    assert CFG["server"]["build_dir"] != S121["server"]["build_dir"]


def test_the_dory_file_may_not_take_granites_label_or_s121s_settings(tmp_path):
    text = dory.CONFIG.read_text(encoding="utf-8")
    pooled = tmp_path / "pooled.toml"
    pooled.write_text(text.replace('engine = "llama-cpp-dory-gguf"', f'engine = "{S121["engine"]}"'), encoding="utf-8")
    with pytest.raises(cb.BenchError, match="DORY-ENGINE"):
        dory.load_config(pooled)
    moved = tmp_path / "moved.toml"
    moved.write_text(text.replace("[server]\n", "[server]\ncontext = 4096\n", 1), encoding="utf-8")
    with pytest.raises(cb.BenchError, match="DORY-HOLD.*context"):
        dory.load_config(moved)
    more = tmp_path / "more.toml"
    more.write_text(text + "\n[decode]\ntemperature = 1.0\n", encoding="utf-8")
    with pytest.raises(cb.BenchError, match="DORY-HOLD.*decode"):
        dory.load_config(more)


def test_a_loop_level_is_s121s_flags_then_the_override():
    cfg = dory.with_loops(CFG, 3)
    flags = cfg["server"]["flags"]
    assert flags[:len(S121["server"]["flags"])] == S121["server"]["flags"]
    assert flags[len(S121["server"]["flags"]):] == ["-lv", "4", "--override-kv",
                                                   "dory2.num_loops=int:3,dory2.recurrent_kv_cache_mode=str:per_loop"]
    assert cfg["loops"]["asked"] == 3 and "asked" not in CFG["loops"] and CFG["server"]["flags"] == S121["server"]["flags"]
    with pytest.raises(cb.BenchError, match="DORY-LOOPS"):
        dory.with_loops(CFG, 5)
    cpu = dory.with_loops(CFG, 1, cpu=True)["server"]
    assert (cpu["build_dir"], cpu["binary_sha256"]) == (CFG["server"]["cpu_build_dir"], CFG["server"]["cpu_binary_sha256"])


def test_the_server_command_is_the_graders_with_the_loop_flag(tmp_path):
    cfg = cb.server_config(cb.with_thinking(dory.with_loops(CFG, 2), True))
    srv = dory.Server(cfg, tmp_path / "llama-server", tmp_path / "m.gguf", "00000000:01:00.0", tmp_path / "s.log", COUNTS)
    cmd = srv.command(4242)
    assert cmd[:5] == [str(tmp_path / "llama-server"), "-m", str(tmp_path / "m.gguf"), "-c", str(S121["decode"]["context_thinking"])]
    assert cmd[-9:] == ["--override-kv", "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop",
                        *S121["server"]["cache_off_flags"], "--seed", "0", "--host", "127.0.0.1", "--port", "4242"][-9:]
    assert "--lora" not in cmd and cmd.count("--override-kv") == 1


# ------------------------------------------------------------------ DORY-LOOPS
@pytest.mark.parametrize("loops", [1, 2, 3, 4])
@pytest.mark.parametrize("prefix", [True, False])
def test_the_loop_count_is_read_from_the_layer_count(loops, prefix):
    got = dory.loops_from_log(log_text(loops, prefix=prefix), dory.with_loops(CFG, loops), COUNTS)
    assert got == {"asked": loops, "loops": loops, "n_layer": 28 + 24 * loops, "override_echo": loops,
                   "cache_mode": "per_loop", "kv_cache_layers": 3 + 3 * loops, "file": COUNTS}


def test_the_read_back_refuses_what_was_not_asked():
    cfg = dory.with_loops(CFG, 2)
    with pytest.raises(cb.BenchError, match="runs 4 loops"):  # the flag echoed, the file's own level in effect
        dory.loops_from_log(log_text(4, echo=2), cfg, COUNTS)
    with pytest.raises(cb.BenchError, match="override line gives \\['3'\\]"):
        dory.loops_from_log(log_text(2, echo=3), cfg, COUNTS)
    with pytest.raises(cb.BenchError, match="cache mode"):
        dory.loops_from_log(log_text(2, mode="shared"), cfg, COUNTS)
    with pytest.raises(cb.BenchError, match="0 times"):  # the log at the default verbosity has no loader lines
        dory.loops_from_log("0.27.299.311 I srv  server_run_i: model loaded\n", cfg, COUNTS)
    with pytest.raises(cb.BenchError, match="no whole number"):
        dory.loops_from_log(log_text(2).replace("= 76", "= 77"), cfg, COUNTS)
    with pytest.raises(cb.BenchError, match="2 times"):  # two starts in one part of the log
        dory.loops_from_log(log_text(2) + log_text(2), cfg, COUNTS)


def gguf(path: Path, pairs: dict) -> Path:
    def s(text):
        b = text.encode()
        return struct.pack("<Q", len(b)) + b

    body = b""
    for k, v in pairs.items():
        if isinstance(v, bool):
            body += s(k) + struct.pack("<I?", 7, v)
        elif isinstance(v, int):
            body += s(k) + struct.pack("<II", 4, v)
        elif isinstance(v, str):
            body += s(k) + struct.pack("<I", 8) + s(v)
        else:
            body += s(k) + struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs)) + body)
    return path


def test_the_layer_counts_come_from_the_file(tmp_path):
    pairs = {"general.architecture": "dory2", "tokenizer.ggml.tokens": ["<s>", "é", "x"], "dory2.loop_input_mixing": True,
             "dory2.input_layer_count": 14, "dory2.recurrent_layer_count": 24, "dory2.output_layer_count": 14,
             "dory2.num_loops": 4, "dory2.loop_conditioning.max_loops": 4, "tokenizer.chat_template": "{{ x }}"}
    assert dory.layer_counts(gguf(tmp_path / "a.gguf", pairs), CFG) == COUNTS
    with pytest.raises(cb.BenchError, match="lacks.*recurrent_layer_count"):
        dory.layer_counts(gguf(tmp_path / "b.gguf", {k: v for k, v in pairs.items() if "recurrent" not in k}), CFG)
    with pytest.raises(cb.BenchError, match="allows 2 loops"):
        dory.layer_counts(gguf(tmp_path / "c.gguf", {**pairs, "dory2.loop_conditioning.max_loops": 2}), CFG)
    (tmp_path / "d.gguf").write_bytes(b"GGML" + bytes(64))
    with pytest.raises(cb.BenchError, match="not a GGUF"):
        dory.layer_counts(tmp_path / "d.gguf", CFG)


def test_the_model_manifest_pins_the_configs_file():
    b = CFG["base"]
    m = json.loads((REPO / "manifests" / "models" / f"{b['model']}.json").read_text())
    assert m["tree_hash"] == b["tree"] and m["source"]["repo_id"] == b["repo_id"] and m["source"]["revision"] == b["revision"]
    assert [(f["path"], f["sha256"], f["upstream"]) for f in m["files"]] == [(b["file"], b["gguf_sha256"], "hf-lfs-sha256")]


# ------------------------------------------------------------------ the server's log, read on a stub
def test_log_facts_reads_this_builds_lines(tmp_path, monkeypatch):
    cfg = cb.server_config(dory.with_loops(CFG, 3))
    log = tmp_path / "s.log"
    bus = "00000000:01:00.0"
    device = "0.00.100.000 I llama_model_load_from_file_impl: using device CUDA0 (NVIDIA RTX A6000) (0000:01:00.0) - 48000 MiB free\n"
    log.write_text("an earlier start\n" + log_text(1))
    srv = dory.Server(cfg, tmp_path / "bin", tmp_path / "m.gguf", bus, log, COUNTS)
    srv.log_offset, srv.port = log.stat().st_size, 1
    with open(log, "a") as f:
        f.write(device + log_text(3))
    monkeypatch.setattr(dory.Server, "post", lambda self, path, body: {"build_info": "b12891-c7a200958"})
    facts = srv.log_facts()
    assert facts["loops"]["loops"] == 3 and facts["build_info"] == "b12891-c7a200958" and facts["lora_line"] is None
    assert facts["device_line"] == device.strip()
    other = dory.Server(cfg, tmp_path / "bin", tmp_path / "m.gguf", "00000000:02:00.0", log, COUNTS)
    other.log_offset, other.port = srv.log_offset, 1
    with pytest.raises(cb.BenchError, match="does not show the model on the card"):
        other.log_facts()
    monkeypatch.setattr(dory.Server, "post", lambda self, path, body: {"build_info": S121["server"]["build_info"]})
    with pytest.raises(cb.BenchError, match="the server build is"):
        srv.log_facts()
    cpu = dory.Server(cfg, tmp_path / "bin", tmp_path / "m.gguf", "cpu", log, COUNTS, cpu=True)
    cpu.log_offset, cpu.port = srv.log_offset, 1
    monkeypatch.setattr(dory.Server, "post", lambda self, path, body: {"build_info": "b12891-c7a200958"})
    assert cpu.log_facts()["device_line"] is None


def test_a_reply_parse_fault_on_this_build_stops(tmp_path):
    """GRADER-REPLY-FAULT is recovered on the s80 build only; for this build it is off."""
    import io
    import urllib.error
    srv = dory.Server(cb.server_config(dory.with_loops(CFG, 1)), tmp_path / "bin", tmp_path / "m.gguf", "b", tmp_path / "l", COUNTS)
    srv.build_info = CFG["server"]["build_info"]
    body = json.dumps({"error": {"message": gs.PARSE_FAULT + "0: \ufffd"}}).encode()
    err = urllib.error.HTTPError("http://127.0.0.1/completion", 500, "x", None, io.BytesIO(body))
    with pytest.raises(gs.ServerError, match="recovered only on"):
        srv.reply_parse_fault(err, 0, 10, 100)


# ------------------------------------------------------------------ generate on a stub server
class Stub:
    def __init__(self, tmp: Path, loops: int, fail_on: str | None = None, stop_after: tuple | None = None):
        self.log_path = tmp / "stub.log"
        self.log_path.write_text("")
        self.loops, self.fail_on, self.stop_after, self.calls = loops, fail_on, stop_after, 0
        self.start_facts = {"device_line": "stub", "build_info": "b", "cuda_index": 0,
                            "loops": {"asked": loops, "loops": loops, "n_layer": 28 + 24 * loops}}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, path, body):
        if path == "/apply-template":
            return {"prompt": "<r>" + body["messages"][-1]["content"] + S121["decode"]["think_end"]}
        if path == "/tokenize":
            return {"tokens": list(range(len(body["content"]) // 4))}
        assert path == "/completion" and body["temperature"] == 0 and body["cache_prompt"] is False and body["seed"] == 0
        if self.fail_on and self.fail_on in body["prompt"]:
            raise gs.ServerError("the card fell over")
        self.calls += 1
        if self.stop_after and self.calls == self.stop_after[0]:
            self.stop_after[1].set()
        return {"content": f"```python\ndef add(a, b):\n    return a + b  # {self.calls}\n```", "stop_type": "eos",
                "truncated": False, "tokens": [1, 2, 11],
                "timings": {"prompt_n": len(body["prompt"]) // 4, "predicted_n": 20, "prompt_ms": 5.0, "predicted_ms": 100.0}}

    def reply_parse_fault(self, *a):
        raise AssertionError("not expected")

    def card_mib(self, index):
        return 9000 + self.calls


def run_generate(tmp, loops=2, n=5, **kw):
    cfg = dory.with_loops(CFG, loops)
    make = kw.pop("make", None) or (lambda bus, log: Stub(tmp, loops))
    return dory.generate(cfg, "humanevalplus", tmp / "pass-1", make, "bus-a", {"gguf_sha256": "x"}, tasks(n),
                         {"snapshot": "s"}, {"guest_index": 1, "uuid": "GPU-x"}, **kw)


def test_every_reply_line_carries_the_loop_count_and_the_engine(tmp_path):
    seen = []
    meta = run_generate(tmp_path, loops=3, on_start=seen.append)
    rows = cb.read_jsonl(tmp_path / "pass-1" / "replies.jsonl")
    assert [r["task_id"] for r in rows] == [f"Toy/{i:02d}" for i in range(5)]
    assert {(r["loops"], r["engine"], r["bus"], r["card"], r["guest_index"]) for r in rows} == {(3, CFG["engine"], "bus-a", 0, 1)}
    assert [r["card_mib"] for r in rows] == [9001, 9002, 9003, 9004, 9005] and meta["card_mib_peak"] == 9005
    assert seen == [meta["cards"][0]["server"]] and meta["loops"]["loops"] == 3
    on_disk = json.loads((tmp_path / "pass-1" / "pass.json").read_text())
    assert on_disk["replies_sha256"] == cb.sha256_file(tmp_path / "pass-1" / "replies.jsonl")
    assert on_disk["engine"] == CFG["engine"] and on_disk["loops_asked"] == 3 and on_disk["thinking"]["on"] is False
    assert set(on_disk["code"]["dory_files"]) == set(dory.OWN_FILES) and set(on_disk["code"]["files"]) == set(cb.CODE_FILES)
    assert not (tmp_path / "pass-1" / "pass.partial.json").exists()
    with pytest.raises(cb.BenchError, match="is complete"):  # a pass is never overwritten
        run_generate(tmp_path, loops=3)


def test_the_pass_is_what_codebenchs_report_and_record_read(tmp_path):
    out = tmp_path / "dory-k2-toy"
    cfg = dory.with_loops(CFG, 2)
    dory.generate(cfg, "humanevalplus", out / "pass-1", lambda bus, log: Stub(tmp_path, 2), "bus-a", {"gguf_sha256": "x"},
                  tasks(3), {"snapshot": "s"}, {"guest_index": 0, "uuid": "GPU-x", "serial": "123"})
    cb.write_jsonl(out / "pass-1" / "scores.jsonl", [{"task_id": f"Toy/{i:02d}", "status": "pass"} for i in range(3)])
    (out / "RUN.json").write_text(json.dumps({"bench": "humanevalplus", "snapshot": {"snapshot": "s"}, "engine": cfg["engine"]}))
    rep = cb.report(cfg, out)
    assert rep["engine"] == CFG["engine"] and rep["passes"][0]["passed"] == 3 and rep["passes"][0]["cut_at_budget"] == 0
    rec = cb.record(rep, json.loads((out / "RUN.json").read_text()), [json.loads((out / "pass-1" / "pass.json").read_text())])
    assert rec["engine"] == CFG["engine"] and rec["server"]["build_info"] == CFG["server"]["build_info"]
    assert rec["server"]["flags"][-1].startswith("dory2.num_loops=int:2,")
    text = json.dumps(rec)
    assert "123" not in text and str(tmp_path) not in text


def test_a_stopped_pass_resumes_at_its_next_problem(tmp_path):
    stop = threading.Event()
    first = run_generate(tmp_path, n=6, stop=stop, make=lambda bus, log: Stub(tmp_path, 2, stop_after=(2, stop)))
    assert (first["stopped"], first["done"], first["tasks"]) == ("signal", 2, 6)
    p = tmp_path / "pass-1"
    assert not (p / "pass.json").exists() and not (p / "replies.jsonl").exists()
    assert [r["task_id"] for r in cb.read_jsonl(p / "replies.card0.jsonl")] == ["Toy/00", "Toy/01"]
    before = (p / "replies.card0.jsonl").read_bytes()
    made = []
    again = run_generate(tmp_path, n=6, make=lambda bus, log: made.append(Stub(tmp_path, 2)) or made[-1])
    assert made[0].calls == 4 and (p / "replies.card0.jsonl").read_bytes().startswith(before)
    assert [(s["from_task"], s["to_task"], s["stopped"]) for s in again["segments"]] == [(0, 2, "signal"), (2, 6, None)]
    assert [r["task_id"] for r in cb.read_jsonl(p / "replies.jsonl")] == [f"Toy/{i:02d}" for i in range(6)]
    assert again["seconds"] == round(sum(s["seconds"] for s in again["segments"]), 1)


def test_a_stop_before_the_first_problem_starts_no_server(tmp_path):
    def make(bus, log):
        raise AssertionError("no server after the stop time")

    past = datetime.now(timezone.utc) - timedelta(seconds=1)
    got = run_generate(tmp_path, stop_at=past, make=make)
    assert got["done"] == 0 and got["stopped"].startswith("--stop-at ")
    flag = tmp_path / dory.STOP_FILE
    flag.write_text("")
    assert run_generate(tmp_path, stop_file=flag, make=make)["stopped"] == f"the file {dory.STOP_FILE}"
    flag.unlink()
    done = run_generate(tmp_path, stop_file=flag, stop_at=datetime.now(timezone.utc) + timedelta(hours=1))
    assert len(cb.read_jsonl(tmp_path / "pass-1" / "replies.jsonl")) == 5 and len(done["segments"]) == 3


def test_a_resume_at_another_level_or_thinking_pick_is_refused(tmp_path):
    stop = threading.Event()
    run_generate(tmp_path, n=4, stop=stop, make=lambda bus, log: Stub(tmp_path, 2, stop_after=(1, stop)))
    with pytest.raises(cb.BenchError, match="another \\['server', 'loops_asked'\\]"):
        run_generate(tmp_path, loops=3, n=4)
    with pytest.raises(cb.BenchError, match="another \\['decode', 'thinking'\\]"):
        dory.generate(cb.with_thinking(dory.with_loops(CFG, 2), True), "humanevalplus", tmp_path / "pass-1",
                      lambda bus, log: Stub(tmp_path, 2), "bus-a", {"gguf_sha256": "x"}, tasks(4), {"snapshot": "s"},
                      {"guest_index": 1, "uuid": "GPU-x"})
    with pytest.raises(cb.BenchError, match="not the first 1 problems"):
        dory.generate(dory.with_loops(CFG, 2), "humanevalplus", tmp_path / "pass-1", lambda bus, log: Stub(tmp_path, 2),
                      "bus-a", {"gguf_sha256": "x"}, tasks(4)[1:], {"snapshot": "s"}, {"guest_index": 1, "uuid": "GPU-x"})


def test_a_server_at_another_level_writes_no_reply(tmp_path):
    with pytest.raises(cb.BenchError, match="the server gives 4 loops"):
        run_generate(tmp_path, loops=2, make=lambda bus, log: Stub(tmp_path, 4))
    p = tmp_path / "pass-1"
    assert (p / "replies.card0.jsonl").read_bytes() == b""
    seg = json.loads((p / "pass.partial.json").read_text())["segments"]
    assert len(seg) == 1 and "the server gives 4 loops" in seg[0]["error"] and seg[0]["to_task"] == 0


def test_a_failed_call_keeps_the_replies_before_it(tmp_path):
    with pytest.raises(gs.ServerError, match="fell over"):
        run_generate(tmp_path, make=lambda bus, log: Stub(tmp_path, 2, fail_on="# 3\n"))
    p = tmp_path / "pass-1"
    assert [r["task_id"] for r in cb.read_jsonl(p / "replies.card0.jsonl")] == ["Toy/00", "Toy/01", "Toy/02"]
    seg = json.loads((p / "pass.partial.json").read_text())["segments"]
    assert seg[0]["to_task"] == 3 and "fell over" in seg[0]["error"]
    done = run_generate(tmp_path)
    assert [(s["from_task"], s["to_task"]) for s in done["segments"]] == [(0, 3), (3, 5)]


def test_the_sample_is_spread_evenly_and_its_first_is_the_first():
    ts = tasks(23)
    assert [t["task_id"] for t in dory.sample(ts, 5)] == ["Toy/00", "Toy/04", "Toy/09", "Toy/13", "Toy/18"]
    assert dory.sample(ts, 1) == ts[:1] and dory.sample(ts, 23) == ts
    with pytest.raises(cb.BenchError, match="DORY-SAMPLE"):
        dory.sample(ts, 24)


def test_the_stop_time_needs_a_zone():
    assert dory.utc("2026-12-28T14:45:00Z") == datetime(2026, 12, 28, 14, 45, tzinfo=timezone.utc)
    with pytest.raises(cb.BenchError, match="names no time zone"):
        dory.utc("2026-12-28T14:45:00")


def test_validation_is_adopted_from_a_run_of_the_same_snapshot(tmp_path):
    spec = {"exclude": {"Toy/9": "why"}}
    v = {"ok": True, "excluded": spec["exclude"], "sha256": "abc"}
    src, out = tmp_path / "validated", tmp_path / "dory-k1"
    for d in (src, out):
        d.mkdir()
    snap = {"snapshot": "s", "tree_hash": "t"}
    (src / "RUN.json").write_text(json.dumps({"bench": "b", "snapshot": snap, "validate": v, "sandbox": {"probes": {}}}))
    run = cb.update_run(out, bench="b", snapshot=snap)
    got = dory.adopt_validation(out, run, src, spec)
    assert got["validate"] == v and got["validate_from"] == {"run": "validated", "validate_sha256": "abc"}
    with pytest.raises(cb.BenchError, match="another benchmark or snapshot"):
        dory.adopt_validation(out, {**run, "snapshot": {"snapshot": "s", "tree_hash": "u"}}, src, spec)
    with pytest.raises(cb.BenchError, match="no passing validation"):
        dory.adopt_validation(out, run, src, {"exclude": {}})


def test_summary_counts_cut_replies_and_compares_a_repeat(tmp_path):
    out = tmp_path / "dory-k2-trial"
    cfg = dory.with_loops(CFG, 2)
    args = ("bus-a", {"gguf_sha256": "x"}, tasks(4), {"snapshot": "s"}, {"guest_index": 0})
    dory.generate(cfg, "humanevalplus", out / "pass-1", lambda bus, log: Stub(tmp_path, 2), *args)
    dory.generate(cfg, "humanevalplus", out / "pass-2", lambda bus, log: Stub(tmp_path, 2), args[0], args[1], tasks(2), *args[3:])
    stop = threading.Event()
    dory.generate(cfg, "humanevalplus", out / "pass-3", lambda bus, log: Stub(tmp_path, 2, stop_after=(1, stop)), *args, stop=stop)
    (out / "RUN.json").write_text(json.dumps({"bench": "humanevalplus", "engine": cfg["engine"], "thinking": "off",
                                              "loops": {"asked": 2, "loops": 2}}))
    s = dory.summary(out)
    a, b, c = s["passes"]
    assert (a["replies"], a["complete"], a["loops"], a["cut_at_budget"], a["median_tokens_a_reply"]) == (4, True, [2], 0, 20)
    assert a["decode_tok_s"] == 200.0 and a["card_mib_peak"] == 9004 and "repeats" not in a
    assert b["repeats"] == {"tasks": 2, "same_bytes": 2, "differing": []}
    assert (c["replies"], c["complete"], c["repeats"]["tasks"]) == (1, False, 1)
