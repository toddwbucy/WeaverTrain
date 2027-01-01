"""DORY (scripts/codebench/dory.py): s121's benchmarks on a second model, one loop level per card.
No model and no card: the server is a stub."""

from __future__ import annotations

import json
import os
import signal
import struct
import subprocess
import sys
import threading
import time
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

    def card_state(self):
        return {"mib": 9000 + self.calls, "temp_c": 80.0 + self.calls, "clock_mhz": 1635, "watts": 249.5,
                "thermal_slow_us": 1_000_000 + 2_500_000 * self.calls}

    def host_memory(self):
        return {"rss_mib": 700 + self.calls}


def run_generate(tmp, loops=2, n=5, **kw):
    cfg = dory.with_loops(CFG, loops)
    make = kw.pop("make", None) or (lambda bus, log: Stub(tmp, loops))
    return dory.generate(cfg, "humanevalplus", tmp / "pass-1", make, "bus-a", {"gguf_sha256": "x"}, tasks(n),
                         {"snapshot": "s"}, {"guest_index": 1, "uuid": "GPU-x"}, **kw)


def test_every_reply_line_carries_the_loop_count_and_the_engine(tmp_path):
    seen = []
    meta = run_generate(tmp_path, loops=3, on_start=lambda facts, seg: seen.append(facts))
    rows = cb.read_jsonl(tmp_path / "pass-1" / "replies.jsonl")
    assert [r["task_id"] for r in rows] == [f"Toy/{i:02d}" for i in range(5)]
    assert {(r["loops"], r["engine"], r["bus"], r["card"], r["guest_index"]) for r in rows} == {(3, CFG["engine"], "bus-a", 0, 1)}
    assert [r["card_mib"] for r in rows] == [9001, 9002, 9003, 9004, 9005] and meta["card_mib_peak"] == 9005
    assert [(r["card_temp_c"], r["card_clock_mhz"], r["card_watts"], r["card_thermal_slow_us"]) for r in rows] == \
        [(80.0 + i, 1635, 249.5, 1_000_000 + 2_500_000 * i) for i in range(1, 6)]
    seg = meta["segments"][0]
    assert seg["card_at_ready"]["thermal_slow_us"] == 1_000_000 and seg["card_at_end"]["thermal_slow_us"] == 13_500_000
    assert seg["thermal_slow_seconds"] == 12.5 and meta["thermal_slow_seconds"] == 12.5
    assert seen == [meta["cards"][0]["server"]] and meta["loops"]["loops"] == 3 and meta["hard_stops"] == 0
    assert [(r["segment"], r["host_rss_mib"]) for r in rows] == [(0, 700 + i) for i in range(1, 6)]
    assert meta["segments"][0]["host_at_ready"]["server"] == {"rss_mib": 700} and "open" not in meta["segments"][0]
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


def test_a_trial_of_no_problem_is_refused_and_no_sample_is_every_problem():
    """`--sample 0` read as no sample at all, and the command went on to the whole benchmark."""
    ts = tasks(7)
    assert dory.trial(ts, None) == (ts, None)
    assert dory.trial(ts, 2) == ([ts[0], ts[3]], {"sample": 2, "task_ids": ["Toy/00", "Toy/03"]})
    for n in (0, -1, 8):
        with pytest.raises(cb.BenchError, match="DORY-SAMPLE"):
            dory.trial(ts, n)


@pytest.mark.parametrize("program", ["dory", "inkling"])
def test_the_command_with_sample_0_starts_no_pass(program, tmp_path, monkeypatch, capsys):
    import inkling
    mod = {"dory": dory, "inkling": inkling}[program]
    cfg = mod.load_config()
    name = f"{program}-trial"
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    spec = cb.bench_spec(cfg, "humanevalplus")
    snap = {"snapshot": "s", "tree_hash": "h", "tasks": 3}
    monkeypatch.setattr(cb, "load_tasks", lambda c, bench: (tasks(3), snap))
    monkeypatch.setattr(cb, "interpreter", lambda s: "python")
    monkeypatch.setattr(cb, "split_excluded", lambda s, ts: (ts, []))
    monkeypatch.setattr(mod, "base_model", lambda c: (tmp_path / "model.gguf", {"layers": COUNTS}))
    monkeypatch.setattr(cb, "card_identity", lambda buses: {b: {"guest_bus": b} for b in buses})
    monkeypatch.setattr(dory, "card_power", lambda bus: None)
    monkeypatch.setattr(mod, "server_factory", lambda *a, **k: None)
    monkeypatch.setattr(signal, "signal", lambda *a: None)   # main() sets handlers for a real pass; not in the test's process
    started = []
    monkeypatch.setattr(dory, "generate", lambda *a, **k: started.append(len(a[6])) or {"stopped": "test", "done": 0, "tasks": 0})
    out = tmp_path / name
    out.mkdir()
    (out / "RUN.json").write_text(json.dumps({
        "bench": "humanevalplus", "snapshot": snap, "validate": {"ok": True, "excluded": spec.get("exclude", {})},
        "sandbox": {"ok": True}}))
    argv = ["generate", name, "--thinking", "off", "--bus", "b", *(["--loops", "1"] if program == "dory" else [])]
    assert mod.main([*argv, "--sample", "0"]) == 1 and "DORY-SAMPLE: 0 of 3 problems" in capsys.readouterr().err
    assert started == []
    assert mod.main([*argv, "--sample", "2"]) == dory.STOPPED and mod.main(argv) == dory.STOPPED and started == [2, 3]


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
    assert a["card_temp_c"] == [81.0, 84.0] and a["card_clock_mhz"] == [1635, 1635] and a["thermal_slow_seconds"] == [10.0]
    assert b["repeats"] == {"tasks": 2, "same_bytes": 2, "differing": [], "tokens": {"compared": 2, "same": 2, "differing": []}}
    assert (c["replies"], c["complete"], c["repeats"]["tasks"]) == (1, False, 1)


def test_a_repeat_is_compared_by_its_text_and_the_token_ids_are_counted_beside_it(tmp_path):
    """Two passes that give the same text give the same reply, whatever token ids their rows hold: a pass from before
    the ids were kept holds none. The ids are compared where both passes hold them, and are counted apart."""
    out = tmp_path / "dory-k2-trial"
    cfg = dory.with_loops(CFG, 2)
    args = ("bus-a", {"gguf_sha256": "x"}, tasks(4), {"snapshot": "s"}, {"guest_index": 0})
    for k in (1, 2):
        dory.generate(cfg, "humanevalplus", out / f"pass-{k}", lambda bus, log: Stub(tmp_path, 2), *args)
    (out / "RUN.json").write_text(json.dumps({"bench": "humanevalplus", "engine": cfg["engine"], "thinking": "off",
                                              "loops": {"asked": 2, "loops": 2}}))
    assert dory.summary(out)["passes"][1]["repeats"] == {"tasks": 4, "same_bytes": 4, "differing": [],
                                                         "tokens": {"compared": 4, "same": 4, "differing": []}}
    path = out / "pass-2" / "replies.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["tokens"] = [1, 2, 12]      # the same text from other ids
    del rows[1]["tokens"]               # a row from before the ids were kept
    rows[2]["content"] += " "           # another text from the same ids
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ids = [r["task_id"] for r in rows]
    assert dory.summary(out)["passes"][1]["repeats"] == {"tasks": 4, "same_bytes": 3, "differing": [ids[2]],
                                                         "tokens": {"compared": 3, "same": 2, "differing": [ids[0]]}}
    first = out / "pass-1" / "replies.jsonl"
    rows = [json.loads(line) for line in first.read_text().splitlines()]
    del rows[3]["tokens"]               # and a row of the first pass from before the ids were kept
    first.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert dory.summary(out)["passes"][1]["repeats"] == {"tasks": 4, "same_bytes": 3, "differing": [ids[2]],
                                                         "tokens": {"compared": 2, "same": 1, "differing": [ids[0]]}}


# ------------------------------------------------------------------ DORY-POWER: a hard stop
CHILD = """
import sys, time
from pathlib import Path
sys.path[:0] = {paths!r}
import test_dory as T
tmp = Path(sys.argv[1])


class Hang(T.Stub):
    def post(self, path, body):
        if path == "/completion" and self.calls == 2:
            (tmp / "in-problem-3").write_text("")  # the third problem is being answered
            time.sleep(600)
        return super().post(path, body)


T.run_generate(tmp, n=6, make=lambda bus, log: Hang(tmp, 2))
"""


def killed_mid_problem(tmp_path: Path) -> Path:
    """A generating process with a stub server, killed with SIGKILL while its third problem is answered."""
    script = tmp_path / "child.py"
    script.write_text(CHILD.format(paths=[str(REPO / "scripts" / "codebench"), str(REPO / "scripts" / "grader"),
                                          str(REPO / "tests")]))
    child = subprocess.Popen([sys.executable, str(script), str(tmp_path)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.time() + 120
    while not (tmp_path / "in-problem-3").exists():
        assert child.poll() is None, child.stderr.read().decode()[-2000:]
        assert time.time() < deadline, "the child never reached its third problem"
        time.sleep(0.05)
    os.kill(child.pid, signal.SIGKILL)
    assert child.wait(60) == -signal.SIGKILL
    return tmp_path / "pass-1"


def test_a_pass_killed_mid_problem_resumes_with_no_reply_lost_or_doubled(tmp_path):
    p = killed_mid_problem(tmp_path)
    kept = (p / "replies.card0.jsonl").read_bytes()
    assert [json.loads(ln)["task_id"] for ln in kept.splitlines()] == ["Toy/00", "Toy/01"] and kept.endswith(b"\n")
    seg = json.loads((p / "pass.partial.json").read_text())["segments"]
    assert len(seg) == 1 and seg[0]["open"] is True and seg[0]["server"]["loops"]["loops"] == 2 and "ended_at" not in seg[0]
    assert not (p / "pass.json").exists() and not (p / "replies.jsonl").exists()
    made = []
    meta = run_generate(tmp_path, n=6, make=lambda bus, log: made.append(Stub(tmp_path, 2)) or made[-1])
    rows = cb.read_jsonl(p / "replies.jsonl")
    assert [r["task_id"] for r in rows] == [f"Toy/{i:02d}" for i in range(6)]  # each once
    assert [r["segment"] for r in rows] == [0, 0, 1, 1, 1, 1] and made[0].calls == 4
    assert (p / "replies.card0.jsonl").read_bytes().startswith(kept)  # the two replies before the stop are those bytes
    a, b = meta["segments"]
    assert (a["stopped"], a["from_task"], a["to_task"], a["ended_at"]) == ("hard stop", 0, 2, None) and "open" not in a
    assert a["seconds"] == rows[1]["segment_seconds"] and a["seconds_are"] == "to its last reply"
    assert (b["stopped"], b["from_task"], b["to_task"]) == (None, 2, 6) and b["server"]["loops"]["loops"] == 2
    assert meta["hard_stops"] == 1 and meta["seconds"] == round(a["seconds"] + b["seconds"], 1)
    assert json.loads((p / "pass.json").read_text())["hard_stops"] == 1 and not (p / "pass.partial.json").exists()


def test_a_write_the_power_cut_is_kept_aside_and_its_problem_asked_again(tmp_path):
    p = killed_mid_problem(tmp_path)
    kept = (p / "replies.card0.jsonl").read_bytes()
    torn = b'{"answer": "def add(a, b):", "task_id": "Toy/02", "con'
    with open(p / "replies.card0.jsonl", "ab") as f:
        f.write(torn)
    meta = run_generate(tmp_path, n=6)
    assert (p / "replies.card0.jsonl.torn-1").read_bytes() == torn
    assert (p / "replies.card0.jsonl").read_bytes().startswith(kept + b'{"answer"') and torn not in (p / "replies.card0.jsonl").read_bytes()
    rows = cb.read_jsonl(p / "replies.jsonl")
    assert [r["task_id"] for r in rows] == [f"Toy/{i:02d}" for i in range(6)] and [r["segment"] for r in rows] == [0, 0, 1, 1, 1, 1]
    assert meta["segments"][0]["to_task"] == 2


def test_a_hard_stop_before_the_first_reply_or_twice_running(tmp_path):
    cfg = dory.with_loops(CFG, 2)
    p = tmp_path / "pass-1"
    p.mkdir()
    fixed_run = run_generate(tmp_path / "other", n=3)  # a finished pass, for the fixed members of the record
    part = {k: fixed_run[k] for k in dory.FIXED} | {"step": "generate", "buses": ["bus-a"], "card_shift": 0, "segments": [
        {"started_at": "t0", "from_task": 0, "bus": "bus-a", "identity": None, "code": {}, "open": True},
        {"started_at": "t1", "from_task": 0, "bus": "bus-a", "identity": None, "code": {}, "open": True,
         "server": {"loops": {"loops": 2}}}]}
    (p / "pass.partial.json").write_text(json.dumps(part))
    meta = dory.generate(cfg, "humanevalplus", p, lambda bus, log: Stub(tmp_path, 2), "bus-a", {"gguf_sha256": "x"},
                         tasks(3), {"snapshot": "s"}, {"guest_index": 1, "uuid": "GPU-x"})
    assert [(s["stopped"], s["from_task"], s["to_task"], s["seconds"]) for s in meta["segments"][:2]] == \
        [("hard stop", 0, 0, 0.0), ("hard stop", 0, 0, 0.0)]
    assert meta["hard_stops"] == 2 and [r["segment"] for r in cb.read_jsonl(p / "replies.jsonl")] == [2, 2, 2]


def test_a_hard_stop_between_the_two_last_files_finishes_the_pass(tmp_path):
    done = run_generate(tmp_path, n=3)
    p = tmp_path / "pass-1"
    record = json.loads((p / "pass.json").read_text())
    partial = {k: v for k, v in record.items() if k not in ("loops", "code", "started_at", "ended_at", "seconds", "cards",
                                                             "card_mib_peak", "replies_sha256", "hard_stops", "thermal_slow_seconds")}
    (p / "pass.partial.json").write_text(json.dumps(partial))
    (p / "pass.json").rename(p / "pass.json.aside")  # as if the power went after replies.jsonl, before pass.json

    def make(bus, log):
        raise AssertionError("every problem has its reply; no server")

    again = run_generate(tmp_path, n=3, make=make)
    assert again["replies_sha256"] == done["replies_sha256"] and len(again["segments"]) == 2
    (p / "pass.json").rename(p / "pass.json.aside2")
    (p / "pass.partial.json").write_text(json.dumps(partial))
    (p / "replies.jsonl").write_text((p / "replies.jsonl").read_text().replace("Toy/00", "Toy/0x"))
    with pytest.raises(cb.BenchError, match="replies.jsonl is not the replies on disk"):
        run_generate(tmp_path, n=3, make=make)


def test_a_whole_line_that_is_no_reply_stops_the_run(tmp_path):
    p = killed_mid_problem(tmp_path)
    with open(p / "replies.card0.jsonl", "ab") as f:
        f.write(b"\x00\x00\x00\n")
    with pytest.raises(cb.BenchError, match="line 3 of replies.card0.jsonl is whole but is no reply"):
        run_generate(tmp_path, n=6)
    assert not list(p.glob("*.torn-*"))
    orphan = tmp_path / "orphan" / "pass-1"
    orphan.mkdir(parents=True)
    (orphan / "replies.card0.jsonl").write_bytes((p / "replies.card0.jsonl").read_bytes())
    with pytest.raises(cb.BenchError, match="holds replies and no record of their pass"):
        run_generate(tmp_path / "orphan", n=6)


def test_run_json_is_written_whole_and_only_on_a_change(tmp_path):
    run = dory.update_run(tmp_path, bench="b", loops={"asked": 2})
    stamp = (tmp_path / "RUN.json").stat().st_mtime_ns
    assert dory.update_run(tmp_path, loops={"asked": 2}) == run and (tmp_path / "RUN.json").stat().st_mtime_ns == stamp
    assert dory.update_run(tmp_path, loops={"asked": 2, "loops": 2})["loops"]["loops"] == 2
    assert json.loads((tmp_path / "RUN.json").read_text()) == {"bench": "b", "loops": {"asked": 2, "loops": 2}}
    assert not list(tmp_path.glob("*.tmp"))
    dory.on_server_start(tmp_path, 1, {"loops": {"asked": 2, "loops": 2, "n_layer": 76}},
                         {"started_at": "t", "bus": "bus-a", "power": {"limit_w": 250.0}, "host_at_ready": {"server": {"rss_mib": 9}}})
    got = json.loads((tmp_path / "RUN.json").read_text())
    assert got["loops"]["n_layer"] == 76 and got["server_starts"] == [
        {"pass": 1, "at": "t", "bus": "bus-a", "loops": 2, "power": {"limit_w": 250.0}, "host_at_ready": {"server": {"rss_mib": 9}}}]


# ------------------------------------------------------------------ DORY-MEMORY and DORY-POWER-CAP
def test_host_memory_is_read_from_proc(tmp_path):
    (tmp_path / "41").mkdir()
    (tmp_path / "41" / "status").write_text("Name:\tllama-server\nVmHWM:\t 9437184 kB\nVmRSS:\t 8388608 kB\n"
                                              "RssAnon:\t 1048576 kB\nRssFile:\t 7340032 kB\nRssShmem:\t       0 kB\nThreads:\t17\n")
    assert dory.proc_memory(41, tmp_path) == {"rss_peak_mib": 9216, "rss_mib": 8192, "anon_mib": 1024, "file_mib": 7168, "shmem_mib": 0}
    assert dory.proc_memory(42, tmp_path) is None
    assert dory.proc_memory(os.getpid())["rss_mib"] > 0
    info = tmp_path / "meminfo"
    info.write_text("MemTotal:       65536000 kB\nMemFree:         1000000 kB\nMemAvailable:   32768000 kB\n")
    assert dory.host_meminfo(info) == {"total_mib": 64000, "available_mib": 32000}
    assert dory.host_meminfo()["total_mib"] > 0


def test_the_cards_power_cap_is_read_by_bus(monkeypatch):
    monkeypatch.setattr(gs, "smi", lambda args: ["00000000:01:00.0, 250.00, 300.00, 100.00, 300.00",
                                                 "00000000:02:00.0, 300.00, 300.00, 100.00, 300.00",
                                                 "00000000:05:00.0, [N/A], [N/A], [N/A], [N/A]"])
    got = dory.card_power("0000:01:00.0")
    assert {k: got[k] for k in ("bus", "limit_w", "default_limit_w", "min_limit_w", "max_limit_w")} == \
        {"bus": "0000:01:00.0", "limit_w": 250.0, "default_limit_w": 300.0, "min_limit_w": 100.0, "max_limit_w": 300.0}
    assert dory.card_power("00000000:02:00.0")["limit_w"] == 300.0 and dory.card_power("00000000:05:00.0")["limit_w"] is None
    with pytest.raises(cb.BenchError, match="DORY-POWER-CAP"):
        dory.card_power("00000000:09:00.0")


def test_the_cards_state_is_read_by_bus(tmp_path, monkeypatch):
    monkeypatch.setattr(gs, "smi", lambda args: ["00000000:01:00.0, 9321, 87.47, 1635, 249.52, 67, 1578441123, 0",
                                                 "00000000:02:00.0, 11, [N/A], 210, 23.40, [N/A], 2165250729, 0"])
    cfg = cb.server_config(dory.with_loops(CFG, 1))
    at = lambda bus, cpu=False: dory.Server(cfg, tmp_path / "bin", tmp_path / "m.gguf", bus, tmp_path / "l", COUNTS, cpu)  # noqa: E731
    assert at("0000:01:00.0").card_state() == {"mib": 9321, "temp_c": 87.47, "clock_mhz": 1635, "watts": 249.52,
                                               "fan_pct": 67, "thermal_slow_us": 1578441123, "hw_thermal_slow_us": 0}
    other = at("00000000:02:00.0").card_state()
    assert (other["mib"], other["temp_c"], other["fan_pct"], other["thermal_slow_us"]) == (11, None, None, 2165250729)
    assert at("cpu", cpu=True).card_state() == {} and at("cpu", cpu=True).host_memory() is None
    with pytest.raises(cb.BenchError, match="no single card"):
        at("00000000:03:00.0").card_state()
    assert dory.slowed({"thermal_slow_us": 1_000_000}, 3_500_000) == 2.5
    assert dory.slowed({}, 3_500_000) is None and dory.slowed(None, None) is None and dory.slowed({"thermal_slow_us": 5}, None) is None


def test_a_hard_stopped_segment_counts_its_slowdown_to_its_last_reply(tmp_path):
    p = killed_mid_problem(tmp_path)
    meta = run_generate(tmp_path, n=6)
    a, b = meta["segments"]
    assert a["thermal_slow_seconds"] == 5.0 and b["thermal_slow_seconds"] == 10.0 and meta["thermal_slow_seconds"] == 15.0
    assert json.loads((p / "pass.json").read_text())["thermal_slow_seconds"] == 15.0


def test_the_power_cap_is_in_the_pass_and_each_segment(tmp_path):
    cap = {"bus": "bus-a", "limit_w": 250.0}
    meta = run_generate(tmp_path, n=2, power=cap)
    assert meta["segments"][0]["power"] == cap and meta["cards"][0]["power"] == cap


def test_a_round_runs_the_primary_configuration_before_humanevalplus_with_thinking_on(capsys):
    """DORY-ORDER: five configurations, each once; the thinking-off pair first, full BigCodeBench last."""
    order = list(dory.ROUND_ORDER)
    assert sorted(order) == sorted([("humanevalplus", "off"), ("humanevalplus", "on"), ("bigcodebench-hard", "off"),
                                    ("bigcodebench-hard", "on"), ("bigcodebench", "off")])
    assert order.index(("bigcodebench-hard", "on")) < order.index(("humanevalplus", "on"))
    assert order[:2] == [("humanevalplus", "off"), ("bigcodebench-hard", "off")] and order[-1] == ("bigcodebench", "off")
    assert dory.main(["order"]) == 0
    assert capsys.readouterr().out.splitlines() == ["humanevalplus off", "bigcodebench-hard off", "bigcodebench-hard on",
                                                    "humanevalplus on", "bigcodebench off"]
    assert dory.main(["order", "some-run"]) == 1
    assert dory.main(["generate"]) == 1 and dory.main(["report"]) == 1
