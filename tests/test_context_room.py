"""s98 (docs/context-room-brief.md): the context room driver, without a GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import context_room as cr  # noqa: E402

LOG = """\
llama_model_load_from_file_impl: using device CUDA0 (NVIDIA RTX A6000) (0000:02:00.0) - 48291 MiB free
room: load model
load_tensors:   CPU_Mapped model buffer size =   416.50 MiB
load_tensors:        CUDA0 model buffer size = 29250.52 MiB
room: load adapter
llama_adapter_lora_init_impl:      CUDA0 LoRA buffer size =   120.25 MiB
room: context 1 make
llama_kv_cache:      CUDA0 KV buffer size =  8192.00 MiB
sched_reserve:      CUDA0 compute buffer size =   284.01 MiB
sched_reserve:  CUDA_Host compute buffer size =    80.01 MiB
room: context 1 made
room: context 2 make
llama_kv_cache:      CUDA0 KV buffer size =  4352.00 MiB
sched_reserve:      CUDA0 compute buffer size =   300.00 MiB
sched_reserve:      CUDA0 compute buffer size =   310.00 MiB
room: context 2 adapter attached
room: context 2 made
"""


def test_the_log_gives_each_contexts_buffers():
    e = cr.parse_log(LOG)
    assert e["device_bus"] == "0000:02:00.0" and e["model_mib"] == 29250.52 and e["lora_mib"] == 120.25
    assert e["contexts"]["1"] == {"kv_mib": [8192.0], "compute_mib": {"CUDA0": 284.01, "CUDA_Host": 80.01}}
    assert e["contexts"]["2"] == {"kv_mib": [4352.0], "compute_mib": {"CUDA0": 310.0}}  # the last reserve stands


@pytest.mark.parametrize("rc, result, log, verdict", [
    (0, {"status": "ok"}, "", "pass"),
    (3, {"status": "alloc_failed"}, "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB on "
                                     "device 0: cudaMalloc failed: out of memory", "memory"),
    (134, None, "CUDA error: out of memory\n  current device: 0", "memory"),
    (3, {"status": "alloc_failed"}, "failed to allocate buffer for kv cache", "stop"),
    (5, {"status": "model_failed"}, "", "stop"),
    (0, {"status": "prefill_failed"}, "", "stop"),
])
def test_only_a_memory_failure_is_a_no(rc, result, log, verdict):
    assert cr.classify(rc, result, log) == verdict


def test_bisect_probes_the_maximum_first_then_bisects():
    limit = 73728
    found, tried = cr.bisect(lambda n: n <= limit)
    assert found == limit and tried[0] == 131072 and tried[1] == 4096
    assert len(tried) <= 2 + 7  # 124 grid steps: at most 7 halvings
    assert all((n - 4096) % 1024 == 0 for n in tried)


def test_bisect_takes_the_maximum_when_it_passes_and_none_when_nothing_fits():
    assert cr.bisect(lambda n: True) == (131072, [131072])
    assert cr.bisect(lambda n: False) == (None, [131072, 4096])


GPUS = ["0, 00000000:01:00.0", "1, 00000000:02:00.0", "2, 00000000:41:00.0"]


def test_the_card_is_found_by_bus_and_refused_when_busy():
    assert cr.card_index("00000000:02:00.0", GPUS, []) == 1
    assert cr.card_index("0000:02:00.0", GPUS, ["829537, 00000000:01:00.0"]) == 1
    with pytest.raises(cr.RoomError, match="runs a compute process"):
        cr.card_index("00000000:02:00.0", GPUS, ["1234, 00000000:02:00.0"])
    with pytest.raises(cr.RoomError, match="no single card"):
        cr.card_index("00000000:09:00.0", GPUS, [])


SERVER = """\
prompt eval time =   14392.54 ms / 14991 tokens (    0.96 ms per token,  1041.58 tokens per second)
       eval time =   22569.24 ms /   430 tokens (   52.49 ms per token,    19.05 tokens per second)
      total time =   36961.78 ms / 15421 tokens
prompt eval time =     190.00 ms /   197 tokens (    0.96 ms per token,  1036.00 tokens per second)
       eval time =    3000.00 ms /    80 tokens (   37.50 ms per token,    26.67 tokens per second)
"""


def test_the_watch_reads_each_call_and_compares_like_lengths():
    assert cr.calls(SERVER) == [(14991, 19.05), (197, 26.67)]
    before = [(15000, 19.0)] * 3 + [(200, 26.0)] * 3
    assert cr.change(before, [(15100, 19.0), (210, 26.0)]) is None  # fewer than three to compare
    assert cr.change(before, [(15100, 19.0), (210, 26.0), (230, 26.0)]) == 0.0
    slow = cr.change(before, [(15100, 17.1), (210, 23.4), (230, 23.4)])
    assert slow == pytest.approx(-0.10)
    assert cr.change(before, [(9000, 5.0)] * 5) is None  # no like length before


def test_the_watch_stops_the_measurement_past_five_percent(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    one = logs / "002-x.server.log"
    one.write_text(SERVER * 3)
    at = cr.log_sizes(logs)
    ctx = {"watch": logs, "watch_at": at, "watch_before": cr.read_calls(logs, at, before=True)}
    assert len(ctx["watch_before"]) == 6
    (logs / "003-y.server.log").write_text(SERVER.replace("19.05 tokens", "19.00 tokens") * 3)
    cr.watch(ctx)
    assert ctx["watch_last"]["change"] == pytest.approx(0.0, abs=0.01)
    with open(one, "a") as f:
        f.write(SERVER.replace("19.05 tokens", "15.00 tokens").replace("26.67 tokens", "20.00 tokens") * 6)
    with pytest.raises(cr.RoomError, match="CR-WATCH"):
        cr.watch(ctx)


def test_outputs_stay_new_and_outside_the_repository(tmp_path):
    d = cr.new_dir(tmp_path / "run")
    with pytest.raises(cr.RoomError, match="must be new"):
        cr.new_dir(d)
    with pytest.raises(cr.RoomError, match="outside the repository"):
        cr.new_dir(cr.REPO / "docs" / "room-test-never-made")


def test_the_watch_waits_quietly_until_three_calls_compare(tmp_path):
    """Too few forward calls to compare is not a stop (the first s98 launch crashed here)."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "002-x.server.log").write_text(SERVER * 3)
    at = cr.log_sizes(logs)
    ctx = {"watch": logs, "watch_at": at, "watch_before": cr.read_calls(logs, at, before=True)}
    cr.watch(ctx)
    assert ctx["watch_last"]["change"] is None and ctx["watch_last"]["during"] == 0


def test_a_crash_keeps_the_run_record_marked_failed(tmp_path, monkeypatch):
    build = tmp_path / "build"
    build.mkdir()
    binary = build / "room"
    binary.write_bytes(b"x")
    src = cr.commit_identity()["files"]["scripts/context_room/room.cpp"]
    (build / "build.json").write_text(json.dumps({"binary": str(binary), "binary_sha256": cr.sha256_file(binary),
                                                  "source_sha256": src}))
    logs = tmp_path / "logs"
    logs.mkdir()
    for k, v in {"WEAVER_TRAIN_ROOM_MODEL": binary, "WEAVER_TRAIN_ROOM_LORA": binary,
                 "WEAVER_TRAIN_ROOM_GPU_BUS": "00000000:02:00.0"}.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.setattr(cr, "fit_series", lambda ctx, s, full=False: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        cr.run(build, tmp_path / "out", logs)
    rec = json.loads((tmp_path / "out" / "run.json").read_text())
    assert rec["status"] == "failed" and rec["error"].startswith("ZeroDivisionError")


def test_full_prefill_tests_every_step_with_the_whole_window(monkeypatch):
    """CR-FIT-FULL: every bisection step is a full prefill; the size found needs no separate confirm."""
    calls = []

    def fake_probe(ctx, *, contexts, size, cache, mode, adapter, tag):
        calls.append((mode, size, tag))
        return {"tag": tag, "verdict": "pass" if size <= 60416 else "memory"}

    monkeypatch.setattr(cr, "probe", fake_probe)
    monkeypatch.setattr(cr, "watch", lambda ctx: None)
    out = cr.fit_series({}, cr.SERIES[3], full=True)
    assert out["found"] == 60416 and out["confirmed"] is True and out["method"] == "full-prefill"
    assert {m for m, _, _ in calls} == {"confirm"} and out["confirm_tag"] == "s4-full-60416"
    calls.clear()
    out = cr.fit_series({}, cr.SERIES[3], full=False)
    assert [m for m, _, _ in calls].count("confirm") == 1 and out["method"] == "qm-fit"


# ---------------------------------------------------------------------- one probe, with a stand-in engine
ENGINE = """#!/usr/bin/env python3
import json, sys
print({line!r}, file=sys.stderr)
print(json.dumps({{"status": {status!r}}}))
sys.exit({code})
"""
DEVICE = "llama_model_load_from_file_impl: using device CUDA0 (NVIDIA RTX A6000) ({bus}) - 48291 MiB free"


def one_probe(tmp_path, monkeypatch, line, status="ok", code=0):
    binary = tmp_path / "room"
    binary.write_text(ENGINE.format(line=line, status=status, code=code))
    binary.chmod(0o755)
    (tmp_path / "logs").mkdir(exist_ok=True)
    monkeypatch.setattr(cr, "check_card", lambda bus: 1)
    monkeypatch.setattr(cr.Peak, "run", lambda self: None)
    ctx = {"binary": str(binary), "model": "m.gguf", "lora": "l.gguf", "text": tmp_path / "t.txt", "out": tmp_path,
           "bus": "0000:02:00.0", "code": {"commit": "c"}}
    return cr.probe(ctx, contexts=1, size=4096, cache="f16", mode="make", adapter=False, tag="p")


def test_a_probe_that_passes_shows_its_card_in_the_log(tmp_path, monkeypatch):
    """With no "using device" line the card check was skipped, and the probe passed on a card that nobody saw."""
    rec = one_probe(tmp_path, monkeypatch, DEVICE.format(bus="0000:02:00.0"))
    assert rec["verdict"] == "pass" and rec["engine"]["device_bus"] == "0000:02:00.0"
    with pytest.raises(cr.RoomError, match="CR-CARD: the engine ran on 0000:01:00.0"):
        one_probe(tmp_path, monkeypatch, DEVICE.format(bus="0000:01:00.0"))
    with pytest.raises(cr.RoomError, match="CR-CARD: the engine's log does not show its card"):
        one_probe(tmp_path, monkeypatch, "no such line")
    rows = [json.loads(ln) for ln in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and rows[2]["engine"]["device_bus"] is None      # the record of the refused probe stays


def test_a_probe_that_ends_for_memory_before_the_card_is_named_is_still_a_no(tmp_path, monkeypatch):
    rec = one_probe(tmp_path, monkeypatch, cr.MEMORY_MARKERS[0], status="failed", code=1)
    assert rec["verdict"] == "memory" and rec["engine"]["device_bus"] is None
