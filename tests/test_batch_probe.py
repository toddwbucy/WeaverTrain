"""s101 (docs/batch-replay-brief.md): the batch probe driver, without a GPU."""

from __future__ import annotations

import hashlib
import inspect
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import batch_probe as bp  # noqa: E402


# ---------------------------------------------------------------------- plans
def test_the_cobatch_plans_cover_every_k_both_prefills_and_one_reference():
    for name, lora in (("m3", False), ("m4", True)):
        steps = bp.plan(name)
        assert steps[0]["tag"] == f"{name}-ref" and steps[0]["dump"] == f"ref-{name}"
        assert len(steps[0]["prompts"]) == 16 and steps[0]["mode"] == "solo"
        rest = steps[1:]
        assert [(s["tag"]) for s in rest[:2]] == [f"{name}a-k1", f"{name}b-k1"]
        assert sorted({len(s["prompts"]) for s in rest}) == list(bp.KS)
        assert {s["prefill"] for s in rest} == {"solo", "joint"}
        assert all(s["ref"] == f"ref-{name}" and s["repeats"] == bp.TIMED_REPEATS for s in rest)
        assert all(s["lora"] is lora for s in steps)  # the solo reference carries the adapter too
        for s in rest:  # stream i is always prompt i
            assert s["prompts"] == [bp.p(i) for i in range(len(s["prompts"]))]


def test_run_to_run_plans():
    m1a = bp.plan("m1a")
    assert len(m1a) == 1 and m1a[0]["repeats"] == 20 and m1a[0]["dump"] and "ref" not in m1a[0]
    m1b = bp.plan("m1b")
    assert len(m1b) == 20 and m1b[0]["dump"] == "ref-m1b"
    assert all(s["ref"] == "ref-m1b" and s.get("repeats", 1) == 1 for s in m1b[1:])
    ste = bp.plan("m1-ste")[0]
    assert ste["outputs"] == "last" and ste["window"] == bp.STE_WINDOW and "dump" not in ste


def test_the_shape_plan_varies_one_thing_at_a_time():
    steps = bp.plan("m2")
    assert steps[0]["dump"] == "ref-m2"
    tags = [s["tag"] for s in steps[1:]]
    assert [f"m2-ubatch-{u}" for u in bp.UBATCHES] == tags[:len(bp.UBATCHES)]
    assert all(s["ref"] == "ref-m2" and s["prompts"] == [bp.p(0)] for s in steps[1:])
    occ = [s for s in steps if s.get("occupy")]
    assert {(s["occupy"], s["kv_unified"]) for s in occ} == {("other", 0), ("other", 1), ("removed", 0),
                                                            ("removed", 1)}
    assert steps[-1]["outputs"] == "last"


def test_an_unknown_plan_is_refused():
    with pytest.raises(bp.BatchError):
        bp.plan("m9")


def test_argv_carries_every_setting(tmp_path):
    s = bp.step("x", "cobatch", [bp.p(0), bp.p(1)], prefill="joint", ref="ref-m4", lora=True, repeats=4)
    a = bp.argv_of(s, "/b/batch", tmp_path / "pr", tmp_path / "out", "/m.gguf", "/l.gguf")
    flag = lambda k: a[a.index(k) + 1]  # noqa: E731
    assert flag("--mode") == "cobatch" and flag("--prefill") == "joint" and flag("--repeats") == "4"
    assert flag("--lora") == "/l.gguf" and flag("--ref-dir") == str(tmp_path / "out" / "ref-m4")
    assert a.count("--prompt") == 2 and flag("--window") == str(bp.WINDOW) and flag("--gen") == str(bp.GEN)
    assert "--dump-dir" not in a and "--occupy" not in a
    s = bp.step("y", "solo", [bp.p(0)], occupy="removed", occupy_prompt=bp.p(1), kv_unified=1)
    a = bp.argv_of(s, "/b/batch", tmp_path / "pr", tmp_path / "out", "/m.gguf", "/l.gguf")
    assert a[a.index("--occupy") + 1] == "removed" and a[a.index("--kv-unified") + 1] == "1"
    assert a[a.index("--occupy-tokens") + 1] == str(bp.OCCUPY_TOKENS) and "--lora" not in a


# ---------------------------------------------------------------------- the card
GPUS = ["0, 00000000:01:00.0", "1, 00000000:02:00.0"]


def test_an_idle_card_gives_its_index():
    assert bp.idle_index("0000:02:00.0", GPUS, [], {0: 38000, 1: 1}) == 1


@pytest.mark.parametrize("apps, used", [
    (["4242, 00000000:02:00.0"], {1: 1}),       # a compute process
    ([], {1: 100}),                             # memory in use, no listed process
])
def test_a_busy_card_waits(apps, used):
    assert bp.idle_index("0000:02:00.0", GPUS, apps, used) is None


def test_the_other_cards_work_does_not_count():
    assert bp.idle_index("0000:02:00.0", GPUS, ["9, 00000000:01:00.0"], {0: 38000, 1: 0}) == 1


def test_no_card_at_the_bus_is_an_error():
    with pytest.raises(bp.BatchError):
        bp.idle_index("0000:03:00.0", GPUS, [], {})


# ---------------------------------------------------------------------- prompts
def test_the_user_message_is_the_graders():
    import grader
    assert 'srv.call(system, "<<<TEXT\\n" + source + "\\nTEXT>>>"' in inspect.getsource(grader.translate_pass)
    assert bp.user_message("x y") == "<<<TEXT\nx y\nTEXT>>>"
    r = {"a": "A text", "b": "B text", "c": None, "d": None, "e": None}
    assert grader.input_of(r, "c") == "B text" and grader.input_of(r, "b") == "A text"


def test_pick_rows_takes_heldout_rows_of_the_run_in_order():
    db = sqlite3.connect(":memory:")
    db.execute('CREATE TABLE samples (row_id TEXT, "set" TEXT)')
    db.execute("CREATE TABLE bounce (bounce_id TEXT, run_id TEXT, row_id TEXT, a TEXT, b TEXT)")
    db.executemany("INSERT INTO samples VALUES (?, ?)", [("r3", "heldout,existing"), ("r1", "heldout,existing"),
                                                         ("r2", "existing"), ("r4", "training_sample")])
    for rid in ("r1", "r2", "r3", "r4"):
        db.execute("INSERT INTO bounce VALUES (?, ?, ?, ?, ?)", (f"x-{rid}", "002", rid, "A", "B"))
        db.execute("INSERT INTO bounce VALUES (?, ?, ?, ?, ?)", (f"y-{rid}", "003", rid, "A", "B"))
    rows = bp.pick_rows(db, "002")
    assert [r["row_id"] for r in rows] == ["r1", "r3"] and all(r["run_id"] == "002" for r in rows)


# ---------------------------------------------------------------------- results
def test_hash_runs_names_the_first_differing_row():
    recs = [{"rep": rep, "stream": 0, "pos": pos, "sha256": "h" + str(pos)} for rep in range(3) for pos in range(4)]
    recs[2 * 4 + 2]["sha256"] = "other"  # repeat 2, position 2
    assert bp.hash_runs(recs) == {"repeats": 3, "equal_to_first": 1, "differs": {2: (0, 2)}}


def run_line(rep, stream, dec_s, k, gen=128, equal=10, compared=10):
    return {"rep": rep, "stream": stream, "prompt_tokens": 300, "rows": 10, "compared": compared, "equal": equal,
            "first_diff": -1 if equal == compared else 305, "first_argmax_part": -1, "max_abs": 0.0, "nan_rows": 0,
            "prefill_seconds": 0.5, "decode_seconds": dec_s, "decode_tokens_total": k * (gen - 1)}


def test_rates_leave_out_the_warm_up():
    k = 2
    res = {"streams": k, "runs": [run_line(rep, s, 100.0 if rep == 0 else 2.54, k) for rep in range(4)
                                  for s in range(k)]}
    r = bp.rates(res, 128)
    assert r["repeats_timed"] == 3 and r["total_tps"] == pytest.approx(254 / 2.54)
    assert r["per_stream_tps"] == pytest.approx(r["total_tps"] / 2)


def write_run(out: Path, steps: list[dict]):
    out.mkdir()
    (out / "records").mkdir()
    (out / "run.json").write_text(json.dumps({"plan": "m3", "status": "done", "watch": None}))
    (out / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))


def test_the_table_counts_equal_rows_and_gains(tmp_path):
    def st(tag, k, equal):
        res = {"status": "ok", "mode": "cobatch", "streams": k, "gen": 128,
               "runs": [run_line(rep, s, 2.0 / (1 + 0.5 * (k - 1)), k, equal=equal) for rep in range(4)
                        for s in range(k)]}
        return {"tag": tag, "verdict": "pass", "seconds": 9.0, "smi_peak_mib": 31000, "result": res}

    write_run(tmp_path / "o", [{"tag": "m3a-k1", "verdict": "waited"}, st("m3a-k1", 1, 10), st("m3a-k2", 2, 7)])
    s = bp.summary(tmp_path / "o")
    k1, k2 = s["steps"]
    assert k1["streams_all_equal"] == 4 and k1["rows_equal"] == 40 and k1["first_diff"] is None
    assert k2["streams_all_equal"] == 0 and k2["rows_equal"] == 56 and k2["first_diff"] == 305
    t = bp.table(tmp_path / "o")
    assert "| m3a-k2 | 2 |" in t and "| 3.00 |" in t  # k 2 does 2 x 1.5 the work in the time: gain 3.00


# ---------------------------------------------------------------------- the run, with a stub probe
STUB = """#!/usr/bin/env python3
import json, sys
a = sys.argv[1:]
arg = lambda k, d=None: a[a.index(k) + 1] if k in a else d
prompts = [a[i + 1] for i, x in enumerate(a) if x == "--prompt"]
k = len(prompts) if arg("--mode") == "cobatch" else 1
open(arg("--records"), "w").write(json.dumps({"rep": 0, "stream": 0, "pos": 0, "sha256": "x"}) + "\\n")
print("llama_model_load_from_file_impl: using device CUDA0 (NVIDIA RTX A6000) (0000:02:00.0) - 1 MiB free",
      file=sys.stderr)
runs = [{"rep": 0, "stream": i, "prompt_tokens": 3, "rows": 2, "compared": 0, "equal": 0, "first_diff": -1,
         "first_argmax_part": -1, "max_abs": 0, "nan_rows": 0, "prefill_seconds": 0.1, "decode_seconds": 0.1,
         "decode_tokens_total": 1} for i in range(len(prompts))]
print(json.dumps({"mode": arg("--mode"), "streams": k, "gen": 16, "runs": runs, "status": "ok"}))
"""


@pytest.fixture
def rig(tmp_path, monkeypatch):
    binary = tmp_path / "build" / "batch"
    binary.parent.mkdir()
    binary.write_text(STUB)
    binary.chmod(0o755)
    (binary.parent / "build.json").write_text(json.dumps({
        "binary": str(binary), "binary_sha256": bp.cr.sha256_file(binary),
        "source_sha256": bp.cr.sha256_file(bp.SOURCE)}))
    pr = tmp_path / "prompts"
    pr.mkdir()
    items = []
    for name in [bp.p(i) for i in range(2)] + ["to-ste-00.txt"]:
        (pr / name).write_text(name)
        items.append({"file": name, "sha256": hashlib.sha256(name.encode()).hexdigest()})
    (pr / "prompts.json").write_text(json.dumps({"run_id": "002", "prompts": items[:2], "to_ste": items[2]}))
    for f in ("m.gguf", "l.gguf"):
        (tmp_path / f).write_bytes(b"x")
    monkeypatch.setenv("WEAVER_TRAIN_BATCH_MODEL", str(tmp_path / "m.gguf"))
    monkeypatch.setenv("WEAVER_TRAIN_BATCH_LORA", str(tmp_path / "l.gguf"))
    monkeypatch.setenv("WEAVER_TRAIN_BATCH_GPU_BUS", "0000:02:00.0")
    monkeypatch.setattr(bp.cr.Peak, "run", lambda self: None)
    real = bp.tomllib.loads
    pin = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(bp.tomllib, "loads", lambda s: {**real(s), "base": {"gguf_sha256": pin}}
                        if "[base]" in s else real(s))
    (tmp_path / "watch").mkdir()
    return {"build": binary.parent, "prompts": pr, "out": tmp_path / "out", "watch": tmp_path / "watch"}


def test_a_plan_runs_every_step_and_records_it(rig, monkeypatch):
    monkeypatch.setattr(bp, "card_now", lambda bus: 1)
    r = bp.run("smoke", rig["build"], rig["prompts"], rig["out"], rig["watch"], False)
    assert r["status"] == "done"
    steps = [json.loads(ln) for ln in (rig["out"] / "steps.jsonl").read_text().splitlines()]
    assert [s["tag"] for s in steps] == ["smoke-ref", "smoke-k1", "smoke-k2"]
    assert all(s["verdict"] == "pass" and s["device_bus"] == "0000:02:00.0" for s in steps)
    assert (rig["out"] / "ref-smoke").is_dir()
    assert json.loads((rig["out"] / "run.json").read_text())["status"] == "done"


def test_a_busy_card_stops_the_plan_cleanly_and_resume_goes_on(rig, monkeypatch):
    answers = iter([1, None])  # idle for the first step, busy before the second
    monkeypatch.setattr(bp, "card_now", lambda bus: next(answers))
    r = bp.run("smoke", rig["build"], rig["prompts"], rig["out"], rig["watch"], False)
    assert r["status"] == "waited" and r["waited_before"] == "smoke-k1"
    assert bp.done_tags(rig["out"]) == {"smoke-ref"}
    monkeypatch.setattr(bp, "card_now", lambda bus: 1)
    r = bp.run("smoke", rig["build"], rig["prompts"], rig["out"], rig["watch"], True)
    assert r["status"] == "done"
    tags = [json.loads(ln)["tag"] for ln in (rig["out"] / "steps.jsonl").read_text().splitlines()]
    assert tags == ["smoke-ref", "smoke-k1", "smoke-k1", "smoke-k2"]  # the wait, then the step itself


def test_a_failed_step_stops_the_plan(rig, monkeypatch):
    monkeypatch.setattr(bp, "card_now", lambda bus: 1)
    Path(rig["build"] / "batch").write_text(STUB.replace('"status": "ok"', '"status": "decode_failed"'))
    b = json.loads((rig["build"] / "build.json").read_text())
    b["binary_sha256"] = bp.cr.sha256_file(rig["build"] / "batch")
    (rig["build"] / "build.json").write_text(json.dumps(b))
    with pytest.raises(bp.BatchError, match="smoke-ref failed"):
        bp.run("smoke", rig["build"], rig["prompts"], rig["out"], rig["watch"], False)
    assert json.loads((rig["out"] / "run.json").read_text())["status"] == "failed"


def test_a_changed_prompt_is_refused(rig, monkeypatch):
    monkeypatch.setattr(bp, "card_now", lambda bus: 1)
    (rig["prompts"] / bp.p(1)).write_text("changed")
    with pytest.raises(bp.BatchError, match="changed"):
        bp.run("smoke", rig["build"], rig["prompts"], rig["out"], rig["watch"], False)


def test_a_model_other_than_the_graders_base_is_refused(rig, monkeypatch):
    monkeypatch.setattr(bp, "card_now", lambda bus: 1)
    (Path(bp.os.environ["WEAVER_TRAIN_BATCH_MODEL"])).write_bytes(b"other")
    with pytest.raises(bp.BatchError, match="grader's base"):
        bp.run("smoke", rig["build"], rig["prompts"], rig["out"], rig["watch"], False)


# ---------------------------------------------------------------------- the watch
def call_text(n: int, rate: float) -> str:
    return (f"prompt eval time =   100.00 ms / {n:5d} tokens (    0.90 ms per token,  1000.00 tokens per second)\n"
            f"       eval time =   500.00 ms /    90 tokens (   50.00 ms per token, {rate:6.2f} tokens per second)\n")


def test_an_arm_change_between_runs_does_not_stop_the_plan(tmp_path):
    d = tmp_path / "logs"
    d.mkdir()
    base = d / "003-base.server.log"
    base.write_text("".join(call_text(14600, 20.0) for _ in range(10)))
    since = {base.name: base.stat().st_size}  # the plan starts: only base calls exist
    (d / "004-adapter.server.log").write_text("".join(call_text(14600, 16.8) for _ in range(10)))
    per = bp.per_log_calls(d, since)
    assert per["004-adapter.server.log"][0] == []  # a run begun after the start has no baseline
    assert bp.same_run_change(per) is None
    # the s98 watch, base before and adapter during, would have stopped it
    assert bp.cr.change(bp.cr.read_calls(d, since, True), bp.cr.read_calls(d, since, False)) == pytest.approx(-0.16)


def test_a_slowdown_within_one_run_stops_the_plan(tmp_path):
    d = tmp_path / "logs"
    d.mkdir()
    log = d / "004-adapter.server.log"
    log.write_text("".join(call_text(14600, 16.8) for _ in range(5)) + call_text(250, 30.0))
    since = {log.name: log.stat().st_size}
    with open(log, "a") as f:
        f.write("".join(call_text(14600, 15.0) for _ in range(3)) + call_text(250, 10.0))
    c = bp.same_run_change(bp.per_log_calls(d, since))
    assert c == pytest.approx(15.0 / 16.8 - 1)  # the short call has no like-length baseline
    ctx = {"watch": d, "watch_at": since}
    with pytest.raises(bp.BatchError, match="BR-WATCH"):
        bp.watch(ctx)
    assert ctx["watch_last"]["method"] == "same-run"


def test_too_few_calls_give_no_figure(tmp_path):
    d = tmp_path / "logs"
    d.mkdir()
    log = d / "004.server.log"
    log.write_text("".join(call_text(14600, 16.8) for _ in range(3)))
    since = {log.name: log.stat().st_size}
    with open(log, "a") as f:
        f.write(call_text(14600, 10.0) * 2)
    assert bp.same_run_change(bp.per_log_calls(d, since)) is None


def test_a_step_whose_log_does_not_show_the_card_is_stopped(rig, monkeypatch):
    """With no "using device" line the card check was skipped, and the step passed on a card that nobody saw."""
    monkeypatch.setattr(bp, "card_now", lambda bus: 1)
    binary = rig["build"] / "batch"
    binary.write_text(STUB.replace("using device CUDA0", "using no device"))
    (rig["build"] / "build.json").write_text(json.dumps({
        "binary": str(binary), "binary_sha256": bp.cr.sha256_file(binary), "source_sha256": bp.cr.sha256_file(bp.SOURCE)}))
    with pytest.raises(bp.BatchError, match="BR-CARD: the engine's log does not show its card"):
        bp.run("smoke", rig["build"], rig["prompts"], rig["out"], rig["watch"], False)
    steps = [json.loads(ln) for ln in (rig["out"] / "steps.jsonl").read_text().splitlines()]
    assert [(s["tag"], s["verdict"], s["device_bus"]) for s in steps] == [("smoke-ref", "stop", None)]
    assert json.loads((rig["out"] / "run.json").read_text())["status"] == "failed"


def waited(rig, monkeypatch):
    answers = iter([1, None])  # idle for the first step, busy before the second
    monkeypatch.setattr(bp, "card_now", lambda bus: next(answers))
    assert bp.run("smoke", rig["build"], rig["prompts"], rig["out"], rig["watch"], False)["status"] == "waited"
    monkeypatch.setattr(bp, "card_now", lambda bus: 1)


def test_a_resume_with_other_prompts_is_refused(rig, monkeypatch, tmp_path):
    """--resume compared the plan's name and the binary. Steps of two sets of prompts went under one run.json."""
    waited(rig, monkeypatch)
    other = tmp_path / "other-prompts"
    other.mkdir()
    items = []
    for name in [bp.p(i) for i in range(2)] + ["to-ste-00.txt"]:
        (other / name).write_text(name + " of another run")
        items.append({"file": name, "sha256": hashlib.sha256((name + " of another run").encode()).hexdigest()})
    (other / "prompts.json").write_text(json.dumps({"run_id": "003", "prompts": items[:2], "to_ste": items[2]}))
    with pytest.raises(bp.BatchError, match="BR-RECORD: --resume names other prompts"):
        bp.run("smoke", rig["build"], other, rig["out"], rig["watch"], True)
    # the same run id and other text is refused as well
    (other / "prompts.json").write_text(json.dumps({"run_id": "002", "prompts": items[:2], "to_ste": items[2]}))
    with pytest.raises(bp.BatchError, match="BR-RECORD: --resume names other prompts"):
        bp.run("smoke", rig["build"], other, rig["out"], rig["watch"], True)
    assert bp.done_tags(rig["out"]) == {"smoke-ref"}
    # a record from before this check holds no hash of the prompts: the run id and the folder are compared
    rec = json.loads((rig["out"] / "run.json").read_text())
    del rec["prompts"]["sha256"]
    (rig["out"] / "run.json").write_text(json.dumps(rec))
    with pytest.raises(bp.BatchError, match="BR-RECORD: --resume names other prompts"):
        bp.run("smoke", rig["build"], other, rig["out"], rig["watch"], True)
    assert bp.run("smoke", rig["build"], rig["prompts"], rig["out"], rig["watch"], True)["status"] == "done"


@pytest.mark.parametrize("name", ["m.gguf", "l.gguf"])
def test_a_resume_after_the_model_or_the_adapter_file_changed_is_refused(rig, monkeypatch, tmp_path, name):
    waited(rig, monkeypatch)
    (tmp_path / name).write_bytes(b"y")
    with pytest.raises(bp.BatchError, match="BR-RECORD: .* changed since the run began"):
        bp.run("smoke", rig["build"], rig["prompts"], rig["out"], rig["watch"], True)
    assert bp.done_tags(rig["out"]) == {"smoke-ref"}
