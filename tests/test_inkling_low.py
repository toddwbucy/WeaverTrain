"""INKLING-LOW (scripts/codebench/inkling_low.py): the thinking-on runs at effort low. No model, no card."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts" / "codebench", REPO / "scripts" / "grader", REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import inkling  # noqa: E402
import inkling_low  # noqa: E402

import test_inkling as T  # noqa: E402

CFG = inkling.load_config()
HEAD = "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|><|message_user|><|content_text|>hi<|end_message|>"


class Stub(T.Stub):
    def post(self, path, body):
        if path == "/apply-template" and body["chat_template_kwargs"] == {"reasoning_effort": "low"}:
            self.efforts.append("low")
            return {"prompt": HEAD.format("0.2").replace(">hi<", f">{body['messages'][0]['content']}<")}
        if path == "/completion":
            self.budgets = [*getattr(self, "budgets", []), body["n_predict"]]
        return super().post(path, body)


def test_low_changes_the_effort_asked_with_thinking_on_and_nothing_else():
    low = inkling_low.low_config(CFG)
    assert (low["thinking"]["on"], low["thinking"]["level_on"]) == ("low", "0.2")
    assert (low["thinking"]["off"], low["thinking"]["level_off"]) == ("none", "0")
    a, b = json.loads(json.dumps(CFG)), json.loads(json.dumps(low))
    for cfg in (a, b):
        cfg["thinking"].pop("on"), cfg["thinking"].pop("level_on")
    assert a == b and CFG["thinking"]["on"] == "high"
    on, off = cb.with_thinking(low, True), cb.with_thinking(low, False)
    assert inkling.render(on, "hi") == HEAD.format("0.2") and inkling.render(off, "hi") == HEAD.format("0")
    for bench in ("humanevalplus", "bigcodebench-hard"):
        s = cb.think_settings(cb.with_bench_budget(on, cb.bench_spec(low, bench)))
        assert (s["on"], s["budget"], s["context"]) == (True, 32768, 40960)


def test_a_low_pass_asks_effort_low_at_the_thinking_on_cap(tmp_path):
    cfg = cb.with_bench_budget(cb.with_thinking(inkling_low.low_config(CFG), True), cb.bench_spec(CFG, "humanevalplus"))
    srv = Stub(tmp_path, T.WHOLE)
    meta = dory.generate(cfg, "humanevalplus", tmp_path / "pass-1", lambda bus, log: srv, "bus-a", {"gguf_sha256": "x"},
                         T.tasks(2), {"snapshot": "s"}, {"guest_index": 1, "uuid": "GPU-x"}, call=inkling.call)
    rows = [json.loads(line) for line in (tmp_path / "pass-1" / "replies.jsonl").read_text().splitlines()]
    assert srv.efforts == ["low", "low"] and srv.budgets == [32768, 32768]
    assert {(r["reasoning_effort"], r["budget"], r["reason"]) for r in rows} == {("low", 32768, None)}
    assert meta["thinking"]["on"] is True and meta["thinking"]["context"] == 40960


def test_the_command_takes_a_low_run_only_names_the_effort_and_puts_everything_back(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    assert inkling_low.main(["generate", "inkling-bigcodebench-hard-on", "--bus", "b"]) == 1
    assert inkling_low.main(["generate", "inkling-x-low", "--bus", "b", "--thinking", "on"]) == 1
    assert inkling_low.main(["summary", "inkling-x-low"]) == 1
    (tmp_path / "inkling-high-low").mkdir()
    (tmp_path / "inkling-high-low" / "RUN.json").write_text(json.dumps({"bench": "humanevalplus", "thinking": "on"}))
    assert inkling_low.main(["generate", "inkling-high-low", "--bus", "b"]) == 1 and "another effort" in capsys.readouterr().err
    seen = []

    def fake_main(argv):
        cfg = inkling.load_config()
        seen.append((argv, cfg["thinking"]["on"], cfg["thinking"]["level_on"]))
        out = tmp_path / argv[1]
        out.mkdir(exist_ok=True)
        if argv[0] == "generate":
            dory.update_run(out, bench="bigcodebench-hard")
            dory.update_run(out, thinking="on", engine=cfg["engine"])
        return 0
    monkeypatch.setattr(inkling, "main", fake_main)
    held = (inkling.load_config, dory.update_run)
    assert inkling_low.main(["generate", "inkling-x-low", "--bench", "bigcodebench-hard", "--bus", "b"]) == 0
    assert seen[-1] == (["generate", "inkling-x-low", "--bench", "bigcodebench-hard", "--bus", "b", "--thinking", "on"], "low", "0.2")
    run = json.loads((tmp_path / "inkling-x-low" / "RUN.json").read_text())
    assert run["effort"] == "low" and run["thinking"] == "on" and inkling_low.is_low(tmp_path / "inkling-x-low") is True
    assert inkling_low.main(["report", "inkling-x-low"]) == 0 and seen[-1] == (["report", "inkling-x-low"], "low", "0.2")
    assert inkling_low.main(["generate", "inkling-x-low", "--bench", "bigcodebench-hard", "--bus", "b"]) == 0   # a resumed run
    assert (inkling.load_config, dory.update_run) == held and inkling.load_config()["thinking"]["on"] == "high"
    assert "scripts/codebench/inkling_low.py" in dory.OWN_FILES


def test_the_plain_command_refuses_a_run_at_effort_low(tmp_path, monkeypatch, capsys):
    """A stopped effort-low pass resumed with plain inkling.py went on at effort high: one pass, two efforts."""
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    spec = cb.bench_spec(CFG, "humanevalplus")
    snap = {"snapshot": "s", "tree_hash": "h", "tasks": 1}
    monkeypatch.setattr(cb, "load_tasks", lambda cfg, bench: ([{"task_id": "HumanEval/0"}], snap))
    monkeypatch.setattr(cb, "interpreter", lambda spec: "python")

    class Reached(Exception):
        pass

    def base_model(cfg):
        raise Reached(cfg["thinking"]["on"])
    monkeypatch.setattr(inkling, "base_model", base_model)
    out = tmp_path / "inkling-x-low"
    out.mkdir()
    (out / "RUN.json").write_text(json.dumps({
        "bench": "humanevalplus", "snapshot": snap, "thinking": "on", "engine": CFG["engine"], "effort": "low",
        "validate": {"ok": True, "excluded": spec.get("exclude", {})}, "sandbox": {"ok": True}}))
    argv = ["generate", "inkling-x-low", "--thinking", "on", "--bus", "b"]
    assert inkling.main(argv) == 1 and "INKLING-EFFORT" in capsys.readouterr().err   # it asks effort high
    import pytest
    with inkling_low.low_effort(), pytest.raises(Reached, match="low"):             # the run's own command goes on
        inkling.main(argv)
    (out / "RUN.json").write_text(json.dumps({**json.loads((out / "RUN.json").read_text()), "effort": None}))
    with pytest.raises(Reached, match="high"):                                       # a plain run, as before
        inkling.main(argv)
