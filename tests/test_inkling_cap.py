"""INKLING-CAP (scripts/codebench/inkling_cap.py): effort none at the thinking-on cap. No model, no card."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts" / "codebench", REPO / "scripts" / "grader", REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import inkling  # noqa: E402
import inkling_cap  # noqa: E402

import test_inkling as T  # noqa: E402

CFG = inkling.load_config()


@pytest.mark.parametrize("bench", ["humanevalplus", "bigcodebench-hard", "bigcodebench"])
def test_the_large_cap_changes_the_cap_and_the_context_and_nothing_else(bench):
    spec = cb.bench_spec(CFG, bench)
    short = cb.with_bench_budget(cb.with_thinking(CFG, False), spec)
    large = inkling_cap.large_cap(short)
    assert cb.think_settings(short) == {"on": False, "budget": spec.get("budget", 1024), "context": 8192,
                                        "render_end": "<|end_message|>"}
    assert cb.think_settings(large) == {"on": False, "budget": 32768, "context": 40960, "render_end": "<|end_message|>"}
    assert cb.server_config(large)["server"]["context"] == 40960
    for cfg in (short, large):
        cfg["decode"].pop("budget"), cfg["server"].pop("context")
    assert short == large
    assert inkling.render(inkling_cap.large_cap(cb.with_thinking(CFG, False)), "hi") == inkling.render(cb.with_thinking(CFG, False), "hi")
    with pytest.raises(cb.BenchError, match="INKLING-CAP"):
        inkling_cap.large_cap(cb.with_thinking(CFG, True))


def test_a_large_cap_pass_asks_effort_none_with_the_large_cap(tmp_path):
    cfg = inkling_cap.large_cap(cb.with_bench_budget(cb.with_thinking(CFG, False), cb.bench_spec(CFG, "humanevalplus")))
    seen = []

    class Srv(T.Stub):
        def post(self, path, body):
            if path == "/completion":
                seen.append(body["n_predict"])
            return super().post(path, body)
    srv = Srv(tmp_path, T.WHOLE)
    meta = dory.generate(cfg, "humanevalplus", tmp_path / "pass-1", lambda bus, log: srv, "bus-a", {"gguf_sha256": "x"},
                         T.tasks(2), {"snapshot": "s"}, {"guest_index": 1, "uuid": "GPU-x"}, call=inkling.call)
    rows = [json.loads(line) for line in (tmp_path / "pass-1" / "replies.jsonl").read_text().splitlines()]
    assert seen == [32768, 32768] and srv.efforts == ["none", "none"]
    assert {(r["reasoning_effort"], r["budget"], r["reason"]) for r in rows} == {("none", 32768, None)}
    assert meta["thinking"] == {"on": False, "budget": 32768, "context": 40960, "render_end": "<|end_message|>"}
    assert meta["decode"]["enable_thinking"] is False and meta["decode"]["budget"] == 32768


def test_the_command_takes_only_a_large_cap_run_and_no_thinking_pick(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    assert inkling_cap.main(["generate", "inkling-humanevalplus-off", "--bus", "b"]) == 1
    assert inkling_cap.main(["generate", "inkling-x-none32k", "--bus", "b", "--thinking", "on"]) == 1
    assert inkling_cap.main(["summary", "inkling-x-none32k"]) == 1
    (tmp_path / "inkling-y-none32k").mkdir()
    (tmp_path / "inkling-y-none32k" / "RUN.json").write_text(json.dumps({"bench": "humanevalplus"}))
    assert inkling_cap.main(["generate", "inkling-y-none32k", "--bus", "b"]) == 1
    assert "short cap" in capsys.readouterr().err
    assert cb.with_bench_budget.__name__ == "with_bench_budget" and dory.update_run.__name__ == "update_run"


def test_the_run_is_named_large_at_its_first_write(tmp_path, monkeypatch):
    """main marks RUN.json with the cap when inkling's main first writes the run's thinking pick."""
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    calls = []

    def fake_main(argv):
        assert argv[-2:] == ["--thinking", "off"]
        spec = cb.bench_spec(CFG, "bigcodebench-hard")
        cfg = cb.with_bench_budget(cb.with_thinking(CFG, False), spec)   # as inkling.main builds it
        calls.append(cb.think_settings(cfg))
        out = tmp_path / argv[1]
        out.mkdir()
        dory.update_run(out, bench="bigcodebench-hard")
        dory.update_run(out, thinking="off", engine=cfg["engine"])
        dory.update_run(out, loops={"asked": 3})
        return 0
    monkeypatch.setattr(inkling, "main", fake_main)
    assert inkling_cap.main(["generate", "inkling-bigcodebench-hard-none32k", "--bench", "bigcodebench-hard", "--bus", "b"]) == 0
    assert calls == [{"on": False, "budget": 32768, "context": 40960, "render_end": "<|end_message|>"}]
    run = json.loads((tmp_path / "inkling-bigcodebench-hard-none32k" / "RUN.json").read_text())
    assert run["cap"] == "large" and run["thinking"] == "off" and "secondary" in run["cap_note"]
    assert "scripts/codebench/inkling_cap.py" in dory.OWN_FILES
    # a second start of the same run is accepted: it is a large-cap run
    monkeypatch.setattr(inkling, "main", lambda argv: 0)
    assert inkling_cap.main(["generate", "inkling-bigcodebench-hard-none32k", "--bench", "bigcodebench-hard", "--bus", "b"]) == 0


def test_a_run_holds_one_cap_whichever_command_generates(tmp_path, monkeypatch, capsys):
    """The plain command generates at the benchmark's own cap. On a run of the large cap it would add a pass at
    the short one, and the report would read the cap's difference as replies that changed. It is refused before
    anything of the run is written. The large-cap command still generates its own runs."""
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    reached = []

    def stop_here(cfg, bench):
        reached.append(getattr(inkling, "CAP", None))
        raise cb.BenchError("the check is passed")
    monkeypatch.setattr(cb, "load_tasks", stop_here)
    large, plain = tmp_path / "inkling-x-none32k", tmp_path / "inkling-x-off"
    texts = {large: json.dumps({"bench": "humanevalplus", "thinking": "off", "cap": "large"}),
             plain: json.dumps({"bench": "humanevalplus", "thinking": "off"})}
    for run, text in texts.items():
        run.mkdir()
        (run / "RUN.json").write_text(text)
    rest = ["--bench", "humanevalplus", "--bus", "0000:01:00.0", "--pass", "2"]
    assert inkling.main(["generate", large.name, *rest, "--thinking", "off"]) == 1
    err = capsys.readouterr().err
    assert "INKLING-CAP" in err and "large" in err and reached == []
    assert inkling.main(["generate", plain.name, *rest, "--thinking", "off"]) == 1
    assert "the check is passed" in capsys.readouterr().err and reached == [None]
    assert inkling_cap.main(["generate", large.name, *rest]) == 1
    assert "the check is passed" in capsys.readouterr().err and reached == [None, "large"] and inkling.CAP is None
    assert inkling.main(["report", large.name]) == 1 and "INKLING-CAP" not in capsys.readouterr().err   # a report reads only
    for run, text in texts.items():
        assert (run / "RUN.json").read_text() == text and [p.name for p in run.iterdir()] == ["RUN.json"]
