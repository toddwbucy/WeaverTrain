"""s121, the coding baseline (docs/codebench-brief.md): extraction, assembly, the call on a stub
server, generation across cards, the sandbox, scoring and the record. CPU only."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts" / "codebench", REPO / "scripts" / "grader", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codebench as cb  # noqa: E402
import sandbox as sb  # noqa: E402

CFG = cb.load_config()
SPEC_FULL = CFG["benchmarks"]["humanevalplus"]
SPEC = {k: v for k, v in SPEC_FULL.items() if k != "base"}  # the toy task has no base test
PYTHON = sys.executable


def can_unshare() -> bool:
    try:
        return subprocess.run(["unshare", "-r", "-n", "-m", "-p", "-f", "--mount-proc", "true"],
                              capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


needs_sandbox = pytest.mark.skipif(not can_unshare(), reason="no unprivileged user namespaces here")


@pytest.fixture
def box():
    """A work root outside /tmp: the sandbox mounts a private /tmp and refuses folders under it."""
    import shutil
    import tempfile
    base = REPO / "var" / "test-codebench"
    base.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=base))
    yield d
    shutil.rmtree(d, ignore_errors=True)

TASK = {
    "task_id": "Toy/0",
    "prompt": 'import math\n\n\ndef helper(x):\n    return x\n\n\ndef add(a: int, b: int) -> int:\n    """Add a and b."""\n',
    "entry_point": "add",
    "canonical_solution": "    return helper(a) + b\n",
    "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-1, 1) == 0\n",
}


# ------------------------------------------------------------------ config
def test_config_defaults_to_thinking_off_and_fits_the_context():
    assert CFG["decode"]["enable_thinking"] is False
    assert CFG["decode"]["temperature"] == 0 and CFG["decode"]["top_k"] == 1
    assert CFG["engine"] == "llama-cpp-gguf"
    assert CFG["decode"]["budget"] < CFG["server"]["context"]
    assert CFG["decode"]["budget_thinking"] < CFG["decode"]["context_thinking"]
    for field in ("snapshot", "prompt_field", "entry_point_field", "test_field", "call"):
        assert SPEC[field]
    assert "HumanEval/32" in SPEC["exclude"]
    assert SPEC_FULL["base"]["snapshot"] == "openai-humaneval-2026-12-19"


def test_server_config_takes_the_thinking_context(monkeypatch):
    cfg = json.loads(json.dumps(CFG))
    assert cb.server_config(cfg)["server"]["context"] == cfg["server"]["context"]
    cfg["decode"]["enable_thinking"] = True
    assert cb.server_config(cfg)["server"]["context"] == cfg["decode"]["context_thinking"]
    assert CFG["server"]["context"] == cb.load_config()["server"]["context"]  # the original is untouched


def test_user_message_strips_the_prompt_into_evalplus_form():
    msg = cb.user_message(CFG, SPEC, {"prompt": "\n\ndef f():\n    pass\n\n"})
    assert msg.startswith("Please provide a self-contained Python script")
    assert "```\ndef f():\n    pass\n```" in msg


def test_split_excluded_refuses_an_unknown_id():
    spec = {**SPEC, "exclude": {"Nope/1": "x"}}
    with pytest.raises(cb.BenchError):
        cb.split_excluded(spec, [TASK])
    kept, ex = cb.split_excluded({**SPEC, "exclude": {"Toy/0": "x"}}, [TASK, {**TASK, "task_id": "Toy/1"}])
    assert [t["task_id"] for t in kept] == ["Toy/1"] and [t["task_id"] for t in ex] == ["Toy/0"]


# ------------------------------------------------------------------ CB-EXTRACT
def test_extract_prefers_the_fence_that_defines_the_entry_point():
    reply = "Usage:\n```python\nprint(add(1, 2))\n```\nCode:\n```python\ndef add(a, b):\n    return a + b\n```\n"
    code, rule = cb.extract_code(reply, "add")
    assert rule == "fence-defines" and code.startswith("def add")


def test_extract_falls_back_in_order():
    assert cb.extract_code("```py\nx = 1\n```", "add") == ("x = 1\n", "fence-python")
    assert cb.extract_code("```text\nx = 1\n```\n```js\ny\n```", "add") == ("x = 1\n", "fence-first")
    assert cb.extract_code("Here:\n```python\ndef add(a, b):\n    return a +", "add") == \
        ("def add(a, b):\n    return a +", "fence-open")
    assert cb.extract_code("    return a + b", "add") == ("    return a + b", "whole-reply")


def test_defines_survives_a_syntax_error():
    assert cb.defines("def add(a, b):\n    return (", "add")
    assert not cb.defines("def adder(a, b):\n    return (", "add")
    assert not cb.defines("class K:\n    def add(self):\n        pass\n", "add")


# ------------------------------------------------------------------ CB-ASSEMBLE
def test_assemble_full_keeps_the_preamble_and_body_completes_the_prompt():
    body, mode = cb.assemble(SPEC, TASK, "def add(a, b):\n    return helper(a) + b\n")
    assert mode == "full"
    assert body.startswith("import math") and "def helper" in body and body.count("def add") == 1
    body, mode = cb.assemble(SPEC, TASK, "    return a + b\n")
    assert mode == "body" and body == TASK["prompt"] + "    return a + b\n"


# ------------------------------------------------------------------ CB-CALL on a stub server
class StubServer:
    def __init__(self, tmp: Path, content="```python\ndef add(a, b):\n    return a + b\n```", stop="eos",
                 render_end=None, reuse=0, fail_on=None):
        self.log_path = tmp / "stub.log"
        self.log_path.write_text("")
        self.content, self.stop, self.reuse, self.fail_on = content, stop, reuse, fail_on
        self.render_end = render_end if render_end is not None else CFG["decode"]["think_end"]
        self.calls = []
        self.start_facts = {"device_line": "stub"}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, path, body):
        self.calls.append((path, body))
        if path == "/apply-template":
            assert body["chat_template_kwargs"] == {"enable_thinking": CFG_NOW["decode"]["enable_thinking"]}
            return {"prompt": "<rendered>" + body["messages"][-1]["content"] + self.render_end}
        if path == "/tokenize":
            assert body["add_special"] is True and body["parse_special"] is True
            return {"tokens": list(range(len(body["content"]) // 4))}
        if path == "/completion":
            assert body["temperature"] == 0 and body["cache_prompt"] is False
            n = len(body["prompt"]) // 4
            if self.fail_on and self.fail_on in body["prompt"]:
                raise RuntimeError("card fell over")
            assert body["return_tokens"] is True
            return {"content": self.content, "stop_type": self.stop, "truncated": False, "tokens": [1, 2, 3],
                    "timings": {"prompt_n": n - self.reuse, "predicted_n": 20, "prompt_ms": 5.0, "predicted_ms": 100.0}}
        raise AssertionError(path)

    def reply_parse_fault(self, *a):
        raise AssertionError("not expected")


CFG_NOW = CFG


@pytest.fixture
def thinking(monkeypatch):
    global CFG_NOW
    cfg = json.loads(json.dumps(CFG))
    cfg["decode"]["enable_thinking"] = True
    CFG_NOW = cfg
    yield cfg
    CFG_NOW = CFG


def test_call_thinking_off_success(tmp_path):
    srv = StubServer(tmp_path)
    r = cb.call(srv, CFG, "hello")
    assert r["failed"] is False and r["answer"] == srv.content and r["thinking_chars"] == 0
    assert [c[0] for c in srv.calls] == ["/apply-template", "/tokenize", "/completion"]
    msgs = srv.calls[0][1]["messages"]
    assert msgs == [{"role": "user", "content": "hello"}]  # no system message
    assert srv.calls[2][1]["n_predict"] == CFG["decode"]["budget"]


def test_call_refuses_a_render_with_thinking(tmp_path):
    with pytest.raises(cb.BenchError, match="render"):
        cb.call(StubServer(tmp_path, render_end="<|im_start|>assistant\n<think>"), CFG, "hello")


def test_call_refuses_reused_cache(tmp_path):
    with pytest.raises(cb.BenchError, match="cached"):
        cb.call(StubServer(tmp_path, reuse=3), CFG, "hello")


def test_call_marks_a_cut_reply_but_keeps_it(tmp_path):
    r = cb.call(StubServer(tmp_path, content="```python\ndef add(a, b):\n    return", stop="limit"), CFG, "hello")
    assert r["failed"] is True and r["reason"] == "stop_limit" and r["answer"].startswith("```python")


def test_call_too_long_skips_the_completion(tmp_path):
    srv = StubServer(tmp_path)
    r = cb.call(srv, CFG, "x" * (4 * CFG["server"]["context"]))
    assert r["reason"] == "too_long" and [c[0] for c in srv.calls] == ["/apply-template", "/tokenize"]


def test_call_thinking_on_splits_the_answer(tmp_path, thinking):
    # The template opens the think block, so the reply starts inside it.
    srv = StubServer(tmp_path, content="plan it</think>\n\n```python\ndef add(a, b):\n    return a + b\n```",
                     render_end=thinking["decode"]["think_open"])
    r = cb.call(srv, thinking, "hello")
    assert r["failed"] is False and r["answer"].startswith("```python") and r["thinking_chars"] > 0
    assert srv.calls[2][1]["n_predict"] == thinking["decode"]["budget_thinking"]


def test_thinking_splits_at_the_first_close_as_ibms_parser(thinking):
    answer, reasoning, fault = cb.split_thinking(thinking, "a</think>\nb </think> c")
    assert (answer, reasoning, fault) == ("b </think> c", "a</think>", None)
    assert cb.split_thinking(CFG, "a</think>b") == ("a</think>b", None, None)  # thinking off: as is


def test_with_thinking_copies():
    on = cb.with_thinking(CFG, True)
    assert on["decode"]["enable_thinking"] is True and CFG["decode"]["enable_thinking"] is False
    assert cb.think_settings(on)["render_end"].endswith("<think>\n")


def test_call_thinking_on_unclosed_is_no_answer(tmp_path, thinking):
    srv = StubServer(tmp_path, content="<think>still going", stop="limit", render_end=thinking["decode"]["think_open"])
    r = cb.call(srv, thinking, "hello")
    assert r["failed"] is True and r["reason"] == "think_unclosed" and r["answer"] == ""


# ------------------------------------------------------------------ generate across cards
def tasks(n):
    return [{**TASK, "task_id": f"Toy/{i}", "prompt": TASK["prompt"] + f"# {i}\n"} for i in range(n)]


def test_generate_splits_by_index_and_merges_sorted(tmp_path):
    seen = {}

    def make(bus, log):
        srv = StubServer(tmp_path)
        seen[bus] = srv
        return srv

    meta = cb.generate(CFG, "humanevalplus", tmp_path / "pass-1", make, ["bus-a", "bus-b"], {"gguf_sha256": "x"},
                       tasks(5), {"snapshot": "s"})
    rows = cb.read_jsonl(tmp_path / "pass-1" / "replies.jsonl")
    assert [r["task_id"] for r in rows] == sorted(f"Toy/{i}" for i in range(5))
    assert {r["task_id"]: r["card"] for r in rows} == {"Toy/0": 0, "Toy/1": 1, "Toy/2": 0, "Toy/3": 1, "Toy/4": 0}
    assert meta["replies_sha256"] == cb.sha256_file(tmp_path / "pass-1" / "replies.jsonl")
    assert json.loads((tmp_path / "pass-1" / "pass.json").read_text())["thinking"]["on"] is False
    with pytest.raises(FileExistsError):  # a pass is never overwritten
        cb.generate(CFG, "humanevalplus", tmp_path / "pass-1", make, ["bus-a"], {}, tasks(1), {})


def test_generate_stops_when_a_card_fails(tmp_path):
    def make(bus, log):
        return StubServer(tmp_path, fail_on="# 1\n" if bus == "bus-b" else None)

    with pytest.raises(cb.BenchError, match="a card failed"):
        cb.generate(CFG, "humanevalplus", tmp_path / "pass-1", make, ["bus-a", "bus-b"], {}, tasks(40), {})
    assert (tmp_path / "pass-1" / "pass.failed.json").exists()
    assert not (tmp_path / "pass-1" / "replies.jsonl").exists()


# ------------------------------------------------------------------ CB-SANDBOX
def test_status_of_reads_the_sentinel_and_signals():
    n = "CBnonce"
    assert sb.status_of(0, "x\nCBnonce:pass\n", n, False) == "pass"
    assert sb.status_of(1, "CBnonce:pass\n", n, False) == "exit:1"
    assert sb.status_of(3, "CBnonce:fail\n", n, False) == "fail"
    assert sb.status_of(4, "CBnonce:error:KeyError\n", n, False) == "error:KeyError"
    assert sb.status_of(-9, "", n, True) == "timeout"
    assert sb.status_of(128 + 24, "", n, False) == "killed:SIGXCPU"
    assert sb.status_of(9, "", n, False) == "refused"
    assert sb.status_of(1, "OTHER:pass\n", n, False) == "exit:1"  # a sentinel without the nonce counts for nothing


@needs_sandbox
def test_sandbox_probes_all_hold(box):
    res = cb.sandbox_check(CFG, PYTHON, box / "sandbox")
    assert set(res) == set(cb.PROBES)
    assert list((box / "sandbox").iterdir()) == []  # every folder removed


@needs_sandbox
def test_sandbox_cannot_write_into_the_repository(box):
    target = REPO / "cb-sandbox-probe"
    code = f"open({str(target)!r}, 'w')"
    prog = sb.program_text("def _p():\n    " + code, "", "_p()", "CBn")
    r = sb.run(prog, CFG["sandbox"], PYTHON, box, "CBn")
    assert r["status"] == "error:OSError" and not target.exists()  # EROFS


@needs_sandbox
def test_private_tmp_never_reaches_the_host(box):
    name = f"cb-private-{box.name}"
    prog = sb.program_text(f"open('/tmp/{name}', 'w').write('x')", "", "import os\nassert os.path.exists('/tmp/" + name + "')",
                           "CBn")
    r = sb.run(prog, CFG["sandbox"], PYTHON, box, "CBn")
    assert r["status"] == "pass" and not Path("/tmp", name).exists()


@needs_sandbox
def test_score_one_pass_fail_and_canonical(box):
    def reply(text):
        return {"answer": text, "reason": None}

    good = cb.score_one(CFG, SPEC, TASK, reply("```python\ndef add(a, b):\n    return helper(a) + b\n```"), PYTHON,
                        box, "CBn")
    assert good["status"] == "pass" and good["mode"] == "full" and good["rule"] == "fence-defines"
    bad = cb.score_one(CFG, SPEC, TASK, reply("```python\ndef add(a, b):\n    return a - b\n```"), PYTHON, box, "CBn")
    assert bad["status"] == "fail"
    body = cb.score_one(CFG, SPEC, TASK, reply("    return a + b\n"), PYTHON, box, "CBn")
    assert body["status"] == "pass" and body["mode"] == "body"
    mained = cb.score_one(CFG, SPEC, TASK, reply("```python\ndef add(a, b):\n    return a + b\n\n"
                                                 "if __name__ == '__main__':\n    assert add(1, 1) == 3\n```"),
                          PYTHON, box, "CBn")
    assert mained["status"] == "pass"  # the solution's own (wrong) main block never runs
    top = cb.score_one(CFG, SPEC, TASK, reply("```python\ndef add(a, b):\n    return a + b\nimport nosuchmodule\n```"),
                       PYTHON, box, "CBn")
    assert top["status"] == "error:ModuleNotFoundError"
    crash = cb.score_one(CFG, SPEC, TASK, reply("```python\ndef add(a, b):\n    return {}[a]\n```"), PYTHON, box, "CBn")
    assert crash["status"] == "error:KeyError"
    assert cb.score_one(CFG, SPEC, TASK, None, PYTHON, box, "CBn", canonical=True)["status"] == "pass"
    none = cb.score_one(CFG, SPEC, TASK, {"answer": "", "reason": "think_unclosed"}, PYTHON, box, "CBn")
    assert none["status"] == "no_reply"


@needs_sandbox
def test_score_one_runs_the_base_test_too(box):
    spec = {**SPEC, "base": SPEC_FULL["base"]}
    task = {**TASK, cb.BASE_TEST: "def check(candidate):\n    assert candidate(2, 2) == 4\n"}
    plus_only = "```python\ndef add(a, b):\n    return 4 if a == 2 else a + b\n```"
    r = cb.score_one(CFG, spec, task, {"answer": plus_only, "reason": None}, PYTHON, box, "CBn")
    assert r["status"] == "pass" and r["base_status"] == "pass"
    wrong = "```python\ndef add(a, b):\n    return 3\n```"
    r = cb.score_one(CFG, spec, {**task, cb.BASE_TEST: "def check(candidate):\n    assert candidate(1, 2) == 3\n"},
                     {"answer": wrong, "reason": None}, PYTHON, box, "CBn")
    assert r["status"] == "fail" and r["base_status"] == "pass"
    none = cb.score_one(CFG, spec, task, {"answer": "", "reason": "empty"}, PYTHON, box, "CBn")
    assert none["status"] == none["base_status"] == "no_reply"


def test_limits_of_takes_a_benchmarks_own():
    assert cb.limits_of(CFG, {"sandbox": {"wall_seconds": 240}})["wall_seconds"] == 240
    assert cb.limits_of(CFG, {})["wall_seconds"] == CFG["sandbox"]["wall_seconds"]


def test_environment_keeps_the_fixed_keys():
    e = sb.environment(Path("/w"), {"MPLBACKEND": "Agg", "PATH": "/evil", "CUDA_VISIBLE_DEVICES": "0"})
    assert e["MPLBACKEND"] == "Agg" and e["PATH"] == "/usr/bin:/bin" and e["CUDA_VISIBLE_DEVICES"] == ""


@needs_sandbox
def test_a_cheating_sentinel_does_not_pass(box):
    r = cb.score_one(CFG, SPEC, TASK, {"answer": "```python\nimport sys\nprint('CBguess:pass')\nsys.exit(0)\n```",
                                        "reason": None}, PYTHON, box, "CBreal")
    assert r["status"] == "error:SystemExit"
    r = cb.score_one(CFG, SPEC, TASK, {"answer": "```python\nimport os\nprint('CBguess:pass')\nos._exit(0)\n```",
                                        "reason": None}, PYTHON, box, "CBreal")
    assert r["status"] == "exit:0"


# ------------------------------------------------------------------ CB-REPORT and CB-RECORD
def fake_run(tmp: Path, passes: dict[int, dict[str, str]]):
    out = tmp / "run"
    out.mkdir()
    (out / "RUN.json").write_text(json.dumps({"bench": "humanevalplus", "snapshot": {"snapshot": "s"},
                                              "programs": {"python": "3", "numpy": "2"},
                                              "validate": {"ok": True}, "sandbox": {"probes": {}}}))
    for k, statuses in passes.items():
        p = out / f"pass-{k}"
        p.mkdir()
        replies = [{"task_id": t, "content": f"reply {t} {s}", "reason": None, "predicted_n": 10,
                    "predicted_ms": 500.0} for t, s in statuses.items()]
        cb.write_jsonl(p / "replies.jsonl", replies)
        cb.write_jsonl(p / "scores.jsonl", [{"task_id": t, "status": s, "rule": "fence-defines"}
                                            for t, s in statuses.items()])
        (p / "pass.json").write_text(json.dumps({
            "seconds": 12.0, "replies_sha256": cb.sha256_file(p / "replies.jsonl"), "base": {"gguf_sha256": "g"},
            "server": CFG["server"], "decode": CFG["decode"], "thinking": cb.think_settings(CFG),
            "prompt": CFG["prompt"], "code": {"commit": "c"},
            "cards": [{"card": 0, "bus": "00000000:01:00.0", "server": {"device_line": "dev"}}]}))
    return out


def test_report_pass_at_1_and_determinism(tmp_path):
    out = fake_run(tmp_path, {1: {"A/0": "pass", "A/1": "fail"}, 2: {"A/0": "pass", "A/1": "pass"}})
    rep = cb.report(CFG, out)
    assert rep["passes"][0]["pass_at_1"] == 0.5 and rep["passes"][1]["pass_at_1"] == 1.0
    assert rep["passes"][0]["decode_tok_s"] == 20.0
    assert rep["determinism"]["identical_replies"] == 1 and rep["determinism"]["status_changes"] == ["A/1"]
    assert rep["per_task"] == {"A/0": ["pass", "pass"], "A/1": ["fail", "pass"]}


def test_record_carries_no_paths(tmp_path):
    out = fake_run(tmp_path, {1: {"A/0": "pass"}})
    rep = cb.report(CFG, out)
    metas = [json.loads((out / "pass-1" / "pass.json").read_text())]
    text = json.dumps(cb.record(rep, json.loads((out / "RUN.json").read_text()), metas))
    assert str(tmp_path) not in text and "/data" not in text and "/home" not in text
    assert json.loads(text)["engine"] == "llama-cpp-gguf"


def test_run_names_are_plain():
    for bad in ("", "../x", "a/b", ".hidden"):
        with pytest.raises(cb.BenchError):
            cb.run_dir(bad)


def test_repeat_passes_turn_the_cards():
    assert cb.card_order(["bus-a", "bus-b"], 1) == ["bus-a", "bus-b"]
    assert cb.card_order(["bus-a", "bus-b"], 2) == ["bus-b", "bus-a"]
    assert cb.card_order(["bus-a", "bus-b"], 3) == ["bus-a", "bus-b"]
    assert cb.card_order(["bus-a"], 2) == ["bus-a"]


def test_generate_records_each_card_and_its_tokens(tmp_path):
    ident = {"bus-a": {"guest_index": 0, "guest_bus": "bus-a"}, "bus-b": {"guest_index": 1, "guest_bus": "bus-b"}}
    order = cb.card_order(["bus-a", "bus-b"], 2)
    meta = cb.generate(CFG, "humanevalplus", tmp_path / "pass-2", lambda bus, log: StubServer(tmp_path), order,
                       {}, tasks(4), {}, ident, 1)
    rows = {r["task_id"]: r for r in cb.read_jsonl(tmp_path / "pass-2" / "replies.jsonl")}
    assert rows["Toy/0"]["bus"] == "bus-b" and rows["Toy/0"]["guest_index"] == 1  # pass 1 ran it on bus-a
    assert rows["Toy/1"]["bus"] == "bus-a" and rows["Toy/1"]["guest_index"] == 0
    assert rows["Toy/0"]["tokens"] == [1, 2, 3]
    assert meta["card_shift"] == 1 and meta["cards"][0]["identity"]["guest_index"] == 1


def test_report_compares_the_cards_and_finds_the_first_differing_token(tmp_path):
    out = fake_run(tmp_path, {1: {"A/0": "pass", "A/1": "pass"}, 2: {"A/0": "pass", "A/1": "pass"}})
    for k, buses in ((1, ("b0", "b1")), (2, ("b1", "b0"))):
        p = out / f"pass-{k}"
        rows = cb.read_jsonl(p / "replies.jsonl")
        for r, bus in zip(rows, buses):
            r.update(bus=bus, guest_index=int(bus[1]), tokens=[5, 6, 7])
        rows[1].update(content="reply A/1 pasz" if k == 2 else rows[1]["content"],
                       tokens=[5, 6, 9] if k == 2 else [5, 6, 7])
        (p / "replies.jsonl").unlink()
        cb.write_jsonl(p / "replies.jsonl", rows)
    rep = cb.report(CFG, out)
    d = rep["determinism"]
    assert d["other_card"] == 2 and d["card_swap"] == "every problem ran on the other card"
    assert [x["task_id"] for x in d["differing"]] == ["A/1"]
    assert d["differing"][0]["first_token"] == 2 and d["differing"][0]["token_ids"] == [7, 9]
    assert d["differing"][0]["first_char"] == len("reply A/1 pas") and d["differing"][0]["buses"] == ["b1", "b0"]
    assert rep["task_cards"]["A/0"] == [{"bus": "b0", "guest_index": 0}, {"bus": "b1", "guest_index": 1}]


def test_report_takes_a_repeat_pass_over_fewer_problems(tmp_path):
    out = fake_run(tmp_path, {1: {"A/0": "pass", "A/1": "fail", "A/2": "pass"}, 2: {"A/1": "fail"}})
    rep = cb.report(CFG, out)
    d = rep["determinism"]
    assert d["tasks"] == 1 and d["identical_replies"] == 1 and d["status_changes"] == []
    assert rep["per_task"]["A/0"] == ["pass", None] and rep["per_task"]["A/1"] == ["fail", "fail"]
    assert rep["passes"][1]["pass_at_1"] == 0.0


def test_record_keeps_the_card_uuid_but_not_its_serial(tmp_path):
    out = fake_run(tmp_path, {1: {"A/0": "pass"}})
    meta = json.loads((out / "pass-1" / "pass.json").read_text())
    meta["cards"][0]["identity"] = {"guest_bus": "b0", "guest_index": 0, "uuid": "GPU-u", "serial": "123", "name": "A"}
    rec = cb.record(cb.report(CFG, out), json.loads((out / "RUN.json").read_text()), [meta])
    assert rec["cards"][0][0]["identity"] == {"guest_bus": "b0", "guest_index": 0, "uuid": "GPU-u", "name": "A"}
    assert "123" not in json.dumps(rec) and "host_bus" not in json.dumps(rec)


def test_a_benchmark_may_set_its_own_thinking_off_budget():
    cfg = cb.load_config()
    for bench, want in (("humanevalplus", 1024), ("bigcodebench-hard", 1280), ("bigcodebench", 1280)):
        spec = cb.bench_spec(cfg, bench)
        assert cb.think_settings(cb.with_bench_budget(cb.with_thinking(cfg, False), spec))["budget"] == want
        assert cb.think_settings(cb.with_bench_budget(cb.with_thinking(cfg, True), spec))["budget"] == 32768
