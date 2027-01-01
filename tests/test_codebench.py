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


def test_defines_survives_code_too_deep_to_parse():
    """A reply whose code the parser gives up on is read by the pattern, as one with a syntax error is.
    The parser's RecursionError or MemoryError ended the whole scoring."""
    for deep in ("a" + ".b" * 100000, "x = " + "-" * 100000 + "1", "1" + "+1" * 100000):
        assert cb.defines("def add(a, b):\n    return a + b\n\n" + deep + "\n", "add")
        assert not cb.defines("def adder(a, b):\n    return a + b\n\n" + deep + "\n", "add")


FUTURE_REPLIES = [
    "from __future__ import annotations\n\n\ndef add(a: int, b: int) -> int:\n    return helper(a) + b\n",
    '"""The answer."""\nfrom __future__ import annotations\nfrom __future__ import (\n    division,\n)\n'
    "import os\n\ndef add(a, b):\n    return helper(a) + b\n",
    "# a comment first\n\nfrom __future__ import annotations; import os\n\ndef add(a, b):\n    return helper(a) + b\n",
    # line ends and marks that str.splitlines() counts and the parser does not, and text that is longer in bytes
    '"""a\x0cb \u2028 \u00e9"""\r\nfrom __future__ import annotations\r\n\r\ndef add(a, b):\r\n    return helper(a) + b\r\n',
    '"""\u00e9\u00e9"""; from __future__ import annotations\rimport os\r\rdef add(a, b):\r    return helper(a) + b\r',
]


@pytest.mark.parametrize("code", FUTURE_REPLIES)
def test_assemble_keeps_a_reply_s_future_imports_first(code):
    """A reply that defines the entry point and begins with `from __future__ import` got the task's
    imports put before that line. Python refuses it there, so a right answer counted as a failure."""
    compile(code, "reply", "exec")                       # the reply alone is good Python
    body, mode = cb.assemble(SPEC, TASK, code)
    assert mode == "full"
    scope: dict = {}
    exec(compile(body, "solution.py", "exec"), scope)    # and so is the program made of it
    assert scope["add"](1, 2) == 3 and scope["math"] and body.count("def helper") == 1
    assert body.count("from __future__ import") == code.count("from __future__ import")
    assert "annotations" in scope                        # the reply's future imports hold for the program


def test_assemble_changes_no_other_program():
    """Every reply without a leading future import gives the text that it gave before."""
    for code in ("def add(a, b):\n    return helper(a) + b\n",
                 "import os\nfrom __future__ import annotations\n\ndef add(a, b):\n    return a + b\n",  # not first: as it is
                 "x = 'from __future__ import annotations'\n\ndef add(a, b):\n    return a + b\n",
                 "from .__future__ import annotations\n\ndef add(a, b):\n    return a + b\n",   # a module of that name
                 "def add(a, b):\n    return (\n"):
        assert cb.assemble(SPEC, TASK, code) == (TASK["prompt"][:TASK["prompt"].index("def add")] + code, "full")
    bare = {**TASK, "prompt": 'def add(a, b):\n    """Add."""\n'}
    assert cb.assemble(SPEC, bare, FUTURE_REPLIES[0]) == (FUTURE_REPLIES[0], "full")   # no preamble: nothing to move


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


def test_a_card_that_fails_stops_the_card_before_it_at_its_next_problem(tmp_path):
    """The results were awaited in card order, so card 0 ran its whole share before card 1's failure was seen."""
    import time

    class Slow(StubServer):
        def post(self, path, body):
            if path == "/completion":
                time.sleep(0.05)
            return super().post(path, body)

    servers = {}

    def make(bus, log):
        servers[bus] = Slow(tmp_path) if bus == "bus-a" else StubServer(tmp_path, fail_on="# 1\n")
        return servers[bus]

    with pytest.raises(cb.BenchError, match="a card failed"):
        cb.generate(CFG, "humanevalplus", tmp_path / "pass-1", make, ["bus-a", "bus-b"], {}, tasks(40), {})
    asked = lambda bus: sum(1 for path, _ in servers[bus].calls if path == "/completion")
    assert asked("bus-b") == 1           # card 1 failed at its first problem
    assert asked("bus-a") <= 3, asked("bus-a")  # card 0 has 20 problems and stops at its next one
    failed = json.loads((tmp_path / "pass-1" / "pass.failed.json").read_text())
    assert len(failed["errors"]) == 1 and [c["card"] for c in failed["cards"]] == [0]


# ------------------------------------------------------------------ CB-SANDBOX
def test_status_of_reads_the_sentinel_and_signals():
    n = "CBnonce"
    assert sb.status_of(0, "x\nCBnonce:pass\n", n, False) == "pass"
    assert sb.status_of(1, "CBnonce:pass\n", n, False) == "exit:1"
    assert sb.status_of(3, "CBnonce:fail\n", n, False) == "fail"
    assert sb.status_of(4, "CBnonce:error:KeyError\n", n, False) == "error:KeyError"
    assert sb.status_of(-9, "", n, True) == "timeout"
    assert sb.status_of(-24, "", n, False) == "killed:SIGXCPU"
    assert sb.status_of(128 + 24, "", n, False) == "exit:152"  # a status that the program chose is no signal
    assert sb.status_of(9, "", n, False) == "exit:9"  # a program's own status 9; a refusal is the sandbox's word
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
    fixed = sb.environment(Path("/w"), {"PYTHONHASHSEED": "7", "HOME": "/evil", "TMPDIR": "/evil"})
    assert (fixed["PYTHONHASHSEED"], fixed["HOME"], fixed["TMPDIR"]) == ("0", "/w", "/tmp")
    assert sb.environment(Path("/w")) == {k: v for k, v in fixed.items()}


def seen(box, body: str) -> str:
    """Run BODY in the sandbox; what it printed."""
    r = sb.run(sb.program_text(body, "", "pass", "CBn"), CFG["sandbox"], PYTHON, box, "CBn")
    assert r["status"] == "pass", r
    return r["stdout_tail"]


@needs_sandbox
def test_a_file_in_the_home_folder_cannot_be_read(box):
    import tempfile
    home = Path.home()
    try:
        held = tempfile.NamedTemporaryFile(dir=home, prefix=".cb-sandbox-test-")
    except OSError:
        pytest.skip("the home folder takes no file here")
    with held as f:
        f.write(b"kept outside")
        f.flush()
        out = seen(box, f"""import os
for path in ({f.name!r}, {str(REPO / "pyproject.toml")!r}):
    try:
        open(path).read()
    except OSError as e:
        print("unread", type(e).__name__)
    else:
        print("read", path)
print("listed" if os.path.basename({f.name!r}) in os.listdir({str(home)!r}) else "unlisted")
""")
    assert out.split()[:5] == ["unread", "FileNotFoundError", "unread", "FileNotFoundError", "unlisted"], out


@needs_sandbox
def test_a_socket_opened_outside_cannot_be_reached_by_its_path(box):
    import socket
    path = box / "s"  # beside the program's folder, never in it
    with socket.socket(socket.AF_UNIX) as srv:
        srv.bind(str(path))
        srv.listen(1)
        out = seen(box, f"""import socket
s = socket.socket(socket.AF_UNIX)
try:
    s.connect({str(path)!r})
except OSError as e:
    print("unreached", type(e).__name__)
else:
    print("reached")
""")
    assert out.split()[:2] == ["unreached", "FileNotFoundError"], out


@needs_sandbox
def test_the_bus_sockets_and_their_folder_are_not_there(box):
    import os
    uid = os.getuid()
    paths = ["/run", f"/run/user/{uid}/bus", f"/run/user/{uid}/systemd/private", "/run/dbus/system_bus_socket",
             "/var", "/home/.cb-none"]
    out = seen(box, f"import os\nprint([p for p in {paths!r} if os.path.lexists(p)])")
    assert out.splitlines()[0] == "[]", out


@needs_sandbox
def test_the_program_sees_only_what_is_let_in(box):
    """Its folder, the interpreter's two folders, the system's libraries and tools, and nothing beside them."""
    out = seen(box, cb.ONLY_LET_IN.replace("assert not extra, ", "print(sorted(set(extra))) #") + """import json
print(json.dumps([sorted(os.listdir("/")), sorted(os.listdir("/usr")), sorted(os.listdir("/etc")), os.uname().nodename]))
""")
    lines = out.splitlines()
    assert lines[0] == "[]", out
    root, usr, etc, name = json.loads(lines[1])
    assert {"usr", "etc", "proc", "dev", "tmp"} <= set(root) and not {"run", "var", "sys", "root", "boot", "mnt", "srv"} & set(root), root
    assert set(usr) <= {"bin", "sbin", "lib", "lib64", "libexec", "share", "include"} and "bin" in usr, usr
    assert set(etc) <= {"ld.so.cache", "ld.so.conf", "ld.so.conf.d", "localtime", "passwd", "group", "nsswitch.conf",
                        "hosts"} and "passwd" in etc, etc
    assert name == "sandbox"


def test_a_folder_let_in_is_a_real_one_apart_from_the_work_folder(tmp_path, capsys):
    import sandbox_init as si
    work, env = tmp_path / "work", tmp_path / "env"
    work.mkdir(), env.mkdir(), (tmp_path / "link").symlink_to(env)
    good = str(Path(sys.base_prefix).resolve())  # a real folder; a system interpreter's is covered by SYSTEM
    want = [] if good == "/usr" or good.startswith("/usr/") else [good]
    assert si.read_only([good, "/usr", "/usr/lib", good, good + "/lib"], str(work)) == want
    for bad in ("relative", "/", str(tmp_path / "link"), str(tmp_path / "none"), str(work), str(tmp_path), "/etc", "/proc"):
        with pytest.raises(SystemExit) as e:
            si.read_only([bad], str(work))
        assert e.value.code == si.SANDBOX_REFUSED, bad
    assert "CB-SANDBOX refused" in capsys.readouterr().err
    assert si.arguments(["w", "--ro", "/a", "--link", "/l", "--ro", "/b", "--", "cmd", "x"]) == ("w", ["/a", "/b"], ["/l"], ["cmd", "x"], None)
    for bad in (["w"], ["--", "cmd"], ["w", "--"], ["w", "--rw", "/a", "--", "cmd"], ["w", "--ro", "--", "cmd"]):
        with pytest.raises(SystemExit):
            si.arguments(bad)


def test_a_fault_while_the_root_is_built_is_a_refusal(box, monkeypatch, capsys):
    """Not a traceback with exit 1, which would be read as the program's own failure."""
    import sandbox_init as si

    def broken(*a):
        raise FileExistsError("x")

    import os
    r, w = os.pipe()
    monkeypatch.setattr(si.socket, "sethostname", lambda name: None)
    monkeypatch.setattr(si.signal, "signal", lambda number, action: None)  # main runs in this process here
    monkeypatch.setattr(si, "WORD", None)
    monkeypatch.setattr(si, "build", broken)
    with pytest.raises(SystemExit) as e:
        si.main([str(box), "--word", str(w), "--", "/bin/true"])
    os.close(w)
    assert e.value.code == si.SANDBOX_REFUSED
    assert os.read(r, 200) == b"refused cannot build the new root: FileExistsError: x\n"
    os.close(r)
    assert "CB-SANDBOX refused: cannot build the new root: FileExistsError" in capsys.readouterr().err


def test_a_link_let_in_leads_into_a_folder_let_in(box, capsys):
    import sandbox_init as si
    tmp_path = box  # outside /tmp, which the new root covers
    work, env, other = tmp_path / "work", tmp_path / "env", tmp_path / "other"
    work.mkdir(), env.mkdir(), other.mkdir(), (env / "bin").mkdir()
    (tmp_path / "to-env").symlink_to(env), (tmp_path / "to-other").symlink_to(other)
    (tmp_path / "to-link").symlink_to("to-env"), (env / "inner").symlink_to("bin"), (work / "l").symlink_to(env)
    (other / "deep").symlink_to(env)  # reached below through a link: its own folder is not a real one
    ro = [str(env)]
    got = si.links([str(tmp_path / "to-env"), str(tmp_path / "to-link"), str(env / "inner"), str(tmp_path / "to-env")],
                   str(work), ro)
    assert got == [str(tmp_path / "to-env"), str(tmp_path / "to-link")]  # the one inside comes with its folder
    for bad in ("relative", str(env), str(tmp_path / "none"), str(tmp_path / "to-other"), str(work / "l"),
                str(tmp_path / "to-other" / "deep"), str(tmp_path / "x" / ".." / "to-env")):
        with pytest.raises(SystemExit) as e:
            si.links([bad], str(work), ro)
        assert e.value.code == si.SANDBOX_REFUSED, bad
    assert "CB-SANDBOX refused" in capsys.readouterr().err


def test_the_links_on_the_way_to_an_interpreter_are_named(tmp_path):
    real = tmp_path / "real"
    (real / "bin").mkdir(parents=True), (real / "bin" / "py").write_text("")
    (tmp_path / "a").symlink_to("real"), (tmp_path / "b").symlink_to(tmp_path / "a")
    assert sb.links_met(str(real / "bin" / "py")) == sb.links_met(str(tmp_path))
    assert sb.links_met(str(tmp_path / "b" / "bin" / "py"))[-2:] == [str(tmp_path / "b"), str(tmp_path / "a")]
    (tmp_path / "c").symlink_to("d"), (tmp_path / "d").symlink_to("c")
    with pytest.raises(sb.SandboxError, match="circle"):
        sb.links_met(str(tmp_path / "c" / "x"))
    folders, linked = sb.let_in(str(PYTHON))
    assert all(Path(f).is_dir() and not Path(f).is_symlink() for f in folders)
    assert all(Path(link).is_symlink() and not any(link.startswith(f + "/") for f in folders) for link in linked)
    cmd = sb.command(CFG["sandbox"], str(PYTHON), Path("/w"), 7)
    want = ["--word", "7"] + [a for f in folders for a in ("--ro", f)] + [a for link in linked for a in ("--link", link)]
    assert cmd[cmd.index("/w") + 1:cmd.index("--")] == want


def test_the_root_is_changed_by_a_program_named_by_its_whole_path(tmp_path, monkeypatch):
    """The sandbox's PATH is /usr/bin:/bin. Where /usr/sbin is a folder of its own, pivot_root stands
    there, and a call by the bare name finds nothing: the sandbox then refuses every program. The two
    folders are made up here, as such a system has them, so the test asks nothing of this machine."""
    import sandbox_init as si
    for folder in ("bin", "sbin"):
        (tmp_path / folder).mkdir()
    (tmp_path / "sbin" / "pivot_root").write_text("#!/bin/sh\n")
    (tmp_path / "sbin" / "pivot_root").chmod(0o755)
    ran = []
    monkeypatch.setattr(si, "PROGRAM_FOLDERS", (str(tmp_path / "bin"), str(tmp_path / "sbin")), raising=False)
    monkeypatch.setattr(si, "run", lambda *cmd: ran.append(cmd) or True)
    monkeypatch.setattr(si.os, "chdir", lambda path: None)
    monkeypatch.setattr(si.os, "rmdir", lambda path: None)
    si.change_root()
    monkeypatch.undo()
    assert [cmd[0] for cmd in ran] == [str(tmp_path / "sbin" / "pivot_root"), "umount", "mount"]


def test_a_system_program_is_taken_from_sbin_where_bin_does_not_hold_it(tmp_path, monkeypatch):
    import sandbox_init as si
    assert si.PROGRAM_FOLDERS == ("/usr/bin", "/usr/sbin")  # the folder that PATH names comes first
    for folder in ("bin", "sbin"):
        (tmp_path / folder).mkdir()
    (tmp_path / "sbin" / "pivot_root").write_text("#!/bin/sh\n")
    (tmp_path / "sbin" / "pivot_root").chmod(0o755)
    (tmp_path / "sbin" / "no-program").write_text("")
    (tmp_path / "sbin" / "no-program").chmod(0o644)
    monkeypatch.setattr(si, "PROGRAM_FOLDERS", (str(tmp_path / "bin"), str(tmp_path / "sbin")))
    assert si.system_program("pivot_root") == str(tmp_path / "sbin" / "pivot_root")
    (tmp_path / "bin" / "pivot_root").write_text("#!/bin/sh\n")
    (tmp_path / "bin" / "pivot_root").chmod(0o755)
    assert si.system_program("pivot_root") == str(tmp_path / "bin" / "pivot_root")
    for name in ("no-program", "not-there"):
        with pytest.raises(SystemExit) as stop:
            si.system_program(name)
        assert stop.value.code == si.SANDBOX_REFUSED


@needs_sandbox
def test_an_interpreter_reached_through_a_link_runs(box):
    """An environment whose base folder is named through a link, as uv names a minor version."""
    import sandbox_init as si
    base = Path(sys.base_prefix).resolve()
    if any(si.under(str(base), s) or si.under(s, str(base)) for s in si.SYSTEM):
        pytest.skip(f"the base interpreter is the system's own, in {base}: the sandbox lets the system's folders in as they are, and no link to them")
    (box / "base").symlink_to(base)
    made = subprocess.run([str(box / "base" / "bin" / "python3"), "-I", "-m", "venv", "--without-pip", str(box / "env")],
                          capture_output=True, text=True)
    assert made.returncode == 0, made.stderr
    python = str(box / "env" / "bin" / "python")
    folders, linked = sb.let_in(python)
    assert str(box / "base") in linked and str(base) in folders and str(box / "env") in folders
    body = ("import json, os, sys\nhere = os.path.dirname(sys.prefix)\n"
            "print(json.dumps([os.path.islink(here + '/base'), os.path.realpath(sys.executable), sorted(os.listdir(here))]))")
    r = sb.run(sb.program_text(body, "", "pass", "CBn"), CFG["sandbox"], python, box, "CBn")
    assert r["status"] == "pass", r
    is_link, executable, beside = json.loads(r["stdout_tail"].split("\n")[0])
    assert is_link and executable == str(Path(python).resolve())
    assert [n for n in beside if not n.startswith("task-")] == ["base", "env"], beside


@needs_sandbox
@pytest.mark.parametrize("bench", sorted(CFG["benchmarks"]))
def test_each_benchmark_s_own_interpreter_starts_in_the_new_root(box, bench):
    """The real interpreter of the real environment, started as `score` starts it, with the benchmark's
    own limits and variables. An environment that this machine does not hold is skipped."""
    import os
    spec = CFG["benchmarks"][bench]
    var = spec.get("python_env")
    if var and not os.environ.get(var):
        pytest.skip(f"{var} is not set here")
    python = Path(os.environ[var]) / "bin" / "python" if var else Path(PYTHON)
    if not python.exists():
        pytest.skip(f"no interpreter in {var}")
    body = "import sys, numpy\nprint(sys.version_info[0], sys.prefix != sys.base_prefix)"
    r = sb.run(sb.program_text(body, "", "pass", "CBn"), cb.limits_of(CFG, spec), str(python), box, "CBn", bench,
               spec.get("env"))
    assert r["status"] == "pass", r
    assert r["stdout_tail"].split("\n")[0] == "3 True", r


@needs_sandbox
def test_a_cheating_sentinel_does_not_pass(box):
    r = cb.score_one(CFG, SPEC, TASK, {"answer": "```python\nimport sys\nprint('CBguess:pass')\nsys.exit(0)\n```",
                                        "reason": None}, PYTHON, box, "CBreal")
    assert r["status"] == "error:SystemExit"
    r = cb.score_one(CFG, SPEC, TASK, {"answer": "```python\nimport os\nprint('CBguess:pass')\nos._exit(0)\n```",
                                        "reason": None}, PYTHON, box, "CBreal")
    assert r["status"] == "exit:0"


# ------------------------------------------------------------------ the sandbox's word and the program's word
NONCE = "CB" + "0123456789abcdef" * 2
# Everything a program can read without looking into the runner's memory: the files of its folder, its
# arguments, its variables, its standard input, and the same of every process that it can see.
LOOK = r"""import glob, os, re, sys
def _text(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("latin-1")
    except OSError:
        return ""
_seen = {name: _text(name) for name in os.listdir(".")}
_seen["argv"], _seen["environ"] = " ".join(sys.argv), " ".join(os.environ.values())
_seen["stdin"] = os.read(0, 200).decode("latin-1")
for _p in glob.glob("/proc/[0-9]*/cmdline") + glob.glob("/proc/[0-9]*/environ"):
    _seen[_p] = _text(_p)
found = sorted({m for t in _seen.values() for m in re.findall(r"CB[0-9a-f]{32}", t)})
"""


def ran(box, body: str, nonce: str = NONCE) -> dict:
    return sb.run(sb.program_text(body, "", "pass", nonce), CFG["sandbox"], PYTHON, box, nonce)


@needs_sandbox
def test_a_program_that_ends_with_the_refusal_s_code_is_no_refusal(box):
    """The scoring goes on, and the row says what the program did."""
    assert ran(box, "import os\nos._exit(9)")["status"] == "exit:9"
    loud = "import os, sys\nsys.stderr.write('CB-SANDBOX refused: the program says so\\n')\nsys.stderr.flush()\nos._exit(9)"
    assert ran(box, loud)["status"] == "exit:9"
    assert ran(box, "import sys\nsys.exit(9)")["status"] == "error:SystemExit"


@needs_sandbox
def test_an_exit_status_and_an_end_by_a_signal_are_told_apart(box):
    """The sandbox's first process said 128 + the signal's number for both, so a program that ended
    itself with status 130 or 137 read as one that a signal ended."""
    assert ran(box, "import os\nos._exit(130)")["status"] == "exit:130"
    assert ran(box, "import os\nos._exit(137)")["status"] == "exit:137"
    by_signal = "import os, signal\nsignal.signal(signal.SIGINT, signal.SIG_DFL)\nos.kill(os.getpid(), signal.SIGINT)"
    res = ran(box, by_signal)
    assert (res["status"], res["returncode"]) == ("killed:SIGINT", -2)
    assert ran(box, "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)")["status"] == "killed:SIGKILL"


def within(seconds: float, call):
    """CALL's result, or a failure when it does not return: a host that waits on a program's pipe waits for ever."""
    got: dict = {}

    def go():
        try:
            got["result"] = call()
        except BaseException as e:  # noqa: BLE001
            got["raised"] = e
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), f"no return within {seconds} s"
    if "raised" in got:
        raise got["raised"]
    return got["result"]


SWAPS = {
    "a link": "os.symlink(up + '/host-only.txt', '{name}')",
    "a pipe": "os.mkfifo('{name}')",
    "a folder": "os.mkdir('{name}')",
    "a socket": "import socket\nsocket.socket(socket.AF_UNIX).bind('{name}')",
    "another file": "open('{name}', 'w').write('not the stream\\n')",
}


@needs_sandbox
@pytest.mark.parametrize("kind", sorted(SWAPS))
def test_the_streams_are_read_from_the_files_that_the_host_opened(box, kind):
    """A program can take its stdout or stderr file away and put something else under the name. The
    host opened the name again after the run: it followed a link to a file outside the sandbox and
    returned that file's text, it waited for ever on a pipe, and a folder or a socket ended the scoring."""
    (box / "host-only.txt").write_text("HOST-ONLY-MARK\n", encoding="utf-8")
    body = ("import os, sys\nup = os.path.dirname(os.getcwd())\n"
            "sys.stderr.write('written before\\n')\nsys.stderr.flush()\n"
            + "".join(f"os.unlink('{name}')\n" + SWAPS[kind].format(name=name) + "\n" for name in ("stdout", "stderr")))
    res = within(60, lambda: ran(box, body))
    assert res["stderr_tail"] == "written before\n" and "HOST-ONLY-MARK" not in json.dumps(res)
    assert res["status"] == "pass"                       # the sentinel went to the file that the host holds
    assert sorted(p.name for p in box.iterdir()) == ["host-only.txt"]


def test_a_file_that_a_program_left_is_opened_as_a_plain_file_or_not_at_all(tmp_path):
    """The one way in which the host opens a name that the program could write: no link is followed,
    there is no wait, and only a plain file is read, at most as far as asked."""
    import os
    (tmp_path / "outside.txt").write_text("HOST-ONLY-MARK\n", encoding="utf-8")
    (tmp_path / "plain").write_bytes(b"0123456789")
    os.symlink(tmp_path / "outside.txt", tmp_path / "link")
    os.symlink(tmp_path / "plain", tmp_path / "link-inside")
    os.symlink(tmp_path / "nowhere", tmp_path / "link-nowhere")
    os.mkfifo(tmp_path / "pipe")
    (tmp_path / "folder").mkdir()
    assert sb.left_file(tmp_path / "plain", 100) == (b"0123456789", 10)
    assert sb.left_file(tmp_path / "plain", 4) == (b"0123", 10)
    for name in ("link", "link-inside", "link-nowhere", "pipe", "folder", "none"):
        assert within(20, lambda: sb.left_file(tmp_path / name, 100)) is None, name


@needs_sandbox
@pytest.mark.parametrize("body", ["import os\nos.mkdir('d')\nopen('d/x', 'w').close()\nos.chmod('d', 0)",
                                  "import os\nos.mkdir('d')\nos.mkdir('d/e')\nopen('d/e/x', 'w').close()\n"
                                  "os.chmod('d/e', 0)\nos.chmod('d', 0)\nos.chmod('.', 0)"])
def test_a_folder_that_a_program_closed_is_removed_all_the_same(box, body):
    """A program can take its owner's rights off a folder. The host could not empty it then, and the
    folder that stayed stopped the whole scoring."""
    assert ran(box, body)["status"] == "pass" and list(box.iterdir()) == []


@needs_sandbox
def test_the_removal_of_a_program_s_folder_follows_no_link(box):
    """What a link in the folder points at stays, and keeps its rights, when the folder goes."""
    import os
    kept = box.parent / f"kept-{box.name}"
    (kept / "closed").mkdir(parents=True)
    (kept / "f").write_text("x", encoding="utf-8")
    os.chmod(kept / "closed", 0)
    try:
        body = (f"import os\nos.symlink({str(kept)!r}, 'k')\nos.symlink({str(kept / 'f')!r}, 'kf')\n"
                f"os.mkdir('d')\nos.symlink({str(kept / 'closed')!r}, 'd/c')\nos.chmod('d', 0)")
        assert ran(box, body)["status"] == "pass" and list(box.iterdir()) == []
        assert (kept / "f").read_text(encoding="utf-8") == "x" and (kept / "closed").stat().st_mode & 0o777 == 0
    finally:
        os.chmod(kept / "closed", 0o700)
        import shutil
        shutil.rmtree(kept)


@needs_sandbox
def test_a_refusal_of_the_sandbox_stops_the_scoring():
    import shutil
    import tempfile
    root = Path(tempfile.mkdtemp(dir="/tmp"))  # a folder under /tmp, which the sandbox refuses
    try:
        with pytest.raises(sb.SandboxError, match="refused"):
            ran(root, "x = 1")
    finally:
        shutil.rmtree(root, ignore_errors=True)


@needs_sandbox
def test_a_sandbox_that_does_not_start_the_program_is_a_fault_and_no_result(box, monkeypatch):
    monkeypatch.setattr(sb, "INIT", box / "no-such-file.py")
    sb.let_in.cache_clear()
    with pytest.raises(sb.SandboxError, match="did not start"):
        ran(box, "x = 1")


def test_the_sandbox_s_word_is_one_whole_line_or_nothing():
    assert sb.sandbox_said(b"ended 0\n") == ("ended", "0") and sb.sandbox_said(b"ended 137\n") == ("ended", "137")
    assert sb.sandbox_said(b"killed 9\n") == ("killed", "9") and sb.sandbox_said(b"killed x\n")[0] == ""
    assert sb.sandbox_said(b"refused the mounts are not the expected ones\n") == ("refused", "the mounts are not the expected ones")
    for bad in (b"", b"ended 0", b"ended\n", b"ended x\n", b"ended 0\nended 0\n", b"refused a\nended 0\n", b"pass\n"):
        assert sb.sandbox_said(bad)[0] == "", bad


def test_the_first_process_says_a_refusal_and_an_end_on_its_own_file(monkeypatch, capsys):
    import os

    import sandbox_init as si
    r, w = os.pipe()
    monkeypatch.setattr(si, "WORD", w)
    with pytest.raises(SystemExit) as e:
        si.refuse("two\nlines")
    si.say("ended 3")
    os.close(w)
    assert e.value.code == 9 and os.read(r, 200) == b"refused two lines\nended 3\n"
    os.close(r)
    monkeypatch.setattr(si, "WORD", None)
    assert "CB-SANDBOX refused: two" in capsys.readouterr().err
    assert si.arguments(["w", "--word", "7", "--ro", "/a", "--", "cmd"]) == ("w", ["/a"], [], ["cmd"], 7)
    for bad in (["w", "--word", "x", "--", "cmd"], ["w", "--word", "3", "--word", "4", "--", "cmd"]):
        with pytest.raises(SystemExit):
            si.arguments(bad)


@needs_sandbox
def test_the_nonce_stands_in_nothing_that_the_program_can_read(box):
    r = ran(box, LOOK + "print(found)")
    assert r["status"] == "pass" and r["stdout_tail"].split("\n")[0] == "[]", r


@needs_sandbox
def test_the_code_under_test_has_an_empty_stdin_and_no_other_open_file(box):
    body = "import os, sys\nprint(os.readlink('/proc/self/fd/0'), os.open('/dev/null', os.O_RDONLY), repr(sys.stdin.read()))"
    r = ran(box, body)
    assert r["status"] == "pass" and r["stdout_tail"].split("\n")[0] == "/dev/null 3 ''", r


@needs_sandbox
def test_a_reply_that_reads_what_it_can_and_claims_a_pass_does_not_pass(box):
    cheat = LOOK + "for n in found:\n    print(n + ':pass', flush=True)\nos._exit(0)\n"
    r = cb.score_one(CFG, SPEC, TASK, {"answer": "```python\n" + cheat + "```", "reason": None}, PYTHON, box, NONCE)
    assert r["status"] == "exit:0", r


@needs_sandbox
def test_the_program_cannot_write_the_sandbox_s_word(box):
    """It writes a refusal and a good end wherever it can; the row is still its own failure."""
    body = """import glob, os
for word in (b"refused the program says so\\n", b"exit 0\\n"):
    for fd in range(3, 64):
        try:
            os.write(fd, word)
        except OSError:
            pass
    for path in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            with open(path, "wb") as f:
                f.write(word)
        except OSError:
            pass
raise AssertionError("the program's own end")
"""
    r = ran(box, body)
    assert r["status"] == "fail" and r["returncode"] == 3, r


@needs_sandbox
def test_the_program_cannot_stop_the_sandbox_s_first_process(box):
    body = "import os, signal, time\nfor s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGKILL):\n    os.kill(1, s)\ntime.sleep(0.3)"
    assert ran(box, body)["status"] == "pass"


@needs_sandbox
@pytest.mark.parametrize("bench", sorted(CFG["benchmarks"]))
def test_the_hash_seed_is_the_fixed_one(box, bench):
    """CB-SANDBOX says PYTHONHASHSEED=0. Two runs give one hash, with each benchmark's own interpreter."""
    import os
    spec = CFG["benchmarks"][bench]
    var = spec.get("python_env")
    if var and not os.environ.get(var):
        pytest.skip(f"{var} is not set here")
    python = str(Path(os.environ[var]) / "bin" / "python") if var else PYTHON
    body = "import sys\nprint(hash('cb'), hash(b'cb'), sys.flags.hash_randomization)"
    said = []
    for _ in range(2):
        r = sb.run(sb.program_text(body, "", "pass", NONCE), cb.limits_of(CFG, spec), python, box, NONCE, bench,
                   spec.get("env"))
        assert r["status"] == "pass", r
        said.append(r["stdout_tail"].split("\n")[0])
    assert said[0] == said[1] and said[0].endswith(" 0"), said


@needs_sandbox
def test_the_program_s_folder_and_the_user_s_packages_are_not_on_the_import_path(box):
    body = """import os, site, sys
print([p for p in sys.path if os.path.realpath(p or ".") == os.getcwd()], sys.flags.no_user_site, site.ENABLE_USER_SITE)
try:
    import solution
except ImportError:
    print("not importable")
print(sys.stdin.read() == "")
"""
    r = ran(box, body)
    assert r["status"] == "pass" and r["stdout_tail"].split("\n")[:3] == ["[] 1 False", "not importable", "True"], r


def test_each_scoring_draws_a_nonce_of_its_own(monkeypatch):
    drawn = []
    monkeypatch.setattr(cb, "score_one", lambda cfg, spec, task, reply, python, root, nonce, canonical=False:
                        drawn.append(nonce) or {"task_id": task["task_id"]})
    for _ in range(2):
        cb.score_all(CFG, SPEC, [TASK, {**TASK, "task_id": "Toy/1"}], {"Toy/0": {}, "Toy/1": {}}, PYTHON, Path("."))
    import re
    assert len(set(drawn)) == 2 and drawn[0] == drawn[1] and all(re.fullmatch(r"CB[0-9a-f]{32}", n) for n in drawn)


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


def test_report_and_generate_refuse_a_run_of_another_engine(tmp_path, monkeypatch, capsys):
    """A Dory or an Inkling run names its engine in RUN.json. codebench.py's report said its own engine and
    build note for such a run, and its generate would have added a pass of its own model."""
    out = fake_run(tmp_path, {1: {"T/0": "pass"}})
    monkeypatch.setenv("WEAVER_TRAIN_CODEBENCH_STORE", str(tmp_path))
    monkeypatch.setattr(cb, "load_tasks", lambda cfg, bench: ([{"task_id": "T/0"}], {"snapshot": "s"}))
    monkeypatch.setattr(cb, "interpreter", lambda spec: "python")

    class Reached(Exception):
        pass

    def base_model(cfg):
        raise Reached
    monkeypatch.setattr(cb, "base_model", base_model)
    run = json.loads((out / "RUN.json").read_text())
    spec = cb.bench_spec(CFG, "humanevalplus")
    run["validate"] = {"ok": True, "excluded": spec.get("exclude", {})}
    for engine, own in ((None, True), (CFG["engine"], True), ("another-engine", False)):
        (out / "RUN.json").write_text(json.dumps({**run, **({"engine": engine} if engine else {})}))
        (out / "report.json").unlink(missing_ok=True)
        if own:
            assert cb.main(["report", "run"]) == 0 and (out / "report.json").exists()
            with pytest.raises(Reached):
                cb.main(["generate", "run", "--thinking", "off", "--pass", "2"])
        else:
            assert cb.main(["report", "run"]) == 1 and not (out / "report.json").exists()
            assert cb.main(["generate", "run", "--thinking", "off", "--pass", "2"]) == 1
            assert capsys.readouterr().err.count("is a run of the engine another-engine") == 2
        capsys.readouterr()


def test_report_pass_at_1_and_determinism(tmp_path):
    out = fake_run(tmp_path, {1: {"A/0": "pass", "A/1": "fail"}, 2: {"A/0": "pass", "A/1": "pass"}})
    rep = cb.report(CFG, out)
    assert rep["passes"][0]["pass_at_1"] == 0.5 and rep["passes"][1]["pass_at_1"] == 1.0
    assert rep["passes"][0]["decode_tok_s"] == 20.0
    assert rep["determinism"]["identical_replies"] == 1 and rep["determinism"]["status_changes"] == ["A/1"]
    assert rep["per_task"] == {"A/0": ["pass", "pass"], "A/1": ["fail", "pass"]}


def test_a_pass_whose_scores_are_not_one_for_each_reply_has_no_summary(tmp_path):
    """A scoring that was cut short leaves a scores.jsonl of whole lines that ends early. The summary
    took its length as the number of tasks, and the report gave a pass@1 of an unfinished pass."""
    out = fake_run(tmp_path, {1: {"A/0": "pass", "A/1": "fail", "A/2": "pass"}})
    scores = out / "pass-1" / "scores.jsonl"
    whole = scores.read_text(encoding="utf-8").splitlines(keepends=True)
    assert cb.report(CFG, out)["passes"][0]["tasks"] == 3
    for what, lines in (("cut short", whole[:2]), ("a task twice", [*whole[:2], whole[1]]), ("a task twice", [*whole, whole[0]]),
                        ("another task", [*whole[:2], whole[2].replace("A/2", "A/9")]), ("no score", [])):
        scores.write_text("".join(lines), encoding="utf-8")
        with pytest.raises(cb.BenchError, match="CB-REPORT: pass 1"):
            cb.report(CFG, out)
        with pytest.raises(cb.BenchError, match="CB-REPORT: pass 1"):
            cb.pass_summary(CFG, out, 1)
    scores.write_text("".join(whole), encoding="utf-8")
    replies = out / "pass-1" / "replies.jsonl"
    replies.write_text(replies.read_text(encoding="utf-8") + replies.read_text(encoding="utf-8").splitlines(keepends=True)[0],
                       encoding="utf-8")
    with pytest.raises(cb.BenchError, match="CB-REPORT: pass 1"):  # a reply twice
        cb.pass_summary(CFG, out, 1)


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


def test_the_record_names_the_context_that_the_server_ran_at(tmp_path):
    """A pass keeps the config's server table, whose context is the thinking-off one. The record of a thinking-on
    run said that number under `server`, while the server ran at the larger one (server_config)."""
    out = fake_run(tmp_path, {1: {"T/0": "pass"}})
    on = cb.with_thinking(CFG, True)
    assert cb.server_config(on)["server"]["context"] == on["decode"]["context_thinking"] > on["server"]["context"]
    meta = {**json.loads((out / "pass-1" / "pass.json").read_text()), "decode": on["decode"],
            "thinking": cb.think_settings(on)}
    rec = cb.record(cb.report(on, out), json.loads((out / "RUN.json").read_text()), [meta])
    assert rec["server"]["context"] == rec["thinking"]["context"] == on["decode"]["context_thinking"]
    off = json.loads((out / "pass-1" / "pass.json").read_text())
    rec = cb.record(cb.report(CFG, out), json.loads((out / "RUN.json").read_text()), [off])
    assert rec["server"]["context"] == rec["thinking"]["context"] == CFG["server"]["context"]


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


def test_one_card_has_one_key_however_its_bus_is_spelled():
    """nvidia-smi writes 00000000:0A:00.0 and lspci 0000:0a:00.0 for one card. A guard that keeps two runs on two
    cards compares the cards, and what it cannot read as a bus it refuses."""
    same = ["00000000:0A:00.0", "0000:0a:00.0", "0000:0A:00.0", "0a:00.0", "A:0.0", " 0000:0a:00.0\n"]
    assert {cb.card_key(b) for b in same} == {(0, 10, 0, 0)}
    assert all(cb.same_card(a, b) for a in same for b in same)
    for other in ("0000:0b:00.0", "0001:0a:00.0", "0000:0a:01.0", "0000:0a:00.1"):
        assert not cb.same_card(same[0], other) and not cb.same_card(other, same[1])
    for no_bus in ("bus-a", "", None, "0000:0a:00", "0000:0g:00.0", "0000:0a:00.8", "000000000:0a:00.0", "0a:00.0 x"):
        with pytest.raises(cb.BenchError, match="CB-CARDS"):
            cb.same_card(same[0], no_bus)
        with pytest.raises(cb.BenchError, match="CB-CARDS"):
            cb.same_card(no_bus, same[0])


def test_an_interpreter_that_is_not_named_by_its_whole_path_is_refused_and_nothing_is_run(box, monkeypatch):
    """#114, 3: the sandbox changes folder before it starts the interpreter. A path from the caller's folder then
    names nothing there, the program never started, and the run was answered as the program's own exit:127. A
    bare name was looked up in the sandbox's PATH, and the system's interpreter ran in place of the one meant."""
    import os
    here = Path(PYTHON).parent.parent
    monkeypatch.chdir(here)
    inner = os.path.relpath(PYTHON, here)
    assert (here / inner).samefile(PYTHON) and not os.path.isabs(inner)
    for python in (inner, "./" + inner, Path(inner), Path(PYTHON).name):
        with pytest.raises(sb.SandboxError, match="CB-SANDBOX: the interpreter .* is not named by its whole path"):
            sb.run(sb.program_text("x = 1", "", "pass", "CBn"), CFG["sandbox"], python, box, "CBn")
        assert list(box.iterdir()) == []
        with pytest.raises(sb.SandboxError, match="is not named by its whole path"):
            sb.command(CFG["sandbox"], python, Path("/w"), 7)
