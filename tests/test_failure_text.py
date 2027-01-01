"""The failure-text run (scripts/codebench/failure_text.py): what it adds to the scorer's runner
and call, and how it bounds a stream. No sandbox and no GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts" / "codebench", REPO / "scripts" / "grader", REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codebench as cb  # noqa: E402
import failure_text as ft  # noqa: E402
import sandbox as sb  # noqa: E402


def test_runner_keeps_every_line_of_the_scorers_runner():
    new = ft.runner_text().splitlines()
    it = iter(new)
    assert all(line in it for line in sb.RUNNER.splitlines())  # the scorer's lines, in order
    added = [line for line in new if line not in sb.RUNNER.splitlines()]
    assert not any("print" in line or "exit" in line for line in added)  # stdout and the exit code are the scorer's
    compile(ft.runner_text().format(call="pass", nonce="N"), "program.py", "exec")


def test_runner_notes_the_traceback_and_reports_as_before(tmp_path, capsys):
    (tmp_path / "solution.py").write_text("def f():\n    return 1 / 0\n", encoding="utf-8")
    program = tmp_path / "program.py"
    program.write_text(ft.runner_text().format(call="f()", nonce="N"), encoding="utf-8")
    import subprocess
    r = subprocess.run([sys.executable, "-I", "-B", str(program)], cwd=tmp_path, capture_output=True, text=True, input="N\n")
    assert (r.returncode, r.stdout, r.stderr) == (4, "\nN:error:ZeroDivisionError\n", "")
    note = (tmp_path / ft.NOTE).read_text(encoding="utf-8")
    assert "ZeroDivisionError: division by zero" in note and '"where": "runner"' in note


def test_call_gains_the_note_only_before_the_suites_assert():
    cfg = cb.load_config()
    plain = cfg["benchmarks"]["humanevalplus"]["call"]
    assert ft.call_text(plain) == plain
    call = cfg["benchmarks"]["bigcodebench"]["call"]
    new = ft.call_text(call)
    assert new.replace(ft.CALL_NOTE, "") == call and new.index(ft.CALL_NOTE) < new.index(ft.ASSERT)
    compile(new.format(entry_point="task_func"), "<call>", "exec")


def test_bounded_keeps_both_ends_and_counts_the_cut():
    small = ft.bounded(b"abc")
    assert small == {"bytes": 3, "cut_bytes": 0, "text": "abc"}
    data = b"a" * ft.KEEP + b"MIDDLE" + b"z" * ft.KEEP
    big = ft.bounded(data)
    assert big["bytes"] == len(data) and big["cut_bytes"] == len(data) - ft.KEEP
    assert big["head"] == "a" * (ft.KEEP // 2) and big["tail"] == "z" * (ft.KEEP // 2)


def test_read_stream_matches_bounded(tmp_path):
    data = bytes(range(256)) * 200
    (tmp_path / "s").write_bytes(data)
    (tmp_path / "small").write_bytes(b"abc")
    with open(tmp_path / "s", "rb") as big, open(tmp_path / "small", "rb") as small:
        assert ft.stream_record(ft.read_stream(big), []) == ft.bounded(data)
        assert ft.read_stream(small) == b"abc"


def held_streams(work: Path, note) -> dict:
    """What tail() keeps of a folder in which the program left NOTE (a function that makes it) as its traceback file."""
    import threading
    (work / "stdout").write_bytes(b"out\n")
    (work / "stderr").write_bytes(b"err\n")
    note(work / ft.NOTE)
    got: dict = {}

    def go():
        ft.STASH.pop(threading.get_ident(), None)
        with open(work / "stdout", "rb") as out, open(work / "stderr", "rb") as err:
            got["tails"] = (ft.tail(out), ft.tail(err))
        got["box"] = ft.STASH.pop(threading.get_ident())
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(20)
    assert not t.is_alive(), "the host waits on what the program left"
    return got


def test_the_traceback_file_is_read_as_a_plain_file_or_not_at_all(tmp_path):
    """The program writes the traceback file, so it can put a link or a pipe under that name. The host
    followed the link and copied a file from outside the sandbox into its record, and waited for ever on
    the pipe."""
    import os
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"where": "runner", "traceback": "HOST-ONLY-MARK"}\n', encoding="utf-8")
    makers = {"plain": lambda p: p.write_text('{"where": "runner", "traceback": "its own"}\n', encoding="utf-8"),
              "link": lambda p: os.symlink(outside, p), "pipe": os.mkfifo, "folder": os.mkdir, "none": lambda p: None}
    for name, make in makers.items():
        work = tmp_path / name
        work.mkdir()
        got = held_streams(work, make)
        assert got["tails"] == ("out\n", "err\n") and got["box"]["stdout"] == b"out\n" and got["box"]["stderr"] == b"err\n"
        if name == "plain":
            assert got["box"]["note"] == b'{"where": "runner", "traceback": "its own"}\n' and got["box"]["note_bytes"] == 44
        else:
            assert "note" not in got["box"] and "note_bytes" not in got["box"], name


def test_a_line_of_the_traceback_file_that_is_not_of_the_form_is_counted_and_ends_nothing(monkeypatch):
    """The program writes the file. A line such as {"traceback": null} is good JSON, and the run ended
    on it with an AttributeError, and all the scoring with it."""
    import threading
    good = [{"where": "runner", "traceback": "Traceback one"},
            {"where": "test", "kind": "failure", "test": "t.T.test_a", "traceback": "Traceback two"}]
    bad = ['{"traceback": null}', '{"where": "runner"}', '{"where": "runner", "traceback": 3}', "[1, 2]", '"text"', "7", "null",
           '{"where": "elsewhere", "traceback": "x"}', '{"where": "test", "kind": {"a": 1}, "traceback": "x"}',
           '{"where": "runner", "traceback": "x", "bytes": "a key of the record"}', "not json", "[" * 100000]
    lines = [json.dumps(good[0]), *bad, json.dumps(good[1])]

    def stub(*a):
        ft.STASH[threading.get_ident()] = {"note": "\n".join(lines).encode(), "note_bytes": 1}
        return {"status": "fail"}
    monkeypatch.setattr(ft, "ORIG_RUN", stub)
    rec = ft.run({"solution.py": "x"}, {}, "python", Path("."), "N")["_ft"]
    assert [(n["where"], n["text"]) for n in rec["tracebacks"]] == [("runner", "Traceback one"), ("test", "Traceback two")]
    assert rec["tracebacks"][1]["kind"] == "failure" and rec["tracebacks"][1]["test"] == "t.T.test_a"
    assert rec["traceback_lines_unread"] == len(bad)


def test_program_keeps_the_scorers_files_and_gives_the_line_the_test_begins_at():
    program = ft.program_text("def f():\n    return 1", "assert f() == 2", "pass", "N")
    assert dict(program) == sb.program_text("def f():\n    return 1", "assert f() == 2", "pass", "N")
    assert program.test_first_line == 4          # two lines of code, an empty line, the test
    assert ft.program_text("", "t", "pass", "N").test_first_line == 3
    assert ft.program_text("a\n", "t", "pass", "N").test_first_line == 4


def test_line_the_test_begins_at_is_the_line_a_traceback_gives(tmp_path):
    """Every kind of line end in the code: the line given is the one the interpreter reports."""
    import re
    import subprocess
    for body in ("def f():\n    return 1", "def f():\r\n    return 1\r\n", "x = 1\ry = 2\n\nz = 3\r", "x = '''a\x0cb\x1cc\u2028d'''"):
        work = tmp_path / str(abs(hash(body)))
        work.mkdir()
        program = ft.program_text(body, "raise ValueError('the test, line one')", "pass", "N")
        for name, text in program.items():
            runner = ft.runner_text().format(call="pass", nonce="N") if name == "program.py" else text
            (work / name).write_text(runner, encoding="utf-8")   # as the sandbox writes them
        r = subprocess.run([sys.executable, "-I", "-B", "program.py"], cwd=work, capture_output=True, text=True, input="N\n")
        assert r.stdout == "\nN:error:ValueError\n"
        lines = re.findall(r'File \\"solution.py\\", line (\d+)', (work / ft.NOTE).read_text(encoding="utf-8"))
        assert lines == [str(program.test_first_line)], body


def test_run_writes_the_line_in_the_record(monkeypatch):
    monkeypatch.setattr(ft, "ORIG_RUN", lambda *a: {"status": "fail"})
    res = ft.run(ft.program_text("a\nb", "t", "pass", "N"), {}, "python", Path("."), "N")
    assert res["_ft"]["test_first_line"] == 4 and list(res["_ft"])[0] == "test_first_line"
    assert "test_first_line" not in ft.run({"solution.py": "x"}, {}, "python", Path("."), "N")["_ft"]
