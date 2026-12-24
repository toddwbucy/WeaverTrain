"""The failure-text run (scripts/codebench/failure_text.py): what it adds to the scorer's runner
and call, and how it bounds a stream. No sandbox and no GPU."""

from __future__ import annotations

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
    r = subprocess.run([sys.executable, "-I", "-B", str(program)], cwd=tmp_path, capture_output=True, text=True)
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
    assert ft.stream_record(ft.read_stream(tmp_path / "s"), []) == ft.bounded(data)
    assert ft.read_stream(tmp_path / "none") == b""
