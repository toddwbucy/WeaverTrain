"""The failure text of a scored reply set: a second run, apart from the scoring.

    python scripts/codebench/failure_text.py REPLIES SCORES BENCH OUT

REPLIES and SCORES are a pass's replies.jsonl and scores.jsonl. OUT is a new folder. The scorer's
own functions run every answer again in the same sandbox, with the same limits, interpreter and
solution.py. Two things differ from the scoring run, and only these:

  1. the runner (program.py) also writes the traceback of the exception it catches to a file in
     the task's folder, before it prints the sentinel it always printed;
  2. BigCodeBench's call also writes each failed test's whole traceback to that file, before its
     assert.

stdout and stderr are not written to, so the status is read as in the scoring run. This script
reads the whole of both streams and the traceback file before the folder is deleted. The streams
are read from the files that the sandbox holds open. The program writes the traceback file, so it
is opened by the sandbox's one function for a name that the program controls (no link followed, no
waiting, a plain file alone), and a line of it that is not of the form is counted and not used.

Each record of a task that ran also carries test_first_line: the line of solution.py, counted
from 1 as a traceback counts it, at which the test's text begins. solution.py is the code under
test, an empty line, then the test. A frame of solution.py on an earlier line is in the code
under test, and a frame on that line or a later one is in the test.

It writes to OUT:
  failure_text.jsonl   one line per task that did not pass: the tracebacks, stdout and stderr
  statuses.jsonl       task_id, the status here and the status in SCORES, for every task
  summary.json         counts, the tasks whose status differs from SCORES, the bounds, the hashes
The verdicts stay those of SCORES. Nothing in the scorer's files or in SCORES is changed.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import codebench as cb  # noqa: E402
import sandbox as sb  # noqa: E402

KEEP = 16384          # bytes kept of each stream and of each traceback: the first half and the last half
NOTE = "_cb_failure.jsonl"
NOTE_MAX = 8 * 2**20  # the traceback file is read up to here

RUNNER_HEAD = '''import os as _cb_os
_cb_sys._cb_failure_path = _cb_os.path.join(_cb_os.path.dirname(_cb_os.path.abspath(__file__)), "%s")
def _cb_note(_cb_path=_cb_sys._cb_failure_path, _cb_open=open):
    try:
        import json, traceback
        with _cb_open(_cb_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(where="runner", traceback=traceback.format_exc())) + "\\n")
    except BaseException:
        pass
''' % NOTE

CALL_NOTE = r'''try:
    import json as _cb_json, sys as _cb_sys2
    _cb_p = getattr(_cb_sys2, "_cb_failure_path", None)
    if _cb_p:
        with _cb_sys2.modules["io"].open(_cb_p, "a", encoding="utf-8") as _cb_ff:
            for _cb_kind, _cb_list in (("failure", _cb_result.failures), ("error", _cb_result.errors)):
                for _cb_t, _cb_tb in _cb_list:
                    _cb_ff.write(_cb_json.dumps(dict(where="test", kind=_cb_kind, test=_cb_t.id(), traceback=_cb_tb)) + "\n")
except BaseException:
    pass
'''
ASSERT = "assert _cb_result.wasSuccessful()"


def once(text: str, old: str, new: str) -> str:
    cb.require(text.count(old) == 1, f"FT: {old!r} is not in the scorer's text exactly once")
    return text.replace(old, new)


def runner_text() -> str:
    """The scorer's runner, with the note written in each place it catches an exception."""
    r = once(sb.RUNNER, "import types as _cb_types\n", "import types as _cb_types\n" + RUNNER_HEAD)
    r = once(r, "except AssertionError:\n", "except AssertionError:\n    _cb_note()\n")
    return once(r, "except BaseException as _cb_e:\n", "except BaseException as _cb_e:\n    _cb_note()\n")


def call_text(call: str) -> str:
    """BigCodeBench's call with the tests' tracebacks noted before its assert; any other call as it is."""
    if ASSERT not in call:
        return call
    cb.require("{" not in CALL_NOTE and "}" not in CALL_NOTE, "FT: a brace in the call's note")
    return once(call, ASSERT, CALL_NOTE + ASSERT)


def bounded(data: bytes) -> dict:
    text = lambda b: b.decode("utf-8", errors="replace")
    if len(data) <= KEEP:
        return {"bytes": len(data), "cut_bytes": 0, "text": text(data)}
    return {"bytes": len(data), "cut_bytes": len(data) - KEEP, "head": text(data[:KEEP // 2]), "tail": text(data[-KEEP // 2:])}


def read_stream(held) -> bytes | dict:
    """The whole stream if it is small, else its two ends, read without loading the middle. HELD is
    the stream's file as the sandbox opened it before the program started."""
    fd = held.fileno()
    size = os.fstat(fd).st_size
    if size <= KEEP:
        return os.pread(fd, KEEP, 0)
    return {"bytes": size, "head": os.pread(fd, KEEP // 2, 0), "tail": os.pread(fd, KEEP // 2, size - KEEP // 2)}


STASH: dict[int, dict] = {}
ORIG_TAIL, ORIG_RUN, ORIG_PROGRAM = sb.tail, sb.run, sb.program_text


class Program(dict):
    """The scorer's two files, and the line of solution.py at which the test's text begins."""

    test_first_line: int


def program_text(body: str, test: str, call: str, nonce: str) -> Program:
    """The scorer's files, unchanged. Beside them, the line the test begins at, counted as the
    runner's compile counts it: the runner reads solution.py with every line end made a newline."""
    program = Program(ORIG_PROGRAM(body, test, call, nonce))
    before = body + "\n\n"
    cb.require(program["solution.py"] == before + test + "\n", "FT: solution.py is not the code, an empty line, the test")
    program.test_first_line = before.replace("\r\n", "\n").replace("\r", "\n").count("\n") + 1
    return program


def tail(held) -> str:
    """The scorer's tail, unchanged in what it returns. Beside it, keep the stream and the note."""
    path = Path(held.name)
    box = STASH.setdefault(threading.get_ident(), {})
    box[path.name] = read_stream(held)
    box["work"] = str(path.parent)
    note = sb.left_file(path.parent / NOTE, NOTE_MAX) if path.name == "stderr" else None
    if note is not None:
        box["note"], box["note_bytes"] = note
    return ORIG_TAIL(held)


def clean(text: str, swaps: list[tuple[str, str]]) -> str:
    for old, new in swaps:
        text = text.replace(old, new)
    return text


NOTE_FORM = {"runner": {"where", "traceback"}, "test": {"where", "kind", "test", "traceback"}}


def note_of(line: str) -> dict | None:
    """One line of the traceback file as the runner or the call wrote it: an object with these keys
    and a text under each. The program under test can write the file too, so any other line is None."""
    try:
        n = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(n, dict) or not all(isinstance(v, str) for v in n.values()):
        return None
    return n if set(n) == NOTE_FORM.get(n.get("where")) else None


def stream_record(raw: bytes | dict, swaps) -> dict:
    if isinstance(raw, bytes):
        rec = bounded(raw)
    else:
        rec = {"bytes": raw["bytes"], "cut_bytes": raw["bytes"] - KEEP,
               "head": raw["head"].decode("utf-8", errors="replace"), "tail": raw["tail"].decode("utf-8", errors="replace")}
    return {k: clean(v, swaps) if isinstance(v, str) else v for k, v in rec.items()}


def run(program, limits, python, root, nonce, name="task", extra_env=None) -> dict:
    """The scorer's run, with what tail() kept added under one key."""
    STASH.pop(threading.get_ident(), None)
    res = ORIG_RUN(program, limits, python, root, nonce, name, extra_env)
    box = STASH.pop(threading.get_ident(), {})
    swaps = sorted([(box.get("work", "\0"), "WORK"), (nonce, "<nonce>"), *PREFIXES], key=lambda s: -len(s[0]))
    notes, bad = [], 0
    for line in box.get("note", b"").decode("utf-8", errors="replace").splitlines():
        n = note_of(line)
        if n is None:
            bad += 1
            continue
        tb = bounded(n.pop("traceback").encode("utf-8", errors="replace"))
        notes.append({**n, **{k: clean(v, swaps) if isinstance(v, str) else v for k, v in tb.items()}})
    line = getattr(program, "test_first_line", None)
    res["_ft"] = {**({"test_first_line": line} if line is not None else {}),
                  "stdout": stream_record(box.get("stdout", b""), swaps), "stderr": stream_record(box.get("stderr", b""), swaps),
                  "tracebacks": notes, "traceback_file_bytes": box.get("note_bytes", 0),
                  **({"traceback_lines_unread": bad} if bad else {})}
    return res


PREFIXES: list[tuple[str, str]] = []


def python_roots(python: str) -> list[str]:
    """The base interpreter's folder under each name it has: every link from PYTHON to the real file."""
    roots, p = [], Path(python)
    while p.is_symlink():
        p = Path(os.path.normpath(p.parent / os.readlink(p)))
        roots.append(str(p.parents[1]))
    return sorted({*roots, str(Path(os.path.realpath(python)).parents[1])} - {str(Path(python).parents[1])})


def main(argv: list[str]) -> int:
    replies_path, scores_path, bench, out = Path(argv[0]), Path(argv[1]), argv[2], Path(argv[3])
    cb.require(not out.exists(), f"FT: {out} exists")
    cfg = cb.load_config()
    tasks, _ = cb.load_tasks(cfg, bench)
    spec = cb.bench_spec(cfg, bench)
    python = cb.interpreter(spec)
    PREFIXES.extend([(str(Path(python).parents[1]), "ENV"), *((r, "PYTHON") for r in python_roots(python)),
                     (str(cb.REPO), "REPO"), (str(Path.home()), "HOME")])
    first = {r["task_id"]: r for r in cb.read_jsonl(scores_path)}
    replies = {r["task_id"]: r for r in cb.read_jsonl(replies_path)}
    scored, _ = cb.split_excluded(spec, tasks)
    cb.require(sorted(replies) == sorted(t["task_id"] for t in scored) == sorted(first), "FT: the replies or scores are not the scored tasks")
    out.mkdir(parents=True)
    scorer_runner = sb.RUNNER
    sb.RUNNER, sb.tail, sb.run, sb.program_text = runner_text(), tail, run, program_text
    spec2 = {**spec, "call": call_text(spec["call"])}
    t0 = time.time()
    probes = cb.sandbox_check(cfg, python, out / "sandbox", spec2)   # with the changed runner: every probe as expected
    rows = cb.score_all(cfg, spec2, scored, replies, python, out / "sandbox")
    seconds = round(time.time() - t0, 1)
    has_base = bool(spec.get("base"))
    keys = ("status", "base_status") if has_base else ("status",)
    statuses, texts, differs = [], [], []
    for r in rows:
        f = first[r["task_id"]]
        statuses.append({"task_id": r["task_id"], **{k: r.get(k) for k in keys}, **{f"first_{k}": f.get(k) for k in keys}})
        if any(r.get(k) != f.get(k) for k in keys):
            differs.append(r["task_id"])
        if any(r.get(k) != "pass" for k in keys):
            line = {"task_id": r["task_id"], "status": r["status"], "returncode": r.get("returncode"),
                    "seconds": r.get("seconds"), "reply_reason": r.get("reply_reason") or r.get("reason"),
                    **(r.get("_ft") or {"note": "no run: the scorer gave no_reply"})}
            if has_base:
                line["base"] = {"status": r.get("base_status"), "returncode": r.get("base_returncode"),
                                **(r.get("base__ft") or {})}
            texts.append(line)
    cb.write_jsonl(out / "failure_text.jsonl", texts)
    cb.write_jsonl(out / "statuses.jsonl", statuses)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    summary = {
        "what": "failure text, a second run apart from the scoring; the verdicts are those of the scores file",
        "bench": bench, "at": cb.now(), "seconds": seconds, "tasks": len(rows),
        "replies_sha256": sha(replies_path), "scores_sha256": sha(scores_path),
        "statuses_here": cb.counts(rows), "statuses_in_scores": cb.counts(list(first.values())),
        **({"base_statuses_here": cb.counts(rows, "base_status")} if has_base else {}),
        "status_differs_from_scores": differs,
        "not_passed": len(texts),
        "with_a_traceback": sum(1 for t in texts if t.get("tracebacks") or (t.get("base") or {}).get("tracebacks")),
        "test_first_line": "the line of solution.py, counted from 1, at which the test's text begins",
        "keep_bytes": KEEP, "placeholders": ["WORK", "ENV", "PYTHON", "REPO", "HOME", "<nonce>"],
        "sandbox_probes_as_expected": all(v["want"] == v["got"] for v in probes.values()), "probes": len(probes),
        "limits": cb.limits_of(cfg, spec), "programs": cb.program_python(python), "code": cb.code_identity(),
        "this_script_sha256": sha(__file__),
        "scorer_runner_sha256": cb.sha256_text(scorer_runner), "runner_here_sha256": cb.sha256_text(sb.RUNNER),
        "call_changed": spec2["call"] != spec["call"],
        "failure_text_sha256": sha(out / "failure_text.jsonl"), "statuses_sha256": sha(out / "statuses.jsonl"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    left = sorted(p.name for p in (out / "sandbox").iterdir())
    print(json.dumps({k: summary[k] for k in ("tasks", "seconds", "statuses_here", "status_differs_from_scores",
                                              "not_passed", "with_a_traceback")}), "left in sandbox:", left)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (cb.BenchError, sb.SandboxError, cb.mf.ManifestError) as e:
        print(f"[failure_text] FAILED: {e}", file=sys.stderr)
        sys.exit(1)
