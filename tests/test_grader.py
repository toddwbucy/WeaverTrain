"""The headless grader (docs/grader-headless-brief.md): no GPU, a stub llama-server over HTTP."""

from __future__ import annotations

import ast
import copy
import csv
import hashlib
import http.server
import json
import os
import re
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GRADER = REPO / "scripts" / "grader"
for p in (GRADER, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import grader  # noqa: E402
import grader_checks as gc  # noqa: E402
import grader_report  # noqa: E402
import grader_review  # noqa: E402
import grader_server as gs  # noqa: E402
import grader_state as st  # noqa: E402
import ste_check  # noqa: E402


# ------------------------------------------------------------------ HG-PROGRAM
def imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found


def test_program_imports_only_the_standard_library_and_the_checker():
    own = {p.stem for p in GRADER.glob("*.py")}
    for path in list(GRADER.glob("*.py")) + [REPO / "scripts" / "ste_check.py"]:
        extra = imports(path) - set(sys.stdlib_module_names) - own - {"ste_check", "__future__"}
        assert not extra, (path.name, extra)


def test_prompts_match_their_pins():
    cfg = grader.load_config()
    for name in ("to_english", "grade"):
        text = (GRADER / "prompts" / f"{name}.txt").read_text(encoding="utf-8")
        assert hashlib.sha256(text.encode()).hexdigest() == cfg["prompts"][name]
        assert text.isascii()


def test_tables_match_the_spec():
    """GRADER-TABLES: every table, key and column as the Spec writes them."""
    spec = (REPO / "docs" / "grader-agent-Spec.md").read_text()
    section = spec[spec.index("**GRADER-TABLES.**"):spec.index("**GRADER-QUERIES.**")]
    seen = {}
    for line in section.splitlines():
        m = re.match(r"\| `(\w+)` \| `([^|]+?)`[^|]*\| (.+?) \| (in|out)", line)
        if m:
            cols = re.findall(r"`(\w+)` (text|integer|boolean|json)", m.group(3))
            seen[m.group(1)] = cols
    assert set(seen) == set(st.TABLES)
    for name, cols in seen.items():
        assert [(c, t) for c, t in cols] == st.TABLES[name][1], name


# ------------------------------------------------------------------ HG-CHECKS
LEX = ste_check.Lexicon.build(
    {"the": ["art"], "do": ["v"], "test": ["n", "v"], "this": ["pron"], "is": ["v"], "a": ["art"],
     "file": ["n"], "set": ["v"], "value": ["n"], "to": ["prep"], "make": ["v"], "change": ["n", "v"]},
    {"utilize": ["v"]}, {"utilize": ["use"]}, ["run"], ["function"], ["do", "set", "make", "change", "test", "is"])


@pytest.mark.parametrize("out,masked", [
    ("Set the value.", "Set the value to 3."),
    ("Copy this line from the example exactly here.", "Make a change."),
    ("<h4>Set the value.", "Set the value."),
    ("Set the value to the file " * 10, "Set the value to the file now please do it now."),
])
def test_guard_equals_r1_guard(out, masked):
    import ste_convert
    from types import SimpleNamespace
    examples = {"Copy this line from the example exactly here."}
    want = {"ok": True, "hard": {}, "soft": {}}
    ste_convert.Converter.guard(SimpleNamespace(example_lines=examples), want, out, masked)
    got = gc.guard({"ok": True, "hard": {}, "soft": {}}, out, masked, examples)
    assert got == want


@pytest.mark.parametrize("text", ["145.[[C8]] and [[C1]]/[[C2]]", "call [[C17]]([[C13]]) now", "**[[C3]]**:"])
def test_glued_literals_equal_r1(text):
    import ste_experiment
    assert gc.glued_literals(text) == ste_experiment.glued_literals(text)


def test_placeholders_need_a_order():
    a = "Use [[C1]] then [[C2]]."
    assert gc.placeholders("Use [[C1]] then [[C2]].", a)["ok"]
    swapped = gc.placeholders("Use [[C2]] then [[C1]].", a)
    assert not swapped["ok"] and swapped["same_set"] and swapped["order_differs"]
    assert gc.placeholders("Use [[C1]].", a)["missing"] == ["[[C2]]"]
    assert gc.placeholders("Use [[C1]] [[C1]] [[C2]].", a)["extra_or_repeated"] == ["[[C1]]"]


def test_data_keeps_numbers_and_literals_but_not_list_markers():
    a = "1. Set line 2633 to 145.[[C8]] in version 2.1."
    assert gc.data("Set line 2633 to 145.[[C8]] in version 2.1.", a)["ok"]
    lost = gc.data("Set the line to [[C8]] in version 2.", a)
    assert lost["numbers"] == ["2.1", "2633"] and lost["literals"] == ["145.[[C8]]"]


def test_not_empty_and_no_wrapper():
    assert not gc.not_empty("  ", "x")["ok"]
    assert gc.not_empty("same", " same ")["copy"]
    assert gc.no_wrapper("<<<TEXT\nhi\nTEXT>>>")["found"] == ["<<<TEXT", "TEXT>>>"]
    assert not gc.no_wrapper("<think></think>ok")["ok"]
    assert gc.no_wrapper("A plain text.")["ok"]


def test_compare_normalizes_case_and_space_and_keeps_placeholders():
    r = gc.compare("Set  the [[C1]] value.", "set the [[C1]]\nvalue.")
    assert r == {"match": True, "removed": [], "added": []}
    r = gc.compare("Set the [[C1]] value.", "Set the [[C2]] number.")
    assert not r["match"] and r["removed"] == ["[[C1]]", "value"] and r["added"] == ["[[C2]]", "number"]
    assert gc.settle(["a b", "A  b"]) == "settled"
    assert gc.settle(["a b", "a c", "a d"]) == "drifting"
    assert gc.settle(["a b", None]) is None


def test_ste_columns_alternate():
    assert [c for c in st.column_order(7) if gc.is_ste_column(c)] == ["b", "d", "e2", "e4"]


def test_parse_grade():
    good = grader.parse_grade("VERDICT: minor drift\nDRIFT: omission\nREASON: drops the version.")
    assert good == {"verdict": "minor drift", "drift": "omission", "reason": "drops the version."}
    assert grader.parse_grade("VERDICT: fine\nDRIFT: none\nREASON: x")["verdict"] == "unparsed"
    assert grader.parse_grade("VERDICT: faithful\nDRIFT: none")["verdict"] == "unparsed"
    assert grader.parse_grade("VERDICT: faithful\nDRIFT: none\nREASON: ok\nmore")["verdict"] == "unparsed"


def test_intervals():
    lo, hi = grader_report.wilson(6, 63)
    assert 0.04 < lo < 0.05 and 0.19 < hi < 0.20
    lo, hi = grader_report.newcombe(6, 63, 6, 63)
    assert lo < 0 < hi and abs(lo + hi) < 1e-9


def test_balanced_sample_is_fixed_and_balanced():
    items = [((s, b), f"{s}{b}{i}") for s in "xy" for b in range(3) for i in range(10)]
    a, b = st.balanced_sample(items, 12, 7), st.balanced_sample(list(reversed(items)), 12, 7)
    assert a == b and len(a) == 12
    assert all(sum(v.startswith(f"{s}{n}") for v in a) == 2 for s in "xy" for n in range(3))


# ------------------------------------------------------------------ stub llama-server
END = "<|im_start|>assistant\n<think></think>"


class Stub:
    """Answers /apply-template, /tokenize and /completion like llama-server, from a reply function."""

    def __init__(self, reply):
        self.reply, self.calls, self.reuse, self.bos = reply, [], 0, 0
        # GRADER-REPLY-FAULT: a reply of stop type "fault" answers like llama-server at e21cdc11 when the
        # output is malformed UTF-8: HTTP 500 with the text, and the call's lines in the server log.
        self.build, self.log = "b8783-e21cdc11a", None
        self.fault = {"prefix": "Failed to parse input at pos ", "pos": 0, "eval_extra": 0, "truncated": 0,
                      "log": True, "eos": True}
        stub = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/apply-template":
                    out = {"prompt": json.dumps(body["messages"]) + END}
                elif self.path == "/tokenize":
                    bos = stub.bos if body.get("add_special") else 0  # like llama-server: off by default
                    out = {"tokens": list(range(len(body["content"]) // 4 + bos))}
                else:
                    msgs = json.loads(body["prompt"][:-len(END)])
                    stub.calls.append({"messages": msgs, "body": body})
                    content, stop = stub.reply(msgs[0]["content"], msgs[1]["content"], body["n_predict"])
                    n = len(body["prompt"]) // 4 + stub.bos  # /completion adds the BOS
                    if stop == "fault":
                        f = stub.fault
                        m = len(content) // 4 + 1 + f["eval_extra"]  # the text's tokens and the EOS
                        if not f["eos"]:
                            m = body["n_predict"]
                        if f["log"]:
                            with open(stub.log, "a") as log:
                                log.write(f"prompt eval time =       1.00 ms / {n:6d} tokens\n"
                                          f"       eval time =       1.00 ms / {m:6d} tokens\n"
                                          f"slot      release: id  0 | task 1 | stop processing: "
                                          f"n_tokens = {n + m - 1}, truncated = {f['truncated']}\n")
                        data = json.dumps({"error": {"code": 500, "type": "server_error", "message":
                                           f"{f['prefix']}{f['pos']}: {content}"}}).encode()
                        self.send_response(500)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    out = {"content": content, "stop_type": stop,
                           "timings": {"prompt_n": n - stub.reuse, "predicted_n": 5, "prompt_ms": 1.0,
                                       "predicted_ms": 1.0}}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def inner(user: str) -> str:
    return user.split("<<<TEXT\n", 1)[1].rsplit("\nTEXT>>>", 1)[0]


def default_reply(system, user, budget):
    if system.startswith("GRADE"):
        return "VERDICT: faithful\nDRIFT: none\nREASON: same meaning.", "eos"
    text = inner(user)
    if "FAILME" in text:
        return text, "limit"
    if system.startswith("STE"):
        return "Do the test. " + text, "eos"
    return text.replace("Do the test. ", ""), "eos"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A state file installed from small stand-in inputs, with a stub server for every arm."""
    files = {}

    def write(name, data: bytes):
        p = tmp_path / name
        p.write_bytes(data)
        files[name] = p
        return hashlib.sha256(data).hexdigest()

    cfg = copy.deepcopy(grader.load_config())
    cfg["base"]["gguf_sha256"] = write("base.gguf", b"base")
    adapters = []
    for name, epoch in (("granite-r1-epoch-2", 2), ("new-epoch-1", 1), ("new-epoch-2", 2)):
        sha = write(f"{name}.gguf", name.encode())
        adapters.append({"name": name, "gguf_sha256": sha, "peft_tree": "p" * 64, "run_tree": "r" * 64,
                         "epoch": epoch, "stage": "forward", "base_sha256": cfg["base"]["gguf_sha256"]})
    adapters_sha = write("adapters.jsonl", b"".join(json.dumps(a).encode() + b"\n" for a in adapters))
    samples = []
    for i in range(12):
        sets = "heldout,existing" if i < 6 else ("training_sample" if i < 9 else "reverse_pool,existing")
        text = f"Set the value [[C1]] to {i + 2}." + (" FAILME" if i == 5 else "")
        samples.append({"row_id": f"r{i:02d}", "set": sets, "kind": "narration", "uuid": f"u{i}",
                        "a_text": text, "code_map": ["`x`"], "length_bin": i % 3})
    samples_sha = write("samples.jsonl", b"".join(json.dumps(s).encode() + b"\n" for s in samples))
    cfg["prompts"]["to_ste"] = write("folded.txt", b"STE prompt")
    cfg["checks"]["approved_verbs"] = write("verbs.json", b"{}")
    handover = tmp_path / "handover.toml"
    handover.write_text(
        "[files]\n" + "".join(f'{k} = "{v}"\n' for k, v in {
            "base_gguf": files["base.gguf"], "to_ste": files["folded.txt"], "approved_verbs": files["verbs.json"],
            "samples": files["samples.jsonl"], "adapters": files["adapters.jsonl"]}.items()) +
        f'[sha256]\nsamples = "{samples_sha}"\nadapters = "{adapters_sha}"\n' +
        "[adapter_files]\n" + "".join(f'"{a["name"]}" = "{files[a["name"] + ".gguf"]}"\n' for a in adapters))
    # the real prompts, with markers the stub reads first
    real = {"to_english": "ENGLISH " + (GRADER / "prompts" / "to_english.txt").read_text(),
            "grade": "GRADE " + (GRADER / "prompts" / "grade.txt").read_text()}
    monkeypatch.setattr(grader, "PROMPTS", tmp_path)
    for name, text in real.items():
        cfg["prompts"][name] = write(f"{name}.txt", text.encode())
    monkeypatch.setattr(grader, "checker_bundle", lambda cfg: {"sha256": "b" * 64, "examples": set()})
    monkeypatch.setattr(grader, "install_words", lambda db: st.insert(
        db, "ste_words", {"word": "set", "part": "v", "status": "approved", "note": None}))
    monkeypatch.setattr(grader, "sha256_file",
                        lambda p: cfg["checks"]["approved_verbs"] if Path(p).name == "approved-verbs.json"
                        else hashlib.sha256(Path(p).read_bytes()).hexdigest())
    monkeypatch.setattr(ste_check.Lexicon, "load", classmethod(lambda cls, *a: LEX))
    monkeypatch.setenv("WEAVER_TRAIN_GRADER_GPU_BUS", "00000000:01:00.0")
    monkeypatch.setenv("WEAVER_TRAIN_GGUF_CUDA_TOOLCHAIN", str(tmp_path))
    monkeypatch.setenv("WEAVER_TRAIN_GRADER_ITEM_SECRET", "s" * 40)

    stub = Stub(default_reply)
    started = []

    def start(self):
        self.port = stub.port
        self.build_info = stub.build
        stub.log = self.log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.touch()
        started.append({"lora": self.lora, "cache": self.cache, "command": self.command(1)})
        return {"ready_seconds": 0.0, "cuda_index": 0, "device_line": "stub", "build_line": "stub"}

    monkeypatch.setattr(gs.Server, "start", start)
    monkeypatch.setattr(gs.Server, "stop", lambda self: None)
    db = st.connect(tmp_path / "state.sqlite", create=True)
    grader.install(db, cfg, handover)
    yield {"db": db, "cfg": cfg, "stub": stub, "started": started, "tmp": tmp_path, "samples": samples}
    stub.close()


def run_all(w, **kw) -> str:
    run_id = grader.new_run(w["db"], w["cfg"], hops=0, reverse=False, cache=False,
                            **({"adapter": None, "sets": ["heldout", "training_sample"]} | kw))
    while True:
        out = grader.step(w["db"], w["cfg"], run_id, rows=None, logdir=w["tmp"] / "logs")
        if out.get("status") == "completed":
            return run_id


def test_install_seals_the_input_tables(world):
    db = world["db"]
    assert set(st.verify_sealed(db)) == set(st.INPUT_TABLES)
    db.execute("UPDATE samples SET a_text = 'x' WHERE row_id = 'r00'")
    with pytest.raises(st.StateError, match="samples changed"):
        st.verify_sealed(db)


def test_install_refuses_a_second_install(world):
    with pytest.raises(grader.GraderError, match="already installed"):
        grader.install(world["db"], world["cfg"], world["tmp"] / "handover.toml")


def test_a_run_builds_one_column_per_pass_then_grades(world):
    db, stub = world["db"], world["stub"]
    run_id = run_all(world, adapter="new-epoch-1", sets=["heldout", "training_sample"])
    calls = [c["messages"][0]["content"][:5] for c in stub.calls]
    # pass by pass: 9 rows of B, C for the 8 rows whose B did not fail, D, then the grade
    assert calls == ["STE p"] * 9 + ["ENGLI"] * 8 + ["STE p"] * 8 + ["GRADE"] * 8
    assert all(c["body"]["temperature"] == 0 and c["body"]["top_k"] == 1 and c["body"]["samplers"] == ["top_k"]
               and c["body"]["cache_prompt"] is False and c["body"]["seed"] == 0 for c in stub.calls)
    # every call is one system and one user message; a pass never sees an earlier column
    first_c = [c for c in stub.calls if c["messages"][0]["content"].startswith("ENGLISH")][0]
    assert inner(first_c["messages"][1]["content"]).startswith("Do the test. ")
    grade = [c for c in stub.calls if c["messages"][0]["content"].startswith("GRADE")][0]["messages"][1]["content"]
    assert grade.startswith("<<<A\n") and "Do the test" not in grade
    # the arm's server for translation, the base alone for the grade
    assert [s["lora"] is not None for s in world["started"]] == [True, True, True, False]
    rows = {r["row_id"]: r for r in st.rows(db, "bounce", "run_id = ?", (run_id,))}
    failed = rows["r05"]
    assert failed["finish"]["b"]["failed"] and failed["c"] is None and failed["grade_ac"] == "skipped"
    ok = rows["r00"]
    assert ok["b"] == "Do the test. Set the value [[C1]] to 2." and ok["c"] == "Set the value [[C1]] to 2."
    assert ok["checks"]["b"]["passed"] and ok["grade_ac"] == "faithful"
    assert ok["grade_bd"]["match"] and ok["settle"] == "settled" and ok["gap"] is False
    assert st.get(db, "runs", run_id=run_id)["status"] == "completed"


def test_the_clear_rule_stops_a_reused_prompt(world):
    world["stub"].reuse = 3
    with pytest.raises(gs.ServerError, match="GRADER-CLEAR"):
        run_all(world, adapter="new-epoch-1")


def test_cache_flag_is_recorded_and_sent(world):
    run_id = grader.new_run(world["db"], world["cfg"], adapter=None, sets=["heldout"], hops=0, reverse=False,
                            cache=True)
    world["stub"].reuse = 3
    grader.step(world["db"], world["cfg"], run_id, rows=2, logdir=world["tmp"])
    assert world["stub"].calls[-1]["body"]["cache_prompt"] is True
    assert "--cache-prompt" in world["started"][-1]["command"]
    assert st.get(world["db"], "runs", run_id=run_id)["decode"]["cache"] is True


def test_a_changed_adapter_file_stops_the_run(world):
    run_id = grader.new_run(world["db"], world["cfg"], adapter="new-epoch-1", sets=["heldout"], hops=0,
                            reverse=False, cache=False)
    (world["tmp"] / "new-epoch-1.gguf").write_bytes(b"other bytes")
    with pytest.raises(grader.GraderError, match="changed"):
        grader.step(world["db"], world["cfg"], run_id, rows=1, logdir=world["tmp"])


def test_a_wrong_adapter_hash_is_refused_at_new_run(world):
    (world["tmp"] / "new-epoch-2.gguf").write_bytes(b"tampered")
    with pytest.raises(grader.GraderError, match="sha256 differs"):
        grader.new_run(world["db"], world["cfg"], adapter="new-epoch-2", sets=["heldout"], hops=0,
                       reverse=False, cache=False)


def test_too_long_prompts_fail_before_the_call(world):
    world["cfg"]["server"]["context"] = 20
    run_id = grader.new_run(world["db"], world["cfg"], adapter=None, sets=["heldout"], hops=0, reverse=False,
                            cache=False)
    grader.step(world["db"], world["cfg"], run_id, rows=None, logdir=world["tmp"])
    r = st.rows(world["db"], "bounce", "run_id = ?", (run_id,))[0]
    assert r["finish"]["b"]["reason"] == "too_long" and not world["stub"].calls


def forward_stage(w) -> dict:
    runs = {"base1": run_all(w, adapter=None, label="1"), "base2": run_all(w, adapter=None, label="2"),
            "old": run_all(w, adapter="granite-r1-epoch-2"), "e1": run_all(w, adapter="new-epoch-1"),
            "e2": run_all(w, adapter="new-epoch-2")}
    return runs


def test_forward_pick_review_and_bar(world):
    db, cfg = world["db"], world["cfg"]
    runs = forward_stage(world)
    pick = grader.pick_forward(db, cfg)
    assert pick["pick"]["adapter"] == "new-epoch-1"  # a tie goes to the earlier epoch
    path = world["tmp"] / "forward.csv"
    out = grader_review.review_out(db, cfg, "forward", path, [runs["old"], runs["e1"]])
    assert out["items"] == 10  # 5 accepted heldout B per arm
    rows = list(csv.DictReader(open(path)))
    assert [r["item_id"] for r in rows] == sorted(r["item_id"] for r in rows)
    assert "faithful" not in path.read_text() and "new-epoch" not in path.read_text()
    for i, r in enumerate(rows):
        r["verdict"] = "incorrect" if i % 3 == 0 else "correct"
        r["reasons"] = "minor drift" if i % 3 == 0 else ""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=grader_review.HEADER)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(st.StateError, match="still open"):
        st.arm_counts(db, "agree")
    res = grader_review.review_in(db, cfg, path)
    assert res["added"] == 10 and res["next_ungraded"] is None
    assert grader_review.review_in(db, cfg, path)["added"] == 0
    counts = st.arm_counts(db, "forward")
    assert sum(c["items"] for c in counts.values()) == 10
    assert all(c["incorrect_counted"] == 0 for c in counts.values())
    assert st.item_after_verdict(db, rows[0]["item_id"])["agent_grade"]["verdict"] == "faithful"
    bar = grader_report.forward_bar(db, cfg)
    assert bar["part1"]["margin"] == 0 and bar["part1"]["pass"] and bar["part2"]["pass"]
    assert bar["part2"]["reading"] == "interval" and bar["part2"]["count_pass"] is True
    text = grader_report.report(db, cfg)
    assert "GRADER-BAR-FORWARD" in text
    for s in world["samples"]:
        assert s["a_text"] not in text


def test_items_are_hidden_until_a_verdict(world):
    db, cfg = world["db"], world["cfg"]
    run_id = run_all(world, adapter="new-epoch-1")
    grader_review.review_out(db, cfg, "agree", world["tmp"] / "agree.csv", [run_id])
    first = st.next_ungraded(db)["item_id"]
    assert st.item_after_verdict(db, first) is None


def test_review_in_rejects_bad_rows(world):
    db, cfg = world["db"], world["cfg"]
    run_id = run_all(world, adapter="new-epoch-1")
    path = world["tmp"] / "agree.csv"
    grader_review.review_out(db, cfg, "agree", path, [run_id])
    rows = list(csv.DictReader(open(path)))
    for bad, match in (({"verdict": "maybe"}, "correct or incorrect"),
                       ({"verdict": "correct", "reasons": "minor drift"}, "reasons go with incorrect"),
                       ({"verdict": "incorrect", "reasons": "typo"}, "unknown reason")):
        rows2 = [dict(r) for r in rows]
        rows2[0].update(bad)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=grader_review.HEADER)
            w.writeheader()
            w.writerows(rows2)
        with pytest.raises(grader_review.ReviewError, match=match):
            grader_review.review_in(db, cfg, path)


def test_review_files_stay_outside_the_repository(world):
    with pytest.raises(grader_review.ReviewError, match="outside the repository"):
        grader_review.review_out(world["db"], world["cfg"], "agree", REPO / "x.csv", [])


def test_agreement_table(world):
    db, cfg = world["db"], world["cfg"]
    run_id = run_all(world, adapter="new-epoch-1")
    path = world["tmp"] / "agree.csv"
    grader_review.review_out(db, cfg, "agree", path, [run_id])
    rows = list(csv.DictReader(open(path)))
    for i, r in enumerate(rows):
        r["verdict"] = "correct" if i else "incorrect"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=grader_review.HEADER)
        w.writeheader()
        w.writerows(rows)
    grader_review.review_in(db, cfg, path)
    ag = st.agreement(db)
    assert ag["n"] == len(rows) and ag["agree"] == len(rows) - 1
    assert ag["table"]["agent_correct"] == {"correct": len(rows) - 1, "incorrect": 1}


def test_reverse_pairs_and_stage_two(world):
    db, cfg = world["db"], world["cfg"]
    forward_stage(world)
    grader.pick_forward(db, cfg)
    pool = run_all(world, adapter="new-epoch-1", sets=["reverse_pool"])
    cfg["reverse"]["heldout_count"] = 1
    rec = grader.reverse_pairs(db, cfg, pool)
    assert len(rec["heldout_ids"]) == 1 and len(rec["training_ids"]) == 2
    with pytest.raises(grader.GraderError, match="sealed"):
        grader.reverse_pairs(db, cfg, pool)
    rev = grader.new_run(db, cfg, adapter=None, sets=None, hops=0, reverse=True, cache=False)
    assert st.get(db, "runs", run_id=rev)["decode"]["columns"] == ["c"]
    while grader.step(db, cfg, rev, rows=None, logdir=world["tmp"]).get("status") != "completed":
        pass
    r = st.rows(db, "bounce", "run_id = ?", (rev,))[0]
    assert r["c"] and r["grade_ac"] == "faithful"
    db.execute("DELETE FROM reverse_pairs")
    with pytest.raises(st.StateError, match="reverse_pairs changed"):
        st.verify_sealed(db)


def test_disjoint_by_uuid(world):
    db, cfg = world["db"], world["cfg"]
    forward_stage(world)
    grader.pick_forward(db, cfg)
    pool = run_all(world, adapter="new-epoch-1", sets=["reverse_pool"])
    db.execute("UPDATE samples SET uuid = 'u0' WHERE row_id = 'r09'")  # r00 is heldout
    st.seal(db, "samples")
    cfg["reverse"]["heldout_count"] = 1
    rec = grader.reverse_pairs(db, cfg, pool)
    assert {"row_id": "r09", "reasons": ["heldout_uuid"]} in rec["left_out"]


def test_report_status(world):
    run_all(world, adapter="new-epoch-1")
    s = grader_report.status(world["db"])
    assert s["runs"][0]["status"] == "completed" and s["runs"][0]["graded"] == 9


# ------------------------------------------------------------------ server pieces
def test_bus_names():
    assert gs.norm_bus("00000000:01:00.0") == gs.norm_bus("0000:01:00.0") == "0000:01:00.0"


def test_server_command_has_one_slot_and_the_cache_flag(tmp_path):
    cfg = grader.load_config()
    off = gs.Server(cfg, Path("/b"), Path("/m"), Path("/l"), "0000:01:00.0", tmp_path / "x", False).command(5)
    on = gs.Server(cfg, Path("/b"), Path("/m"), None, "0000:01:00.0", tmp_path / "x", True).command(5)
    assert off[off.index("-np") + 1] == "1" and "--no-cache-prompt" in off and "--lora" in off
    assert "--cache-prompt" in on and "--lora" not in on
    assert off[off.index("-c") + 1] == "32768"


# ------------------------------------------------------------------ HG-SAMPLES on the real inputs
# Set on the operator's machine only: the frozen R1 experiment directory and the directory that
# holds batch-200/ and batch-200-2/.
EVIDENCE = Path(os.environ.get("WEAVER_TRAIN_GRADER_TEST_EXPERIMENT", "/nonexistent"))
BATCHES = Path(os.environ.get("WEAVER_TRAIN_GRADER_TEST_BATCHES", "/nonexistent"))


@pytest.mark.skipif(not (EVIDENCE.exists() and BATCHES.exists() and (REPO / "var/ste/kit-500").exists()),
                    reason="the pinned inputs are on the operator's machine only")
def test_samples_on_the_pinned_inputs():
    import argparse
    import tomllib
    import grader_samples
    cfg = tomllib.loads((REPO / "config" / "grader.toml").read_text())
    a = argparse.Namespace(heldout_kit=EVIDENCE / "heldout/kit.json", training_kit=EVIDENCE / "training/kit.json",
                           kit_100=REPO / "var/ste/kit-100/source.jsonl", kit_500=REPO / "var/ste/kit-500/source.jsonl",
                           batch_200=BATCHES / "batch-200/source.jsonl",
                           batch_200_2=BATCHES / "batch-200-2/source.jsonl")
    rows, rec = grader_samples.build(cfg, a)
    assert rec["counts"] == {"heldout": 100, "training_sample": 50, "reverse_pool": 399, "existing": 900,
                             "conversations": 0}
    held = {r["uuid"] for r in rows if "heldout" in r["set"]}
    assert not [r for r in rows if "reverse_pool" in r["set"] and r["uuid"] in held]


def test_server_log_checks(tmp_path):
    cfg = grader.load_config()
    log = tmp_path / "s.log"
    good = ("build_info: b8783-e21cdc11a\nllama_model_load_from_file_impl: using device CUDA0 "
            "(NVIDIA RTX A6000) (0000:01:00.0) - 48291 MiB free\n")
    log.write_text("old start: loading lora adapter from '/l' ...\n")
    base = gs.Server(cfg, Path("/b"), Path("/m"), None, "00000000:01:00.0", log, False)
    base.log_offset = log.stat().st_size
    with open(log, "a") as f:
        f.write(good)
    assert base.log_facts()["lora_line"] is None  # the earlier start's adapter line is not this start's
    with open(log, "a") as f:
        f.write("llama_adapter_lora_init_impl: loading lora adapter from '/l' ...\n")
    with pytest.raises(gs.ServerError, match="base server loaded an adapter"):
        base.log_facts()
    lora = gs.Server(cfg, Path("/b"), Path("/m"), Path("/l"), "00000000:01:00.0", log, False)
    lora.log_offset = base.log_offset
    assert lora.log_facts()["build_info"] == "b8783-e21cdc11a"
    other = gs.Server(cfg, Path("/b"), Path("/m"), None, "00000000:02:00.0", log, False)
    other.log_offset = base.log_offset
    with pytest.raises(gs.ServerError, match="card at"):
        other.log_facts()


def test_smoke_runs_never_count(world):
    db, cfg = world["db"], world["cfg"]
    smoke = grader.new_run(db, cfg, adapter="new-epoch-1", sets=["heldout"], hops=0, reverse=False, cache=False,
                           only=["r00", "r01"])
    assert len(st.rows(db, "bounce", "run_id = ?", (smoke,))) == 2
    while grader.step(db, cfg, smoke, rows=None, logdir=world["tmp"]).get("status") != "completed":
        pass
    with pytest.raises(grader.GraderError, match="no completed forward epoch runs"):
        grader.pick_forward(db, cfg)
    with pytest.raises(grader_review.ReviewError, match="smoke run"):
        grader_review.review_out(db, cfg, "agree", world["tmp"] / "a.csv", [smoke])


# ------------------------------------------------------------------ review round 1 (#56)
def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=grader_review.HEADER)
        w.writeheader()
        w.writerows(rows)


def grade_all(db, cfg, kind, path, verdict="correct", reasons=""):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["verdict"], r["reasons"] = verdict, reasons
    write_csv(path, rows)
    grader_review.review_in(db, cfg, path)


def fail_c_for(marker):
    def reply(system, user, budget):
        if system.startswith("ENGLISH") and marker in inner(user):
            return inner(user), "limit"
        return default_reply(system, user, budget)
    return reply


def test_r1_a_failed_c_does_not_crash_the_report_or_the_pairs(world):
    """Finding 1: a failed call has no check results; checks 2 to 5 count it as failed."""
    db, cfg = world["db"], world["cfg"]
    world["stub"].reply = fail_c_for("to 11.")  # r09, a reverse_pool row
    forward_stage(world)
    grader.pick_forward(db, cfg)
    pool = run_all(world, adapter="new-epoch-1", sets=["reverse_pool"])
    r09 = st.get(db, "bounce", bounce_id=f"{pool}/r09")
    assert r09["finish"]["c"]["failed"] and "placeholders" not in r09["checks"]["c"]
    assert not gc.checks_2_to_5(r09["checks"]["c"])
    grader_report.report(db, cfg)
    cfg["reverse"]["heldout_count"] = 1
    rec = grader.reverse_pairs(db, cfg, pool)
    assert {"row_id": "r09", "reasons": ["c_checks_2_to_5", "grade_skipped"]} in rec["left_out"]


def test_r1_a_pass_refuses_changed_code_or_checker_inputs(world, monkeypatch):
    """Finding 2: the run records the commit and the hashes; a pass with other inputs stops."""
    db, cfg = world["db"], world["cfg"]
    run_id = grader.new_run(db, cfg, adapter=None, sets=["heldout"], hops=0, reverse=False, cache=False)
    code = st.get(db, "runs", run_id=run_id)["decode"]["code"]
    assert set(grader.CODE_FILES) <= set(code["files"]) and "commit" in code
    assert {"ste/technical-verbs.toml", "ste/fixed-mappings.toml", "scripts/ste_check.py"} <= set(code["files"])
    real = grader.code_identity
    monkeypatch.setattr(grader, "code_identity", lambda cfg: {**real(cfg), "files": {
        **real(cfg)["files"], "ste/technical-nouns.toml": "0" * 64}})
    with pytest.raises(grader.GraderError, match="technical-nouns"):
        grader.step(db, cfg, run_id, rows=1, logdir=world["tmp"])


def stage_two_handover(w, epochs=(1, 2)):
    rows, lines = [], []
    for e in epochs:
        name = f"two-epoch-{e}"
        path = w["tmp"] / f"{name}.gguf"
        path.write_bytes(name.encode())
        rows.append({"name": name, "gguf_sha256": hashlib.sha256(name.encode()).hexdigest(), "peft_tree": "q" * 64,
                     "run_tree": "s" * 64, "epoch": e, "stage": "stage_two", "base_sha256": w["cfg"]["base"]["gguf_sha256"]})
        lines.append(f'"{name}" = "{path}"\n')
    adapters = w["tmp"] / "adapters-two.jsonl"
    adapters.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    h = w["tmp"] / "handover-two.toml"
    h.write_text(f'[files]\nadapters = "{adapters}"\n[sha256]\nadapters = "{hashlib.sha256(adapters.read_bytes()).hexdigest()}"\n'
                 "[adapter_files]\n" + "".join(lines))
    return h


def test_r1_a_later_handover_adds_stage_two_adapters(world):
    """Finding 3: the adapters table is extended per handover; nothing else changes."""
    db, cfg = world["db"], world["cfg"]
    forward_stage(world)
    pick = grader.pick_forward(db, cfg)
    before = {t: st.content_sha256(db, t) for t in ("samples", "prompts", "runs", "bounce")}
    rec = grader.add_handover(db, cfg, stage_two_handover(world))
    assert rec["added"] == ["two-epoch-1", "two-epoch-2"] and rec["adapters_before"] != rec["adapters_after"]
    assert st.verify_sealed(db)["adapters"] == rec["adapters_after"]
    assert {t: st.content_sha256(db, t) for t in before} == before
    assert st.result(db, "forward_pick") == pick
    assert grader.new_run(db, cfg, adapter="two-epoch-1", sets=["heldout"], hops=0, reverse=False, cache=False)
    with pytest.raises(grader.GraderError, match="adds no adapter"):
        grader.add_handover(db, cfg, stage_two_handover(world))


def stage_two(w) -> dict:
    db, cfg = w["db"], w["cfg"]
    runs = forward_stage(w)
    grader.pick_forward(db, cfg)
    pool = run_all(w, adapter="new-epoch-1", sets=["reverse_pool"])
    cfg["reverse"]["heldout_count"] = 1
    grader.reverse_pairs(db, cfg, pool)
    grader.add_handover(db, cfg, stage_two_handover(w))
    for name in ("two-epoch-1", "two-epoch-2"):
        runs[name] = run_all(w, adapter=name)
        rev = grader.new_run(db, cfg, adapter=name, sets=None, hops=0, reverse=True, cache=False)
        while grader.step(db, cfg, rev, rows=None, logdir=w["tmp"]).get("status") != "completed":
            pass
        runs[name + "-rev"] = rev
    for label in ("1", "2"):
        rev = grader.new_run(db, cfg, adapter=None, sets=None, hops=0, reverse=True, cache=False, label=label)
        while grader.step(db, cfg, rev, rows=None, logdir=w["tmp"]).get("status") != "completed":
            pass
        runs["base-rev-" + label] = rev
    grader.pick_stage_two(db, cfg)
    return runs


def test_r1_the_forward_bar_judges_the_stage_two_pick_too(world):
    """Finding 4: the forward bar applies to the picked stage-two epoch, read from forward_final."""
    db, cfg = world["db"], world["cfg"]
    runs = stage_two(world)
    grade_path = world["tmp"] / "fwd.csv"
    grader_review.review_out(db, cfg, "forward", grade_path, [runs["old"], runs["e1"]])
    grade_all(db, cfg, "forward", grade_path)
    final = world["tmp"] / "final.csv"
    grader_review.review_out(db, cfg, "forward_final", final, [runs["two-epoch-1"]])
    grade_all(db, cfg, "forward_final", final, "incorrect", "meaning lost")
    bar = grader_report.forward_bar(db, cfg, "stage_two")
    assert bar["judges"] == {"stage": "stage_two", "adapter": "two-epoch-1", "epoch": 1, "run": runs["two-epoch-1"]}
    assert bar["part2"]["review_kind_new"] == "forward_final" and bar["part2"]["pass"] is False
    assert bar["part2"]["count_pass"] is False and bar["part2"]["difference_ci"][0] > 0
    assert grader_report.forward_bar(db, cfg, "forward")["judges"]["adapter"] == "new-epoch-1"
    text = grader_report.report(db, cfg)
    assert "the picked stage-two epoch" in text and "the picked forward epoch" in text


def test_r1_item_ids_are_keyed_and_do_not_follow_run_order(world, monkeypatch):
    """Finding 5: IDs come from a secret outside the repository and from the row, not the run order."""
    db, cfg = world["db"], world["cfg"]
    runs = forward_stage(world)
    assert "item_seed" not in cfg["review"]
    grader_review.review_out(db, cfg, "forward", world["tmp"] / "f.csv", [runs["e1"], runs["old"]])
    secret = ("s" * 40).encode()
    for it in st.rows(db, "review_items"):
        key = st.get(db, "review_key", item_id=it["item_id"])
        assert it["item_id"] == grader_review.item_id_for(secret, "forward", key["bounce_id"])
    assert grader_review.item_id_for(b"t" * 40, "forward", "x") != grader_review.item_id_for(secret, "forward", "x")
    monkeypatch.delenv("WEAVER_TRAIN_GRADER_ITEM_SECRET")
    with pytest.raises(grader_review.ReviewError, match="ITEM_SECRET"):
        grader_review.review_out(db, cfg, "agree", world["tmp"] / "a.csv", [runs["e1"]])


def test_r1_a_batch_keeps_its_runs(world):
    """Finding 6: a second review-out with other runs is refused, not silently answered."""
    db, cfg = world["db"], world["cfg"]
    a, b = run_all(world, adapter="new-epoch-1"), run_all(world, adapter="new-epoch-2")
    grader_review.review_out(db, cfg, "agree", world["tmp"] / "a1.csv", [a])
    with pytest.raises(grader_review.ReviewError, match="cannot take others"):
        grader_review.review_out(db, cfg, "agree", world["tmp"] / "a2.csv", [b])
    again = grader_review.review_out(db, cfg, "agree", world["tmp"] / "a3.csv", [])
    assert again["items"] == len(list(csv.DictReader(open(world["tmp"] / "a1.csv"))))


def test_r1_picks_and_bars_refuse_runs_that_differ(world):
    """Finding 7: a pick or a bar never compares runs with another cache flag, flags, prompts or code."""
    db, cfg = world["db"], world["cfg"]
    run_all(world, adapter=None, label="1")
    rid = grader.new_run(db, cfg, adapter="new-epoch-1", sets=["heldout", "training_sample"], hops=0,
                         reverse=False, cache=True)
    world["stub"].reuse = 0
    while grader.step(db, cfg, rid, rows=None, logdir=world["tmp"]).get("status") != "completed":
        pass
    with pytest.raises(st.StateError, match=r"differ in \['cache', 'flags'\]"):
        grader.pick_forward(db, cfg)
    assert st.differences([st.get(db, "runs", run_id=rid)] * 2) == []


def test_r1_the_clear_check_counts_the_bos_like_the_completion(world):
    """Finding 8: /completion adds the BOS; /tokenize must count it, so a one-token reuse cannot pass."""
    world["stub"].bos, world["stub"].reuse = 1, 1
    with pytest.raises(gs.ServerError, match="GRADER-CLEAR"):
        run_all(world, adapter="new-epoch-1")
    world["stub"].reuse = 0
    run_all(world, adapter="new-epoch-2")


def test_r1_reverse_bar_and_c_counts_carry_intervals(world):
    """Finding 9: GRADER-INTERVAL on the reverse bar and the C counts."""
    db, cfg = world["db"], world["cfg"]
    stage_two(world)
    bar = grader_report.reverse_bar(db, cfg)
    assert bar["judges"]["stage"] == "stage_two"
    assert {"new_ci", "base_ci", "difference_ci"} <= set(bar["part1"])
    text = grader_report.report(db, cfg)
    assert re.search(r"C passing checks 2 to 5 \d+/\d+ \(\[", text)


def test_r1_agreement_minor_drift_is_a_setting_shown_both_ways(world):
    """Finding 10: the side of the agent's minor drift is the operator's call; both until he picks."""
    db, cfg = world["db"], world["cfg"]
    world["stub"].reply = lambda s, u, b: (("VERDICT: minor drift\nDRIFT: omission\nREASON: small.", "eos")
                                           if s.startswith("GRADE") else default_reply(s, u, b))
    run_id = run_all(world, adapter="new-epoch-1")
    path = world["tmp"] / "agree.csv"
    grader_review.review_out(db, cfg, "agree", path, [run_id])
    grade_all(db, cfg, "agree", path, "correct")
    cfg["review"]["agree_minor_drift"] = "pending"
    n = st.agreement(db)["n"]
    assert st.agreement(db, minor_drift="incorrect")["agree"] == 0
    assert st.agreement(db, minor_drift="correct")["agree"] == n
    text = grader_report.report(db, cfg)
    assert "minor drift as incorrect (pending the operator)" in text and "minor drift as correct (pending" in text
    cfg["review"]["agree_minor_drift"] = "correct"
    text = grader_report.report(db, cfg)
    assert "minor drift as correct:" in text and "as incorrect" not in text


def test_r1_pick_forward_is_refused_once_pairs_are_sealed(world):
    """Finding 11: the reverse pairs rest on the pick; the pick cannot change under them."""
    db, cfg = world["db"], world["cfg"]
    forward_stage(world)
    grader.pick_forward(db, cfg)
    pool = run_all(world, adapter="new-epoch-1", sets=["reverse_pool"])
    cfg["reverse"]["heldout_count"] = 1
    grader.reverse_pairs(db, cfg, pool)
    with pytest.raises(grader.GraderError, match="sealed"):
        grader.pick_forward(db, cfg)


def test_minor_drift_counts_as_correct_by_the_operators_ruling(world):
    """The operator's ruling of 2026-12-15: the agent's minor drift counts as Correct in the agreement."""
    db = world["db"]
    cfg = grader.load_config()
    assert cfg["review"]["agree_minor_drift"] == "correct"
    world["stub"].reply = lambda s, u, b: (("VERDICT: minor drift\nDRIFT: omission\nREASON: small.", "eos")
                                           if s.startswith("GRADE") else default_reply(s, u, b))
    run_id = run_all(world, adapter="new-epoch-1")
    path = world["tmp"] / "agree.csv"
    grader_review.review_out(db, world["cfg"], "agree", path, [run_id])
    grade_all(db, world["cfg"], "agree", path, "correct")
    text = grader_report.report(db, cfg)
    assert "minor drift as correct:" in text and "pending" not in text and "as incorrect" not in text


# ------------------------------------------------------------------ GRADER-REPLY-FAULT (t004)
BROKEN = "Perfect! \ufffd89 done."


def fault_on(marker, text=BROKEN):
    """B for the row whose A text is MARKER comes back as a server reply-parse fault."""
    def reply(system, user, budget):
        if system.startswith("STE") and inner(user) == marker:
            return text, "fault"
        return default_reply(system, user, budget)
    return reply


def first_heldout(w) -> dict:
    return next(r for r in w["samples"] if "heldout" in r["set"].split(","))


def test_reply_parse_fault_is_recovered_and_counted(world):
    """The model's malformed reply is judged as written, U+FFFD included, and counted per run and arm."""
    db, cfg = world["db"], world["cfg"]
    row = first_heldout(world)
    world["stub"].reply = fault_on(row["a_text"])
    run_id = run_all(world, adapter="new-epoch-1")
    b = st.get(db, "bounce", bounce_id=f"{run_id}/{row['row_id']}")
    assert b["b"] == BROKEN and b["finish"]["b"]["reply_parse_fault"] is True
    assert b["finish"]["b"]["failed"] is False and b["finish"]["b"]["stop_type"] == "eos"
    assert b["finish"]["b"]["prompt_n"] == b["finish"]["b"]["n_prompt"]
    assert "ste" in b["checks"]["b"]  # judged by the checks, not set aside
    run = st.get(db, "runs", run_id=run_id)
    assert grader_report.reply_parse_faults(db, run) == 1
    text = grader_report.report(db, cfg)
    assert "replies recovered from a server parse fault: 1" in text
    assert '{"new-epoch-1": 1}' in text


@pytest.mark.parametrize("change, match", [
    ({"prefix": "Something else at pos "}, "HTTP 500 from /completion"),
    ({"pos": 7}, "position 0"),
    ({"log": False}, "timing or release lines"),
    ({"truncated": 1}, "truncated"),
    ({"eval_extra": 3}, "recovered text is"),
    ({"eos": False}, "budget"),
])
def test_reply_parse_fault_stops_when_it_does_not_hold(world, change, match):
    """Anything but the known fault, or a log that does not agree with the text, stops the run."""
    world["stub"].fault.update(change)
    world["stub"].reply = fault_on(first_heldout(world)["a_text"])
    with pytest.raises(gs.ServerError, match=match):
        run_all(world, adapter="new-epoch-1")


def test_reply_parse_fault_is_recovered_only_on_the_known_build(world):
    world["stub"].build = "b9999-0000000"
    world["stub"].reply = fault_on(first_heldout(world)["a_text"])
    with pytest.raises(gs.ServerError, match="recovered only on b8783-e21cdc11a"):
        run_all(world, adapter="new-epoch-1")


def test_reply_parse_fault_without_malformed_bytes_stops(world):
    world["stub"].reply = fault_on(first_heldout(world)["a_text"], text="Perfect! done.")
    with pytest.raises(gs.ServerError, match="no malformed bytes"):
        run_all(world, adapter="new-epoch-1")


def test_an_abandoned_run_is_never_resumed_or_picked(world):
    """Run 001 of the forward stage ran under the old code: it is marked abandoned with the reason."""
    db, cfg = world["db"], world["cfg"]
    run_id = grader.new_run(db, cfg, adapter=None, sets=["heldout"], hops=0, reverse=False, cache=False)
    grader.step(db, cfg, run_id, rows=1, logdir=world["tmp"])
    rec = grader.abandon(db, run_id, "made under the old code; stopped on the t004 reply-parse fault")
    run = st.get(db, "runs", run_id=run_id)
    assert run["status"] == "abandoned" and st.result(db, f"abandoned:{run_id}") == rec
    with pytest.raises(grader.GraderError, match="abandoned"):
        grader.step(db, cfg, run_id, rows=1, logdir=world["tmp"])
    with pytest.raises(grader.GraderError, match="abandoned"):
        grader.abandon(db, run_id, "again")
    assert "- abandoned at " in grader_report.report(db, cfg)


# ------------------------------------------------------------------ GI-PART2 (docs/grader-interval-brief.md)
def test_gi_part2_no_rise_the_counts_can_show():
    """The s96 forward stage: 4 of 64 against 3 of 61 fails the raw count, but shows no rise."""
    ci = grader_report.newcombe(4, 64, 3, 61)
    assert ci[0] < 0 < ci[1]
    assert grader_report.no_rise_shown(ci) and not 4 <= 3


def test_gi_part2_a_rise_the_counts_show_fails():
    ci = grader_report.newcombe(20, 64, 3, 61)
    assert ci[0] > 0 and not grader_report.no_rise_shown(ci)
    assert not grader_report.no_rise_shown(None)


def test_gi_scope_the_reverse_bar_is_unchanged():
    src = (GRADER / "grader_report.py").read_text()
    rev = src[src.index("def reverse_bar"):]
    assert "no_rise_shown" not in rev and '"pass": share(a) <= share(b)' in rev


def test_a_server_that_is_ready_and_then_refused_is_stopped(tmp_path, monkeypatch):
    """start() runs inside __enter__. When it raised after the server was up, __exit__ never ran, and the
    refused server stayed alive and held the card."""
    import subprocess
    stand_in = tmp_path / "server.py"
    stand_in.write_text(
        "#!/usr/bin/python3\nimport http.server, sys\nport = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "class H(http.server.BaseHTTPRequestHandler):\n    def do_GET(self):\n        self.send_response(200)\n"
        "        self.end_headers()\n    def log_message(self, *a):\n        pass\n"
        "print('build_info: another build', flush=True)\n"
        "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n", encoding="utf-8")
    stand_in.chmod(0o755)
    cfg = {"server": {"context": 1, "flags": [], "cache_on_flags": [], "cache_off_flags": [], "seed": 0,
                      "ready_seconds": 30, "idle_mib": 0, "build_info": "b"}}
    started, popen = [], subprocess.Popen
    monkeypatch.setattr(gs, "gpu_for_bus", lambda bus, idle: 0)
    monkeypatch.setattr(gs.subprocess, "Popen", lambda *a, **k: started.append(popen(*a, **k)) or started[-1])
    server = gs.Server(cfg, stand_in, Path("/m"), None, "0000:01:00.0", tmp_path / "log", False)
    try:
        with pytest.raises(gs.ServerError, match="does not show the model on the card"):
            with server:
                raise AssertionError("the refused server was handed out")
        assert len(started) == 1 and started[0].poll() is not None, "the refused server is still alive"
        assert server.proc is None
    finally:
        for p in started:
            if p.poll() is None:
                p.kill()
                p.wait()


@pytest.mark.parametrize("sets", [["heldot"], ["heldout", "heldot"], ["reverse_heldout"]])
def test_a_set_that_no_row_of_the_sample_carries_is_refused_before_a_run_is_written(world, sets):
    """A misspelt set made a run with no row in it, and such a run could be stepped to "completed" with nothing
    judged. Beside a right name the misspelt one was passed over, and the run was shorter than asked."""
    db, cfg = world["db"], world["cfg"]
    with pytest.raises(grader.GraderError, match="GRADER-PASS: no row of the sample is in the set"):
        grader.new_run(db, cfg, adapter=None, sets=sets, hops=0, reverse=False, cache=False)
    assert st.rows(db, "runs") == [] and st.rows(db, "bounce") == []


def stage_two_runs(w, forward_sets: dict) -> dict:
    """The stage-two adapters with a reverse run each, and the forward runs that FORWARD_SETS names."""
    db, cfg = w["db"], w["cfg"]
    forward_stage(w)
    grader.pick_forward(db, cfg)
    pool = run_all(w, adapter="new-epoch-1", sets=["reverse_pool"])
    cfg["reverse"]["heldout_count"] = 1
    grader.reverse_pairs(db, cfg, pool)
    grader.add_handover(db, cfg, stage_two_handover(w))
    runs = {}
    for name, all_sets in forward_sets.items():
        runs[name] = [run_all(w, adapter=name, sets=sets) for sets in all_sets]
        rev = grader.new_run(db, cfg, adapter=name, sets=None, hops=0, reverse=True, cache=False)
        while grader.step(db, cfg, rev, rows=None, logdir=w["tmp"]).get("status") != "completed":
            pass
    return runs


def test_the_stage_two_pick_takes_no_forward_run_without_heldout(world):
    """The forward pick counts a forward run only when heldout is among its sets. The stage-two pick did not ask:
    a forward run on another set became the epoch's forward run, with 0 accepted held-out rows, and the epoch was
    compared with that 0."""
    db, cfg = world["db"], world["cfg"]
    stage_two_runs(world, {"two-epoch-1": [["training_sample"]], "two-epoch-2": [["heldout", "training_sample"]]})
    with pytest.raises(grader.GraderError, match="GRADER-STAGE-TWO: two-epoch-1 lacks a run"):
        grader.pick_stage_two(db, cfg)
    assert st.result(db, "stage_two_pick") is None


def test_the_stage_two_pick_passes_over_a_forward_run_on_another_set_as_the_forward_pick_does(world):
    db, cfg = world["db"], world["cfg"]
    both = [["training_sample"], ["heldout", "training_sample"]]
    runs = stage_two_runs(world, {"two-epoch-1": both, "two-epoch-2": both})
    rec = grader.pick_stage_two(db, cfg)
    assert {c["adapter"]: c["forward_run"] for c in rec["candidates"]} == {name: ids[1] for name, ids in runs.items()}
    assert all(c["forward_accepted"] > 0 for c in rec["candidates"])
