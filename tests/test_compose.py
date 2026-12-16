"""CPU tests of the compose-in-STE runner (docs/compose-brief.md, s112). No model, no card."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
COMPOSE = REPO / "scripts" / "compose"
sys.path.insert(0, str(COMPOSE))

import compose as cp  # noqa: E402


def msgs(n_pairs=3, out_len=10):
    m = [{"role": "system", "content": "sys"},
         {"role": "user", "content": "Fix the bug in `parse()` please."}]
    for i in range(n_pairs):
        m.append({"role": "assistant", "content": f"Step {i}: I look at the file.",
                  "tool_calls": [{"function": {"name": "think", "arguments": json.dumps({"thought": f"idea {i}"})}},
                                 {"function": {"name": "execute_bash", "arguments": json.dumps({"command": "ls"})}}]})
        m.append({"role": "tool", "content": "x" * out_len})
    return m


# ------------------------------------------------------------------ CS-PROMPT
def test_the_compose_prompt_keeps_the_rules_and_drops_the_examples():
    folded = "You rewrite text.\n\n# Input and output\n\nrewrite only.\n\n# Placeholders and technical names\n\n" \
             "1. rule\n\n# Approved verbs\n\n- go\n\n# Worked examples\n\n## Example 1\n"
    p = cp.compose_prompt(folded)
    assert p.startswith(cp.HEAD) and "1. rule" in p and "- go" in p
    assert "Example 1" not in p and "rewrite only" not in p


def test_the_compose_prompt_refuses_a_folded_prompt_without_its_sections():
    with pytest.raises(cp.ComposeError):
        cp.compose_prompt("no sections here")


# ------------------------------------------------------------------ CS-ROWS
def kit(n_final=50, n_narr=60):
    k5 = [{"id": f"k{i:03d}", "kind": "final", "uuid": f"u{i}", "loc": "{'msg': 9, 'field': 'finish', 'call': 0}",
           "raw": "done"} for i in range(n_final)]
    k5 += [{"id": f"k{i:03d}", "kind": "narration", "uuid": f"n{i}", "loc": "{'msg': 4, 'field': 'content'}",
            "raw": "note"} for i in range(n_final, n_final + 5)]
    ho = [{"id": f"t{i:03d}", "kind": "narration", "uuid": f"h{i}", "loc": "{'msg': 5, 'field': 'content'}",
           "raw": "next"} for i in range(n_narr)]
    return k5, ho


def test_rows_are_all_finals_and_a_seeded_draw_of_narrations():
    k5, ho = kit()
    a, b = cp.select_rows(k5, ho), cp.select_rows(k5, ho)
    assert [r["row_id"] for r in a] == [r["row_id"] for r in b]
    assert sum(r["kind"] == "final" for r in a) == 50 and sum(r["kind"] == "narration" for r in a) == 50
    assert all(r["source"] == "heldout" for r in a if r["kind"] == "narration")
    assert a[0]["loc"] == {"msg": 9, "field": "finish", "call": 0}
    sub = [r for r in a if r["subset"]]
    assert len(sub) == 20 and sum(r["kind"] == "final" for r in sub) == 10


def test_rows_refuse_a_kit_without_50_finals():
    k5, ho = kit(n_final=49)
    with pytest.raises(cp.ComposeError):
        cp.select_rows(k5, ho)


def test_the_training_check_finds_a_shared_trajectory(tmp_path):
    k5, ho = kit()
    rows = cp.select_rows(k5, ho)
    src = tmp_path / "source.jsonl"
    src.write_text(json.dumps({"uuid": "u3"}) + "\n" + json.dumps({"uuid": "zz"}) + "\n")
    got = cp.training_check(rows, [src])
    assert not got["pass"] and got["rows_in_training"] == ["k003"] and got["trajectories"] == 2


# ------------------------------------------------------------------ CS-TURN
def test_the_window_keeps_the_newest_messages_to_the_cap():
    m = msgs(n_pairs=6, out_len=100)
    w = cp.window(m, upto=len(m), cap=600)
    assert w["kept"] and w["kept"][-1]["i"] == len(m) - 1
    assert w["dropped"] == (len(m) - 2) - len(w["kept"]) and w["dropped"] > 0
    assert w["chars"] <= 600
    full = cp.window(m, upto=len(m), cap=10**6)
    assert full["dropped"] == 0 and [k["i"] for k in full["kept"]] == list(range(2, len(m)))


def test_a_first_message_row_has_only_the_task():
    m = msgs()
    w = cp.window(m, upto=2)
    assert w["kept"] == [] and w["dropped"] == 0 and w["task"].startswith("Fix the bug")


def test_tool_output_is_cut():
    m = msgs(n_pairs=1, out_len=cp.TOOL_CUT + 50)
    w = cp.window(m, upto=len(m))
    out = w["kept"][-1]["parts"][0]
    assert out["cut"] and out["text"].endswith("(output cut)") and w["outputs_cut"] == 1


def test_tool_calls_given_as_text_are_read():
    m = msgs(n_pairs=1)
    m[2]["tool_calls"] = str(m[2]["tool_calls"])
    parts = cp.parts_of(2, m[2])
    assert [p["type"] for p in parts] == ["prose", "prose", "call"]
    assert ast.literal_eval(repr(parts[2]["text"])).startswith("[call execute_bash]")


def test_the_turn_is_the_english_task_and_messages_as_they_are():
    m = msgs(n_pairs=1)
    w = cp.window(m, upto=len(m))
    t = cp.turn_text(w, w["task"])
    assert t.startswith("# Task\n\nFix the bug in `parse()` please.")
    assert "Step 0: I look at the file." in t and "[think] idea 0" in t and "[call execute_bash]" in t


def test_the_user_message_names_the_kind():
    u = cp.user_message("T", "final")
    assert u.startswith("<<<TURN\nT\nTURN>>>\n") and u.endswith(cp.KIND_LINE["final"])


def test_mask_and_unmask_round_trip():
    text = "Run `pytest -x` on src/app.py now."
    masked, codes = cp.mask(text)
    assert "[[C1]]" in masked and cp.unmask(masked, codes) == text


# ------------------------------------------------------------------ CS-GRADE
def test_points_parse_at_most_five():
    text = "- a\n- b\n* c\nnot a point\n- d\n- e\n- f"
    assert cp.parse_points(text) == ["a", "b", "c", "d", "e"]


def test_verdicts_parse_strictly():
    assert cp.parse_verdicts("1. stated\n2. Not stated\n3. contradicted", 3) == ["stated", "not stated", "contradicted"]
    assert cp.parse_verdicts("1. stated\n3. stated", 2) is None
    assert cp.parse_verdicts("1. stated\n1. stated", 1) is None
    assert cp.parse_verdicts("yes", 1) is None


def test_the_derangement_maps_no_row_to_itself():
    ids = [f"r{i}" for i in range(50)]
    d = cp.derangement(ids)
    assert set(d) == set(ids) and set(d.values()) == set(ids)
    assert all(k != v for k, v in d.items()) and d == cp.derangement(ids)


def test_the_controls_are_the_briefs():
    assert cp.SHUFFLED_UNDER == 0.20 and cp.REFERENCE_OVER == 0.80
    brief = (REPO / "docs" / "compose-brief.md").read_text()
    assert "must be under 20%" in brief and "must be over 80%" in brief


def test_stated_share():
    assert cp.stated_share(["stated", "not stated", "contradicted", "stated"]) == 0.5
    assert cp.stated_share(None) == 0.0


def test_the_verdict_message_numbers_the_points():
    assert cp.verdict_message(["a", "b"], "M") == "KEY POINTS:\n1. a\n2. b\n\n<<<MESSAGE\nM\nMESSAGE>>>"


# ------------------------------------------------------------------ the record
def test_outputs_stay_outside_the_repository():
    with pytest.raises(cp.ComposeError):
        cp.main(["turns", "--out", str(REPO / "var" / "s112")])


def test_the_runner_imports_only_the_standard_library_and_the_repositorys_scripts():
    own = ({p.stem for p in (REPO / "scripts" / "grader").glob("*.py")} |
           {"collapse", "lookup", "ste_check", "ste_convert", "__future__"})
    found = set()
    for node in ast.walk(ast.parse((COMPOSE / "compose.py").read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    assert found - set(sys.stdlib_module_names) - own == set()


def test_a_repeated_uuid_is_resolved_by_the_rows_text(tmp_path):
    def traj(text):
        m = msgs(n_pairs=1)
        m[2]["content"] = text
        return {"uuid": "u1", "messages": m}
    f = tmp_path / "d.jsonl"
    f.write_text(json.dumps(traj("Other words.")) + "\n" + json.dumps(traj("The right note.")) + "\n")
    row = {"row_id": "k001", "uuid": "u1", "loc": {"msg": 2, "field": "content"}, "reference": "The right note."}
    got, found = cp.trajectories(f, [row])
    assert got["k001"]["messages"][2]["content"] == "The right note." and found["lines"] == {"k001": [1]}
    with pytest.raises(cp.ComposeError):
        cp.trajectories(f, [row | {"reference": "Not there."}])


# ------------------------------------------------------------------ the arms' inputs and the content grade
def fixture(tmp_path):
    w = {"task": "Fix `f()`.", "dropped": 0, "kept": [{"role": "assistant", "parts": [
        {"type": "prose", "key": "m2/content", "text": "I look at A."}]}]}
    rows = [{"row_id": f"r{i}", "kind": "final" if i < 3 else "narration", "subset": i in (0, 3), "window": w}
            for i in range(6)]
    cp.write_jsonl(tmp_path / "rows.jsonl", rows)
    (tmp_path / "arms").mkdir()
    for arm in cp.ARMS:
        cp.write_jsonl(tmp_path / "arms" / f"{arm}.jsonl",
                       [{"row_id": r["row_id"], "kind": r["kind"], "reply": f"{arm} {r['row_id']}",
                         "answer": "" if (arm == cp.ADAPTED and r["row_id"] == "r5") else f"{arm} {r['row_id']}",
                         "call": {"failed": False}, "checks": None} for r in rows])
    return rows


def test_the_turns_are_english_one_per_row(tmp_path):
    rows = fixture(tmp_path)
    rec = cp.turns(tmp_path)
    t = cp.read_jsonl(tmp_path / "turns.jsonl")
    assert rec["turns"] == len(rows) == len(t) and "cond" not in t[0]
    assert "[[C1]]" in t[0]["masked"] and "I look at A." in t[0]["masked"]
    assert t[0]["user"].endswith(cp.KIND_LINE["final"]) and t[5]["user"].endswith(cp.KIND_LINE["narration"])


def test_the_content_grade_takes_its_points_from_the_base_plain_reply(tmp_path):
    fixture(tmp_path)
    jobs = {j["job"]: j for j in cp.grade_jobs(tmp_path)}
    assert len(jobs) == 6 * 5
    for arm in cp.GRADED:
        assert jobs[f"kept/{arm}/r0"]["text"] == f"{arm} r0" and jobs[f"kept/{arm}/r0"]["points_of"] == "r0"
        for rid in ("r0", "r1", "r2"):
            j = jobs[f"shuffled/{arm}/{rid}"]
            assert j["points_of"] != rid and j["points_of"] in ("r0", "r1", "r2") and j["text"] == f"{arm} {rid}"
    assert jobs["reference/r0"]["text"] == f"{cp.PLAIN} r0" and jobs["reference/r0"]["points_of"] == "r0"
    assert jobs[f"kept/{cp.ADAPTED}/r5"]["usable"] is False and jobs[f"kept/{cp.BASE}/r5"]["usable"] is True


def test_the_plain_arm_is_the_base_model_without_the_ste_rules():
    assert cp.SERVER_ARM[cp.PLAIN] == cp.BASE and cp.PLAIN not in cp.GRADED
    assert "STE" not in cp.PLAIN_SYSTEM and "[[C3]]" in cp.PLAIN_SYSTEM
    assert cp.HEAD.split("# Input and output")[0] != cp.PLAIN_SYSTEM.split("# Input and output")[0]


# ------------------------------------------------------------------ CS-MEASURE: the score-time STE check
def test_the_ste_check_reads_the_reply_alone_and_finds_invented_placeholders():
    lex, examples, limits = cp.checker()
    turn = "# Task\n\nFix [[C1]] in [[C2]]. " + "The tool printed many words here. " * 40 + "[[C3]] [[C4]]"
    reply = "I changed [[C1]] in [[C2]]. The test passes."
    r = cp.recheck(reply, turn, lex, examples, limits)
    assert "placeholders" not in r["ste"]["hard"] and "word_ratio" not in r["ste"]["hard"]
    assert r["invented_placeholders"] == []
    assert cp.recheck("I changed [[C9]].", turn, lex, examples, limits)["invented_placeholders"] == ["[[C9]]"]
    import grader_checks as gc
    as_run = gc.ste(reply, turn, lex, examples, limits)
    assert "placeholders" in as_run["hard"]
