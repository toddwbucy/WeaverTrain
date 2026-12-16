"""The paraphrase collapse test (docs/collapse-brief.md): the lookup and the scoring, CPU only."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
COLLAPSE = REPO / "scripts" / "collapse"
for p in (COLLAPSE, REPO / "scripts" / "grader", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import lookup as lk  # noqa: E402

VERBS = {"read": ["read", "reads"], "turn": ["turn", "turns", "turned"], "set": ["set", "sets"],
         "make sure": ["make sure", "makes sure", "made sure"], "do": ["do", "does", "did"],
         "stop": ["stop", "stops", "stopped"], "find": ["find", "finds", "found"]}
NOUNS = ["turn", "set", "test", "data", "value", "pull request"]
KINDS = {"file": ["file", "document"], "test": ["test", "test suite"], "process": ["process", "job"]}


def vocab(technical=True, kinds=KINDS):
    return lk.Vocabulary.build(approved_verbs=VERBS, technical_verbs=["delete", "roll back"], nouns=NOUNS,
                               names=["SELECT"], kinds=kinds, technical=technical)


def keys(text, by="word", **kw):
    return [p.key(by) for p in lk.pairs(text, vocab(**kw))]


# ------------------------------------------------------------------ PC-LOOKUP
def test_each_verb_takes_the_first_noun_before_the_next_verb():
    assert keys("Read the file. Then stop the job.") == ["read file", "stop job"]
    assert keys("Read the file. Then stop the job.", by="kind") == ["read file", "stop process"]


def test_pairs_keep_text_order_and_the_head_is_the_first():
    v = vocab()
    got = lk.pairs("Stop the job and read the document.", v)
    assert [p.key("word") for p in got] == ["stop job", "read document"]
    assert lk.head("Stop the job and read the document.", v).key("word") == "stop job"


def test_a_verb_with_no_noun_before_the_next_verb_makes_no_pair():
    assert keys("Stop and read the file.") == ["read file"]
    assert keys("Stop.") == []


def test_a_noun_before_any_verb_is_no_pair():
    assert keys("The file. Read the test.") == ["read test"]


def test_a_verb_and_noun_word_right_after_a_verb_is_its_noun():
    # "turn" right after "set" is set's noun; it starts no pair and does not close the window
    got = lk.pairs("Set turn value.", vocab())
    assert [(p.verb, p.noun) for p in got] == [("set", "turn")]


def test_a_verb_and_noun_word_not_right_after_a_verb_is_a_verb():
    # "set" two words after "read" is a verb: it closes read's window, so read makes no pair
    assert keys("Read the set value.") == ["set value"]


def test_only_the_first_noun_in_the_window_counts():
    assert keys("Read the test data.") == ["read test"]


def test_multi_word_verbs_and_nouns_match_whole():
    assert keys("Make sure the pull request is good.") == ["make sure pull request"]
    assert keys("Find the test suite.", by="kind") == ["find test"]


def test_plurals_fold_to_the_singular_and_keep_the_kind():
    got = lk.pairs("Read the files and stop the jobs.", vocab())
    assert [(p.noun, p.kind) for p in got] == [("file", "file"), ("job", "process")]


def test_an_irregular_plural_folds_to_its_singular_and_keeps_the_kind():
    kinds = KINDS | {"operator": ["operator", "person"]}
    got = lk.pairs("Find the people.", vocab(kinds=kinds))
    assert [(p.noun, p.kind) for p in got] == [("person", "operator")]


def test_a_noun_outside_the_laying_has_no_kind():
    assert keys("Find the value.", by="kind") == ["find (none)"]


def test_verb_forms_map_to_the_key():
    got = lk.pairs("Turned the value. Did the test.", vocab())
    assert [(p.verb, p.verb_text) for p in got] == [("turn", "turned"), ("do", "did")]


def test_technical_verbs_are_a_second_tier():
    assert keys("Delete the file.") == ["delete file"]
    assert lk.pairs("Delete the file.", vocab())[0].tier == "technical"
    assert keys("Delete the file.", technical=False) == []
    assert keys("Roll back the job.") == ["roll back job"]
    assert keys("Deleted the file.") == ["delete file"]


def test_technical_names_count_only_in_capitals():
    assert keys("Do SELECT now.") == ["do select"]
    assert keys("Do select now.") == []


def test_words_are_compared_in_lower_case():
    assert keys("READ THE FILE.") == ["read file"]


def test_the_laying_refuses_a_noun_in_two_kinds():
    with pytest.raises(lk.LayingError):
        vocab(kinds={"file": ["file"], "data": ["file"]})
    with pytest.raises(lk.LayingError):
        vocab(kinds={"file": []})


def test_the_lookup_imports_only_the_standard_library():
    found = set()
    for node in ast.walk(ast.parse((COLLAPSE / "lookup.py").read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    assert found - set(sys.stdlib_module_names) - {"__future__"} == set()


def test_verb_forms_match_the_checker():
    import ste_check
    for base in ("delete", "copy", "drag", "print", "filter"):
        assert lk.verb_forms(base) == ste_check.verb_forms(base)


def test_the_local_dictionary_loads_when_present():
    path = REPO / "var" / "ste" / "approved-verbs.json"
    if not path.exists():
        pytest.skip("the local approved word list is not on this machine")
    approved = lk.load(technical=False)
    both = lk.load(technical=True)
    assert {k for k, t in approved.verbs.values()} and {t for _, t in approved.verbs.values()} == {"approved"}
    assert len({k for k, t in approved.verbs.values()}) == 208
    assert {t for _, t in both.verbs.values()} == {"approved", "technical"}
    assert [p.key("word") for p in lk.pairs("Read the configuration.", approved)] == ["read configuration"]


def test_the_dictionary_pin_refuses_a_changed_file(tmp_path):
    f = tmp_path / "approved-verbs.json"
    f.write_text('{"verbs": [], "approved_words": {}}')
    import hashlib
    lk.check_pin(f, hashlib.sha256(f.read_bytes()).hexdigest())
    with pytest.raises(lk.DictionaryError):
        lk.check_pin(f, "0" * 64)


# ------------------------------------------------------------------ PC-INTENTS and PC-SCORE
import tomllib  # noqa: E402

import collapse as cl  # noqa: E402


def test_the_intents_and_the_laying_hold_their_shape():
    laying = tomllib.loads(cl.LAYING.read_text(encoding="utf-8"))["kinds"]
    lk.check_laying(laying)
    intents = cl.load_intents()
    cl.check_intents(intents, laying)
    assert sum(len(i["phrasings"]) for i in intents) == 240
    for path in (cl.INTENTS, cl.LAYING):
        assert path.read_text(encoding="utf-8").isascii()


def test_a_short_intent_set_is_refused():
    laying = tomllib.loads(cl.LAYING.read_text(encoding="utf-8"))["kinds"]
    intents = cl.load_intents()
    with pytest.raises(cl.CollapseError):
        cl.check_intents(intents[:23], laying)
    bad = [dict(i) for i in intents]
    bad[0] = dict(bad[0], phrasings=[dict(p, verb="approved") for p in bad[0]["phrasings"]])
    with pytest.raises(cl.CollapseError):
        cl.check_intents(bad, laying)


def test_wilson_interval():
    lo, hi = cl.wilson(8, 10)
    assert round(lo, 2) == 0.49 and round(hi, 2) == 0.94
    assert cl.wilson(0, 10)[0] == 0.0 and abs(cl.wilson(10, 10)[1] - 1.0) < 1e-9


def test_modal_share_ties_and_no_pair():
    m = cl.modal(["read file"] * 6 + ["examine file"] * 2 + [None] * 2)
    assert m["modal"] == ["read file"] and m["modal_share"] == 0.6 and m["none_share"] == 0.2 and not m["tie"]
    t = cl.modal(["a b"] * 4 + ["c d"] * 4 + [None] * 2)
    assert t["tie"] and t["modal"] == ["a b", "c d"] and t["modal_share"] == 0.4
    z = cl.modal([None] * 10)
    assert z["modal"] == [] and z["modal_share"] == 0.0 and z["none_share"] == 1.0


def test_bootstrap_is_fixed_by_its_seed():
    xs = [0.1 * i for i in range(10)]
    assert cl.bootstrap(xs, b=500) == cl.bootstrap(xs, b=500)
    lo, hi = cl.bootstrap(xs, b=500)
    assert lo <= sum(xs) / len(xs) <= hi


def test_apart_finds_a_shared_8_gram_and_a_whole_equal_string(tmp_path):
    intents = [{"id": "x", "phrasings": [
        {"n": 0, "text": "Before anything else I want to peruse that document carefully today."},
        {"n": 1, "text": "Read the file."}]}]
    src = tmp_path / "train.jsonl"
    src.write_text('{"a": "so before anything else i want to peruse that document"}\n{"b": ["read the file"]}\n')
    rec = cl.apart(intents, [src])
    assert not rec["pass"] and list(rec["hits"]) == ["x/0"]
    assert rec["whole_string_equal"] == {"x/1": ["train.jsonl"]} and rec["phrasings_shorter_than_n"] == 1


def test_score_arm_reads_heads_and_counts_failed_calls_as_no_pair():
    v = lk.Vocabulary.build(approved_verbs={"read": ["read"], "examine": ["examine"]}, nouns=["log"],
                            kinds={"file": ["file"]})
    intents = [{"id": "i", "phrasings": [{"n": n} for n in range(4)]}]
    rows = [{"intent": "i", "n": 0, "reply": "Read the file.", "call": {"failed": False}, "checks": None},
            {"intent": "i", "n": 1, "reply": "Read the files.", "call": {"failed": False}, "checks": None},
            {"intent": "i", "n": 2, "reply": "Examine the log.", "call": {"failed": False}, "checks": None},
            {"intent": "i", "n": 3, "reply": "", "call": {"failed": True, "reason": "empty"}, "checks": None}]
    s = cl.score_arm(rows, intents, {"approved": v, "technical": v})
    r = s["readings"]["approved/kind"]["per_intent"]["i"]
    assert r["modal"] == ["read file"] and r["modal_k"] == 2 and r["none_k"] == 1
    assert s["readings"]["approved/word"]["per_intent"]["i"]["counts"] == {"read file": 2, "examine log": 1}
    assert s["failed"] == {"empty": 1}


def test_the_runner_imports_only_the_standard_library_and_the_grader():
    own = {p.stem for p in (REPO / "scripts" / "grader").glob("*.py")} | {"lookup", "ste_check", "__future__"}
    found = set()
    for node in ast.walk(ast.parse((COLLAPSE / "collapse.py").read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    assert found - set(sys.stdlib_module_names) - own == set()


def test_paired_contrast_resamples_the_same_intents_for_both_arms():
    base = [0.1 * i for i in range(10)]
    same = cl.paired(base, base, b=500)
    assert same["diff"] == 0 and same["ci"] == (0, 0)
    up = cl.paired(base, [x + 0.2 for x in base], b=500)
    assert abs(up["diff"] - 0.2) < 1e-9 and abs(up["ci"][0] - 0.2) < 1e-9 and abs(up["ci"][1] - 0.2) < 1e-9


def test_score_refuses_an_arm_run_on_other_intents(tmp_path):
    if not (REPO / "var" / "ste" / "approved-verbs.json").exists():
        pytest.skip("the local approved word list is not on this machine")
    (tmp_path / "base.jsonl").write_text("")
    (tmp_path / "base.meta.json").write_text('{"collapse_files": {"ste/collapse-intents.toml": "' + "0" * 64 + '"}}')
    with pytest.raises(cl.CollapseError, match="ran on intents"):
        cl.score(tmp_path)


def test_apart_requires_the_training_corpus(tmp_path):
    with pytest.raises(SystemExit):
        cl.main(["apart", "--handover", str(tmp_path / "h.toml"), "--record", str(tmp_path / "r.json")])
