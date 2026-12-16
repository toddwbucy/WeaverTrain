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
