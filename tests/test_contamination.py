"""Positive and negative controls for scripts/contamination.py: a scan that reports no
hits is only evidence if the same matcher finds a planted copy of a task."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "contamination.py"
spec = importlib.util.spec_from_file_location("contamination", SCRIPT)
contamination = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contamination)

SWE_TASK = {"instance_id": "acme__widget-42", "repo": "acme/widget", "base_commit": "a" * 40,
            "problem_statement": "The widget breaks when\n the input is   empty."}
MSB_TASK = {"instance_id": "org__rr-7", "org": "org", "repo": "rr", "number": 7,
            "base": {"sha": "b" * 40}, "resolved_issues": [{"number": 5, "body": "Panics on an empty glob."}]}


def row(uuid, repo, user, extra=""):
    raw = json.dumps({"uuid": uuid, "repo": repo, "messages": [{"role": "user", "content": user}]}) + extra
    return uuid, repo, [user], raw


def test_finds_each_planted_key_and_nothing_else():
    rows = [
        row("u1", "Acme/Widget", "Please fix this: The widget breaks when the input is empty. Thanks"),
        row("u2", "other/x", "unrelated", f" checkout {'a' * 40}"),
        row("u3", None, "see https://github.com/org/rr/issues/5 for the report"),
        row("u4", "other/y", "the task acme__widget-42 again"),
        # near misses: same repo, other number, longer id, other commit, other text
        row("n1", "acme/widget", "The widget is slow.", " github.com/acme/widget/pull/420 acme__widget-421 " + "c" * 40),
    ]
    out = contamination.match([SWE_TASK, MSB_TASK], rows)
    keys = {(h["task"], h["uuid"]): h["keys"] for h in out["hits"]}
    assert keys == {("acme__widget-42", "u1"): ["issue_text"], ("acme__widget-42", "u2"): ["base_commit"],
                    ("org__rr-7", "u3"): ["github_ref"], ("acme__widget-42", "u4"): ["instance_id"]}
    assert out["drop"] == ["u1", "u2", "u3", "u4"]
    assert out["tasks_matched"] == 2 and out["examples"] == 5
    assert out["repo_overlap"] == [{"repo": "acme/widget", "examples": 2, "tasks": 1}]


def test_multi_swe_bench_issue_body_is_the_statement():
    rows = [row("u1", "org/rr", "Bug: Panics on an empty glob. Please help.")]
    out = contamination.match([MSB_TASK], rows)
    assert [(h["task"], h["keys"]) for h in out["hits"]] == [("org__rr-7", ["issue_text"])]


def test_example_without_uuid_is_refused():
    import pytest
    with pytest.raises(ValueError, match="uuid"):
        contamination._example({"repo": "r", "messages": []})


def test_shared_base_commit_hits_every_task():
    twin = {**SWE_TASK, "instance_id": "acme__widget-43"}
    rows = [row("u9", "other/repo", "unrelated", extra="see " + "a" * 40)]
    out = contamination.match([SWE_TASK, twin], rows)
    assert out["tasks_matched"] == 2
    assert {h["task"] for h in out["hits"]} == {"acme__widget-42", "acme__widget-43"}
    assert out["drop"] == ["u9"]


def read_back(tmp_path, texts: dict[str, str]):
    """The examples as examples() reads them from a JSON-lines file."""
    lines = [json.dumps({"uuid": u, "repo": "other/x", "messages": [{"role": "user", "content": "unrelated"},
                                                                    {"role": "assistant", "content": t}]})
             for u, t in texts.items()]
    (tmp_path / "a.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return contamination.examples(tmp_path, ["a.jsonl"])


def test_a_key_right_after_a_line_break_or_a_tab_is_found(tmp_path):
    """In the JSON line a line break is the two letters backslash and n, and joins the word before to the key."""
    for n, gap in enumerate((" ", "\n", "\t", "\r\n", "\x0c", "\u2192", "\u00a0", "\u2028")):  # the last three: \uXXXX in the line
        folder = tmp_path / str(n)
        folder.mkdir()
        rows = read_back(folder, {"commit": f"git checkout{gap}{'a' * 40}\nthen build", "id": f"the task is{gap}acme__widget-42"})
        out = contamination.match([SWE_TASK], rows)
        assert {h["uuid"]: h["keys"] for h in out["hits"]} == {"commit": ["base_commit"], "id": ["instance_id"]}, repr(gap)


def test_a_key_after_a_break_in_json_kept_as_a_string_is_found(tmp_path):
    """A tool call's arguments are JSON inside a string: decoded once, its line break is still two letters."""
    inner = {"commit": json.dumps({"command": f"git checkout\n{'a' * 40}"}), "id": json.dumps({"note": "see\tacme__widget-42"}),
             "twice": json.dumps({"arguments": json.dumps({"command": f"cd x\ngit checkout\n{'a' * 40}"})})}
    out = contamination.match([SWE_TASK], read_back(tmp_path, inner))
    assert {h["uuid"]: h["keys"] for h in out["hits"]} == {"commit": ["base_commit"], "id": ["instance_id"], "twice": ["base_commit"]}


def test_a_key_after_a_unicode_escape_in_json_kept_as_a_string_is_found(tmp_path):
    """JSON inside a string writes a character that is not ASCII, or a control character, as backslash, u and four
    hex digits. Decoded once, the six letters stand right before the key and the last digit joins it."""
    gaps = {"line": "\u2028", "space": "\u00a0", "arrow": "\u2192", "unit": "\x1f", "pair": "\U0001f600"}
    inner = {f"{name}-{key}": json.dumps({"text": f"see{gap}{text}"}) for name, gap in gaps.items()
             for key, text in (("commit", "a" * 40), ("id", "acme__widget-42"))}
    inner["written-commit"] = '{"command": "git checkout\\u000A' + "a" * 40 + '"}'     # a line break written as \u000A
    inner["twice-id"] = json.dumps({"arguments": json.dumps({"note": "see\u2028acme__widget-42"})})
    out = contamination.match([SWE_TASK], read_back(tmp_path, inner))
    want = {u: ["base_commit" if u.endswith("commit") else "instance_id"] for u in inner}
    assert {h["uuid"]: h["keys"] for h in out["hits"]} == want


def test_a_github_reference_with_escaped_slashes_in_json_kept_as_a_string_is_found(tmp_path):
    """JSON may write a slash as backslash and slash. Decoded once, the reference still holds the backslashes."""
    once = '{"url": "https:\\/\\/github.com\\/acme\\/widget\\/pull\\/42"}'
    inner = {"once": once, "twice": json.dumps({"arguments": once}), "issue": '{"see": "github.com\\/org\\/rr\\/issues\\/5"}'}
    out = contamination.match([SWE_TASK, MSB_TASK], read_back(tmp_path, inner))
    assert {h["uuid"]: h["keys"] for h in out["hits"]} == {u: ["github_ref"] for u in inner}


def test_a_key_after_a_backslash_that_is_no_escape_is_found(tmp_path):
    """The text as it is decoded is searched too: here the commit's first letter is the b after the backslash."""
    out = contamination.match([MSB_TASK], read_back(tmp_path, {"path": "see objects\\" + "b" * 40}))
    assert {h["uuid"]: h["keys"] for h in out["hits"]} == {"path": ["base_commit"]}


CJK = ("\u4fee\u590d\u4e86\u63d0\u4ea4", "\u4e2d\u7684\u95ee\u9898")      # Chinese letters: written without spaces


def test_a_key_right_beside_a_letter_or_digit_that_is_not_ascii_is_found(tmp_path):
    """#121: the patterns counted every letter and digit of every script as a part of a word. In a language that is
    written without spaces a key stands right beside a letter, and it was not found. The keys are ASCII."""
    commit, ref = "a" * 40, "github.com/acme/widget/pull/42"
    beside = {"cjk-commit": CJK[0] + commit + CJK[1], "cjk-id": CJK[0] + "acme__widget-42" + CJK[1],
              "accent-commit": "caf\u00e9" + commit, "cyrillic-id": "\u0437\u0430\u0434\u0430\u0447\u0430acme__widget-42",
              "wide-digit-id": "acme__widget-42\uff14", "wide-digit-commit": "\uff11" + commit + "\uff12",
              "other-digit-ref": ref + "\u0663", "cjk-ref": CJK[0] + ref + CJK[1],
              "other-case-ref": CJK[0] + "GitHub.com/Acme/Widget/Pull/42" + CJK[1]}
    out = contamination.match([SWE_TASK], read_back(tmp_path, beside))
    key_of = {"commit": "base_commit", "id": "instance_id", "ref": "github_ref"}
    assert {h["uuid"]: h["keys"] for h in out["hits"]} == {u: [key_of[u.rsplit("-", 1)[1]]] for u in beside}


def test_a_longer_ascii_id_commit_or_number_beside_such_a_letter_is_still_no_match(tmp_path):
    near = {"m1": CJK[0] + "a" * 41 + CJK[1], "m2": CJK[0] + "xacme__widget-42" + CJK[1], "m3": "acme__widget-421" + CJK[1],
            "m4": "github.com/acme/widget/pull/420" + CJK[1], "m5": CJK[0] + "commit_" + "a" * 40,
            "m6": CJK[0] + "my-acme__widget-42", "m7": CJK[0] + "a" * 40 + "b" + CJK[1], "m8": "github.com/acm\u00e9/widget/pull/42"}
    assert contamination.match([SWE_TASK], read_back(tmp_path, near))["hits"] == []


@pytest.mark.parametrize("field,value", [("instance_id", "acm\u00e9__widget-42"), ("repo", "acm\u00e9/widget"), ("base_commit", "\uff41" * 40)])
def test_a_task_whose_key_is_not_ascii_stops_the_filter(field, value):
    """The patterns find ASCII keys alone. A task with another key would never be found, and nothing would say so."""
    with pytest.raises(ValueError, match="not ASCII"):
        contamination.match([{**SWE_TASK, field: value}], [])


COMMIT = "0a1b2c3d4e5f60718293a4b5c6d7e8f901234567"


def test_a_commit_in_capital_hex_digits_is_found(tmp_path):
    """#123: git prints small letters, and some tools and logs print a hash in capitals. It is the same commit."""
    texts = {"small": f"git checkout {COMMIT}", "capital": f"git checkout {COMMIT.upper()}",
             "mixed": "git checkout " + "".join(c.upper() if n % 3 else c for n, c in enumerate(COMMIT))}
    for written in (COMMIT, COMMIT.upper()):        # the snapshot may write it either way too
        folder = tmp_path / written[:4]
        folder.mkdir()
        out = contamination.match([{**SWE_TASK, "base_commit": written}], read_back(folder, texts))
        assert {h["uuid"]: h["keys"] for h in out["hits"]} == {u: ["base_commit"] for u in texts}, written


def test_an_instance_id_in_another_case_is_found_and_named_as_the_snapshot_writes_it(tmp_path):
    """#123: GitHub takes an owner and a repository in any case, and the filter prefers a wrong hit over a lost key."""
    texts = {"capital": "the task ACME__WIDGET-42", "first": "see Acme__Widget-42 again", "small": "acme__widget-42"}
    (tmp_path / "one").mkdir()
    out = contamination.match([SWE_TASK], read_back(tmp_path / "one", texts))
    assert [(h["task"], h["uuid"], h["keys"]) for h in out["hits"]] == [("acme__widget-42", u, ["instance_id"]) for u in sorted(texts)]
    # two ids of one set that differ by case alone: both are hits, each under its own name
    (tmp_path / "two").mkdir()
    twin = {**SWE_TASK, "instance_id": "Acme__Widget-42", "base_commit": "c" * 40}
    out = contamination.match([SWE_TASK, twin], read_back(tmp_path / "two", {"u": "the task ACME__widget-42"}))
    assert sorted((h["task"], h["uuid"], h["keys"]) for h in out["hits"]) == [
        ("Acme__Widget-42", "u", ["instance_id"]), ("acme__widget-42", "u", ["instance_id"])]
    assert out["tasks_matched"] == 2 and out["drop"] == ["u"]


def test_a_longer_or_another_key_in_capitals_is_still_no_match(tmp_path):
    near = {"c1": COMMIT.upper() + "A", "c2": "F" + COMMIT.upper(), "c3": COMMIT.upper()[:-1], "c4": COMMIT.upper() + "G",
            "c5": "C" * 40, "c6": COMMIT.upper()[:-1] + "E", "i1": "XACME__WIDGET-42", "i2": "ACME__WIDGET-421",
            "i3": "ACME__WIDGET-4", "i4": "ACME__WIDGETS-42", "i5": "MY-ACME__WIDGET-42"}
    assert contamination.match([{**SWE_TASK, "base_commit": COMMIT}], read_back(tmp_path, near))["hits"] == []


def test_a_longer_id_or_commit_is_still_no_match(tmp_path):
    near = {"n1": "xacme__widget-42 and acme__widget-421", "n2": "a" * 41, "n3": "the path C:\\new\\" + "a" * 41,
            "n4": "the path C:\\new\\xacme__widget-42", "n5": json.dumps({"text": "caf\u00e9" + "a" * 41}),
            "n6": json.dumps({"text": "see\u2028xacme__widget-42"}), "n7": '{"url": "github.com\\/acme\\/widget\\/pull\\/420"}'}
    assert contamination.match([SWE_TASK], read_back(tmp_path, near))["hits"] == []


def test_a_backslash_and_an_escape_letter_in_a_path_are_taken_for_a_break(tmp_path):
    """The chosen side. "C:\\f" and the commit reads the same as a form feed that JSON in a string kept as two
    letters, so the filter takes it for one: a clean example with such a path is dropped, and no key is lost."""
    paths = {"commit": "C:\\f" + "a" * 40, "id": "C:\\tmp\\nacme__widget-42"}
    out = contamination.match([SWE_TASK], read_back(tmp_path, paths))
    assert {h["uuid"]: h["keys"] for h in out["hits"]} == {"commit": ["base_commit"], "id": ["instance_id"]}
    assert out["drop"] == ["commit", "id"]


def test_the_text_searched_holds_every_string_of_the_example():
    row_ = {"uuid": "u", "repo": "r/x", "n": 7, "messages": [{"role": "user", "content": [{"text": "one\ntwo"}]}], "meta": {"k": None}}
    text = contamination.decoded_text(row_)
    assert all(part in text.split("\n") for part in ("u", "r/x", "7", "one", "two", "user", "content", "k"))


def test_the_letter_of_an_escape_is_no_part_of_a_key(tmp_path):
    """In the JSON text, a line break before "cme__widget-42" reads as the id ncme__widget-42, and a form feed
    before 39 hex digits as a commit that begins with f. Neither key is in the example."""
    tasks = [{**SWE_TASK, "instance_id": "ncme__widget-42", "base_commit": "f" + "0" * 39}]
    out = contamination.match(tasks, read_back(tmp_path, {"id": "see\ncme__widget-42", "commit": "checkout \x0c" + "0" * 39}))
    assert out["hits"] == []
