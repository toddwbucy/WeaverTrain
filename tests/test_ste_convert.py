"""Masking in scripts/ste_convert.py: what the model sees and what comes back."""

import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("ste_convert", SCRIPTS / "ste_convert.py")
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)


def test_existing_placeholders_are_not_masked_again():
    text = "Call `a` then `b`, see x[0] and f(y, z)."
    masked, codes = conv.mask(text)
    assert masked == "Call [[C1]] then [[C2]], see [[C3]] and [[C4]]."
    assert codes == ["`a`", "`b`", "x[0]", "f(y, z)"]
    assert conv.unmask(masked, codes) == text


def test_round_trip_with_nested_and_bracketed_spans():
    for text in ("Use `foo` now.", "Set d[`k`] = [1, [2]] in path/to/file.py.",
                 "See {'a': [1]} and \"quoted [x]\" text."):
        masked, codes = conv.mask(text)
        assert "[[[" not in masked, masked
        assert conv.unmask(masked, codes) == text


def test_brackets_inside_string_literals_do_not_end_the_span():
    for text, want in (("Call f('hello)world') now.", "Call [[C1]] now."),
                       ("Use g('a]b', x[0]) here.", "Use [[C1]] here.")):
        masked, codes = conv.mask(text)
        assert masked == want, masked
        assert conv.unmask(masked, codes) == text


def test_apostrophes_in_words_are_not_string_delimiters():
    text = "Use (don't remove it); then check (it's ready)."
    masked, codes = conv.mask(text)
    assert masked == text and codes == []
    masked, codes = conv.mask("Call f(r'a)b', x) now.")
    assert masked == "Call [[C1]] now." and codes == ["f(r'a)b', x)"]


def test_escaped_double_quote_stays_inside_the_string():
    text = 'Call f("a\\"b)world") now.'
    masked, codes = conv.mask(text)
    assert masked == "Call [[C2]] now.", masked
    assert conv.unmask(masked, codes) == text


def test_windows_path_backslash_does_not_swallow_the_next_string():
    text = 'Use "C:\\tmp\\"; then read "file".'
    masked, codes = conv.mask(text)
    assert masked == "Use [[C1]]; then read [[C2]].", masked
    assert conv.unmask(masked, codes) == text


def test_postgres_escape_string_prefix():
    masked, codes = conv.mask("Call length(E'a)b') now.")
    assert masked == "Call [[C1]] now." and codes == ["length(E'a)b')"]


# Excerpts of kit segments s32, s38, s52 and s55 (nvidia/Nemotron-SWE-v1, CC BY 4.0),
# the cases where the 2026-11-01 repair round showed literal text reaching the checker.
S32 = """### Installed Versions\r
\r
<details>\r
commit           : f77480f9f5ed068d7e726862dff2db0411015201\r
\r
python           : 3.10.2.final.0\r
processor        : Intel64 Family 6 Model 158 Stepping 10, GenuineIntel\r
byteorder        : little\r
pandas_datareader: None\r
zstandard        : None\r
\r
</details>"""
S38 = """<details><summary>Examples on 2.0.x</summary>\r
\r
```\r
df = pd.DataFrame([[1, 2], [3, 4]])\r
```\r
\r
</details>"""
S52 = ('3. "Actual behavior: The function raises an OverflowError with the message '
       '"Python int too large to convert to C long" when it attempts to cast the negative '
       'value directly to the unsigned dtype."')
S55 = ("1.2 Technical details:\n- Error: UnicodeEncodeError: 'ascii' codec can't encode "
       "character '\\xff' in position 49: ordinal not in range(128)\n- File type: TIFF format")


def prose(text):
    masked, codes = conv.mask(text)
    assert conv.unmask(masked, codes) == text
    return conv.ste_check.PLACEHOLDER.sub(" ", masked)


def test_installed_versions_listing_and_details_tags_are_masked():
    p = prose(S32)
    assert "Stepping" not in p and "details" not in p and "processor" not in p, p
    assert "Installed Versions" in p  # the heading is prose


def test_summary_tags_are_masked_and_their_prose_stays():
    p = prose(S38)
    assert "details" not in p and "summary" not in p, p
    assert "Examples on" in p


def test_quoted_error_message_inside_a_quotation_is_masked():
    p = prose(S52)
    assert "too large to convert" not in p, p
    assert "Actual behavior" in p  # the quotation around it is prose


def test_exception_message_is_masked_to_the_end_of_the_line():
    p = prose(S55)
    assert "codec" not in p and "ordinal" not in p, p
    assert "Technical details" in p and "TIFF format" in p


def test_prose_labels_are_not_a_listing():
    text = "File: core.py\nLines: 1027-1028\nFunction: the apply method"
    p = prose(text)
    assert "Lines" in p and "Function: the apply method" in p, p


def test_masked_literals_never_reach_the_checker():
    lex = conv.ste_check.Lexicon.build(
        approved_pos={w: ["x"] for w in "the a is in of on and".split()},
        unapproved={"stepping": ["v"], "details": ["v"], "convert": ["v"], "encode": ["v"]},
        unapproved_verbs={}, technical_verbs=[], technical_nouns=[], approved_verbs=[])
    for text in (S32, S38, S52, S55):
        masked, _ = conv.mask(text)
        hard = conv.ste_check.check(masked, masked, lex)["hard"]
        flagged = {w.lower() for rule in ("verbs", "ing") for w in hard.get(rule, [])}
        assert not {"stepping", "details", "convert", "encode"} & flagged, hard


def test_kit_segments_mask_their_literals_when_the_source_is_present():
    import json
    import pytest
    src = Path(__file__).resolve().parents[1] / "var" / "ste" / "kit-r3" / "source.jsonl"
    if not src.exists():
        pytest.skip("local kit source (dataset text) not present")
    rows = {r["id"]: r["raw"] for r in map(json.loads, open(src, encoding="utf-8"))}
    banned = {"s32": ["Stepping", "<details>"], "s38": ["<details>", "<summary>"],
              "s52": ["too large to convert"], "s55": ["can't encode"]}
    for sid, words in banned.items():
        p = prose(rows[sid])
        assert not [w for w in words if w in p], (sid, p[-400:])


def test_finish_message_is_a_segment_and_apply_writes_it_back():
    import json
    row = {"messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "<issue_description>\nBug.\n</issue_description>"},
        {"role": "assistant", "content": "Done.", "tool_calls": [
            {"function": {"name": "finish", "arguments": json.dumps({"message": "I fixed it."})}}]}]}
    segs = list(conv.segments(row))
    assert ({"msg": 2, "field": "finish", "call": 0}, "I fixed it.") in segs
    conv.apply(row, {"msg": 2, "field": "finish", "call": 0}, "I repaired it.")
    assert json.loads(row["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {"message": "I repaired it."}


def test_blockquote_lines_are_masked_whole():
    # a quotation from the issue is the user's text: it stays exactly as written, even
    # with a nested quoted word inside it
    text = ('The issue says:\n\n> "there\'s an inconsistency where "pandas" is capitalized."\n'
            '> second line\n\nI will fix it.')
    masked, codes = conv.mask(text)
    assert masked == "The issue says:\n\n[[C1]]\n\nI will fix it."
    assert codes[0].startswith("> \"there's") and codes[0].endswith("> second line")
    assert conv.unmask(masked, codes) == text


def test_markup_in_a_rewrite_that_is_not_in_the_text_fails():
    from types import SimpleNamespace
    fake = SimpleNamespace(example_lines=set())
    res = {"hard": {}}
    conv.Converter.guard(fake, res, "I will find the errors that are related to tuples<h4>",
                         "Let me search for tuple-related errors:")
    assert res["hard"]["invented_markup"] == ["<h4>"] and not res["ok"]
    res = {"hard": {}}
    conv.Converter.guard(fake, res, "Use [[C1]] here.", "Use [[C1]] here.")
    assert "invented_markup" not in res["hard"]


def test_lazy_continuation_line_stays_in_the_quotation():
    # Markdown continues a quote on the next line without ">": that line is quoted text too
    text = "The issue says:\n> First line\nsecond line\n\nI will fix it."
    masked, codes = conv.mask(text)
    assert masked == "The issue says:\n[[C1]]\n\nI will fix it."
    assert codes[0] == "> First line\nsecond line"
    # a list or a heading after the quote is not a continuation
    masked, _ = conv.mask("> quoted\n- I will fix it.")
    assert masked == "[[C1]]\n- I will fix it."


def test_quotation_ends_at_a_crlf_blank_line_and_a_thematic_break():
    masked, codes = conv.mask("> quoted\r\n\r\nI will fix it.")
    assert masked == "[[C1]]\n\r\nI will fix it." and codes == ["> quoted\r"]
    assert conv.unmask(masked, codes) == "> quoted\r\n\r\nI will fix it."
    masked, codes = conv.mask("> quoted\n---\nI will fix it.")
    assert masked == "[[C1]]\n---\nI will fix it." and codes[0] == "> quoted"


def test_quotation_follows_commonmark_paragraph_rules():
    # a quoted blank line closes the quoted paragraph: the next line is prose
    masked, codes = conv.mask("> quoted\n>\nI will fix it.")
    assert masked == "[[C1]]\nI will fix it." and codes == ["> quoted\n>"]
    # "#123" is not a heading: it continues the quotation
    masked, codes = conv.mask("> See\n#123 is a failure.")
    assert masked == "[[C1]]" and codes == ["> See\n#123 is a failure."]
    # a real heading ends it
    masked, _ = conv.mask("> quoted\n# Heading")
    assert masked == "[[C1]]\n# Heading"


def test_quotation_inside_a_list_item_is_masked():
    # the quotation is masked; the list marker stays visible, so the rewrite sees the list
    for text, masked_want, code in (
            ("- > quoted line\n  > more\n\nI will fix it.", "- [[C1]]\n\nI will fix it.", "> quoted line\n  > more"),
            ("1. > quoted\n\nI will fix it.", "1. [[C1]]\n\nI will fix it.", "> quoted"),
            ("- > quoted\n\n  I will use it.", "- [[C1]]\n\n  I will use it.", "> quoted")):
        masked, codes = conv.mask(text)
        assert masked == masked_want and codes == [code], (text, masked, codes)
        assert conv.unmask(masked, codes) == text
    masked, _ = conv.mask("- I will fix it.")                    # a list item with no quote stays prose
    assert masked == "- I will fix it."


def test_no_continuation_after_a_quoted_heading_or_code_block():
    # PR #4 review: only a quoted paragraph takes lazy continuation lines
    for text in ("> # Issue\nI will investigate the failure.",
                 "> ```\n> code\n> ```\nI will investigate the failure."):
        masked, codes = conv.mask(text)
        assert masked.endswith("]]\nI will investigate the failure."), (text, masked)
        assert conv.unmask(masked, codes) == text


def conversion_record(tmp_path, monkeypatch, state, records):
    """Run a conversion of no rows in a made-up repository and give back its run record. RECORDS are the serve
    records that lie there before the run, as paths from TMP_PATH."""
    import asyncio
    import json
    from types import SimpleNamespace
    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    (repo / "config" / "datasets.toml").write_text('[datasets.ds]\nlocal_dir = "ds"\n')
    (tmp_path / "data" / "ds").mkdir(parents=True)
    (tmp_path / "data" / "ds" / "rows.jsonl").write_text("{}\n")
    prompt = tmp_path / "prompt.json"
    prompt.write_text(json.dumps({"meta": {"limit_instruction": 1, "limit_description": 1}, "examples": []}))
    for rel in records:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("{}\n")
    monkeypatch.setattr(conv, "REPO", repo)
    monkeypatch.setattr(conv.ste_check.Lexicon, "load", classmethod(lambda cls: None))
    monkeypatch.setattr(conv.mf, "load_tree", lambda path: SimpleNamespace(files=[SimpleNamespace(path="rows.jsonl")], tree_hash="t"))
    monkeypatch.setenv("WEAVER_TRAIN_DATA_STORE", str(tmp_path / "data"))
    if state is None:
        monkeypatch.delenv("WEAVER_TRAIN_STATE_DIR", raising=False)
    else:
        monkeypatch.setenv("WEAVER_TRAIN_STATE_DIR", state)
    a = SimpleNamespace(prompt=str(prompt), dataset="ds", rehash=False, sample=0, seed=0, out=str(tmp_path / "out"),
                        run_id="run", repairs=0, concurrency=4)
    assert asyncio.run(conv.main_async(a)) == 0
    return json.loads((tmp_path / "out" / "run" / "run.json").read_text())


def test_the_serve_record_is_taken_from_the_state_folder_where_serve_py_writes_it(tmp_path, monkeypatch):
    """vllm-serve/serve.py writes its record under $WEAVER_TRAIN_STATE_DIR/vllm. The conversion looked in the
    repository's var/vllm alone, so with the state folder elsewhere its run record named an older server's record
    that lay there, and not the server that it used."""
    records = ["repo/var/vllm/serve-20261101T000000Z.json", "state/vllm/serve-20261201T000000Z.json"]
    run = conversion_record(tmp_path, monkeypatch, str(tmp_path / "state"), records)
    assert run["serve_record"] == "serve-20261201T000000Z.json"


def test_the_serve_record_of_the_state_folder_is_found_when_the_repository_holds_none(tmp_path, monkeypatch):
    run = conversion_record(tmp_path, monkeypatch, str(tmp_path / "state"), ["state/vllm/serve-20261201T000000Z.json"])
    assert run["serve_record"] == "serve-20261201T000000Z.json"


def test_a_state_folder_that_is_not_a_whole_path_is_read_from_the_repository_as_serve_py_does(tmp_path, monkeypatch):
    records = ["repo/var/vllm/serve-20261101T000000Z.json", "repo/elsewhere/vllm/serve-20261201T000000Z.json"]
    run = conversion_record(tmp_path, monkeypatch, "elsewhere", records)
    assert run["serve_record"] == "serve-20261201T000000Z.json"


def test_without_a_state_folder_the_serve_record_is_the_newest_of_the_repository(tmp_path, monkeypatch):
    records = ["repo/var/vllm/serve-20261101T000000Z.json", "repo/var/vllm/serve-20261201T000000Z.json"]
    assert conversion_record(tmp_path, monkeypatch, None, records)["serve_record"] == "serve-20261201T000000Z.json"
    assert conversion_record(tmp_path / "none", monkeypatch, "", [])["serve_record"] is None
