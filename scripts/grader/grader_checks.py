"""HG-CHECKS: the five checks of GRADER-CHECK and the B-against-D comparison, without a model.

The STE checker is scripts/ste_check.py, imported unchanged (the Spec's OPEN 4). The R1 guard
(copied example, word ratio, invented markup) is carried here; tests/test_grader.py proves it
gives the same result as ste_convert.Converter.guard. The B-against-D normalization and diff
are the code GRADER-LIVE-BD reuses.
"""

from __future__ import annotations

import re
from collections import Counter

import ste_check

PLACEHOLDER = re.compile(r"\[\[C\d+\]\]")
# ste_convert.MARKUP: an HTML tag. Tags in the text are masked, so a tag in an output is invented.
MARKUP = re.compile(r"</?[A-Za-z][\w-]*(?:\s[^<>\n]*)?/?>")
# ste_experiment.glued_literals: a token that joins a placeholder to other characters
GLUED = re.compile(r"\S*\[\[C\d+\]\]\S*")
EDGE = "*_.,:;!?()\"'"
SLASHED = re.compile(r"\[\[C\d+\]\](?:/\[\[C\d+\]\])+")
# A number or a version outside placeholders, as a whole token
NUMBER = re.compile(r"(?<![\w.\[])\d+(?:\.\d+)*(?![\w\]])")
WRAPPER = re.compile(r"<<<TEXT|TEXT>>>|<<<[AC]\b|\b[AC]>>>|<\|im_start\|>|<\|im_end\|>|<\|start_of_role\|>|"
                     r"<\|end_of_role\|>|<\|end_of_text\|>|</?think>")
STE_COLUMNS = {"b", "d"}  # and every second hop after D: e2, e4, ...


def is_ste_column(column: str) -> bool:
    return column in STE_COLUMNS or (column.startswith("e") and int(column[1:]) % 2 == 0)


def guard(res: dict, out: str, masked: str, example_lines: set[str]) -> dict:
    """The R1 meaning guards (ste_convert.Converter.guard), on a checker result."""
    copied = sorted(ln for ln in example_lines if ln in out and ln not in masked)
    if copied:
        res["hard"]["copied_example"] = copied
    n_in, n_out = ste_check.count_words(masked), ste_check.count_words(out)
    ratio = n_out / max(n_in, 1)
    res["word_ratio"] = round(ratio, 2)
    if n_in >= 8 and not 0.5 <= ratio <= 2.5:
        res["hard"]["word_ratio"] = [round(ratio, 2)]
    invented = sorted(set(MARKUP.findall(out)) - set(MARKUP.findall(masked)))
    if invented:
        res["hard"]["invented_markup"] = invented
    res["ok"] = not res["hard"]
    return res


def example_lines(bundle: dict) -> set[str]:
    """The checker bundle's example lines of 20 characters or more (rewriter_score.check_outputs)."""
    return {line.strip() for message in bundle["examples"] if message["role"] == "assistant"
            for line in message["content"].splitlines() if len(line.strip()) >= 20}


def ste(out: str, a: str, lex, examples: set[str], limits=(20, 25)) -> dict:
    """Check 1: the STE checker on the column, against A (the masked input), then the guard."""
    res = ste_check.check(out, a, lex, *limits)
    return guard(res, out, a, examples)


def placeholders(out: str, a: str) -> dict:
    """Check 2: every [[Cn]] of A appears once in the column, in A's order, and no other appears."""
    want, got = PLACEHOLDER.findall(a), PLACEHOLDER.findall(out)
    return {"ok": want == got, "same_set": sorted(want) == sorted(got),
            "missing": sorted(set(want) - set(got)),
            "extra_or_repeated": sorted({p for p in got if got.count(p) > want.count(p)}),
            "order_differs": sorted(want) == sorted(got) and want != got}


def glued_literals(text: str) -> list[str]:
    out = []
    for m in GLUED.finditer(text):
        tok = m.group(0).strip(EDGE)
        if tok and not PLACEHOLDER.fullmatch(tok) and not SLASHED.fullmatch(tok):
            out.append(tok)
    return out


def numbers(text: str) -> Counter:
    """Numbers and versions outside placeholders, glued literals and list markers, with their counts."""
    found: Counter = Counter()
    for line in text.splitlines():
        body = GLUED.sub(" ", ste_check.strip_markup(line))  # glued literals are checked whole
        found.update(NUMBER.findall(body))
    return found


def data(out: str, a: str) -> dict:
    """Check 3: every glued literal and every number of A outside placeholders appears unchanged."""
    literals = [t for t in glued_literals(a) if t not in out]
    have = numbers(out)
    lost = sorted(n for n, k in numbers(a).items() if have[n] < k)
    return {"ok": not literals and not lost, "literals": literals, "numbers": lost}


def not_empty(out: str, column_input: str) -> dict:
    """Check 4: not empty, and not a copy of the column's input."""
    empty = not out.strip()
    copy = not empty and out.strip() == column_input.strip()
    return {"ok": not empty and not copy, "empty": empty, "copy": copy}


def no_wrapper(out: str) -> dict:
    """Check 5: no <<<TEXT, TEXT>>>, role or think text."""
    found = sorted(set(WRAPPER.findall(out)))
    return {"ok": not found, "found": found}


def run_checks(column: str, out: str, a: str, column_input: str, lex, examples: set[str],
               limits=(20, 25)) -> dict:
    """GRADER-CHECK on one translated column. STE (check 1) runs on STE columns only."""
    res = {"placeholders": placeholders(out, a), "data": data(out, a),
           "not_empty": not_empty(out, column_input), "no_wrapper": no_wrapper(out)}
    if is_ste_column(column):
        res["ste"] = ste(out, a, lex, examples, limits)
    res["passed"] = [k for k in ("ste", "placeholders", "data", "not_empty", "no_wrapper")
                     if k in res and res[k]["ok"]]
    res["failed"] = [k for k in ("ste", "placeholders", "data", "not_empty", "no_wrapper")
                     if k in res and not res[k]["ok"]]
    res["ok"] = not res["failed"]
    return res


def accepted(checks_b: dict | None) -> bool:
    """B is accepted when all five checks pass on B."""
    return bool(checks_b) and checks_b.get("ok") is True and "ste" in checks_b["passed"]


def checks_2_to_5(checks: dict | None) -> bool:
    """A failed call has no check results: it fails checks 2 to 5."""
    return bool(checks) and all((checks.get(k) or {}).get("ok") is True
                                for k in ("placeholders", "data", "not_empty", "no_wrapper"))


# ------------------------------------------------------------------ B against D (GRADER-GRADE)
TOKEN = re.compile(r"\[\[C\d+\]\]|[^\s\[\]]+|[\[\]]")


def normalize(text: str) -> list[str]:
    """Whitespace and case, with each placeholder kept as one token."""
    return [t if PLACEHOLDER.fullmatch(t) else t.lower() for t in TOKEN.findall(text)]


def words(tokens: list[str]) -> Counter:
    return Counter(t.strip(EDGE) for t in tokens if t.strip(EDGE))


def compare(x: str, y: str) -> dict:
    """Exact match after normalization, and the words removed (in X only) and added (in Y only)."""
    nx, ny = normalize(x), normalize(y)
    wx, wy = words(nx), words(ny)
    return {"match": nx == ny, "removed": sorted((wx - wy).elements()),
            "added": sorted((wy - wx).elements())}


def settle(ste_columns: list[str | None]) -> str | None:
    """settled when two STE columns of the row match after normalization; drifting when each hop changes."""
    cols = [c for c in ste_columns if c is not None]
    if len(cols) < 2:
        return None
    norm = [normalize(c) for c in cols]
    return "settled" if any(norm[i] == norm[i + 1] for i in range(len(norm) - 1)) else "drifting"
