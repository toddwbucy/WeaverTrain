"""PC-LOOKUP (docs/collapse-brief.md): the verb and noun pairs of an STE text, read as
WeaverAgent Spec 15's VB-LOOKUP reads them. A plain lookup: no model, standard library only.

1. The verbs: every word of the text that is a dictionary verb, in any of its forms, in text order.
2. Each verb's noun: the first word after that verb, and before the next verb, that is a noun.
   A word that is both a verb form and a noun, standing right after a verb, is that verb's noun;
   it then starts no pair and does not close the window. A verb with no noun before the next verb
   makes no pair.
3. Every pair is kept, in text order; the head pair is the first.

The date of this rule is 2026-12-16, the date of docs/collapse-brief.md. Spec 15 changed after
it: on 2026-12-28 it gained VB-NEGATION, by which a verb after "not", "never" or "cannot" does
nothing, and the `rest` rule of step 3 (read on WeaverAgent's main at
60dde202d761bbadd3e92b401c16bf5d9a536c9a on 2026-12-31). This file has neither. A result made
with it is a result of the rule of 2026-12-16, and not of the Spec as it is now.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORD = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")


# Irregular plurals, folded before the regular endings (the laying holds "person").
IRREGULAR = {"person": ("people",)}


class LayingError(ValueError):
    pass


def verb_forms(base: str) -> set[str]:
    """The forms of a technical verb's head word (scripts/ste_check.py's rule, kept in step)."""
    out = {base, base + "s", base + "es", base + "ed", base + "d", base + "ing"}
    if base.endswith("e"):
        out |= {base[:-1] + "ing", base + "d"}
    if base.endswith("y"):
        out |= {base[:-1] + "ies", base[:-1] + "ied"}
    if re.search(r"[^aeiou][aeiou][bdgklmnprt]$", base):
        out |= {base + base[-1] + "ed", base + base[-1] + "ing"}
    return out


def plurals(noun: str) -> set[str]:
    """Plural spellings folded to NOUN (the last word of a compound takes the ending)."""
    *head, last = noun.split()
    ends = {last + "s", last + "es"} | set(IRREGULAR.get(last, ()))
    if last.endswith("y") and len(last) > 1 and last[-2] not in "aeiou":
        ends.add(last[:-1] + "ies")
    return {" ".join(head + [e]) for e in ends}


@dataclass(frozen=True)
class Pair:
    verb: str          # the verb's key (its base form)
    tier: str          # "approved" or "technical"
    verb_text: str     # the form as written, lower case
    noun: str          # the noun word, lower case, plural folded to the singular
    kind: str | None   # the laying's noun kind, or None
    at: int            # the verb's word index

    def key(self, by: str) -> str:
        """The pair as a string: by "word" (verb noun) or by "kind" (verb kind)."""
        if by == "word":
            return f"{self.verb} {self.noun}"
        if by == "kind":
            return f"{self.verb} {self.kind or '(none)'}"
        raise ValueError(by)


@dataclass
class Vocabulary:
    """A verb tier set and the nouns. Multi-word entries are word tuples."""
    verbs: dict[tuple[str, ...], tuple[str, str]] = field(default_factory=dict)  # form -> (key, tier)
    nouns: dict[tuple[str, ...], str] = field(default_factory=dict)              # word(s) -> singular
    names: dict[str, str] = field(default_factory=dict)  # technical names, matched only as written in capitals
    kinds: dict[str, str] = field(default_factory=dict)  # singular noun -> kind
    longest: int = 1

    @classmethod
    def build(cls, *, approved_verbs: dict[str, list[str]], technical_verbs: list[str] = (),
              nouns: list[str] = (), names: list[str] = (), kinds: dict[str, list[str]] | None = None,
              technical: bool = True) -> "Vocabulary":
        v = cls()
        for key, forms in approved_verbs.items():
            for f in set(forms) | {key}:
                v.verbs[tuple(f.lower().split())] = (key.lower(), "approved")
        if technical:
            for t in technical_verbs:
                head, *rest = t.lower().split()
                for f in verb_forms(head):
                    v.verbs.setdefault(tuple([f, *rest]), (t.lower(), "technical"))
        laying = check_laying(kinds or {})
        for n in list(nouns) + list(laying):
            low = n.lower()
            v.nouns[tuple(low.split())] = low
        for n in list(v.nouns.values()):
            for p in plurals(n):
                v.nouns.setdefault(tuple(p.split()), n)
        v.kinds = laying
        for name in names:
            v.names[name] = name.lower()
        v.longest = max([len(k) for k in v.verbs] + [len(k) for k in v.nouns] + [1])
        return v

    def match(self, table: dict, words: list[str], i: int):
        for n in range(min(self.longest, len(words) - i), 0, -1):
            got = table.get(tuple(words[i:i + n]))
            if got is not None:
                return n, got
        return 0, None

    def noun_at(self, raw: list[str], low: list[str], i: int):
        if raw[i] in self.names and raw[i].isupper():
            return 1, self.names[raw[i]]
        return self.match(self.nouns, low, i)


def check_laying(kinds: dict[str, list[str]]) -> dict[str, str]:
    """VB-VOCAB's laying check: each member noun maps to exactly one kind."""
    out = {}
    for kind, members in kinds.items():
        if not members:
            raise LayingError(f"noun kind {kind} has no member nouns")
        for m in members:
            low = m.lower()
            if low in out and out[low] != kind:
                raise LayingError(f"noun {low} is in kinds {out[low]} and {kind}")
            out[low] = kind
    return out


def words(text: str) -> list[str]:
    return WORD.findall(text)


def pairs(text: str, vocab: Vocabulary) -> list[Pair]:
    """Every verb and noun pair of TEXT, in text order (VB-LOOKUP steps 1 and 2)."""
    raw = words(text)
    low = [w.lower() for w in raw]
    out: list[Pair] = []
    open_verb = None  # (key, tier, text, index, end) of the verb whose noun is sought
    i = 0
    while i < len(low):
        vn, vgot = vocab.match(vocab.verbs, low, i)
        nn, ngot = vocab.noun_at(raw, low, i)
        if open_verb is not None and nn and (not vn or i == open_verb[4]):
            # a noun in the window; a verb form counts as the noun only right after the verb
            key, tier, vtext, at, _ = open_verb
            out.append(Pair(key, tier, vtext, ngot, vocab.kinds.get(ngot), at))
            open_verb = None
            i += nn
            continue
        if vn:
            # a new verb closes the window: a verb with no noun makes no pair
            open_verb = (vgot[0], vgot[1], " ".join(low[i:i + vn]), i, i + vn)
            i += vn
            continue
        i += 1
    return out


def head(text: str, vocab: Vocabulary) -> Pair | None:
    got = pairs(text, vocab)
    return got[0] if got else None


# ------------------------------------------------------------------ loading the local files
class DictionaryError(ValueError):
    pass


def check_pin(path: Path, pin: str) -> None:
    """PC-DICTIONARY: the local approved list must hash to the grader's pin."""
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if got != pin:
        raise DictionaryError(f"PC-DICTIONARY: {Path(path).name} sha256 {got} is not the pin {pin}")


def load(*, technical: bool, laying: Path | None = None, verbs_json: Path | None = None) -> Vocabulary:
    """The dictionary of PC-DICTIONARY and the nouns of PC-NOUNS, from the repository's files."""
    if verbs_json is None:
        verbs_json = REPO / "var" / "ste" / "approved-verbs.json"
        check_pin(verbs_json, tomllib.loads((REPO / "config" / "grader.toml").read_text(encoding="utf-8"))
                  ["checks"]["approved_verbs"])
    d = json.loads(Path(verbs_json).read_text(encoding="utf-8"))
    approved = {v["key"]: v["forms"] for v in d["verbs"]}
    approved_nouns = [w for w, parts in d["approved_words"].items() if "n" in parts]
    tech_verbs = list(tomllib.loads((REPO / "ste" / "technical-verbs.toml").read_text(encoding="utf-8"))["verbs"])
    tech_nouns = tomllib.loads((REPO / "ste" / "technical-nouns.toml").read_text(encoding="utf-8"))["nouns"]
    names_toml = tomllib.loads((REPO / "ste" / "technical-names.toml").read_text(encoding="utf-8"))
    names = [w for ws in names_toml.values() for w in ws]
    kinds = tomllib.loads(Path(laying).read_text(encoding="utf-8"))["kinds"] if laying else {}
    return Vocabulary.build(approved_verbs=approved, technical_verbs=tech_verbs,
                            nouns=approved_nouns + tech_nouns, names=names, kinds=kinds, technical=technical)
