#!/usr/bin/env python3
"""Do Inkling's long replies come again the same? A drawn sample of the longest, on the other card.

After a run's first pass has ended, its replies are ordered by length in tokens, longest first (a
tie keeps the pass's order). Twelve of the longest 36 are drawn with a fixed seed, and the draw is
written into the run before any repeat starts. The repeat is a later pass of the same run: the
same setup, a new server, the card that did not run the first pass. It is compared by token ids
and bytes and is never scored. A reply cut at the cap may be drawn; the record says which were.

  inkling_repeat.py draw RUN
  inkling_repeat.py generate RUN --bus BUS [--pass 2] [--stop-at UTC]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "codebench"), str(REPO / "scripts" / "grader"), str(REPO / "src")]

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import inkling  # noqa: E402
import inkling_low  # noqa: E402

SEED, LONGEST, DRAWN = 20261228, 36, 12
RECORD = "repeat-sample.json"
OWN_FILE = "scripts/codebench/inkling_repeat.py"
CUT = ("stop_limit", "think_unclosed", "too_long")


def first_pass(out: Path) -> tuple[list[dict], dict]:
    cb.require((out / "pass-1" / "pass.json").exists(), "INKLING-REPEAT: the first pass has not ended")
    rows = [json.loads(line) for line in (out / "pass-1" / "replies.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows, json.loads((out / "pass-1" / "pass.json").read_text(encoding="utf-8"))


def draw(rows: list[dict], seed: int = SEED, longest: int = LONGEST, drawn: int = DRAWN) -> dict:
    """The longest replies, and the ones drawn from them. sorted() is stable, so a tie keeps the pass's order."""
    cb.require(len(rows) >= longest >= drawn, f"INKLING-REPEAT: {len(rows)} replies, {longest} longest, {drawn} drawn")
    # A problem too long for the window gets a row with no predicted_n (reason too_long). Nothing was generated
    # for it, so it counts as 0 tokens. The rule and the record say so only for a pass that has such a row, so
    # the record of a pass without one is the record that was written before this was laid down.
    none = [r["task_id"] for r in rows if r.get("predicted_n") is None]
    ranked = sorted(rows, key=lambda r: -(r.get("predicted_n") or 0))[:longest]
    picked = random.Random(seed).sample([r["task_id"] for r in ranked], drawn)
    by = {r["task_id"]: r for r in ranked}
    return {"seed": seed, "rule": f"the {longest} longest replies of pass 1 by predicted_n, longest first, a tie in the pass's order; "
                                  f"random.Random(seed).sample(their task ids, {drawn})"
                                  + ("; a reply with no predicted_n counts as 0 tokens" if none else ""),
            "python": platform.python_version(),
            "longest": [{"task_id": r["task_id"], "tokens": r.get("predicted_n"), "reason": r.get("reason")} for r in ranked],
            "drawn": picked,
            "drawn_tokens": {t: by[t].get("predicted_n") for t in picked},
            "drawn_cut": [t for t in picked if by[t].get("reason") in CUT or by[t].get("stop_type") == "limit"],
            **({"no_count": none} if none else {})}


def record(out: Path) -> dict:
    """Draw and write the record, once. A record that is there must be the draw the first pass gives."""
    rows, meta = first_pass(out)
    rec = {**draw(rows), "run": out.name, "pass": 1, "replies_sha256": meta["replies_sha256"],
           "first_pass_buses": sorted({r["bus"] for r in rows})}
    path = out / RECORD
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        cb.require({k: old.get(k) for k in rec} == rec, "INKLING-REPEAT: the record is not this pass's draw")
        return old
    rec["drawn_at"] = cb.now()
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, indent=1))
        f.flush()
        os.fsync(f.fileno())
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["draw", "generate"])
    ap.add_argument("run")
    ap.add_argument("--bus")
    ap.add_argument("--pass", dest="pass_no", type=int, default=2)
    ap.add_argument("--stop-at")
    a = ap.parse_args(argv)
    try:
        out = cb.run_dir(a.run)
        cb.require(out.name.startswith("inkling-"), "INKLING: a run's name starts inkling-")
        if a.step == "draw":
            rec = record(out)
            print(json.dumps({k: rec[k] for k in ("seed", "drawn", "drawn_tokens", "drawn_cut", "drawn_at")}))
            return 0
        cb.require((out / RECORD).exists(), "INKLING-REPEAT: draw first; the sample is recorded before the repeat starts")
        rec = record(out)
        run = json.loads((out / "RUN.json").read_text(encoding="utf-8"))
        cb.require(a.bus and not any(cb.same_card(a.bus, b) for b in rec["first_pass_buses"]),
                   "INKLING-REPEAT: the repeat runs on the card that did not run the first pass")
        cb.require(a.pass_no >= 2, "INKLING-REPEAT: the repeat is a later pass")
        # Only the run's effort is carried into the repeat. A seeded run (inkling_seeds.py) would be
        # repeated greedy at seed 0, and a run at the large cap (inkling_cap.py) at the small cap.
        other = [k for k in ("seed", "sampling", "cap") if k in run]
        cb.require(not other, f"INKLING-REPEAT: {out.name} has its own {other} in its record; this program "
                              "repeats a greedy run at the benchmark's own cap, and no other")
    except (cb.BenchError, OSError) as e:
        print(f"[inkling-repeat] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    picked = set(rec["drawn"])

    def the_drawn(tasks: list[dict], n: int) -> list[dict]:
        todo = [t for t in tasks if t["task_id"] in picked]  # in the benchmark's order
        cb.require(len(todo) == n == len(picked), f"INKLING-REPEAT: {len(todo)} of the {len(picked)} drawn are in the list")
        return todo
    dory.OWN_FILES = (*dict.fromkeys((*dory.OWN_FILES, OWN_FILE)),)  # a pass records this file too
    held, dory.sample = dory.sample, the_drawn
    effort = inkling_low.low_effort if run.get("effort") == inkling_low.EFFORT else contextlib.nullcontext  # the run's own effort
    try:
        with effort():
            return inkling.main(["generate", a.run, "--bench", run["bench"], "--thinking", run["thinking"], "--bus", a.bus,
                                 "--pass", str(a.pass_no), "--sample", str(len(picked)),
                                 *(["--stop-at", a.stop_at] if a.stop_at else [])])
    finally:
        dory.sample = held


if __name__ == "__main__":
    sys.exit(main())
