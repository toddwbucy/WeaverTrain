#!/usr/bin/env python3
"""Inkling 2 Mini at effort none with the thinking-on cap: what the short caps cost this model.

With reasoning_effort none this model still writes a thinking message before its answer, so s121's
thinking-off caps of 1024 and 1280 new tokens cut many of its answers. This pass asks the same
effort, none, with the thinking-on cap and context (32768 and 40960); all else is as inkling.py has
it. Its rows are secondary: they stand beside the short-cap rows and are in no primary comparison.
A run's name ends -none32k, and a run holds one cap.

  inkling_cap.py generate RUN-none32k --bench B --bus BUS --validated-by RUN0 [--pass N] [--stop-at UTC]
  inkling_cap.py report RUN-none32k
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "codebench"), str(REPO / "scripts" / "grader"), str(REPO / "src")]

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import inkling  # noqa: E402

SUFFIX = "-none32k"
OWN_FILE = "scripts/codebench/inkling_cap.py"


def large_cap(cfg: dict) -> dict:
    """A copy of a thinking-off config with the thinking-on cap and context. The effort stays none."""
    out = json.loads(json.dumps(cfg))
    cb.require(not out["decode"]["enable_thinking"], "INKLING-CAP: the large cap is for effort none; high has it already")
    out["decode"]["budget"] = out["decode"]["budget_thinking"]
    out["server"]["context"] = out["decode"]["context_thinking"]
    return out


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    names = [a for a in argv[1:2]]
    if len(argv) < 2 or argv[0] not in ("generate", "report") or not names[0].endswith(SUFFIX) or "--thinking" in argv:
        print(f"[inkling-cap] FAILED: usage: generate|report RUN{SUFFIX} ...; the thinking pick is not given", file=sys.stderr)
        return 1
    if argv[0] == "report":
        return inkling.main(argv)
    out = Path(cb.env("WEAVER_TRAIN_CODEBENCH_STORE")) / names[0]
    if (out / "RUN.json").exists() and json.loads((out / "RUN.json").read_text(encoding="utf-8")).get("cap") != "large":
        print(f"[inkling-cap] FAILED: {names[0]} is a run at the short cap", file=sys.stderr)
        return 1
    dory.OWN_FILES = (*dict.fromkeys((*dory.OWN_FILES, OWN_FILE)),)  # a pass records this file too
    held = cb.with_bench_budget
    cb.with_bench_budget = lambda cfg, spec: large_cap(held(cfg, spec))  # after the benchmark's own short cap

    def mark(run_dir: Path, **fields):  # every write of the run names its cap, from the first
        return update(run_dir, **fields, cap="large", cap_note="effort none at the thinking-on cap and context; secondary rows")
    update, dory.update_run = dory.update_run, mark
    inkling.CAP = "large"  # inkling.main holds every pass of a run to the run's one cap
    try:
        return inkling.main([*argv, "--thinking", "off"])
    finally:
        cb.with_bench_budget, dory.update_run, inkling.CAP = held, update, None


if __name__ == "__main__":
    sys.exit(main())
