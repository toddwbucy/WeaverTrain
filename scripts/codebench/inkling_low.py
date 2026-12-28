#!/usr/bin/env python3
"""Inkling 2 Mini with reasoning_effort low: the thinking-on runs at a lower effort.

At effort high a reply can spend the whole cap of 32768 new tokens inside its thinking. This pass
asks effort low (the template's level 0.2) in place of high. All else is as inkling.py has it with
thinking on: the cap, the context, the request, the split of the reply. A run's name ends -low, a
run holds one effort, and its RUN.json and every reply line name it.

  inkling_low.py generate RUN-low --bench B --bus BUS --validated-by RUN0 [--pass N] [--stop-at UTC]
  inkling_low.py report RUN-low
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "codebench"), str(REPO / "scripts" / "grader"), str(REPO / "src")]

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import inkling  # noqa: E402

EFFORT, LEVEL, SUFFIX = "low", "0.2", "-low"
OWN_FILE = "scripts/codebench/inkling_low.py"


def low_config(cfg: dict) -> dict:
    """A copy of the config whose thinking-on effort is low. Thinking off stays none."""
    out = json.loads(json.dumps(cfg))
    out["thinking"].update(on=EFFORT, level_on=LEVEL)
    return out


@contextlib.contextmanager
def low_effort():
    """inkling.py's steps at effort low: its config, and the run's record names the effort at every write."""
    load, update, files = inkling.load_config, dory.update_run, dory.OWN_FILES
    inkling.load_config = lambda *a, **k: low_config(load(*a, **k))
    dory.update_run = lambda run_dir, **fields: update(run_dir, **fields, effort=EFFORT)
    dory.OWN_FILES = (*dict.fromkeys((*files, OWN_FILE)),)  # a pass records this file too
    try:
        yield
    finally:
        inkling.load_config, dory.update_run = load, update


def is_low(out: Path) -> bool | None:
    """Whether a run is an effort-low run; None when it has not started."""
    if not (out / "RUN.json").exists():
        return None
    return json.loads((out / "RUN.json").read_text(encoding="utf-8")).get("effort") == EFFORT


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[0] not in ("generate", "report") or not argv[1].endswith(SUFFIX) or "--thinking" in argv:
        print(f"[inkling-low] FAILED: usage: generate|report RUN{SUFFIX} ...; the thinking pick is not given", file=sys.stderr)
        return 1
    if is_low(Path(cb.env("WEAVER_TRAIN_CODEBENCH_STORE")) / argv[1]) is False:
        print(f"[inkling-low] FAILED: {argv[1]} is a run at another effort", file=sys.stderr)
        return 1
    with low_effort():
        return inkling.main(argv if argv[0] == "report" else [*argv, "--thinking", "on"])


if __name__ == "__main__":
    sys.exit(main())
