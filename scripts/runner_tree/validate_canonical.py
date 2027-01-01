"""The sandbox acceptance pre-check: every BigCodeBench canonical solution run with a
given interpreter through WeaverTrain's scorer sandbox (read-only, no network), and
compared with a baseline validation.

Run from the WeaverTrain repository's root, with its .env loaded and its own Python:

    cd <WeaverTrain> && set -a && . ./.env && set +a
    .venv/bin/python <here>/validate_canonical.py \
        --python <tree>/bin/python3.10 --scratch <a new folder> \
        --baseline <a run's validate.jsonl> --out <rows.jsonl> [--bench bigcodebench]

It imports scripts/codebench/codebench.py as it stands and calls score_all with
canonical=True, as the scorer's own validate step does, but with the interpreter given
in place of the evaluation environment's. No scorer file is changed and no run record
is written. --out gets one row per task; the summary printed last names every task
whose status differs from the baseline's, with its output tails.

The tree of the interpreter is not written: the scorer's two probes of it and every
program import with -B. So a tree without .pyc files is still its manifest afterwards.
"""
import argparse
import json
import os
import sys
from pathlib import Path


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--python", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", default="bigcodebench")
    a = ap.parse_args(argv)
    sys.path.insert(0, "scripts/codebench")
    import codebench as cb

    cfg = cb.load_config()
    tasks, snap = cb.load_tasks(cfg, a.bench)
    spec = cb.bench_spec(cfg, a.bench)
    scratch = Path(a.scratch)
    if scratch.exists():
        raise SystemExit("--scratch exists; give a new folder")
    # The whole path, as given and not followed through links: the sandbox changes folder before
    # it starts the interpreter, and a path from this folder names nothing there.
    python = os.path.abspath(a.python)
    print("interpreter:", json.dumps(cb.program_python(python)), flush=True)
    rows = cb.score_all(cfg, spec, tasks, None, python, scratch, canonical=True)
    cb.write_jsonl(Path(a.out), rows)
    base = {r["task_id"]: r for r in cb.read_jsonl(Path(a.baseline))}
    excluded = set(spec.get("exclude", {}))
    failed = sorted(r["task_id"] for r in rows if r["status"] != "pass")
    differ = [r for r in rows if r["task_id"] not in base or base[r["task_id"]]["status"] != r["status"]]
    summary = {
        "tasks": len(rows), "statuses": cb.counts(rows),
        "baseline_tasks": len(base), "baseline_statuses": cb.counts(list(base.values())),
        "failed_is_the_excluded_set": set(failed) == excluded, "excluded": len(excluded),
        "failed_not_excluded": sorted(set(failed) - excluded), "excluded_that_pass": sorted(excluded - set(failed)),
        "differing_from_baseline": [
            {"task_id": r["task_id"], "status": r["status"],
             "baseline_status": base.get(r["task_id"], {}).get("status"),
             "returncode": r["returncode"], "seconds": r["seconds"],
             "stdout_tail": r["stdout_tail"][-1500:], "stderr_tail": r["stderr_tail"][-1500:]}
            for r in differ],
        "seconds_total": round(sum(r["seconds"] for r in rows), 1),
        "baseline_seconds_total": round(sum(r["seconds"] for r in base.values()), 1),
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
