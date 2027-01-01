"""Find benchmark tasks inside a candidate training set, by exact keys.

    python scripts/contamination.py --snapshot NAME --dataset NAME [--out DIR]

The snapshot is a frozen benchmark snapshot (config/snapshots.toml), verified against
its manifest first. The dataset is an entry in config/datasets.toml, verified against
its manifest first. Every training example is scanned once.

A task matches an example on any of these exact keys, each recorded separately:

  issue_text   the task's problem statement, whitespace-normalized, found inside a
               user message of the example (whole statement, or its first 400
               characters when longer)
  base_commit  the task's 40-hex base commit anywhere in the example, in any case
  instance_id  the task's instance id (owner__repo-N) anywhere in the example, in any case
  github_ref   github.com/<repo>/(pull|issues)/<N> for the task's PR number or any of
               its issue numbers (Multi-SWE-bench records the resolved issues)

Both snapshot schemas are read: SWE-bench style (repo "owner/name", base_commit,
problem_statement) and Multi-SWE-bench (org + repo, base.sha, resolved_issues with
their numbers and bodies; the issue bodies are the statement).

The keys are searched in the example's decoded text: every string in it, one to a line. They are
not searched in the JSON text of the example. There a line break or a tab is two letters, a
backslash and n or t, and the letter joins the key: the commit has no word boundary before it, and
the id is read one letter too long. An example can also hold JSON inside a string (a tool call's
arguments). So the text is searched a second time with each such pair of letters, left after
decoding, read as a space. The same is done for a character written as backslash, u and four hex
digits, and a slash written as backslash and slash is read as a slash.

Repo overlap (same owner/repo, case-insensitive) is counted but is not a match: it
says where a match could be, not that the task is there.

Writes <out>/<dataset>--<snapshot>.json: counts, every hit (task, example uuid, keys)
and ``drop``, the uuids of examples to exclude from training. Read-only on both trees.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from weaver_train import manifest as mf  # noqa: E402

ISSUE_PREFIX = 400
WS = re.compile(r"\s+")
# The keys are ASCII: a commit is hex digits, and an instance id and a repository are GitHub names.
# So only an ASCII letter, digit or underscore counts as a part of a word here (re.ASCII). A letter
# or digit of another script right beside a key ends it, as a space does. A language that is written
# without spaces puts a key right beside a letter, and the key is found there. A letter with an
# accent right before a commit ends it too: that can only add a hit.
# A commit and an instance id are found in any case: some tools print a hash in capitals, and GitHub
# takes an owner and a repository in any case, as the reference below does already. Both sides are
# made small before they are compared. That can only add a hit.
HEX40 = re.compile(r"\b[0-9a-fA-F]{40}\b", re.ASCII)
# Anchored at a token start: unanchored, the regex retries from every character of a
# long word run and is ~30x slower on this data (same matches).
INSTANCE = re.compile(r"(?<![\w.-])[\w.-]+__[\w.-]+-\d+", re.ASCII)
GHREF = re.compile(r"github\.com/([\w.-]+/[\w.-]+)/(?:pull|issues)/(\d+)", re.I | re.ASCII)
# A line break, tab or the like that is still written as an escape after decoding: one or more
# backslashes and the letter. It stands in JSON that an example keeps inside a string.
# A backslash and one of these letters in a path ("C:\f" and then 40 hex digits) reads the same, and
# is taken for a break as well. That can only add a hit: the example is dropped from training, and
# no key is lost. To decode only strings that parse as JSON would lose a key in a piece of JSON
# that does not parse (a cut tool output, JSON in a log line), which is the worse side for a filter.
# JSON in a string also writes a character that is not ASCII, or a control character, as backslash,
# u and four hex digits: its last digit joins the key in the same way. Read as a space too, it can
# only add a hit. A slash may be written as backslash and slash, inside a GitHub reference.
ESCAPE = re.compile(r"\\+(?:[nrtfvb]|u[0-9a-fA-F]{4})")
ESCAPED_SLASH = re.compile(r"\\+/")


def norm(text: str) -> str:
    return WS.sub(" ", text).strip()


def load_snapshot(name: str) -> tuple[list[dict], str]:
    mpath = REPO / "manifests" / "snapshots" / f"{name}.json"
    m = mf.load_tree(mpath)
    root = Path(os.environ["WEAVER_TRAIN_SNAPSHOT_STORE"]) / name
    mf.require_tree(m, root)
    tasks = [json.loads(line) for line in (root / "tasks.jsonl").read_text().splitlines() if line.strip()]
    return tasks, m.tree_hash


def normalize(t: dict) -> dict:
    """One shape for both snapshot schemas."""
    if "org" in t:  # Multi-SWE-bench
        issues = t.get("resolved_issues") or []
        return {"instance_id": t["instance_id"], "repo": f"{t['org']}/{t['repo']}",
                "number": str(t["number"]), "base_commit": (t.get("base") or {}).get("sha"),
                "statements": [i.get("body") or "" for i in issues],
                "issue_numbers": [str(i["number"]) for i in issues if i.get("number") is not None]}
    return {"instance_id": t["instance_id"], "repo": t["repo"],
            "number": t["instance_id"].rsplit("-", 1)[-1], "base_commit": t.get("base_commit"),
            "statements": [t.get("problem_statement") or ""], "issue_numbers": []}


def dataset_files(name: str) -> tuple[Path, list[str], str]:
    spec = tomllib.loads((REPO / "config" / "datasets.toml").read_text())["datasets"][name]
    m = mf.load_tree(REPO / "manifests" / "datasets" / f"{name}.json")
    root = Path(os.environ["WEAVER_TRAIN_DATA_STORE"]) / spec["local_dir"]
    mf.require_tree(m, root)
    data = [f.path for f in m.files if f.path.endswith((".jsonl", ".parquet"))]
    return root, data, m.tree_hash


def decoded_text(value) -> str:
    """Every string of a decoded example, one to a line: the keys, the values, and a number as written."""
    out: list[str] = []

    def walk(v) -> None:
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, dict):
            for k, x in v.items():
                out.append(str(k))
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif v is not None:
            out.append(str(v))

    walk(value)
    return "\n".join(out)


def examples(root: Path, files: list[str]):
    """Yield (uuid, repo or None, user texts, decoded text) per example."""
    for rel in files:
        path = root / rel
        if path.suffix == ".jsonl":
            with open(path) as f:
                for line in f:
                    yield _example(json.loads(line))
        else:
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(path)
            for i in range(pf.num_row_groups):
                for row in pf.read_row_group(i).to_pylist():
                    yield _example(row)


def _example(row: dict):
    msgs = row.get("messages") or []
    users = [m.get("content") or "" for m in msgs if m.get("role") in ("user", "human")]
    users = [u if isinstance(u, str) else json.dumps(u) for u in users]
    uuid = row.get("uuid")
    if not isinstance(uuid, str) or not uuid:
        raise ValueError("example without a uuid: a hit on it could not be dropped from training")
    return uuid, row.get("repo"), users, decoded_text(row)


def match(raw_tasks: list[dict], rows) -> dict:
    """Match tasks against an iterable of (uuid, repo, user texts, decoded text)."""
    tasks = [normalize(t) for t in raw_tasks]
    for t in tasks:  # the patterns find ASCII keys alone: a task with another key would never be found
        for key in (t["instance_id"], t["repo"], t["base_commit"], t["number"], *t["issue_numbers"]):
            if key and not key.isascii():
                raise ValueError(f"task {t['instance_id']!r} has a key that is not ASCII ({key!r}): the filter could not find it")
    by_repo = defaultdict(list)
    for t in tasks:
        for stmt in (norm(x) for x in t["statements"]):
            if stmt:
                by_repo[t["repo"].lower()].append({"task": t["instance_id"], "issue_text": stmt[:ISSUE_PREFIX]})
        by_repo.setdefault(t["repo"].lower(), [])
    # several tasks can share a base commit or an issue number: keep every one
    commits, refs = defaultdict(set), defaultdict(set)
    for t in tasks:
        if t["base_commit"]:
            commits[t["base_commit"].lower()].add(t["instance_id"])
        for num in [t["number"], *t["issue_numbers"]]:
            refs[(t["repo"].lower(), num)].add(t["instance_id"])
    ids = defaultdict(set)  # an id in small letters -> the ids of the snapshot that read so: each is a hit
    for t in tasks:
        ids[t["instance_id"].lower()].add(t["instance_id"])

    n = 0
    repo_rows = Counter()
    hits = defaultdict(lambda: defaultdict(set))  # task -> uuid -> keys
    for uuid, repo, users, raw in rows:
        n += 1
        if "\\" in raw:  # JSON kept inside a string: search its escaped breaks as spaces too
            raw = raw + "\n" + ESCAPED_SLASH.sub("/", ESCAPE.sub(" ", raw))
        repo_l = (repo or "").lower()
        if repo_l:
            repo_rows[repo_l] += 1
        # keys found anywhere in the example, by token extraction (one pass each)
        for h in {h.lower() for h in HEX40.findall(raw)} & commits.keys():
            for tid in commits[h]:
                hits[tid][uuid].add("base_commit")
        for found in {i.lower() for i in INSTANCE.findall(raw)} & ids.keys():
            for tid in ids[found]:
                hits[tid][uuid].add("instance_id")
        for r, num in set(GHREF.findall(raw)):
            for tid in refs.get((r.lower(), num), ()):
                hits[tid][uuid].add("github_ref")
        # issue text: against the example's own repo, or every repo when it has none
        cands = by_repo.get(repo_l, []) if repo_l else [c for cs in by_repo.values() for c in cs]
        if cands:
            user_norm = [norm(u) for u in users]
            for c in cands:
                if any(c["issue_text"] in u for u in user_norm):
                    hits[c["task"]][uuid].add("issue_text")

    overlap = sorted(set(repo_rows) & set(by_repo))
    hit_list = [{"task": t, "uuid": u, "keys": sorted(k)} for t, us in sorted(hits.items())
                for u, k in sorted(us.items())]
    return {
        "tasks": len(tasks), "examples": n, "examples_with_repo": sum(repo_rows.values()),
        "repo_overlap": [{"repo": r, "examples": repo_rows[r],
                          "tasks": sum(1 for t in tasks if t["repo"].lower() == r)} for r in overlap],
        "tasks_matched": len(hits),
        "examples_matched": len({h["uuid"] for h in hit_list}),
        "matches_by_key": dict(Counter(k for h in hit_list for k in h["keys"])),
        "hits": hit_list,
        "drop": sorted({h["uuid"] for h in hit_list}),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default=str(REPO / "var" / "contamination"))
    a = ap.parse_args(argv)

    tasks, snap_hash = load_snapshot(a.snapshot)
    root, files, ds_hash = dataset_files(a.dataset)
    out = match(tasks, examples(root, files))
    out = {"snapshot": {"name": a.snapshot, "tree_hash": snap_hash},
           "dataset": {"name": a.dataset, "tree_hash": ds_hash}, **out}
    dest = Path(a.out) / f"{a.dataset}--{a.snapshot}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("hits", "drop")}, indent=1))
    print(f"report: {dest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
