"""CB-BCB-ENV: fingerprint and check the evaluation environment BigCodeBench's programs run under.

    python scripts/codebench/bcb_env.py fingerprint     # once, after the install: read-only, then the record
    python scripts/codebench/bcb_env.py verify          # a full sha256 check against the record

The environment is installed from envs/codebench-bcb/ (pyproject plus uv.lock) with
    UV_PROJECT_ENVIRONMENT=$WEAVER_TRAIN_CODEBENCH_BCB_ENV uv sync --frozen --no-install-project
and its interpreter is uv's CPython at $WEAVER_TRAIN_CODEBENCH_BCB_PYTHON (the folder that holds bin/).

Two roots are fingerprinted, "env" and "python": every regular file by size and sha256, every
link by its target, written relative to a root ("<env>/...", "<python>/...") so the committed
record, manifests/environments/codebench-bcb.json, holds no box path. The tree hash is the sha256
of the sorted listing. The full listing is written read-only beside the environment
(<env>.listing.json); the committed record holds its sha256, the tree hash and the counts.
fingerprint makes both roots read-only first, so nothing changes after the record.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RECORD = REPO / "manifests" / "environments" / "codebench-bcb.json"
PROJECT = REPO / "envs" / "codebench-bcb"
ROOT_VARS = {"env": "WEAVER_TRAIN_CODEBENCH_BCB_ENV", "python": "WEAVER_TRAIN_CODEBENCH_BCB_PYTHON"}


class EnvError(RuntimeError):
    pass


def roots() -> dict[str, Path]:
    out = {}
    for name, var in ROOT_VARS.items():
        value = os.environ.get(var)
        if not value or not Path(value).is_dir():
            raise EnvError(f"{var} is not set to a directory (see .env.example)")
        out[name] = Path(value).resolve()
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 * 2**20):
            h.update(chunk)
    return h.hexdigest()


def relative_target(target: str, link_dir: Path, rs: dict[str, Path]) -> str:
    """A link's target, written against a root when it points into one."""
    # Resolved through every link, so an alias (uv's cpython-3.10 -> cpython-3.10.22) is recorded
    # as the build it names, and a moved alias fails verify.
    full = Path(os.path.realpath(link_dir / target))
    for name, root in rs.items():
        try:
            return f"<{name}>/{full.relative_to(root)}"
        except ValueError:
            continue
    if os.path.isabs(target):
        raise EnvError(f"a link points outside both roots: {target}")
    return target


def listing(rs: dict[str, Path]) -> list[dict]:
    rows = []
    for name, root in rs.items():
        for dirpath, dirs, files in os.walk(root, followlinks=False):
            d = Path(dirpath)
            for entry in sorted(dirs + files):
                p = d / entry
                rel = f"<{name}>/{p.relative_to(root)}"
                if p.is_symlink():
                    rows.append({"path": rel, "link": relative_target(os.readlink(p), d, rs)})
                elif p.is_file():
                    rows.append({"path": rel, "size": p.stat().st_size, "sha256": sha256_file(p)})
    return sorted(rows, key=lambda r: r["path"])


def tree_hash(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_read_only(rs: dict[str, Path]) -> None:
    for root in rs.values():
        for dirpath, dirs, files in os.walk(root, followlinks=False):
            for entry in dirs + files:
                p = Path(dirpath) / entry
                if not p.is_symlink():
                    p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            Path(dirpath).chmod(Path(dirpath).stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def listing_path(rs: dict[str, Path]) -> Path:
    return rs["env"].parent / f"{rs['env'].name}.listing.json"


def fingerprint() -> dict:
    if RECORD.exists():
        raise EnvError(f"{RECORD.name} exists; a changed environment is a new one")
    rs = roots()
    make_read_only(rs)
    rows = listing(rs)
    lp = listing_path(rs)
    if lp.exists():
        raise EnvError(f"{lp.name} exists without a record; move it aside first")
    lp.write_text(json.dumps(rows, indent=0) + "\n", encoding="utf-8")
    lp.chmod(0o444)
    rec = {"kind": "environment", "name": "codebench-bcb",
           "project": {f: sha256_file(PROJECT / f) for f in ("pyproject.toml", "uv.lock", ".python-version")},
           "files": len([r for r in rows if "sha256" in r]), "links": len([r for r in rows if "link" in r]),
           "bytes": sum(r.get("size", 0) for r in rows), "tree_hash": tree_hash(rows),
           "listing_sha256": sha256_file(lp), "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    return rec


def verify() -> dict:
    rec = json.loads(RECORD.read_text(encoding="utf-8"))
    for f, h in rec["project"].items():
        if sha256_file(PROJECT / f) != h:
            raise EnvError(f"CB-BCB-ENV: envs/codebench-bcb/{f} differs from the record")
    rs = roots()
    rows = listing(rs)
    got = tree_hash(rows)
    if got != rec["tree_hash"]:
        lp = listing_path(rs)
        if not lp.exists() or sha256_file(lp) != rec["listing_sha256"]:
            raise EnvError(f"CB-BCB-ENV: the environment differs from the record (tree {got}), and the listing "
                           "beside it is missing or changed")
        want = {r["path"]: r for r in json.loads(lp.read_text(encoding="utf-8"))}
        have = {r["path"]: r for r in rows}
        diff = sorted(p for p in set(want) | set(have) if want.get(p) != have.get(p))
        raise EnvError(f"CB-BCB-ENV: the environment differs from the record at {len(diff)} paths: {diff[:5]}")
    return {"tree_hash": got, "files": rec["files"]}


def main(argv: list[str]) -> int:
    if argv not in (["fingerprint"], ["verify"]):
        print(__doc__)
        return 2
    try:
        rec = fingerprint() if argv == ["fingerprint"] else verify()
    except EnvError as e:
        print(f"[bcb-env] FAILED: {e}", file=sys.stderr)
        return 1
    print(json.dumps({k: rec[k] for k in ("tree_hash", "files")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
