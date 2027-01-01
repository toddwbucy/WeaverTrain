"""The snapshot build (scripts/build_snapshot.py) on a small stand-in source. No download."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts",):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_snapshot as bs  # noqa: E402
from weaver_train import manifest as mf  # noqa: E402

NAME = "toy-2026-10-31"
SOURCES = {"toy": {"repo_id": "owner/toy", "revision": "r" * 40, "local_dir": "toy"}}
SPEC = {"source": "toy", "files": ["data/*.jsonl"], "date_field": "created_at", "created_at_min": "2026-01-01",
        "frozen_on": "2026-10-31", "description": "a toy", "caveats": ["none"]}


@pytest.fixture
def world(tmp_path, monkeypatch):
    repo, bench, snaps, state = (tmp_path / d for d in ("repo", "bench", "snaps", "state"))
    (repo / "manifests" / "sources").mkdir(parents=True)
    (repo / "manifests" / "snapshots").mkdir()
    (bench / "toy" / "data").mkdir(parents=True)
    snaps.mkdir()
    rows = [{"instance_id": f"t{i}", "created_at": f"2026-0{i}-01"} for i in range(1, 6)]
    rows.append({"instance_id": "old", "created_at": "2025-06-01"})
    (bench / "toy" / "data" / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    mf.build_tree(bench / "toy", "benchmark-source", "toy").save(repo / "manifests" / "sources" / "toy.json")
    monkeypatch.setattr(bs, "REPO", repo)
    monkeypatch.setenv("WEAVER_TRAIN_BENCH_STORE", str(bench))
    monkeypatch.setenv("WEAVER_TRAIN_SNAPSHOT_STORE", str(snaps))
    return lambda spec=SPEC, rehash=False: bs.build_one(NAME, spec, SOURCES, state, rehash), snaps / NAME, repo


def test_a_snapshot_is_frozen_once_and_then_skipped(world, capsys):
    build, dest, repo = world
    build()
    tasks = [json.loads(ln) for ln in (dest / "tasks.jsonl").read_text().splitlines()]
    assert [t["task_id"] for t in tasks] == ["t1", "t2", "t3", "t4", "t5"]            # the old row is left out
    pinned = mf.load_tree(repo / "manifests" / "snapshots" / f"{NAME}.json").tree_hash
    capsys.readouterr()
    build()
    assert "-> skip" in capsys.readouterr().out
    build(rehash=True)                                                                # the rebuild gives the same tree
    assert mf.load_tree(repo / "manifests" / "snapshots" / f"{NAME}.json").tree_hash == pinned


@pytest.mark.parametrize("change", [{"created_at_min": "2026-03-01"}, {"files": ["data/a.jsonl"]},
                                    {"description": "another"}, {"caveats": []}, {"frozen_on": "2026-11-01"}])
def test_a_changed_selection_under_the_same_name_is_refused_with_a_valid_stamp_too(world, change):
    """With a valid stamp the build skipped as verified, and the config's new filter was never compared."""
    build, dest, repo = world
    build()
    before = (dest / "tasks.jsonl").read_bytes(), (repo / "manifests" / "snapshots" / f"{NAME}.json").read_bytes()
    with pytest.raises(bs.SnapshotError):
        build({**SPEC, **change}, rehash=True)      # as before this change: the rebuild gives another tree
    with pytest.raises(bs.SnapshotError, match="new snapshot"):
        build({**SPEC, **change})                   # and with the stamp valid
    assert before == ((dest / "tasks.jsonl").read_bytes(), (repo / "manifests" / "snapshots" / f"{NAME}.json").read_bytes())


def test_another_revision_of_the_source_under_the_same_name_is_refused(world):
    build, dest, repo = world
    build()
    other = {"toy": {**SOURCES["toy"], "revision": "s" * 40}}
    with pytest.raises(bs.SnapshotError, match="new snapshot"):
        bs.build_one(NAME, SPEC, other, repo.parent / "state", False)
