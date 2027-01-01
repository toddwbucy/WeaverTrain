"""scripts/fetch_artifacts.py, the store stage: when it downloads and when it stops."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_artifacts as fa  # noqa: E402
from weaver_train import manifest as mf  # noqa: E402

SPEC = {"repo_id": "org/thing", "revision": "r1", "local_dir": "org--thing"}
CFG = {"manifests": "manifests/models", "stamp": "models", "kind": "model", "cache": None}
FILES = {"config.json": b"{}\n", "weights/a.bin": b"a" * 64, "weights/b.bin": b"b" * 64}


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A store with one complete reference tree and its committed manifest; the download is a stand-in."""
    monkeypatch.setattr(fa, "REPO", tmp_path / "repo")
    root = tmp_path / "store" / SPEC["local_dir"]
    for rel, data in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    manifest = mf.build_tree(root, "model", "thing", {"repo_id": SPEC["repo_id"], "revision": SPEC["revision"]})
    (tmp_path / "repo" / CFG["manifests"]).mkdir(parents=True)
    manifest.save(tmp_path / "repo" / CFG["manifests"] / "thing.json")
    calls = []

    def download(spec, dest):
        calls.append(str(dest))
        for rel, data in FILES.items():
            if not (dest / rel).exists():
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                (dest / rel).write_bytes(data)

    monkeypatch.setattr(fa, "download", download)
    return tmp_path, root, calls


def stage(tmp_path):
    fa.stage_store("thing", SPEC, tmp_path / "store", tmp_path / "state", False, CFG)


def test_a_complete_tree_is_checked_and_not_downloaded(store):
    tmp_path, root, calls = store
    stage(tmp_path)
    assert calls == []


def test_a_tree_with_a_file_missing_is_downloaded_and_then_checked(store):
    tmp_path, root, calls = store
    (root / "weights/b.bin").unlink()
    stage(tmp_path)
    assert calls == [str(root)] and (root / "weights/b.bin").read_bytes() == FILES["weights/b.bin"]


def test_a_complete_tree_with_a_file_of_the_wrong_size_stops_and_is_not_downloaded_over(store):
    """The file's own text: a tree that is complete but fails its manifest is never repaired."""
    tmp_path, root, calls = store
    (root / "weights/a.bin").write_bytes(b"a" * 63)
    with pytest.raises(fa.FetchError, match="weights/a.bin"):
        stage(tmp_path)
    assert calls == [] and (root / "weights/a.bin").read_bytes() == b"a" * 63


def test_a_complete_tree_with_a_changed_file_of_the_same_size_stops(store):
    tmp_path, root, calls = store
    (root / "weights/a.bin").write_bytes(b"x" * 64)
    with pytest.raises(mf.ManifestError):
        stage(tmp_path)
    assert calls == []
