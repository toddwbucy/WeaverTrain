"""The tools of scripts/runner_tree/ that read, build or measure a runner tree, on made-up
trees (#111). CPU only. No tree of a run is read or changed."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "scripts" / "runner_tree"
for p in (REPO / "scripts" / "codebench", TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_tree  # noqa: E402
import codebench as cb  # noqa: E402
import elf_facts  # noqa: E402
import measure_imports  # noqa: E402
import sandbox as sb  # noqa: E402
import validate_canonical  # noqa: E402
import verify_tree  # noqa: E402

not_root = pytest.mark.skipif(os.geteuid() == 0, reason="root lists every folder, so a folder that cannot be listed cannot be made here")


def can_be_root_in_a_namespace() -> bool:
    try:
        return subprocess.run(["unshare", "-r", "true"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def manifest(path: Path, rows: list[tuple[str, str, str, str]]) -> None:
    """A manifest as verify_tree.py reads it: three lines of head, then kind, value, mode and path."""
    path.write_text("made-up\n-\n-\n" + "".join("\t".join(row) + "\n" for row in rows), encoding="ascii")


def elf(needed=(), soname=None, runpath=None, rpath=None) -> bytes:
    """A 64-bit little-endian x86_64 ELF file that holds a dynamic section and its strings, and no code."""
    strings, entries = bytearray(b"\0"), []

    def add(tag: int, text: str) -> None:
        entries.append((tag, len(strings) if text else 0))
        if text:
            strings.extend(text.encode("ascii") + b"\0")

    for name in needed:
        add(1, name)
    for tag, text in ((14, soname), (29, runpath), (15, rpath)):
        if text is not None:
            add(tag, text)
    dynamic = b"".join(struct.pack("<qQ", tag, at) for tag, at in entries) + struct.pack("<qQ", 0, 0)
    strings_at, dynamic_at = 64, 64 + len(strings)
    sections_at = dynamic_at + len(dynamic)

    def section(kind: int, at: int, size: int, link: int) -> bytes:
        return struct.pack("<IIQQQQIIQQ", 0, kind, 0, 0, at, size, link, 0, 1, 0)

    head = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9) + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, sections_at, 0, 64, 0, 0, 64, 3, 0)
    return head + bytes(strings) + dynamic + section(0, 0, 0, 0) + section(3, strings_at, len(strings), 0) + section(6, dynamic_at, len(dynamic), 1)


ELF_32_BIT = b"\x7fELF" + bytes([1, 1, 1]) + bytes(9) + struct.pack("<HH", 3, 3) + bytes(32)


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def elf_summary(tree: Path, capsys) -> dict:
    capsys.readouterr()
    assert elf_facts.main([str(tree)]) == 0
    return json.loads(capsys.readouterr().out)


def made_up_interpreter(root: Path) -> Path:
    """A folder that a Python takes for its own: bin/python3.10 is a link to this test's interpreter,
    and pyvenv.cfg names that one's home. Answers its site-packages. Nothing in it is compiled."""
    real = Path(os.path.realpath(sys.executable))
    site = root / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "site-packages"
    site.mkdir(parents=True)
    (root / "bin").mkdir()
    (root / "bin" / "python3.10").symlink_to(real)
    (root / "pyvenv.cfg").write_text(f"home = {real.parent}\n", encoding="utf-8")
    for here, _, _ in os.walk(root):
        os.chmod(here, 0o755)
    return site


def compiled(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.name == "__pycache__" or p.suffix == ".pyc")


# ------------------------------------------------------------------ verify_tree.py
@not_root
def test_a_tree_with_a_folder_that_cannot_be_listed_is_not_called_equal(tmp_path):
    """#111, 1: a file added inside a folder that cannot be listed was not seen, and the tree was "equal"."""
    tree = tmp_path / "tree"
    put(tree / "open.txt", b"x").chmod(0o644)
    put(tree / "shut" / "added.txt", b"added after the manifest was written")
    manifest(tmp_path / "m", [("file", hashlib.sha256(b"x").hexdigest(), "0644", "open.txt"), ("dir", "-", "0311", "shut")])
    os.chmod(tree / "shut", 0o311)
    try:
        with pytest.raises(SystemExit) as stop:
            verify_tree.main([str(tree), str(tmp_path / "m")])
    finally:
        os.chmod(tree / "shut", 0o755)
    assert stop.value.code not in (0, None) and "shut" in str(stop.value.code)


def test_a_tree_that_is_not_there_is_not_called_equal(tmp_path):
    """#111, 1: a path that does not exist, with a manifest of no rows, was "equal"."""
    manifest(tmp_path / "m", [])
    with pytest.raises(SystemExit) as stop:
        verify_tree.main([str(tmp_path / "no-such-tree"), str(tmp_path / "m")])
    assert stop.value.code not in (0, None) and "no-such-tree" in str(stop.value.code)


def test_a_tree_that_is_its_manifest_is_equal_and_a_changed_one_is_not(tmp_path, capsys):
    """What the mend must keep: the answer for a tree that can be read."""
    tree = tmp_path / "tree"
    put(tree / "lib" / "a.txt", b"a").chmod(0o644)
    (tree / "lib").chmod(0o755)
    (tree / "lib" / "link").symlink_to("a.txt")
    rows = [("dir", "-", "0755", "lib"), ("file", hashlib.sha256(b"a").hexdigest(), "0644", "lib/a.txt"), ("link", "a.txt", "-", "lib/link")]
    manifest(tmp_path / "m", rows)
    assert verify_tree.main([str(tree), str(tmp_path / "m")]) == 0
    put(tree / "lib" / "b.txt", b"b")
    assert verify_tree.main([str(tree), str(tmp_path / "m")]) == 1
    assert "added\tlib/b.txt" in capsys.readouterr().out


# ------------------------------------------------------------------ survey.py
def survey(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(TOOLS / "survey.py"), str(root)], capture_output=True, text=True, timeout=120)


def test_the_survey_of_a_root_that_is_not_there_is_no_survey_of_an_empty_tree(tmp_path):
    """#111, 8: a root that does not exist gave counts of zero and exit 0."""
    (tmp_path / "empty").mkdir()
    assert survey(tmp_path / "empty").returncode == 0
    done = survey(tmp_path / "no-such-root")
    assert done.returncode != 0 and "no-such-root" in done.stderr and "kinds" not in done.stdout


@not_root
def test_the_survey_stops_at_a_folder_that_it_cannot_list(tmp_path):
    """#111, 8: a folder that cannot be listed was passed over, and its content was not counted."""
    put(tmp_path / "root" / "shut" / "inside.py", b"")
    os.chmod(tmp_path / "root" / "shut", 0o311)
    try:
        done = survey(tmp_path / "root")
    finally:
        os.chmod(tmp_path / "root" / "shut", 0o755)
    assert done.returncode != 0 and "shut" in done.stderr and "kinds" not in done.stdout


# ------------------------------------------------------------------ elf_facts.py
def test_a_file_that_holds_the_elf_magic_and_nothing_more_does_not_stop_the_inventory(tmp_path, capsys):
    """#111, 4: four bytes of magic raised IndexError, and one such file stopped the whole inventory."""
    tree = tmp_path / "tree"
    put(tree / "four", b"\x7fELF")
    put(tree / "five", b"\x7fELF\x02")
    put(tree / "whole.so", elf(soname="whole.so"))
    assert elf_facts.read_elf(str(tree / "four")) == {"class": None, "data": None, "needed": [], "soname": None, "runpath": None,
                                                      "rpath": None, "versions": {}, "machine": None, "type": None}
    assert elf_facts.read_elf(str(tree / "five"))["class"] == 2
    found = elf_summary(tree, capsys)
    assert found["elf_files"] == 3
    assert found["kinds"] == {"class None machine None type None": 1, "class 2 machine None type None": 1, "class 2 machine 62 type 3": 1}


def test_an_empty_runpath_is_a_runpath_and_the_rpath_is_not_searched(tmp_path, capsys):
    """#111, 5: the loader takes DT_RPATH only when DT_RUNPATH is absent. An empty one is not absent."""
    tree = tmp_path / "tree"
    put(tree / "lib" / "libz.so", elf(soname="libz.so"))
    put(tree / "bin" / "with-rpath", elf(needed=["libz.so"], rpath="$ORIGIN/../lib"))
    put(tree / "bin" / "with-both", elf(needed=["libz.so"], runpath="", rpath="$ORIGIN/../lib"))
    assert elf_facts.read_elf(str(tree / "bin" / "with-both"))["runpath"] == ""
    assert elf_summary(tree, capsys)["needed_in_tree_but_not_on_own_search_path"] == [["bin/with-both", "libz.so"]]


def test_a_name_that_stands_as_a_link_to_a_library_is_provided_and_one_that_names_nothing_is_not(tmp_path, capsys):
    """#111, 6: a needed name that stands only as a link to a library was "not in tree", while the
    index of where a name stands counted every link, also one that names nothing."""
    tree = tmp_path / "tree"
    put(tree / "lib" / "libreal.so.1.2", elf())
    (tree / "lib" / "libreal.so.1").symlink_to("libreal.so.1.2")
    (tree / "lib" / "libgone.so").symlink_to("nothing-here")
    put(tree / "lib" / "notes.txt", b"no library")
    (tree / "lib" / "libtext.so").symlink_to("notes.txt")
    put(tree / "bin" / "app", elf(needed=["libreal.so.1", "libgone.so", "libtext.so"]))
    found = elf_summary(tree, capsys)
    assert found["needed_provided_in_tree"] == {"libreal.so.1": 1}
    assert found["needed_not_in_tree"] == {"libgone.so": 1, "libtext.so": 1}
    assert found["needed_in_tree_but_not_on_own_search_path"] == [["bin/app", "libreal.so.1"]]


# ------------------------------------------------------------------ build_tree.py
def test_a_link_to_a_file_that_the_format_removes_goes_with_it(tmp_path):
    """#111, 7: a link was judged before a later step of the same walk removed its target, so it
    stayed, named nothing, and went into the manifest."""
    tree = tmp_path / "tree"
    put(tree / "lib" / "a.so", ELF_32_BIT)
    put(tree / "lib" / "kept.so", elf())
    (tree / "lib" / "a-link").symlink_to("a.so")          # sorts before its target
    (tree / "lib" / "a-chain").symlink_to("a-link")       # a link to that link
    (tree / "bin").mkdir()
    (tree / "bin" / "early").symlink_to("../lib/a.so")    # in a folder that is walked first
    (tree / "lib" / "kept-link").symlink_to("kept.so")
    forced = []
    assert build_tree.apply_format(str(tree), forced) == 1
    left = sorted(str(p.relative_to(tree)) for p in tree.rglob("*"))
    assert left == ["bin", "lib", "lib/kept-link", "lib/kept.so"]
    assert [p for p in tree.rglob("*") if p.is_symlink() and not p.exists()] == []
    assert sorted(forced) == [("elf-not-64-bit-x86_64", "lib/a.so (class 1, data 1, machine 3)"),
                              ("link-absolute-or-outside-or-dangling", "bin/early -> ../lib/a.so"),
                              ("link-absolute-or-outside-or-dangling", "lib/a-chain -> a-link"),
                              ("link-absolute-or-outside-or-dangling", "lib/a-link -> a.so")]


# ------------------------------------------------------------------ measure_imports.py
@pytest.mark.skipif(not can_be_root_in_a_namespace(), reason="no unprivileged user namespaces here, so root cannot be played")
def test_the_measured_imports_write_no_bytecode_into_the_tree_also_for_root(tmp_path):
    """#111, 9: for root a folder of mode 0555 keeps nothing out, and the imports ran without -B."""
    tree = tmp_path / "tree"
    put(made_up_interpreter(tree) / "measured.py", b"VALUE = 1\n")
    done = subprocess.run(["unshare", "-r", sys.executable, "-I", str(TOOLS / "measure_imports.py"), str(tree), str(tmp_path / "scratch"), "measured"],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-600:]
    said = json.loads(done.stdout)
    assert sorted(said["seconds"]) == ["measured"]
    assert (said["pyc_files_before"], said["pyc_files_after"]) == (0, 0)
    assert compiled(tree) == []


def test_the_folders_are_set_back_when_setting_them_fails_part_of_the_way(tmp_path, monkeypatch):
    """#111, 10: the folders were set 0555 before the `try`, so a failure part of the way left the
    ones already changed as they were."""
    tree = tmp_path / "tree"
    put(made_up_interpreter(tree) / "measured.py", b"")
    folders = sorted(here for here, _, _ in os.walk(tree))
    assert len(folders) == 5
    real, calls = os.chmod, []

    def chmod(path, mode, **more):
        calls.append(path)
        if len(calls) == 3:
            raise PermissionError(1, "made up", str(path))
        real(path, mode, **more)

    monkeypatch.setattr(measure_imports.os, "chmod", chmod)
    with pytest.raises(PermissionError):
        measure_imports.main([str(tree), str(tmp_path / "scratch"), "measured"])
    monkeypatch.undo()
    assert {here: oct(os.stat(here).st_mode & 0o7777) for here in folders} == {here: "0o755" for here in folders}


# ------------------------------------------------------------------ validate_canonical.py
def test_the_probes_of_an_interpreter_write_no_bytecode_into_its_tree(tmp_path):
    """#111, 2: the two probes that run before a scoring imported without -B. On a tree that can be
    written and holds no .pyc file they wrote bytecode into it, and the tree was no longer its manifest."""
    tree = tmp_path / "tree"
    site = made_up_interpreter(tree)
    put(site / "numpy" / "__init__.py", b'__version__ = "0.0"\n')
    put(site / "started.py", b"")
    put(site / "started.pth", b"import started\n")     # what every start of this interpreter imports
    python = str(tree / "bin" / "python3.10")
    assert cb.program_python(python)["numpy"] == "0.0"
    assert compiled(tree) == []
    assert os.path.realpath(tree) in sb.let_in(python)[0]
    assert compiled(tree) == []


def test_the_interpreter_is_passed_on_by_its_whole_path(tmp_path, monkeypatch):
    """#111, 3: --python was passed on as given. The sandbox changes folder before it starts the
    interpreter, so a path from the caller's folder named nothing there. The path is not followed
    through links: an environment's interpreter is a link, and its target is another interpreter."""
    put(tmp_path / "base" / "python3.10", b"")
    (tmp_path / "tree" / "bin").mkdir(parents=True)
    (tmp_path / "tree" / "bin" / "python3.10").symlink_to(tmp_path / "base" / "python3.10")
    seen = {}
    stub = types.ModuleType("codebench")
    stub.load_config = lambda: {}
    stub.load_tasks = lambda cfg, bench: ([], {})
    stub.bench_spec = lambda cfg, bench: {}
    stub.write_jsonl = lambda path, rows: None
    stub.read_jsonl = lambda path: []
    stub.counts = lambda rows: {}

    def program_python(python):
        seen["probe"] = python
        return {}

    def score_all(cfg, spec, tasks, replies, python, scratch, canonical=False):
        seen["score"] = python
        return []

    stub.program_python, stub.score_all = program_python, score_all
    monkeypatch.setitem(sys.modules, "codebench", stub)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    assert validate_canonical.main(["--python", "tree/bin/python3.10", "--scratch", "scratch", "--baseline", "b", "--out", "o"]) == 0
    assert seen == {"probe": str(tmp_path / "tree" / "bin" / "python3.10"), "score": str(tmp_path / "tree" / "bin" / "python3.10")}


# ------------------------------------------------------------------ a folder that cannot be listed (#114)
import ast  # noqa: E402

import closure_refusals  # noqa: E402
import compare_base  # noqa: E402


@pytest.fixture
def shut_tree(tmp_path):
    """A tree with two folders of one file each. The folder "shut" can be entered and cannot be listed."""
    tree = tmp_path / "tree"
    put(tree / "open" / "a.py", b"a = 1\n")
    put(tree / "shut" / "b.py", b"b = 2\n")
    os.chmod(tree / "shut", 0o311)
    yield tree
    os.chmod(tree / "shut", 0o755)


def test_every_walk_of_a_runner_tree_tool_says_what_it_does_with_a_folder_that_it_cannot_list():
    """os.walk passes over such a folder and says nothing, unless it is given onerror. A tool then answers for a
    part of the tree as if it were the whole."""
    silent = []
    for tool in sorted(TOOLS.glob("*.py")):
        for node in ast.walk(ast.parse(tool.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "walk"
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "os"
                    and not any(k.arg == "onerror" for k in node.keywords)):
                silent.append(f"{tool.name}:{node.lineno}")
    assert silent == []


@not_root
def test_the_build_stops_at_a_folder_of_a_source_that_it_cannot_list(shut_tree, tmp_path):
    with pytest.raises(build_tree.Stop, match="cannot list .*shut"):
        build_tree.copy_tree(str(shut_tree), str(tmp_path / "dest"), ".", "made-up", [], 1)


@not_root
def test_the_build_stops_at_a_bytecode_folder_that_it_cannot_list(tmp_path):
    source = tmp_path / "source"
    put(source / "__pycache__" / "deep" / "a.pyc", b"x")
    os.chmod(source / "__pycache__" / "deep", 0o311)
    try:
        with pytest.raises(build_tree.Stop, match="cannot list .*deep"):
            build_tree.copy_tree(str(source), str(tmp_path / "dest"), ".", "made-up", [], 1)
    finally:
        os.chmod(source / "__pycache__" / "deep", 0o755)


@not_root
def test_the_search_for_a_text_stops_at_a_folder_that_it_cannot_list(shut_tree, tmp_path):
    (tmp_path / "lists").mkdir()
    with pytest.raises(build_tree.Stop, match="cannot list .*shut"):
        build_tree.scan_for(str(shut_tree), ["a text"], str(tmp_path / "lists"), 1)


@not_root
def test_the_inventory_of_elf_files_stops_at_a_folder_that_it_cannot_list(tmp_path):
    tree = tmp_path / "tree"
    put(tree / "open" / "liba.so", elf(soname="liba.so"))
    put(tree / "shut" / "libb.so", elf(soname="libb.so"))
    os.chmod(tree / "shut", 0o311)
    try:
        with pytest.raises(SystemExit, match="cannot list .*shut"):
            elf_facts.main([str(tree)])
    finally:
        os.chmod(tree / "shut", 0o755)


@not_root
def test_the_comparison_with_the_archive_stops_at_a_folder_that_it_cannot_list(shut_tree):
    with pytest.raises(SystemExit, match="cannot list .*shut"):
        compare_base.installed_rows(str(shut_tree))


@not_root
def test_the_closure_stops_at_a_folder_that_it_cannot_list(shut_tree, tmp_path):
    installer = put(tmp_path / "installer.py", b"TREE = 'made-up'\nDEFAULT_DIRS = {62: ()}\n")
    with pytest.raises(SystemExit, match="cannot list .*shut"):
        closure_refusals.main([str(installer), str(shut_tree)])


@not_root
def test_the_measuring_sets_every_folder_that_it_can_and_then_stops_at_one_that_it_cannot_list(shut_tree):
    """The folders are set read-only before the imports and set back after them. A walk that stops at the first
    folder it cannot list would leave the ones after it as they are."""
    put(shut_tree / "zz" / "c.py", b"c = 3\n")
    mode = lambda p: os.stat(p).st_mode & 0o777  # noqa: E731
    with pytest.raises(SystemExit, match="cannot list .*shut"):
        measure_imports.set_dirs(str(shut_tree), 0o555)
    assert [mode(shut_tree), mode(shut_tree / "open"), mode(shut_tree / "zz")] == [0o555] * 3
    with pytest.raises(SystemExit, match="cannot list .*shut"):
        measure_imports.set_dirs(str(shut_tree), 0o755)
    assert [mode(shut_tree), mode(shut_tree / "open"), mode(shut_tree / "zz")] == [0o755] * 3


def test_a_library_at_the_root_of_the_tree_is_found_on_a_search_path_that_names_the_root(tmp_path, capsys):
    """#114, 2: the index of where a name stands held the folder "" for a file at the root, and the search path of
    $ORIGIN there is ".". So a program beside its library at the root was listed as not reaching it."""
    tree = tmp_path / "tree"
    put(tree / "libz.so", elf(soname="libz.so"))
    put(tree / "app", elf(needed=["libz.so"], runpath="$ORIGIN"))
    put(tree / "sub" / "up", elf(needed=["libz.so"], runpath="$ORIGIN/.."))
    put(tree / "sub" / "libw.so", elf(soname="libw.so"))
    put(tree / "sub" / "beside", elf(needed=["libw.so"], runpath="$ORIGIN"))
    put(tree / "sub" / "not-up", elf(needed=["libz.so"], runpath="$ORIGIN"))
    assert elf_summary(tree, capsys)["needed_in_tree_but_not_on_own_search_path"] == [["sub/not-up", "libz.so"]]
