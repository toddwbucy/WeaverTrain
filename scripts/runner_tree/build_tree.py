"""Build the runner's interpreter tree: one relocatable CPython tree with a library
set copied into it, a manifest of every entry, and a plain tar file of the same
entries, in the format WeaverAgent's deploy/runner_tree.py installs
(weaver-runner-Spec section 3).

    python3 -I build_tree.py \
        --archive   <dir>/cpython-3.10.22+<tag>-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz \
        --licenses  <dir>/cpython-3.10.22+<tag>-x86_64-unknown-linux-gnu-pgo+lto-full.tar.zst \
        --sums      <dir>/SHA256SUMS \
        --venv      <the evaluation environment's folder, the one holding pyvenv.cfg> \
        --lock      <the environment's uv.lock> \
        --out       <a new or empty folder> \
        [--pyc yes|no] [--jobs N] [--scan-for TEXT ...]

Needs Python 3.14 or later (tarfile reads the .tar.zst) and nothing outside the
standard library. It writes only beneath --out:

    tree/                 the tree as it will stand
    runner-tree.manifest  the manifest
    runner-tree.tar       the tar file, plain, one member per manifest row
    SHA256SUMS            the sha256 of the two
    summary.json          the counts
    lists/                what was left out, what the format forced out, what was found

What it does, in order:

1. Checks the sha256 of both release archives against the release's SHA256SUMS, and
   takes the lock file's sha256 for the manifest's third line.
2. Writes the interpreter archive's `python/` content as the tree's root, leaving out
   what the plan leaves out (LEFT_OUT below) and every `__pycache__` folder. Three
   compiled files with a needed name that resolves nowhere are left out by exact path,
   here and in step 3 (NEEDS_ABSENT_LIBRARY below).
3. Copies the environment's `lib/python3.10/site-packages` content into the tree's,
   byte by byte, never as a hard link, without its `__pycache__` folders, and the
   environment's `share/` content into the tree's `share/` (the data files its
   distributions installed beside site-packages). A path both sources hold stops the
   build.
4. Adds the licence texts of the libraries built into the interpreter as `licenses/`.
5. Applies what the format forces, each case listed in lists/forced.txt: a name that
   is not printable ASCII or holds a tab is removed; an ELF file that is not 64-bit
   little-endian x86_64 is removed; a link that is absolute, leaves the tree or names
   nothing is removed; an entry that is no file, directory or link is removed. Every
   directory is set 0755 and every file 0755 (any execute bit) or 0644.
   A .pth file with a line that is an absolute path stops the build.
6. With --pyc yes, compiles every .py file with a second copy of the tree's own
   interpreter and writes each .pyc as hash-based and unchecked (PEP 552), so it
   needs no source mtime. The path recorded in each .pyc is the path under
   --pyc-prefix, not the build folder's. The bytes do not follow the build folder,
   the environment or the job count: the compiling process clears CPython's type
   cache before it marshals each code object, runs with PYTHONHASHSEED=0 and with
   address randomisation off, reads and writes no .pyc of its own (-B), and takes
   the sorted file list in fixed chunks, one process per chunk. compile_pyc says
   what each of these is for and which of them were measured.
7. Writes the manifest, rows sorted by path in byte order, and the tar file in the
   same order with every header field fixed.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tarfile

PY = "python3.10"
STDLIB = f"lib/{PY}"
SITE = f"{STDLIB}/site-packages"
INTERPRETER = f"bin/{PY}"
HEAD = ("# weaver runner interpreter 1", "# python 3.10.22")
# 2026-10-09 00:00:00 UTC, the interpreter release's date: every tar member's mtime.
MTIME = 1791504000
# The .pyc chunk size is part of the tree's identity: a different size is different bytes.
PYC_CHUNK = 400
KEPT_BIN = ("python3.10", "python", "python3")
# Left out of the interpreter archive by the plan, as path prefixes beneath the tree.
LEFT_OUT = {
    "pip": (f"{SITE}/pip/", f"{SITE}/pip-"),
    "base-setuptools": (f"{SITE}/setuptools/", f"{SITE}/setuptools-", f"{SITE}/_distutils_hack/",
                        f"{SITE}/distutils-precedence.pth", f"{SITE}/pkg_resources/"),
    "ensurepip": (f"{STDLIB}/ensurepip/",),
    "idlelib": (f"{STDLIB}/idlelib/",),
    "turtledemo": (f"{STDLIB}/turtledemo/",),
}
# Left out by exact path, from either source: a compiled file with a needed name that
# resolves nowhere. The installer refuses a tree with one unresolved name, and none of
# the three loads where the baseline was scored, so no result rests on them.
#   _crypt needs libcrypt.so.1 and numba's tbbpool needs libtbb.so.12, which the run
#   box does not have. tensorflow-io's plugin needs libtensorflow_framework.so.2, which
#   its own search path (two folders of its build, absent from the wheel) never reaches;
#   no file of the tree needs the plugin, and TensorFlow imports its package only when
#   TF_USE_MODULAR_FILESYSTEM is set.
# Each must be met exactly once, or the build stops.
NEEDS_ABSENT_LIBRARY = (
    f"{STDLIB}/lib-dynload/_crypt.cpython-310-x86_64-linux-gnu.so",
    f"{SITE}/numba/np/ufunc/tbbpool.cpython-310-x86_64-linux-gnu.so",
    f"{SITE}/tensorflow_io_gcs_filesystem/core/python/ops/libtensorflow_io_gcs_filesystem.so",
)


class Stop(Exception):
    """The build stops, with one line saying why."""


def not_read(error):
    """For os.walk, which passes over a folder that it cannot list and says nothing unless it is told to."""
    raise Stop(f"cannot list {error.filename}: {error.strerror}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def printable(name):
    return all(0x20 <= ord(c) < 0x7F for c in name)


def check_sum(path, sums):
    """The archive's sha256 is the one the release's SHA256SUMS names for its file name."""
    name, got = os.path.basename(path), sha256_file(path)
    with open(sums, encoding="ascii") as f:
        listed = dict(reversed(line.split()) for line in f if len(line.split()) == 2)
    if name not in listed:
        raise Stop(f"SHA256SUMS names no {name}")
    if listed[name] != got:
        raise Stop(f"{name} has sha256 {got}, and SHA256SUMS says {listed[name]}")
    return got


def left_out_rule(rel):
    """The plan's rule that leaves `rel` (a path of the interpreter archive) out, or None."""
    parts = rel.split("/")
    if "__pycache__" in parts:
        return "__pycache__"
    if rel in NEEDS_ABSENT_LIBRARY:
        return "needs-absent-library"
    if parts[0] == "bin" and len(parts) > 1 and (len(parts) != 2 or parts[1] not in KEPT_BIN):
        return "bin"
    for rule, prefixes in LEFT_OUT.items():
        if any(rel.startswith(p) or rel == p.rstrip("/") for p in prefixes):
            return rule
    # The standard library's own tests: any test or tests folder outside site-packages.
    if rel.startswith(STDLIB + "/") and not rel.startswith(SITE + "/"):
        if any(p in ("test", "tests", "idle_test") for p in parts[2:-1]):
            return "stdlib-tests"
    return None


def write_interpreter(archive, tree, left_out):
    """Step 2: the archive's python/ content beneath `tree`."""
    count = 0
    with tarfile.open(archive, "r:*") as tar:
        for m in tar:
            if not m.name.startswith("python/"):
                raise Stop(f"the interpreter archive holds {m.name!r}, outside python/")
            rel = m.name[len("python/"):]
            if not rel or any(p in ("", ".", "..") for p in rel.split("/")):
                raise Stop(f"the interpreter archive holds the path {m.name!r}")
            rule = left_out_rule(rel)
            if rule:
                left_out.append((rule, "interpreter", rel))
                continue
            dest = os.path.join(tree, rel)
            if m.isdir():
                os.makedirs(dest, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if m.issym():
                os.symlink(m.linkname, dest)
            elif m.isreg():
                with tar.extractfile(m) as src, open(dest, "xb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                os.chmod(dest, 0o755 if m.mode & 0o111 else 0o644)
            else:
                raise Stop(f"the interpreter archive's {m.name!r} is no file, directory or link")
            count += 1
    return count


def copy_tree(source, dest_root, dest_rel, origin, left_out, jobs):
    """Step 3: `source`'s content beneath `dest_root/dest_rel`, bytes copied, no
    __pycache__ folder, nothing overwritten."""
    files = []
    for here, dirs, names in os.walk(source, onerror=not_read):
        for d in sorted(dirs):
            if d == "__pycache__":
                sub = os.path.relpath(os.path.join(here, d), source)
                for _, _, inner in os.walk(os.path.join(here, d), onerror=not_read):
                    left_out.extend(("__pycache__", origin, f"{dest_rel}/{sub}/{n}") for n in sorted(inner))
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        rel_here = os.path.relpath(here, source)
        target = os.path.normpath(os.path.join(dest_root, dest_rel, rel_here))
        os.makedirs(target, exist_ok=True)
        for n in sorted(names + [d for d in dirs if os.path.islink(os.path.join(here, d))]):
            full, dest = os.path.join(here, n), os.path.join(target, n)
            if os.path.lexists(dest):
                raise Stop(f"{os.path.relpath(dest, dest_root)} is in the interpreter archive and in {origin}")
            st = os.lstat(full)
            if os.path.relpath(dest, dest_root) in NEEDS_ABSENT_LIBRARY:
                left_out.append(("needs-absent-library", origin, os.path.relpath(dest, dest_root)))
            elif stat.S_ISLNK(st.st_mode):
                os.symlink(os.readlink(full), dest)
            elif stat.S_ISREG(st.st_mode):
                files.append((full, dest, 0o755 if st.st_mode & 0o111 else 0o644))
            else:
                # Left for step 5 to name: a marker the format refuses is never copied.
                left_out.append(("not-a-file", origin, os.path.relpath(dest, dest_root)))
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(here, d))]

    def one(job):
        full, dest, mode = job
        with open(full, "rb") as src, open(dest, "xb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        os.chmod(dest, mode)

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, files))
    return len(files)


def write_licenses(archive, tree):
    """Step 4: python/licenses/* of the full archive as licenses/."""
    dest = os.path.join(tree, "licenses")
    os.mkdir(dest)
    names = []
    with tarfile.open(archive, "r:*") as tar:
        for m in tar:
            if m.name.startswith("python/licenses/") and m.isreg():
                name = os.path.basename(m.name)
                if not printable(name):
                    raise Stop(f"the licence file {name!r} has a name that is not printable ASCII")
                with tar.extractfile(m) as src, open(os.path.join(dest, name), "xb") as dst:
                    shutil.copyfileobj(src, dst)
                names.append(name)
    if not names:
        raise Stop("the full archive holds no python/licenses/ file")
    return sorted(names)


def elf_kind(path):
    """(class, data, machine) of an ELF file, or None for any other file."""
    with open(path, "rb") as f:
        head = f.read(20)
    if head[:4] != b"\x7fELF":
        return None
    if len(head) < 20:
        return (head[4] if len(head) > 4 else None, head[5] if len(head) > 5 else None, None)
    return (head[4], head[5], struct.unpack_from("<H" if head[5] == 1 else ">H", head, 18)[0])


def remove_entry(path):
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    else:
        os.unlink(path)


def apply_format(tree, forced):
    """Step 5: what the format forces, and the modes. Answers the count of ELF files kept."""
    root = os.path.realpath(tree)
    elf_count = 0
    for here, dirs, files in os.walk(tree, onerror=not_read):
        for n in sorted(dirs + files):
            full = os.path.join(here, n)
            rel = os.path.relpath(full, tree)
            st = os.lstat(full)
            if not printable(n):
                forced.append(("name-not-printable-ascii", ascii(rel)[1:-1]))
                remove_entry(full)
                if n in dirs:
                    dirs.remove(n)
                continue
            if stat.S_ISDIR(st.st_mode):
                os.chmod(full, 0o755)
            elif stat.S_ISLNK(st.st_mode):
                target = os.readlink(full)
                real = os.path.realpath(full)
                inside = real.startswith(root + os.sep)
                if os.path.isabs(target) or not printable(target) or not inside or not os.path.lexists(real):
                    forced.append(("link-absolute-or-outside-or-dangling", f"{rel} -> {ascii(target)[1:-1]}"))
                    os.unlink(full)
                if n in dirs:
                    dirs.remove(n)
            elif stat.S_ISREG(st.st_mode):
                kind = elf_kind(full)
                if kind is not None and kind != (2, 1, 62):
                    forced.append(("elf-not-64-bit-x86_64", f"{rel} (class {kind[0]}, data {kind[1]}, machine {kind[2]})"))
                    os.unlink(full)
                    continue
                elf_count += kind is not None
                os.chmod(full, 0o755 if st.st_mode & 0o111 else 0o644)
            else:
                forced.append(("not-file-dir-or-link", rel))
                os.unlink(full)
    # A link was judged where the walk met it. What the walk removed after that (an ELF file of
    # another kind, an entry with a name that is not printable) may have been its target. So the
    # links are read once more, each followed to its end: one that names nothing now goes too,
    # and with it every link that led to it.
    dangling = sorted(os.path.join(here, n) for here, dirs, files in os.walk(tree, onerror=not_read) for n in dirs + files
                      if os.path.islink(os.path.join(here, n)) and not os.path.exists(os.path.join(here, n)))
    for full in dangling:
        forced.append(("link-absolute-or-outside-or-dangling", f"{os.path.relpath(full, tree)} -> {ascii(os.readlink(full))[1:-1]}"))
        os.unlink(full)
    os.chmod(tree, 0o755)
    return elf_count


def check_pth(tree, lists):
    """Every .pth file of site-packages, line by line: an absolute path stops the build."""
    site = os.path.join(tree, SITE)
    lines = []
    for n in sorted(os.listdir(site)):
        if n.endswith(".pth"):
            with open(os.path.join(site, n), encoding="utf-8", errors="replace") as f:
                for number, line in enumerate(f, 1):
                    text = line.strip()
                    kind = "import" if text.startswith(("import ", "import\t")) else "path"
                    lines.append(f"{n}\t{number}\t{kind}\t{len(text)} characters")
                    if kind == "path" and os.path.isabs(text):
                        raise Stop(f"{SITE}/{n} line {number} is an absolute path, which changes imports on another box")
    with open(os.path.join(lists, "pth.txt"), "w", encoding="ascii") as f:
        f.write("".join(line + "\n" for line in lines))
    return len(lines)


def scan_for(tree, needles, lists, jobs):
    """Every file holding one of `needles` (a box path, say), listed and left as it is."""
    paths = []
    for here, dirs, files in os.walk(tree, onerror=not_read):
        dirs.sort()
        paths += [os.path.join(here, n) for n in sorted(files) if not os.path.islink(os.path.join(here, n))]
    wanted = [n.encode() for n in needles]

    def one(path):
        with open(path, "rb") as f:
            data = f.read()
        return [n.decode() for n in wanted if n in data]

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        hits = [(os.path.relpath(p, tree), found) for p, found in zip(paths, pool.map(one, paths)) if found]
    with open(os.path.join(lists, "scan.txt"), "w", encoding="ascii") as f:
        for rel, found in hits:
            f.write(f"{rel}\t{len(found)} of the {len(wanted)} texts\n")
    return len(hits)


# Turn address randomisation off for this process and what it becomes
# (personality(2), ADDR_NO_RANDOMIZE), then become the command given.
NO_RANDOMIZE = ("import ctypes, os, sys\n"
                "if ctypes.CDLL(None, use_errno=True).personality(0x0040000) == -1:\n"
                "    sys.exit('personality(ADDR_NO_RANDOMIZE) failed')\n"
                "os.execv(sys.argv[1], sys.argv[1:])\n")


# What one compiling process runs, as `python3.10 -B -S -s -c PYC_DRIVER TREE PREFIX LISTING`:
# a .pyc file (PEP 552: the magic number, flags 1 for hash-based and unchecked, the
# source's hash, the marshalled code) beside each file LISTING names relative to TREE.
# compile_pyc says why the type cache is cleared before each marshal, and why nothing is
# looked up by name between that and the marshal.
PYC_DRIVER = """import importlib.util, marshal, os, sys
tree, prefix, listing = sys.argv[1:4]
magic, source_hash = importlib.util.MAGIC_NUMBER, importlib.util.source_hash
clear_type_cache, dumps = sys._clear_type_cache, marshal.dumps
with open(listing, encoding="utf-8") as f:
    names = f.read().split("\\n")[:-1]
for name in names:
    full = os.path.join(tree, name)
    with open(full, "rb") as f:
        source = f.read()
    try:
        code = compile(source, prefix + "/" + name, "exec", dont_inherit=True)
    except Exception as error:
        print(name + ": " + type(error).__name__ + ": " + str(error), flush=True)
        continue
    head = magic + (1).to_bytes(4, "little") + source_hash(source)
    folder, base = os.path.split(full)
    cache = os.path.join(folder, "__pycache__")
    os.makedirs(cache, exist_ok=True)
    out = open(os.path.join(cache, base[:-3] + ".cpython-310.pyc"), "wb")
    clear_type_cache()
    data = dumps(code)
    with out:
        out.write(head + data)
    del code, data, source
"""


def compile_pyc(archive, tree, work, lists, prefix, jobs):
    """Step 6: a .pyc beside every .py that compiles. Answers (compiled, not compiled).

    A .pyc is the marshal of a code object, and marshal's bytes follow the state of
    the process that writes them: marshal sets a flag (FLAG_REF) on a string that
    anything else in the process also holds, and writes a frozenset constant in the
    order of its members' hashes. What each measure is for, and what was measured on
    the build box, 2026-12-24, on this tree's 17,730 files:

    - **The type cache is cleared before each marshal.** CPython's attribute cache
      keeps a reference to the name of each attribute it looked up, in a slot chosen
      by the name's address, until another name lands in the slot. The interpreter's
      io.py tries `from _io import _WindowsConsoleIO` at every start, so the cache
      holds that name (sys._clear_type_cache() frees it; the garbage collector sees
      no holder). Whether it still did when a file using the name once was marshalled
      (_pytest/capture.py, zope/interface/common/tests/test_io.py) followed the
      addresses of the process's strings: with compileall, each of twelve build
      folder lengths, and each of eight lengths of one environment variable, gave one
      of two byte strings, the same on every run of a setting, and with address
      randomisation on the two came by chance. With the cache cleared and nothing
      looked up by name from there to the marshal, the same chunks gave one result
      over those folders, over three environment sizes and over twelve runs with
      randomisation on. Without the clearing, 19 files' bytes change. compileall has
      no place for the clearing, so the driver above writes the .pyc itself, in
      PEP 552's layout, with the compile() call py_compile makes.
    - **No address randomisation.** The hash of None is its address, and a frozenset
      constant holding None is ordered by it. With randomisation on, the bytes of
      two files changed from run to run (matplotlib/backends/backend_webagg_core.py,
      numpy/typing/tests/data/pass/literal.py) and of no other file.
    - **PYTHONHASHSEED=0.** Without it, twelve runs of one chunk gave twelve results,
      nine files changing: the order of a frozenset of strings follows the seed.
    - **The compiling interpreter is a second copy of the archive, run with -B**, so
      it reads no .pyc and writes none. Not measured apart: the reason is that a
      process compiled with the tree's own copy would load its own modules from the
      .pyc files its neighbours were writing, or from source, by chance.
    - **Fixed chunks of the sorted list, one process each, each file named relative
      to the tree**, so what a process is given does not follow the job count.
      PYC_CHUNK is part of the tree's identity: a file's bytes may follow the files
      before it in its chunk. So is PYC_DRIVER's text: the names it uses are strings
      the process holds (dropping the gc module from it changed 184 files' bytes).

    Proven on one box and one kernel only. On another, None's address with
    randomisation off may be another one, and the two files above may then differ.
    """
    tool = os.path.join(work, "tool")
    write_interpreter(archive, tool, [])
    sources = []
    for here, dirs, files in os.walk(tree, onerror=not_read):
        dirs.sort()
        sources += [os.path.relpath(os.path.join(here, n), tree) for n in files
                    if n.endswith(".py") and os.path.isfile(os.path.join(here, n))]
    sources.sort(key=lambda p: p.encode())
    os.makedirs(os.path.join(work, "pyc"))
    empty = os.path.join(work, "empty")
    os.mkdir(empty)
    chunks = [sources[i:i + PYC_CHUNK] for i in range(0, len(sources), PYC_CHUNK)]
    python = os.path.join(tool, INTERPRETER)

    def one(job):
        index, chunk = job
        listing = os.path.join(work, "pyc", f"{index:05d}.txt")
        with open(listing, "w", encoding="utf-8") as f:
            f.write("".join(p + "\n" for p in chunk))
        # Not -I: that would have the interpreter ignore PYTHONHASHSEED. -S and -s keep
        # site-packages and the user's folder out of the compiling process.
        done = subprocess.run(
            [sys.executable, "-I", "-c", NO_RANDOMIZE,
             python, "-B", "-S", "-s", "-c", PYC_DRIVER, tree, prefix, listing],
            cwd=empty, env={"PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin", "LC_ALL": "C"},
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode != 0:
            raise Stop(f"the compiling process of chunk {index} ended with status {done.returncode}: "
                       + done.stdout.decode("utf-8", "replace")[-300:])
        return done.stdout

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        logs = list(pool.map(one, enumerate(chunks)))
    with open(os.path.join(lists, "pyc-compile-output.txt"), "wb") as f:
        f.write(b"".join(logs))
    for here, dirs, files in os.walk(tool, onerror=not_read):
        if "__pycache__" in dirs:
            raise Stop("the compiling interpreter wrote a .pyc file of its own")
    compiled, failed = 0, []
    for rel in sources:
        here, name = os.path.split(os.path.join(tree, rel))
        cache = os.path.join(here, "__pycache__", name[:-3] + ".cpython-310.pyc")
        if os.path.isfile(cache):
            compiled += 1
        else:
            failed.append(rel)
    count = 0
    for here, dirs, files in os.walk(tree, onerror=not_read):
        if os.path.basename(here) == "__pycache__":
            os.chmod(here, 0o755)
            for n in files:
                full = os.path.join(here, n)
                os.chmod(full, 0o644)
                count += 1
                with open(full, "rb") as f:
                    head = f.read(8)
                # Flags 1: hash-based and unchecked. Anything else was not written here.
                if not n.endswith(".cpython-310.pyc") or head[4:] != b"\x01\x00\x00\x00":
                    raise Stop(f"{os.path.relpath(full, tree)} is no unchecked-hash .pyc file of this step")
    if count != compiled:
        raise Stop(f"the tree holds {count} .pyc files, and {compiled} .py files have one")
    with open(os.path.join(lists, "pyc-not-compiled.txt"), "w", encoding="ascii") as f:
        f.write("".join(p + "\n" for p in failed))
    return compiled, len(failed)


def manifest_rows(tree, jobs):
    """Step 7: (path, kind, value, mode) for every entry, sorted by path in byte order."""
    rows, files = [], []
    for here, dirs, names in os.walk(tree, onerror=not_read):
        for n in dirs + names:
            full = os.path.join(here, n)
            rel = os.path.relpath(full, tree).replace(os.sep, "/")
            st = os.lstat(full)
            if stat.S_ISLNK(st.st_mode):
                rows.append((rel, "link", os.readlink(full), None))
            elif stat.S_ISDIR(st.st_mode):
                if st.st_mode & 0o7777 != 0o755:
                    raise Stop(f"{rel} is a directory with mode {st.st_mode & 0o7777:04o}")
                rows.append((rel, "dir", None, 0o755))
            elif stat.S_ISREG(st.st_mode):
                if st.st_nlink != 1 or st.st_mode & 0o7777 not in (0o755, 0o644):
                    raise Stop(f"{rel} is a hard link or has mode {st.st_mode & 0o7777:04o}")
                files.append((rel, full, st.st_mode & 0o7777))
            else:
                raise Stop(f"{rel} is no file, directory or link")
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(here, d))]
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for (rel, _, mode), digest in zip(files, pool.map(lambda job: sha256_file(job[1]), files)):
            rows.append((rel, "file", digest, mode))
    rows.sort(key=lambda r: r[0].encode())
    return rows


def manifest_text(rows, lock_sha256):
    out = [HEAD[0], HEAD[1], f"# lock {lock_sha256}"]
    for path, kind, value, mode in rows:
        if kind == "dir":
            out.append(f"dir\t-\t0755\t{path}")
        elif kind == "file":
            out.append(f"file\t{value}\t{mode:04o}\t{path}")
        else:
            out.append(f"link\t{value}\t-\t{path}")
    return ("\n".join(out) + "\n").encode("ascii")


def write_tar(tree, rows, path):
    """Step 7: one member per row, in the rows' order, every header field fixed."""
    with open(path, "xb") as raw, tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for rel, kind, value, mode in rows:
            info = tarfile.TarInfo(rel)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = MTIME
            if kind == "dir":
                info.type, info.mode = tarfile.DIRTYPE, 0o755
                tar.addfile(info)
            elif kind == "link":
                info.type, info.mode, info.linkname = tarfile.SYMTYPE, 0o777, value
                tar.addfile(info)
            else:
                full = os.path.join(tree, rel)
                info.type, info.mode, info.size = tarfile.REGTYPE, mode, os.path.getsize(full)
                with open(full, "rb") as f:
                    tar.addfile(info, f)


def check_tar(path, rows):
    """The tar file read back: its members are the rows, in order, by name, type and mode."""
    with tarfile.open(path, "r:") as tar:
        members = tar.getmembers()
    if [m.name for m in members] != [r[0] for r in rows]:
        raise Stop("the tar file read back does not name the manifest's paths in its order")
    for m, (rel, kind, value, mode) in zip(members, rows):
        ok = ((kind == "dir" and m.isdir() and m.mode == 0o755)
              or (kind == "file" and m.type == tarfile.REGTYPE and m.mode == mode)
              or (kind == "link" and m.issym() and m.linkname == value))
        if not ok or (m.uid, m.gid, m.uname, m.gname, m.mtime) != (0, 0, "", "", MTIME):
            raise Stop(f"the tar file's {rel} read back differs from its row")


def build(a):
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise Stop("--out is not empty")
    tree, lists, work = (os.path.join(out, n) for n in ("tree", "lists", "work"))
    for d in (tree, lists, work):
        os.mkdir(d)
    summary = {"archive": os.path.basename(a.archive), "archive_sha256": check_sum(a.archive, a.sums),
               "licenses_archive": os.path.basename(a.licenses), "licenses_archive_sha256": check_sum(a.licenses, a.sums),
               "sums_sha256": sha256_file(a.sums), "lock_sha256": sha256_file(a.lock),
               "builder_python": sys.version.split()[0], "pyc": a.pyc, "pyc_prefix": a.pyc_prefix,
               "pyc_chunk": PYC_CHUNK, "mtime": MTIME}
    if a.lock_sha256 and a.lock_sha256 != summary["lock_sha256"]:
        raise Stop(f"the lock file's sha256 is {summary['lock_sha256']}, not {a.lock_sha256}")
    print("step 1: both archives are the release's, lock", summary["lock_sha256"], flush=True)

    left_out, forced = [], []
    summary["interpreter_entries"] = write_interpreter(a.archive, tree, left_out)
    print("step 2: the interpreter,", summary["interpreter_entries"], "files and links", flush=True)

    site = os.path.join(a.venv, "lib", PY, "site-packages")
    if not os.path.isdir(site):
        raise Stop(f"--venv holds no lib/{PY}/site-packages")
    summary["site_packages_files"] = copy_tree(site, tree, SITE, "site-packages", left_out, a.jobs)
    share = os.path.join(a.venv, "share")
    summary["share_files"] = copy_tree(share, tree, "share", "share", left_out, a.jobs) if os.path.isdir(share) else 0
    met = sorted(rel for rule, _, rel in left_out if rule == "needs-absent-library")
    if met != sorted(NEEDS_ABSENT_LIBRARY):
        raise Stop(f"the files left out for a name that resolves nowhere are {met}, not {sorted(NEEDS_ABSENT_LIBRARY)}")
    summary["dist_info"] = sum(1 for n in os.listdir(os.path.join(tree, SITE)) if n.endswith(".dist-info"))
    print("step 3: site-packages,", summary["site_packages_files"], "files;", summary["dist_info"], "dist-info; share,",
          summary["share_files"], "files", flush=True)

    summary["licenses"] = write_licenses(a.licenses, tree)
    print("step 4:", len(summary["licenses"]), "licence texts", flush=True)

    summary["elf_files"] = apply_format(tree, forced)
    summary["pth_lines"] = check_pth(tree, lists)
    with open(os.path.join(lists, "left-out.txt"), "w", encoding="ascii", errors="backslashreplace") as f:
        f.write("".join(f"{rule}\t{origin}\t{rel}\n" for rule, origin, rel in sorted(left_out)))
    with open(os.path.join(lists, "forced.txt"), "w", encoding="ascii") as f:
        f.write("".join(f"{rule}\t{what}\n" for rule, what in forced))
    summary["left_out"] = {}
    for rule, _, _ in left_out:
        summary["left_out"][rule] = summary["left_out"].get(rule, 0) + 1
    summary["forced"] = len(forced)
    print("step 5:", len(forced), "forced out;", summary["elf_files"], "ELF files; left out by the plan", summary["left_out"],
          flush=True)

    if a.pyc == "yes":
        summary["pyc_compiled"], summary["pyc_not_compiled"] = compile_pyc(a.archive, tree, work, lists, a.pyc_prefix,
                                                                         a.jobs)
        print("step 6:", summary["pyc_compiled"], ".pyc files;", summary["pyc_not_compiled"], ".py files do not compile",
              flush=True)
    shutil.rmtree(work)
    # After the compile, so that a .pyc file holding a box path is found too.
    summary["scan_hits"] = scan_for(tree, a.scan_for, lists, a.jobs) if a.scan_for else None

    rows = manifest_rows(tree, a.jobs)
    manifest = manifest_text(rows, summary["lock_sha256"])
    with open(os.path.join(out, "runner-tree.manifest"), "xb") as f:
        f.write(manifest)
    summary["rows"] = {k: sum(1 for r in rows if r[1] == k) for k in ("dir", "file", "link")}
    summary["file_bytes"] = sum(os.path.getsize(os.path.join(tree, r[0])) for r in rows if r[1] == "file")
    summary["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
    summary["manifest_bytes"] = len(manifest)
    print("step 7: the manifest,", summary["rows"], summary["manifest_sha256"], flush=True)
    if a.tar == "yes":
        tar_path = os.path.join(out, "runner-tree.tar")
        write_tar(tree, rows, tar_path)
        check_tar(tar_path, rows)
        summary["tar_sha256"] = sha256_file(tar_path)
        summary["tar_bytes"] = os.path.getsize(tar_path)
        with open(os.path.join(out, "SHA256SUMS"), "w", encoding="ascii") as f:
            f.write(f"{summary['tar_sha256']}  runner-tree.tar\n{summary['manifest_sha256']}  runner-tree.manifest\n")
        print("step 7: the tar file,", summary["tar_bytes"], "bytes,", summary["tar_sha256"], flush=True)
    with open(os.path.join(out, "summary.json"), "w", encoding="ascii") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
        f.write("\n")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--archive", required=True, help="the release's install_only or install_only_stripped archive")
    ap.add_argument("--licenses", required=True, help="the release's pgo+lto-full archive, for python/licenses/")
    ap.add_argument("--sums", required=True, help="the release's SHA256SUMS")
    ap.add_argument("--venv", required=True, help="the evaluation environment's folder")
    ap.add_argument("--lock", required=True, help="the environment's lock file")
    ap.add_argument("--lock-sha256", help="stop unless the lock file has this sha256")
    ap.add_argument("--out", required=True, help="a new or empty folder")
    ap.add_argument("--pyc", choices=("yes", "no"), default="yes")
    ap.add_argument("--pyc-prefix", default="/opt/weaver/lib/weaver-runner-python",
                    help="the path each .pyc records for its source: the tree's place under the stack's default prefix")
    ap.add_argument("--tar", choices=("yes", "no"), default="yes")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--scan-for", action="append", default=[],
                    help="a text (a box path) to look for in every file; hits are listed, nothing is rewritten")
    a = ap.parse_args(argv)
    try:
        return build(a)
    except Stop as stop:
        print(f"STOPPED: {stop}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
