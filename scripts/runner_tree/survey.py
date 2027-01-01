"""Survey a tree without changing it: entry kinds, modes, ELF kinds, names that are
not printable ASCII, .pth files and direct_url.json files.

    python3 -I survey.py ROOT

A root that is not there, or a folder that cannot be listed, stops the survey: an empty
tree and a tree that was not read are not the same answer.
"""
import collections
import os
import stat
import struct
import sys


def not_read(error):
    raise SystemExit(f"cannot list {error.filename}: {error.strerror}; no survey")


root = sys.argv[1]
kinds = collections.Counter()
modes = collections.Counter()
elf = collections.Counter()
nonascii, badelf, pth, durl = [], [], [], []
pyc = pycache = total = py = 0
for here, dirs, files in os.walk(root, onerror=not_read):
    for d in dirs:
        if d == "__pycache__":
            pycache += 1
    for n in dirs + files:
        full = os.path.join(here, n)
        rel = os.path.relpath(full, root)
        if not all(0x20 <= ord(c) < 0x7F for c in n):
            nonascii.append(rel)
        st = os.lstat(full)
        if stat.S_ISLNK(st.st_mode):
            kinds["link"] += 1
            continue
        if stat.S_ISDIR(st.st_mode):
            kinds["dir"] += 1
            continue
        if not stat.S_ISREG(st.st_mode):
            kinds["other"] += 1
            print("OTHER", rel)
            continue
        kinds["file"] += 1
        total += st.st_size
        modes[oct(st.st_mode & 0o7777)] += 1
        if st.st_nlink != 1:
            kinds["hardlinked"] += 1
        if n.endswith(".pyc"):
            pyc += 1
        if n.endswith(".py"):
            py += 1
        if n.endswith(".pth"):
            pth.append(rel)
        if n == "direct_url.json":
            durl.append(rel)
        with open(full, "rb") as f:
            head = f.read(20)
        if head[:4] == b"\x7fELF" and len(head) == 20:
            order = "<H" if head[5] == 1 else ">H"
            mach = struct.unpack_from(order, head, 18)[0]
            typ = struct.unpack_from(order, head, 16)[0]
            elf[(head[4], head[5], mach, typ)] += 1
            if (head[4], head[5], mach) != (2, 1, 62):
                badelf.append((rel, head[4], head[5], mach, st.st_size))
print("kinds", dict(kinds), "bytes", total, "py", py, "pyc", pyc, "pycache dirs", pycache)
print("modes", dict(modes))
print("elf (class,data,machine,type)", dict(elf))
print("elf not 64-bit little-endian x86_64:", len(badelf))
for b in badelf:
    print("  BADELF", b)
print("names not printable ASCII:", len(nonascii))
for n in nonascii:
    print("  NONASCII", ascii(n))
print("pth", pth)
print("direct_url", durl)
