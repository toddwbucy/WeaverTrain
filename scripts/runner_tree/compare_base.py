"""Compare a python-build-standalone install_only archive, entry by entry, with an
installed copy of the same interpreter (for example the one uv keeps), without
extracting the archive and without changing either.

    python3 -I compare_base.py ARCHIVE.tar.gz INSTALLED_DIR [REPORT.txt]

Every regular file is compared by sha256 and by its execute bit, every link by its
target. The archive's entries are named under `python/`; that prefix is dropped.
"""
import collections
import hashlib
import os
import stat
import sys
import tarfile


def sha256_stream(f):
    h = hashlib.sha256()
    while chunk := f.read(1 << 20):
        h.update(chunk)
    return h.hexdigest()


def archive_rows(path):
    rows = {}
    with tarfile.open(path, "r:*") as tar:
        for m in tar:
            name = m.name
            if not name.startswith("python/"):
                raise SystemExit(f"an entry outside python/: {name!r}")
            rel = name[len("python/"):]
            if m.isreg():
                rows[rel] = ("file", sha256_stream(tar.extractfile(m)), bool(m.mode & 0o111))
            elif m.issym():
                rows[rel] = ("link", m.linkname, None)
            elif m.isdir():
                rows[rel] = ("dir", None, None)
            else:
                raise SystemExit(f"an entry that is no file, link or directory: {name!r}")
    return rows


def not_read(error):
    raise SystemExit(f"cannot list {error.filename}: {error.strerror}; the folder is not compared")


def installed_rows(root):
    rows = {}
    for here, dirs, files in os.walk(root, onerror=not_read):
        for n in dirs + files:
            full = os.path.join(here, n)
            rel = os.path.relpath(full, root)
            st = os.lstat(full)
            if stat.S_ISLNK(st.st_mode):
                rows[rel] = ("link", os.readlink(full), None)
            elif stat.S_ISDIR(st.st_mode):
                rows[rel] = ("dir", None, None)
            elif stat.S_ISREG(st.st_mode):
                with open(full, "rb") as f:
                    rows[rel] = ("file", sha256_stream(f), bool(st.st_mode & 0o111))
            else:
                rows[rel] = ("other", None, None)
    return rows


def group(rel):
    parts = rel.split("/")
    if "__pycache__" in parts:
        return "__pycache__"
    if "site-packages" in parts:
        i = parts.index("site-packages")
        return "/".join(parts[:i + 2])
    return "/".join(parts[:2])


def main(argv):
    archive, installed = argv[0], argv[1]
    a, b = archive_rows(archive), installed_rows(installed)
    # The archive names no directory of its own, so directories are compared by what they hold.
    a = {k: v for k, v in a.items() if v[0] != "dir"}
    b_dirs = sum(1 for v in b.values() if v[0] == "dir")
    b = {k: v for k, v in b.items() if v[0] != "dir"}
    equal = sorted(k for k in a if k in b and a[k] == b[k])
    differ = sorted(k for k in a if k in b and a[k] != b[k])
    only_archive = sorted(set(a) - set(b))
    only_installed = sorted(set(b) - set(a))
    out = [f"archive entries (files and links): {len(a)}",
           f"installed entries (files and links): {len(b)} (and {b_dirs} directories)",
           f"equal (same sha256 and execute bit, or same link target): {len(equal)}",
           f"differing: {len(differ)}",
           f"only in the archive: {len(only_archive)}",
           f"only in the installed copy: {len(only_installed)}"]
    for title, names in (("differing", differ), ("only in the archive", only_archive),
                         ("only in the installed copy", only_installed)):
        out.append(f"\n== {title}, by group")
        for g, n in sorted(collections.Counter(group(k) for k in names).items()):
            out.append(f"{n}\t{g}")
        out.append(f"== {title}, every path")
        for k in names:
            out.append(f"{k}\t{a.get(k)}\t{b.get(k)}" if title == "differing" else k)
    text = "\n".join(out) + "\n"
    if len(argv) > 2:
        with open(argv[2], "w", encoding="ascii", errors="backslashreplace") as f:
            f.write(text)
    sys.stdout.write("\n".join(out[:6]) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
