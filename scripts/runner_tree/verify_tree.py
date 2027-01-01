"""Read a laid tree again and compare it with its manifest: nothing added, nothing
missing, no file's bytes or mode changed, no link's target changed.

    python3 -I verify_tree.py TREE MANIFEST

Prints the counts and the first differing paths. Exit 0 only if the tree is its manifest.
A tree that is not there, or a folder of it that cannot be listed, stops the check: what
was not read is not called equal.
"""
import concurrent.futures
import hashlib
import os
import stat
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def not_read(error):
    raise SystemExit(f"cannot list {error.filename}: {error.strerror}; the tree is not compared")


def main(argv):
    tree, manifest = argv
    want = {}
    with open(manifest, encoding="ascii") as f:
        for line in f.read().split("\n")[3:-1]:
            kind, value, mode, path = line.split("\t")
            want[path] = (kind, value, mode)
    have, files = {}, []
    for here, dirs, names in os.walk(tree, onerror=not_read):
        for n in dirs + names:
            full = os.path.join(here, n)
            rel = os.path.relpath(full, tree)
            st = os.lstat(full)
            if stat.S_ISLNK(st.st_mode):
                have[rel] = ("link", os.readlink(full), "-")
            elif stat.S_ISDIR(st.st_mode):
                have[rel] = ("dir", "-", f"{st.st_mode & 0o7777:04o}")
            elif stat.S_ISREG(st.st_mode):
                files.append((rel, full, f"{st.st_mode & 0o7777:04o}"))
            else:
                have[rel] = ("other", "-", "-")
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(here, d))]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for (rel, _, mode), digest in zip(files, pool.map(lambda job: sha256_file(job[1]), files)):
            have[rel] = ("file", digest, mode)
    added = sorted(set(have) - set(want))
    missing = sorted(set(want) - set(have))
    changed = sorted(p for p in want if p in have and want[p] != have[p])
    print(f"manifest rows {len(want)}, tree entries {len(have)}: added {len(added)}, missing {len(missing)}, changed {len(changed)}")
    for title, names in (("added", added), ("missing", missing), ("changed", changed)):
        for p in names[:20]:
            print(f"  {title}\t{p}")
    return 1 if added or missing or changed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
