"""Lay a built tree from its tar file the way WeaverAgent's installer does in its
steps 1 to 4, with the installer's own functions (deploy/runner_tree.py, not edited,
loaded from the path given), and stop there: no closure file, nothing put in place.
For testing a tree whose install the closure step refuses.

    python3 -I lay_tree.py INSTALLER.py TAR MANIFEST DEST

DEST must not exist. The manifest is parsed (parse_manifest), the tar file's member
list judged (judge_members), the members extracted under the data filter, every
directory set 0755, and the laid tree read again (read_tree) and compared with the
manifest. Needs Python 3.12 or later. Exit 0 only if the laid tree is its manifest.
"""
import importlib.util
import os
import sys
import tarfile


def main(argv):
    installer, tar, manifest, dest = argv
    spec = importlib.util.spec_from_file_location("weaveragent_runner_tree", installer)
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    try:
        with open(manifest, "rb") as f:
            rows = rt.parse_manifest(f.read())
        os.makedirs(dest)
        with tarfile.open(tar, "r:") as archive:
            members = archive.getmembers()
            rt.judge_members(members, rows)
            archive.extractall(dest, members=members, filter="data")
        for path, (kind, _, _) in rows.items():
            if kind == "dir":
                os.chmod(os.path.join(dest, path), 0o755, follow_symlinks=False)
        os.chmod(dest, 0o755)
        found = rt.read_tree(dest, os.getuid())
    except rt.Refused as refusal:
        print("REFUSED:", refusal)
        return 1
    if found != rows:
        differ = sorted(set(found) ^ set(rows)) or sorted(p for p in rows if found[p] != rows[p])
        print(f"the laid tree is not its manifest: {len(differ)} paths, first {differ[0]}")
        return 1
    print(f"laid {len(found)} entries, each its manifest row")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
