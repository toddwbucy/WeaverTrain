"""Run WeaverAgent's own installer code (deploy/runner_tree.py, not edited, loaded
from the path given) on a built tar file and manifest, as a normal user.

    python3 -I check_install.py INSTALLER.py TAR MANIFEST PREFIX

PREFIX is a new folder; PREFIX/lib is made here, 0755. Three steps, each by the
installer's own function: parse_manifest on the manifest, judge_members on the tar
file's member list, then install(...) with owner = this user's uid (the installer's
command line demands root; its function takes the owner). The closure file the
install writes is printed. Needs Python 3.12 or later (tarfile's data filter).
Exit 0 only if all three pass.
"""
import hashlib
import importlib.util
import os
import sys
import tarfile
import time


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main(argv):
    installer, tar, manifest, prefix = argv
    spec = importlib.util.spec_from_file_location("weaveragent_runner_tree", installer)
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    print("installer sha256", sha256_file(installer))
    tar_sha, manifest_sha = sha256_file(tar), sha256_file(manifest)
    print("tar sha256", tar_sha)
    print("manifest sha256", manifest_sha)
    try:
        with open(manifest, "rb") as f:
            rows = rt.parse_manifest(f.read())
        kinds = {k: sum(1 for r in rows.values() if r[0] == k) for k in ("dir", "file", "link")}
        print("parse_manifest: passed,", len(rows), "rows", kinds)
        with tarfile.open(tar, "r:") as archive:
            members = archive.getmembers()
            rt.judge_members(members, rows)
        print("judge_members: passed,", len(members), "members")
        os.makedirs(os.path.join(prefix, "lib"), mode=0o755)
        os.chmod(os.path.join(prefix, "lib"), 0o755)
        start = time.monotonic()
        got = rt.install(os.path.abspath(prefix), tar, tar_sha, manifest, manifest_sha, owner=os.getuid())
        print(f"install: passed in {time.monotonic() - start:.0f} s, answered", got)
    except rt.Refused as refusal:
        print("REFUSED:", refusal)
        return 1
    lib = os.path.join(prefix, "lib")
    print("PREFIX/lib holds", sorted(os.listdir(lib)))
    print("installed manifest sha256", sha256_file(os.path.join(lib, rt.MANIFEST)))
    with open(os.path.join(lib, rt.CLOSURE), encoding="ascii") as f:
        closure = f.read()
    print("closure sha256", hashlib.sha256(closure.encode()).hexdigest(), "rows", closure.count("\n") - 1)
    print("---- closure file ----")
    sys.stdout.write(closure)
    print("---- end ----")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
