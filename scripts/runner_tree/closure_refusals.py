"""List every ELF file of a tree for which WeaverAgent's installer refuses the
install on this box at its closure step, and why, by running the installer's own
compute_closure (deploy/runner_tree.py, not edited, loaded from the path given) again
and again on a THROWAWAY COPY of the tree:

    python3 -I closure_refusals.py INSTALLER.py TREE_COPY [OUT.json]

compute_closure stops at its first refusal, "FILE needs NAME, which does not resolve
on this box". Each refusal is recorded and then stepped over, so that the walk can go
on to the next one:

- where a file called NAME stands somewhere in the tree, its folder is added to the
  `defaults` argument of compute_closure (the folders that stand in for the loader's
  default folders). Nothing is deleted, so no file that needs FILE refuses after it;
- where no file of the tree is called NAME (a library this box lacks, or a name the
  walk reads another way than the loader), FILE is deleted from TREE_COPY.

So TREE_COPY is changed: give it a copy made for this. The closure printed last is
the installer's own text for the relaxed walk. It is NOT a closure an install wrote:
it shows which files outside the tree the walk reaches once the refusals are stepped
over.
"""
import importlib.util
import json
import os
import sys


def not_read(error):
    raise SystemExit(f"cannot list {error.filename}: {error.strerror}; no closure")


def main(argv):
    installer, tree = argv[0], os.path.abspath(argv[1])
    spec = importlib.util.spec_from_file_location("weaveragent_runner_tree", installer)
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    finals = ("/opt/weaver/lib/" + rt.TREE,)
    where = {}
    for here, _, files in os.walk(tree, onerror=not_read):
        for n in files:
            where.setdefault(n, []).append(here)
    machine = 62
    defaults, refusals = list(rt.DEFAULT_DIRS[machine]), []
    while True:
        try:
            closure = rt.compute_closure(tree, finals, defaults=tuple(defaults))
            break
        except rt.Refused as refusal:
            text = str(refusal)
            if " needs " not in text or not text.endswith(", which does not resolve on this box"):
                print("REFUSED another way:", text)
                return 1
            rel, name = text[:-len(", which does not resolve on this box")].split(" needs ", 1)
            folders = [f for f in where.get(name, []) if f not in defaults]
            if folders:
                kind = "in-tree"
                defaults.extend(folders)
            else:
                kind = "dollar-or-slash" if ("$" in name or "/" in name) else "not-on-this-box"
                os.unlink(os.path.join(tree, rel))
            refusals.append({"file": rel, "needs": name, "kind": kind,
                             "stands_in": [os.path.relpath(f, tree) for f in where.get(name, [])]})
            print(f"REFUSED ({kind}): {rel} needs {name}", flush=True)
    print(f"{len(refusals)} refusals:", {k: sum(1 for r in refusals if r["kind"] == k)
                                         for k in ("in-tree", "dollar-or-slash", "not-on-this-box")})
    print("---- the relaxed walk's closure (not an install's) ----")
    sys.stdout.write(closure)
    if len(argv) > 2:
        with open(argv[2], "w", encoding="ascii") as f:
            json.dump({"refusals": refusals, "relaxed_closure": closure,
                       "folders_added_to_defaults": [os.path.relpath(f, tree) for f in defaults[len(rt.DEFAULT_DIRS[machine]):]]},
                      f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
