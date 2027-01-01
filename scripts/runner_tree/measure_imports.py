"""Time imports with a tree's interpreter, the tree made read-only for the run so
that no .pyc file is written, to compare a tree with .pyc files and one without.

    python3 -I measure_imports.py TREE SCRATCH [MODULE ...]

TREE holds bin/python3.10. SCRATCH is a new or empty folder, the working folder and
HOME of each run. For each module (default: pandas, numpy, matplotlib.pyplot,
sklearn, tensorflow) it runs `bin/python3.10 -I -B -c "import MODULE"`:

- once unmeasured, so that a first-use cache outside the tree (matplotlib's font
  list) is not counted;
- once "cold": after every file of the tree was dropped from the page cache
  (sync, then posix_fadvise DONTNEED on each file, which needs no root). The
  system's own libraries and the folder entries stay cached;
- five times "warm", of which the median is given.

Every directory of the tree is set 0555 for the run and 0755 again after it, also
when the run stops part of the way. For root a mode keeps nothing out, so each
import also runs with -B: it reads the .pyc files that are there and writes none.
The output is one JSON object.
"""
import json
import os
import statistics
import subprocess
import sys
import time

DEFAULT = ("pandas", "numpy", "matplotlib.pyplot", "sklearn", "tensorflow")


def not_read(error):
    raise SystemExit(f"cannot list {error.filename}: {error.strerror}; nothing is measured")


def set_dirs(tree, mode):
    """Every folder that can be listed gets MODE, and then the walk stops if one could not be: the folders are
    set back with this too, and a stop at the first such folder would leave the ones after it as they are."""
    shut = []
    for here, dirs, _ in os.walk(tree, onerror=shut.append):
        os.chmod(here, mode)
    if shut:
        not_read(shut[0])


def drop_cache(tree):
    os.sync()
    for here, _, files in os.walk(tree, onerror=not_read):
        for n in files:
            full = os.path.join(here, n)
            if os.path.islink(full):
                continue
            fd = os.open(full, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def run(tree, scratch, module):
    start = time.perf_counter()
    done = subprocess.run([os.path.join(tree, "bin", "python3.10"), "-I", "-B", "-c", f"import {module}"],
                          cwd=scratch, env={"PATH": "/usr/bin:/bin", "HOME": scratch, "CUDA_VISIBLE_DEVICES": ""},
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    took = time.perf_counter() - start
    if done.returncode != 0:
        raise SystemExit(f"import {module} failed: {done.stderr.decode(errors='replace')[-600:]}")
    return took


def main(argv):
    tree, scratch = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    modules = argv[2:] or DEFAULT
    os.makedirs(scratch, exist_ok=True)
    count = lambda suffix: sum(n.endswith(suffix) for _, _, files in os.walk(tree, onerror=not_read) for n in files)  # noqa: E731
    out = {"pyc_files_before": count(".pyc"), "seconds": {}}
    try:
        set_dirs(tree, 0o555)  # inside the try: a failure part of the way still sets the folders back
        for module in modules:
            run(tree, scratch, module)
            drop_cache(tree)
            cold = run(tree, scratch, module)
            warm = [run(tree, scratch, module) for _ in range(5)]
            out["seconds"][module] = {"cold": round(cold, 3), "warm_median": round(statistics.median(warm), 3),
                                      "warm": [round(w, 3) for w in warm]}
    finally:
        set_dirs(tree, 0o755)
    out["pyc_files_after"] = count(".pyc")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
