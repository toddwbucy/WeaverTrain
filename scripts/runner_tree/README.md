# The runner's interpreter tree: build and checks

These scripts build the tree WeaverAgent's `deploy/runner_tree.py` installs
(weaver-runner-Spec section 3): CPython 3.10.22 from python-build-standalone with the
BigCodeBench evaluation environment's libraries copied in, a manifest, and a plain tar
file. Each script's docstring says what it does. All are standard library only and take
every location as an argument or from the environment.

Python: 3.14 or later for `build_tree.py` (it reads a `.tar.zst`); 3.12 or later for the
scripts that load the installer. Run each with `-I`.

## Inputs

1. From the release `astral-sh/python-build-standalone`, tag `20261009`, each file in
   its own new folder under one download folder `<dl>`:
   - `<dl>/sums/SHA256SUMS`
   - `<dl>/install_only_stripped/cpython-3.10.22+20261009-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz`
   - `<dl>/full/cpython-3.10.22+20261009-x86_64-unknown-linux-gnu-pgo+lto-full.tar.zst`
   (`curl -L -o <name> https://github.com/astral-sh/python-build-standalone/releases/download/20261009/<name>`,
   with `+` written `%2B` in the URL.) The build checks both archives against SHA256SUMS.
2. The evaluation environment's folder `<venv>` (it holds `pyvenv.cfg`), checked first
   with `scripts/codebench/bcb_env.py verify`.
3. The environment's lock file `<lock>` (`envs/codebench-bcb/uv.lock`).
4. For the checks: WeaverAgent's `deploy/runner_tree.py` as `<installer>`.

## Build

```sh
RT_DL=<dl> RT_VENV=<venv> RT_LOCK=<lock> RT_OUT=<out> scripts/runner_tree/run_build.sh \
    --lock-sha256 <the lock's sha256> [--jobs N] [--scan-for <a box path> ...]
```

`<out>` is a new or empty folder. It gets `tree/`, `runner-tree.manifest`,
`runner-tree.tar`, `SHA256SUMS`, `summary.json` and `lists/`. `--jobs` changes the speed
and never the bytes. The build is made to give the same manifest and the same tar file
for any output folder, environment and job count; "The `.pyc` files" below says what
that rests on and how far it is proven.

## Checks

```sh
# The archive against an installed copy of the same interpreter (uv's, say).
python3 -I scripts/runner_tree/compare_base.py <archive.tar.gz> <installed interpreter folder> <report.txt>

# A built tree against its manifest: nothing added, missing or changed.
python3 -I scripts/runner_tree/verify_tree.py <out>/tree <out>/runner-tree.manifest

# WeaverAgent's own parse_manifest, judge_members and install, as a normal user.
python3 -I scripts/runner_tree/check_install.py <installer> <out>/runner-tree.tar <out>/runner-tree.manifest <new prefix>

# Every file the installer's closure step refuses on this box. Changes the copy it is given.
cp -a --reflink=auto <out>/tree <copy>
python3 -I scripts/runner_tree/closure_refusals.py <installer> <copy> <refusals.json>

# The installer's steps 1 to 4 alone: lay the tar file and compare it with the manifest.
python3 -I scripts/runner_tree/lay_tree.py <installer> <out>/runner-tree.tar <out>/runner-tree.manifest <new folder>

# ELF facts: counts, DT_NEEDED names in and out of the tree, the lowest glibc.
python3 -I scripts/runner_tree/elf_facts.py <tree> <facts.json>

# Import times with the tree read-only, to compare a build with --pyc no and one with.
python3 -I scripts/runner_tree/measure_imports.py <tree> <new scratch folder>

# The canonical solutions through WeaverTrain's scorer sandbox with the tree's
# interpreter. From the WeaverTrain repository's root, .env loaded, in a memory-capped unit:
systemd-run --user --wait --pipe --collect -q -p MemoryMax=56G -p MemorySwapMax=0 -p OOMPolicy=continue \
    bash -c 'cd <WeaverTrain> && set -a && . ./.env && set +a && exec .venv/bin/python \
        <scripts>/validate_canonical.py --python <tree>/bin/python3.10 \
        --scratch <a new folder> --baseline <a run>/validate.jsonl --out <rows.jsonl>'

# A tree without changing it: kinds, modes, ELF kinds, names, .pth files.
python3 -I scripts/runner_tree/survey.py <folder>
```

## The `.pyc` files

Step 6 writes a hash-based, unchecked `.pyc` (PEP 552) beside every `.py` file, compiled
by a second copy of the same interpreter, so the runner never compiles on a read-only
tree. `--pyc no` builds the tree without them.

A `.pyc` is the marshal of a code object, and marshal's bytes follow the state of the
process that writes them. A first form of this step ran `compileall`, and its bytes were
not the same on every build: two files changed with the length of the output folder's
path. The step now compiles and writes each file itself. What it does, and what was
measured for each on the build box:

- **It clears CPython's type cache just before it marshals each file.** The cache holds
  the names of attributes looked up since the interpreter started (`_WindowsConsoleIO`
  among them, from the interpreter's own `io.py`), and which names it still holds
  follows the addresses of the process's strings, and so the folder's length and the
  environment's size. A name the cache holds is marshalled with a reference flag that
  it does not get otherwise. Without the clearing, 19 files change. `compileall` has
  no place for the clearing, which is why it is not used.
- **It runs with address randomisation off.** With it on, two files whose frozenset
  constant holds `None` change from run to run, since `None` hashes by its address.
- **It runs with `PYTHONHASHSEED=0`.** Without it, a frozenset of strings is ordered
  by chance.
- Two more are kept without a measurement of their own: the compiling interpreter is a
  separate copy run with `-B`, so it reads and writes no `.pyc` of its own, and the
  sorted file list is cut into fixed chunks of 400, one process per chunk.

`PYC_CHUNK` and the text of `PYC_DRIVER` in `build_tree.py` are part of the tree's
identity: change either and the bytes change.

**How far it is proven:** six builds on one machine and one kernel, in folders from a
short path to one about 200 characters long and eight levels deeper, one with spaces,
with 1 to 16 jobs and one with the environment padded by 2,500 characters, gave one
manifest and one tar file. It is not proven on another machine or kernel; there the two
`None` files may differ.

## Left out, with the reason

Beside what the plan leaves out (pip, the interpreter archive's own setuptools,
`ensurepip`, `idlelib`, `turtledemo`, every `bin/` entry but the interpreter and its two
links, every shipped `__pycache__`), three compiled files are left out by exact path
(`NEEDS_ABSENT_LIBRARY` in `build_tree.py`). Each has a needed name that resolves
nowhere, and the installer refuses a tree in which one needed name does not resolve.

| Left out | Needs | Why it does not resolve |
|---|---|---|
| `lib/python3.10/lib-dynload/_crypt.cpython-310-x86_64-linux-gnu.so` | `libcrypt.so.1` | the run box has no such library |
| `lib/python3.10/site-packages/numba/np/ufunc/tbbpool.cpython-310-x86_64-linux-gnu.so` | `libtbb.so.12` | the run box has no such library |
| `lib/python3.10/site-packages/tensorflow_io_gcs_filesystem/core/python/ops/libtensorflow_io_gcs_filesystem.so` | `libtensorflow_framework.so.2` | its own search path names two folders of its build that the wheel does not hold, and the loader refuses it alone |

None of the three loads where the baseline was scored, so no baseline result rests on
them:

- `import crypt` raises ImportError there, and still does with `_crypt` out.
- numba's TBB threading layer raises ImportError there; numba takes its next layer
  (OpenMP) with and without `tbbpool`.
- No file of the tree needs the tensorflow-io plugin. TensorFlow imports its package
  only when `TF_USE_MODULAR_FILESYSTEM` is set, and `import tensorflow_io_gcs_filesystem`
  by itself fails there too.

The build stops if any of the three paths is not met exactly once.

## Compiled modules that hold a build path

Five distributions of the evaluation environment have no wheel for this interpreter and
are built from source when the environment is made. Two of them compile C code, and
their compiled modules hold the build machine's paths as plain strings (the
interpreter's include folder and the installer's cache folders). They are not search
paths and nothing reads them at run time. The build lists them (`lists/scan.txt`, when
`--scan-for` names the paths) and does not rewrite them. **A tree built this way is not
free of its build machine's paths. Before a tree is published, these modules must be
rebuilt in a neutral folder or rewritten.** The 55 files, all beneath
`lib/python3.10/site-packages/`:

- `Levenshtein/_levenshtein.cpython-310-x86_64-linux-gnu.so`
- `skimage/_shared/fast_exp.cpython-310-x86_64-linux-gnu.so`
- `skimage/_shared/geometry.cpython-310-x86_64-linux-gnu.so`
- `skimage/_shared/interpolation.cpython-310-x86_64-linux-gnu.so`
- `skimage/_shared/transform.cpython-310-x86_64-linux-gnu.so`
- `skimage/draw/_draw.cpython-310-x86_64-linux-gnu.so`
- `skimage/feature/_cascade.cpython-310-x86_64-linux-gnu.so`
- `skimage/feature/_haar.cpython-310-x86_64-linux-gnu.so`
- `skimage/feature/_hessian_det_appx.cpython-310-x86_64-linux-gnu.so`
- `skimage/feature/_hoghistogram.cpython-310-x86_64-linux-gnu.so`
- `skimage/feature/_texture.cpython-310-x86_64-linux-gnu.so`
- `skimage/feature/brief_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/feature/censure_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/feature/corner_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/feature/orb_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/filters/_multiotsu.cpython-310-x86_64-linux-gnu.so`
- `skimage/filters/_sparse_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/filters/rank/bilateral_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/filters/rank/core_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/filters/rank/core_cy_3d.cpython-310-x86_64-linux-gnu.so`
- `skimage/filters/rank/generic_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/filters/rank/percentile_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/future/graph/_ncut_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/graph/_mcp.cpython-310-x86_64-linux-gnu.so`
- `skimage/graph/_spath.cpython-310-x86_64-linux-gnu.so`
- `skimage/graph/heap.cpython-310-x86_64-linux-gnu.so`
- `skimage/io/_plugins/_colormixer.cpython-310-x86_64-linux-gnu.so`
- `skimage/io/_plugins/_histograms.cpython-310-x86_64-linux-gnu.so`
- `skimage/measure/_ccomp.cpython-310-x86_64-linux-gnu.so`
- `skimage/measure/_find_contours_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/measure/_marching_cubes_classic_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/measure/_marching_cubes_lewiner_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/measure/_moments_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/measure/_pnpoly.cpython-310-x86_64-linux-gnu.so`
- `skimage/morphology/_convex_hull.cpython-310-x86_64-linux-gnu.so`
- `skimage/morphology/_extrema_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/morphology/_flood_fill_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/morphology/_greyreconstruct.cpython-310-x86_64-linux-gnu.so`
- `skimage/morphology/_max_tree.cpython-310-x86_64-linux-gnu.so`
- `skimage/morphology/_skeletonize_3d_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/morphology/_skeletonize_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/restoration/_denoise_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/restoration/_nl_means_denoising.cpython-310-x86_64-linux-gnu.so`
- `skimage/restoration/_rolling_ball_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/restoration/_unwrap_1d.cpython-310-x86_64-linux-gnu.so`
- `skimage/restoration/_unwrap_2d.cpython-310-x86_64-linux-gnu.so`
- `skimage/restoration/_unwrap_3d.cpython-310-x86_64-linux-gnu.so`
- `skimage/segmentation/_felzenszwalb_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/segmentation/_quickshift_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/segmentation/_slic.cpython-310-x86_64-linux-gnu.so`
- `skimage/segmentation/_watershed_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/transform/_hough_transform.cpython-310-x86_64-linux-gnu.so`
- `skimage/transform/_radon_transform.cpython-310-x86_64-linux-gnu.so`
- `skimage/transform/_warps_cy.cpython-310-x86_64-linux-gnu.so`
- `skimage/util/_remap.cpython-310-x86_64-linux-gnu.so`
