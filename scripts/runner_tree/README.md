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
RT_DL=<dl> RT_VENV=<venv> RT_LOCK=<lock> RT_OUT=<out> scripts/run_build.sh \
    --lock-sha256 <the lock's sha256> [--jobs N] [--scan-for <a box path> ...]
```

`<out>` is a new or empty folder. It gets `tree/`, `runner-tree.manifest`,
`runner-tree.tar`, `SHA256SUMS`, `summary.json` and `lists/`. `--jobs` changes the speed
and never the bytes. Two runs into two folders give the same manifest and the same tar
file, byte for byte.

## Checks

```sh
# The archive against an installed copy of the same interpreter (uv's, say).
python3 -I scripts/compare_base.py <archive.tar.gz> <installed interpreter folder> <report.txt>

# A built tree against its manifest: nothing added, missing or changed.
python3 -I scripts/verify_tree.py <out>/tree <out>/runner-tree.manifest

# WeaverAgent's own parse_manifest, judge_members and install, as a normal user.
python3 -I scripts/check_install.py <installer> <out>/runner-tree.tar <out>/runner-tree.manifest <new prefix>

# Every file the installer's closure step refuses on this box. Changes the copy it is given.
cp -a --reflink=auto <out>/tree <copy>
python3 -I scripts/closure_refusals.py <installer> <copy> <refusals.json>

# The installer's steps 1 to 4 alone: lay the tar file and compare it with the manifest.
python3 -I scripts/lay_tree.py <installer> <out>/runner-tree.tar <out>/runner-tree.manifest <new folder>

# ELF facts: counts, DT_NEEDED names in and out of the tree, the lowest glibc.
python3 -I scripts/elf_facts.py <tree> <facts.json>

# Import times with the tree read-only, to compare a build with --pyc no and one with.
python3 -I scripts/measure_imports.py <tree> <new scratch folder>

# The canonical solutions through WeaverTrain's scorer sandbox with the tree's
# interpreter. From the WeaverTrain repository's root, .env loaded, in a memory-capped unit:
systemd-run --user --wait --pipe --collect -q -p MemoryMax=56G -p MemorySwapMax=0 -p OOMPolicy=continue \
    bash -c 'cd <WeaverTrain> && set -a && . ./.env && set +a && exec .venv/bin/python \
        <scripts>/validate_canonical.py --python <tree>/bin/python3.10 \
        --scratch <a new folder> --baseline <a run>/validate.jsonl --out <rows.jsonl>'

# A tree without changing it: kinds, modes, ELF kinds, names, .pth files.
python3 -I scripts/survey.py <folder>
```
