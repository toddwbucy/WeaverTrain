#!/bin/sh
# Run build_tree.py with every location taken from the environment:
#   RT_DL     the folder of downloads: install_only_stripped/, full/ and sums/, each holding its one file
#   RT_VENV   the evaluation environment's folder
#   RT_LOCK   the environment's uv.lock
#   RT_OUT    a new or empty folder for this build
# Any further argument goes to build_tree.py (for example --pyc no, --scan-for TEXT).
set -eu
here=$(dirname "$0")
tag=20261009
name="cpython-3.10.22+$tag-x86_64-unknown-linux-gnu"
exec python3 -I "$here/build_tree.py" \
    --archive "$RT_DL/install_only_stripped/$name-install_only_stripped.tar.gz" \
    --licenses "$RT_DL/full/$name-pgo+lto-full.tar.zst" \
    --sums "$RT_DL/sums/SHA256SUMS" \
    --venv "$RT_VENV" --lock "$RT_LOCK" --out "$RT_OUT" "$@"
