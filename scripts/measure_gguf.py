"""s80 (docs/granite-q8-measure-brief.md): measure our sealed Granite Q8_0 on CUDA.

The sealed Q8_0 (step one) and the sealed bf16 reference are only read. The CUDA build is
llama.cpp at the step-one commit, with ``NVCC_APPEND_FLAGS`` set for the build command
only (QM-TOOLS). It is not the SPU's build, and every record says so.

Commands (all locations come from .env; every output directory must be new)::

    measure_gguf.py toolchain                # QM-TOOLS: CUDA llama-server and llama-perplexity
    measure_gguf.py seal-reference           # QM-REFERENCE: seal the cross check's bf16 GGUF
    measure_gguf.py fit [--out DIR]          # QM-FIT: largest context per series
    measure_gguf.py speed --run DIR          # QM-SPEED: prefill and decode tokens/s
    measure_gguf.py compare --run DIR        # QM-COMPARE: Q8_0 against bf16, two cards
    measure_gguf.py seal --run DIR           # QM-RECORD: verify, read-only, then the manifest
    measure_gguf.py table --run DIR          # QM-REPORT: fit, speed, then comparison tables

Any failure stops the command and keeps the record with ``status: failed``. Nothing
retries. One command runs on a run at a time, and only from a clean merged commit.

``toolchain`` needs the CUDA toolkit's ``bin`` directory on PATH (it finds ``nvcc`` there
and records only its version). It builds in a new ``build-s80`` directory beside a clean
checkout of the pinned commit in ``src/``, which it clones if it is absent.

``seal-reference`` writes ``manifests/derived/granite-4.2-30b-bf16.json`` into the checkout.
That manifest is committed and merged through a draft PR before ``fit``, which runs, like
every later command, from a clean merged commit that holds it (QM-ORDER).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import tomllib
import urllib.error
from pathlib import Path

import quantize_gguf as qg
from quantize_gguf import QuantizeError, now, require, scrub, scrub_all
from weaver_train import manifest as mf

REPO = qg.REPO
CONFIG = REPO / "config" / "gguf-measure.toml"
RECORD = "measurement.json"
REFERENCE_RECORD = qg.RECORD
TOOL_RECORD = "toolchain-s80.json"
DERIVED = REPO / "manifests" / "derived"
MEASUREMENTS = REPO / "manifests" / "measurements"
OUT_OF_MEMORY = re.compile(r"out of memory|cudaMalloc failed|failed to allocate", re.IGNORECASE)
# Warnings llama.cpp survives; never read as the cause of a failure.
NON_FATAL = re.compile(r"pinned memory", re.IGNORECASE)
# A fatal error line; CUDA prints its cause a few lines above the last one
# ("CUDA error: out of memory" ... "ggml-cuda.cu:NN: CUDA error").
FATAL = re.compile(r"CUDA error|error loading model|failed to (allocate|initiali[sz]e|load|create)|"
                   r"out of memory|cudaMalloc failed|GGML_ASSERT", re.IGNORECASE)
# A backtrace frame ("#3 0x... in ggml_abort () ...") is never the error itself.
FRAME = re.compile(r"^\s*#\d+\s")
FATAL_WINDOW = 8
IDLE_WAIT = 30.0
BIND_FAILED = re.compile(r"couldn't bind|Address already in use", re.IGNORECASE)
BIND_ATTEMPTS = 3
POLL = 0.25
GPU_LOCK = ".gpu.lock"
OFFLOADED = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
BUFFER = re.compile(r"(\w+) (model|KV|compute) buffer size =\s+([\d.]+) MiB")
PERPLEXITY = re.compile(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)")
CCCL_VERSION = re.compile(r"#\s*define\s+CCCL_VERSION\s+(\d+)")
TIMEOUT = {"probe": 1800, "prefill": 7200, "perplexity": 14400, "smi": 60}


def load_config(path: Path = CONFIG) -> dict:
    cfg = tomllib.loads(path.read_text())
    cfg["_sha256"] = mf.sha256_file(path)
    return cfg


# ---------------------------------------------------------------------- toolchain


def cuda_paths(cfg: dict, root: Path) -> dict[str, Path]:
    return {"root": root, "src": root / "src", "build": root / cfg["cuda"]["build_dir"],
            "record": root / TOOL_RECORD, "log": root / f"{cfg['cuda']['build_dir']}.log"}


def source_identity(cfg: dict, src: Path) -> str:
    """QM-TOOLS: the checkout is at the pinned commit, with no change or extra file."""
    rev = qg.run(["git", "-C", src, "rev-parse", "HEAD"]).stdout.strip()
    require(rev == cfg["cuda"]["commit"], f"QM-TOOLS: checkout is at {rev}, not {cfg['cuda']['commit']}")
    # Ignored files too: a reused checkout could hold one the build would read
    # (for example a header found through -include on the source include path).
    status = qg.run(["git", "-C", src, "status", "--porcelain", "--untracked-files=all", "--ignored=matching"],
                    timeout=qg.TIMEOUT["git"]).stdout.splitlines()
    require(not status, f"QM-TOOLS: the checkout has local changes or extra files: {' | '.join(status[:5])}")
    return rev


def cccl_version(nvcc: Path) -> str:
    """The CCCL version the toolkit ships, from its own header (no path is recorded)."""
    root = nvcc.resolve().parent.parent
    for rel in ("targets/x86_64-linux/include/cccl/cuda/std/__cccl/version.h",
                "include/cccl/cuda/std/__cccl/version.h", "include/cuda/std/__cccl/version.h"):
        header = root / rel
        if header.is_file():
            match = CCCL_VERSION.search(header.read_text())
            if match:
                v = int(match.group(1))
                return f"{v // 1000000}.{v // 1000 % 1000}.{v % 1000}"
    raise QuantizeError("QM-TOOLS: cannot find the toolkit's CCCL version header")


def gpu_identity() -> list[str]:
    out = qg.run(["nvidia-smi", "--query-gpu=index,name,pci.bus_id,driver_version,memory.total",
                  "--format=csv,noheader"], env=gpu_env("0,1"), timeout=TIMEOUT["smi"]).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def build_toolchain(cfg: dict, root: Path) -> dict:
    """QM-TOOLS: a new build directory, from a clean checkout at the pin (cloned if absent)."""
    p, c = cuda_paths(cfg, root), cfg["cuda"]
    require(not p["build"].exists(), f"QM-TOOLS: build directory already exists: {p['build'].name}")
    require(not p["record"].exists(), f"QM-TOOLS: toolchain record already exists: {TOOL_RECORD}")
    root.mkdir(parents=True, exist_ok=True)
    if not p["src"].exists():
        qg.run(["git", "clone", "--filter=blob:none", "--no-checkout", c["repository"], p["src"]],
               log=p["log"], timeout=qg.TIMEOUT["git"])
        qg.run(["git", "-C", p["src"], "checkout", "--detach", c["commit"]], log=p["log"],
               timeout=qg.TIMEOUT["git"])
    source_identity(cfg, p["src"])
    nvcc = shutil.which("nvcc")
    host = shutil.which(c["cxx"])
    require(nvcc is not None, "QM-TOOLS: nvcc is not on PATH")
    require(host is not None, f"QM-TOOLS: {c['cxx']} is not on PATH")
    cccl = cccl_version(Path(nvcc))  # before the build, so a missing header costs nothing
    env = qg.cpu_env()
    env.update(CC=c["cc"], CXX=c["cxx"])
    # The recorded nvcc is the one cmake compiles with: named here, not searched for.
    flags = [*c["cmake_flags"], f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCMAKE_CUDA_HOST_COMPILER={host}"]
    qg.run(["cmake", "-S", p["src"], "-B", p["build"], f"-DCMAKE_BUILD_TYPE={c['build_type']}", *flags],
           env=env, log=p["log"], timeout=qg.TIMEOUT["build"])
    # The flag is set for the build command alone: never exported, never in the configure.
    build_env = {**env, "NVCC_APPEND_FLAGS": c["nvcc_append_flags"]}
    qg.run(["cmake", "--build", p["build"], "--config", c["build_type"], "-j", str(os.cpu_count() or 1),
            "--target", *c["targets"]], env=build_env, log=p["log"], timeout=qg.TIMEOUT["build"])
    commit = source_identity(cfg, p["src"])  # again after the build: nothing written to the source
    record = {
        "repository": c["repository"], "commit": commit, "tag": c["tag"],
        "build_dir": c["build_dir"], "build_type": c["build_type"], "cmake_flags": c["cmake_flags"],
        "cuda_host_compiler": c["cxx"], "nvcc_append_flags": c["nvcc_append_flags"],
        "targets": c["targets"], "binaries": qg.binary_hashes(p["build"], c["targets"]),
        "nvcc": [line for line in qg.run([nvcc, "--version"]).stdout.splitlines() if "release" in line],
        "cccl": cccl,
        "cc": qg.run([c["cc"], "--version"]).stdout.splitlines()[0],
        "cxx": qg.run([c["cxx"], "--version"]).stdout.splitlines()[0],
        "cmake": qg.run(["cmake", "--version"]).stdout.splitlines()[0],
        "gpus": gpu_identity(),
        "server_version": qg.run([p["build"] / "bin" / "llama-server", "--version"],
                                 env=gpu_env("0,1")).stdout.strip().splitlines()[-2:],
        "caveat": cfg["caveat"], "config_sha256": cfg["_sha256"], "created_at": now(),
    }
    record = scrub_all(record)
    p["record"].write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def verify_toolchain(cfg: dict, root: Path) -> dict:
    """QM-TOOLS: the build on disk still matches its record and the pins."""
    p = cuda_paths(cfg, root)
    require(p["record"].is_file(), "QM-TOOLS: no toolchain record; run the toolchain command")
    record = json.loads(p["record"].read_text())
    require(source_identity(cfg, p["src"]) == record["commit"], "QM-TOOLS: checkout differs from the record")
    require(qg.binary_hashes(p["build"], record["targets"]) == record["binaries"],
            "QM-TOOLS: built binaries differ from the toolchain record")
    record["record_sha256"] = mf.sha256_file(p["record"])
    return record


def cmd_toolchain(cfg, args) -> int:
    qg.clean_commit()
    record = build_toolchain(cfg, qg.env_dir("WEAVER_TRAIN_GGUF_CUDA_TOOLCHAIN"))
    print(json.dumps({k: record[k] for k in ("commit", "cccl", "nvcc", "binaries", "gpus")}, indent=2))
    return 0


# ---------------------------------------------------------------------- sealed inputs


def sealed_dir(name: str) -> tuple[Path, mf.TreeManifest]:
    """QM-INPUT: a sealed derived artifact, verified file by file against its manifest."""
    path = DERIVED / f"{name}.json"
    require(path.is_file(), f"QM-INPUT: no sealed manifest {path.relative_to(REPO)}")
    manifest = mf.load_tree(path)
    directory = qg.env_dir("WEAVER_TRAIN_DERIVED_STORE") / manifest.local_dir_name
    mf.require_tree(manifest, directory)
    return directory, manifest


def sealed_gguf(name: str) -> dict:
    """QM-INPUT: a sealed GGUF before it is read: every file's full hash (sealed_dir), and
    no write bit on its files or its directory, as step one's reverify_input checked."""
    directory, manifest = sealed_dir(name)
    writable = qg.writable_paths(directory)
    if directory.stat().st_mode & 0o222:
        writable.insert(0, ".")
    require(not writable, f"QM-INPUT: {name} is writable: {', '.join(writable[:5])}")
    record = qg.load_record(directory)
    require(record.get("status") == "completed", f"QM-INPUT: {name} is not sealed as completed")
    ggufs = [f for f in manifest.files if f.path.endswith(".gguf")]
    require(len(ggufs) == 1, f"QM-INPUT: {name} must hold exactly one GGUF file")
    return {"name": name, "tree_hash": manifest.tree_hash, "file": ggufs[0].path,
            "sha256": ggufs[0].sha256, "path": directory / ggufs[0].path, "record": record}


def public(entry: dict) -> dict:
    return {k: entry[k] for k in ("name", "tree_hash", "file", "sha256")}


# ---------------------------------------------------------------------- seal-reference


def reference_paths(cfg: dict) -> tuple[Path, Path, Path]:
    out = DERIVED / f"{cfg['reference']}.json"
    return out, out.with_name(f".{out.name}.partial"), REPO / "manifests" / "retired" / out.name


def cmd_seal_reference(cfg, args) -> int:
    out, partial, retired = reference_paths(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    with qg.run_lock(out.parent, "the derived manifests"):
        partial.unlink(missing_ok=True)
        return seal_reference(cfg, args, out, partial, retired)


def seal_reference(cfg, args, out: Path, partial: Path, retired: Path) -> int:
    """QM-REFERENCE: the cross check's bf16 file, checked, then sealed in its own directory."""
    commit = qg.clean_commit()
    require(not out.exists(), f"QM-REFERENCE: {out.relative_to(REPO)} exists; already sealed")
    require(not retired.exists(), f"QM-REFERENCE: {retired.relative_to(REPO)} exists; retired")
    qcfg = qg.load_config()
    q8_dir, q8_manifest = sealed_dir(cfg["q8"])
    q8 = qg.load_record(q8_dir)
    cross = q8["steps"].get("cross") or {}
    require(q8.get("status") == "completed", "QM-REFERENCE: the Q8_0 run is not sealed")
    require(cross.get("status") == "completed" and cross.get("identical") is True,
            "QM-REFERENCE: the Q8_0 run's cross check did not complete with identical tensors")
    want = cross.get("bf16_sha256")
    require(mf._is_hex(want, 64), "QM-REFERENCE: the Q8_0 record has no bf16 sha256")
    store = qg.env_dir("WEAVER_TRAIN_DERIVED_STORE")
    source = Path(args.file) if args.file else store / f"{q8_dir.name}-cross" / cfg["reference_file"]
    require(source.is_file() and not source.is_symlink(), f"QM-REFERENCE: no file {source.name}")
    require(source.name == cfg["reference_file"], f"QM-REFERENCE: expected {cfg['reference_file']}")
    target_dir = store / cfg["reference"]
    require(not target_dir.exists(), f"QM-REFERENCE: directory exists: {target_dir.name}")
    model_dir = Path(args.model_dir) if args.model_dir else (
        qg.env_dir("WEAVER_TRAIN_MODEL_STORE") / mf.load_tree(REPO / "manifests" / "models" /
                                                             f"{qcfg['model']}.json").local_dir_name)
    require(qg.model_identity(qcfg, model_dir)["tree_hash"] == q8["input"]["tree_hash"],
            "QM-REFERENCE: the reference tree differs from the Q8_0 run's input")
    have = mf.sha256_file(source)
    require(have == want, f"QM-REFERENCE: {source.name} sha256 {have} != the Q8_0 record's {want}")

    target_dir.mkdir(parents=True)
    target = target_dir / cfg["reference_file"]
    try:
        os.link(source, target)  # same store: no second copy of 58 GB
        linked = True
    except OSError:
        shutil.copyfile(source, target)
        linked = False
    require(linked or mf.sha256_file(target) == want, "QM-REFERENCE: the copied file differs")

    root = qg.env_dir("WEAVER_TRAIN_GGUF_TOOLCHAIN")
    tool = qg.verify_toolchain(qcfg, root)
    require(tool["record_sha256"] == q8["toolchain"]["record_sha256"],
            "QM-REFERENCE: the CPU toolchain differs from the one that made the file")
    result = qg.run_gguf_check(root, target, model_dir, target_dir / "check.json")
    expect = {**qcfg, "expect": {**qcfg["expect"], "file_type": cfg["reference_file_type"]}}
    problems = [scrub(x) for x in qg.check_structure(expect, result, model_dir, types=("BF16", "F32"))]
    require(not problems, f"QM-REFERENCE: {' | '.join(problems[:5])}")

    record = {"schema": mf.DERIVED_SCHEMA, "engine": cfg["engine"], "kind": "gguf-model",
              "name": cfg["reference"], "input": q8["input"], "converter": q8["converter"],
              "toolchain": q8["toolchain"], "spu": q8["spu"], "config_sha256": cfg["_sha256"],
              "commit": commit, "created_at": now(), "status": "completed", "completed_at": now(),
              "steps": {
                  "convert": {"status": "completed", "outtype": "bf16",
                              "output": {"file": target.name, "sha256": want,
                                         "size": target.stat().st_size},
                              # A hard link: the cross work file is the same inode, made
                              # read-only with it.
                              "link": {"linked": linked, "nlink": target.stat().st_nlink,
                                       "source_dir": source.parent.name},
                              "made_by": {"name": cfg["q8"], "tree_hash": q8_manifest.tree_hash,
                                          "step": "cross", "ended_at": cross.get("ended_at")}},
                  "structure": {"status": "completed", "checked": result.get("checked"),
                                "types": result.get("types"), "problems": [],
                                "result_sha256": mf.sha256_file(target_dir / "check.json")}}}
    qg.save_record(target_dir, record)
    m = mf.build_tree(target_dir, "derived", cfg["reference"],
                      source={"engine": cfg["engine"], "input_tree_hash": q8["input"]["tree_hash"],
                              "converter_commit": q8["converter"]["commit"],
                              "made_by_tree_hash": q8_manifest.tree_hash},
                      local_dir_name=target_dir.name)
    require(next(f.sha256 for f in m.files if f.path == target.name) == want,
            "QM-REFERENCE: the sealed file changed")
    for path in target_dir.rglob("*"):
        path.chmod(path.stat().st_mode & ~0o222)
    target_dir.chmod(target_dir.stat().st_mode & ~0o222)
    m.save(partial)
    partial.replace(out)
    print(f"sealed reference: tree {m.tree_hash}, file {want}, {'linked' if linked else 'copied'}")
    return 0


# ---------------------------------------------------------------------- servers


def gpu_env(devices: str) -> dict:
    env = {k: os.environ[k] for k in qg.SUBPROCESS_ENV if k in os.environ}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=devices)
    return env


def server_command(cfg: dict, build: Path, gguf: Path, context: int, layout: str, port: int) -> list:
    return [build / "bin" / "llama-server", "-m", gguf, "--host", "127.0.0.1", "--port", str(port),
            "-c", str(context), *cfg["server"]["flags"], *cfg["layouts"][layout]["flags"]]


def terminating_text(text: str) -> str:
    """The fatal error of an instance: the last fatal line and the few lines before it.
    A backtrace printed after the error does not push it out, and the warnings llama.cpp
    survives (a failed pinned host buffer falls back to pageable memory) are left out."""
    lines = [line for line in text.splitlines() if not NON_FATAL.search(line) and not FRAME.match(line)]
    last = max((i for i, line in enumerate(lines) if FATAL.search(line)), default=None)
    return "" if last is None else "\n".join(lines[max(0, last - FATAL_WINDOW):last + 1])


def log_facts(text: str) -> dict:
    """Offload count and buffer sizes from the server's own log lines, and whether its
    terminating error is a memory failure."""
    offloaded = OFFLOADED.findall(text)
    buffers: dict[str, float] = {}
    for device, kind, mib in BUFFER.findall(text):
        buffers[f"{device} {kind}"] = buffers.get(f"{device} {kind}", 0.0) + float(mib)
    return {"offloaded": [list(map(int, o)) for o in offloaded], "buffers_mib": buffers,
            "out_of_memory": bool(OUT_OF_MEMORY.search(terminating_text(text)))}


def smi(args: list[str]) -> list[str]:
    out = qg.run(["nvidia-smi", *args, "--format=csv,noheader"], env=gpu_env("0,1"),
                 timeout=TIMEOUT["smi"]).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def gpu_memory(devices: str) -> list[str]:
    """Memory in use on the series' own GPUs (nvidia-smi ignores CUDA_VISIBLE_DEVICES, so
    it is told the indices; NVML's order is PCI bus order, as CUDA_DEVICE_ORDER here)."""
    return smi(["-i", devices, "--query-gpu=index,memory.used,memory.total"])


def gpus_idle(cfg: dict, wait: float | None = None) -> dict:
    """Before every server start: no compute process on GPUs 0 and 1, and each card's
    memory in use under the floor. A server just stopped may take a moment to leave the
    cards, so the check polls for up to ``wait`` seconds. Cards still busy then stop the
    run; a busy card is never a "no"."""
    wait = IDLE_WAIT if wait is None else wait
    t0 = time.monotonic()
    while True:
        apps = smi(["-i", "0,1", "--query-compute-apps=pid,process_name,used_memory"])
        memory = smi(["-i", "0,1", "--query-gpu=index,memory.used"])
        used = {line.split(",")[0].strip(): float(line.split(",")[1].split()[0]) for line in memory}
        idle = not apps and len(used) == 2 and all(v < cfg["server"]["idle_mib"] for v in used.values())
        if idle or time.monotonic() - t0 >= wait:
            break
        time.sleep(1)
    seen = {"at": now(), "compute_apps": len(apps), "memory_used_mib": used,
            "waited_seconds": round(time.monotonic() - t0, 1)}
    require(idle,
            f"QM-SERVER: GPUs 0 and 1 are not idle ({len(apps)} compute processes, memory used {used} MiB); "
            "the run stops")
    return seen


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def die_with_parent() -> None:
    """In the child, before exec: the kernel kills the server if this process dies, by any
    signal, so a killed command never leaves a server holding the cards."""
    import ctypes

    PR_SET_PDEATHSIG = 1
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)


def stop_on_signals() -> None:
    """SIGTERM and SIGHUP end the command through SystemExit, so every finally runs and
    each server is stopped (a closed terminal, `timeout` or `kill`)."""
    def handler(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGHUP, handler)


class ServerFailed(QuantizeError):
    def __init__(self, reason: str, facts: dict):
        super().__init__(reason)
        self.facts = facts
        self.out_of_memory = facts["out_of_memory"]


def launch(cfg: dict, build: Path, gguf: Path, context: int, layout: str, log: Path):
    """Start one server on a port that is free when checked."""
    for _ in range(BIND_ATTEMPTS):
        port = qg.free_port()
        if port_in_use(port):  # taken since it was chosen: choose again
            continue
        start = log.stat().st_size if log.exists() else 0
        with open(log, "a") as out:
            out.write(f"\n=== {now()} context {context} layout {layout} file {gguf.name}\n")
            out.flush()
            proc = subprocess.Popen([str(c) for c in server_command(cfg, build, gguf, context, layout, port)],
                                    env=gpu_env(cfg["layouts"][layout]["devices"]), stdout=out,
                                    stderr=subprocess.STDOUT, start_new_session=True,
                                    preexec_fn=die_with_parent)
        return proc, port, start
    raise QuantizeError(f"QM-SERVER: no free port after {BIND_ATTEMPTS} attempts")


def stop(proc) -> None:
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


@contextlib.contextmanager
def server(cfg: dict, build: Path, gguf: Path, context: int, layout: str, log: Path):
    """QM-SERVER: one server, every layer on the GPUs, started only on idle cards. A load
    or request failure raises ServerFailed, with the log's facts and whether its
    terminating error is a memory failure."""
    idle = gpus_idle(cfg)
    proc, port, start = launch(cfg, build, gguf, context, layout, log)
    base = f"http://127.0.0.1:{port}"
    binds = 1

    def text() -> str:
        with open(log, errors="replace") as f:
            f.seek(start)
            return f.read()

    def failed(reason: str):
        facts = {**log_facts(text()), "idle_before": idle}
        with contextlib.suppress(QuantizeError):
            facts["gpu_memory"] = gpu_memory(cfg["layouts"][layout]["devices"])
        return ServerFailed(reason, facts)

    t0 = time.monotonic()
    try:
        while True:
            if proc.poll() is not None:
                # A port taken between the check and the bind is not the server's failure:
                # start again on a new port, a bounded number of times.
                if BIND_FAILED.search(text()) and binds < BIND_ATTEMPTS:
                    binds += 1
                    proc, port, start = launch(cfg, build, gguf, context, layout, log)
                    base = f"http://127.0.0.1:{port}"
                    t0 = time.monotonic()
                    continue
                raise failed(f"llama-server exited with {proc.returncode} during load")
            try:
                if qg.http_json(f"{base}/health", timeout=5).get("status") == "ok":
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            if time.monotonic() - t0 > TIMEOUT["probe"]:
                raise failed("llama-server did not become ready")
            time.sleep(POLL)
        facts = log_facts(text())
        layers = facts["offloaded"]
        require(layers and layers[-1][0] == layers[-1][1],
                f"QM-SERVER: not every layer is on the GPUs: {layers}")

        def request(payload: dict, timeout: float) -> dict:
            try:
                return qg.http_json(f"{base}/completion", payload, timeout=timeout)
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError) as e:
                time.sleep(2)  # let a crashing server finish its log
                raise failed(f"request failed: {type(e).__name__}") from e

        yield {"base": base, "ready_seconds": round(time.monotonic() - t0, 1), "facts": facts,
               "idle_before": idle, "request": request,
               "memory": lambda: gpu_memory(cfg["layouts"][layout]["devices"])}
    finally:
        stop(proc)


@contextlib.contextmanager
def gpu_lock():
    """One GPU command at a time on this machine, across run directories."""
    store = qg.env_dir("WEAVER_TRAIN_MEASURE_STORE")
    store.mkdir(parents=True, exist_ok=True)
    fd = os.open(store / GPU_LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise QuantizeError("QM-SERVER: another measurement holds the GPUs; one at a time") from e
        yield
    finally:
        os.close(fd)


def completion(prompt: list[int], n_predict: int, *, n_probs: int = 0, ignore_eos: bool = False) -> dict:
    return {"prompt": prompt, "n_predict": n_predict, "samplers": ["top_k"], "top_k": 1,
            "n_probs": n_probs, "return_tokens": True, "cache_prompt": False, "seed": 0,
            "ignore_eos": ignore_eos}


# ---------------------------------------------------------------------- text


def fixed_text(cfg: dict) -> tuple[str, dict]:
    """QM-TEXT: the repository's own documents at the run commit, joined in order."""
    parts, files = [], {}
    for rel in cfg["text"]["files"]:
        path = REPO / rel
        require(path.is_file(), f"QM-TEXT: missing {rel}")
        files[rel] = mf.sha256_file(path)
        parts.append(path.read_text())
    text = "\n\n".join(parts)
    return text, {"files": files, "sha256": hashlib.sha256(text.encode()).hexdigest()}


def text_ids(model_dir: Path, text: str) -> list[int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def filler(ids: list[int], n: int) -> list[int]:
    """n tokens of the fixed text, repeated from its start when the window is longer."""
    require(ids, "QM-TEXT: the fixed text has no tokens")
    return (ids * (n // len(ids) + 1))[:n]


# ---------------------------------------------------------------------- the run


def new_record(cfg: dict, tool: dict, inputs: dict, text: dict, commit: dict) -> dict:
    return {"schema": mf.MEASURE_SCHEMA, "engine": cfg["engine"], "kind": "gguf-measurement",
            "name": cfg["name"], "inputs": {k: public(v) for k, v in inputs.items()},
            "toolchain": {"commit": tool["commit"], "record_sha256": tool["record_sha256"],
                          "record": scrub_all({k: v for k, v in tool.items() if k != "record_sha256"})},
            "caveat": cfg["caveat"], "text": text, "config_sha256": cfg["_sha256"],
            "commit": commit, "created_at": now(), "steps": {}, "status": "started"}


def save_record(run_dir: Path, record: dict) -> None:
    mf.validate_measure_record(record)
    tmp = run_dir / f"{RECORD}.tmp"
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(run_dir / RECORD)


def load_record(run_dir: Path) -> dict:
    record = json.loads((run_dir / RECORD).read_text())
    mf.validate_measure_record(record)
    return record


@contextlib.contextmanager
def step(run_dir: Path, record: dict, name: str):
    """Record a step's start, result and any failure, then re-raise the failure."""
    require(record.get("status") == "started", f"this run is {record.get('status')}; it takes no further steps")
    if name in record["steps"]:
        raise QuantizeError(f"step {name} already {record['steps'][name].get('status')}; it is not retried")
    entry = {"status": "started", "started_at": now()}
    record["steps"][name] = entry
    save_record(run_dir, record)
    try:
        yield entry
    except Exception as e:
        entry.update(status="failed", error=scrub(f"{type(e).__name__}: {e}"), ended_at=now())
        record["status"] = "failed"
        save_record(run_dir, record)
        raise
    entry.update(status="completed", ended_at=now())
    save_record(run_dir, record)


def gather(cfg: dict) -> tuple[Path, dict, dict, Path]:
    root = qg.env_dir("WEAVER_TRAIN_GGUF_CUDA_TOOLCHAIN")
    tool = verify_toolchain(cfg, root)
    names = [line.split(",")[1].strip() for line in gpu_identity() if line.split(",")[0].strip() in ("0", "1")]
    require(names == [cfg["cuda"]["gpu_name"]] * 2, f"QM-SERVER: GPUs 0 and 1 are {names}, not two "
            f"{cfg['cuda']['gpu_name']}")
    inputs = {"q8": sealed_gguf(cfg["q8"]), "reference": sealed_gguf(cfg["reference"])}
    require(inputs["q8"]["record"]["input"] == inputs["reference"]["record"]["input"],
            "QM-INPUT: the Q8_0 and the bf16 reference come from different inputs")
    model_dir = tokenizer_dir(inputs["q8"]["record"]["input"]["tree_hash"])
    return cuda_paths(cfg, root)["build"], tool, inputs, model_dir


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
                   "merges.txt", "chat_template.jinja", "config.json")


def tokenizer_dir(tree_hash: str) -> Path:
    """QM-TEXT: the reference tree supplies only its tokenizer here. Its file set and sizes
    are checked against the manifest, and the tokenizer files are hashed (the weights are
    not read, so they are not hashed again on every command)."""
    qcfg = qg.load_config()
    manifest = mf.load_tree(REPO / "manifests" / "models" / f"{qcfg['model']}.json")
    require(manifest.tree_hash == tree_hash, "QM-INPUT: the model manifest is not the Q8_0 run's input")
    model_dir = qg.env_dir("WEAVER_TRAIN_MODEL_STORE") / manifest.local_dir_name
    wanted = [f.path for f in manifest.files if f.path in TOKENIZER_FILES]
    require("tokenizer.json" in wanted, "QM-INPUT: the model manifest lists no tokenizer.json")
    problems = mf.verify_tree(manifest, model_dir, paths=wanted)
    require(not problems, f"QM-INPUT: reference tree: {' | '.join(problems[:5])}")
    return model_dir


def run_context(cfg: dict, args) -> tuple[Path, dict, dict, Path, dict]:
    run_dir = Path(args.run)
    record = load_record(run_dir)
    require(record["status"] == "started", f"this run is {record['status']}; it takes no further steps")
    require(record["commit"] == qg.clean_commit(), "QM-ORDER: this checkout is not the run's commit")
    build, tool, inputs, model_dir = gather(cfg)
    require(tool["record_sha256"] == record["toolchain"]["record_sha256"],
            "QM-TOOLS: the toolchain record changed since the run started")
    require({k: public(v) for k, v in inputs.items()} == record["inputs"], "QM-INPUT: inputs changed")
    text, ident = fixed_text(cfg)
    require(ident == record["text"]["identity"], "QM-TEXT: the fixed text changed")
    return run_dir, record, inputs, build, {"text": text, "model_dir": model_dir}


def text_tokens(run_dir: Path, record: dict) -> list[int]:
    path = run_dir / "text-ids.json"
    require(mf.sha256_file(path) == record["text"]["ids_sha256"], "QM-TEXT: token file changed")
    return json.loads(path.read_text())


# ---------------------------------------------------------------------- fit


def grid(cfg: dict) -> list[int]:
    f = cfg["fit"]
    require((f["max"] - f["start"]) % f["step"] == 0, "QM-FIT: max is not on the grid")
    return list(range(f["start"], f["max"] + 1, f["step"]))


def search(sizes: list[int], probe) -> tuple[int | None, list[int]]:
    """Largest size for which probe(size) is True: the maximum first, then bisection
    between the largest pass and the smallest failure. Returns (size or None, probed)."""
    probed = []

    def ok(i: int) -> bool:
        probed.append(sizes[i])
        return probe(sizes[i])

    if ok(len(sizes) - 1):
        return sizes[-1], probed
    if not ok(0):
        return None, probed
    lo, hi = 0, len(sizes) - 1  # lo passes, hi fails
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return sizes[lo], probed


def fit_series(cfg: dict, build: Path, gguf: Path, layout: str, ids: list[int], log: Path,
               row: dict, save) -> None:
    """QM-FIT for one series. ``row`` lives in the record: each probe, the found size and
    the confirmation are written to it, and saved, as they happen, so a stop keeps all
    that was measured."""
    row.update(probes=[], max_context=None, confirm=None)

    def probe(size: int) -> bool:
        entry = {"context": size}
        row["probes"].append(entry)
        try:
            with server(cfg, build, gguf, size, layout, log) as s:
                entry["idle_before"] = s["idle_before"]
                n = min(cfg["fit"]["probe_tokens"], size - 1)
                s["request"](completion(filler(ids, n), 1), TIMEOUT["probe"])
                entry.update(ok=True, buffers_mib=s["facts"]["buffers_mib"], gpu_memory=s["memory"]())
        except ServerFailed as e:
            entry.update(ok=False, reason=str(e), out_of_memory=e.out_of_memory,
                         buffers_mib=e.facts["buffers_mib"], gpu_memory=e.facts.get("gpu_memory"),
                         idle_before=e.facts["idle_before"])
            save()
            require(e.out_of_memory, f"QM-FIT: a probe at {size} failed for a reason other than memory: {e}")
        save()
        return entry["ok"]

    best, _ = search(grid(cfg), probe)
    require(best is not None, f"QM-FIT: even {cfg['fit']['start']} tokens do not fit")
    row["max_context"] = best
    row["confirm"] = {"context": best, "status": "started"}
    save()
    # Confirm: one prefill that fills the found window. A failure here fails the step,
    # with the result as it stands.
    try:
        with server(cfg, build, gguf, best, layout, log) as s:
            row["confirm"]["idle_before"] = s["idle_before"]
            t0 = time.monotonic()
            resp = s["request"](completion(filler(ids, best - 8), 8, ignore_eos=True), TIMEOUT["prefill"])
            row["confirm"].update(prompt_tokens=(resp.get("timings") or {}).get("prompt_n"),
                                  seconds=round(time.monotonic() - t0, 1), gpu_memory=s["memory"]())
    except ServerFailed as e:
        row["confirm"].update(status="failed", reason=str(e), out_of_memory=e.out_of_memory,
                              buffers_mib=e.facts["buffers_mib"], gpu_memory=e.facts.get("gpu_memory"))
        save()
        raise
    ok = row["confirm"]["prompt_tokens"] == best - 8
    row["confirm"]["status"] = "completed" if ok else "failed"
    save()
    require(ok, f"QM-FIT: the confirming prefill ran {row['confirm']['prompt_tokens']} tokens, not {best - 8}")


def cmd_fit(cfg, args) -> int:
    commit = qg.clean_commit()
    build, tool, inputs, model_dir = gather(cfg)
    store = qg.env_dir("WEAVER_TRAIN_MEASURE_STORE")
    if args.out:
        run_dir = Path(args.out)
    else:
        n = 1
        while (store / f"{cfg['name']}-run{n}").exists():
            n += 1
        run_dir = store / f"{cfg['name']}-run{n}"
    require(not run_dir.exists(), f"QM-RECORD: run directory exists: {run_dir.name}")
    run_dir.mkdir(parents=True)
    with qg.run_lock(run_dir):
        text, ident = fixed_text(cfg)
        ids = text_ids(model_dir, text)
        (run_dir / "text-ids.json").write_text(json.dumps(ids) + "\n")
        info = {"identity": ident, "tokens": len(ids), "ids_sha256": mf.sha256_file(run_dir / "text-ids.json"),
                "note": "windows longer than the text repeat it from its start"}
        record = new_record(cfg, tool, inputs, info, commit)
        save_record(run_dir, record)
        log = run_dir / "server-fit.log"
        with gpu_lock(), step(run_dir, record, "fit") as entry:
            entry["series"] = {}
            try:
                for s in cfg["series"]:
                    entry["series"][s["name"]] = {}
                    fit_series(cfg, build, inputs[s["input"]]["path"], s["layout"], ids, log,
                               entry["series"][s["name"]], lambda: save_record(run_dir, record))
            finally:
                if log.exists():
                    entry["log_sha256"] = mf.sha256_file(log)
    print(json.dumps({k: v["max_context"] for k, v in entry["series"].items()}, indent=2))
    return 0


# ---------------------------------------------------------------------- speed


def summary(values: list[float]) -> dict:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def speed_contexts(cfg: dict, max_context: int) -> list[int]:
    return sorted({c for c in cfg["speed"]["contexts"] if c <= max_context} | {max_context})


def speed_point(cfg: dict, build: Path, gguf: Path, layout: str, context: int, ids: list[int],
                log: Path) -> dict:
    """QM-SPEED at one size: the full window, every repeat, measured by the server."""
    sp = cfg["speed"]
    with server(cfg, build, gguf, context, layout, log) as srv:
        timings = []
        for _ in range(sp["repeats"]):
            resp = srv["request"](completion(filler(ids, context - sp["n_predict"]), sp["n_predict"],
                                             ignore_eos=True), TIMEOUT["prefill"])
            t = resp.get("timings") or {}
            require(t.get("predicted_n") == sp["n_predict"],
                    f"QM-SPEED: {t.get('predicted_n')} tokens generated, not {sp['n_predict']}")
            # The whole prompt, every repeat: no cache may serve part of it.
            require(t.get("prompt_n") == context - sp["n_predict"],
                    f"QM-SPEED: {t.get('prompt_n')} prompt tokens evaluated, not {context - sp['n_predict']}")
            timings.append(t)
    return {"context": context, "repeats": len(timings), "idle_before": srv["idle_before"],
            "prefill_tok_s": summary([t["prompt_per_second"] for t in timings]),
            "decode_tok_s": summary([t["predicted_per_second"] for t in timings]), "timings": timings}


@qg.locked
def cmd_speed(cfg, args) -> int:
    run_dir, record, inputs, build, ctx = run_context(cfg, args)
    require(record["steps"].get("fit", {}).get("status") == "completed", "QM-SPEED: run fit first")
    ids = text_tokens(run_dir, record)
    log = run_dir / "server-speed.log"
    with gpu_lock(), step(run_dir, record, "speed") as entry:
        entry["series"] = {}
        try:
            for s in cfg["series"]:
                rows = entry["series"][s["name"]] = []
                for context in speed_contexts(cfg, record["steps"]["fit"]["series"][s["name"]]["max_context"]):
                    rows.append(speed_point(cfg, build, inputs[s["input"]]["path"], s["layout"], context, ids, log))
                    save_record(run_dir, record)
        finally:
            if log.exists():
                entry["log_sha256"] = mf.sha256_file(log)
    print(table(record))
    return 0


# ---------------------------------------------------------------------- compare


def compare_rows(a: dict, b: dict) -> dict:
    """Free greedy runs of two files from the same tokens: where they part, and how alike
    their top candidates are until then."""
    ta, tb = a["tokens"], b["tokens"]
    first = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y),
                 None if len(ta) == len(tb) else min(len(ta), len(tb)))
    upto = len(ta) if first is None else first
    overlaps = [len({e[0] for e in a["top"][i]} & {e[0] for e in b["top"][i]}) / max(1, len(a["top"][i]))
                for i in range(min(upto, len(a["top"]), len(b["top"])))]
    row = {"identical": first is None and len(ta) == len(tb), "first_divergence": first,
           "tokens": [len(ta), len(tb)],
           "top5_overlap_before": round(sum(overlaps) / len(overlaps), 4) if overlaps else None}
    if first is not None and first < min(len(a["top"]), len(b["top"])):
        row["at_divergence"] = {"q8": a["top"][first][:2], "bf16": b["top"][first][:2]}
    return row


def greedy(srv: dict, ids: list[int], n_predict: int, n_probs: int) -> dict:
    resp = srv["request"](completion(ids, n_predict, n_probs=n_probs), TIMEOUT["prefill"])
    probs = resp.get("completion_probabilities") or []
    tokens = resp.get("tokens") or [p["id"] for p in probs]
    # As step one's load_problems: a top list at every position, each exactly n_probs long.
    require(tokens and len(probs) == len(tokens),
            f"QM-COMPARE: {len(probs)} probability lists for {len(tokens)} tokens")
    short = [i for i, p in enumerate(probs) if len(qg.top_entries(p)) != n_probs]
    require(not short, f"QM-COMPARE: not {n_probs} top entries at positions {short[:5]}")
    return {"tokens": tokens,
            "top": [[[e["id"], e.get("logprob")] for e in qg.top_entries(p)] for p in probs],
            "content": resp.get("content", "")}


def perplexity(cfg: dict, build: Path, gguf: Path, text_file: Path, log: Path) -> dict:
    c = cfg["compare"]
    layout = cfg["layouts"][c["layout"]]
    cmd = [build / "bin" / "llama-perplexity", "-m", gguf, "-f", text_file, "-c", str(c["perplexity_context"]),
           *cfg["perplexity"]["flags"], *layout["flags"]]
    idle = gpus_idle(cfg)
    proc = qg.run(cmd, env=gpu_env(layout["devices"]), log=log, timeout=TIMEOUT["perplexity"])
    match = PERPLEXITY.search(proc.stdout)
    require(match is not None, "QM-COMPARE: llama-perplexity gave no final estimate")
    facts = log_facts(proc.stdout)
    require(facts["offloaded"] and facts["offloaded"][-1][0] == facts["offloaded"][-1][1],
            "QM-SERVER: llama-perplexity did not put every layer on the GPUs")
    return {"ppl": float(match.group(1)), "error": float(match.group(2)), "context": c["perplexity_context"],
            "idle_before": idle}


@qg.locked
def cmd_compare(cfg, args) -> int:
    run_dir, record, inputs, build, ctx = run_context(cfg, args)
    c = cfg["compare"]
    fits = record["steps"].get("fit", {}).get("series", {})
    require(record["steps"].get("fit", {}).get("status") == "completed", "QM-COMPARE: run fit first")
    for s in cfg["series"]:
        if s["layout"] == c["layout"]:
            require(fits[s["name"]]["max_context"] >= c["long_context"],
                    f"QM-COMPARE: {s['name']} does not fit {c['long_context']} tokens")
    ids = text_tokens(run_dir, record)
    prompts = qg.render_prompts(ctx["model_dir"], qg.load_config()["load"]["prompts"])
    long_ids = filler(ids, c["long_context"] - c["n_predict"])
    text_file = run_dir / "text.txt"
    log = run_dir / "server-compare.log"
    with gpu_lock(), step(run_dir, record, "compare") as entry:
        text_file.write_text(ctx["text"])
        require(mf.sha256_file(text_file) == record["text"]["identity"]["sha256"], "QM-TEXT: text differs")
        runs = {}
        for key in ("q8", "reference"):
            with server(cfg, build, inputs[key]["path"], c["long_context"], c["layout"], log) as srv:
                runs[key] = {"prompts": [greedy(srv, p["ids"], c["n_predict"], c["n_probs"]) for p in prompts],
                             "long": greedy(srv, long_ids, c["n_predict"], c["n_probs"])}
        rows = [{"prompt": p["prompt"], **compare_rows(a, b)}
                for p, a, b in zip(prompts, runs["q8"]["prompts"], runs["reference"]["prompts"])]
        rows.append({"prompt": f"fixed text, {c['long_context']} tokens", **compare_rows(runs["q8"]["long"],
                                                                                         runs["reference"]["long"])})
        ppl = {key: perplexity(cfg, build, inputs[key]["path"], text_file, run_dir / f"perplexity-{key}.log")
               for key in ("q8", "reference")}
        (run_dir / "compare.json").write_text(json.dumps({"rows": rows, "runs": runs, "perplexity": ppl},
                                                         indent=2) + "\n")
        entry.update(rows=rows, perplexity=ppl, result_sha256=mf.sha256_file(run_dir / "compare.json"),
                     log_sha256=mf.sha256_file(log), text_sha256=mf.sha256_file(text_file),
                     perplexity_logs={k: mf.sha256_file(run_dir / f"perplexity-{k}.log") for k in ppl})
    print(table(record))
    return 0


# ---------------------------------------------------------------------- seal and table


def named_files(record: dict) -> dict[str, str | None]:
    steps = record["steps"]
    named = {RECORD: None, "text-ids.json": record["text"]["ids_sha256"]}
    for name, log in (("fit", "server-fit.log"), ("speed", "server-speed.log"), ("compare", "server-compare.log")):
        if "log_sha256" in steps.get(name, {}):
            named[log] = steps[name]["log_sha256"]
    if "compare" in steps:
        named["compare.json"] = steps["compare"]["result_sha256"]
        named["text.txt"] = steps["compare"]["text_sha256"]
        for key, digest in steps["compare"]["perplexity_logs"].items():
            named[f"perplexity-{key}.log"] = digest
    return named


def sealed_problems(record: dict, run_dir: Path) -> list[str]:
    named = named_files(record)
    present = set(mf.list_tree(run_dir))
    problems = [f"file not named by the record: {n}" for n in sorted(present - set(named))]
    problems += [f"file named by the record is missing: {n}" for n in sorted(set(named) - present)]
    problems += [f"file changed after its step: {n}" for n, d in sorted(named.items())
                 if d is not None and n in present and mf.sha256_file(run_dir / n) != d]
    return problems


def cmd_seal(cfg, args) -> int:
    out = MEASUREMENTS / f"{cfg['name']}.json"
    partial = out.with_name(f".{out.name}.partial")
    run_dir = Path(args.run)
    require(run_dir.is_dir(), f"no run directory: {run_dir.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with qg.run_lock(out.parent, "the measurement manifests"), qg.run_lock(run_dir):
        partial.unlink(missing_ok=True)
        require(not out.exists(), f"QM-RECORD: {out.relative_to(REPO)} exists; already sealed")
        record = load_record(run_dir)
        require(record["commit"] == qg.clean_commit(), "QM-ORDER: this checkout is not the run's commit")
        require(record["status"] in ("started", "completed"), "QM-RECORD: a failed run is not sealed")
        # QM-INPUT before this command too: the inputs and the build the run measured.
        _, tool, inputs, _ = gather(cfg)
        require({k: public(v) for k, v in inputs.items()} == record["inputs"], "QM-INPUT: inputs changed")
        require(tool["record_sha256"] == record["toolchain"]["record_sha256"],
                "QM-TOOLS: the toolchain record changed since the run started")
        for name in ("fit", "speed", "compare"):
            require(record["steps"].get(name, {}).get("status") == "completed", f"QM-RECORD: step {name} incomplete")
        problems = sealed_problems(record, run_dir)
        require(not problems, f"QM-RECORD: {' | '.join(problems[:5])}")
        if record["status"] == "started":
            record.update(status="completed", completed_at=now())
            save_record(run_dir, record)
        m = mf.build_tree(run_dir, "measurement", cfg["name"],
                          source={"engine": cfg["engine"], "caveat": cfg["caveat"],
                                  "inputs": {k: v["tree_hash"] for k, v in record["inputs"].items()},
                                  "toolchain_commit": record["toolchain"]["commit"]},
                          local_dir_name=run_dir.name)
        for path in run_dir.rglob("*"):
            path.chmod(path.stat().st_mode & ~0o222)
        run_dir.chmod(run_dir.stat().st_mode & ~0o222)
        m.save(partial)
        partial.replace(out)
    print(f"sealed measurement: tree {m.tree_hash}")
    return 0


def table(record: dict) -> str:
    """QM-REPORT: fit first, then speed, then the comparison."""
    steps = record["steps"]
    lines = [f"Caveat: {record['caveat']}.", ""]
    fit = steps.get("fit", {}).get("series", {})
    if fit:
        lines += ["| Series | Largest context | Probes | Confirming prefill (s) |", "|---|---|---|---|"]
        for k, v in fit.items():
            best = v.get("max_context")
            confirm = v.get("confirm") or {}
            done = confirm.get("seconds") if confirm.get("status") == "completed" else confirm.get("status", "none")
            lines.append(f"| {k} | {'none' if best is None else f'{best:,}'} | {len(v.get('probes', []))} | {done} |")
        lines.append("")
    speed = steps.get("speed", {}).get("series", {})
    if speed:
        lines += ["| Series | Context | Prefill tok/s (median, min-max) | Decode tok/s (median, min-max) |",
                  "|---|---|---|---|"]
        for k, rows in speed.items():
            for r in rows:
                p, d = r["prefill_tok_s"], r["decode_tok_s"]
                lines.append(f"| {k} | {r['context']:,} | {p['median']:.1f} ({p['min']:.1f}-{p['max']:.1f}) | "
                             f"{d['median']:.2f} ({d['min']:.2f}-{d['max']:.2f}) |")
        lines.append("")
    compare = steps.get("compare", {})
    if compare.get("rows"):
        lines += ["| Prompt | Same tokens | First divergence | Top-5 overlap before |", "|---|---|---|---|"]
        lines += [f"| {r['prompt']} | {'yes' if r['identical'] else 'no'} | {r['first_divergence']} | "
                  f"{r['top5_overlap_before']} |" for r in compare["rows"]]
        lines.append("")
        lines += ["| File | Perplexity (context 4,096) |", "|---|---|"]
        lines += [f"| {k} | {v['ppl']:.4f} +/- {v['error']:.4f} |" for k, v in compare["perplexity"].items()]
    return "\n".join(lines)


def cmd_table(cfg, args) -> int:
    print(table(load_record(Path(args.run))))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="measure_gguf.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("toolchain")
    r = sub.add_parser("seal-reference")
    r.add_argument("--file", help="the bf16 GGUF (default: the Q8_0 run's cross work directory)")
    r.add_argument("--model-dir")
    f = sub.add_parser("fit")
    f.add_argument("--out", help="new run directory (default: a new one in WEAVER_TRAIN_MEASURE_STORE)")
    for name in ("speed", "compare", "seal", "table"):
        sub.add_parser(name).add_argument("--run", required=True)
    a = ap.parse_args(argv)
    stop_on_signals()
    cfg = load_config()
    handler = {"toolchain": cmd_toolchain, "seal-reference": cmd_seal_reference, "fit": cmd_fit,
               "speed": cmd_speed, "compare": cmd_compare, "seal": cmd_seal, "table": cmd_table}[a.cmd]
    try:
        return handler(cfg, a)
    except (QuantizeError, mf.ManifestError) as e:
        print(f"stopped: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
