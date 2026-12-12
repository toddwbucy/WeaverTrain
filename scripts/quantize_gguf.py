"""Q8 step one (docs/granite-q8-brief.md): our own Granite Q8_0 GGUF and its checks.

The converter is llama.cpp's own ``convert_hf_to_gguf.py`` at the commit the SPU loads
(``config/gguf-q8.toml``). It runs in its own environment, built here from that
commit's requirements; the llama.cpp CPU binaries are built from the same commit.
Nothing in this file loads the reference model except ``agree``, which uses the
``python-hf`` loader for the separate agreement table.

Commands (all locations come from .env; every output directory must be new)::

    quantize_gguf.py toolchain                 # Q8-TOOLS: clone, environments, CPU build
    quantize_gguf.py convert [--out DIR]       # Q8-INPUT, Q8-SIGN, Q8-CONVERT
    quantize_gguf.py check --run DIR           # Q8-CHECK and Q8-LOAD (CPU only)
    quantize_gguf.py agree --run DIR           # Q8-AGREE (python-hf bf16, GPUs)
    quantize_gguf.py cross --run DIR [--work DIR]  # Q8-CROSS (bf16, then llama-quantize)
    quantize_gguf.py seal --run DIR            # verify, read-only, then the manifest

Any failure stops the command and keeps the record with ``status: failed``.
Nothing retries, changes the output type or skips a tensor. One command runs on a run at
a time (a lock on the run directory), and only from a clean commit merged into main.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from weaver_train import manifest as mf

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config" / "gguf-q8.toml"
CHECKER = REPO / "scripts" / "gguf_check.py"
RECORD = "provenance.json"
CONVERTER_FILES = ("convert_hf_to_gguf.py", "convert_lora_to_gguf.py")
# Q8-CONVERT fails closed: a converter output line passes only in one of these forms.
LOGGER_LINE = re.compile(r"^(INFO|DEBUG):[\w.\-]+:")
PROGRESS_BAR = re.compile(r"^[\w .\-]+:\s+\d{1,3}%\|[^|]*\| \S+/\S+ \[[^\]]*\]\s*$")
TEMPLATE_ECHO = "INFO:gguf.vocab:Setting chat_template to "
# A level marker or a Python warning or exception anywhere in a line stops it.
LEVEL_MARKER = re.compile(r"\b(WARNING|ERROR|CRITICAL):")
PY_WARNING = re.compile(r"\b\w*(Warning|Error|Exception):")
# Generous limits per kind of subprocess; a hung child is a failure (seconds).
TIMEOUT = {"git": 3600, "pip": 7200, "build": 14400, "short": 600, "sign": 7200,
           "convert": 43200, "check": 43200, "quantize": 21600}


class QuantizeError(Exception):
    """A Q8 step-one rule failed. The procedure stops."""


def scrub(text: str) -> str:
    """Replace absolute paths so a record never carries a box path (Q8-RECORD)."""
    return mf.ABSOLUTE_PATH.sub("<path>", text)


def scrub_all(value):
    """scrub() every string in a JSON-like value."""
    if isinstance(value, dict):
        return {k: scrub_all(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_all(v) for v in value]
    return scrub(value) if isinstance(value, str) else value


def require(condition, reason: str) -> None:
    if not condition:
        raise QuantizeError(reason)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_config(path: Path = CONFIG) -> dict:
    cfg = tomllib.loads(path.read_text())
    cfg["_sha256"] = mf.sha256_file(path)
    return cfg


def env_dir(var: str) -> Path:
    value = os.environ.get(var)
    require(bool(value), f"{var} is not set (see .env.example)")
    return Path(value)


def run(cmd: list, *, cwd=None, env=None, log: Path | None = None, check=True,
        timeout: float = TIMEOUT["short"]) -> subprocess.CompletedProcess:
    """Run a command; keep its combined output in ``log`` when given. A timeout is a failure."""
    try:
        proc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, text=True, timeout=timeout,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired as e:
        if log is not None and e.output:
            with open(log, "a") as f:
                f.write(e.output if isinstance(e.output, str) else e.output.decode(errors="replace"))
        raise QuantizeError(f"command timed out after {timeout:g} s: {Path(str(cmd[0])).name}") from e
    if log is not None:
        with open(log, "a") as f:
            f.write(proc.stdout)
    if check and proc.returncode != 0:
        tail = proc.stdout.strip().splitlines()[-5:]
        raise QuantizeError(f"command failed ({proc.returncode}): {Path(str(cmd[0])).name} ... "
                            f"{' | '.join(tail)}")
    return proc


SUBPROCESS_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "USER", "UV_CACHE_DIR")


def cpu_env() -> dict:
    """A minimal, explicit subprocess environment, with no GPU visible.

    Nothing else is inherited, so a variable set elsewhere in the process (for example
    by a download tool) cannot change or add warnings to the converter's output.
    """
    env = {k: os.environ[k] for k in SUBPROCESS_ENV if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1")
    return env


# ---------------------------------------------------------------------- toolchain


def tool_paths(root: Path) -> dict[str, Path]:
    return {"root": root, "src": root / "llama.cpp", "build": root / "build",
            "convert_venv": root / "venv-convert", "signing_venv": root / "venv-signing",
            "record": root / "toolchain.json", "log": root / "toolchain.log"}


def venv_python(venv: Path) -> Path:
    return venv / "bin" / "python"


def converter_identity(src: Path, cfg: dict) -> dict:
    """Q8-TOOLS: commit, clean state and file hashes of the converter checkout."""
    rev = run(["git", "-C", src, "rev-parse", "HEAD"]).stdout.strip()
    require(rev == cfg["converter"]["commit"],
            f"Q8-TOOLS: converter checkout is at {rev}, not {cfg['converter']['commit']}")
    # The converter runs as a script from this checkout, so its directory is first on
    # sys.path: an untracked or ignored file there could shadow a pinned package. Only
    # Python's own __pycache__ folders are allowed.
    status = run(["git", "-C", src, "status", "--porcelain", "--untracked-files=all",
                  "--ignored=matching"], timeout=TIMEOUT["git"]).stdout.splitlines()
    extra = [line for line in status
             if not (line.startswith("!! ") and "__pycache__/" in f"/{line[3:]}")]
    require(not extra, f"Q8-TOOLS: converter checkout has local changes or extra files: "
            f"{' | '.join(extra[:5])}")
    gguf_py = mf.build_tree(src / "gguf-py", "derived", "gguf-py")
    return {"repository": cfg["converter"]["repository"], "commit": rev, "tag": cfg["converter"]["tag"],
            "files": {name: mf.sha256_file(src / name) for name in CONVERTER_FILES},
            "requirements": {cfg["converter"]["requirements"]:
                             mf.sha256_file(src / cfg["converter"]["requirements"])},
            "gguf_py_tree_hash": gguf_py.tree_hash}


def freeze(venv: Path) -> list[str]:
    out = run([venv_python(venv), "-m", "pip", "freeze", "--all"]).stdout
    return sorted(line for line in out.splitlines() if line.strip())


def binary_hashes(build: Path, targets: list[str]) -> dict[str, str]:
    out = {}
    for name in targets:
        path = build / "bin" / name
        require(path.is_file(), f"Q8-TOOLS: built binary missing: {name}")
        out[name] = mf.sha256_file(path)
    return out


def prepare_toolchain(cfg: dict, root: Path) -> dict:
    """Q8-TOOLS: a fresh clone, two environments and a CPU build at the pinned commit."""
    p = tool_paths(root)
    require(not root.exists(), f"Q8-TOOLS: toolchain directory already exists: {root.name}")
    root.mkdir(parents=True)
    log = p["log"]
    conv, build = cfg["converter"], cfg["build"]
    run(["git", "clone", "--filter=blob:none", "--no-checkout", conv["repository"], p["src"]], log=log,
        timeout=TIMEOUT["git"])
    run(["git", "-C", p["src"], "checkout", "--detach", conv["commit"]], log=log, timeout=TIMEOUT["git"])

    # The requirements file is written for pip (extra index URLs, best match across them),
    # so pip installs it, as upstream documents. uv only provides the interpreter.
    run(["uv", "venv", "--seed", "--python", conv["python"], p["convert_venv"]], log=log, timeout=TIMEOUT["pip"])
    py = venv_python(p["convert_venv"])
    run([py, "-m", "pip", "install", "--no-input", "-r", p["src"] / conv["requirements"]], log=log,
        timeout=TIMEOUT["pip"])
    run([py, "-m", "pip", "install", "--no-input", "--no-deps", p["src"] / "gguf-py"], log=log,
        timeout=TIMEOUT["pip"])
    run(["uv", "venv", "--seed", "--python", conv["python"], p["signing_venv"]], log=log, timeout=TIMEOUT["pip"])
    run([venv_python(p["signing_venv"]), "-m", "pip", "install", "--no-input", cfg["signing"]["package"],
         *cfg["signing"]["extra_packages"]], log=log, timeout=TIMEOUT["pip"])

    env = cpu_env()
    env.update(CC=build["cc"], CXX=build["cxx"])
    run(["cmake", "-S", p["src"], "-B", p["build"], f"-DCMAKE_BUILD_TYPE={build['build_type']}",
         *build["cmake_flags"]], env=env, log=log, timeout=TIMEOUT["build"])
    jobs = str(os.cpu_count() or 1)
    run(["cmake", "--build", p["build"], "--config", build["build_type"], "-j", jobs,
         "--target", *build["targets"]], env=env, log=log, timeout=TIMEOUT["build"])

    # The checkout's identity is taken after the installs and the build, so the record and
    # every later check see the same tree (and any byproduct in it is caught here, once).
    identity = converter_identity(p["src"], cfg)
    record = {
        "converter": identity,
        "convert_environment": freeze(p["convert_venv"]),
        "signing_environment": freeze(p["signing_venv"]),
        "build": {"cmake_flags": build["cmake_flags"], "build_type": build["build_type"],
                  "targets": build["targets"], "binaries": binary_hashes(p["build"], build["targets"]),
                  "cc": run([build["cc"], "--version"]).stdout.splitlines()[0],
                  "cxx": run([build["cxx"], "--version"]).stdout.splitlines()[0],
                  "cmake": run(["cmake", "--version"]).stdout.splitlines()[0],
                  "server_version": run([p["build"] / "bin" / "llama-server", "--version"],
                                        env=cpu_env()).stdout.strip().splitlines()[-2:]},
        "python": run([py, "--version"]).stdout.strip(),
        "config_sha256": cfg["_sha256"], "created_at": now(),
    }
    p["record"].write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def verify_toolchain(cfg: dict, root: Path) -> dict:
    """Q8-TOOLS: the toolchain on disk still matches its record and the pins."""
    p = tool_paths(root)
    require(p["record"].is_file(), "Q8-TOOLS: no toolchain record; run the toolchain command")
    record = json.loads(p["record"].read_text())
    require(converter_identity(p["src"], cfg) == record["converter"],
            "Q8-TOOLS: converter files differ from the toolchain record")
    require(freeze(p["convert_venv"]) == record["convert_environment"],
            "Q8-TOOLS: converter environment differs from the toolchain record")
    require(freeze(p["signing_venv"]) == record["signing_environment"],
            "Q8-TOOLS: signing environment differs from the toolchain record")
    require(binary_hashes(p["build"], record["build"]["targets"]) == record["build"]["binaries"],
            "Q8-TOOLS: built binaries differ from the toolchain record")
    record["record_sha256"] = mf.sha256_file(p["record"])
    return record


# ---------------------------------------------------------------------- signature


def signature_command(cfg: dict, root: Path, model_dir: Path) -> list:
    """The verifier, isolated (-I): neither the working directory nor the model tree is on
    its import path, so no file in the tree can stand in for the pinned package."""
    sign = cfg["signing"]
    require(bool(sign.get("identity")),
            "Q8-SIGN: no signer identity is pinned in config/gguf-q8.toml (open operator ruling)")
    cmd = [venv_python(tool_paths(root)["signing_venv"]), "-I", "-m", "model_signing", "verify", "sigstore",
           "--signature", model_dir / "model.sig"]
    for path in sign["ignore_paths"]:
        cmd += ["--ignore-paths", model_dir / path]
    return cmd + ["--identity", sign["identity"], "--identity_provider", sign["identity_provider"], model_dir]


def model_source(cfg: dict) -> dict:
    """The reference tree's repository and revision, from its committed manifest."""
    return mf.load_tree(REPO / "manifests" / "models" / f"{cfg['model']}.json").source


def verify_signature(cfg: dict, root: Path, model_dir: Path, log: Path) -> dict:
    """Q8-SIGN: model-signing against the pinned IBM identity. Stops on any failure.

    The identity is trusted only for the pinned repository and revision.
    """
    sign = cfg["signing"]
    model_dir = model_dir.resolve()  # the verifier runs from a neutral directory
    source = model_source(cfg)
    require(source.get("repo_id") == sign.get("repository") and
            source.get("revision") == sign.get("revision"),
            f"Q8-SIGN: the signer is pinned for {sign.get('repository')}@{sign.get('revision')}, "
            f"not {source.get('repo_id')}@{source.get('revision')}")
    cmd = signature_command(cfg, root, model_dir)
    with tempfile.TemporaryDirectory(prefix="q8-sign-") as neutral:  # never the model tree
        proc = run(cmd, cwd=neutral, env=cpu_env(), log=log, check=False, timeout=TIMEOUT["sign"])
    result = {"tool": cfg["signing"]["package"], "extra_packages": cfg["signing"]["extra_packages"],
              "command": ["<signing-python>", *[str(c).replace(str(model_dir), "<model>") for c in cmd[1:]]],
              "repository": sign["repository"], "revision": sign["revision"],
              "identity": cfg["signing"]["identity"],
              "identity_provider": cfg["signing"]["identity_provider"],
              "ignore_paths": cfg["signing"]["ignore_paths"],
              "signature_sha256": mf.sha256_file(model_dir / "model.sig"),
              "returncode": proc.returncode, "verified": proc.returncode == 0,
              "output_tail": [scrub(line) for line in proc.stdout.strip().splitlines()[-3:]]}
    if log.is_file():
        result["log_sha256"] = mf.sha256_file(log)
    require(result["verified"], f"Q8-SIGN: model.sig did not verify: {' | '.join(result['output_tail'])}")
    return result


# ---------------------------------------------------------------------- conversion


def log_lines(text: str) -> list[str]:
    """The raw output lines: split at every newline and carriage return, nothing stripped,
    blank lines kept, so the exact-text rules see exactly what the converter wrote."""
    return re.split(r"\r\n|\n|\r", text)


def exempt_at(lines: list[str], i: int, allowed: list[dict]) -> bool:
    """An allowed entry matches line i exactly and the line after it exactly."""
    nxt = lines[i + 1] if i + 1 < len(lines) else None
    return any(lines[i] == a["line"] and nxt == a["next"] for a in allowed)


def template_lines(lines: list[str], template: str | None) -> set[int]:
    """The lines of the converter's echo of the chat template, if they equal the reference
    template line for line. Any other continuation lines stay unexplained and stop."""
    if not template:
        return set()
    want = template.split("\n")
    out = set()
    for i, line in enumerate(lines):
        if line.startswith(TEMPLATE_ECHO):
            echo = [line[len(TEMPLATE_ECHO):], *lines[i + 1:i + len(want)]]
            if echo == want:
                out.update(range(i + 1, i + len(want)))
    return out


def stopping_lines(text: str, allowed: list[dict], template: str | None = None) -> list[str]:
    """Q8-CONVERT, fail closed: every line that is not a logger line at INFO or DEBUG, a
    progress bar, a blank line or the reference template's echo stops the procedure, and
    so does any line with a level marker or a Python warning or exception in it, unless an
    allowed entry exempts it by its exact text and the exact line after it."""
    lines = log_lines(text)
    echo = template_lines(lines, template)
    out = []
    for i, line in enumerate(lines):
        if i in echo or exempt_at(lines, i, allowed):
            continue
        known = not line.strip() or LOGGER_LINE.match(line) or PROGRESS_BAR.match(line)
        if (not known or LEVEL_MARKER.search(line) or PY_WARNING.search(line)
                or line.startswith("Traceback")):
            out.append(line)
    return out


def exempted_lines(text: str, allowed: list[dict]) -> list[str]:
    lines = log_lines(text)
    return [line for i, line in enumerate(lines) if exempt_at(lines, i, allowed)]


def run_converter(cfg: dict, root: Path, model_dir: Path, out_file: Path, outtype: str,
                  log: Path) -> dict:
    """Run convert_hf_to_gguf.py once. Return timing, the stopping lines and the output hash."""
    p = tool_paths(root)
    require(not out_file.exists(), f"Q8-CONVERT: output exists: {out_file.name}")
    cmd = [venv_python(p["convert_venv"]), p["src"] / "convert_hf_to_gguf.py", model_dir,
           "--outtype", outtype, "--outfile", out_file]
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.monotonic()
    proc = run(cmd, env=cpu_env(), log=log, check=False, timeout=TIMEOUT["convert"])
    wall = time.monotonic() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    allowed = list(cfg["converter"]["allowed_warnings"])
    result = {"argv": ["<convert-python>", "convert_hf_to_gguf.py", "<model>", "--outtype", outtype,
                       "--outfile", out_file.name],
              "returncode": proc.returncode, "wall_seconds": round(wall, 1),
              "user_seconds": round(after.ru_utime - before.ru_utime, 1),
              "peak_rss_kib": after.ru_maxrss,
              "allowed_warnings": allowed,
              "allowed_seen": exempted_lines(proc.stdout, allowed),
              "stopping_lines": [scrub(line) for line in
                                 stopping_lines(proc.stdout, allowed, reference_template_text(model_dir))],
              "log_sha256": mf.sha256_file(log)}
    if out_file.is_file():
        result["output"] = {"file": out_file.name, "size": out_file.stat().st_size,
                            "sha256": mf.sha256_file(out_file)}
    return result


# ---------------------------------------------------------------------- records


def model_identity(cfg: dict, model_dir: Path) -> dict:
    manifest_path = REPO / "manifests" / "models" / f"{cfg['model']}.json"
    m = mf.load_tree(manifest_path)
    tree = mf.require_tree(m, model_dir)
    return {"name": m.name, "tree_hash": tree, "manifest_sha256": mf.sha256_file(manifest_path),
            "repo_id": m.source.get("repo_id"), "revision": m.source.get("revision")}


def new_record(cfg: dict, tool: dict, source: dict) -> dict:
    return {"schema": mf.DERIVED_SCHEMA, "engine": cfg["engine"], "kind": "gguf-model",
            "name": cfg["name"], "input": source, "converter": tool["converter"],
            "toolchain": {"record_sha256": tool["record_sha256"], "build": tool["build"],
                          "python": tool["python"],
                          # Q8-TOOLS: the whole toolchain record, freezes included, sealed
                          # with the run, so it outlives the toolchain directory.
                          "record": scrub_all({k: v for k, v in tool.items() if k != "record_sha256"})},
            "spu": dict(cfg["spu"]), "config_sha256": cfg["_sha256"],
            "commit": mf.git_commit(REPO), "created_at": now(), "steps": {}, "status": "started"}


def save_record(run_dir: Path, record: dict) -> None:
    mf.validate_derived_record(record)
    tmp = run_dir / f"{RECORD}.tmp"
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(run_dir / RECORD)


def load_record(run_dir: Path) -> dict:
    record = json.loads((run_dir / RECORD).read_text())
    mf.validate_derived_record(record)
    return record


def gguf_file(record: dict, run_dir: Path) -> Path:
    convert = record["steps"].get("convert") or {}
    require(convert.get("status") == "completed", "the convert step has not completed")
    path = run_dir / convert["output"]["file"]
    require(mf.sha256_file(path) == convert["output"]["sha256"], "Q8-CHECK: the GGUF file changed")
    return path


@contextlib.contextmanager
def step(run_dir: Path, record: dict, name: str):
    """Record a step's start, result and any failure, then re-raise the failure."""
    require(record.get("status") != "failed",
            f"this run has a failed step; it is not retried (start a new run directory)")
    require(record.get("status") != "completed", "this run is sealed; it takes no further steps")
    require(name not in record["steps"] or record["steps"][name].get("status") == "skipped",
            f"step {name} already {record['steps'].get(name, {}).get('status')} in this run; it is not retried")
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


@contextlib.contextmanager
def run_lock(run_dir: Path, holder: str = "this run"):
    """One command per run at a time: an exclusive lock on the run directory itself, held
    for the whole command. A second command on the run stops at once."""
    fd = os.open(run_dir, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise QuantizeError(f"another command holds {holder}; one command at a time") from e
        yield
    finally:
        os.close(fd)


def locked(command):
    """Run a command on --run under the run's lock; the record is read inside the lock."""
    def wrapper(cfg, args):
        run_dir = Path(args.run)
        require(run_dir.is_dir(), f"no run directory: {run_dir.name}")
        with run_lock(run_dir):
            return command(cfg, args)
    wrapper.__name__ = command.__name__
    wrapper.__doc__ = command.__doc__
    return wrapper


def clean_commit() -> dict:
    """Q8-ORDER: a clean checkout whose commit is merged (reachable from origin/main)."""
    commit = mf.git_commit(REPO)
    require(isinstance(commit.get("rev"), str) and commit.get("dirty") is False,
            "Q8-ORDER: procedures run only from a known clean commit")
    merged = subprocess.run(["git", "merge-base", "--is-ancestor", "HEAD", "origin/main"], cwd=REPO,
                            capture_output=True, text=True, timeout=TIMEOUT["short"])
    require(merged.returncode in (0, 1),
            f"Q8-ORDER: cannot tell whether this commit is merged: {scrub(merged.stderr.strip())}")
    require(merged.returncode == 0, "Q8-ORDER: procedures run only from a merged commit (in origin/main)")
    return {**commit, "merged": True}


# ---------------------------------------------------------------------- checks


def token_id(tokenizer_json: dict, vocab: dict, text: str | None) -> int | None:
    if text is None:
        return None
    for added in tokenizer_json.get("added_tokens", []):
        if added["content"] == text:
            return added["id"]
    return vocab.get(text)


def special_text(value) -> str | None:
    return value.get("content") if isinstance(value, dict) else value


def expected_metadata(cfg: dict, model_dir: Path) -> dict:
    """Q8-CHECK: what the GGUF metadata must hold, from the reference files and the pins."""
    config = json.loads((model_dir / "config.json").read_text())
    tok_config = json.loads((model_dir / "tokenizer_config.json").read_text())
    tok_json = json.loads((model_dir / "tokenizer.json").read_text())
    vocab = tok_json.get("model", {}).get("vocab", {})
    ids = {key: token_id(tok_json, vocab, special_text(tok_config.get(f"{key}_token")))
           for key in ("bos", "eos", "unk", "pad")}
    arch = cfg["expect"]["architecture"]
    expected = {
        "general.architecture": arch, "general.file_type": cfg["expect"]["file_type"],
        f"{arch}.block_count": config["num_hidden_layers"],
        f"{arch}.context_length": config["max_position_embeddings"],
        f"{arch}.embedding_length": config["hidden_size"],
        f"{arch}.feed_forward_length": config["intermediate_size"],
        f"{arch}.attention.head_count": config["num_attention_heads"],
        f"{arch}.attention.head_count_kv": config["num_key_value_heads"],
        f"{arch}.attention.layer_norm_rms_epsilon": config["rms_norm_eps"],
        f"{arch}.rope.freq_base": config.get("rope_theta", (config.get("rope_parameters") or {}).get("rope_theta")),
        f"{arch}.attention.scale": config["attention_multiplier"],
        f"{arch}.embedding_scale": config["embedding_multiplier"],
        f"{arch}.residual_scale": config["residual_multiplier"],
        f"{arch}.logit_scale": config["logits_scaling"],
        "tokenizer.ggml.bos_token_id": ids["bos"], "tokenizer.ggml.eos_token_id": ids["eos"],
        "tokenizer.ggml.unknown_token_id": ids["unk"], "tokenizer.ggml.padding_token_id": ids["pad"],
    }
    return expected


def pinned_ids(cfg: dict) -> dict:
    e = cfg["expect"]
    return {"tokenizer.ggml.bos_token_id": e["bos"], "tokenizer.ggml.eos_token_id": e["eos"],
            "tokenizer.ggml.unknown_token_id": e["unk"], "tokenizer.ggml.padding_token_id": e["pad"]}


def same_value(want, have) -> bool:
    if want is None:  # a value the reference does not give is a problem in itself
        return False
    if isinstance(want, float) or isinstance(have, float):
        import numpy as np

        return want is not None and have is not None and np.float32(want) == np.float32(have)
    return want == have


def metadata_problems(expected: dict, fields: dict) -> list[str]:
    return [f"metadata {key}: expected {want!r}, found {fields.get(key)!r}"
            for key, want in expected.items() if not same_value(want, fields.get(key))]


def run_gguf_check(root: Path, gguf_path: Path, model_dir: Path, out: Path, workers: int = 4) -> dict:
    """Q8-CHECK: the tensor check, in the converter environment."""
    p = tool_paths(root)
    proc = run([venv_python(p["convert_venv"]), "-I", CHECKER, "check", "--gguf", gguf_path,
                "--reference", model_dir, "--gguf-py", p["src"] / "gguf-py", "--out", out,
                "--workers", workers], env=cpu_env(), check=False, timeout=TIMEOUT["check"])
    require(out.is_file(), f"Q8-CHECK: the checker wrote no result ({proc.returncode}): {scrub(proc.stdout[-500:])}")
    return json.loads(out.read_text())


def reference_template_text(model_dir: Path) -> str | None:
    """The reference chat template: chat_template.jinja, else tokenizer_config.json."""
    path = model_dir / "chat_template.jinja"
    if path.is_file():
        return path.read_text()
    config = model_dir / "tokenizer_config.json"
    template = json.loads(config.read_text()).get("chat_template") if config.is_file() else None
    return template if isinstance(template, str) else None


def reference_template_sha256(model_dir: Path) -> str | None:
    path = model_dir / "chat_template.jinja"
    if path.is_file():
        return mf.sha256_file(path)
    template = reference_template_text(model_dir)
    return hashlib.sha256(template.encode()).hexdigest() if template is not None else None


# config.json architectures -> the GGUF architecture the converter writes for it.
ARCHITECTURES = {"GraniteForCausalLM": "granite"}


def check_structure(cfg: dict, result: dict, model_dir: Path, *, pins: bool = True,
                    types: tuple[str, ...] = ("Q8_0", "F32")) -> list[str]:
    """Q8-CHECK: tensor results, metadata, pins and the template hash. ``types`` are the
    tensor types the file may hold (QM-REFERENCE checks a bf16 file with BF16 and F32)."""
    problems = list(result.get("problems", []))
    if not result.get("rows"):
        return problems or ["Q8-CHECK: no tensors were checked"]
    expected = expected_metadata(cfg, model_dir)
    problems += metadata_problems(expected, result["metadata"])
    if pins:
        problems += [f"pin {key}: reference files give {expected[key]!r}, config pins {want!r}"
                     for key, want in pinned_ids(cfg).items() if expected[key] != want]
        if result["gguf_tensors"] != cfg["expect"]["tensors"]:
            problems.append(f"tensor count {result['gguf_tensors']} != pinned {cfg['expect']['tensors']}")
    want = reference_template_sha256(model_dir)
    if want is None:
        problems.append("the reference has no chat template to compare")
    elif result.get("chat_template_sha256") != want:
        problems.append(f"chat template sha256 {result.get('chat_template_sha256')} != reference {want}")
    config = json.loads((model_dir / "config.json").read_text())
    named = (config.get("architectures") or [None])[0]
    if ARCHITECTURES.get(named) != cfg["expect"]["architecture"]:
        problems.append(f"architecture: config.json names {named!r}, which is not pinned GGUF "
                        f"architecture {cfg['expect']['architecture']!r}")
    unexpected = {t for t in result["types"] if t not in types}
    if unexpected:
        problems.append(f"unexpected tensor types: {sorted(unexpected)}")
    return problems


# ---------------------------------------------------------------------- llama-server


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, payload: dict | None = None, timeout: float = 3600) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


@contextlib.contextmanager
def llama_server(root: Path, gguf_path: Path, context: int, log: Path, startup_seconds: float = 1800):
    """Q8-LOAD: llama-server from the pinned build, CPU only, bound to localhost."""
    port = free_port()
    cmd = [tool_paths(root)["build"] / "bin" / "llama-server", "-m", gguf_path, "--host", "127.0.0.1",
           "--port", str(port), "-c", str(context), "-ngl", "0", "-np", "1", "--no-webui",
           "--seed", "0"]
    with open(log, "a") as out:
        proc = subprocess.Popen([str(c) for c in cmd], env=cpu_env(), stdout=out, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    t0 = time.monotonic()
    try:
        while True:
            require(proc.poll() is None, f"Q8-LOAD: llama-server exited with {proc.returncode} during load")
            try:
                if http_json(f"{base}/health", timeout=5).get("status") == "ok":
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            require(time.monotonic() - t0 < startup_seconds, "Q8-LOAD: llama-server did not become ready")
            time.sleep(1)
        yield base, round(time.monotonic() - t0, 1)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def render_prompts(model_dir: Path, prompts: list[str]) -> list[dict]:
    """Q8-LOAD: thinking-off prompts, rendered and tokenized by the reference tokenizer."""
    import rewriter_granite_profile as profile
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    out = []
    for text in prompts:
        rendered = profile.verify_render(tokenizer, [{"role": "user", "content": text}])
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        out.append({"prompt": text, "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                    "rendered": rendered, "ids": ids})
    return out


def top_entries(item: dict) -> list[dict]:
    return item.get("top_logprobs") or item.get("top_probs") or []


def generate(base: str, prompt: dict, cfg: dict) -> dict:
    """Q8-LOAD: greedy decode from reference token IDs, with the top tokens at each step."""
    load = cfg["load"]
    tok = http_json(f"{base}/tokenize", {"content": prompt["rendered"], "add_special": False,
                                         "parse_special": True})
    resp = http_json(f"{base}/completion", {
        "prompt": prompt["ids"], "n_predict": load["n_predict"], "samplers": ["top_k"], "top_k": 1,
        "n_probs": load["n_probs"], "return_tokens": True, "cache_prompt": False, "seed": 0})
    probs = resp.get("completion_probabilities") or resp.get("probs") or []
    tokens = resp.get("tokens") or [p["id"] for p in probs]
    return {"prompt": prompt["prompt"], "prompt_tokens": len(prompt["ids"]),
            "tokenizer_parity": tok.get("tokens") == prompt["ids"],
            "tokens": tokens, "content": resp.get("content", ""),
            "top": [[[e["id"], e.get("logprob", e.get("prob"))] for e in top_entries(p)] for p in probs],
            "stop_type": resp.get("stop_type"),
            "predicted_per_second": (resp.get("timings") or {}).get("predicted_per_second"),
            "prompt_per_second": (resp.get("timings") or {}).get("prompt_per_second")}


def load_check(cfg: dict, root: Path, gguf_path: Path, model_dir: Path, log: Path) -> dict:
    prompts = render_prompts(model_dir, cfg["load"]["prompts"])
    with llama_server(root, gguf_path, cfg["load"]["context"], log) as (base, ready):
        rows = [generate(base, p, cfg) for p in prompts]
    problems = load_problems(rows, cfg["load"]["n_probs"])
    return {"ready_seconds": ready, "rows": rows, "prompts": prompts, "problems": problems,
            "ok": not problems}


def load_problems(rows: list[dict], n_probs: int) -> list[str]:
    """Q8-LOAD: parity, tokens, and exactly n_probs top entries at every position."""
    problems = []
    for r in rows:
        if not r["tokenizer_parity"]:
            problems.append(f"tokenization differs from the reference for: {r['prompt']}")
        if not r["tokens"]:
            problems.append(f"no tokens generated for: {r['prompt']}")
        if len(r["top"]) != len(r["tokens"]) or any(len(t) != n_probs for t in r["top"]):
            problems.append(f"top-token data missing for: {r['prompt']} (want {n_probs} at each position)")
        elif any(t[0][0] != tok for t, tok in zip(r["top"], r["tokens"])):
            problems.append(f"greedy token is not the top token for: {r['prompt']}")
    return problems


# ---------------------------------------------------------------------- agreement


def agreement_rows(load: dict, hf_top: list[list[list[int]]], hf_greedy: list[list[int]], k: int) -> list[dict]:
    """Q8-AGREE: per-prompt agreement between llama.cpp Q8_0 and python-hf bf16."""
    rows = []
    for r, top, greedy in zip(load["rows"], hf_top, hf_greedy):
        llama_tokens = r["tokens"]
        top1 = [t[0] == tok for t, tok in zip(top, llama_tokens)]
        overlap = [len({e[0] for e in lt[:k]} & set(ht[:k])) / k for lt, ht in zip(r["top"], top)]
        first_tf = next((i for i, ok in enumerate(top1) if not ok), None)
        first_free = next((i for i, (a, b) in enumerate(zip(greedy, llama_tokens)) if a != b),
                          None if len(greedy) == len(llama_tokens) else min(len(greedy), len(llama_tokens)))
        rows.append({"prompt": r["prompt"], "positions": len(top1),
                     "top1_agreement": sum(top1) / len(top1) if top1 else None,
                     "top5_overlap": sum(overlap) / len(overlap) if overlap else None,
                     "first_divergence_teacher_forced": first_tf,
                     "first_divergence_free_greedy": first_free})
    return rows


def hf_reference(model_dir: Path, manifest_path: Path, load: dict, k: int) -> tuple[list, list, dict]:
    """python-hf bf16: teacher-forced top-k on llama.cpp's sequences, and a free greedy decode."""
    import torch
    from weaver_train import loader

    loaded = loader.load(path=model_dir, manifest_path=manifest_path)
    model = loaded.model
    device = model.get_input_embeddings().weight.device
    tops, greedy = [], []
    for prompt, r in zip(load["prompts"], load["rows"]):
        ids = prompt["ids"] + r["tokens"]
        with torch.no_grad():
            logits = model(torch.tensor([ids], device=device)).logits[0].float()
        start = len(prompt["ids"]) - 1
        tops.append(logits[start:start + len(r["tokens"])].topk(k).indices.tolist())
        with torch.no_grad():
            out = model.generate(torch.tensor([prompt["ids"]], device=device), do_sample=False,
                                 num_beams=1, max_new_tokens=len(r["tokens"]),
                                 attention_mask=torch.ones(1, len(prompt["ids"]), device=device))
        greedy.append(out[0, len(prompt["ids"]):].tolist())
    info = {"engine": mf.ENGINE, "precision": "bf16", "devices": loaded.devices,
            "tree_hash": loaded.tree_hash, "pinned_layers": loaded.pinned_layers}
    return tops, greedy, info


# ---------------------------------------------------------------------- commands


def require_apart(a: Path, b: Path, what: str) -> None:
    """Neither directory is, or is inside, the other."""
    ra, rb = a.resolve(), b.resolve()
    require(ra != rb and rb not in ra.parents and ra not in rb.parents,
            f"{what}: {a.name} and {b.name} must be separate directories, neither inside the other")


def writable_paths(model_dir: Path) -> list[str]:
    """Q8-INPUT ("the reference files stay read-only"): reference files with a write bit.

    Directories are not checked: the store makes its files read-only, and a file added to
    a directory is caught by the manifest check, which refuses unexpected files. A symlink
    is reported as such, since the manifest refuses symlinks."""
    out = []
    for dirpath, dirnames, filenames in os.walk(model_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in mf.IGNORED_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath, name)
            rel = path.relative_to(model_dir).as_posix()
            if path.is_symlink():
                out.append(f"{rel} (symlink)")
            elif path.stat().st_mode & 0o222:
                out.append(rel)
    return out


def check_read_only(run_dir: Path, record: dict, model_dir: Path, name: str) -> None:
    with step(run_dir, record, name) as entry:
        writable = writable_paths(model_dir)
        entry.update(read_only=not writable, writable=writable[:20])
        require(not writable, f"Q8-INPUT: the reference tree is writable: {', '.join(writable[:5])}")


def cmd_toolchain(cfg, args) -> int:
    root = env_dir("WEAVER_TRAIN_GGUF_TOOLCHAIN")
    record = prepare_toolchain(cfg, root)
    print(json.dumps({"converter": record["converter"]["commit"], "binaries": record["build"]["binaries"]},
                     indent=2))
    return 0


def cmd_convert(cfg, args) -> int:
    commit = clean_commit()
    root = env_dir("WEAVER_TRAIN_GGUF_TOOLCHAIN")
    tool = verify_toolchain(cfg, root)
    model_dir = Path(args.model_dir) if args.model_dir else (
        env_dir("WEAVER_TRAIN_MODEL_STORE") / mf.load_tree(REPO / "manifests" / "models" /
                                                           f"{cfg['model']}.json").local_dir_name)
    run_dir = Path(args.out) if args.out else (
        env_dir("WEAVER_TRAIN_DERIVED_STORE") /
        f"{cfg['name']}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    require(not run_dir.exists(), f"Q8-CONVERT: run directory exists: {run_dir.name}")
    require_apart(run_dir, model_dir, "Q8-CONVERT")
    run_dir.mkdir(parents=True)
    with run_lock(run_dir):
        return convert_run(cfg, commit, root, tool, model_dir, run_dir)


def convert_run(cfg, commit, root, tool, model_dir, run_dir) -> int:
    record = new_record(cfg, tool, model_identity(cfg, model_dir))
    record["commit"] = commit
    save_record(run_dir, record)
    check_read_only(run_dir, record, model_dir, "input_read_only")
    with step(run_dir, record, "signature") as entry:
        entry.update(verify_signature(cfg, root, model_dir, run_dir / "signature.log"))
    with step(run_dir, record, "convert") as entry:
        out_file = run_dir / f"{cfg['name']}.gguf"
        entry.update(run_converter(cfg, root, model_dir, out_file, cfg["converter"]["outtype"],
                                   run_dir / "convert.log"))
        require(entry["returncode"] == 0, f"Q8-CONVERT: converter exited with {entry['returncode']}")
        require(not entry["stopping_lines"],
                f"Q8-CONVERT: converter warnings or errors: {' | '.join(entry['stopping_lines'][:5])}")
        require("output" in entry, "Q8-CONVERT: no output file")
    reverify_input(cfg, run_dir, record, model_dir, "convert")
    print(f"converted: {record['steps']['convert']['output']['sha256']}")
    return 0


def run_context(cfg, args):
    root = env_dir("WEAVER_TRAIN_GGUF_TOOLCHAIN")
    run_dir = Path(args.run)
    record = load_record(run_dir)
    require(record.get("status") != "failed",
            "this run has a failed step; it is not retried (start a new run directory)")
    require(record["commit"] == clean_commit(), "Q8-ORDER: this checkout is not the run's commit")
    tool = verify_toolchain(cfg, root)
    require(tool["record_sha256"] == record["toolchain"]["record_sha256"],
            "Q8-TOOLS: toolchain record changed since conversion")
    model_dir = Path(args.model_dir) if args.model_dir else (
        env_dir("WEAVER_TRAIN_MODEL_STORE") / mf.load_tree(REPO / "manifests" / "models" /
                                                           f"{cfg['model']}.json").local_dir_name)
    require(model_identity(cfg, model_dir)["tree_hash"] == record["input"]["tree_hash"],
            "Q8-INPUT: reference tree differs from the run's input")
    return root, run_dir, record, model_dir


def reverify_input(cfg: dict, run_dir: Path, record: dict, model_dir: Path, after: str) -> None:
    """Q8-INPUT: the reference tree again, after each procedure: hashes and modes."""
    with step(run_dir, record, f"input_after_{after}") as entry:
        entry["tree_hash"] = model_identity(cfg, model_dir)["tree_hash"]
        require(entry["tree_hash"] == record["input"]["tree_hash"], "Q8-INPUT: reference tree changed")
        writable = writable_paths(model_dir)
        entry["read_only"] = not writable
        require(not writable, f"Q8-INPUT: the reference tree became writable: {', '.join(writable[:5])}")


@locked
def cmd_check(cfg, args) -> int:
    root, run_dir, record, model_dir = run_context(cfg, args)
    path = gguf_file(record, run_dir)
    with step(run_dir, record, "structure") as entry:
        result = run_gguf_check(root, path, model_dir, run_dir / "check.json", args.workers)
        problems = check_structure(cfg, result, model_dir)
        problems = [scrub(x) for x in problems]
        entry.update(checked=result.get("checked"), types=result.get("types"),
                     worst_bound_ratio=result.get("worst_bound_ratio"),
                     result_sha256=mf.sha256_file(run_dir / "check.json"), problems=problems)
        require(not problems, f"Q8-CHECK: {' | '.join(problems[:5])}")
    with step(run_dir, record, "load") as entry:
        result = load_check(cfg, root, path, model_dir, run_dir / "server.log")
        (run_dir / "load.json").write_text(json.dumps(result, indent=2) + "\n")
        entry.update(ready_seconds=result["ready_seconds"], problems=[scrub(x) for x in result["problems"]],
                     result_sha256=mf.sha256_file(run_dir / "load.json"),
                     log_sha256=mf.sha256_file(run_dir / "server.log"),
                     tokens_per_second=[r["predicted_per_second"] for r in result["rows"]])
        require(result["ok"], f"Q8-LOAD: {' | '.join(result['problems'][:5])}")
    reverify_input(cfg, run_dir, record, model_dir, "check")
    print("check passed")
    return 0


@locked
def cmd_agree(cfg, args) -> int:
    root, run_dir, record, model_dir = run_context(cfg, args)
    require(record["steps"].get("load", {}).get("status") == "completed", "Q8-AGREE: run check first")
    load = json.loads((run_dir / "load.json").read_text())
    require(mf.sha256_file(run_dir / "load.json") == record["steps"]["load"]["result_sha256"],
            "Q8-AGREE: load result changed")
    with step(run_dir, record, "agreement") as entry:
        manifest_path = REPO / "manifests" / "models" / f"{cfg['model']}.json"
        tops, greedy, info = hf_reference(model_dir, manifest_path, load, cfg["load"]["n_probs"])
        rows = agreement_rows(load, tops, greedy, cfg["load"]["n_probs"])
        table = {"llama_cpp": {"engine": cfg["engine"], "quantization": "Q8_0"}, "python_hf": info,
                 "rows": rows, "note": "separate engines; never pooled"}
        (run_dir / "agreement.json").write_text(json.dumps(table, indent=2) + "\n")
        entry.update(rows=rows, python_hf=info, result_sha256=mf.sha256_file(run_dir / "agreement.json"))
    reverify_input(cfg, run_dir, record, model_dir, "agree")
    print(json.dumps(rows, indent=2))
    return 0


CROSS_SPACE_FACTOR = 3  # bf16 is about 1.9x the Q8_0 size, the requantized file about 1x


@locked
def cmd_cross(cfg, args) -> int:
    root, run_dir, record, model_dir = run_context(cfg, args)
    path = gguf_file(record, run_dir)
    work = Path(args.work) if args.work else env_dir("WEAVER_TRAIN_DERIVED_STORE") / f"{run_dir.name}-cross"
    require(not work.exists(), f"Q8-CROSS: work directory exists: {work.name}")
    require_apart(work, model_dir, "Q8-CROSS")
    require_apart(work, run_dir, "Q8-CROSS")
    # Q8-CROSS runs only if disk space permits. A shortage is recorded as a skipped cross
    # step (not a failure), so the run stays sealable and the record says why.
    need = CROSS_SPACE_FACTOR * path.stat().st_size
    existing = next(d for d in (work, *work.parents) if d.exists())
    try:
        free = shutil.disk_usage(existing).free
    except OSError as e:
        raise QuantizeError(f"Q8-CROSS: not started: cannot measure free space: {e.strerror}") from e
    if free <= need:
        require(record["steps"].get("cross") is None or record["steps"]["cross"].get("status") == "skipped",
                "Q8-CROSS: already recorded")
        record["steps"]["cross"] = {"status": "skipped", "reason": "disk space", "free_bytes": free,
                                    "needed_bytes": need, "at": now()}
        save_record(run_dir, record)
        raise QuantizeError(f"Q8-CROSS: skipped: {free} bytes free, {need} needed for the bf16 and "
                            "requantized files; recorded as skipped")
    work.mkdir(parents=True)
    p = tool_paths(root)
    with step(run_dir, record, "cross") as entry:
        bf16 = work / f"{cfg['model']}-bf16.gguf"
        conv = run_converter(cfg, root, model_dir, bf16, "bf16", work / "convert-bf16.log")
        require(conv["returncode"] == 0 and not conv["stopping_lines"],
                f"Q8-CROSS: bf16 conversion failed: {' | '.join(conv['stopping_lines'][:3])}")
        quantized = work / f"{cfg['model']}-bf16-quantize-Q8_0.gguf"
        run([p["build"] / "bin" / "llama-quantize", bf16, quantized, "Q8_0"], env=cpu_env(),
            log=work / "quantize.log", timeout=TIMEOUT["quantize"])
        out = work / "compare.json"
        run([venv_python(p["convert_venv"]), "-I", CHECKER, "compare", "--a", path, "--b", quantized,
             "--gguf-py", p["src"] / "gguf-py", "--out", out], env=cpu_env(), timeout=TIMEOUT["check"])
        result = json.loads(out.read_text())
        (run_dir / "cross.json").write_text(json.dumps(result, indent=2) + "\n")
        entry.update(identical=result["identical"], identical_tensors=result["identical_tensors"],
                     tensors=result["tensors_a"], metadata_differences=result["metadata_differences"],
                     bf16_sha256=conv["output"]["sha256"], quantized_sha256=mf.sha256_file(quantized),
                     result_sha256=mf.sha256_file(run_dir / "cross.json"))
    reverify_input(cfg, run_dir, record, model_dir, "cross")
    print(f"cross check: identical={result['identical']}")
    return 0


RESULT_FILES = {"structure": "check.json", "load": "load.json", "agreement": "agreement.json",
                "cross": "cross.json"}
LOG_FILES = {"signature": "signature.log", "convert": "convert.log", "load": "server.log"}


def sealed_files(record: dict, run_dir: Path) -> list[str]:
    """Q8-RECORD: every file in the run directory is one the record names, unchanged."""
    gguf = gguf_file(record, run_dir)
    named = {RECORD: None, gguf.name: None}
    for name, entry in record["steps"].items():
        if "result_sha256" in entry:
            named[RESULT_FILES[name]] = entry["result_sha256"]
        if "log_sha256" in entry:
            named[LOG_FILES[name]] = entry["log_sha256"]
    present = set(mf.list_tree(run_dir))
    problems = [f"file not named by the record: {n}" for n in sorted(present - set(named))]
    problems += [f"file named by the record is missing: {n}" for n in sorted(set(named) - present)]
    problems += [f"file changed after its step: {n}" for n, digest in sorted(named.items())
                 if digest is not None and n in present and mf.sha256_file(run_dir / n) != digest]
    return problems


def seal_paths(cfg: dict) -> tuple[Path, Path, Path]:
    derived = REPO / "manifests" / "derived" / f"{cfg['name']}.json"
    return derived, derived.with_name(f".{derived.name}.partial"), \
        REPO / "manifests" / "retired" / f"{cfg['name']}.json"


def cmd_seal(cfg, args) -> int:
    """Seal in an order a stop can resume: record completed, files checked, the run made
    read-only, and the derived manifest written last, by rename. A run whose record says
    completed and that has no derived (or retired) manifest is a seal that stopped; sealing
    again checks every file once more and finishes it."""
    out, partial, retired = seal_paths(cfg)
    run_dir = Path(args.run)
    require(run_dir.is_dir(), f"no run directory: {run_dir.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    # One seal at a time for the derived manifests, then the run's own lock: the scratch
    # file, the exists check and the rename are never shared between two seals.
    with run_lock(out.parent, "the derived manifests"), run_lock(run_dir):
        partial.unlink(missing_ok=True)  # this command's own scratch, from a stopped seal
        return seal_run(cfg, args, out, partial, retired)


def seal_run(cfg, args, out: Path, partial: Path, retired: Path) -> int:
    root, run_dir, record, model_dir = run_context(cfg, args)
    require(not out.exists(), f"Q8-RECORD: {out.relative_to(REPO)} exists; this run is already sealed")
    require(not retired.exists(), f"Q8-RECORD: {retired.relative_to(REPO)} exists; this artifact is retired")
    require(record["status"] in ("started", "completed") and
            all(v.get("status") == "completed" or (k == "cross" and v.get("status") == "skipped")
                for k, v in record["steps"].items()),
            "Q8-RECORD: a failed or unfinished step blocks sealing")
    for name in ("signature", "convert", "structure", "load", "agreement"):
        require(record["steps"].get(name, {}).get("status") == "completed", f"Q8-RECORD: step {name} incomplete")
    problems = sealed_files(record, run_dir)
    require(not problems, f"Q8-RECORD: {' | '.join(problems[:5])}")
    if record["status"] == "started":
        record["status"] = "completed"
        record["completed_at"] = now()
        save_record(run_dir, record)
    m = mf.build_tree(run_dir, "derived", cfg["name"], source={"engine": cfg["engine"],
                      "input_tree_hash": record["input"]["tree_hash"],
                      "converter_commit": record["converter"]["commit"]},
                      local_dir_name=run_dir.name)
    for path in run_dir.rglob("*"):
        path.chmod(path.stat().st_mode & ~0o222)
    run_dir.chmod(run_dir.stat().st_mode & ~0o222)
    m.save(partial)
    partial.replace(out)
    print(f"sealed: tree {m.tree_hash}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quantize_gguf.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("toolchain")
    c = sub.add_parser("convert")
    c.add_argument("--out", help="new run directory (default: a new one in WEAVER_TRAIN_DERIVED_STORE)")
    c.add_argument("--model-dir")
    for name in ("check", "agree", "cross", "seal"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
        s.add_argument("--model-dir")
        if name == "check":
            s.add_argument("--workers", type=int, default=4)
        if name == "cross":
            s.add_argument("--work", help="new work directory (default: <run>-cross in WEAVER_TRAIN_DERIVED_STORE)")
    a = ap.parse_args(argv)
    cfg = load_config()
    handler = {"toolchain": cmd_toolchain, "convert": cmd_convert, "check": cmd_check,
               "agree": cmd_agree, "cross": cmd_cross, "seal": cmd_seal}[a.cmd]
    try:
        return handler(cfg, a)
    except (QuantizeError, mf.ManifestError) as e:
        print(f"stopped: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
