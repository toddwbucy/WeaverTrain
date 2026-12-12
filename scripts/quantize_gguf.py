"""Q8 step one (docs/granite-q8-brief.md): our own Granite Q8_0 GGUF and its checks.

The converter is llama.cpp's own ``convert_hf_to_gguf.py`` at the commit the SPU loads
(``config/gguf-q8.toml``). It runs in its own environment, built here from that
commit's requirements; the llama.cpp CPU binaries are built from the same commit.
Nothing in this file loads the reference model except ``agree``, which uses the
``python-hf`` loader for the separate agreement table.

Commands (all locations come from .env; every output directory must be new)::

    quantize_gguf.py toolchain                 # Q8-TOOLS: clone, environments, CPU build
    quantize_gguf.py convert --out DIR         # Q8-INPUT, Q8-SIGN, Q8-CONVERT
    quantize_gguf.py check --run DIR           # Q8-CHECK and Q8-LOAD (CPU only)
    quantize_gguf.py agree --run DIR           # Q8-AGREE (python-hf bf16, GPUs)
    quantize_gguf.py cross --run DIR --work DIR  # Q8-CROSS (bf16, then llama-quantize)
    quantize_gguf.py seal --run DIR            # verify, manifest, read-only

Any failure stops the command and keeps the record with ``status: failed``.
Nothing retries, changes the output type or skips a tensor.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import resource
import shutil
import socket
import subprocess
import sys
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
LOG_LEVELS = ("WARNING", "ERROR", "CRITICAL")
# Python's warnings module and exception lines: "<file>:<n>: UserWarning: ...", "ValueError: ..."
PY_WARNING = re.compile(r"\b\w*(Warning|Error|Exception):")


class QuantizeError(Exception):
    """A Q8 step-one rule failed. The procedure stops."""


ABSOLUTE_PATH = re.compile(r"(?<![\w.<:/])/[^\s:'\"|,)]+")


def scrub(text: str) -> str:
    """Replace absolute paths so a record never carries a box path (Q8-RECORD)."""
    return ABSOLUTE_PATH.sub("<path>", text)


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


def run(cmd: list, *, cwd=None, env=None, log: Path | None = None, check=True) -> subprocess.CompletedProcess:
    """Run a command; keep its combined output in ``log`` when given."""
    proc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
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
    env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1")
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
    dirty = run(["git", "-C", src, "status", "--porcelain", "--untracked-files=no"]).stdout.strip()
    require(not dirty, "Q8-TOOLS: converter checkout has local changes")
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
    run(["git", "clone", "--filter=blob:none", "--no-checkout", conv["repository"], p["src"]], log=log)
    run(["git", "-C", p["src"], "checkout", "--detach", conv["commit"]], log=log)
    identity = converter_identity(p["src"], cfg)

    # The requirements file is written for pip (extra index URLs, best match across them),
    # so pip installs it, as upstream documents. uv only provides the interpreter.
    run(["uv", "venv", "--seed", "--python", conv["python"], p["convert_venv"]], log=log)
    py = venv_python(p["convert_venv"])
    run([py, "-m", "pip", "install", "--no-input", "-r", p["src"] / conv["requirements"]], log=log)
    run([py, "-m", "pip", "install", "--no-input", "--no-deps", p["src"] / "gguf-py"], log=log)
    run(["uv", "venv", "--seed", "--python", conv["python"], p["signing_venv"]], log=log)
    run([venv_python(p["signing_venv"]), "-m", "pip", "install", "--no-input", cfg["signing"]["package"],
         *cfg["signing"]["extra_packages"]], log=log)

    env = cpu_env()
    env.update(CC=build["cc"], CXX=build["cxx"])
    run(["cmake", "-S", p["src"], "-B", p["build"], f"-DCMAKE_BUILD_TYPE={build['build_type']}",
         *build["cmake_flags"]], env=env, log=log)
    jobs = str(os.cpu_count() or 1)
    run(["cmake", "--build", p["build"], "--config", build["build_type"], "-j", jobs,
         "--target", *build["targets"]], env=env, log=log)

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


def signature_command(cfg: dict, root: Path) -> list:
    sign = cfg["signing"]
    require(bool(sign.get("identity")),
            "Q8-SIGN: no signer identity is pinned in config/gguf-q8.toml (open operator ruling)")
    cmd = [venv_python(tool_paths(root)["signing_venv"]), "-m", "model_signing", "verify", "sigstore",
           "--signature", "model.sig"]
    for path in sign["ignore_paths"]:
        cmd += ["--ignore-paths", path]
    return cmd + ["--identity", sign["identity"], "--identity_provider", sign["identity_provider"], "."]


def model_source(cfg: dict) -> dict:
    """The reference tree's repository and revision, from its committed manifest."""
    return mf.load_tree(REPO / "manifests" / "models" / f"{cfg['model']}.json").source


def verify_signature(cfg: dict, root: Path, model_dir: Path, log: Path) -> dict:
    """Q8-SIGN: model-signing against the pinned IBM identity. Stops on any failure.

    The identity is trusted only for the pinned repository and revision.
    """
    sign = cfg["signing"]
    source = model_source(cfg)
    require(source.get("repo_id") == sign.get("repository") and
            source.get("revision") == sign.get("revision"),
            f"Q8-SIGN: the signer is pinned for {sign.get('repository')}@{sign.get('revision')}, "
            f"not {source.get('repo_id')}@{source.get('revision')}")
    cmd = signature_command(cfg, root)
    proc = run(cmd, cwd=model_dir, env=cpu_env(), log=log, check=False)
    result = {"tool": cfg["signing"]["package"], "extra_packages": cfg["signing"]["extra_packages"],
              "command": ["<signing-python>", *[str(c) for c in cmd[1:]]],
              "repository": sign["repository"], "revision": sign["revision"],
              "identity": cfg["signing"]["identity"],
              "identity_provider": cfg["signing"]["identity_provider"],
              "ignore_paths": cfg["signing"]["ignore_paths"],
              "signature_sha256": mf.sha256_file(model_dir / "model.sig"),
              "returncode": proc.returncode, "verified": proc.returncode == 0,
              "output_tail": [scrub(line) for line in proc.stdout.strip().splitlines()[-3:]]}
    require(result["verified"], f"Q8-SIGN: model.sig did not verify: {' | '.join(result['output_tail'])}")
    return result


# ---------------------------------------------------------------------- conversion


def log_lines(text: str) -> list[str]:
    """Logical lines, with progress-bar carriage returns split out."""
    return [part.strip() for line in text.splitlines() for part in line.split("\r") if part.strip()]


def exempt_at(lines: list[str], i: int, allowed: list[dict]) -> bool:
    """An allowed entry matches line i exactly and the line after it exactly."""
    nxt = lines[i + 1] if i + 1 < len(lines) else None
    return any(lines[i] == a["line"] and nxt == a["next"] for a in allowed)


def stopping_lines(text: str, allowed: list[dict]) -> list[str]:
    """Q8-CONVERT: converter lines at WARNING or above, except exactly allowed ones."""
    lines = log_lines(text)
    out = []
    for i, line in enumerate(lines):
        level = line.split(":", 1)[0]
        if level in LOG_LEVELS or line.startswith("Traceback") or PY_WARNING.search(line):
            if not exempt_at(lines, i, allowed):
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
    proc = run(cmd, env=cpu_env(), log=log, check=False)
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
              "stopping_lines": [scrub(line) for line in stopping_lines(proc.stdout, allowed)],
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
                          "python": tool["python"]},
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
    require(name not in record["steps"],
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


def clean_commit() -> dict:
    commit = mf.git_commit(REPO)
    require(isinstance(commit.get("rev"), str) and commit.get("dirty") is False,
            "Q8-ORDER: procedures run only from a known clean commit")
    return commit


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
                "--workers", workers], env=cpu_env(), check=False)
    require(out.is_file(), f"Q8-CHECK: the checker wrote no result ({proc.returncode}): {proc.stdout[-500:]}")
    return json.loads(out.read_text())


def reference_template_sha256(model_dir: Path) -> str | None:
    """The reference chat template: chat_template.jinja, else tokenizer_config.json."""
    path = model_dir / "chat_template.jinja"
    if path.is_file():
        return mf.sha256_file(path)
    template = json.loads((model_dir / "tokenizer_config.json").read_text()).get("chat_template")
    return hashlib.sha256(template.encode()).hexdigest() if isinstance(template, str) else None


def check_structure(cfg: dict, result: dict, model_dir: Path, *, pins: bool = True) -> list[str]:
    """Q8-CHECK: tensor results, metadata, pins and the template hash."""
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
    non_q8 = {t for t, n in result["types"].items() if t not in ("Q8_0", "F32")}
    if non_q8:
        problems.append(f"unexpected tensor types: {sorted(non_q8)}")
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
    problems = []
    for r in rows:
        if not r["tokenizer_parity"]:
            problems.append(f"tokenization differs from the reference for: {r['prompt']}")
        if not r["tokens"]:
            problems.append(f"no tokens generated for: {r['prompt']}")
        if len(r["top"]) != len(r["tokens"]) or any(len(t) < 1 for t in r["top"]):
            problems.append(f"top-token data missing for: {r['prompt']}")
        elif any(t[0][0] != tok for t, tok in zip(r["top"], r["tokens"])):
            problems.append(f"greedy token is not the top token for: {r['prompt']}")
    return {"ready_seconds": ready, "rows": rows, "prompts": prompts, "problems": problems,
            "ok": not problems}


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
    run_dir.mkdir(parents=True)
    record = new_record(cfg, tool, model_identity(cfg, model_dir))
    record["commit"] = commit
    save_record(run_dir, record)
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
    """Q8-INPUT: the reference tree again, after each procedure."""
    with step(run_dir, record, f"input_after_{after}") as entry:
        entry["tree_hash"] = model_identity(cfg, model_dir)["tree_hash"]
        require(entry["tree_hash"] == record["input"]["tree_hash"], "Q8-INPUT: reference tree changed")


def cmd_check(cfg, args) -> int:
    root, run_dir, record, model_dir = run_context(cfg, args)
    path = gguf_file(record, run_dir)
    with step(run_dir, record, "structure") as entry:
        result = run_gguf_check(root, path, model_dir, run_dir / "check.json", args.workers)
        problems = check_structure(cfg, result, model_dir)
        entry.update(checked=result.get("checked"), types=result.get("types"),
                     worst_bound_ratio=result.get("worst_bound_ratio"),
                     result_sha256=mf.sha256_file(run_dir / "check.json"), problems=problems)
        require(not problems, f"Q8-CHECK: {' | '.join(problems[:5])}")
    with step(run_dir, record, "load") as entry:
        result = load_check(cfg, root, path, model_dir, run_dir / "server.log")
        (run_dir / "load.json").write_text(json.dumps(result, indent=2) + "\n")
        entry.update(ready_seconds=result["ready_seconds"], problems=result["problems"],
                     result_sha256=mf.sha256_file(run_dir / "load.json"),
                     tokens_per_second=[r["predicted_per_second"] for r in result["rows"]])
        require(result["ok"], f"Q8-LOAD: {' | '.join(result['problems'][:5])}")
    reverify_input(cfg, run_dir, record, model_dir, "check")
    print("check passed")
    return 0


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


def cmd_cross(cfg, args) -> int:
    root, run_dir, record, model_dir = run_context(cfg, args)
    path = gguf_file(record, run_dir)
    work = Path(args.work) if args.work else env_dir("WEAVER_TRAIN_DERIVED_STORE") / f"{run_dir.name}-cross"
    require(not work.exists(), f"Q8-CROSS: work directory exists: {work.name}")
    # Q8-CROSS runs only if disk space permits. Checked before the step starts, so a
    # shortage leaves the run's record unchanged and the run still sealable.
    need = CROSS_SPACE_FACTOR * path.stat().st_size
    existing = next(d for d in (work, *work.parents) if d.exists())
    try:
        free = shutil.disk_usage(existing).free
    except OSError as e:
        raise QuantizeError(f"Q8-CROSS: not started: cannot measure free space: {e.strerror}") from e
    require(free > need, f"Q8-CROSS: not started: {free} bytes free, {need} needed "
            "for the bf16 and requantized files; the run's record is unchanged")
    work.mkdir(parents=True)
    p = tool_paths(root)
    with step(run_dir, record, "cross") as entry:
        bf16 = work / f"{cfg['model']}-bf16.gguf"
        conv = run_converter(cfg, root, model_dir, bf16, "bf16", work / "convert-bf16.log")
        require(conv["returncode"] == 0 and not conv["stopping_lines"],
                f"Q8-CROSS: bf16 conversion failed: {' | '.join(conv['stopping_lines'][:3])}")
        quantized = work / f"{cfg['model']}-bf16-quantize-Q8_0.gguf"
        run([p["build"] / "bin" / "llama-quantize", bf16, quantized, "Q8_0"], env=cpu_env(),
            log=work / "quantize.log")
        out = work / "compare.json"
        run([venv_python(p["convert_venv"]), "-I", CHECKER, "compare", "--a", path, "--b", quantized,
             "--gguf-py", p["src"] / "gguf-py", "--out", out], env=cpu_env())
        result = json.loads(out.read_text())
        (run_dir / "cross.json").write_text(json.dumps(result, indent=2) + "\n")
        entry.update(identical=result["identical"], identical_tensors=result["identical_tensors"],
                     tensors=result["tensors_a"], metadata_differences=result["metadata_differences"],
                     bf16_sha256=conv["output"]["sha256"], quantized_sha256=mf.sha256_file(quantized),
                     result_sha256=mf.sha256_file(run_dir / "cross.json"))
    reverify_input(cfg, run_dir, record, model_dir, "cross")
    print(f"cross check: identical={result['identical']}")
    return 0


def cmd_seal(cfg, args) -> int:
    root, run_dir, record, model_dir = run_context(cfg, args)
    out = REPO / "manifests" / "derived" / f"{cfg['name']}.json"
    require(not out.exists(), f"Q8-RECORD: {out.relative_to(REPO)} exists")
    # "completed" in a run directory that is still writable is a seal that stopped after
    # saving the record; sealing again finishes it. A finished seal is read-only.
    require(record["status"] == "started" or (
            record["status"] == "completed" and os.access(run_dir, os.W_OK) and
            os.access(run_dir / RECORD, os.W_OK)),
            "Q8-RECORD: this run is already sealed")
    require(record["status"] in ("started", "completed") and
            all(v.get("status") == "completed" for v in record["steps"].values()),
            "Q8-RECORD: a failed or unfinished step blocks sealing")
    for name in ("signature", "convert", "structure", "load", "agreement"):
        require(record["steps"].get(name, {}).get("status") == "completed", f"Q8-RECORD: step {name} incomplete")
    gguf_file(record, run_dir)
    if record["status"] == "started":
        record["status"] = "completed"
        record["completed_at"] = now()
        save_record(run_dir, record)
    m = mf.build_tree(run_dir, "derived", cfg["name"], source={"engine": cfg["engine"],
                      "input_tree_hash": record["input"]["tree_hash"],
                      "converter_commit": record["converter"]["commit"]},
                      local_dir_name=run_dir.name)
    m.save(out)
    for path in run_dir.rglob("*"):
        path.chmod(path.stat().st_mode & ~0o222)
    run_dir.chmod(run_dir.stat().st_mode & ~0o222)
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
