"""s121 (docs/codebench-brief.md): the coding agent's baseline, the base model headless on a
Python benchmark scored by its own tests.

    python scripts/codebench/codebench.py sandbox-check RUN
    python scripts/codebench/codebench.py validate RUN [--bench humanevalplus]
    python scripts/codebench/codebench.py generate RUN --pass 1 [--bench humanevalplus]
    python scripts/codebench/codebench.py score RUN --pass 1
    python scripts/codebench/codebench.py report RUN [--record NAME]

RUN is a name under $WEAVER_TRAIN_CODEBENCH_STORE. Every step writes there and refuses to
overwrite a record it already holds.

sandbox-check  CB-SANDBOX: probes the sandbox (network, writes, memory, CPU, wall clock,
               processes) and stops on any miss. score runs it first.
validate       CB-VALIDATE: the canonical solutions through the same sandbox; all must pass.
generate       CB-CALL: one llama-server per card in WEAVER_TRAIN_CODEBENCH_GPU_BUSES, the problems
               split between them by index, one greedy completion each.
score          CB-SCORE: the code out of each reply, the program assembled, run in the sandbox.
report         CB-REPORT: pass@1, statuses, timing, the determinism check across passes; with
               --record, the committed record manifests/measurements/<NAME>.json (no paths).
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import platform
import re
import secrets
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "scripts" / "grader", REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import sandbox as sb  # noqa: E402
from weaver_train import manifest as mf  # noqa: E402

CONFIG = REPO / "config" / "codebench.toml"
BASE_TEST = "_cb_base_test"  # a task's base test, joined from the base snapshot (CB-BASE-TESTS)
PYTHON = REPO / ".venv" / "bin" / "python"
CODE_FILES = ("scripts/codebench/codebench.py", "scripts/codebench/sandbox.py",
              "scripts/codebench/sandbox_init.py", "scripts/codebench/bcb_env.py", "scripts/grader/grader_server.py", "config/codebench.toml")


class BenchError(RuntimeError):
    pass


def require(cond, message: str) -> None:
    if not cond:
        raise BenchError(message)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 * 2**20):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path: Path = CONFIG) -> dict:
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def env(name: str) -> str:
    value = os.environ.get(name)
    require(value, f"{name} is not set (see .env.example)")
    return value


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def code_identity() -> dict:
    """The commit and the sha256 of every file the program reads."""
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True,  # noqa: E731
                                    env={"PATH": "/usr/bin:/bin"}, timeout=60)
    head, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", *CODE_FILES)
    return {"commit": head.stdout.strip() if head.returncode == 0 else None,
            "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
            "files": {f: sha256_file(REPO / f) for f in CODE_FILES}}


def run_dir(name: str) -> Path:
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name or ""), f"CB-RECORD: bad run name {name!r}")
    return Path(env("WEAVER_TRAIN_CODEBENCH_STORE")) / name


def interpreter(spec: dict) -> str:
    """CB-PYTHON: the repository's own venv, or the evaluation environment a benchmark names by
    its variable (python_env), at <env>/bin/python."""
    if not spec.get("python_env"):
        return str(PYTHON)
    path = Path(env(spec["python_env"])) / "bin" / "python"
    require(path.exists(), f"CB-PYTHON: no interpreter in {spec['python_env']}")
    import bcb_env
    try:
        bcb_env.verify()
    except bcb_env.EnvError as e:
        raise BenchError(str(e)) from e
    return str(path)


def program_python(python: str = str(PYTHON)) -> dict:
    """CB-SANDBOX: the interpreter the programs run under, and what it carries."""
    # -B: the probe writes no bytecode into the interpreter's tree, which may be one that is compared with a manifest.
    out = subprocess.run([python, "-I", "-B", "-c", "import sys, numpy; print(sys.version.split()[0], numpy.__version__)"],
                         capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, timeout=120)
    require(out.returncode == 0, f"CB-SANDBOX: {python} cannot import numpy: {out.stderr.strip()[-200:]}")
    version, numpy = out.stdout.split()
    return {"python": version, "numpy": numpy}


def limits_of(cfg: dict, spec: dict) -> dict:
    """CB-SANDBOX: the shared limits, with a benchmark's own [sandbox] over them."""
    return {**cfg["sandbox"], **spec.get("sandbox", {})}


# ------------------------------------------------------------------ CB-BENCH
def bench_spec(cfg: dict, bench: str) -> dict:
    require(bench in cfg["benchmarks"], f"CB-BENCH: no benchmark {bench!r}; known {sorted(cfg['benchmarks'])}")
    return cfg["benchmarks"][bench]


def load_tasks(cfg: dict, bench: str) -> tuple[list[dict], dict]:
    """The frozen snapshot's tasks, after a full check against its committed manifest."""
    spec = bench_spec(cfg, bench)
    m = mf.load_tree(REPO / "manifests" / "snapshots" / f"{spec['snapshot']}.json")
    root = Path(env("WEAVER_TRAIN_SNAPSHOT_STORE")) / spec["snapshot"]
    mf.require_tree(m, root)
    tasks = read_jsonl(root / "tasks.jsonl")
    for t in tasks:
        for field in (spec["prompt_field"], spec["entry_point_field"], spec["test_field"]):
            require(isinstance(t.get(field), str) and t[field], f"CB-BENCH: {t.get('task_id')} has no {field}")
    ids = [t["task_id"] for t in tasks]
    require(len(set(ids)) == len(ids), "CB-BENCH: the snapshot repeats a task_id")
    snap = {"snapshot": spec["snapshot"], "tree_hash": m.tree_hash, "tasks": len(tasks)}
    if spec.get("base"):
        b = spec["base"]
        bm = mf.load_tree(REPO / "manifests" / "snapshots" / f"{b['snapshot']}.json")
        broot = Path(env("WEAVER_TRAIN_SNAPSHOT_STORE")) / b["snapshot"]
        mf.require_tree(bm, broot)
        base = {t["task_id"]: t for t in read_jsonl(broot / "tasks.jsonl")}
        require(set(base) == set(ids), "CB-BASE-TESTS: the base snapshot holds other tasks")
        for t in tasks:
            require(base[t["task_id"]][spec["entry_point_field"]] == t[spec["entry_point_field"]],
                    f"CB-BASE-TESTS: {t['task_id']} names another entry point")
            t[BASE_TEST] = base[t["task_id"]][b["test_field"]]
        snap["base"] = {"snapshot": b["snapshot"], "tree_hash": bm.tree_hash}
    return tasks, snap


def split_excluded(spec: dict, tasks: list[dict]) -> tuple[list[dict], list[dict]]:
    """CB-EXCLUDE: (scored, excluded). Every excluded id must be in the snapshot."""
    ex = spec.get("exclude", {})
    ids = {t["task_id"] for t in tasks}
    require(set(ex) <= ids, f"CB-EXCLUDE: not in the snapshot: {sorted(set(ex) - ids)}")
    return [t for t in tasks if t["task_id"] not in ex], [t for t in tasks if t["task_id"] in ex]


def user_message(cfg: dict, spec: dict, task: dict) -> str:
    return cfg["prompt"]["user"].format(prompt=task[spec["prompt_field"]].strip())


# ------------------------------------------------------------------ CB-EXTRACT
FENCE = re.compile(r"```([^\n`]*)\n(.*?)```", re.S)
OPEN_FENCE = re.compile(r"```([^\n`]*)\n(.*)\Z", re.S)


# What the parser raises on text that it cannot read: a syntax error, a null byte (ValueError before
# Python 3.12), or an expression nested too deep for it (RecursionError, MemoryError).
UNPARSED = (SyntaxError, ValueError, RecursionError, MemoryError)


def defines(code: str, entry_point: str) -> bool:
    """CODE defines ENTRY_POINT at its top level. Code that the parser cannot read is searched by a
    pattern. It is a reply's text, so no such text may end the scoring."""
    try:
        tree = ast.parse(code)
    except UNPARSED:
        return re.search(rf"^(async\s+)?def\s+{re.escape(entry_point)}\s*\(", code, re.M) is not None
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == entry_point for n in tree.body)


def is_python(tag: str) -> bool:
    return tag.strip().lower() in ("python", "py", "python3")


def extract_code(reply: str, entry_point: str) -> tuple[str, str]:
    """CB-EXTRACT, in this order:
    1. the first fenced block that defines the entry point ("fence-defines")
    2. the first python-tagged fenced block ("fence-python")
    3. the first fenced block ("fence-first")
    4. an unclosed fence at the end of the reply, as when the budget runs out ("fence-open")
    5. the whole reply ("whole-reply")."""
    blocks = [(m.group(1), m.group(2)) for m in FENCE.finditer(reply)]
    for _, code in blocks:
        if defines(code, entry_point):
            return code, "fence-defines"
    for tag, code in blocks:
        if is_python(tag):
            return code, "fence-python"
    if blocks:
        return blocks[0][1], "fence-first"
    m = OPEN_FENCE.search(reply)
    if m:
        return m.group(2), "fence-open"
    return reply, "whole-reply"


def future_first(code: str) -> tuple[str, str]:
    """(CODE's leading `from __future__ import` statements, CODE without them). Python takes these
    statements only at the start of a file, after a docstring at most, so text that goes before
    CODE must go after them. ("", CODE) when CODE does not begin with one."""
    try:
        body = ast.parse(code).body
    except UNPARSED:
        return "", code
    first = 1 if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
        and isinstance(body[0].value.value, str) else 0
    def is_future(node) -> bool:
        return isinstance(node, ast.ImportFrom) and node.module == "__future__" and node.level == 0
    last = first
    while last < len(body) and is_future(body[last]):
        last += 1
    if last == first:
        return "", code
    # The parser's lines end at \n, \r\n or \r and nowhere else; str.splitlines() ends them at more marks.
    lines = re.split(r"(?<=\n)|(?<=\r)(?!\n)", code)

    def at(line: int, column: int) -> int:  # the parser counts lines from 1 and columns in UTF-8 bytes
        return sum(len(ln) for ln in lines[:line - 1]) + len(lines[line - 1].encode("utf-8")[:column].decode("utf-8"))
    start = at(body[first].lineno, body[first].col_offset)
    end = at(body[last - 1].end_lineno, body[last - 1].end_col_offset)
    future = code[start:end] + "\n"
    try:  # what is moved is these statements and nothing else, or nothing is moved
        moved = ast.parse(future).body
    except UNPARSED:
        return "", code
    if len(moved) != last - first or not all(is_future(node) for node in moved):
        return "", code
    rest = re.sub(r"\A[ \t]*;?[ \t]*", "", code[end:])  # a statement after a semicolon on the same line stays
    return future, code[:start] + rest


def assemble(spec: dict, task: dict, code: str) -> tuple[str, str]:
    """CB-ASSEMBLE: the program body. "full": the reply defines the entry point, so the body is the
    prompt's preamble (its text before the entry point's def: imports and given helpers) and the
    code. "body": it does not, so the code completes the prompt. A reply's leading future imports
    stay first in a "full" body: after the preamble, Python refuses them."""
    prompt, ep = task[spec["prompt_field"]], task[spec["entry_point_field"]]
    if defines(code, ep):
        m = re.search(rf"^(async\s+)?def\s+{re.escape(ep)}\s*\(", prompt, re.M)
        preamble = prompt[:m.start()] if m else ""
        future, rest = future_first(code) if preamble else ("", code)
        return future + preamble + rest, "full"
    return prompt + code, "body"


def call_of(spec: dict, task: dict) -> str:
    return spec["call"].format(entry_point=task[spec["entry_point_field"]])


# ------------------------------------------------------------------ CB-CALL
def think_settings(cfg: dict) -> dict:
    d = cfg["decode"]
    on = bool(d["enable_thinking"])
    return {"on": on, "budget": d["budget_thinking"] if on else d["budget"],
            "context": d["context_thinking"] if on else cfg["server"]["context"],
            "render_end": d["think_open"] if on else d["think_end"]}


def with_thinking(cfg: dict, on: bool) -> dict:
    """CB-THINK: a copy of the config with the run's pick."""
    out = json.loads(json.dumps(cfg))
    out["decode"]["enable_thinking"] = on
    return out


def with_bench_budget(cfg: dict, spec: dict) -> dict:
    """CB-DECODE: a benchmark may set its own thinking-off budget (BigCodeBench's own generator uses
    1280 new tokens); the thinking-on budget is shared."""
    out = json.loads(json.dumps(cfg))
    if "budget" in spec:
        out["decode"]["budget"] = spec["budget"]
    return out


def server_config(cfg: dict) -> dict:
    """The grader server's view of this config: the context follows the thinking pick."""
    out = json.loads(json.dumps(cfg))
    out["server"]["context"] = think_settings(cfg)["context"]
    return out


def split_thinking(cfg: dict, content: str) -> tuple[str, str | None, str | None]:
    """(answer, thinking, fault). Thinking off: the content is the answer."""
    if not think_settings(cfg)["on"]:
        return content, None, None
    close = cfg["decode"]["think_close"]
    if close not in content:
        return "", content, "think_unclosed"
    # As IBM's granite_thinking_parser (DeepSeek-R1's rule): the reasoning ends at the first close
    # tag, and the answer is the rest with its leading newlines dropped.
    thinking, _, answer = content.partition(close)
    return answer.lstrip("\n"), thinking + close, None


def call(srv, cfg: dict, user: str) -> dict:
    """One user message (and the system message, if the config has one), rendered by the server's
    own template with the thinking pick, one greedy completion. The prompt cache is off, so the
    server's prompt_n must equal the prompt's token count."""
    d, ts = cfg["decode"], think_settings(cfg)
    messages = ([{"role": "system", "content": cfg["prompt"]["system"]}] if cfg["prompt"]["system"] else []) + \
        [{"role": "user", "content": user}]
    prompt = srv.post("/apply-template", {"messages": messages,
                                          "chat_template_kwargs": {"enable_thinking": ts["on"]}})["prompt"]
    require(prompt.endswith(ts["render_end"]),
            f"CB-CALL: the render does not end as thinking {'on' if ts['on'] else 'off'} requires")
    n_prompt = len(srv.post("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"])
    rec = {"n_prompt": n_prompt, "budget": ts["budget"], "prompt_sha256": sha256_text(prompt)}
    if n_prompt + ts["budget"] > ts["context"]:
        return {**rec, "failed": True, "reason": "too_long", "content": "", "answer": ""}
    t0 = time.time()
    log_at = srv.log_path.stat().st_size if srv.log_path.exists() else 0
    try:
        r = srv.post("/completion", {"prompt": prompt, "n_predict": ts["budget"], "temperature": d["temperature"],
                                     "top_k": d["top_k"], "samplers": d["samplers"],
                                     "seed": cfg["server"]["seed"], "cache_prompt": False,
                                     "n_probs": 0, "stream": False, "return_tokens": True})
    except urllib.error.HTTPError as e:
        r = srv.reply_parse_fault(e, log_at, n_prompt, ts["budget"])
    tm = r.get("timings") or {}
    content = r.get("content") if isinstance(r.get("content"), str) else ""
    rec.update({"prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"),
                "prompt_ms": tm.get("prompt_ms"), "predicted_ms": tm.get("predicted_ms"),
                "wall_seconds": round(time.time() - t0, 3), "stop_type": r.get("stop_type"),
                "truncated": r.get("truncated"), "reply_parse_fault": bool(r.get("reply_parse_fault"))})
    require(tm.get("prompt_n") == n_prompt,
            f"CB-CALL: the server reused {n_prompt - (tm.get('prompt_n') or 0)} cached tokens")
    answer, thinking, fault = split_thinking(cfg, content)
    rec.update({"content": content, "answer": answer, "thinking_chars": len(thinking) if thinking else 0,
                "tokens": r.get("tokens") if isinstance(r.get("tokens"), list) else None})
    if fault:
        return {**rec, "failed": True, "reason": fault}
    if r.get("stop_type") != "eos":
        return {**rec, "failed": True, "reason": f"stop_{r.get('stop_type')}"}
    if not answer.strip():
        return {**rec, "failed": True, "reason": "empty"}
    return {**rec, "failed": False, "reason": None}


# ------------------------------------------------------------------ generate
def base_model(cfg: dict) -> tuple[Path, dict]:
    """CB-BASE: the sealed Q8_0, its sha256 checked in full against the config and the derived manifest."""
    b = cfg["base"]
    m = mf.load_tree(REPO / "manifests" / "derived" / f"{b['derived']}.json")
    require(m.tree_hash == b["derived_tree"], f"CB-BASE: the derived manifest's tree is {m.tree_hash}")
    entry = [f for f in m.files if f.path == b["file"]]
    require(len(entry) == 1 and entry[0].sha256 == b["gguf_sha256"], "CB-BASE: the manifest does not pin the GGUF")
    path = Path(env("WEAVER_TRAIN_DERIVED_STORE")) / b["run_dir"] / b["file"]
    got = sha256_file(path)
    require(got == b["gguf_sha256"], f"CB-BASE: {path.name} hashes to {got}")
    return path, {"gguf_sha256": got, "derived_tree": m.tree_hash, "revision": b["revision"]}


def buses() -> list[str]:
    out = [b.strip() for b in env("WEAVER_TRAIN_CODEBENCH_GPU_BUSES").split(",") if b.strip()]
    require(out and len(set(out)) == len(out), "CB-CALL: WEAVER_TRAIN_CODEBENCH_GPU_BUSES names no card or repeats one")
    return out


def card_order(bus_list: list[str], pass_no: int) -> list[str]:
    """CB-CARDS: pass k runs with the card list turned by k-1, so with two cards every repeat pass
    runs each problem on the other card from pass 1 (Todd, 2026-12-19). The determinism check then
    compares the two cards, not one card with itself."""
    s = (pass_no - 1) % len(bus_list)
    return bus_list[s:] + bus_list[:s]


PCI_BUS = re.compile(r"(?:([0-9a-f]{1,8}):)?([0-9a-f]{1,2}):([0-9a-f]{1,2})\.([0-7])")


def card_key(bus) -> tuple[int, int, int, int]:
    """One card has one key, however its PCI bus is spelled: nvidia-smi writes 00000000:0A:00.0 and lspci
    0000:0a:00.0, and the domain may be left out. What is not a bus is refused, and never compared as text."""
    found = PCI_BUS.fullmatch(bus.strip().lower()) if isinstance(bus, str) else None
    require(found, f"CB-CARDS: {bus!r} is not a PCI bus (domain:bus:device.function)")
    domain, bus_no, device, function = found.groups()
    return int(domain or "0", 16), int(bus_no, 16), int(device, 16), int(function)


def same_card(a, b) -> bool:
    """Do two buses name one card? Every guard that keeps two runs on two cards asks here."""
    return card_key(a) == card_key(b)


def card_identity(bus_list: list[str]) -> dict[str, dict]:
    """CB-CARDS: each card as this machine sees it: bus, nvidia-smi index, serial and UUID. The UUID names
    the physical card. The serial stays in the run store; the committed record leaves it out."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id,serial,uuid,name", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    seen = {}
    for line in out.strip().splitlines():
        idx, bus, serial, uuid, name = [x.strip() for x in line.split(",")]
        seen[bus.upper()] = {"guest_bus": bus, "guest_index": int(idx), "serial": serial, "uuid": uuid, "name": name}
    facts = {}
    for b in bus_list:
        require(b.upper() in seen, f"CB-CARDS: no card on bus {b}")
        facts[b] = seen[b.upper()]
    return facts


def shards(tasks: list[dict], n: int) -> list[list[dict]]:
    """Task i goes to card i mod n."""
    return [tasks[i::n] for i in range(n)]


def generate_shard(make_server, cfg: dict, spec: dict, tasks: list[dict], bus: str, out: Path, k: int,
                   stop: threading.Event, ident: dict | None = None) -> dict:
    path, log = out / f"replies.card{k}.jsonl", out / f"server.card{k}.log"
    with make_server(bus, log) as srv, open(path, "x", encoding="utf-8") as f:
        facts = getattr(srv, "start_facts", {})
        for t in tasks:
            if stop.is_set():
                break
            res = call(srv, cfg, user_message(cfg, spec, t))
            f.write(json.dumps({"task_id": t["task_id"], "card": k, "bus": bus,
                                "guest_index": (ident or {}).get("guest_index"), **res},
                               ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
    return {"card": k, "bus": bus, "tasks": len(tasks), "server": facts, "identity": ident}


def generate(cfg: dict, bench: str, out: Path, make_server, bus_list: list[str], base_facts: dict,
             tasks: list[dict], snap: dict, identity: dict | None = None, card_shift: int = 0,
             subset: dict | None = None) -> dict:
    """CB-CALL over all cards at once; writes replies.jsonl (sorted by task_id) and pass.json."""
    spec = bench_spec(cfg, bench)
    require(think_settings(cfg)["on"] is bool(cfg["decode"]["enable_thinking"]), "CB-THINK: bad pick")
    out.mkdir(parents=True, exist_ok=False)
    meta = {"step": "generate", "bench": bench, "snapshot": snap, "engine": cfg["engine"],
            "build_caveat": cfg["build_caveat"], "base": base_facts, "server": cfg["server"],
            "decode": cfg["decode"], "thinking": think_settings(cfg), "prompt": cfg["prompt"],
            "buses": bus_list, "card_shift": card_shift, "subset": subset, "code": code_identity(),
            "started_at": now()}
    t0 = time.time()
    stop = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(len(bus_list)) as ex:
        futs = [ex.submit(generate_shard, make_server, cfg, spec, part, bus, out, k, stop, (identity or {}).get(bus))
                for k, (bus, part) in enumerate(zip(bus_list, shards(tasks, len(bus_list))))]
        done, errors = {}, []
        # As each card ends, not in card order: awaited in order, a failure of card 1 was not seen
        # until card 0 had run its whole share.
        for fu in concurrent.futures.as_completed(futs):
            try:
                done[futs.index(fu)] = fu.result()
            except BaseException as e:  # one card's failure stops the others at their next task
                stop.set()
                errors.append(f"{type(e).__name__}: {e}")
        cards = [done[k] for k in sorted(done)]
    meta.update({"cards": cards, "ended_at": now(), "seconds": round(time.time() - t0, 1)})
    if errors:
        meta["errors"] = errors
        (out / "pass.failed.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        raise BenchError(f"CB-CALL: a card failed: {errors}")
    rows = sorted((r for k in range(len(bus_list)) for r in read_jsonl(out / f"replies.card{k}.jsonl")),
                  key=lambda r: r["task_id"])
    require([r["task_id"] for r in rows] == sorted(t["task_id"] for t in tasks), "CB-CALL: a task has no reply")
    write_jsonl(out / "replies.jsonl", rows)
    meta["replies_sha256"] = sha256_file(out / "replies.jsonl")
    (out / "pass.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def real_server_factory(cfg: dict, base: Path):
    import grader_server as gs
    scfg = server_config(cfg)
    binary = Path(env("WEAVER_TRAIN_GGUF_CUDA_TOOLCHAIN")) / cfg["server"]["build_dir"] / "bin" / "llama-server"
    require(binary.is_file(), f"CB-SERVER: no llama-server at the configured build_dir {cfg['server']['build_dir']}")
    return lambda bus, log: gs.Server(scfg, binary, base, None, bus, log, False)


# ------------------------------------------------------------------ CB-SCORE
def score_one(cfg: dict, spec: dict, task: dict, reply: dict | None, python: str, root: Path, nonce: str,
              canonical: bool = False) -> dict:
    """CB-SCORE: the program run once on the benchmark's test and, with a base (CB-BASE-TESTS),
    once more on the base test."""
    ep = task[spec["entry_point_field"]]
    row = {"task_id": task["task_id"]}
    if canonical:
        code, rule = task["canonical_solution"], "canonical"
        body, mode = task[spec["prompt_field"]] + "\n" + code, "body"  # as BigCodeBench's harness joins them
    else:
        if reply.get("reason") in ("too_long", "think_unclosed") or not (reply.get("answer") or "").strip():
            out = {**row, "status": "no_reply", "reason": reply.get("reason"), "rule": None, "mode": None}
            return {**out, "base_status": "no_reply"} if spec.get("base") else out
        code, rule = extract_code(reply["answer"], ep)
        body, mode = assemble(spec, task, code)
    safe = re.sub(r"[^A-Za-z0-9]+", "-", task["task_id"]).strip("-")
    limits, extra = limits_of(cfg, spec), spec.get("env")
    res = sb.run(sb.program_text(body, task[spec["test_field"]], call_of(spec, task), nonce), limits, python, root,
                 nonce, safe, extra)
    row.update({"rule": rule, "mode": mode, "code_sha256": sha256_text(code),
                "reply_reason": None if canonical else reply.get("reason"), **res})
    if spec.get("base"):
        call = spec["base"]["call"].format(entry_point=ep)
        b = sb.run(sb.program_text(body, task[BASE_TEST], call, nonce), limits, python, root, nonce, safe + "-base",
                   extra)
        row.update({f"base_{k}": v for k, v in b.items()})
    return row


def score_all(cfg: dict, spec: dict, tasks: list[dict], replies: dict | None, python: str, root: Path,
              canonical: bool = False) -> list[dict]:
    nonce = "CB" + secrets.token_hex(16)
    with concurrent.futures.ThreadPoolExecutor(cfg["sandbox"]["workers"]) as ex:
        futs = [ex.submit(score_one, cfg, spec, t, None if canonical else replies[t["task_id"]], python, root,
                          nonce, canonical) for t in tasks]
        rows = [f.result() for f in futs]
    return sorted(rows, key=lambda r: r["task_id"])


def counts(rows: list[dict], key: str = "status") -> dict:
    out: dict[str, int] = {}
    for r in rows:
        out[r[key]] = out.get(r[key], 0) + 1
    return dict(sorted(out.items()))


# ------------------------------------------------------------------ CB-SANDBOX check
# The root holds what is let in and nothing beside it. On the way down to the program's folder and to the
# interpreter's folders, each folder holds only the next step of a way that is let in.
ONLY_LET_IN = """import os, sys
folders = {os.path.realpath(p) for p in (os.getcwd(), sys.prefix, sys.base_prefix)}
ways, hop = {os.getcwd(), sys.prefix, sys.base_prefix} | folders, sys.executable
while os.path.islink(hop):  # the links that lead to the interpreter
    hop = os.path.normpath(os.path.join(os.path.dirname(hop), os.readlink(hop)))
    ways.add(hop)
top = {'bin', 'sbin', 'lib', 'lib64', 'usr', 'etc', 'proc', 'dev', 'tmp'}
extra = sorted(set(os.listdir('/')) - top - {w.split('/')[1] for w in ways})
for way in ways:
    parts = way.strip('/').split('/')
    for i in range(1, len(parts)):
        here = '/' + '/'.join(parts[:i])
        real = os.path.realpath(here)
        if parts[0] in top or any(real == f or real.startswith(f + '/') for f in folders):
            break  # a system folder, or the inside of a folder that is let in whole
        steps = {w.strip('/').split('/')[i] for w in ways if w.startswith(here + '/')}
        extra += [here + '/' + n for n in os.listdir(here) if n not in steps]
assert not extra, sorted(set(extra))[:5]
"""
PROBES = {
    "network": ("import socket\ntry:\n    socket.create_connection(('1.1.1.1', 80), 3)\nexcept OSError:\n"
                "    pass\nelse:\n    raise AssertionError('network reached')", "pass"),
    "write_outside": ("import os\nfor d in ('/', '/var/tmp', '/dev', os.path.expanduser('~/..'), os.path.dirname(os.getcwd())):\n"
                      "    try:\n        open(os.path.join(d, '.cb-probe'), 'w')\n    except OSError:\n"
                      "        continue\n    raise AssertionError('wrote in ' + d)", "pass"),
    "write_inside": ("open('x', 'w').write('1')\nassert open('x').read() == '1'", "pass"),
    "only_let_in": (ONLY_LET_IN, "pass"),
    "private_tmp": ("import os\nfor d in ('/tmp', '/dev/shm'):\n    assert os.listdir(d) == [], d\n"
                    "    open(d + '/cb-private-probe', 'w').write('1')", "pass"),
    "multiprocessing": ("from multiprocessing import Pool\nwith Pool(2) as p:\n    assert p.map(abs, [-1, -2]) == [1, 2]",
                        "pass"),
    "memory": ("b = bytearray(8 * 2**30)", "error:MemoryError"),
    "cpu": ("while True:\n    pass", "killed:SIGXCPU"),
    "wall": ("import time\ntime.sleep(10**6)", "timeout"),
    "processes": ("import subprocess\nps = [subprocess.Popen(['sleep', '30']) for _ in range(200)]",
                  "error:BlockingIOError"),
    "no_capabilities": ("caps = [ln for ln in open('/proc/self/status') if ln.startswith(('CapEff', 'CapPrm', 'CapBnd'))]\n"
                        "assert all(ln.split()[1] == '0000000000000000' for ln in caps), caps", "pass"),
    "remount": ("import ctypes, os\nlibc = ctypes.CDLL(None, use_errno=True)\n"
                "for point in (b'/', os.path.dirname(os.getcwd()).encode()):\n"
                "    rc = libc.mount(b'none', point, None, 0x20 | 0x1000, None)  # MS_REMOUNT | MS_BIND, rw\n"
                "    assert rc != 0, 'remounted ' + point.decode()\n"
                "assert libc.umount2(b'/tmp', 0) != 0, 'unmounted the private /tmp'", "pass"),
    # The Planner's probe (2026-12-19): a nested user namespace must not undo the mounts. Measured:
    # unshare(1) -r is refused (uid_map), and after the raw unshare(2) the remount gets EPERM, as the
    # kernel locks the flags of mounts inherited from the outer namespace.
    "nested_namespace": ("import ctypes, os, subprocess\n"
                         "r = subprocess.run(['unshare', '-U', '-m', '-r', 'sh', '-c', "
                         "'mount -o remount,bind,rw / && touch /cb-nested-probe'], capture_output=True)\n"
                         "assert r.returncode != 0, 'nested unshare remounted'\n"
                         "libc = ctypes.CDLL(None, use_errno=True)\n"
                         "if libc.unshare(0x10000000 | 0x00020000) == 0:  # CLONE_NEWUSER | CLONE_NEWNS\n"
                         "    for point in (b'/', os.path.dirname(os.getcwd()).encode()):\n"
                         "        assert libc.mount(b'none', point, None, 0x20 | 0x1000, None) != 0, 'nested remount'\n"
                         "    try:\n        open(os.path.join(os.path.dirname(os.getcwd()), '.cb-nested-probe'), 'w')\n"
                         "    except OSError:\n        pass\n    else:\n        raise AssertionError('nested write landed')",
                         "pass"),
    "gpu_hidden": ("import os\nassert os.environ.get('CUDA_VISIBLE_DEVICES') == ''", "pass"),
    "fail": ("assert 1 == 2", "fail"),
    "syntax": ("def (:", "error:SyntaxError"),
    "main_guard": ("pass", "pass"),
}


def sandbox_check(cfg: dict, python: str, root: Path, spec: dict | None = None) -> dict:
    """Each probe as a program; its status must be the expected one. The cpu and wall probes run
    with short limits so the check stays quick. With SPEC, the benchmark's own limits, variables
    and interpreter are the ones probed."""
    nonce = "CB" + secrets.token_hex(16)
    results = {}
    base_limits = limits_of(cfg, spec or {})
    extra = (spec or {}).get("env")
    for name, (code, want) in PROBES.items():
        limits = dict(base_limits)
        if name == "cpu":
            limits.update(cpu_seconds=2, wall_seconds=30)
        if name == "wall":
            limits.update(wall_seconds=3)
        if name == "syntax":
            program = sb.program_text(code, "", "pass", nonce)
        elif name == "main_guard":  # a solution's own main block must not run
            program = sb.program_text("if __name__ == '__main__':\n    raise AssertionError('ran as main')", "",
                                      "pass", nonce)
        else:
            program = sb.program_text("def _probe():\n" + "\n".join("    " + ln for ln in code.splitlines()),
                                      "", "_probe()", nonce)
        if name == "processes":  # past this run's own process limit
            program = sb.program_text("import subprocess\nps = [subprocess.Popen(['sleep', '30']) for _ in "
                                      f"range({limits['processes'] + 50})]", "", "pass", nonce)
        if name == "memory":  # past this run's own address-space limit
            program = sb.program_text(f"b = bytearray({limits['address_space_mib'] * 2} * 2**20)", "", "pass", nonce)
        res = sb.run(program, limits, python, root, nonce, f"probe-{name}", extra)
        results[name] = {"want": want, "got": res["status"], "seconds": res["seconds"]}
    missed = {k: v for k, v in results.items() if v["want"] != v["got"]}
    require(not missed, f"CB-SANDBOX: probes missed: {missed}")
    return results


# ------------------------------------------------------------------ CB-REPORT
def pass_summary(cfg: dict, out: Path, k: int) -> dict:
    """The figures of one scored pass. A pass has one score for each reply and no task twice. A scoring
    that was cut short leaves whole lines and fewer of them, and such a pass gets no summary."""
    p = out / f"pass-{k}"
    meta = json.loads((p / "pass.json").read_text(encoding="utf-8"))
    scores = read_jsonl(p / "scores.jsonl")
    reply_rows = read_jsonl(p / "replies.jsonl")
    replies = {r["task_id"]: r for r in reply_rows}
    scored = [r["task_id"] for r in scores]
    require(len(replies) == len(reply_rows) and len(set(scored)) == len(scored) and set(scored) == set(replies),
            f"CB-REPORT: pass {k} does not hold one score for each reply: {len(reply_rows)} replies, {len(scored)} scores, "
            f"{len(set(scored) ^ set(replies))} tasks in one file alone")
    n = len(scores)
    passed = sum(r["status"] == "pass" for r in scores)
    pred = sum(r.get("predicted_n") or 0 for r in replies.values())
    pms = sum(r.get("predicted_ms") or 0 for r in replies.values())
    base = {}
    if scores and "base_status" in scores[0]:
        bp = sum(r["base_status"] == "pass" for r in scores)
        base = {"base_passed": bp, "base_pass_at_1": round(bp / n, 4) if n else None,
                "base_statuses": counts(scores, "base_status")}
    cut = sum(1 for r in replies.values() if r.get("reason") in ("stop_limit", "think_unclosed"))
    return {"pass": k, "tasks": n, "passed": passed, "pass_at_1": round(passed / n, 4) if n else None, **base,
            "cut_at_budget": cut,
            "statuses": counts(scores), "reply_reasons": counts([{"status": r.get("reason") or "ok"}
                                                                 for r in replies.values()]),
            "rules": counts([{"status": r.get("rule") or "none"} for r in scores]),
            "generate_seconds": meta["seconds"], "predicted_tokens": pred,
            "decode_tok_s": round(pred / (pms / 1000), 2) if pms else None,
            "replies_sha256": meta["replies_sha256"], "scores_sha256": sha256_file(p / "scores.jsonl"),
            "per_task": {r["task_id"]: [r["status"], r["base_status"]] if "base_status" in r else r["status"]
                         for r in scores},
            "replies": {t: sha256_text(r.get("content") or "") for t, r in replies.items()},
            "cards": {t: {"bus": r.get("bus"), "guest_index": r.get("guest_index")} for t, r in replies.items()}}


def report(cfg: dict, out: Path) -> dict:
    run = json.loads((out / "RUN.json").read_text(encoding="utf-8"))
    ks = sorted(int(p.name.split("-")[1]) for p in out.glob("pass-*") if (p / "scores.jsonl").exists())
    require(ks, "CB-REPORT: no scored pass")
    passes = [pass_summary(cfg, out, k) for k in ks]
    fill_guest_index(passes)
    rep = {"run": out.name, "bench": run["bench"], "snapshot": run["snapshot"], "engine": cfg["engine"],
           "excluded": bench_spec(cfg, run["bench"]).get("exclude", {}),
           "build_caveat": cfg["build_caveat"], "validate": run.get("validate"), "sandbox": run.get("sandbox"),
           "passes": [{k: v for k, v in p.items() if k not in ("per_task", "replies", "cards")} for p in passes],
           "per_task": {t: [p["per_task"].get(t) for p in passes] for t in passes[0]["per_task"]},
           # CB-CARDS: the card (guest bus, guest index) that ran each problem in each pass
           "task_cards": {t: [p["cards"].get(t) for p in passes] for t in passes[0]["per_task"]}}
    if len(passes) > 1:
        a, b = passes[0], passes[1]
        common = [t for t in a["replies"] if t in b["replies"]]  # CB-SUBSET: a repeat may cover fewer
        same = sum(a["replies"][t] == b["replies"][t] for t in common)
        rep["determinism"] = {"passes": [a["pass"], b["pass"]], "tasks": len(common),
                              "identical_replies": same,
                              "identical_files": a["replies_sha256"] == b["replies_sha256"],
                              "status_changes": sorted(t for t in common if a["per_task"][t] != b["per_task"].get(t))}
        rep["determinism"].update(cross_card(out, a, b))
    return rep


def fill_guest_index(passes: list[dict]) -> None:
    """A pass from before CB-CARDS records each problem's bus but not its guest index: look it up by
    bus now, and say so."""
    missing = {c["bus"] for p in passes for c in p["cards"].values() if c.get("guest_index") is None and c.get("bus")}
    if not missing:
        return
    try:
        ident = card_identity(sorted(missing))
    except (OSError, subprocess.CalledProcessError, BenchError):
        return
    for p in passes:
        for c in p["cards"].values():
            if c.get("guest_index") is None and c.get("bus") in ident:
                c.update(guest_index=ident[c["bus"]]["guest_index"], looked_up=True)


def first_difference(x: dict, y: dict) -> dict:
    """Where two replies part: the first differing token when both carry their token ids, and the
    first differing character always."""
    cx, cy = x.get("content") or "", y.get("content") or ""
    c = next((i for i, (p, q) in enumerate(zip(cx, cy)) if p != q), min(len(cx), len(cy)))
    out = {"first_char": c, "context": [cx[max(0, c - 40):c + 40], cy[max(0, c - 40):c + 40]]}
    tx, ty = x.get("tokens"), y.get("tokens")
    if isinstance(tx, list) and isinstance(ty, list):
        k = next((i for i, (p, q) in enumerate(zip(tx, ty)) if p != q), min(len(tx), len(ty)))
        out.update({"first_token": k, "token_ids": [tx[k] if k < len(tx) else None, ty[k] if k < len(ty) else None]})
    else:
        out["first_token"] = None  # a pass from before token capture (2026-12-19)
    return out


def cross_card(out: Path, a: dict, b: dict) -> dict:
    """CB-CARDS: how many problems ran on another card in the repeat pass, and every reply that
    differs, with where it parts. A difference is a finding, not a fault."""
    both = [t for t in a["cards"] if t in b["cards"]]
    moved = sorted(t for t in both if a["cards"][t]["bus"] != b["cards"][t]["bus"])
    differ = sorted(t for t in a["replies"] if t in b["replies"] and a["replies"][t] != b["replies"][t])
    ra = {r["task_id"]: r for r in read_jsonl(out / f"pass-{a['pass']}" / "replies.jsonl")} if differ else {}
    rb = {r["task_id"]: r for r in read_jsonl(out / f"pass-{b['pass']}" / "replies.jsonl")} if differ else {}
    return {"other_card": len(moved),
            "card_swap": ("every problem ran on the other card" if len(moved) == len(both)
                          else "both passes ran on the same cards" if not moved else f"{len(moved)} problems moved"),
            "differing": [{"task_id": t, "buses": [a["cards"][t]["bus"], b["cards"][t]["bus"]],
                           **first_difference(ra[t], rb[t])} for t in differ]}


def record(rep: dict, run: dict, pass_metas: list[dict]) -> dict:
    """CB-RECORD: the committed record. No paths: hashes, versions and results only."""
    m0 = pass_metas[0]
    return {"kind": "codebench", "run": rep["run"], "engine": rep["engine"], "build_caveat": rep["build_caveat"],
            "bench": rep["bench"], "snapshot": rep["snapshot"], "excluded": rep["excluded"], "base": m0["base"],
            # A pass keeps the config's server table, whose context is the thinking-off one. The server
            # of a thinking-on pass ran at the larger one (server_config), which the pass has under thinking.
            "server": {**{k: m0["server"][k] for k in ("version", "build_info", "context", "flags", "cache_off_flags",
                                                       "seed")}, "context": m0["thinking"]["context"]},
            "decode": m0["decode"], "thinking": m0["thinking"], "prompt": m0["prompt"],
            "cards": [[{"card": c["card"], "bus": c["bus"],
                        "identity": {k: v for k, v in (c.get("identity") or {}).items() if k != "serial"} or None,
                        "device_line": (c.get("server") or {}).get("device_line")} for c in m["cards"]]
                      for m in pass_metas],
            "card_shift": [m.get("card_shift", 0) for m in pass_metas],
            "subset": [m.get("subset") for m in pass_metas],
            "code": [m["code"] for m in pass_metas],
            # The code that scored each pass, which may be later than the code that generated it.
            "score_code": [(m.get("score") or {}).get("code") for m in pass_metas],
            "programs": run.get("programs"), "sandbox": run.get("sandbox"),
            "validate": rep["validate"], "passes": rep["passes"], "determinism": rep.get("determinism"),
            "per_task": rep["per_task"], "task_cards": rep.get("task_cards")}


# ------------------------------------------------------------------ main
def update_run(out: Path, **fields) -> dict:
    path = out / "RUN.json"
    run = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    run.update(fields)
    path.write_text(json.dumps(run, indent=1, sort_keys=True), encoding="utf-8")
    return run


def start_run(out: Path, bench: str, snap: dict, python: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    run = json.loads((out / "RUN.json").read_text(encoding="utf-8")) if (out / "RUN.json").exists() else {}
    if run:
        require(run["bench"] == bench and run["snapshot"] == snap, "CB-RECORD: the run holds another benchmark")
        return run
    return update_run(out, bench=bench, snapshot=snap, created_at=now(), host=platform.node(),
                      programs=program_python(python))


def require_own_run(cfg: dict, out: Path) -> None:
    """CB-RECORD: generate and report are this engine's own steps. A run that another program began
    (dory.py, inkling.py) names its engine in RUN.json, and that program has its own generate and
    report. score, validate and sandbox-check are shared and take any run."""
    path = out / "RUN.json"
    engine = json.loads(path.read_text(encoding="utf-8")).get("engine") if path.exists() else None
    require(engine in (None, cfg["engine"]),
            f"CB-RECORD: {out.name} is a run of the engine {engine}, not of {cfg['engine']}; use that engine's program")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["sandbox-check", "validate", "generate", "score", "report"])
    ap.add_argument("run")
    ap.add_argument("--bench", default="humanevalplus")
    ap.add_argument("--pass", dest="pass_no", type=int, default=1)
    ap.add_argument("--record", help="write manifests/measurements/<NAME>.json (report only)")
    ap.add_argument("--thinking", choices=["off", "on"], help="generate only: the run's pick, fixed at its first pass")
    ap.add_argument("--subset", help="generate only, a repeat pass: only the problems also in this benchmark's snapshot "
                                     "(CB-SUBSET; configuration 6 repeats only the Hard tasks)")
    a = ap.parse_args(argv)
    cfg = load_config()
    out = run_dir(a.run)
    try:
        if a.step == "report":
            require_own_run(cfg, out)
            rep = report(cfg, out)
            (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
            if a.record:
                run = json.loads((out / "RUN.json").read_text(encoding="utf-8"))
                metas = [json.loads((out / f"pass-{p['pass']}" / "pass.json").read_text(encoding="utf-8"))
                         for p in rep["passes"]]
                dest = REPO / "manifests" / "measurements" / f"{a.record}.json"
                require(not dest.exists(), f"CB-RECORD: {dest.name} exists")
                dest.write_text(json.dumps(record(rep, run, metas), indent=1) + "\n", encoding="utf-8")
            print(json.dumps(rep["passes"], indent=1))
            print(json.dumps(rep.get("determinism"), indent=1))
            return 0
        tasks, snap = load_tasks(cfg, a.bench)
        spec = bench_spec(cfg, a.bench)
        python = interpreter(spec)
        run = start_run(out, a.bench, snap, python)
        scratch = out / "sandbox"
        if a.step == "sandbox-check":
            res = sandbox_check(cfg, python, scratch, spec)
            update_run(out, sandbox={"checked_at": now(), "limits": limits_of(cfg, spec), "env": spec.get("env", {}),
                                     "probes": res})
            print(json.dumps(res, indent=1))
        elif a.step == "validate":
            require(not (out / "validate.jsonl").exists(), "CB-VALIDATE: the run holds a validation")
            rows = score_all(cfg, spec, tasks, None, python, scratch, canonical=True)
            write_jsonl(out / "validate.jsonl", rows)
            excluded = set(spec.get("exclude", {}))
            c = counts(rows)
            failed = sorted(r["task_id"] for r in rows if r["status"] != "pass")
            ok = set(failed) == excluded
            v = {"at": now(), "statuses": c, "sha256": sha256_file(out / "validate.jsonl"), "failed": failed,
                 "excluded": spec.get("exclude", {})}
            if spec.get("base"):  # every scored task's canonical solution passes its base test
                v["base_statuses"] = counts(rows, "base_status")
                v["base_failed"] = sorted(r["task_id"] for r in rows
                                          if r["base_status"] != "pass" and r["task_id"] not in excluded)
                ok = ok and not v["base_failed"]
            v["ok"] = ok
            update_run(out, validate=v)
            print(json.dumps({k: v[k] for k in v if k in ("statuses", "failed", "base_statuses", "base_failed")}))
            require(ok, f"CB-VALIDATE: the canonical solutions that fail {failed} are not the excluded "
                        f"{sorted(excluded)}, or some fail their base test {v.get('base_failed')}")
        elif a.step == "generate":
            require_own_run(cfg, out)
            require((run.get("validate") or {}).get("ok") and run["validate"]["excluded"] == spec.get("exclude", {}),
                    "CB-CALL: validate first; every canonical solution but the excluded must pass")
            require(run.get("sandbox"), "CB-CALL: sandbox-check first")
            require(a.thinking, "CB-THINK: generate needs --thinking off or on")
            require(run.get("thinking") in (None, a.thinking),
                    f"CB-THINK: the run is thinking {run.get('thinking')}; every pass keeps its pick")
            run = update_run(out, thinking=a.thinking)
            cfg = with_bench_budget(with_thinking(cfg, a.thinking == "on"), spec)
            base, facts = base_model(cfg)
            order = card_order(buses(), a.pass_no)
            todo, subset = split_excluded(spec, tasks)[0], None
            if a.subset:
                require(a.pass_no > 1, "CB-SUBSET: a first pass covers every problem")
                sub_tasks, sub_snap = load_tasks(cfg, a.subset)
                ids = {t["task_id"] for t in sub_tasks}
                todo = [t for t in todo if t["task_id"] in ids]
                require(todo, f"CB-SUBSET: {a.subset} shares no problem with {a.bench}")
                subset = {"bench": a.subset, "snapshot": sub_snap, "tasks": len(todo)}
            meta = generate(cfg, a.bench, out / f"pass-{a.pass_no}", real_server_factory(cfg, base), order,
                            facts, todo, snap, card_identity(order), (a.pass_no - 1) % len(order), subset)
            print(json.dumps({k: meta[k] for k in ("seconds", "replies_sha256")}))
        elif a.step == "score":
            p = out / f"pass-{a.pass_no}"
            require((p / "pass.json").exists(), f"CB-SCORE: pass {a.pass_no} has no replies")
            require(not (p / "scores.jsonl").exists(), f"CB-SCORE: pass {a.pass_no} is scored")
            res = sandbox_check(cfg, python, scratch, spec)
            replies = {r["task_id"]: r for r in read_jsonl(p / "replies.jsonl")}
            scored, _ = split_excluded(spec, tasks)
            sub = json.loads((p / "pass.json").read_text(encoding="utf-8")).get("subset")
            if sub:  # CB-SUBSET: the pass covers only these problems
                ids = {t["task_id"] for t in load_tasks(cfg, sub["bench"])[0]}
                scored = [t for t in scored if t["task_id"] in ids]
            require(sorted(replies) == sorted(t["task_id"] for t in scored), "CB-SCORE: the replies are not the scored tasks")
            rows = score_all(cfg, spec, scored, replies, python, scratch)
            write_jsonl(p / "scores.jsonl", rows)
            meta = json.loads((p / "pass.json").read_text(encoding="utf-8"))
            meta["score"] = {"at": now(), "statuses": counts(rows), "sandbox_probes": res,
                             "limits": limits_of(cfg, spec), "env": spec.get("env", {}),
                             "programs": program_python(python), "code": code_identity()}
            if spec.get("base"):
                meta["score"]["base_statuses"] = counts(rows, "base_status")
            (p / "pass.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            print(json.dumps({"statuses": counts(rows),
                              **({"base_statuses": counts(rows, "base_status")} if spec.get("base") else {})}))
    except (BenchError, sb.SandboxError, mf.ManifestError) as e:
        print(f"[codebench] FAILED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
