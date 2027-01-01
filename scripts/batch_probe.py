"""s101 (docs/batch-replay-brief.md): run-to-run, solo shape and same-scale co-batching on one A6000.

The probe program (scripts/batch_probe/batch.cpp) links a llama.cpp CUDA build (BR-BUILD); this driver
builds it, renders the prompts, runs the measurement plans one probe process per step, and writes the
tables. Standard library only, apart from the grader's own modules for the prompt rule; run it with the
system python3 -I. The card helpers and the forward-run watch are s98's (scripts/context_room.py).

Commands (every output directory must be new; locations come from .env)::

    batch_probe.py build --out DIR [--toolchain DIR] [--library-build NAME] [--expect-commit PREFIX]
    batch_probe.py prompts --out DIR --state DB --run RUN_ID [--count 16]
    batch_probe.py run --plan NAME --build DIR --prompts DIR --out DIR --watch LOGDIR [--resume]
    batch_probe.py table --out DIR

Plans: smoke, m1a, m1b, m1-ste, m2, m3, m4 (BR-PLANS). A step that fails stops the plan and keeps the
records written so far. Before each step the card must be idle (BR-CARD); if it is not, the plan stops
cleanly before that step with the status "waited" and resumes only by a new command with --resume.
Nothing retries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sqlite3
import statistics
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE / "grader"))
import context_room as cr  # noqa: E402

REPO = cr.REPO
SOURCE = HERE / "batch_probe" / "batch.cpp"
PATH = cr.PATH
IDLE_MIB = 100
WINDOW, GEN, STE_WINDOW = 2048, 128, 16384
KS = (1, 2, 3, 4, 5, 8, 9, 16)
UBATCHES = (1, 8, 64, 256, 512, 2048)
CHUNKS = (1, 7, 64, 512)
OCCUPY_TOKENS = 1000
TIMED_REPEATS = 4  # the first is the warm-up; all four are compared


class BatchError(RuntimeError):
    pass


def require(cond, message: str) -> None:
    if not cond:
        raise BatchError(message)


def env(name: str) -> str:
    value = os.environ.get(name, "")
    require(value, f"BR-INSTRUMENT: {name} is not set (.env)")
    return value


def new_dir(path: Path) -> Path:
    try:
        return cr.new_dir(path)
    except cr.RoomError as e:
        raise BatchError(str(e).replace("CR-", "BR-")) from e


def commit_identity() -> dict:
    files = ["scripts/batch_probe.py", "scripts/batch_probe/batch.cpp", "scripts/context_room.py",
             "config/gguf-measure.toml"]
    return {"commit": cr.git("rev-parse", "HEAD"), "dirty": bool(cr.git("status", "--porcelain", "--", *files)),
            "files": {f: cr.sha256_file(REPO / f) for f in files}}


# ---------------------------------------------------------------------- build (BR-BUILD)
def build(out: Path, toolchain: Path | None, library_build: str, expect: str) -> dict:
    tool = toolchain or Path(env("WEAVER_TRAIN_GGUF_CUDA_TOOLCHAIN"))
    lib, src = tool / library_build, tool / "src"
    cxx = tomllib.loads((REPO / "config/gguf-measure.toml").read_text())["cuda"]["cxx"]
    commit = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True, env={"PATH": PATH}).stdout.strip()
    require(commit.startswith(expect), f"BR-BUILD: the library checkout is at {commit}, not {expect}")
    out = new_dir(out)
    binary = out / "batch"
    cmd = [f"/usr/bin/{cxx}", "-std=c++17", "-O2", "-Wall", "-Wextra", "-I", str(src / "include"),
           "-I", str(src / "ggml/include"), "-I", "/usr/local/cuda/include", str(SOURCE), "-o", str(binary),
           *cr.link_line(lib)]
    r = subprocess.run(cmd, capture_output=True, text=True, env={"PATH": PATH})
    (out / "build.log").write_text(r.stdout + r.stderr)
    require(r.returncode == 0, f"BR-BUILD: the build failed (exit {r.returncode}); see build.log")
    selftest = check_sha(binary, out)
    version = subprocess.run([f"/usr/bin/{cxx}", "--version"], capture_output=True, text=True,
                             env={"PATH": PATH}).stdout.splitlines()[0]
    rec = {"binary": str(binary), "binary_sha256": cr.sha256_file(binary), "source_sha256": cr.sha256_file(SOURCE),
           "library_commit": commit, "library_build": library_build, "compiler": version, "command": cmd,
           "warnings": bool((r.stdout + r.stderr).strip()), "selftest": selftest, "code": commit_identity(),
           "at": cr.now()}
    (out / "build.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def check_sha(binary: Path, out: Path) -> dict:
    """BR-HASH: the probe's own sha256 against hashlib, on fixed strings and 1 MiB of random bytes.
    No card: CUDA_VISIBLE_DEVICES is empty."""
    data = os.urandom(1 << 20)
    (out / "selftest.bin").write_bytes(data)
    r = subprocess.run([str(binary), "--selftest", str(out / "selftest.bin")], capture_output=True, text=True,
                       env={"PATH": PATH, "CUDA_VISIBLE_DEVICES": ""})
    got = json.loads(r.stdout.strip().splitlines()[-1])
    want = {"file_sha256": hashlib.sha256(data).hexdigest(), "abc": hashlib.sha256(b"abc").hexdigest(),
            "empty": hashlib.sha256(b"").hexdigest(), "million_a": hashlib.sha256(b"a" * 1000000).hexdigest()}
    bad = [k for k in want if got.get(k) != want[k]]
    require(r.returncode == 0 and not bad, f"BR-HASH: the probe's sha256 differs from hashlib on {bad}")
    (out / "selftest.bin").unlink()
    return {"checked": sorted(want), "ok": True}


# ---------------------------------------------------------------------- prompts (BR-PROMPTS)
def user_message(source: str) -> str:
    """The grader's user message for a translation call (grader.translate_pass)."""
    return "<<<TEXT\n" + source + "\nTEXT>>>"


def pick_rows(db: sqlite3.Connection, run_id: str) -> list[dict]:
    """Heldout rows of RUN_ID, by row id, with their bounce columns."""
    db.row_factory = sqlite3.Row
    rows = db.execute('SELECT b.* FROM bounce b JOIN samples s ON s.row_id = b.row_id '
                      'WHERE b.run_id = ? AND (\',\' || s."set" || \',\') LIKE \'%,heldout,%\' '
                      'ORDER BY b.row_id', (run_id,)).fetchall()
    return [dict(r) for r in rows]


class Renderer:
    """llama-server at the library build, on no card (CUDA_VISIBLE_DEVICES empty, -ngl 0): only its
    /apply-template and /tokenize endpoints are used, as the grader uses them."""

    def __init__(self, server: Path, model: str, log: Path):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = open(log, "wb")
        self.proc = subprocess.Popen(
            [str(server), "-m", model, "-ngl", "0", "-c", "4096", "--no-warmup", "--no-webui", "-t", "2",
             "--host", "127.0.0.1", "--port", str(self.port)],
            stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            env={"PATH": PATH, "HOME": os.environ.get("HOME", "/"), "CUDA_VISIBLE_DEVICES": ""})
        deadline = time.time() + 600
        while True:
            require(self.proc.poll() is None, "BR-PROMPTS: the render server exited; see its log")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            require(time.time() < deadline, "BR-PROMPTS: the render server did not come up")
            time.sleep(2)

    def post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def render(self, system: str, user: str) -> tuple[str, int]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.post("/apply-template", {"messages": messages,
                                               "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        n = len(self.post("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"])
        return prompt, n

    def close(self):
        self.proc.terminate()
        self.proc.wait(timeout=60)
        self.log.close()


def prompts(out: Path, state: Path, run_id: str, count: int) -> dict:
    import grader  # noqa: PLC0415  (the grader's own input rule)
    cfg = tomllib.loads((REPO / "config/grader.toml").read_text())
    db = sqlite3.connect(f"file:{state}?mode=ro", uri=True)
    texts = {n: t for n, t in db.execute("SELECT name, text FROM prompts")}
    for name in ("to_english", "to_ste"):
        require(hashlib.sha256(texts[name].encode()).hexdigest() == cfg["prompts"][name],
                f"BR-PROMPTS: the state's {name} prompt differs from the pin")
    rows = pick_rows(db, run_id)
    require(rows, f"BR-PROMPTS: no heldout rows for run {run_id}")
    out = new_dir(out)
    tool = Path(env("WEAVER_TRAIN_GGUF_CUDA_TOOLCHAIN"))
    rnd = Renderer(tool / cfg["server"]["build_dir"] / "bin" / "llama-server", env("WEAVER_TRAIN_BATCH_MODEL"),
                   out / "render-server.log")
    made, skipped = [], []
    try:
        for r in rows:
            if len(made) == count:
                break
            text, n = rnd.render(texts["to_english"], user_message(grader.input_of(r, "c")))
            require(text.endswith(cfg["decode"]["think_end"]), "BR-PROMPTS: the render lacks the empty think block")
            if n + GEN > WINDOW:
                skipped.append({"row_id": r["row_id"], "tokens": n})
                continue
            name = f"prompt-{len(made):02d}.txt"
            (out / name).write_text(text, encoding="utf-8")
            made.append({"file": name, "row_id": r["row_id"], "pass": "c", "tokens": n,
                         "sha256": hashlib.sha256(text.encode()).hexdigest()})
        require(len(made) == count, f"BR-PROMPTS: only {len(made)} rows fit the window of {WINDOW}")
        first = rows[0]
        text, n = rnd.render(texts["to_ste"], user_message(grader.input_of(first, "b")))
        (out / "to-ste-00.txt").write_text(text, encoding="utf-8")
        ste = {"file": "to-ste-00.txt", "row_id": first["row_id"], "pass": "b", "tokens": n,
               "sha256": hashlib.sha256(text.encode()).hexdigest()}
        require(n + GEN <= STE_WINDOW, f"BR-PROMPTS: the to_ste prompt ({n}) does not fit {STE_WINDOW}")
    finally:
        rnd.close()
    rec = {"run_id": run_id, "prompts": made, "skipped": skipped, "to_ste": ste, "code": commit_identity(),
           "at": cr.now()}
    (out / "prompts.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ---------------------------------------------------------------------- plans (BR-PLANS)
def step(tag: str, mode: str, prompts_: list[str], **kw) -> dict:
    return {"tag": tag, "mode": mode, "prompts": prompts_, **kw}


def p(i: int) -> str:
    return f"prompt-{i:02d}.txt"


def plan(name: str) -> list[dict]:
    """The steps of one plan. Reference directories are relative to the run directory."""
    if name == "smoke":
        return [step("smoke-ref", "solo", [p(0), p(1)], gen=16, dump="ref-smoke"),
                step("smoke-k1", "cobatch", [p(0)], gen=16, ref="ref-smoke"),
                step("smoke-k2", "cobatch", [p(0), p(1)], gen=16, ref="ref-smoke")]
    if name == "m1a":
        return [step("m1a", "solo", [p(0)], repeats=20, dump="ref-m1a")]
    if name == "m1b":
        return [step("m1b-00", "solo", [p(0)], dump="ref-m1b")] + \
               [step(f"m1b-{i:02d}", "solo", [p(0)], ref="ref-m1b") for i in range(1, 20)]
    if name == "m1-ste":
        return [step("m1-ste", "solo", ["to-ste-00.txt"], repeats=20, outputs="last", window=STE_WINDOW)]
    if name == "m2":
        ref = {"ref": "ref-m2"}
        out = [step("m2-ref", "solo", [p(0)], dump="ref-m2")]
        out += [step(f"m2-ubatch-{u}", "solo", [p(0)], ubatch=u, repeats=3, **ref) for u in UBATCHES]
        out += [step(f"m2-chunk-{c}", "solo", [p(0)], chunk=c, repeats=3, **ref) for c in CHUNKS]
        for occ in ("other", "removed"):
            for u in (0, 1):
                out.append(step(f"m2-occupy-{occ}-kvu{u}", "solo", [p(0)], occupy=occ, kv_unified=u, repeats=3,
                                occupy_prompt=p(1), **ref))
        out.append(step("m2-outputs-last", "solo", [p(0)], outputs="last", repeats=3, **ref))
        return out
    if name in ("m3", "m4"):
        lora = name == "m4"
        ref = f"ref-{name}"
        out = [step(f"{name}-ref", "solo", [p(i) for i in range(16)], dump=ref, lora=lora)]
        for k in KS:
            for pre, label in (("solo", "a"), ("joint", "b")):
                out.append(step(f"{name}{label}-k{k}", "cobatch", [p(i) for i in range(k)], prefill=pre,
                                repeats=TIMED_REPEATS, ref=ref, lora=lora))
        return out
    raise BatchError(f"BR-PLANS: no plan {name}")


def argv_of(s: dict, binary: str, prompts_dir: Path, out: Path, model: str, lora: str) -> list[str]:
    a = [binary, "--model", model, "--mode", s["mode"], "--records", str(out / "records" / f"{s['tag']}.jsonl"),
         "--window", str(s.get("window", WINDOW)), "--gen", str(s.get("gen", GEN)),
         "--ubatch", str(s.get("ubatch", 512)), "--chunk", str(s.get("chunk", 0)),
         "--outputs", s.get("outputs", "all"), "--repeats", str(s.get("repeats", 1)),
         "--prefill", s.get("prefill", "solo"), "--kv-unified", str(s.get("kv_unified", 0)), "--threads", "4"]
    for f in s["prompts"]:
        a += ["--prompt", str(prompts_dir / f)]
    if s.get("occupy"):
        a += ["--occupy", s["occupy"], "--occupy-prompt", str(prompts_dir / s["occupy_prompt"]),
              "--occupy-tokens", str(OCCUPY_TOKENS)]
    if s.get("lora"):
        a += ["--lora", lora]
    if s.get("ref"):
        a += ["--ref-dir", str(out / s["ref"])]
    if s.get("dump"):
        a += ["--dump-dir", str(out / s["dump"])]
    return a


# ---------------------------------------------------------------------- the card (BR-CARD)
def idle_index(bus: str, gpus: list[str], apps: list[str], used: dict[int, int]) -> int | None:
    """The card's index if it is idle (no compute process, under IDLE_MIB in use); None if it is busy."""
    want = cr.norm_bus(bus)
    found = [int(ln.split(",")[0]) for ln in gpus if cr.norm_bus(ln.split(",")[1]) == want]
    require(len(found) == 1, f"BR-CARD: no single card at bus {bus}")
    busy = [ln for ln in apps if cr.norm_bus(ln.split(",")[1]) == want]
    if busy or used.get(found[0], 0) >= IDLE_MIB:
        return None
    return found[0]


def card_now(bus: str) -> int | None:
    used = {int(i): int(m) for i, m in (ln.split(",") for ln in cr.smi(["--query-gpu=index,memory.used"]))}
    return idle_index(bus, cr.smi(["--query-gpu=index,pci.bus_id"]), cr.smi(["--query-compute-apps=pid,gpu_bus_id"]),
                      used)


# ---------------------------------------------------------------------- the watch (BR-WATCH)
def per_log_calls(d: Path, since: dict[str, int]) -> dict[str, tuple[list, list]]:
    """For each forward server log: its calls before the plan's start and its calls since. A log that
    began after the start has no calls before."""
    out = {}
    for p in sorted(d.glob("*.server.log")):
        data = p.read_bytes()
        at = since.get(p.name, 0)
        out[p.name] = (cr.calls(data[:at].decode("utf-8", errors="replace")),
                       cr.calls(data[at:].decode("utf-8", errors="replace")))
    return out


def same_run_change(per_log: dict[str, tuple[list, list]]) -> float | None:
    """The median relative change of the decode rate, each call during the plan against the median of
    the earlier calls of the same run (the same server log, so the same arm) with a like prompt length
    (s98's buckets of 2,048 tokens, three calls or more). Runs are never compared with each other: an
    adapter run decodes slower than a base run by itself. None until three calls can be compared."""
    ratios = []
    for before, during in per_log.values():
        by: dict[int, list[float]] = {}
        for n, r in before:
            by.setdefault(n // cr.BUCKET, []).append(r)
        ref = {k: statistics.median(v) for k, v in by.items() if len(v) >= 3}
        ratios += [r / ref[n // cr.BUCKET] - 1 for n, r in during if n // cr.BUCKET in ref]
    return statistics.median(ratios) if len(ratios) >= 3 else None


def watch(ctx: dict) -> None:
    per = per_log_calls(ctx["watch"], ctx["watch_at"])
    c = same_run_change(per)
    ctx["watch_last"] = {"before": sum(len(b) for b, _ in per.values() if b),
                         "during": sum(len(d) for b, d in per.values() if b), "change": c,
                         "method": "same-run", "at": cr.now()}
    if c is not None and abs(c) > cr.WATCH_LIMIT:
        raise BatchError(f"BR-WATCH: the forward run's decode rate moved by {c:+.1%}; the measurement stops")


# ---------------------------------------------------------------------- the run
def done_tags(out: Path) -> set[str]:
    f = out / "steps.jsonl"
    if not f.exists():
        return set()
    return {r["tag"] for r in map(json.loads, f.read_text().splitlines()) if r["verdict"] == "pass"}


def run_step(ctx: dict, s: dict) -> dict:
    index = card_now(ctx["bus"])
    if index is None:
        return {"tag": s["tag"], "verdict": "waited", "at": cr.now()}
    for d in ("dump",):
        if s.get(d):
            (ctx["out"] / s[d]).mkdir(exist_ok=False)
    log_path = ctx["out"] / "logs" / f"{s['tag']}.log"
    cmd = argv_of(s, ctx["binary"], ctx["prompts"], ctx["out"], ctx["model"], ctx["lora"])
    t0 = time.time()
    with open(log_path, "wb") as log, cr.Peak(index) as peak:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=log, stdin=subprocess.DEVNULL,
                           env={"PATH": PATH, "HOME": os.environ.get("HOME", "/"),
                                "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(index)})
    text = log_path.read_text(errors="replace")
    try:
        result = json.loads(r.stdout.decode().strip().splitlines()[-1])
    except (ValueError, IndexError):
        result = None
    engine = cr.parse_log(text)
    ok = r.returncode == 0 and (result or {}).get("status") == "ok"
    rec = {"tag": s["tag"], "step": s, "exit": r.returncode, "verdict": "pass" if ok else "stop", "result": result,
           "device_bus": engine["device_bus"], "model_mib": engine["model_mib"], "lora_mib": engine["lora_mib"],
           "smi_peak_mib": peak.peak, "seconds": round(time.time() - t0, 1), "commit": ctx["code"]["commit"],
           "log": str(log_path), "at": cr.now()}
    if engine["device_bus"] is None:
        if ok:  # a step that passed has loaded the model, and the load names the card
            rec["verdict"] = "stop"
            rec["error"] = "BR-CARD: the engine's log does not show its card"
    elif cr.norm_bus(engine["device_bus"]) != cr.norm_bus(ctx["bus"]):
        rec["verdict"] = "stop"
        rec["error"] = f"BR-CARD: the engine ran on {engine['device_bus']}, not {ctx['bus']}"
    return rec


def run(name: str, build_dir: Path, prompts_dir: Path, out: Path, watch_log: Path, resume: bool) -> dict:
    b = json.loads((build_dir / "build.json").read_text())
    require(cr.sha256_file(Path(b["binary"])) == b["binary_sha256"], "BR-BUILD: the binary changed")
    code = commit_identity()
    require(code["files"]["scripts/batch_probe/batch.cpp"] == b["source_sha256"],
            "BR-BUILD: batch.cpp changed since the build")
    pr = json.loads((prompts_dir / "prompts.json").read_text())
    for item in pr["prompts"] + [pr["to_ste"]]:
        require(hashlib.sha256((prompts_dir / item["file"]).read_bytes()).hexdigest() == item["sha256"],
                f"BR-PROMPTS: {item['file']} changed")
    prompts_sha = cr.sha256_file(prompts_dir / "prompts.json")  # it pins each prompt file (BR-PROMPTS above)
    steps = plan(name)
    if resume:
        require((out / "run.json").exists(), f"BR-RECORD: --resume needs an existing run in {out}")
        rec = json.loads((out / "run.json").read_text())
        require(rec["plan"] == name and rec["build"]["binary_sha256"] == b["binary_sha256"],
                "BR-RECORD: --resume names another plan or build")
        # One run.json holds the steps of one set of inputs: the prompts, the model and the adapter.
        began = rec["prompts"]
        same = (began["sha256"] == prompts_sha if "sha256" in began else  # a record from before 2027-01-01
                began["run_id"] == pr["run_id"] and Path(began["dir"]).resolve() == prompts_dir.resolve())
        require(same, "BR-RECORD: --resume names other prompts than the run began with")
        for what in ("model", "lora"):
            require(cr.sha256_file(Path(rec[what]["path"])) == rec[what]["sha256"],
                    f"BR-RECORD: the {what} file changed since the run began")
    else:
        out = new_dir(out)
        (out / "logs").mkdir()
        (out / "records").mkdir()
        model, lora = Path(env("WEAVER_TRAIN_BATCH_MODEL")), Path(env("WEAVER_TRAIN_BATCH_LORA"))
        rec = {"plan": name, "build": b, "code": code, "prompts": {"dir": str(prompts_dir), "run_id": pr["run_id"], "sha256": prompts_sha},
               "model": {"path": str(model), "sha256": cr.sha256_file(model)},
               "lora": {"path": str(lora), "sha256": cr.sha256_file(lora)},
               "bus": env("WEAVER_TRAIN_BATCH_GPU_BUS"), "started_at": cr.now()}
        pin = tomllib.loads((REPO / "config/grader.toml").read_text())["base"]["gguf_sha256"]
        require(rec["model"]["sha256"] == pin, "BR-SETTINGS: the model is not the grader's base GGUF")
    rec.update({"status": "running", "code_now": code})
    require(watch_log.is_dir(), "BR-WATCH: --watch names the forward stage's server log directory")
    at = cr.log_sizes(watch_log)
    ctx = {"binary": b["binary"], "out": out, "prompts": prompts_dir, "model": rec["model"]["path"],
           "lora": rec["lora"]["path"], "bus": rec["bus"], "code": code, "watch": watch_log, "watch_at": at,
           "watch_before": None}
    save = lambda: (out / "run.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")  # noqa: E731
    save()
    done = done_tags(out)
    try:
        for s in steps:
            if s["tag"] in done:
                continue
            r = run_step(ctx, s)
            with open(out / "steps.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
            if r["verdict"] == "waited":
                rec["status"], rec["waited_before"] = "waited", s["tag"]
                return rec
            require(r["verdict"] == "pass", r.get("error") or f"BR-STEP: step {s['tag']} failed "
                                                              f"(exit {r['exit']}, {(r['result'] or {}).get('status')})")
            watch(ctx)
            rec["watch"] = ctx.get("watch_last")
            save()
        rec["status"] = "done"
    except Exception as e:  # any stop keeps the record, marked failed
        rec["status"], rec["error"] = "failed", f"{type(e).__name__}: {e}"
        raise
    finally:
        rec["ended_at"] = cr.now()
        save()
    return rec


# ---------------------------------------------------------------------- tables (BR-REPORT)
def steps_of(out: Path) -> list[dict]:
    last: dict[str, dict] = {}
    for r in map(json.loads, (out / "steps.jsonl").read_text().splitlines()):
        if r["verdict"] != "waited":
            last[r["tag"]] = r
    return list(last.values())


def hash_runs(records: list[dict]) -> dict:
    """Repeats compared by their rows' sha256: for runs without a reference. Returns the number of
    repeats, how many equal repeat 0 at every row, and the first row that differs in each that does not."""
    by: dict[int, dict[tuple[int, int], str]] = {}
    for r in records:
        by.setdefault(r["rep"], {})[(r["stream"], r["pos"])] = r["sha256"]
    base = by.get(0, {})
    diff = {}
    for rep, rows in sorted(by.items()):
        if rep == 0:
            continue
        bad = sorted(k for k in set(base) | set(rows) if base.get(k) != rows.get(k))
        if bad:
            diff[rep] = bad[0]
    return {"repeats": len(by), "equal_to_first": len(by) - 1 - len(diff), "differs": diff}


def compare_rows(result: dict) -> list[dict]:
    """Per repeat and stream, the probe's own comparison against the reference."""
    return [{k: r[k] for k in ("rep", "stream", "prompt_tokens", "rows", "compared", "equal", "first_diff",
                               "first_argmax_part", "max_abs", "nan_rows")} for r in result["runs"]]


def rates(result: dict, gen: int) -> dict:
    """Decode tokens per second, total and per stream, over the timed repeats (the first is warm-up)."""
    runs = result["runs"]
    by: dict[int, dict] = {}
    for r in runs:
        by.setdefault(r["rep"], r)  # every stream of a repeat carries the same timers
    timed = [r for rep, r in sorted(by.items()) if rep > 0] or list(by.values())
    k = result["streams"]
    total = [r["decode_tokens_total"] / r["decode_seconds"] for r in timed if r["decode_seconds"] > 0]
    pre = [r["prefill_seconds"] for r in timed]
    med = statistics.median(total) if total else None
    return {"k": k, "repeats_timed": len(timed), "total_tps": med, "per_stream_tps": med / k if med else None,
            "prefill_seconds": statistics.median(pre) if pre else None, "gen": gen}


def summary(out: Path) -> dict:
    rec = json.loads((out / "run.json").read_text())
    rows = []
    for s in steps_of(out):
        res = s.get("result") or {}
        entry = {"tag": s["tag"], "verdict": s["verdict"], "seconds": s["seconds"], "smi_peak_mib": s["smi_peak_mib"]}
        if res.get("runs"):
            cmp = compare_rows(res)
            forced = [c for c in cmp if c["compared"]]
            entry["rows_compared"] = sum(c["compared"] for c in forced)
            entry["rows_equal"] = sum(c["equal"] for c in forced)
            entry["streams_all_equal"] = sum(1 for c in forced if c["equal"] == c["compared"])
            entry["streams_compared"] = len(forced)
            diffs = [c["first_diff"] for c in forced if c["first_diff"] >= 0]
            parts = [c["first_argmax_part"] for c in forced if c["first_argmax_part"] >= 0]
            entry["first_diff"] = min(diffs) if diffs else None
            entry["first_argmax_part"] = min(parts) if parts else None
            entry["max_abs"] = max((c["max_abs"] for c in forced), default=None)
            entry["nan_rows"] = sum(c["nan_rows"] for c in forced)
            if not forced:  # no reference: compare the repeats by hash
                recs = [json.loads(ln) for ln in (out / "records" / f"{s['tag']}.jsonl").read_text().splitlines()]
                entry["by_hash"] = hash_runs(recs)
            if res.get("mode") == "cobatch":
                entry["rates"] = rates(res, res.get("gen"))
        rows.append(entry)
    return {"plan": rec["plan"], "status": rec["status"], "watch": rec.get("watch"), "steps": rows}


def table(out: Path) -> str:
    s = summary(out)
    lines = [f"Plan {s['plan']}: {s['status']}. Watch: {json.dumps(s['watch'])}", "",
             "| Step | Verdict | Streams equal / compared | Rows equal / compared | First differing row | "
             "First argmax parting | Max abs diff | NaN rows | By hash (repeats equal to the first) | Seconds |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in s["steps"]:
        bh = e.get("by_hash")
        lines.append(f"| {e['tag']} | {e['verdict']} | {e.get('streams_all_equal')} / {e.get('streams_compared')} | "
                     f"{e.get('rows_equal')} / {e.get('rows_compared')} | {e.get('first_diff')} | "
                     f"{e.get('first_argmax_part')} | {e.get('max_abs')} | {e.get('nan_rows')} | "
                     f"{(str(bh['equal_to_first']) + ' / ' + str(bh['repeats'] - 1)) if bh else ''} | {e['seconds']} |")
    rated = [e for e in s["steps"] if e.get("rates")]
    if rated:
        base = {e["tag"].rsplit("-k", 1)[0]: e["rates"]["total_tps"] for e in rated if e["rates"]["k"] == 1}
        lines += ["", "| Step | k | Decode tok/s total | Decode tok/s per stream | Gain over k 1 | Prefill s |",
                  "|---|---|---|---|---|---|"]
        for e in rated:
            r = e["rates"]
            b1 = base.get(e["tag"].rsplit("-k", 1)[0])
            gain = (r["total_tps"] / b1) if (b1 and r["total_tps"]) else None
            lines.append(f"| {e['tag']} | {r['k']} | {fmt(r['total_tps'])} | {fmt(r['per_stream_tps'])} | "
                         f"{fmt(gain)} | {fmt(r['prefill_seconds'])} |")
    return "\n".join(lines)


def fmt(x) -> str:
    return "" if x is None else f"{x:.2f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ = sub.add_parser("build")
    p_.add_argument("--out", required=True, type=Path)
    p_.add_argument("--toolchain", type=Path, help="default: WEAVER_TRAIN_GGUF_CUDA_TOOLCHAIN")
    p_.add_argument("--library-build", default="build-s80")
    p_.add_argument("--expect-commit", default="e21cdc11a")
    p_ = sub.add_parser("prompts")
    p_.add_argument("--out", required=True, type=Path)
    p_.add_argument("--state", required=True, type=Path)
    p_.add_argument("--run", required=True)
    p_.add_argument("--count", type=int, default=16)
    p_ = sub.add_parser("run")
    p_.add_argument("--plan", required=True)
    p_.add_argument("--build", required=True, type=Path)
    p_.add_argument("--prompts", required=True, type=Path)
    p_.add_argument("--out", required=True, type=Path)
    p_.add_argument("--watch", required=True, type=Path, help="the forward stage's server log directory")
    p_.add_argument("--resume", action="store_true")
    p_ = sub.add_parser("table")
    p_.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            print(json.dumps(build(a.out, a.toolchain, a.library_build, a.expect_commit), indent=1))
        elif a.cmd == "prompts":
            r = prompts(a.out, a.state, a.run, a.count)
            print(json.dumps({"prompts": [(x["row_id"], x["tokens"]) for x in r["prompts"]],
                              "to_ste": r["to_ste"]["tokens"], "skipped": len(r["skipped"])}))
        elif a.cmd == "run":
            r = run(a.plan, a.build, a.prompts, a.out, a.watch, a.resume)
            print(json.dumps({"plan": r["plan"], "status": r["status"], "waited_before": r.get("waited_before")}))
        else:
            print(table(a.out))
    except BatchError as e:
        print(f"batch_probe: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
