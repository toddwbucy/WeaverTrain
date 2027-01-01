"""s98 (docs/context-room-brief.md): the context room on one A6000.

How large can each context be when one loaded model serves two contexts, each with its own KV
cache? The probe program (scripts/context_room/room.cpp) links our llama.cpp CUDA build at
e21cdc11a; this driver builds it, runs the four series and the isolation check, and writes the
records and the table. Standard library only; run it with the system python3 -I.

Commands (every output directory must be new; locations come from .env)::

    context_room.py build --out DIR            # CR-INSTRUMENT: compile room.cpp, record its sha256
    context_room.py run --build DIR --out DIR --watch LOGDIR
                                               # CR-FIT, CR-SERIES, CR-ISOLATION, CR-WATCH
    context_room.py run ... --series 4 --full-prefill
                                               # CR-FIT-FULL: one series, full prefill at every step
    context_room.py table --out DIR            # the report's tables, from records.jsonl

Any failure that is not a memory failure stops the run and keeps the records written so far.
Nothing retries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "scripts" / "context_room" / "room.cpp"
GRID_MIN, GRID_MAX, GRID_STEP = 4096, 131072, 1024
WATCH_LIMIT = 0.05
PATH = "/usr/bin:/bin"
MEMORY_MARKERS = ("cudaMalloc failed: out of memory", "CUDA error: out of memory")
SERIES = (
    {"series": 1, "contexts": 1, "cache": "f16", "adapter": False},
    {"series": 2, "contexts": 1, "cache": "q8_0", "adapter": False},
    {"series": 3, "contexts": 2, "cache": "f16", "adapter": True},
    {"series": 4, "contexts": 2, "cache": "q8_0", "adapter": True},
)


class RoomError(RuntimeError):
    pass


def require(cond, message: str) -> None:
    if not cond:
        raise RoomError(message)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def env(name: str) -> str:
    value = os.environ.get(name, "")
    require(value, f"CR-INSTRUMENT: {name} is not set (.env)")
    return value


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_dir(path: Path) -> Path:
    require(not path.exists(), f"CR-RECORD: {path} exists; every output directory must be new")
    require(REPO not in path.resolve().parents, "CR-RECORD: outputs stay outside the repository")
    path.mkdir(parents=True)
    return path


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True,
                          env={"PATH": PATH}).stdout.strip()


def commit_identity() -> dict:
    files = ["scripts/context_room.py", "scripts/context_room/room.cpp", "config/gguf-measure.toml"]
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", *files)),
            "files": {f: sha256_file(REPO / f) for f in files}}


# ---------------------------------------------------------------------- the card (CR-CARD)
def smi(args: list[str]) -> list[str]:
    out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                         check=True, env={"PATH": PATH}).stdout
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def norm_bus(bus: str) -> str:
    """00000000:02:00.0 and 0000:02:00.0 name the same card."""
    dom, _, rest = bus.strip().lower().partition(":")
    return f"{int(dom, 16):04x}:{rest}"


def card_index(bus: str, gpus: list[str], apps: list[str]) -> int:
    """The card's index in PCI order, refused if any compute process runs on it."""
    want = norm_bus(bus)
    found = [ln.split(",")[0].strip() for ln in gpus if norm_bus(ln.split(",")[1]) == want]
    require(len(found) == 1, f"CR-CARD: no single card at bus {bus}")
    busy = [ln for ln in apps if norm_bus(ln.split(",")[1]) == want]
    require(not busy, f"CR-CARD: the card at {bus} runs a compute process ({len(busy)}); not started")
    return int(found[0])


def check_card(bus: str) -> int:
    return card_index(bus, smi(["--query-gpu=index,pci.bus_id"]), smi(["--query-compute-apps=pid,gpu_bus_id"]))


# ---------------------------------------------------------------------- build (CR-INSTRUMENT)
def link_line(build: Path) -> list[str]:
    cuda = Path("/usr/local/cuda/targets/x86_64-linux/lib")
    b = build
    return [str(b / "src/libllama.a"), str(b / "ggml/src/libggml.a"), str(b / "ggml/src/libggml-cpu.a"),
            "-fopenmp", str(b / "ggml/src/ggml-cuda/libggml-cuda.a"), str(b / "ggml/src/libggml-base.a"),
            "-lm", f"-Wl,-rpath,{cuda}", str(cuda / "libcudart.so"), str(cuda / "libcublas.so"),
            str(cuda / "libcublasLt.so"), str(cuda / "libculibos.a"), str(cuda / "stubs/libcuda.so"),
            "-ldl", "-lpthread", "-lrt"]


def build(out: Path) -> dict:
    tool = Path(env("WEAVER_TRAIN_GGUF_CUDA_TOOLCHAIN"))
    lib, src = tool / "build-s80", tool / "src"
    cxx = tomllib.loads((REPO / "config/gguf-measure.toml").read_text())["cuda"]["cxx"]
    commit = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True, env={"PATH": PATH}).stdout.strip()
    require(commit.startswith("e21cdc11a"), f"CR-INSTRUMENT: the library checkout is at {commit}")
    out = new_dir(out)
    binary = out / "room"
    cmd = [f"/usr/bin/{cxx}", "-std=c++17", "-O2", "-I", str(src / "include"), "-I", str(src / "ggml/include"),
           "-I", "/usr/local/cuda/include", str(SOURCE), "-o", str(binary), *link_line(lib)]
    r = subprocess.run(cmd, capture_output=True, text=True, env={"PATH": PATH})
    (out / "build.log").write_text(r.stdout + r.stderr)
    require(r.returncode == 0, f"CR-INSTRUMENT: the build failed (exit {r.returncode}); see build.log")
    version = subprocess.run([f"/usr/bin/{cxx}", "--version"], capture_output=True, text=True,
                             env={"PATH": PATH}).stdout.splitlines()[0]
    rec = {"binary": str(binary), "binary_sha256": sha256_file(binary), "source_sha256": sha256_file(SOURCE),
           "library_commit": commit, "library_build": "build-s80", "compiler": version, "command": cmd,
           "code": commit_identity(), "at": now()}
    (out / "build.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ---------------------------------------------------------------------- the engine log (CR-RECORD)
RE_MIB = r"=\s*([0-9.]+) MiB"
RE_MODEL = re.compile(r"load_tensors:\s+CUDA0 model buffer size " + RE_MIB)
RE_KV = re.compile(r"llama_kv_cache:\s+CUDA0 KV buffer size " + RE_MIB)
RE_COMPUTE = re.compile(r"sched_reserve:\s+(\S+) compute buffer size " + RE_MIB)
RE_LORA = re.compile(r"llama_adapter_lora_init_impl:\s+CUDA0 LoRA buffer size " + RE_MIB)
RE_DEVICE = re.compile(r"using device CUDA0 \(.*\) \(([0-9a-fA-F:.]+)\)")


def parse_log(text: str) -> dict:
    """The buffers as the engine states them, split by the probe's "room:" marker lines."""
    out = {"device_bus": None, "model_mib": None, "lora_mib": None, "contexts": {}}
    part = None
    for ln in text.splitlines():
        m = re.match(r"room: context (\d+) make", ln)
        if m:
            part = out["contexts"].setdefault(m.group(1), {"kv_mib": [], "compute_mib": {}})
            continue
        if (m := RE_DEVICE.search(ln)) and out["device_bus"] is None:
            out["device_bus"] = m.group(1)
        if m := RE_MODEL.search(ln):
            out["model_mib"] = float(m.group(1))
        if m := RE_LORA.search(ln):
            out["lora_mib"] = float(m.group(1))
        if part is not None and (m := RE_KV.search(ln)):
            part["kv_mib"].append(float(m.group(1)))
        if part is not None and (m := RE_COMPUTE.search(ln)):
            part["compute_mib"][m.group(1)] = float(m.group(2))  # the last reserve per buffer stands
    return out


def classify(rc: int, result: dict | None, log: str) -> str:
    """pass, memory (a "no"), or stop."""
    if rc == 0 and result and result.get("status") == "ok":
        return "pass"
    if any(m in log for m in MEMORY_MARKERS):
        return "memory"
    return "stop"


# ---------------------------------------------------------------------- one probe
class Peak:
    """The card's peak memory in use while a probe runs, from nvidia-smi once a second."""

    def __init__(self, index: int):
        self.index, self.peak, self.stop = index, 0, threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            try:
                used = smi(["-i", str(self.index), "--query-gpu=memory.used"])
                self.peak = max(self.peak, int(used[0]))
            except (subprocess.CalledProcessError, ValueError, IndexError):
                pass
            self.stop.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def probe(ctx: dict, *, contexts: int, size: int, cache: str, mode: str, adapter: bool, tag: str) -> dict:
    index = check_card(ctx["bus"])
    log_path = ctx["out"] / "logs" / f"{tag}.log"
    cmd = [ctx["binary"], "--model", ctx["model"], "--text", str(ctx["text"]), "--contexts", str(contexts),
           "--ctx", str(size), "--cache", cache, "--mode", mode, "--threads", "4"]
    if adapter:
        cmd += ["--lora", ctx["lora"]]
    t0 = time.time()
    with open(log_path, "wb") as log, Peak(index) as peak:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=log, stdin=subprocess.DEVNULL,
                           env={"PATH": PATH, "HOME": os.environ.get("HOME", "/"),
                                "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(index)})
    text = log_path.read_text(errors="replace")
    try:
        result = json.loads(r.stdout.decode().strip().splitlines()[-1])
    except (ValueError, IndexError):
        result = None
    engine = parse_log(text)
    rec = {"tag": tag, "contexts": contexts, "size": size, "cache": cache, "mode": mode, "adapter": adapter,
           "exit": r.returncode, "verdict": classify(r.returncode, result, text), "result": result,
           "engine": engine, "smi_peak_mib": peak.peak, "seconds": round(time.time() - t0, 1),
           "commit": ctx["code"]["commit"], "log": str(log_path), "at": now()}
    with open(ctx["out"] / "records.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if engine["device_bus"] is not None:
        require(norm_bus(engine["device_bus"]) == norm_bus(ctx["bus"]),
                f"CR-CARD: the engine ran on {engine['device_bus']}, not {ctx['bus']}")
    else:  # a probe that passed has loaded the model, and the load names the card
        require(rec["verdict"] != "pass", "CR-CARD: the engine's log does not show its card")
    require(rec["verdict"] != "stop", f"CR-FIT: probe {tag} failed for a reason other than memory "
                                      f"(exit {r.returncode}, status {(result or {}).get('status')})")
    return rec


# ---------------------------------------------------------------------- the fit (CR-FIT)
def grid() -> list[int]:
    return list(range(GRID_MIN, GRID_MAX + 1, GRID_STEP))


def bisect(passes) -> tuple[int | None, list[int]]:
    """The largest grid size for which passes(size) holds: the maximum first, then 4,096, then
    bisection between the largest pass and the smallest fail. Returns it (None if 4,096 fails) and
    the sizes probed in order."""
    g, tried = grid(), []

    def p(i):
        tried.append(g[i])
        return passes(g[i])

    if p(len(g) - 1):
        return g[-1], tried
    if not p(0):
        return None, tried
    lo, hi = 0, len(g) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if p(mid):
            lo = mid
        else:
            hi = mid
    return g[lo], tried


def fit_series(ctx: dict, s: dict, full: bool = False) -> dict:
    """CR-FIT. With FULL (CR-FIT-FULL), the test at every bisection step is the full prefill of every
    context, so the size found is confirmed by its own step and no separate confirm runs."""
    name = f"s{s['series']}"
    mode, kind = ("confirm", "full") if full else ("probe", "probe")
    tags = {}

    def passes(size):
        rec = probe(ctx, contexts=s["contexts"], size=size, cache=s["cache"], mode=mode,
                    adapter=s["adapter"], tag=f"{name}-{kind}-{size}")
        watch(ctx)
        tags[size] = rec["tag"]
        return rec["verdict"] == "pass"

    found, tried = bisect(passes)
    out = {**s, "found": found, "probed": tried, "method": "full-prefill" if full else "qm-fit"}
    if full:
        out["confirmed"] = found is not None
        out["confirm_tag"] = tags.get(found)
    elif found is not None:
        rec = probe(ctx, contexts=s["contexts"], size=found, cache=s["cache"], mode="confirm",
                    adapter=s["adapter"], tag=f"{name}-confirm-{found}")
        watch(ctx)
        out["confirmed"] = rec["verdict"] == "pass"
        out["confirm_tag"] = rec["tag"]
    return out


def isolation(ctx: dict) -> dict:
    """CR-ISOLATION: the base context beside the adapter context, against a plain base load."""
    two = probe(ctx, contexts=2, size=GRID_MIN, cache="f16", mode="decode", adapter=True, tag="iso-two")
    plain = probe(ctx, contexts=1, size=GRID_MIN, cache="f16", mode="decode", adapter=False, tag="iso-plain")
    require(two["verdict"] == plain["verdict"] == "pass", "CR-ISOLATION: a decode did not complete")
    base_ids, adapter_ids = (r["ids"] for r in two["result"]["runs"])
    plain_ids = plain["result"]["runs"][0]["ids"]
    first = next((i for i, (x, y) in enumerate(zip(base_ids, plain_ids)) if x != y), None)
    return {"base_equals_plain": base_ids == plain_ids, "first_difference": first, "base_ids": base_ids,
            "plain_ids": plain_ids, "adapter_ids": adapter_ids, "adapter_equals_plain": adapter_ids == plain_ids}


# ---------------------------------------------------------------------- the watch (CR-WATCH)
RE_CALL = re.compile(r"prompt eval time = +[0-9.]+ ms / +(\d+) tokens.*?\n\s*eval time = +[0-9.]+ ms / +\d+ tokens "
                     r"\( *[0-9.]+ ms per token, +([0-9.]+) tokens per second\)")
BUCKET = 2048


def calls(text: str) -> list[tuple[int, float]]:
    """(prompt tokens, decode tokens per second) for each call in a llama-server log."""
    return [(int(n), float(r)) for n, r in RE_CALL.findall(text)]


def change(before: list[tuple[int, float]], during: list[tuple[int, float]]) -> float | None:
    """The median relative change of the decode rate, each call against the median of the calls
    before with a like prompt length (buckets of 2,048 tokens, three calls or more). None until
    three calls can be compared."""
    by: dict[int, list[float]] = {}
    for n, r in before:
        by.setdefault(n // BUCKET, []).append(r)
    ref = {k: statistics.median(v) for k, v in by.items() if len(v) >= 3}
    ratios = [r / ref[n // BUCKET] - 1 for n, r in during if n // BUCKET in ref]
    return statistics.median(ratios) if len(ratios) >= 3 else None


def log_sizes(d: Path) -> dict[str, int]:
    return {p.name: p.stat().st_size for p in sorted(d.glob("*.server.log"))}


def read_calls(d: Path, since: dict[str, int], before: bool) -> list[tuple[int, float]]:
    out = []
    for p in sorted(d.glob("*.server.log")):
        with open(p, "rb") as f:
            data = f.read()
        at = since.get(p.name, 0)
        part = data[:at] if before else data[at:]
        out += calls(part.decode("utf-8", errors="replace"))
    return out


def watch(ctx: dict) -> None:
    during = read_calls(ctx["watch"], ctx["watch_at"], before=False)
    c = change(ctx["watch_before"], during)
    ctx["watch_last"] = {"before": len(ctx["watch_before"]), "during": len(during), "change": c, "at": now()}
    if c is not None and abs(c) > WATCH_LIMIT:
        raise RoomError(f"CR-WATCH: the forward run's decode rate moved by {c:+.1%}; the measurement stops")


# ---------------------------------------------------------------------- the run
def run(build_dir: Path, out: Path, watch_log: Path, only: int | None = None, full: bool = False) -> dict:
    b = json.loads((build_dir / "build.json").read_text())
    require(sha256_file(Path(b["binary"])) == b["binary_sha256"], "CR-INSTRUMENT: the binary changed")
    code = commit_identity()
    require(code["files"]["scripts/context_room/room.cpp"] == b["source_sha256"],
            "CR-INSTRUMENT: room.cpp changed since the build")
    out = new_dir(out)
    (out / "logs").mkdir()
    cfg = tomllib.loads((REPO / "config/gguf-measure.toml").read_text())
    parts, files = [], {}
    for rel in cfg["text"]["files"]:
        files[rel] = sha256_file(REPO / rel)
        parts.append((REPO / rel).read_text())
    text = "\n\n".join(parts)
    (out / "text.txt").write_text(text)
    model, lora = Path(env("WEAVER_TRAIN_ROOM_MODEL")), Path(env("WEAVER_TRAIN_ROOM_LORA"))
    require(watch_log.is_dir(), "CR-WATCH: --watch names the forward stage's server log directory")
    at = log_sizes(watch_log)
    ctx = {"binary": b["binary"], "out": out, "text": out / "text.txt", "model": str(model), "lora": str(lora),
           "bus": env("WEAVER_TRAIN_ROOM_GPU_BUS"), "code": code, "watch": watch_log, "watch_at": at,
           "watch_before": read_calls(watch_log, at, before=True)}
    rec = {"build": b, "code": code, "model": {"path": str(model), "sha256": sha256_file(model)},
           "lora": {"path": str(lora), "sha256": sha256_file(lora)},
           "text": {"files": files, "sha256": hashlib.sha256(text.encode()).hexdigest()},
           "bus": ctx["bus"], "started_at": now(), "series": [], "status": "running",
           "only": only, "method": "full-prefill" if full else "qm-fit"}
    save = lambda: (out / "run.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")  # noqa: E731
    save()
    try:
        for s in SERIES:
            if only is not None and s["series"] != only:
                continue
            rec["series"].append(fit_series(ctx, s, full))
            rec["watch"] = ctx.get("watch_last")
            save()
        if only is None:
            rec["isolation"] = isolation(ctx)
        watch(ctx)
        rec["watch"] = ctx.get("watch_last")
        rec["status"] = "done"
    except Exception as e:  # any stop keeps the record, marked failed
        rec["status"], rec["error"] = "failed", f"{type(e).__name__}: {e}"
        raise
    finally:
        rec["ended_at"] = now()
        save()
    return rec


# ---------------------------------------------------------------------- the table
def table(out: Path) -> str:
    rec = json.loads((out / "run.json").read_text())
    probes = {r["tag"]: r for r in map(json.loads, (out / "records.jsonl").read_text().splitlines())}
    lines = ["| Series | Contexts | Cache | Largest size per context | Confirmed | Model MiB | KV MiB per context | "
             "Compute MiB per context (CUDA0) | LoRA MiB | GPU used, CUDA (MiB) | GPU peak, nvidia-smi (MiB) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in rec["series"]:
        p = probes.get(s.get("confirm_tag", ""), {})
        e = p.get("engine") or {}
        kv = [str(c["kv_mib"]) for _, c in sorted((e.get("contexts") or {}).items())]
        comp = [str(c["compute_mib"].get("CUDA0")) for _, c in sorted((e.get("contexts") or {}).items())]
        runs = ((p.get("result") or {}).get("runs") or [])
        used = max((r["used_mib"] for r in runs), default=None)
        lines.append(f"| {s['series']} | {s['contexts']} | {s['cache']} | {s['found']} | {s.get('confirmed')} | "
                     f"{e.get('model_mib')} | {' / '.join(kv)} | {' / '.join(comp)} | {e.get('lora_mib')} | "
                     f"{round(used) if used is not None else None} | {p.get('smi_peak_mib')} |")
    iso = rec.get("isolation")
    if iso:
        lines += ["", f"Isolation: base context equals the plain base load: {iso['base_equals_plain']} "
                      f"(first difference {iso['first_difference']}); adapter context equals it: "
                      f"{iso['adapter_equals_plain']}."]
    lines += ["", f"Watch: {json.dumps(rec.get('watch'))}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("run")
    p.add_argument("--build", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--watch", required=True, type=Path, help="the forward stage's server log directory")
    p.add_argument("--series", type=int, choices=[s["series"] for s in SERIES],
                   help="one series alone (no isolation check)")
    p.add_argument("--full-prefill", action="store_true",
                   help="CR-FIT-FULL: the full prefill of every context is the test at every step")
    p = sub.add_parser("table")
    p.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            print(json.dumps(build(a.out), indent=1))
        elif a.cmd == "run":
            r = run(a.build, a.out, a.watch, a.series, a.full_prefill)
            print(json.dumps({"status": r["status"], "series": [(s["series"], s["found"], s.get("confirmed"))
                                                                 for s in r["series"]]}))
        else:
            print(table(a.out))
    except RoomError as e:
        print(f"context_room: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
