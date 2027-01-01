"""s121's benchmarks on a second model: NVIDIA's looped Dory 2.0 4B, one loop level per card.

    python scripts/codebench/dory.py generate RUN --bench B --thinking off|on --loops K --bus BUS
                                     --validated-by RUN0 [--pass 1] [--sample N] [--stop-at UTC]
    python scripts/codebench/dory.py report RUN [--record NAME]
    python scripts/codebench/dory.py summary RUN [RUN ...]

This program generates and nothing more. The scorer is s121's, unchanged: score a finished pass
with `codebench.py score RUN --bench B --pass 1`. None of the scorer's files is edited for this
model; this file reads them.

generate  One llama-server on the card at BUS, with K loops, and every scored problem of B in the
          snapshot's order: one greedy completion each, by s121's own call (codebench.call). The
          config is config/codebench.toml with config/codebench-dory.toml over it, so only the
          model, the engine's build and the loop count differ from s121. The loop count is read
          back from the server's log (DORY-LOOPS) and written to RUN.json and to every reply line.
          A run holds one loop level and one thinking pick. Two cards are two runs, started side
          by side. --validated-by names a run of the same benchmark whose validation and sandbox
          check this run adopts (the canonical solutions do not depend on the model).
          It stops at a problem's end on SIGTERM, when the file DORY-STOP is in the run store, or
          at --stop-at, and the same command then resumes it (exit code 3: stopped, resumable).
          DORY-POWER: the power can fail. Each reply is written, flushed and synced to the disk
          before the next problem starts, and the same command resumes a pass after a hard stop
          with no reply lost or asked twice. Every server start is a segment of the pass, recorded
          with its own read-back, and every reply line names its segment.
          --sample N takes N problems spread evenly over the scored list (a trial; never scored).
report    codebench's report, under this engine's label; --record writes the committed record.
summary   Each pass of each run without its scores: replies, cut replies, tokens, tokens a second,
          the card's memory, and for a repeat pass how many replies are the first pass's bytes.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
import statistics
import struct
import sys
import threading
import time
import tomllib
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "scripts" / "grader", REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codebench as cb  # noqa: E402
import grader_server as gs  # noqa: E402
import sandbox as sb  # noqa: E402
from weaver_train import manifest as mf  # noqa: E402

CONFIG = REPO / "config" / "codebench-dory.toml"
OWN_FILES = ("scripts/codebench/dory.py", "config/codebench-dory.toml")
OWN_KEYS = {"engine", "build_caveat", "base", "server", "loops"}
# DORY-HOLD: s121's server settings. The Dory file may not name them.
HELD_SERVER = ("context", "flags", "cache_off_flags", "cache_on_flags", "seed", "idle_mib", "ready_seconds",
               "request_seconds")
STOP_FILE = "DORY-STOP"
# DORY-ORDER: a round's configurations in the order they run. BigCodeBench-Hard with thinking on is the
# primary comparison's configuration, so it runs before HumanEval+ with thinking on: a round that is cut
# short loses a later configuration first. Round 1 ran HumanEval+ on before it; the order changes no reply.
ROUND_ORDER = (("humanevalplus", "off"), ("bigcodebench-hard", "off"), ("bigcodebench-hard", "on"),
               ("humanevalplus", "on"), ("bigcodebench", "off"))
CPU_PREFIX = "dory-cpucheck-"
STOPPED = 3  # exit code: stopped at a problem's end, resumable
require = cb.require


# ------------------------------------------------------------------ DORY-HOLD: the config
def load_config(path: Path = CONFIG, base: Path = cb.CONFIG) -> dict:
    """s121's config with the Dory file over it."""
    cfg = cb.load_config(base)
    own = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    require(set(own) == OWN_KEYS, f"DORY-HOLD: the Dory config names {sorted(set(own) ^ OWN_KEYS)} beyond or short of "
                                  f"{sorted(OWN_KEYS)}")
    require(own["engine"] not in (cfg["engine"], "python-hf"),
            f"DORY-ENGINE: the label {own['engine']!r} is another engine's; results would pool")
    named = sorted(set(own["server"]) & set(HELD_SERVER))
    require(not named, f"DORY-HOLD: the Dory config names s121's server settings {named}")
    cfg["s121"] = {"engine": cfg["engine"], "config_sha256": cb.sha256_file(base)}
    cfg.update(engine=own["engine"], build_caveat=own["build_caveat"], base=own["base"], loops=own["loops"])
    cfg["server"] = {**{k: cfg["server"][k] for k in HELD_SERVER}, **own["server"]}
    return cfg


def with_loops(cfg: dict, loops: int, cpu: bool = False) -> dict:
    """DORY-LOOPS: a copy of the config for one server at one loop level."""
    out = json.loads(json.dumps(cfg))
    require(loops in out["loops"]["levels"], f"DORY-LOOPS: {loops} is not one of {out['loops']['levels']}")
    s = out["server"]
    s["flags"] = [*s["flags"], *s["extra_flags"], "--override-kv", out["loops"]["override"].format(loops=loops)]
    if cpu:
        s["build_dir"], s["binary_sha256"] = s["cpu_build_dir"], s["cpu_binary_sha256"]
    out["loops"]["asked"] = loops
    return out


def code_identity() -> dict:
    """codebench's identity (the commit, the scorer's six files) and this program's two files."""
    ident = cb.code_identity()
    ident["dory_files"] = {f: cb.sha256_file(REPO / f) for f in OWN_FILES}
    return ident


# ------------------------------------------------------------------ DORY-BASE: the model file
GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def gguf_meta(path: Path, keys: tuple[str, ...]) -> dict:
    """The named key-value pairs of a GGUF file's header (GGUF version 2 or 3, little-endian)."""
    with open(path, "rb") as f:
        def take(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def value(t):
            if t in GGUF_SCALAR:
                return take(GGUF_SCALAR[t])
            if t == 8:
                return f.read(take("<Q")).decode("utf-8", errors="replace")
            require(t == 9, f"DORY-BASE: GGUF value type {t}")
            item, n = take("<I"), take("<Q")
            return [value(item) for _ in range(n)]

        require(f.read(4) == b"GGUF", f"DORY-BASE: {Path(path).name} is not a GGUF file")
        version, _, n_kv = take("<I"), take("<Q"), take("<Q")
        require(version in (2, 3), f"DORY-BASE: GGUF version {version}")
        out = {}
        for _ in range(n_kv):
            key = f.read(take("<Q")).decode("utf-8")
            v = value(take("<I"))
            if key in keys:
                out[key] = v
    require(set(out) == set(keys), f"DORY-BASE: the file lacks {sorted(set(keys) - set(out))}")
    return out


def layer_counts(path: Path, cfg: dict) -> dict:
    """The file's own layer counts, from which a server's layer count gives its loops."""
    arch = cfg["loops"]["key"].split(".")[0]
    names = {"input": f"{arch}.input_layer_count", "recurrent": f"{arch}.recurrent_layer_count",
             "output": f"{arch}.output_layer_count", "file_loops": cfg["loops"]["key"],
             "max_loops": f"{arch}.loop_conditioning.max_loops"}
    meta = gguf_meta(path, tuple(names.values()))
    counts = {k: int(meta[v]) for k, v in names.items()}
    require(counts["recurrent"] > 0 and max(cfg["loops"]["levels"]) <= counts["max_loops"],
            f"DORY-LOOPS: the file allows {counts['max_loops']} loops; the config asks {cfg['loops']['levels']}")
    return counts


def base_model(cfg: dict) -> tuple[Path, dict]:
    """DORY-BASE: the publisher's file, its sha256 checked in full against the config and the manifest."""
    b = cfg["base"]
    m = mf.load_tree(REPO / "manifests" / "models" / f"{b['model']}.json")
    require(m.tree_hash == b["tree"], f"DORY-BASE: the model manifest's tree is {m.tree_hash}")
    entry = [f for f in m.files if f.path == b["file"]]
    require(len(entry) == 1 and entry[0].sha256 == b["gguf_sha256"], "DORY-BASE: the manifest does not pin the GGUF")
    require(m.source.get("repo_id") == b["repo_id"] and m.source.get("revision") == b["revision"],
            "DORY-BASE: the manifest names another repository or revision")
    path = Path(cb.env("WEAVER_TRAIN_MODEL_STORE")) / m.local_dir_name / b["file"]
    got = cb.sha256_file(path)
    require(got == b["gguf_sha256"], f"DORY-BASE: {path.name} hashes to {got}")
    return path, {"model": b["model"], "file": b["file"], "gguf_sha256": got, "tree": m.tree_hash,
                  "repo_id": b["repo_id"], "revision": b["revision"], "layers": layer_counts(path, cfg)}


# ------------------------------------------------------------------ DORY-LOOPS: the read-back
RE_N_LAYER = re.compile(r"print_info: n_layer +=\s*(\d+)\s*$", re.M)
RE_KV_LAYERS = re.compile(r"llama_kv_cache: size = .*?, +(\d+) layers,")
RE_BUILD = re.compile(r"common_params_print_info: build (\d+) \(([0-9a-f]+)\)")


def loops_from_log(text: str, cfg: dict, counts: dict) -> dict:
    """The loop count the server runs with, from its own log: the model's layer count is
    input + recurrent * loops + output. The override lines are the server's echo of the flag; the
    layer count is its effect. Both must give the level asked."""
    asked = cfg["loops"]["asked"]
    layers = RE_N_LAYER.findall(text)
    require(len(layers) == 1, f"DORY-LOOPS: the server log gives the layer count {len(layers)} times, not once")
    n_layer = int(layers[0])
    span = n_layer - counts["input"] - counts["output"]
    require(span > 0 and span % counts["recurrent"] == 0,
            f"DORY-LOOPS: {n_layer} layers is no whole number of loops over {counts}")
    loops = span // counts["recurrent"]
    key = re.escape(cfg["loops"]["key"])
    mode_key = re.escape(cfg["loops"]["key"].split(".")[0] + ".recurrent_kv_cache_mode")
    # The value follows the key on the same line; a log prefix may stand between them.
    echo = re.findall(rf"Using metadata override \( *int\) '{key}' = (?:.* )?(\d+)\s*$", text, re.M)
    mode = re.findall(rf"Using metadata override \( *str\) '{mode_key}' = (?:.* )?(\S+)\s*$", text, re.M)
    require(echo == [str(asked)], f"DORY-LOOPS: the server's override line gives {echo}; {asked} was asked")
    require(mode == [cfg["loops"]["cache_mode"]], f"DORY-LOOPS: the server's cache mode line gives {mode}")
    require(loops == asked, f"DORY-LOOPS: the server runs {loops} loops ({n_layer} layers); {asked} was asked")
    kv = RE_KV_LAYERS.findall(text)
    return {"asked": asked, "loops": loops, "n_layer": n_layer, "override_echo": int(echo[0]), "cache_mode": mode[0],
            "kv_cache_layers": int(kv[0]) if len(kv) == 1 else None, "file": counts}


# ------------------------------------------------------------------ DORY-SERVER
class Server(gs.Server):
    """The grader's server class for this build. Its start, its calls and its command are the
    grader's; only what is read from the log differs, since this build writes other lines.

    GRADER-REPLY-FAULT stays as the grader has it, which for this build is off: an HTTP error from
    /completion stops the run. This build's /completion returns malformed UTF-8 as U+FFFD with
    HTTP 200 and has no parse over the final reply (measured 2026-12-26)."""

    def __init__(self, cfg: dict, binary: Path, base: Path, bus: str, log: Path, counts: dict, cpu: bool = False):
        super().__init__(cfg, binary, base, None, bus, log, False)
        self.counts, self.cpu = counts, cpu

    def start(self) -> dict:
        if not self.cpu:
            return super().start()
        held = gs.gpu_for_bus
        gs.gpu_for_bus = lambda bus, idle_mib: ""  # no card: CUDA_VISIBLE_DEVICES is empty
        try:
            return super().start()
        finally:
            gs.gpu_for_bus = held

    def log_facts(self) -> dict:
        with open(self.log_path, "rb") as f:
            f.seek(getattr(self, "log_offset", 0))
            text = f.read().decode("utf-8", errors="replace")
        lines = text.splitlines()
        device = None
        if not self.cpu:
            on_bus = [ln for ln in lines if "using device CUDA0" in ln]
            require(len(on_bus) == 1 and gs.norm_bus(self.bus) in on_bus[0].lower(),
                    f"DORY-SERVER: the server log does not show the model on the card at {self.bus}")
            device = on_bus[0].strip()
        require(not [ln for ln in lines if "loading lora adapter" in ln], "DORY-SERVER: the server loaded an adapter")
        want = self.cfg["server"]["build_info"]
        build = self.post("/props", None)["build_info"] if self.port else None
        require(build == want, f"DORY-SERVER: the server build is {build}")
        logged = RE_BUILD.findall(text)
        require(logged and all(f"b{n}-{c}" == want for n, c in logged), f"DORY-SERVER: the log names the build {logged}")
        return {"device_line": device, "build_info": build, "lora_line": None,
                "loops": loops_from_log(text, self.cfg, self.counts)}

    def post(self, path: str, body: dict | None) -> dict:
        if body is not None:
            return super().post(path, body)
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=60) as r:
            return json.loads(r.read())

    def card_state(self) -> dict:
        """DORY-HEAT: the card as nvidia-smi gives it now, found by its bus: memory in use, temperature,
        clock, power draw, fan, and the driver's counters of the time it has slowed the card for heat.
        The cards run above their target temperature at the power cap, so the driver slows them; the
        counter says for how long. Read after each reply; it changes nothing."""
        if self.cpu:
            return {}
        fields = ("pci.bus_id", "memory.used", "temperature.gpu", "clocks.current.graphics", "power.draw", "fan.speed",
                  "clocks_event_reasons_counters.sw_thermal_slowdown",
                  "clocks_event_reasons_counters.hw_thermal_slowdown")
        rows = [ln.split(", ") for ln in gs.smi(["--query-gpu=" + ",".join(fields)])]
        match = [r for r in rows if gs.norm_bus(r[0]) == gs.norm_bus(self.bus)]
        require(len(match) == 1 and len(match[0]) == len(fields), f"DORY-SERVER: no single card at bus {self.bus}")

        def number(x, kind=float):
            try:
                return kind(float(x))
            except ValueError:
                return None  # nvidia-smi writes [N/A] for what a card does not report
        m = match[0]
        return {"mib": number(m[1], int), "temp_c": number(m[2]), "clock_mhz": number(m[3], int), "watts": number(m[4]),
                "fan_pct": number(m[5], int), "thermal_slow_us": number(m[6], int), "hw_thermal_slow_us": number(m[7], int)}

    def host_memory(self) -> dict | None:
        """DORY-MEMORY: the host memory this server holds, MiB, from /proc: now, and its peak."""
        if self.proc is None:
            return None
        return proc_memory(self.proc.pid)


PROC_KEYS = {"VmRSS": "rss_mib", "VmHWM": "rss_peak_mib", "RssAnon": "anon_mib", "RssFile": "file_mib",
             "RssShmem": "shmem_mib", "VmLck": "locked_mib", "VmPin": "pinned_mib"}


def proc_memory(pid: int, root: Path = Path("/proc")) -> dict | None:
    try:
        text = (root / str(pid) / "status").read_text()
    except OSError:
        return None
    out = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in PROC_KEYS and rest.split()[-1:] == ["kB"]:
            out[PROC_KEYS[key]] = round(int(rest.split()[0]) / 1024)
    return out


def host_meminfo(path: Path = Path("/proc/meminfo")) -> dict:
    """The machine's memory, MiB: the total and what is available."""
    want = {"MemTotal": "total_mib", "MemAvailable": "available_mib"}
    out = {}
    for line in path.read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in want:
            out[want[key]] = round(int(rest.split()[0]) / 1024)
    return out


def card_power(bus: str) -> dict:
    """DORY-POWER-CAP: the card's power limit as nvidia-smi gives it now, watts. The cap is set at
    boot, outside this program; it is read and recorded, since it sets the speed."""
    want = gs.norm_bus(bus)
    rows = [ln.split(", ") for ln in gs.smi(["--query-gpu=pci.bus_id,power.limit,power.default_limit,"
                                             "power.min_limit,power.max_limit"])]
    match = [r for r in rows if gs.norm_bus(r[0]) == want]
    require(len(match) == 1 and len(match[0]) == 5, f"DORY-POWER-CAP: no single card at bus {bus}")

    def watts(x):
        try:
            return float(x)
        except ValueError:
            return None  # nvidia-smi writes [N/A] for a card that does not report it
    limit, default, least, most = (watts(x) for x in match[0][1:])
    return {"bus": bus, "limit_w": limit, "default_limit_w": default, "min_limit_w": least, "max_limit_w": most,
            "read_at": cb.now()}


def server_factory(cfg: dict, base: Path, counts: dict, cpu: bool = False):
    scfg = cb.server_config(cfg)
    s = cfg["server"]
    binary = Path(cb.env("WEAVER_TRAIN_DORY_TOOLCHAIN")) / s["build_dir"] / "bin" / "llama-server"
    require(binary.is_file(), f"DORY-SERVER: no llama-server at the configured build_dir {s['build_dir']}")
    got = cb.sha256_file(binary)
    require(got == s["binary_sha256"], f"DORY-SERVER: the llama-server binary hashes to {got}")
    return lambda bus, log: Server(scfg, binary, base, bus, log, counts, cpu)


# ------------------------------------------------------------------ DORY-POWER: what is on the disk
def sync_dir(folder: Path) -> None:
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_whole(path: Path, text: str) -> None:
    """The whole file or the file as it was: a name beside it, synced, renamed over it, the folder synced."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def update_run(out: Path, **fields) -> dict:
    """codebench.update_run, written whole, and only when a field changes."""
    path = out / "RUN.json"
    run = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    new = {**run, **json.loads(json.dumps(fields))}
    if new != run or not path.exists():
        write_whole(path, json.dumps(new, indent=1, sort_keys=True))
    return new


def start_run(out: Path, bench: str, snap: dict, python: str) -> dict:
    """codebench.start_run, with the new RUN.json written whole."""
    if (out / "RUN.json").exists():
        return cb.start_run(out, bench, snap, python)  # reads and checks; writes nothing
    out.mkdir(parents=True, exist_ok=True)
    return update_run(out, bench=bench, snapshot=snap, created_at=cb.now(), host=platform.node(),
                      programs=cb.program_python(python))


def replies_on_disk(path: Path) -> list[dict]:
    """The whole lines of a card's replies file. A last line with no newline is a write the power
    cut: its bytes are kept in a file beside it (….torn-N), the file is cut back to its last whole
    line, and that problem is asked again. A whole line that is not JSON stops the run."""
    if not path.exists():
        return []
    data = path.read_bytes()
    keep = data.rfind(b"\n") + 1
    if keep < len(data):
        n = len(list(path.parent.glob(path.name + ".torn-*"))) + 1
        with open(path.with_name(f"{path.name}.torn-{n}"), "xb") as f:
            f.write(data[keep:])
            f.flush()
            os.fsync(f.fileno())
        with open(path, "r+b") as f:
            f.truncate(keep)
            f.flush()
            os.fsync(f.fileno())
        sync_dir(path.parent)
    rows = []
    for i, line in enumerate(data[:keep].splitlines()):
        try:
            row = json.loads(line)
            require(isinstance(row, dict) and "task_id" in row, "no task_id")
        except (ValueError, cb.BenchError) as e:
            raise cb.BenchError(f"DORY-POWER: line {i + 1} of {path.name} is whole but is no reply ({e})") from e
        rows.append(row)
    return rows


# ------------------------------------------------------------------ generate
def utc(text: str) -> datetime:
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    require(t.tzinfo is not None, f"DORY-STOP: {text!r} names no time zone; write it as 2026-12-28T14:45:00Z")
    return t.astimezone(timezone.utc)


def stop_reason(stop: threading.Event, stop_file: Path | None, stop_at: datetime | None) -> str | None:
    if stop.is_set():
        return "signal"
    if stop_file is not None and stop_file.exists():
        return f"the file {stop_file.name}"
    if stop_at is not None and datetime.now(timezone.utc) >= stop_at:
        return f"--stop-at {stop_at.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    return None


def sample(tasks: list[dict], n: int) -> list[dict]:
    """N problems spread evenly over the list: problem floor(i * len / N). --sample 1 is the first."""
    require(0 < n <= len(tasks), f"DORY-SAMPLE: {n} of {len(tasks)} problems")
    return [tasks[i * len(tasks) // n] for i in range(n)]


def trial(tasks: list[dict], n: int | None) -> tuple[list[dict], dict | None]:
    """--sample N: (the N problems, the pass's record of them). Without --sample: (every problem,
    None). N is asked of sample() whenever it was given, so 0 is refused and does not read as not given."""
    if n is None:
        return tasks, None
    picked = sample(tasks, n)
    return picked, {"sample": n, "task_ids": [t["task_id"] for t in picked]}


def slowed(at_ready: dict | None, end_us: int | None) -> float | None:
    """Seconds of the driver's thermal slowdown between a segment's start and a later reading."""
    start = (at_ready or {}).get("thermal_slow_us")
    return None if start is None or end_us is None else round((end_us - start) / 1e6, 1)


FIXED = ("bench", "snapshot", "engine", "build_caveat", "base", "server", "decode", "thinking", "prompt", "subset",
         "loops_asked", "s121", "cpu_check")


def generate(cfg: dict, bench: str, out: Path, make_server, bus: str, base_facts: dict, tasks: list[dict],
             snap: dict, identity: dict | None = None, subset: dict | None = None, cpu: bool = False,
             stop: threading.Event | None = None, stop_file: Path | None = None, stop_at: datetime | None = None,
             on_start=None, power: dict | None = None, call=cb.call) -> dict:
    """One card, one loop level, every problem in order. Each reply is synced to the disk before
    the next problem starts, so a pass resumes at its next problem after a clean stop, a failed call
    or a hard stop. Writes replies.jsonl (sorted by task_id) and pass.json when the last problem is
    done, in the form codebench's score and report read."""
    spec = cb.bench_spec(cfg, bench)
    stop = stop or threading.Event()
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / "pass.json").exists(), f"DORY-RESUME: {out.name} is complete")
    path, log, part = out / "replies.card0.jsonl", out / "server.card0.log", out / "pass.partial.json"
    fixed = {"bench": bench, "snapshot": snap, "engine": cfg["engine"], "build_caveat": cfg["build_caveat"],
             "base": base_facts, "server": cfg["server"], "decode": cfg["decode"], "thinking": cb.think_settings(cfg),
             "prompt": cfg["prompt"], "subset": subset, "loops_asked": cfg["loops"]["asked"], "s121": cfg["s121"],
             "cpu_check": cpu}
    meta = {"step": "generate", **fixed, "buses": [bus], "card_shift": 0, "segments": []}
    require(part.exists() or not path.exists(), f"DORY-RESUME: {out.name} holds replies and no record of their pass")
    if part.exists():
        meta = json.loads(part.read_text(encoding="utf-8"))
        differ = [k for k in FIXED if meta.get(k) != json.loads(json.dumps(fixed[k]))]
        require(not differ, f"DORY-RESUME: {out.name} was started with another {differ}")
    done = replies_on_disk(path)
    ids = [t["task_id"] for t in tasks]
    require([r["task_id"] for r in done] == ids[:len(done)],
            f"DORY-RESUME: the replies on disk are not the first {len(done)} problems of this pass")
    for i, s in enumerate(meta["segments"]):
        if s.get("open"):  # DORY-POWER: a segment with no end is a hard stop; its replies are what the disk holds
            mine = [r for r in done if r.get("segment") == i]
            s.pop("open")
            s.update({"ended_at": None, "stopped": "hard stop", "to_task": s["from_task"] + len(mine),
                      "seconds": mine[-1]["segment_seconds"] if mine else 0.0, "seconds_are": "to its last reply",
                      "thermal_slow_seconds": slowed(s.get("card_at_ready"), mine[-1].get("card_thermal_slow_us"))
                      if mine else None})
    n_seg = len(meta["segments"])
    seg = {"started_at": cb.now(), "from_task": len(done), "bus": bus, "identity": identity, "code": code_identity(),
           "open": True}
    meta["segments"].append(seg)
    write_whole(part, json.dumps(meta, indent=1))  # the segment is on record before its server starts
    t0 = time.time()

    def close(**fields) -> None:
        """The segment's end, on disk with the replies it left."""
        seg.pop("open", None)
        seg.update({"ended_at": cb.now(), "seconds": round(time.time() - t0, 1), "to_task": len(done), **fields})
        write_whole(part, json.dumps(meta, indent=1))

    stopped = stop_reason(stop, stop_file, stop_at)
    try:
        if not stopped and len(done) < len(tasks):
            with make_server(bus, log) as srv, open(path, "a", encoding="utf-8") as f:
                sync_dir(out)
                facts = getattr(srv, "start_facts", {})
                loops = (facts.get("loops") or {}).get("loops")
                require(loops == cfg["loops"]["asked"], f"DORY-LOOPS: the server gives {loops} loops")
                memory = getattr(srv, "host_memory", lambda: None)
                card = getattr(srv, "card_state", dict)
                seg.update({"server": facts, "card_mib_peak": None, "power": power, "card_at_ready": card(),
                            "host_at_ready": {"server": memory(), "machine": host_meminfo()}})
                write_whole(part, json.dumps(meta, indent=1))
                if on_start:
                    on_start(facts, seg)
                for t in tasks[len(done):]:
                    stopped = stop_reason(stop, stop_file, stop_at)
                    if stopped:
                        break
                    res = call(srv, cfg, cb.user_message(cfg, spec, t))  # codebench's call, or another model's
                    state = card()
                    mib = state.get("mib")
                    if mib is not None and (seg["card_mib_peak"] is None or mib > seg["card_mib_peak"]):
                        seg["card_mib_peak"] = mib
                    row = {"task_id": t["task_id"], "card": 0, "bus": bus,
                           "guest_index": (identity or {}).get("guest_index"), "engine": cfg["engine"],
                           "loops": loops, "segment": n_seg, "segment_seconds": round(time.time() - t0, 3),
                           "card_mib": mib, "card_temp_c": state.get("temp_c"), "card_clock_mhz": state.get("clock_mhz"),
                           "card_watts": state.get("watts"), "card_thermal_slow_us": state.get("thermal_slow_us"),
                           "host_rss_mib": (memory() or {}).get("rss_mib"), **res}
                    f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    f.flush()
                    os.fsync(f.fileno())  # on the disk before the next problem starts
                    done.append(row)
                seg["host_at_end"] = {"server": memory(), "machine": host_meminfo()}
                seg["card_at_end"] = card()
                seg["thermal_slow_seconds"] = slowed(seg["card_at_ready"], seg["card_at_end"].get("thermal_slow_us"))
    except BaseException as e:  # the replies written so far stay, and the segment says how it ended
        close(stopped=None, error=f"{type(e).__name__}: {e}")
        raise
    close(stopped=stopped)
    if len(done) < len(tasks):
        return {**meta, "stopped": stopped or "stopped", "done": len(done), "tasks": len(tasks)}
    ran = [s for s in meta["segments"] if s.get("server")]
    require(ran, "DORY-RESUME: no segment of this pass ran a server")
    rows = sorted(replies_on_disk(path), key=lambda r: r["task_id"])
    require([r["task_id"] for r in rows] == sorted(ids), "DORY-CALL: a problem has no reply or has two")
    levels = {r["loops"] for r in rows} | {s["server"]["loops"]["loops"] for s in ran}
    require(levels == {cfg["loops"]["asked"]}, f"DORY-LOOPS: the pass holds the loop levels {sorted(levels)}")
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)  # as codebench.write_jsonl
    final = out / "replies.jsonl"
    if final.exists():  # a hard stop between this file and pass.json
        require(final.read_text(encoding="utf-8") == text, "DORY-POWER: replies.jsonl is not the replies on disk")
    else:
        write_whole(final, text)
    last = ran[-1]
    meta.update({
        "loops": last["server"]["loops"], "code": last["code"], "started_at": meta["segments"][0]["started_at"],
        "ended_at": seg["ended_at"], "seconds": round(sum(s["seconds"] for s in ran), 1),
        "hard_stops": sum(s.get("stopped") == "hard stop" for s in meta["segments"]),
        # DORY-HEAT: of "seconds", how long the driver slowed the card for heat (None where a segment has no reading)
        "thermal_slow_seconds": (round(sum(s["thermal_slow_seconds"] for s in ran), 1)
                                 if all(s.get("thermal_slow_seconds") is not None for s in ran) else None),
        "cards": [{"card": 0, "bus": last["bus"], "tasks": len(tasks), "server": last["server"],
                   "identity": last["identity"], "power": last.get("power")}],
        "card_mib_peak": max((s["card_mib_peak"] for s in ran if s.get("card_mib_peak") is not None), default=None),
        "replies_sha256": cb.sha256_file(final)})
    write_whole(out / "pass.json", json.dumps(meta, indent=1))
    part.unlink()
    sync_dir(out)
    return meta


def adopt_validation(out: Path, run: dict, source: Path, spec: dict) -> dict:
    """The canonical solutions do not depend on the model: a Dory run takes the validation and the
    sandbox check of a run of the same benchmark and snapshot, and names that run."""
    require((source / "RUN.json").exists(), f"DORY-VALIDATE: no run {source.name}")
    src = json.loads((source / "RUN.json").read_text(encoding="utf-8"))
    require(src.get("bench") == run["bench"] and src.get("snapshot") == run["snapshot"],
            f"DORY-VALIDATE: {source.name} holds another benchmark or snapshot")
    require((src.get("validate") or {}).get("ok") and src["validate"]["excluded"] == spec.get("exclude", {}),
            f"DORY-VALIDATE: {source.name} has no passing validation with these exclusions")
    require(src.get("sandbox"), f"DORY-VALIDATE: {source.name} has no sandbox check")
    return update_run(out, validate=src["validate"], sandbox=src["sandbox"],
                         validate_from={"run": source.name, "validate_sha256": src["validate"]["sha256"]})


# ------------------------------------------------------------------ summary
def pass_rows(p: Path) -> tuple[list[dict], bool]:
    if (p / "pass.json").exists():
        return cb.read_jsonl(p / "replies.jsonl"), True
    data = (p / "replies.card0.jsonl").read_bytes() if (p / "replies.card0.jsonl").exists() else b""
    return [json.loads(ln) for ln in data[:data.rfind(b"\n") + 1].splitlines()], False  # whole lines; reads only


def summary(out: Path) -> dict:
    run = json.loads((out / "RUN.json").read_text(encoding="utf-8"))
    passes, first = [], {}
    for p in sorted(out.glob("pass-*"), key=lambda p: int(p.name.split("-")[1])):
        rows, complete = pass_rows(p)
        meta = json.loads((p / ("pass.json" if complete else "pass.partial.json")).read_text(encoding="utf-8"))
        pred = [r.get("predicted_n") or 0 for r in rows]
        pms = sum(r.get("predicted_ms") or 0 for r in rows)
        mib = [r["card_mib"] for r in rows if r.get("card_mib") is not None]
        row = {"pass": int(p.name.split("-")[1]), "complete": complete, "replies": len(rows),
               "loops": sorted({r.get("loops") for r in rows}), "bus": sorted({r.get("bus") for r in rows}),
               "reasons": cb.counts([{"status": r.get("reason") or "ok"} for r in rows]),
               "cut_at_budget": sum(r.get("reason") in ("stop_limit", "think_unclosed") for r in rows),
               "predicted_tokens": sum(pred), "median_tokens_a_reply": statistics.median(pred) if pred else None,
               "most_tokens_a_reply": max(pred, default=None),
               "decode_tok_s": round(sum(pred) / (pms / 1000), 2) if pms else None,
               "wall_seconds": round(sum(r.get("wall_seconds") or 0 for r in rows), 1),
               "generate_seconds": round(sum(s.get("seconds") or 0 for s in meta.get("segments", [])), 1),
               "segments": len(meta.get("segments", [])),
               "hard_stops": sum(s.get("stopped") == "hard stop" or bool(s.get("open")) for s in meta.get("segments", [])),
               "card_mib_peak": max(mib, default=None),
               "card_temp_c": [f(x) if x else None for f in (min, max)
                               for x in [[r["card_temp_c"] for r in rows if r.get("card_temp_c") is not None]]],
               "card_clock_mhz": [f(x) if x else None for f in (min, max)
                                  for x in [[r["card_clock_mhz"] for r in rows if r.get("card_clock_mhz") is not None]]],
               "thermal_slow_seconds": [s.get("thermal_slow_seconds") for s in meta.get("segments", []) if s.get("server")],
               "host_rss_mib_peak": max((r["host_rss_mib"] for r in rows if r.get("host_rss_mib") is not None), default=None),
               "host_at_ready": [s.get("host_at_ready") for s in meta.get("segments", []) if s.get("server")][:1],
               "power_limit_w": sorted({(s.get("power") or {}).get("limit_w") for s in meta.get("segments", [])
                                        if s.get("power")}, key=str)}
        mine = {r["task_id"]: (r.get("content"), r.get("tokens")) for r in rows}
        if first:
            # A repeat is the same reply when its text is. The token ids are counted beside it, where both
            # passes hold them: a pass from before the ids were kept holds none, and says nothing of them.
            common = [t for t in mine if t in first]
            held = [t for t in common if mine[t][1] is not None and first[t][1] is not None]
            row["repeats"] = {"tasks": len(common), "same_bytes": sum(mine[t][0] == first[t][0] for t in common),
                              "differing": sorted(t for t in common if mine[t][0] != first[t][0]),
                              "tokens": {"compared": len(held), "same": sum(mine[t][1] == first[t][1] for t in held),
                                         "differing": sorted(t for t in held if mine[t][1] != first[t][1])}}
        else:
            first = mine
        passes.append(row)
    return {"run": out.name, "bench": run["bench"], "engine": run.get("engine"), "thinking": run.get("thinking"),
            "loops": run.get("loops"), "passes": passes}


# ------------------------------------------------------------------ main
def on_server_start(out: Path, pass_no: int, facts: dict, seg: dict) -> None:
    """RUN.json takes the loop count as read back, and every server start of the run: when, on
    which card, under which power cap, and the host memory the server held once loaded."""
    run = json.loads((out / "RUN.json").read_text(encoding="utf-8"))
    starts = [*run.get("server_starts", []),
              {"pass": pass_no, "at": seg["started_at"], "bus": seg["bus"], "loops": facts["loops"]["loops"],
               "power": seg.get("power"), "host_at_ready": seg.get("host_at_ready")}]
    update_run(out, loops=facts["loops"], server_starts=starts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["generate", "report", "summary", "order"])
    ap.add_argument("run", nargs="*")
    ap.add_argument("--bench", default="humanevalplus")
    ap.add_argument("--pass", dest="pass_no", type=int, default=1)
    ap.add_argument("--thinking", choices=["off", "on"])
    ap.add_argument("--loops", type=int, help="generate: the loop level of this run's server")
    ap.add_argument("--bus", help="generate: the one card, by PCI bus")
    ap.add_argument("--validated-by", help="generate, a new run: a run of this benchmark whose validation it adopts")
    ap.add_argument("--sample", type=int, help="generate: only N problems, spread evenly (a trial; not scored)")
    ap.add_argument("--stop-at", help="generate: start no problem at or after this UTC time, 2026-12-28T14:45:00Z")
    ap.add_argument("--cpu-check", action="store_true",
                    help=f"generate with the CPU build and no card; the run's name starts {CPU_PREFIX}. Never a result")
    ap.add_argument("--record", help="report: write manifests/measurements/<NAME>.json")
    a = ap.parse_args(argv)
    try:
        cfg = load_config()
        if a.step == "order":  # DORY-ORDER: one "bench thinking" line a configuration, for the round's driver
            require(not a.run, "DORY: order takes no run")
            require({b for b, _ in ROUND_ORDER} <= set(cfg["benchmarks"]), "DORY-ORDER: a benchmark the config does not have")
            print("\n".join(f"{bench} {thinking}" for bench, thinking in ROUND_ORDER))
            return 0
        if a.step == "summary":
            for name in a.run:
                print(json.dumps(summary(cb.run_dir(name))))
            return 0
        require(len(a.run) == 1, "DORY: one run")
        out = cb.run_dir(a.run[0])
        if a.step == "report":
            run = json.loads((out / "RUN.json").read_text(encoding="utf-8"))
            require(run.get("engine") == cfg["engine"], f"DORY-ENGINE: {out.name} is a run of {run.get('engine')}")
            rep = cb.report(cfg, out)
            rep.update(loops=run.get("loops"), thinking=run.get("thinking"), validate_from=run.get("validate_from"))
            (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
            if a.record:
                metas = [json.loads((out / f"pass-{p['pass']}" / "pass.json").read_text(encoding="utf-8"))
                         for p in rep["passes"]]
                require(not any(m.get("cpu_check") for m in metas), "DORY-RECORD: a CPU check is never a result")
                dest = REPO / "manifests" / "measurements" / f"{a.record}.json"
                require(not dest.exists(), f"DORY-RECORD: {dest.name} exists")
                rec = cb.record(rep, run, metas)
                rec.update(loops=[m["loops"] for m in metas], validate_from=run.get("validate_from"),
                           dory_code=[m["code"].get("dory_files") for m in metas])
                dest.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
            print(json.dumps(rep["passes"], indent=1))
            print(json.dumps(rep.get("determinism"), indent=1))
            return 0
        require(a.thinking and a.loops is not None, "DORY: generate needs --thinking off|on and --loops K")
        require(a.cpu_check or a.bus, "DORY: generate needs --bus")
        require(out.name.startswith(CPU_PREFIX) == a.cpu_check,
                f"DORY: only a CPU check's run name starts {CPU_PREFIX}")
        cfg = with_loops(cfg, a.loops, a.cpu_check)
        tasks, snap = cb.load_tasks(cfg, a.bench)
        spec = cb.bench_spec(cfg, a.bench)
        run = start_run(out, a.bench, snap, cb.interpreter(spec))
        if not run.get("validate"):
            require(a.validated_by, "DORY-VALIDATE: a new run needs --validated-by RUN0")
            run = adopt_validation(out, run, cb.run_dir(a.validated_by), spec)
        require((run.get("validate") or {}).get("ok") and run["validate"]["excluded"] == spec.get("exclude", {}),
                "DORY-VALIDATE: every canonical solution but the excluded must pass")
        require(run.get("sandbox"), "DORY-VALIDATE: the run has no sandbox check")
        require(run.get("thinking") in (None, a.thinking),
                f"CB-THINK: the run is thinking {run.get('thinking')}; every pass keeps its pick")
        require(run.get("engine") in (None, cfg["engine"]), f"DORY-ENGINE: the run is {run.get('engine')}'s")
        require((run.get("loops") or {}).get("asked") in (None, a.loops),
                f"DORY-LOOPS: the run is at {(run.get('loops') or {}).get('asked')} loops; a run holds one level")
        cfg = cb.with_bench_budget(cb.with_thinking(cfg, a.thinking == "on"), spec)
        base, facts = base_model(cfg)
        update_run(out, thinking=a.thinking, engine=cfg["engine"], base=facts,
                   loops=run.get("loops") or {"asked": a.loops})
        todo, subset = trial(cb.split_excluded(spec, tasks)[0], a.sample)
        bus = a.bus or "cpu"
        identity = None if a.cpu_check else cb.card_identity([bus])[bus]
        power = None if a.cpu_check else card_power(bus)
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        meta = generate(cfg, a.bench, out / f"pass-{a.pass_no}", server_factory(cfg, base, facts["layers"], a.cpu_check),
                        bus, facts, todo, snap, identity, subset, a.cpu_check, stop,
                        out.parent / STOP_FILE, utc(a.stop_at) if a.stop_at else None,
                        lambda f, seg: on_server_start(out, a.pass_no, f, seg), power)
        if meta.get("stopped"):
            print(json.dumps({"stopped": meta["stopped"], "done": meta["done"], "tasks": meta["tasks"]}))
            return STOPPED
        print(json.dumps({k: meta[k] for k in ("seconds", "replies_sha256", "loops")}))
    except (cb.BenchError, gs.ServerError, sb.SandboxError, mf.ManifestError, OSError) as e:  # OSError: the server went away
        print(f"[dory] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
