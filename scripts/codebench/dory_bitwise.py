#!/usr/bin/env python3
"""The Dory bitwise check: does one prompt get the same bits whatever the server did before it?

It scores nothing and is never a result. For one loop level, problem, thinking pick and decode, the
same prompt is answered on five legs:

  rounds  the rounds' own binary, a fresh server, the problem first (token ids only)
  A       the logits binary, a fresh server, the problem first
  clear   the same server as A, after three other problems
  reload  a new server, the problem first
  card    a new server on the other card, the problem first

The logits binary is the pinned source with scripts/codebench/dory-logits.patch. After each token is
sampled it writes the step, the token, the sha256 of the float32 logits of the whole vocabulary as
they stand in memory, and the bits of the greatest logit. Step 0 is the prompt's last position. The
patch reads and changes nothing; the `rounds` leg shows it, since the rounds' binary must give the
same token ids. The rounds never use the logits binary.

  dory_bitwise.py run NAME --loops K --bus BUS [--units rounds,A,reload] [--thinking off|on] [--decode greedy|sampled]
                                               [--bench B] [--stop-at UTC]
  dory_bitwise.py run NAME --loops K --bus OTHER_BUS --units card
  dory_bitwise.py compare NAME
  dory_bitwise.py dump NAME --loops K --bench B --thinking on --decode greedy --leg reload --step-no N --bus BUS
  dory_bitwise.py diff A.f32 B.f32

A unit is one server start. A finished unit is passed over, so a stopped run goes on where it was.
"""
import argparse
import array
import hashlib
import json
import signal
import sys
import threading
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "codebench"), str(REPO / "scripts" / "grader"), str(REPO / "src")]

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import grader_server as gs  # noqa: E402
from weaver_train import manifest as mf  # noqa: E402

CONFIG = REPO / "config" / "codebench-dory-bitwise.toml"
PATCH = REPO / "scripts" / "codebench" / "dory-logits.patch"
OWN_FILES = ("scripts/codebench/dory_bitwise.py", "config/codebench-dory-bitwise.toml", "scripts/codebench/dory-logits.patch")
UNITS = {"rounds": ["rounds"], "A": ["A", "clear"], "reload": ["reload"], "card": ["card"]}
THINKING, DECODES = ("off", "on"), ("greedy", "sampled")
require = cb.require


def load_check(path: Path = CONFIG) -> dict:
    check = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    require(cb.sha256_file(PATCH) == check["logits"]["patch_sha256"], "BITWISE: the patch is not the one the config names")
    return check


def decode_body(check: dict, name: str) -> dict:
    """What replaces the rounds' decode in a /completion call. Greedy replaces nothing."""
    require(name in DECODES, f"BITWISE: no decode {name!r}")
    if name == "greedy":
        return {}
    s = check["sampled"]
    return {"temperature": s["temperature"], "top_p": s["top_p"], "top_k": 0, "min_p": 0.0,
            "samplers": ["top_p", "temperature"], "seed": check["seed"]}


class Decoded:
    """The server as codebench's call sees it, with the decode of a /completion call replaced and
    the server's own account of its sampling kept."""

    def __init__(self, srv, body: dict, n_predict: int | None = None):
        self.srv, self.body, self.n_predict, self.settings = srv, body, n_predict, None

    def post(self, path: str, body: dict | None) -> dict:
        if path == "/completion":
            body = {**body, **self.body, **({"n_predict": self.n_predict} if self.n_predict is not None else {})}
        r = self.srv.post(path, body)
        if path == "/completion":
            g = r.get("generation_settings") or {}
            self.settings = {k: g.get(k) for k in ("temperature", "top_p", "top_k", "min_p", "samplers", "seed", "n_predict")}
        return r

    def __getattr__(self, name):
        return getattr(self.srv, name)


class LogitsServer(dory.Server):
    """The logits binary. It is told where to write through its environment, and nothing else differs."""

    def __init__(self, *args, logits: Path, dump_step: int | None = None):
        super().__init__(*args)
        self.logits, self.dump_step = Path(logits), dump_step

    def command(self, port: int) -> list[str]:
        env = [f"DORY_LOGITS_OUT={self.logits}"] + ([f"DORY_LOGITS_DUMP_STEP={self.dump_step}"] if self.dump_step is not None else [])
        return ["/usr/bin/env", *env, *super().command(port)]


def logits_binary(cfg: dict, check: dict) -> Path:
    binary = Path(cb.env("WEAVER_TRAIN_DORY_LOGITS_TOOLCHAIN")) / check["logits"]["build_dir"] / "bin" / "llama-server"
    require(binary.is_file(), "BITWISE: no logits llama-server at the configured build_dir")
    got = cb.sha256_file(binary)
    require(got == check["logits"]["binary_sha256"], f"BITWISE: the logits binary hashes to {got}")
    require(got != cfg["server"]["binary_sha256"], "BITWISE: the logits binary is the rounds' binary")
    return binary


def steps_since(path: Path, at: int) -> list[dict]:
    with open(path, "rb") as f:
        f.seek(at)
        return [json.loads(line) for line in f.read().splitlines()]


def check_steps(steps: list[dict], tokens: list[int] | None) -> int:
    """The step records of one reply: one task, steps 0..n-1, and the reply's own token ids first.
    Returns how many tokens were sampled beyond the reply (the end token is sampled and not sent)."""
    require(steps and len({s["task"] for s in steps}) == 1, "BITWISE: the step records are not one reply's")
    require([s["step"] for s in steps] == list(range(len(steps))), "BITWISE: the steps are not 0, 1, 2, ...")
    tokens = tokens or []
    require([s["token"] for s in steps[:len(tokens)]] == tokens and 0 <= len(steps) - len(tokens) <= 1,
            "BITWISE: the step records' tokens are not the reply's")
    return len(steps) - len(tokens)


def step_lines(steps: list[dict]) -> str:
    return "".join(json.dumps({k: s[k] for k in ("step", "token", "sha256", "max_bits")}, sort_keys=True) + "\n" for s in steps)


def first_difference(a: list[dict], b: list[dict]) -> dict:
    """Leg b against leg a, step by step. The logits of a step come from the tokens before it, so
    they are compared up to and at the first differing token, and not past it."""
    n = min(len(a), len(b))
    tok = next((i for i in range(n) if a[i]["token"] != b[i]["token"]), None)
    upto = n if tok is None else tok + 1
    logit = next((i for i in range(upto) if a[i]["sha256"] != b[i]["sha256"]), None)
    return {"steps": [len(a), len(b)], "compared": upto,
            "identical": logit is None and tok is None and len(a) == len(b),
            "logits_identical_steps": upto if logit is None else logit,
            "first_logit_step": logit, "first_token_step": tok,
            "token_matches_at_first_logit_step": None if logit is None else a[logit]["token"] == b[logit]["token"],
            "max_bits_at_first_logit_step": None if logit is None else [a[logit]["max_bits"], b[logit]["max_bits"]]}


def logit_diff(a: bytes, b: bytes) -> dict:
    """Two full logit vectors of one step: how many values differ in their bits, and the greatest difference."""
    require(len(a) == len(b) and len(a) % 4 == 0, "BITWISE: the two dumps are not vectors of one length")
    x, y, xb, yb = array.array("f"), array.array("f"), array.array("I"), array.array("I")
    for arr, data in ((x, a), (y, b), (xb, a), (yb, b)):
        arr.frombytes(data)
    differ = [i for i in range(len(xb)) if xb[i] != yb[i]]
    gaps = [abs(x[i] - y[i]) for i in differ if x[i] == x[i] and y[i] == y[i]]
    return {"values": len(xb), "differ": len(differ), "greatest_difference": max(gaps, default=0.0),
            "first_differing_token": differ[0] if differ else None,
            "sha256": [hashlib.sha256(a).hexdigest(), hashlib.sha256(b).hexdigest()]}


def cell_dir(out: Path, loops: int, bench: str, thinking: str, decode: str) -> Path:
    return out / f"k{loops}" / f"{bench}-{thinking}-{decode}"


def on_another_card(folder: Path, unit: str, bus: str) -> None:
    """The card leg is the one leg on the other card. It is refused on the card that ran A, and A on the card
    that ran the card leg, before a server starts. compare() refuses the two legs again when it reads them."""
    other = {"card": "A", "A": "card"}.get(unit)
    if other is None or not (folder / f"{other}.json").exists():
        return
    ran = json.loads((folder / f"{other}.json").read_text(encoding="utf-8"))["bus"]
    require(not cb.same_card(bus, ran), f"BITWISE: {folder.name}: {bus} is the card that ran {'A' if other == 'A' else 'the card leg'} "
                                        f"({ran}); the card leg runs on the other card")


def run_unit(unit: str, folder: Path, make_server, bus: str, cfg: dict, spec: dict, p: dict, others: list[dict],
             decode: str, body: dict, fixed: dict, dump_step: int | None = None) -> bool:
    """One server start: the problem first, and for unit A three others and the problem again.
    Writes each leg's steps and then its record; the record marks the leg done. True if it ran."""
    legs = UNITS[unit]
    if dump_step is None and all((folder / f"{leg}.json").exists() for leg in legs):
        return False
    on_another_card(folder, unit, bus)
    folder.mkdir(parents=True, exist_ok=True)
    tag = unit if dump_step is None else f"dump-{unit}"
    log, raw = folder / f"{tag}.server.log", folder / f"{tag}.logits.jsonl"
    if unit != "rounds" and raw.exists():
        raw.unlink()  # the unit starts over: its raw step file is this start's only
    sequence = [p, *others, p] if unit == "A" else [p]
    with make_server(bus, log, raw, dump_step) as srv:
        facts = srv.start_facts
        require(facts["loops"]["loops"] == cfg["loops"]["asked"], f"BITWISE: the server gives {facts['loops']['loops']} loops")
        for i, task in enumerate(sequence):
            last = i == len(sequence) - 1
            at = raw.stat().st_size if raw.exists() else 0
            proxy = Decoded(srv, body, dump_step + 1 if dump_step is not None and last else None)
            res = cb.call(proxy, cfg, cb.user_message(cfg, spec, task))
            require(res.get("reason") != "too_long" and not res.get("reply_parse_fault"), f"BITWISE: {task['task_id']} got no reply")
            steps = steps_since(raw, at) if unit != "rounds" else None
            beyond = check_steps(steps, res["tokens"]) if steps is not None else None
            if dump_step is not None or 0 < i < len(sequence) - 1:
                continue  # the three other problems leave no leg, and a dump leaves only its vector
            leg = legs[0] if i == 0 else legs[-1]
            rec = {**fixed, "leg": leg, "unit": unit, "calls_before": i, "decode": decode, "decode_sent": body,
                   "generation_settings": proxy.settings, "bus": bus, "device_line": facts["device_line"],
                   "loops": facts["loops"]["loops"], "cache_mode": facts["loops"]["cache_mode"],
                   "n_layer": facts["loops"]["n_layer"], "build_info": facts["build_info"],
                   "binary": "rounds" if unit == "rounds" else "logits", "binary_sha256": cb.sha256_file(srv.binary),
                   "task_id": task["task_id"], "prompt_sha256": res["prompt_sha256"], "n_prompt": res["n_prompt"],
                   "predicted_n": res["predicted_n"], "stop_type": res["stop_type"], "reason": res["reason"],
                   "content_sha256": cb.sha256_text(res["content"]), "tokens": res["tokens"], "at": cb.now(),
                   "card": srv.card_state()}
            if steps is not None:
                text = step_lines(steps)
                dory.write_whole(folder / f"{leg}.steps.jsonl", text)
                rec.update(steps=len(steps), sampled_beyond_reply=beyond, steps_sha256=cb.sha256_text(text),
                           n_vocab=steps[0]["n_vocab"], nan_steps=sum(s["nan"] > 0 for s in steps),
                           token_is_not_greatest=sum(s["token"] != s["argmax"] for s in steps))
            dory.write_whole(folder / f"{leg}.json", json.dumps(rec, indent=1))
    return True


def round_tokens(out: Path, loops: int, bench: str, thinking: str, task_id: str) -> list[int] | None:
    """The token ids a round recorded for this problem at this level, greedy, if that round is in the store."""
    path = out.parent / f"dory-k{loops}-{bench}-{thinking}" / "pass-1" / "replies.jsonl"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["task_id"] == task_id:
            return row.get("tokens")
    return None


def compare(out: Path) -> dict:
    cells = []
    for folder in sorted(p for p in out.glob("k*/*") if p.is_dir()):
        legs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")}
        if "A" not in legs:
            continue
        a = legs["A"]
        steps = {leg: [json.loads(line) for line in (folder / f"{leg}.steps.jsonl").read_text().splitlines()]
                 for leg in legs if leg != "rounds"}
        cell = {"loops": a["loops"], "task_id": a["task_id"], "thinking": a["thinking"], "decode": a["decode"],
                "steps": a["steps"], "stop_type": a["stop_type"], "prompt_sha256": a["prompt_sha256"],
                "bench": a["bench"], "bus": a["bus"], "seed": a["seed"],
                "rounds_binary_same_tokens": legs["rounds"]["tokens"] == a["tokens"] if "rounds" in legs else None}
        if a["decode"] == "greedy":
            was = round_tokens(out, a["loops"], a["bench"], a["thinking"], a["task_id"])
            cell["round_reply_same_tokens"] = None if was is None else was == a["tokens"]
        for leg in ("clear", "reload", "card"):
            if leg in legs:
                same = [k for k in ("loops", "cache_mode", "build_info", "binary_sha256", "model_sha256", "seed", "decode",
                                    "prompt_sha256", "generation_settings") if legs[leg][k] != a[k]]
                require(not same, f"BITWISE: {folder.name} {leg} differs from A in {same}")
                require(leg != "card" or not cb.same_card(legs[leg]["bus"], a["bus"]),
                        f"BITWISE: {folder.name}: the card leg ran on {legs[leg]['bus']}, the card that ran A ({a['bus']})")
                cell[leg] = {"bus": legs[leg]["bus"], **first_difference(steps["A"], steps[leg])}
        cells.append(cell)
    return {"cells": cells}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["run", "compare", "dump", "diff"])
    ap.add_argument("name", nargs="+")
    ap.add_argument("--loops", type=int)
    ap.add_argument("--bus")
    ap.add_argument("--units", default="rounds,A,reload")
    ap.add_argument("--bench")
    ap.add_argument("--thinking", choices=THINKING)
    ap.add_argument("--decode", choices=DECODES)
    ap.add_argument("--leg", choices=["A", "clear", "reload", "card"])
    ap.add_argument("--step-no", type=int, dest="step_no")
    ap.add_argument("--stop-at")
    a = ap.parse_args(argv)
    try:
        if a.step == "diff":
            require(len(a.name) == 2, "BITWISE: diff takes two dumps")
            print(json.dumps(logit_diff(Path(a.name[0]).read_bytes(), Path(a.name[1]).read_bytes())))
            return 0
        require(len(a.name) == 1, "BITWISE: one run name")
        out = cb.run_dir(a.name[0])
        require(out.name.startswith("dory-bitwise"), "BITWISE: the run's name starts dory-bitwise")
        if a.step == "compare":
            res = compare(out)
            dory.write_whole(out / "compare.json", json.dumps(res, indent=1))
            for c in res["cells"]:
                print(json.dumps({k: (v if not isinstance(v, dict) else
                                      {x: v[x] for x in ("bus", "identical", "logits_identical_steps", "first_logit_step", "first_token_step")})
                                  for k, v in c.items() if k != "prompt_sha256"}))
            return 0
        require(a.loops is not None and a.bus, "BITWISE: needs --loops K and --bus")
        require(a.step == "run" or (a.bench and a.thinking and a.decode and a.leg and a.step_no is not None),
                "BITWISE: dump needs --bench, --thinking, --decode, --leg and --step-no")
        check, base_cfg = load_check(), dory.with_loops(dory.load_config(), a.loops)
        units = a.units.split(",") if a.step == "run" else [{"clear": "A"}.get(a.leg, a.leg)]
        require(all(u in UNITS for u in units), f"BITWISE: units are of {sorted(UNITS)}")
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        stop_at = dory.utc(a.stop_at) if a.stop_at else None
        for bench, picks in check["problems"].items():
            if a.bench and bench != a.bench:
                continue
            tasks, _snap = cb.load_tasks(base_cfg, bench)
            spec = cb.bench_spec(base_cfg, bench)
            by_id = {t["task_id"]: t for t in cb.split_excluded(spec, tasks)[0]}
            p, others = by_id[picks["p"]], [by_id[t] for t in picks["others"]]
            for thinking in (a.thinking,) if a.thinking else THINKING:
                cfg = cb.with_bench_budget(cb.with_thinking(base_cfg, thinking == "on"), spec)
                base, facts = dory.base_model(cfg)
                scfg, binary = cb.server_config(cfg), logits_binary(cfg, check)
                rounds = dory.server_factory(cfg, base, facts["layers"])

                def make(bus, log, raw, dump_step, unit=None):
                    if unit == "rounds":
                        return rounds(bus, log)
                    return LogitsServer(scfg, binary, base, bus, log, facts["layers"], False, logits=raw, dump_step=dump_step)
                for decode in (a.decode,) if a.decode else DECODES:
                    folder = cell_dir(out, a.loops, bench, thinking, decode)
                    fixed = {"kind": "bitwise-check", "engine": cfg["engine"], "thinking": thinking, "bench": bench,
                             "seed": check["seed"] if decode == "sampled" else cfg["server"]["seed"],
                             "model_sha256": cfg["base"]["gguf_sha256"], "patch_sha256": check["logits"]["patch_sha256"],
                             "rounds_binary_sha256": cfg["server"]["binary_sha256"], "flags": scfg["server"]["flags"],
                             "context": scfg["server"]["context"], "cache_off_flags": scfg["server"]["cache_off_flags"],
                             "code": dory.code_identity(),
                             "bitwise_files": {f: cb.sha256_file(REPO / f) for f in OWN_FILES}}
                    for unit in units:
                        reason = dory.stop_reason(stop, out.parent / dory.STOP_FILE, stop_at)
                        if reason:
                            print(json.dumps({"stopped": reason}))
                            return dory.STOPPED
                        ran = run_unit(unit, folder, lambda b, lg, raw, d, u=unit: make(b, lg, raw, d, u), a.bus, cfg, spec, p,
                                       others, decode, decode_body(check, decode), fixed,
                                       a.step_no if a.step == "dump" else None)
                        print(json.dumps({"loops": a.loops, "cell": folder.name, "unit": unit, "ran": ran, "at": cb.now()}), flush=True)
    except (cb.BenchError, gs.ServerError, mf.ManifestError, OSError) as e:
        print(f"[dory-bitwise] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
