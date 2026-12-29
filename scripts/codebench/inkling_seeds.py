#!/usr/bin/env python3
"""Inkling 2 Mini at effort low with a sampled decode: one whole pass a seed.

inkling_low.py's run with one thing changed: the decode is sampled, and the run's seed is the seed
of every reply's draw. The model file, the build, the context, the cap, the request's prompt and
the split of the reply are as before. The sampler is the s157 pilot's: temperature 0.7, top_k 40,
top_p 0.95, repetition penalty 1.0 over 64 tokens, in the chain penalties, top_k, top_p,
temperature. A run holds one seed; its name ends -seedNN, and its RUN.json, every pass and every
reply line hold the seed and every sampler setting, as sent and as the server gave them back.

  inkling_seeds.py generate RUN-seedNN --seed N --bench B --bus BUS --validated-by RUN0 [--pass K] [--sample M] [--stop-at UTC]
  inkling_seeds.py report RUN-seedNN
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "codebench"), str(REPO / "scripts" / "grader"), str(REPO / "src")]

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import inkling  # noqa: E402
import inkling_low  # noqa: E402

OWN_FILE = "scripts/codebench/inkling_seeds.py"
# The s157 pilot's sampler (its plan of 2026-12-24): only the temperature is other than Granite's g23 line.
SAMPLING = {"temperature": 0.7, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "repeat_penalty": 1.0, "repeat_last_n": 64,
            "samplers": ["penalties", "top_k", "top_p", "temperature"]}
IN_DECODE = ("temperature", "top_k", "samplers")  # what inkling.py's request takes from the config's decode
ECHO = ("temperature", "top_k", "top_p", "min_p", "repeat_penalty", "repeat_last_n", "samplers", "seed")


def seeded_config(cfg: dict, seed: int) -> dict:
    """A copy of the config with the sampled decode and the seed. Nothing else changes."""
    cb.require(isinstance(seed, int) and seed > 0, "INKLING-SEEDS: a seed is a whole number above 0")
    out = json.loads(json.dumps(cfg))
    out["decode"].update({k: SAMPLING[k] for k in IN_DECODE})
    out["server"]["seed"] = seed
    return out


class Sampled:
    """The server as inkling.py's call sees it. A /completion request gains the sampler settings the
    call does not name itself, and the server's own account of its sampling is kept."""

    def __init__(self, srv):
        self.srv, self.settings = srv, None

    def post(self, path: str, body: dict | None) -> dict:
        if path == "/completion":
            body = {**body, **{k: v for k, v in SAMPLING.items() if k not in IN_DECODE}}
            cb.require({k: body[k] for k in SAMPLING} == SAMPLING, "INKLING-SEEDS: the request does not hold the sampler")
        r = self.srv.post(path, body)
        if path == "/completion":
            g = r.get("generation_settings") or {}
            self.settings = {k: g.get(k) for k in ECHO}
        return r

    def __getattr__(self, name):
        return getattr(self.srv, name)


def sampled_call(call):
    def one(srv, cfg: dict, user: str) -> dict:
        proxy = Sampled(srv)
        res = call(proxy, cfg, user)
        res.update(seed=cfg["server"]["seed"], sampling=SAMPLING, generation_settings=proxy.settings)
        return res
    return one


@contextlib.contextmanager
def seeded(seed: int):
    """inkling_low.py's steps with the sampled decode and this seed; the run's record names both at every write."""
    with inkling_low.low_effort():
        load, update, call, files = inkling.load_config, dory.update_run, inkling.call, dory.OWN_FILES
        inkling.load_config = lambda *a, **k: seeded_config(load(*a, **k), seed)
        dory.update_run = lambda run_dir, **fields: update(run_dir, **fields, seed=seed, sampling=SAMPLING)
        inkling.call = sampled_call(call)
        dory.OWN_FILES = (*dict.fromkeys((*files, OWN_FILE)),)  # a pass records this file too
        try:
            yield
        finally:
            inkling.load_config, dory.update_run, inkling.call = load, update, call


def run_seed(out: Path) -> int | None:
    """The seed a run was started with; None when it has not started."""
    if not (out / "RUN.json").exists():
        return None
    return json.loads((out / "RUN.json").read_text(encoding="utf-8")).get("seed", 0)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        cb.require(len(argv) >= 2 and argv[0] in ("generate", "report") and "--thinking" not in argv,
                   "INKLING-SEEDS: usage: generate|report RUN-seedNN ...; the thinking pick is not given")
        name, rest, seed = argv[1], argv[2:], None
        if "--seed" in rest:
            i = rest.index("--seed")
            seed, rest = int(rest[i + 1]), rest[:i] + rest[i + 2:]
        was = run_seed(Path(cb.env("WEAVER_TRAIN_CODEBENCH_STORE")) / name)
        if argv[0] == "report":
            cb.require(was, f"INKLING-SEEDS: {name} is no seeded run")
            seed = was
        cb.require(seed is not None and name.endswith(f"-seed{seed:02d}"), "INKLING-SEEDS: generate needs --seed N and a run named ...-seedNN")
        cb.require(was in (None, seed), f"INKLING-SEEDS: {name} is a run of seed {was}")
    except (cb.BenchError, ValueError) as e:
        print(f"[inkling-seeds] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    with seeded(seed):
        return inkling.main([argv[0], name, *rest] if argv[0] == "report" else [argv[0], name, *rest, "--thinking", "on"])


if __name__ == "__main__":
    sys.exit(main())
