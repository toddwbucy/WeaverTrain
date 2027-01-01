#!/usr/bin/env python3
"""s121's benchmarks on a third model: Inkling 2 Mini on bare llama.cpp, one copy per card.

It reuses the Dory fit (scripts/codebench/dory.py): one server on one card, every reply on the disk
before the next problem starts, a pass that resumes after a clean or a hard stop, the card's heat in
every reply line, a stop time. It generates only. A finished pass is scored by codebench.py score,
unchanged, as s121's and Dory's passes are.

What differs from s121, and only this (config/codebench-inkling.toml): the model, the engine's
build, and how thinking is asked and read. This model has no enable_thinking and no <think> tags.
Thinking is the template's reasoning_effort, none or high. The model writes its reply as messages,
each with a kind; the reasoning is the thinking messages and the answer is the text messages. The
split is made on token ids here, so the answer a pass records holds no reasoning.

The engine label is llama-cpp-inkling-gguf. It is never pooled with another engine's results.

  inkling.py generate RUN --bench B --thinking off|on --bus BUS --validated-by RUN0
                          [--pass N] [--sample N] [--stop-at 2026-12-28T14:20:00Z]
  inkling.py report RUN
  inkling.py summary RUN [RUN ...]
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
import tomllib
import urllib.error
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "codebench"), str(REPO / "scripts" / "grader"), str(REPO / "src")]

import codebench as cb  # noqa: E402
import dory  # noqa: E402
import grader_server as gs  # noqa: E402
import sandbox as sb  # noqa: E402
from weaver_train import manifest as mf  # noqa: E402

CONFIG = REPO / "config" / "codebench-inkling.toml"
OWN_FILES = ("scripts/codebench/inkling.py", "config/codebench-inkling.toml")
OWN_KEYS = {"engine", "build_caveat", "base", "server", "loops", "thinking"}
require = cb.require


# ------------------------------------------------------------------ INKLING-HOLD: the config
def load_config(path: Path = CONFIG, base: Path = cb.CONFIG) -> dict:
    """s121's config with the Inkling file over it."""
    cfg = cb.load_config(base)
    own = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    require(set(own) == OWN_KEYS, f"INKLING-HOLD: the Inkling config names {sorted(set(own) ^ OWN_KEYS)} beyond or "
                                  f"short of {sorted(OWN_KEYS)}")
    others = (cfg["engine"], "python-hf", dory.load_config()["engine"])
    require(own["engine"] not in others, f"INKLING-ENGINE: the label {own['engine']!r} is another engine's; results would pool")
    named = sorted(set(own["server"]) & set(dory.HELD_SERVER))
    require(not named, f"INKLING-HOLD: the Inkling config names s121's server settings {named}")
    require(not cfg["prompt"]["system"], "INKLING-THINK: with a system message the template's render is another")
    cfg["s121"] = {"engine": cfg["engine"], "config_sha256": cb.sha256_file(base)}
    cfg.update(engine=own["engine"], build_caveat=own["build_caveat"], base=own["base"], thinking=own["thinking"])
    cfg["loops"] = {**own["loops"], "asked": own["loops"]["count"]}
    # s121's three thinking strings are Granite's template's. Here both renders end at the user message's end.
    cfg["decode"].update(think_end=own["thinking"]["end_message"], think_open=own["thinking"]["end_message"],
                         think_close=own["thinking"]["end_message"])
    s = {**{k: cfg["server"][k] for k in dory.HELD_SERVER}, **own["server"]}
    s["flags"] = [*s["flags"], *s["extra_flags"]]
    cfg["server"] = s
    return cfg


# ------------------------------------------------------------------ INKLING-BASE: the model file
def base_model(cfg: dict) -> tuple[Path, dict]:
    """The file, its sha256 checked in full against the config and the manifest, and what its header
    says of the loop, the template and the tokens the reply is split on."""
    b, th = cfg["base"], cfg["thinking"]
    m = mf.load_tree(REPO / "manifests" / "models" / f"{b['model']}.json")
    require(m.tree_hash == b["tree"], f"INKLING-BASE: the model manifest's tree is {m.tree_hash}")
    entry = [f for f in m.files if f.path == b["file"]]
    require(len(entry) == 1 and entry[0].sha256 == b["gguf_sha256"], "INKLING-BASE: the manifest does not pin the GGUF")
    require(m.source.get("repo_id") == b["repo_id"] and m.source.get("revision") == b["revision"],
            "INKLING-BASE: the manifest names another repository or revision")
    path = Path(cb.env("WEAVER_TRAIN_MODEL_STORE")) / m.local_dir_name / b["file"]
    got = cb.sha256_file(path)
    require(got == b["gguf_sha256"], f"INKLING-BASE: {path.name} hashes to {got}")
    arch = cfg["loops"]["key"].split(".")[0]
    keys = {"loops": cfg["loops"]["key"], "start": f"{arch}.loop.start", "end": f"{arch}.loop.end",
            "varying": f"{arch}.loop.varying", "blocks": f"{arch}.block_count"}
    meta = dory.gguf_meta(path, (*keys.values(), "tokenizer.chat_template", "tokenizer.ggml.tokens",
                                 "tokenizer.ggml.eos_token_id", "tokenizer.ggml.add_bos_token"))
    loop = {k: meta[v] for k, v in keys.items()}
    require(loop["loops"] == cfg["loops"]["count"], f"INKLING-LOOPS: the file gives {loop['loops']} loops")
    require(cb.sha256_text(meta["tokenizer.chat_template"]) == b["template_sha256"], "INKLING-BASE: the file's template is another")
    vocab = meta["tokenizer.ggml.tokens"]
    names = {"message_model": "<|message_model|>", "content_text": "<|content_text|>",
             "content_thinking": "<|content_thinking|>", "end_message_id": "<|end_message|>",
             "end_sampling": "<|content_model_end_sampling|>"}
    wrong = [k for k, text in names.items() if vocab[th[k]] != text]
    require(not wrong, f"INKLING-THINK: the file's vocabulary gives other ids for {wrong}")
    require(meta["tokenizer.ggml.eos_token_id"] == th["end_sampling"] and not meta["tokenizer.ggml.add_bos_token"],
            "INKLING-THINK: the file's end token or its BOS rule is another")
    return path, {"model": b["model"], "file": b["file"], "gguf_sha256": got, "tree": m.tree_hash,
                  "repo_id": b["repo_id"], "revision": b["revision"], "template_sha256": b["template_sha256"],
                  "layers": loop}


# ------------------------------------------------------------------ INKLING-SERVER
class Server(dory.Server):
    """The Dory server class for this build. The loop count is the file's and no flag sets it, so it is
    reported from the file's header, read at this start."""

    def log_facts(self) -> dict:
        with open(self.log_path, "rb") as f:
            f.seek(getattr(self, "log_offset", 0))
            text = f.read().decode("utf-8", errors="replace")
        lines = text.splitlines()
        on_bus = [ln for ln in lines if "using device CUDA0" in ln]
        require(len(on_bus) == 1 and gs.norm_bus(self.bus) in on_bus[0].lower(),
                f"INKLING-SERVER: the server log does not show the model on the card at {self.bus}")
        require(not [ln for ln in lines if "loading lora adapter" in ln], "INKLING-SERVER: the server loaded an adapter")
        want = self.cfg["server"]["build_info"]
        build = self.post("/props", None)["build_info"] if self.port else None
        require(build == want, f"INKLING-SERVER: the server build is {build}")
        slots = [ln for ln in lines if "n_slots" in ln or "n_parallel" in ln]
        return {"device_line": on_bus[0].strip(), "build_info": build, "lora_line": None, "slot_lines": slots[:4],
                "loops": {"asked": self.cfg["loops"]["asked"], "loops": self.counts["loops"],
                          "read_from": "the model file's header", "file": self.counts}}


def server_factory(cfg: dict, base: Path, counts: dict):
    scfg = cb.server_config(cfg)
    s = cfg["server"]
    binary = Path(cb.env("WEAVER_TRAIN_INKLING_TOOLCHAIN")) / s["build_dir"] / "bin" / "llama-server"
    require(binary.is_file(), f"INKLING-SERVER: no llama-server at the configured build_dir {s['build_dir']}")
    got = cb.sha256_file(binary)
    require(got == s["binary_sha256"], f"INKLING-SERVER: the llama-server binary hashes to {got}")
    return lambda bus, log: Server(scfg, binary, base, bus, log, counts, False)


# ------------------------------------------------------------------ INKLING-THINK: the call and the split
def render(cfg: dict, user: str) -> str:
    """What the model's template renders for one user message and the run's thinking pick."""
    th = cfg["thinking"]
    level = th["level_on"] if cb.think_settings(cfg)["on"] else th["level_off"]
    return th["head"].format(level=level) + th["user_open"] + user + th["end_message"]


def split_reply(cfg: dict, tokens: list[int]) -> tuple[list[dict], str | None]:
    """(messages, fault). The reply is messages: <|message_model|>, a kind token, the body, and
    <|end_message|>. A whole reply then ends with the end-of-sampling token, which the server returns
    among the ids; a cut reply has none, and its last message may be cut. A fault is a reply that is
    not of that form."""
    th = cfg["thinking"]
    kinds = {th["content_text"]: "text", th["content_thinking"]: "thinking"}
    if tokens and tokens[-1] == th["end_sampling"]:
        tokens = tokens[:-1]
        if not tokens or tokens[-1] != th["end_message_id"]:
            return [], "ended_inside_a_message"
    if th["end_sampling"] in tokens:
        return [], "end_token_inside"
    out, i, n = [], 0, len(tokens)
    while i < n:
        if tokens[i] != th["message_model"]:
            return out, "not_a_message"
        if i + 1 == n:
            out.append({"kind": None, "tokens": [], "closed": False})  # cut after the header
            break
        if tokens[i + 1] not in kinds:
            return out, "other_kind"
        j = i + 2
        while j < n and tokens[j] != th["end_message_id"]:
            j += 1
        body = tokens[i + 2:j]
        if th["message_model"] in body or any(t in kinds for t in body):
            return out, "nested"
        out.append({"kind": kinds[tokens[i + 1]], "tokens": body, "closed": j < n})
        i = j + 1
    return out, None


def call(srv, cfg: dict, user: str) -> dict:
    """codebench's call for this model: one user message, rendered by the server's own template with
    the thinking pick, one greedy completion with the same request, the prompt cache off. The reply
    is split on token ids; the answer is the text messages and holds no reasoning."""
    d, ts, th = cfg["decode"], cb.think_settings(cfg), cfg["thinking"]
    effort = th["on"] if ts["on"] else th["off"]
    prompt = srv.post("/apply-template", {"messages": [{"role": "user", "content": user}],
                                          "chat_template_kwargs": {"reasoning_effort": effort}})["prompt"]
    require(prompt == render(cfg, user), f"INKLING-THINK: the server's render is not the template's for effort {effort}")
    n_prompt = len(srv.post("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"])
    rec = {"n_prompt": n_prompt, "budget": ts["budget"], "prompt_sha256": cb.sha256_text(prompt), "reasoning_effort": effort}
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
    tokens = r.get("tokens") if isinstance(r.get("tokens"), list) else None
    rec.update({"prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"),
                "prompt_ms": tm.get("prompt_ms"), "predicted_ms": tm.get("predicted_ms"),
                "wall_seconds": round(time.time() - t0, 3), "stop_type": r.get("stop_type"),
                "truncated": r.get("truncated"), "reply_parse_fault": bool(r.get("reply_parse_fault"))})
    require(tm.get("prompt_n") == n_prompt,
            f"CB-CALL: the server reused {n_prompt - (tm.get('prompt_n') or 0)} cached tokens")
    require(tokens is not None, "INKLING-THINK: the server returned no token ids")
    messages, fault = split_reply(cfg, tokens)
    text = lambda ids: srv.post("/detokenize", {"tokens": ids})["content"] if ids else ""  # noqa: E731
    parts = [text(m["tokens"]) for m in messages if m["kind"] == "text"]
    thinking = [text(m["tokens"]) for m in messages if m["kind"] == "thinking"]
    answer = "\n".join(parts)
    rec.update({"content": content, "answer": "" if fault else answer, "thinking_chars": sum(map(len, thinking)),
                "tokens": tokens, "messages": [{"kind": m["kind"], "n": len(m["tokens"]), "closed": m["closed"]} for m in messages]})
    if fault:
        return {**rec, "failed": True, "reason": f"form_{fault}"}
    if ts["on"] and not parts:  # the cap came before any answer message: as s121's unclosed thinking
        return {**rec, "failed": True, "reason": "think_unclosed"}
    if r.get("stop_type") != "eos":
        return {**rec, "failed": True, "reason": f"stop_{r.get('stop_type')}"}
    if not answer.strip():
        return {**rec, "failed": True, "reason": "empty"}
    return {**rec, "failed": False, "reason": None}


# A run holds one cap. This program generates at the benchmark's own cap. inkling_cap.py names the large cap
# here for its own call, and only for that call.
CAP: str | None = None


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["generate", "report", "summary"])
    ap.add_argument("run", nargs="+")
    ap.add_argument("--bench", default="humanevalplus")
    ap.add_argument("--pass", dest="pass_no", type=int, default=1)
    ap.add_argument("--thinking", choices=["off", "on"])
    ap.add_argument("--bus", help="generate: the one card, by PCI bus")
    ap.add_argument("--validated-by", help="generate, a new run: a run of this benchmark whose validation it adopts")
    ap.add_argument("--sample", type=int, help="generate: only N problems, spread evenly (a trial; not scored)")
    ap.add_argument("--stop-at", help="generate: start no problem at or after this UTC time")
    a = ap.parse_args(argv)
    try:
        cfg = load_config()
        dory.OWN_FILES = (*dict.fromkeys((*dory.OWN_FILES, *OWN_FILES)),)  # a pass records this program's files too
        if a.step == "summary":
            for name in a.run:
                print(json.dumps(dory.summary(cb.run_dir(name))))
            return 0
        require(len(a.run) == 1, "INKLING: one run")
        out = cb.run_dir(a.run[0])
        require(out.name.startswith("inkling-"), "INKLING: a run's name starts inkling-")
        # A run holds one effort. inkling_low.py writes the effort into the run's record; the resume
        # check of a pass compares the decode and server tables, and the effort is in neither.
        record = json.loads((out / "RUN.json").read_text(encoding="utf-8")) if (out / "RUN.json").exists() else None
        recorded = record.get("effort") if record else None
        require(recorded in (None, cfg["thinking"]["on"]),
                f"INKLING-EFFORT: {out.name} is a run at effort {recorded}; this command asks {cfg['thinking']['on']}")
        if a.step == "report":
            run = json.loads((out / "RUN.json").read_text(encoding="utf-8"))
            require(run.get("engine") == cfg["engine"], f"INKLING-ENGINE: {out.name} is a run of {run.get('engine')}")
            rep = cb.report(cfg, out)
            rep.update(loops=run.get("loops"), thinking=run.get("thinking"), validate_from=run.get("validate_from"))
            (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
            print(json.dumps(rep["passes"], indent=1))
            print(json.dumps(rep.get("determinism"), indent=1))
            return 0
        require(a.thinking and a.bus, "INKLING: generate needs --thinking off|on and --bus")
        # The cap is in the run's record and in no table that a pass's resume check compares, as the effort is.
        # A pass at another cap would be read by the report as replies that changed. Nothing is written before this.
        named = {None: "the benchmark's own", "large": "the large"}
        require(record is None or record.get("cap") == CAP,
                f"INKLING-CAP: {out.name} is a run at {named.get((record or {}).get('cap'), 'another')} cap; this command "
                f"generates at {named[CAP]} cap, and a run holds one cap")
        tasks, snap = cb.load_tasks(cfg, a.bench)
        spec = cb.bench_spec(cfg, a.bench)
        run = dory.start_run(out, a.bench, snap, cb.interpreter(spec))
        if not run.get("validate"):
            require(a.validated_by, "INKLING-VALIDATE: a new run needs --validated-by RUN0")
            run = dory.adopt_validation(out, run, cb.run_dir(a.validated_by), spec)
        require((run.get("validate") or {}).get("ok") and run["validate"]["excluded"] == spec.get("exclude", {}),
                "INKLING-VALIDATE: every canonical solution but the excluded must pass")
        require(run.get("sandbox"), "INKLING-VALIDATE: the run has no sandbox check")
        require(run.get("thinking") in (None, a.thinking),
                f"CB-THINK: the run is thinking {run.get('thinking')}; every pass keeps its pick")
        require(run.get("engine") in (None, cfg["engine"]), f"INKLING-ENGINE: the run is {run.get('engine')}'s")
        cfg = cb.with_bench_budget(cb.with_thinking(cfg, a.thinking == "on"), spec)
        base, facts = base_model(cfg)
        dory.update_run(out, thinking=a.thinking, engine=cfg["engine"], base=facts,
                        loops=run.get("loops") or {"asked": cfg["loops"]["asked"]})
        todo, subset = dory.trial(cb.split_excluded(spec, tasks)[0], a.sample)
        identity, power = cb.card_identity([a.bus])[a.bus], dory.card_power(a.bus)
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        meta = dory.generate(cfg, a.bench, out / f"pass-{a.pass_no}", server_factory(cfg, base, facts["layers"]),
                             a.bus, facts, todo, snap, identity, subset, False, stop,
                             out.parent / dory.STOP_FILE, dory.utc(a.stop_at) if a.stop_at else None,
                             lambda f, seg: dory.on_server_start(out, a.pass_no, f, seg), power, call)
        if meta.get("stopped"):
            print(json.dumps({"stopped": meta["stopped"], "done": meta["done"], "tasks": meta["tasks"]}))
            return dory.STOPPED
        print(json.dumps({k: meta[k] for k in ("seconds", "replies_sha256", "loops")}))
    except (cb.BenchError, gs.ServerError, sb.SandboxError, mf.ManifestError, OSError) as e:  # OSError: the server went away
        print(f"[inkling] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
