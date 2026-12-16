"""The compose-in-STE test (docs/compose-brief.md, s112).

    compose.py build      --handover FILE --out DIR                       # CS-ROWS, CS-TURN, CS-PROMPT (CPU)
    compose.py translate  --handover FILE --out DIR --bus BUS --part K/N  # CS-TRANSLATE, CS-SUBSET (epoch 4)
    compose.py turns      --out DIR                                       # the arms' inputs (CPU)
    compose.py run        --handover FILE --out DIR --arm ARM --bus BUS   # CS-ARMS, both conditions
    compose.py grade      --handover FILE --out DIR --phase (points|verdicts) --bus BUS --part K/N  # CS-GRADE
    compose.py score      --out DIR --json FILE --md FILE --html FILE --handcheck FILE --key FILE

Run it with the system python3 -I, as the grader. It imports the grader's server and checks
unchanged, the s105 lookup and helpers, and nothing outside the standard library. The handover
is a local file: the grader's files (base GGUF, to_ste prompt, adapter rows and files) and the
s112 inputs (kit-500, the heldout kit, the training batch sources). Every output stays outside
the repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import html
import json
import os
import random
import re
import statistics
import sys
import time
import tomllib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "scripts" / "collapse", REPO / "scripts" / "grader", REPO / "scripts", REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import collapse as cl  # noqa: E402
import lookup as lk  # noqa: E402

SEED = 112
BOOT = 10000
N_NARRATIONS = 50
SUBSET = {"final": 10, "narration": 10}
TURN_CAP = 36000          # characters of earlier messages kept (CS-TURN)
TOOL_CUT = 2000           # characters of one tool output kept
REPLY_BUDGET = 1536       # the answer's token budget (CS-MEASURE)
POINTS_BUDGET = 512
VERDICTS_BUDGET = 128
MAX_POINTS = 5
SHUFFLED_UNDER = 0.20     # CS-GRADE controls, fixed in the brief before the run
REFERENCE_OVER = 0.80
ARMS = ["base", "granite-s81-a-epoch-4"]
TRANSLATOR = "granite-s81-a-epoch-4"
CONDITIONS = ["context-english", "context-ste"]
VERDICTS = ("stated", "not stated", "contradicted")

# CS-PROMPT: our own head; the rule sections come from the pinned folded to_ste prompt.
HEAD = """You are a software engineering agent. You write every message in ASD-STE100 Simplified \
Technical English (STE), and you obey the rules below.

# Input and output

The user message holds the record of your work on a task, between the lines <<<TURN and TURN>>>: \
the task, then your latest messages and the output of your tools. The line after TURN>>> says \
which message to write.

Write only that message, in STE. Do not write the markers, a preface, or a note about the rules. \
Do not call a tool and do not write code. To refer to code, a command, a file path or program \
output, use its placeholder from the record, such as [[C3]]. The rules below were written for a \
rewrite. Apply them to the message that you write."""

RULES_FROM = "# Placeholders and technical names"
RULES_TO = "# Worked examples"

KIND_LINE = {
    "final": "Write your final message to the user. The work is complete.",
    "narration": "Write the text of your next message: the note that you write before your next action. "
                 "Do not write the action.",
}

# CS-GRADE: the grade prompts (our own text).
POINTS_SYSTEM = """You read one message that a software engineering agent wrote during its work. \
List the key points of the message: the facts, findings, changes, results and next steps that a \
reader must get from it.

Write at most 5 points, one on each line, and start each line with "- ". Write each point as one \
short sentence in plain English. Do not add a point that the message does not state. Write nothing \
else."""

VERDICTS_SYSTEM = """You compare one message with a numbered list of key points. For each point, \
decide if the message states it:
- stated: the message says it, in any words;
- not stated: the message does not say it;
- contradicted: the message says something that conflicts with it.

Write one line for each point, in the same order, in the form "1. stated". Use only the words \
stated, not stated, or contradicted. Write nothing else."""


class ComposeError(RuntimeError):
    pass


def require(cond, message: str) -> None:
    if not cond:
        raise ComposeError(message)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in open(path, encoding="utf-8") if ln.strip()]


def write_jsonl(path: Path, rows) -> None:
    with open(path, "x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def part_of(spec: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)/(\d+)", spec)
    require(m and 0 <= int(m.group(1)) < int(m.group(2)), f"bad --part {spec}: use K/N with 0 <= K < N")
    return int(m.group(1)), int(m.group(2))


# ------------------------------------------------------------------ CS-PROMPT
def compose_prompt(folded: str) -> str:
    require(folded.count(RULES_FROM) == 1 and folded.count(RULES_TO) == 1,
            "CS-PROMPT: the folded prompt's sections are not where the brief says")
    i, j = folded.index(RULES_FROM), folded.index(RULES_TO)
    require(i < j, "CS-PROMPT: the folded prompt's sections are out of order")
    return HEAD + "\n\n" + folded[i:j].rstrip() + "\n"


# ------------------------------------------------------------------ CS-ROWS
def select_rows(kit500: list[dict], heldout: list[dict]) -> list[dict]:
    finals = sorted((r for r in kit500 if r["kind"] == "final"), key=lambda r: r["id"])
    narr = sorted((r for r in heldout if r["kind"] == "narration"), key=lambda r: r["id"])
    require(len(finals) == 50, f"CS-ROWS: kit-500 has {len(finals)} finals, not 50")
    require(len(narr) >= N_NARRATIONS, "CS-ROWS: too few heldout narrations")
    picked = sorted(random.Random(SEED).sample(narr, N_NARRATIONS), key=lambda r: r["id"])
    rows = [{"row_id": r["id"], "kind": r["kind"], "source": "kit-500", "uuid": r["uuid"], "loc": loc_of(r),
             "reference": r["raw"]} for r in finals]
    rows += [{"row_id": r["id"], "kind": r["kind"], "source": "heldout", "uuid": r["uuid"], "loc": loc_of(r),
              "reference": r["raw"]} for r in picked]
    require(len({r["uuid"] for r in rows}) == len(rows), "CS-ROWS: two rows share a trajectory")
    sub = subset_ids(rows)
    for r in rows:
        r["subset"] = r["row_id"] in sub
    return rows


def loc_of(r: dict) -> dict:
    loc = r["loc"]
    if isinstance(loc, str):
        import ast
        loc = ast.literal_eval(loc)
    return loc


def subset_ids(rows: list[dict]) -> set[str]:
    rng = random.Random(SEED)
    out = set()
    for kind, n in SUBSET.items():
        ids = sorted(r["row_id"] for r in rows if r["kind"] == kind)
        out |= set(rng.sample(ids, n))
    return out


def training_check(rows: list[dict], sources: list[Path]) -> dict:
    """CS-ROWS: no row's trajectory is in the training batches (by trajectory uuid)."""
    seen = set()
    files = []
    for p in sources:
        us = {r.get("uuid") for r in read_jsonl(p)} - {None}
        files.append({"file": Path(p).name, "sha256": cl.sha256_file(p), "trajectories": len(us)})
        seen |= us
    hits = sorted(r["row_id"] for r in rows if r["uuid"] in seen)
    return {"files": files, "trajectories": len(seen), "rows_in_training": hits, "pass": not hits}


# ------------------------------------------------------------------ CS-TURN
def parse_calls(m: dict) -> list[dict]:
    calls = m.get("tool_calls") or []
    if isinstance(calls, str):
        import ast
        calls = ast.literal_eval(calls)
    return calls


def parts_of(i: int, m: dict) -> list[dict]:
    """One message as parts: prose the agent wrote (translatable), calls and outputs (kept)."""
    out = []
    if m["role"] == "assistant":
        if (m.get("content") or "").strip():
            out.append({"key": f"m{i}/content", "type": "prose", "text": m["content"].strip()})
        for k, tc in enumerate(parse_calls(m)):
            name = tc["function"]["name"]
            args = tc["function"]["arguments"]
            try:
                a = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                a = {"raw": args}
            if name == "think" and (a.get("thought") or "").strip():
                out.append({"key": f"m{i}/think{k}", "type": "prose", "label": "[think]",
                            "text": a["thought"].strip()})
            else:
                out.append({"key": f"m{i}/call{k}", "type": "call", "text": f"[call {name}] {json.dumps(a)}"})
    elif m["role"] == "tool":
        text = (m.get("content") or "").strip()
        cut = len(text) > TOOL_CUT
        out.append({"key": f"m{i}/output", "type": "output", "cut": cut,
                    "text": text[:TOOL_CUT] + ("\n(output cut)" if cut else "")})
    else:
        out.append({"key": f"m{i}/{m['role']}", "type": "other", "text": (m.get("content") or "").strip()})
    return out


def render_message(role: str, parts: list[dict], tr: dict | None = None) -> str:
    lines = ["## Agent" if role == "assistant" else "## Tool output" if role == "tool" else f"## {role}"]
    for p in parts:
        text = (tr or {}).get(p["key"], p["text"]) if p["type"] == "prose" else p["text"]
        lines.append((p.get("label", "") + " " + text).strip() if p.get("label") else text)
    return "\n\n".join(lines)


def window(messages: list[dict], upto: int, cap: int = TURN_CAP) -> dict:
    """The task and the latest earlier messages before index UPTO, newest first, to the cap."""
    require(messages[0]["role"] == "system" and messages[1]["role"] == "user", "CS-TURN: unexpected message order")
    require(2 <= upto <= len(messages), f"CS-TURN: message index {upto} is out of range")
    kept, used = [], 0
    for i in range(upto - 1, 1, -1):
        parts = parts_of(i, messages[i])
        size = len(render_message(messages[i]["role"], parts))
        if used + size > cap:
            break
        kept.append({"i": i, "role": messages[i]["role"], "parts": parts})
        used += size
    kept.reverse()
    return {"task": messages[1]["content"], "kept": kept, "dropped": (upto - 2) - len(kept), "chars": used,
            "outputs_cut": sum(p.get("cut", False) for k in kept for p in k["parts"])}


def turn_text(w: dict, task: str, tr: dict | None = None) -> str:
    body = [f"# Task\n\n{task.strip()}", "# Work so far"]
    if w["dropped"]:
        body.append(f"({w['dropped']} earlier messages are not shown.)")
    body += [render_message(k["role"], k["parts"], tr) for k in w["kept"]]
    return "\n\n".join(body)


def user_message(masked_turn: str, kind: str) -> str:
    return "<<<TURN\n" + masked_turn + "\nTURN>>>\n" + KIND_LINE[kind]


def mask(text: str) -> tuple[str, list[str]]:
    import ste_convert
    return ste_convert.mask(text)


def unmask(text: str, codes: list[str]) -> str:
    import ste_convert
    return ste_convert.unmask(text, codes)


# ------------------------------------------------------------------ the dataset
def dataset_path() -> tuple[Path, str]:
    spec = tomllib.loads((REPO / "config" / "datasets.toml").read_text())["datasets"]["nemotron-swe-v1"]
    m = json.loads((REPO / "manifests" / "datasets" / "nemotron-swe-v1.json").read_text())
    f = [x for x in m["files"] if x["path"].endswith(".jsonl")]
    require(len(f) == 1, "the dataset manifest names more than one data file")
    return Path(os.environ["WEAVER_TRAIN_DATA_STORE"]) / spec["local_dir"] / f[0]["path"], f[0]["sha256"]


def same_loc(a: dict, b: dict) -> bool:
    return all(a.get(k) == b.get(k) for k in ("msg", "field", "call"))


def matches(traj: dict, row: dict) -> bool:
    """The trajectory holds the row's text at the row's place (ste_convert.segments, the kit's rule)."""
    import ste_convert
    return any(same_loc(loc, row["loc"]) and ste_convert.split_ws(text)[1] == row["reference"]
               for loc, text in ste_convert.segments(traj))


def trajectories(path: Path, rows: list[dict]) -> tuple[dict[str, dict], dict]:
    """Each row's trajectory. A uuid can repeat in the dataset, so the row's text picks the line."""
    want = {}
    for r in rows:
        want.setdefault(r["uuid"], []).append(r)
    out, lines = {}, {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if not any(u in line[:200] for u in want) and '"uuid"' in line[:200]:
                continue
            t = json.loads(line)
            for r in want.get(t.get("uuid"), []):
                if matches(t, r):
                    lines.setdefault(r["row_id"], []).append(n)
                    out.setdefault(r["row_id"], t)
    missing = sorted(r["row_id"] for r in rows if r["row_id"] not in out)
    require(not missing, f"CS-ROWS: no dataset line holds the text of {missing}")
    return out, {"lines": {k: v for k, v in sorted(lines.items())},
                 "rows_with_more_than_one_line": sorted(k for k, v in lines.items() if len(v) > 1)}


# ------------------------------------------------------------------ build (CPU)
def build(h: dict, out: Path) -> dict:
    import grader
    cfg = grader.load_config()
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / "rows.jsonl").exists(), f"build: {out} has rows")
    f = h["files"]
    folded = Path(f["to_ste"]).read_text(encoding="utf-8")
    require(grader.sha256_text(folded) == cfg["prompts"]["to_ste"], "CS-PROMPT: the to_ste prompt differs from the pin")
    kit500_path = Path(h["s112"]["kit_500"])
    require(cl.sha256_file(kit500_path) == cfg["samples"]["kit_500"], "CS-ROWS: kit-500 differs from its pin")
    heldout = json.loads(Path(h["s112"]["heldout_kit"]).read_text(encoding="utf-8"))["rows"]
    rows = select_rows(read_jsonl(kit500_path), heldout)
    check = training_check(rows, [Path(p) for p in h["s112"]["training_sources"]])
    require(check["pass"], f"CS-ROWS: rows in the training batches: {check['rows_in_training']}")
    dpath, dsha = dataset_path()
    require(cl.sha256_file(dpath) == dsha, "the dataset file differs from its manifest")
    traj, found = trajectories(dpath, rows)
    items = []
    for r in rows:
        r["dataset_line"] = found["lines"][r["row_id"]][0]
        msgs = traj[r["row_id"]]["messages"]
        upto = r["loc"]["msg"]
        w = window(msgs, upto)
        r["window"] = w
        items.append({"item": f"{r['row_id']}/task", "row_id": r["row_id"], "key": "task", "text": w["task"]})
        if r["subset"]:
            for k in w["kept"]:
                for p in k["parts"]:
                    if p["type"] == "prose":
                        items.append({"item": f"{r['row_id']}/{p['key']}", "row_id": r["row_id"], "key": p["key"],
                                      "text": p["text"]})
    system = compose_prompt(folded)
    (out / "compose-system.txt").write_text(system, encoding="utf-8")
    write_jsonl(out / "rows.jsonl", rows)
    write_jsonl(out / "items.jsonl", items)
    rec = {"at": cl.now(), "code": grader.code_identity(cfg), "rows": len(rows), "finals": sum(r["kind"] == "final" for r in rows),
           "narrations": sum(r["kind"] == "narration" for r in rows), "subset": sorted(subset_ids(rows)),
           "items": len(items), "subset_items": len(items) - len(rows), "training_check": check,
           "dataset": {"file": dpath.name, "sha256": dsha,
                       "rows_with_more_than_one_line": found["rows_with_more_than_one_line"]},
           "kit_500": cfg["samples"]["kit_500"], "heldout_kit": cl.sha256_file(Path(h["s112"]["heldout_kit"])),
           "to_ste": cfg["prompts"]["to_ste"], "compose_system": grader.sha256_text(system),
           "points_system": grader.sha256_text(POINTS_SYSTEM), "verdicts_system": grader.sha256_text(VERDICTS_SYSTEM),
           "turns": {"dropped_median": statistics.median(r["window"]["dropped"] for r in rows),
                     "chars_median": statistics.median(r["window"]["chars"] for r in rows),
                     "outputs_cut": sum(r["window"]["outputs_cut"] for r in rows)}}
    (out / "build.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


# ------------------------------------------------------------------ server jobs
def job_meta(cfg: dict, v: dict, bus: str, what: str) -> dict:
    import grader
    s = cfg["server"]
    return {"job": what, "engine": cfg["engine"], "build_caveat": cfg["build_caveat"], "bus": bus,
            "server_version": s["version"], "flags": s["flags"] + s["cache_off_flags"], "cache": False,
            "context": s["context"], "seed": s["seed"], "decode": cfg["decode"], "verified": v["verified"],
            "code": grader.code_identity(cfg),
            "compose_files": {p: cl.sha256_file(REPO / p) for p in
                              ("scripts/compose/compose.py", "scripts/collapse/lookup.py",
                               "scripts/collapse/collapse.py", "scripts/ste_convert.py")},
            "started_at": cl.now()}


def serve(h: dict, arm: str, bus: str, out: Path, name: str, work) -> dict:
    """One server on one card, one job; WORK(srv, cfg, v) does the calls."""
    import grader
    import grader_server as gs
    cfg = grader.load_config()
    v = cl.verify_arm(cfg, h, arm)
    meta_path, log = out / f"{name}.meta.json", out / f"{name}.server.log"
    require(not meta_path.exists(), f"{name} has a record in {out}")
    meta = job_meta(cfg, v, bus, name)
    t0 = time.time()
    with gs.Server(cfg, grader.server_binary(cfg), v["base"], v["lora"], bus, log, False) as srv:
        meta["server"] = srv.start_facts
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        n = work(srv, cfg, v)
    meta.update({"ended_at": cl.now(), "calls": n, "seconds": round(time.time() - t0, 1)})
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return {"job": name, "calls": n, "seconds": meta["seconds"]}


def checker():
    import grader
    import ste_check
    cfg = grader.load_config()
    return (ste_check.Lexicon.load(), grader.checker_bundle(cfg)["examples"],
            (cfg["checks"]["limit_instruction"], cfg["checks"]["limit_description"]))


def translate(h: dict, out: Path, bus: str, part: str) -> dict:
    """CS-TRANSLATE and CS-SUBSET: epoch 4 through the grader's forward call."""
    import grader
    import grader_checks as gc
    k, n = part_of(part)
    items = [it for i, it in enumerate(read_jsonl(out / "items.jsonl")) if i % n == k]
    lex, examples, limits = checker()
    name = f"translate-{k}of{n}"

    def work(srv, cfg, v):
        c = 0
        with open(out / f"{name}.jsonl", "x", encoding="utf-8") as f:
            for it in items:
                masked, codes = mask(it["text"])
                res = srv.call(v["prompt"], "<<<TEXT\n" + masked + "\nTEXT>>>", grader.budget(cfg, masked))
                text = res.pop("text", "")
                checks = None if res["failed"] else gc.run_checks("b", text, masked, masked, lex, examples, limits)
                f.write(json.dumps({"item": it["item"], "row_id": it["row_id"], "key": it["key"],
                                    "ste": unmask(text, codes) if not res["failed"] else None,
                                    "call": res, "checks": checks}) + "\n")
                f.flush()
                c += 1
        return c
    return serve(h, TRANSLATOR, bus, out, name, work)


# ------------------------------------------------------------------ turns (CPU)
def keep_english(t: dict) -> str | None:
    """CS-TRANSLATE, CS-SUBSET: why a translated item keeps its English, or None when its
    STE text is used."""
    if not t["ste"]:
        return "call failed"
    if not t["checks"]["placeholders"]["ok"]:
        return "placeholder check failed"
    return None


def turns(out: Path) -> dict:
    rows = read_jsonl(out / "rows.jsonl")
    tr = {}
    for p in sorted(out.glob("translate-*.jsonl")):
        for r in read_jsonl(p):
            require(r["item"] not in tr, f"turns: item {r['item']} translated twice")
            tr[r["item"]] = r
    want = {it["item"] for it in read_jsonl(out / "items.jsonl")}
    require(set(tr) == want, f"turns: {len(want - set(tr))} items have no translation record")
    recs, kept_english = [], []
    for r in rows:
        t = tr[f"{r['row_id']}/task"]
        why = keep_english(t)
        task = r["window"]["task"] if why else t["ste"]
        if why:
            kept_english.append({"item": t["item"], "reason": why})
        conds = ["context-english"] + (["context-ste"] if r["subset"] else [])
        for cond in conds:
            sub = None
            if cond == "context-ste":
                sub = {}
                for kk in r["window"]["kept"]:
                    for p in kk["parts"]:
                        if p["type"] == "prose":
                            x = tr[f"{r['row_id']}/{p['key']}"]
                            why = keep_english(x)
                            if why:
                                kept_english.append({"item": x["item"], "reason": why})
                            else:
                                sub[p["key"]] = x["ste"]
            masked, codes = mask(turn_text(r["window"], task, sub))
            recs.append({"row_id": r["row_id"], "kind": r["kind"], "cond": cond, "masked": masked, "codes": codes,
                         "user": user_message(masked, r["kind"])})
    write_jsonl(out / "turns.jsonl", recs)
    rec = {"at": cl.now(), "turns": len(recs), "kept_english": kept_english,
           "turns_sha256": cl.sha256_file(out / "turns.jsonl")}
    (out / "turns.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


# ------------------------------------------------------------------ run (an arm)
def run(h: dict, out: Path, arm: str, bus: str) -> dict:
    import grader
    import grader_checks as gc
    require(arm in ARMS, f"CS-ARMS: {arm} is not an arm")
    system = (out / "compose-system.txt").read_text(encoding="utf-8")
    b = json.loads((out / "build.json").read_text())
    require(grader.sha256_text(system) == b["compose_system"], "CS-PROMPT: the compose prompt changed after build")
    t = json.loads((out / "turns.json").read_text())
    require(cl.sha256_file(out / "turns.jsonl") == t["turns_sha256"], "the turns changed after they were made")
    recs = read_jsonl(out / "turns.jsonl")
    lex, examples, limits = checker()
    (out / "arms").mkdir(exist_ok=True)

    def work(srv, cfg, v):
        c = 0
        with open(out / "arms" / f"{arm}.jsonl", "x", encoding="utf-8") as f:
            for cond in CONDITIONS:
                for x in (x for x in recs if x["cond"] == cond):
                    res = srv.call(system, x["user"], REPLY_BUDGET)
                    text = res.pop("text", "")
                    checks = None if res["failed"] else {
                        "ste": gc.ste(text, x["masked"], lex, examples, limits),
                        "no_wrapper": gc.no_wrapper(text), "not_empty": gc.not_empty(text, x["masked"])}
                    f.write(json.dumps({"row_id": x["row_id"], "kind": x["kind"], "cond": cond, "reply": text,
                                        "answer": unmask(text, x["codes"]), "call": res, "checks": checks}) + "\n")
                    f.flush()
                    c += 1
        return c
    return serve(h, arm, bus, out / "arms", arm, work)


# ------------------------------------------------------------------ grade (the base)
def parse_points(text: str) -> list[str]:
    pts = [m.group(1).strip() for m in re.finditer(r"(?m)^\s*[-*]\s+(.+?)\s*$", text)]
    return [p for p in pts if p][:MAX_POINTS]


def parse_verdicts(text: str, n: int) -> list[str] | None:
    got = {}
    for m in re.finditer(r"(?mi)^\s*(\d+)[.)]\s*(not stated|stated|contradicted)\b", text):
        i = int(m.group(1))
        if i in got:
            return None
        got[i] = m.group(2).lower()
    if sorted(got) != list(range(1, n + 1)):
        return None
    return [got[i] for i in range(1, n + 1)]


def derangement(ids: list[str], seed: int = SEED) -> dict[str, str]:
    """Each id to another id of the list: a random order, each mapped to the next (a cycle)."""
    require(len(ids) >= 2, "a derangement needs two ids")
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    return {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}


def verdict_message(points: list[str], text: str) -> str:
    return ("KEY POINTS:\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(points, 1)) +
            "\n\n<<<MESSAGE\n" + text + "\nMESSAGE>>>")


def grade_jobs(out: Path) -> list[dict]:
    """Every verdict call: each answer, the shuffled control per arm, the reference control."""
    rows = {r["row_id"]: r for r in read_jsonl(out / "rows.jsonl")}
    jobs = []
    for arm in ARMS:
        for a in read_jsonl(out / "arms" / f"{arm}.jsonl"):
            jobs.append({"job": f"{arm}/{a['cond']}/{a['row_id']}", "type": "answer", "arm": arm, "cond": a["cond"],
                         "row_id": a["row_id"], "points_of": a["row_id"], "text": a["answer"],
                         "failed": a["call"]["failed"]})
    for kind in ("final", "narration"):
        d = derangement([i for i, r in rows.items() if r["kind"] == kind])
        for arm in ARMS:
            ans = {a["row_id"]: a for a in read_jsonl(out / "arms" / f"{arm}.jsonl") if a["cond"] == "context-english"}
            for rid, other in d.items():
                a = ans[rid]
                jobs.append({"job": f"{arm}/shuffled/{rid}", "type": "shuffled", "arm": arm, "cond": "context-english",
                             "row_id": rid, "points_of": other, "text": a["answer"], "failed": a["call"]["failed"]})
    for rid, r in rows.items():
        jobs.append({"job": f"reference/{rid}", "type": "reference", "arm": None, "cond": None, "row_id": rid,
                     "points_of": rid, "text": r["reference"], "failed": False})
    return jobs


def grade(h: dict, out: Path, phase: str, bus: str, part: str) -> dict:
    k, n = part_of(part)
    g = out / "grade"
    g.mkdir(exist_ok=True)
    name = f"{phase}-{k}of{n}"
    if phase == "points":
        todo = [r for i, r in enumerate(read_jsonl(out / "rows.jsonl")) if i % n == k]

        def work(srv, cfg, v):
            c = 0
            with open(g / f"{name}.jsonl", "x", encoding="utf-8") as f:
                for r in todo:
                    res = srv.call(POINTS_SYSTEM, "<<<MESSAGE\n" + r["reference"] + "\nMESSAGE>>>", POINTS_BUDGET)
                    text = res.pop("text", "")
                    pts = [] if res["failed"] else parse_points(text)
                    f.write(json.dumps({"row_id": r["row_id"], "raw": text, "points": pts, "call": res,
                                        "fault": not pts}) + "\n")
                    f.flush()
                    c += 1
            return c
        return serve(h, "base", bus, g, name, work)
    require(phase == "verdicts", f"unknown phase {phase}")
    points = {}
    for p in sorted(g.glob("points-*.jsonl")):
        for r in read_jsonl(p):
            points[r["row_id"]] = r["points"]
    require(len(points) == len(read_jsonl(out / "rows.jsonl")), "grade: the key points are not complete")
    todo = [j for i, j in enumerate(grade_jobs(out)) if i % n == k]

    def work(srv, cfg, v):
        c = 0
        with open(g / f"{name}.jsonl", "x", encoding="utf-8") as f:
            for j in todo:
                pts = points[j["points_of"]]
                rec = {kk: j[kk] for kk in ("job", "type", "arm", "cond", "row_id", "points_of")}
                if not pts or j["failed"] or not j["text"].strip():
                    rec.update({"verdicts": None, "fault": "no points" if not pts else "no answer", "call": None})
                else:
                    res = srv.call(VERDICTS_SYSTEM, verdict_message(pts, j["text"]), VERDICTS_BUDGET)
                    text = res.pop("text", "")
                    vs = None if res["failed"] else parse_verdicts(text, len(pts))
                    rec.update({"raw": text, "verdicts": vs, "fault": None if vs else "parse", "call": res})
                f.write(json.dumps(rec) + "\n")
                f.flush()
                c += 1
        return c
    return serve(h, "base", bus, g, name, work)


# ------------------------------------------------------------------ score (CPU)
SENT = re.compile(r"[^.!?:\n]+[.!?:]?")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT.findall(text) if re.search(r"[A-Za-z]", s)]


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'-]*|\[\[C\d+\]\]|\d+(?:\.\d+)*", text)


def stated_share(vs: list[str] | None) -> float:
    return 0.0 if not vs else sum(v == "stated" for v in vs) / len(vs)


def mean_ci(xs: list[float]) -> dict:
    return {"n": len(xs), "mean": statistics.mean(xs) if xs else None,
            "ci": cl.bootstrap(xs, seed=SEED, b=BOOT) if len(xs) > 1 else None}


def share_ci(k: int, n: int) -> dict:
    return {"k": k, "n": n, "share": k / n if n else None, "ci": cl.wilson(k, n)}


def spread(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)} if xs else {}


def score(out: Path) -> dict:
    rows = {r["row_id"]: r for r in read_jsonl(out / "rows.jsonl")}
    vocab = lk.load(technical=False)
    grades = {}
    for p in sorted((out / "grade").glob("verdicts-*.jsonl")):
        for r in read_jsonl(p):
            grades[r["job"]] = r
    require(len(grades) == len(grade_jobs(out)), "score: the verdicts are not complete")
    res = {"at": cl.now(), "build": json.loads((out / "build.json").read_text()),
           "turns": json.loads((out / "turns.json").read_text()), "arms": {}, "controls": {}}
    per = {}
    for arm in ARMS:
        ans = read_jsonl(out / "arms" / f"{arm}.jsonl")
        meta = json.loads((out / "arms" / f"{arm}.meta.json").read_text())
        res["arms"][arm] = {"meta": {k: meta.get(k) for k in ("verified", "started_at", "ended_at", "seconds", "bus",
                                                              "engine", "server_version", "flags", "cache", "server")}
                            | {"commit": meta["code"]["commit"]}, "conds": {}}
        for cond in CONDITIONS:
            for kind in ("all", "final", "narration"):
                xs = [a for a in ans if a["cond"] == cond and (kind == "all" or a["kind"] == kind)]
                res["arms"][arm]["conds"][f"{cond}/{kind}"] = score_set(xs, grades, arm, vocab)
            per[(arm, cond)] = {a["row_id"]: a for a in ans if a["cond"] == cond}
    for arm in ARMS:
        sh = [stated_share(grades[f"{arm}/shuffled/{rid}"]["verdicts"]) for rid in rows]
        res["controls"][f"shuffled/{arm}"] = mean_ci(sh) | {"bar": f"under {SHUFFLED_UNDER}"}
    ref = [stated_share(grades[f"reference/{rid}"]["verdicts"]) for rid in rows]
    res["controls"]["reference"] = mean_ci(ref) | {"bar": f"over {REFERENCE_OVER}"}
    res["grade_usable"] = (all(res["controls"][f"shuffled/{a}"]["mean"] < SHUFFLED_UNDER for a in ARMS)
                           and res["controls"]["reference"]["mean"] > REFERENCE_OVER)
    res["paired"] = {}
    for cond in CONDITIONS:
        for kind in ("all", "final", "narration"):
            ids = sorted(rid for rid in per[("base", cond)] if kind == "all" or rows[rid]["kind"] == kind)
            if not ids:
                continue
            kp = [[stated_share(grades[f"{arm}/{cond}/{rid}"]["verdicts"]) for rid in ids] for arm in ARMS]
            ste = [[float(ste_ok(per[(arm, cond)][rid])) for rid in ids] for arm in ARMS]
            res["paired"][f"{cond}/{kind}"] = {"n": len(ids), "key_points": cl.paired(*kp, seed=SEED, b=BOOT),
                                               "ste_pass": cl.paired(*ste, seed=SEED, b=BOOT)}
    # CS-SUBSET: the 20 rows, both conditions, side by side
    sub = sorted(rid for rid, r in rows.items() if r["subset"])
    res["subset"] = {}
    for arm in ARMS:
        for cond in CONDITIONS:
            xs = [per[(arm, cond)][rid] for rid in sub]
            res["subset"][f"{arm}/{cond}"] = score_set(xs, grades, arm, vocab)
        e = [float(ste_ok(per[(arm, "context-english")][rid])) for rid in sub]
        s = [float(ste_ok(per[(arm, "context-ste")][rid])) for rid in sub]
        ke = [stated_share(grades[f"{arm}/context-english/{rid}"]["verdicts"]) for rid in sub]
        ks = [stated_share(grades[f"{arm}/context-ste/{rid}"]["verdicts"]) for rid in sub]
        res["subset"][f"{arm}/ste-minus-english"] = {"ste_pass": cl.paired(e, s, seed=SEED, b=BOOT),
                                                     "key_points": cl.paired(ke, ks, seed=SEED, b=BOOT)}
    return res


def ste_ok(a: dict) -> bool:
    return bool(a["checks"]) and a["checks"]["ste"]["ok"]


def score_set(xs: list[dict], grades: dict, arm: str, vocab) -> dict:
    calls = [a["call"] for a in xs]
    ok = [c for c in calls if not c.get("failed")]
    kp, contra, faults = [], 0, 0
    for a in xs:
        g = grades[f"{arm}/{a['cond']}/{a['row_id']}"]
        kp.append(stated_share(g["verdicts"]))
        contra += bool(g["verdicts"]) and "contradicted" in g["verdicts"]
        faults += bool(g["fault"])
    nopair = sum(1 for a in xs if not lk.pairs(a["reply"], vocab))
    sents = [s for a in xs for s in sentences(a["reply"])]
    sent_nopair = sum(1 for s in sents if not lk.pairs(s, vocab))
    return {"n": len(xs), "ste_pass": share_ci(sum(ste_ok(a) for a in xs), len(xs)),
            "key_points": mean_ci(kp), "contradicted": share_ci(contra, len(xs)), "grade_faults": faults,
            "failed": dict(Counter(c.get("reason") for c in calls if c.get("failed"))),
            "truncated": sum(bool(c.get("truncated")) for c in calls),
            "no_pair_answers": share_ci(nopair, len(xs)), "no_pair_sentences": share_ci(sent_nopair, len(sents)),
            "length": {"words": spread([len(words(a["reply"])) for a in xs]),
                       "sentences": spread([len(sentences(a["reply"])) for a in xs]),
                       "words_per_sentence": spread([len(words(s)) for s in sents]),
                       "tokens": spread([c.get("predicted_n") for c in ok])},
            "timing": {k: spread([c.get(k) for c in ok]) for k in ("prompt_n", "prompt_ms", "predicted_n",
                                                                    "predicted_ms", "wall_seconds")}}


def item_id(secret: bytes, arm: str, row_id: str) -> str:
    return "s112-" + hmac.new(secret, f"s112\0{arm}\0{row_id}".encode("utf-8"), hashlib.sha256).hexdigest()[:12]


def handcheck(out: Path, csv_path: Path, key_path: Path) -> int:
    """CS-HANDCHECK: the 20 subset rows, both arms, context-english, arms behind opaque IDs."""
    secret = os.environ.get("WEAVER_TRAIN_GRADER_ITEM_SECRET", "")
    require(len(secret) >= 32, "CS-HANDCHECK: WEAVER_TRAIN_GRADER_ITEM_SECRET is not set")
    rows = {r["row_id"]: r for r in read_jsonl(out / "rows.jsonl")}
    turns_by = {(t["row_id"], t["cond"]): t for t in read_jsonl(out / "turns.jsonl")}
    points = {r["row_id"]: r["points"] for p in sorted((out / "grade").glob("points-*.jsonl")) for r in read_jsonl(p)}
    grades = {r["job"]: r for p in sorted((out / "grade").glob("verdicts-*.jsonl")) for r in read_jsonl(p)}
    out_rows, key = [], []
    for rid in sorted(r for r in rows if rows[r]["subset"]):
        t = turns_by[(rid, "context-english")]
        task = unmask(t["masked"].split("\n\n# Work so far")[0].removeprefix("# Task\n\n"), t["codes"])
        for arm in ARMS:
            a = {x["row_id"]: x for x in read_jsonl(out / "arms" / f"{arm}.jsonl")
                 if x["cond"] == "context-english"}[rid]
            g = grades[f"{arm}/context-english/{rid}"]
            iid = item_id(secret.encode("utf-8"), arm, rid)
            out_rows.append({"item_id": iid, "kind": rows[rid]["kind"], "task_ste": task,
                             "reference": rows[rid]["reference"], "answer": a["answer"],
                             "key_points": "\n".join(f"{i}. {p}" for i, p in enumerate(points[rid], 1)),
                             "grader_verdicts": "\n".join(g["verdicts"] or [g["fault"] or ""]),
                             "answers_the_turn": "", "ste_i_would_accept": "", "note": ""})
            key.append({"item_id": iid, "arm": arm, "row_id": rid})
    out_rows.sort(key=lambda r: r["item_id"])
    with open(csv_path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    with open(key_path, "x", encoding="utf-8") as f:
        json.dump(key, f, indent=1)
    return len(out_rows)


def fmt_share(s: dict) -> str:
    return "-" if s["share"] is None else f"{s['k']}/{s['n']} ({100 * s['ci'][0]:.1f} to {100 * s['ci'][1]:.1f})"


def fmt_mean(m: dict) -> str:
    if m["mean"] is None:
        return "-"
    return f"{100 * m['mean']:.1f}%" + (f" ({100 * m['ci'][0]:.1f} to {100 * m['ci'][1]:.1f})" if m["ci"] else "")


def fmt_diff(c: dict) -> str:
    return f"{100 * c['diff']:+.1f} ({100 * c['ci'][0]:+.1f} to {100 * c['ci'][1]:+.1f})"


def markdown(res: dict) -> str:
    L = ["| Arm | Condition/kind | n | STE pass | Key points stated | Contradicted | No-pair answers | "
         "Words median | Tokens median | Wall s median |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, a in res["arms"].items():
        for name, s in a["conds"].items():
            L.append(f"| {arm} | {name} | {s['n']} | {fmt_share(s['ste_pass'])} | {fmt_mean(s['key_points'])} | "
                     f"{fmt_share(s['contradicted'])} | {fmt_share(s['no_pair_answers'])} | "
                     f"{s['length']['words'].get('median', '-')} | {s['length']['tokens'].get('median', '-')} | "
                     f"{s['timing']['wall_seconds'].get('median', '-')} |")
    L += ["", "| Control | Mean stated | Bar |", "|---|---|---|"]
    for k, c in res["controls"].items():
        L.append(f"| {k} | {fmt_mean(c)} | {c['bar']} |")
    L += ["", f"Key-point grade usable: {res['grade_usable']}", "",
          "| Epoch 4 minus base | n | STE pass (points) | Key points stated (points) |", "|---|---|---|---|"]
    for k, p in res["paired"].items():
        L.append(f"| {k} | {p['n']} | {fmt_diff(p['ste_pass'])} | {fmt_diff(p['key_points'])} |")
    L += ["", "| Subset (20 rows) | STE pass | Key points stated | No-pair answers |", "|---|---|---|---|"]
    for k, s in res["subset"].items():
        if "minus" in k:
            L.append(f"| {k} | {fmt_diff(s['ste_pass'])} | {fmt_diff(s['key_points'])} | |")
        else:
            L.append(f"| {k} | {fmt_share(s['ste_pass'])} | {fmt_mean(s['key_points'])} | "
                     f"{fmt_share(s['no_pair_answers'])} |")
    return "\n".join(L) + "\n"


def page(res: dict, out: Path) -> str:
    e = html.escape
    body = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>s112 compose in STE</title><style>"
            "body{font-family:sans-serif;margin:2em;max-width:1300px}table{border-collapse:collapse;margin:1em 0}"
            "td,th{border:1px solid #bbb;padding:3px 7px;font-size:13px;text-align:left;vertical-align:top}"
            "th{background:#eee}pre{white-space:pre-wrap;font-size:12px;margin:0}</style></head><body>",
            "<h1>s112: the model composes its answer in STE</h1>",
            f"<p>Generated {e(res['at'])}. Engine llama-cpp-gguf, the grader's server, greedy, cache off. "
            f"Key-point grade usable: <b>{res['grade_usable']}</b>.</p>"]
    md = markdown(res)
    for block in md.split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln.startswith("|")]
        if not lines:
            body.append(f"<p>{e(block)}</p>")
            continue
        body.append("<table>")
        for i, ln in enumerate(lines):
            if i == 1:
                continue
            cells = [c.strip() for c in ln.strip("|").split("|")]
            tag = "th" if i == 0 else "td"
            body.append("<tr>" + "".join(f"<{tag}>{e(c)}</{tag}>" for c in cells) + "</tr>")
        body.append("</table>")
    rows = {r["row_id"]: r for r in read_jsonl(out / "rows.jsonl")}
    ans = {(arm, a["cond"], a["row_id"]): a for arm in ARMS for a in read_jsonl(out / "arms" / f"{arm}.jsonl")}
    body.append("<h2>Rows</h2>")
    for rid, r in rows.items():
        body.append(f"<details><summary>{e(rid)} ({e(r['kind'])}{', subset' if r['subset'] else ''})</summary>"
                    f"<table><tr><th>Reference</th><td><pre>{e(r['reference'])}</pre></td></tr>")
        for (arm, cond, x), a in ans.items():
            if x == rid:
                ok = "STE pass" if ste_ok(a) else "STE fail"
                body.append(f"<tr><th>{e(arm)}<br>{e(cond)}<br>{ok}</th><td><pre>{e(a['answer'])}</pre></td></tr>")
        body.append("</table></details>")
    body.append("</body></html>")
    return "\n".join(body)


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "translate", "turns", "run", "grade", "score"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        if name in ("build", "translate", "run", "grade"):
            s.add_argument("--handover", type=Path, required=True)
        if name in ("translate", "run", "grade"):
            s.add_argument("--bus", required=True)
        if name in ("translate", "grade"):
            s.add_argument("--part", default="0/1")
        if name == "run":
            s.add_argument("--arm", required=True, choices=ARMS)
        if name == "grade":
            s.add_argument("--phase", required=True, choices=("points", "verdicts"))
        if name == "score":
            for k in ("json", "md", "html", "handcheck", "key"):
                s.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(argv)
    for p in [getattr(a, k, None) for k in ("out", "json", "md", "html", "handcheck", "key")]:
        require(p is None or not p.resolve().is_relative_to(REPO), "CS-RECORD: outputs stay outside the repository")
    h = cl.handover(a.handover) if getattr(a, "handover", None) else None
    if a.cmd == "build":
        r = build(h, a.out)
        print(json.dumps({k: r[k] for k in ("rows", "finals", "narrations", "items", "subset_items", "turns")}
                         | {"training_check": r["training_check"]["pass"]}, indent=1))
    elif a.cmd == "translate":
        print(json.dumps(translate(h, a.out, a.bus, a.part), indent=1))
    elif a.cmd == "turns":
        r = turns(a.out)
        print(json.dumps({"turns": r["turns"], "kept_english": len(r["kept_english"])}, indent=1))
    elif a.cmd == "run":
        print(json.dumps(run(h, a.out, a.arm, a.bus), indent=1))
    elif a.cmd == "grade":
        print(json.dumps(grade(h, a.out, a.phase, a.bus, a.part), indent=1))
    else:
        res = score(a.out)
        a.json.write_text(json.dumps(res, indent=1, default=list), encoding="utf-8")
        a.md.write_text(markdown(res), encoding="utf-8")
        a.html.write_text(page(res, a.out), encoding="utf-8")
        n = handcheck(a.out, a.handcheck, a.key)
        print(markdown(res))
        print(f"hand-check rows: {n}")
    return 0


if __name__ == "__main__":
    import grader
    import grader_server as gs
    try:
        sys.exit(main())
    except (ComposeError, cl.CollapseError, gs.ServerError, lk.LayingError, lk.DictionaryError,
            grader.GraderError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
