"""The compose-in-STE feasibility check (docs/compose-brief.md, s112): English in, STE out.

    compose.py build      --handover FILE --out DIR                       # CS-ROWS, CS-TURN, CS-PROMPT (CPU)
    compose.py turns      --out DIR                                       # the arms' English inputs (CPU)
    compose.py run        --handover FILE --out DIR --arm ARM --bus BUS   # CS-ARMS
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
SUBSET = {"final": 10, "narration": 10}  # the hand-check set (CS-HANDCHECK)
TURN_CAP = 36000          # characters of earlier messages kept (CS-TURN)
TOOL_CUT = 2000           # characters of one tool output kept
REPLY_BUDGET = 1536       # the answer's token budget (CS-MEASURE)
POINTS_BUDGET = 512
VERDICTS_BUDGET = 128
MAX_POINTS = 5
SHUFFLED_UNDER = 0.20     # CS-GRADE controls, fixed in the brief before the run
REFERENCE_OVER = 0.80
BASE, ADAPTED, PLAIN = "base", "granite-s81-a-epoch-4", "base-plain"
ARMS = [BASE, ADAPTED, PLAIN]
GRADED = [BASE, ADAPTED]          # graded against the base-plain reply's key points (CS-GRADE)
SERVER_ARM = {PLAIN: BASE}        # base-plain is the base model with the plain prompt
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

# CS-PROMPT: the base-plain arm's prompt, the head without STE (our own text).
PLAIN_SYSTEM = """You are a software engineering agent.

# Input and output

The user message holds the record of your work on a task, between the lines <<<TURN and TURN>>>: \
the task, then your latest messages and the output of your tools. The line after TURN>>> says \
which message to write.

Write only that message. Do not write the markers or a preface. Do not call a tool and do not \
write code. To refer to code, a command, a file path or program output, use its placeholder from \
the record, such as [[C3]]."""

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


def render_message(role: str, parts: list[dict]) -> str:
    lines = ["## Agent" if role == "assistant" else "## Tool output" if role == "tool" else f"## {role}"]
    for p in parts:
        lines.append((p.get("label", "") + " " + p["text"]).strip() if p.get("label") else p["text"])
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


def turn_text(w: dict, task: str) -> str:
    body = [f"# Task\n\n{task.strip()}", "# Work so far"]
    if w["dropped"]:
        body.append(f"({w['dropped']} earlier messages are not shown.)")
    body += [render_message(k["role"], k["parts"]) for k in w["kept"]]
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


def serve(h: dict, arm: str, bus: str, out: Path, name: str, work, extra: dict | None = None) -> dict:
    """One server on one card, one job; WORK(srv, cfg, v) does the calls."""
    import grader
    import grader_server as gs
    cfg = grader.load_config()
    v = cl.verify_arm(cfg, h, arm)
    meta_path, log = out / f"{name}.meta.json", out / f"{name}.server.log"
    require(not meta_path.exists(), f"{name} has a record in {out}")
    meta = job_meta(cfg, v, bus, name) | (extra or {})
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


# ------------------------------------------------------------------ turns (CPU)
def turns(out: Path) -> dict:
    """CS-TURN: one English turn per row, the task and the earlier messages as they are."""
    rows = read_jsonl(out / "rows.jsonl")
    recs = []
    for r in rows:
        masked, codes = mask(turn_text(r["window"], r["window"]["task"]))
        recs.append({"row_id": r["row_id"], "kind": r["kind"], "masked": masked, "codes": codes,
                     "user": user_message(masked, r["kind"])})
    write_jsonl(out / "turns.jsonl", recs)
    rec = {"at": cl.now(), "turns": len(recs), "turns_sha256": cl.sha256_file(out / "turns.jsonl")}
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
    if arm == PLAIN:
        system = PLAIN_SYSTEM
    t = json.loads((out / "turns.json").read_text())
    require(cl.sha256_file(out / "turns.jsonl") == t["turns_sha256"], "the turns changed after they were made")
    recs = read_jsonl(out / "turns.jsonl")
    lex, examples, limits = checker()
    (out / "arms").mkdir(exist_ok=True)

    def work(srv, cfg, v):
        c = 0
        with open(out / "arms" / f"{arm}.jsonl", "x", encoding="utf-8") as f:
            for x in recs:
                res = srv.call(system, x["user"], REPLY_BUDGET)
                text = res.pop("text", "")
                checks = None if res["failed"] else {
                    "ste": gc.ste(text, x["masked"], lex, examples, limits),
                    "no_wrapper": gc.no_wrapper(text), "not_empty": gc.not_empty(text, x["masked"])}
                f.write(json.dumps({"row_id": x["row_id"], "kind": x["kind"], "reply": text,
                                    "answer": unmask(text, x["codes"]), "call": res, "checks": checks}) + "\n")
                f.flush()
                c += 1
        return c
    return serve(h, SERVER_ARM.get(arm, arm), bus, out / "arms", arm, work,
                 {"arm": arm, "system_sha256": grader.sha256_text(system)})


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


def answers(out: Path, arm: str) -> dict[str, dict]:
    return {a["row_id"]: a for a in read_jsonl(out / "arms" / f"{arm}.jsonl")}


def usable(a: dict) -> bool:
    return not a["call"]["failed"] and bool(a["answer"].strip())


def grade_jobs(out: Path) -> list[dict]:
    """CS-GRADE: every verdict call. The key points are the base-plain reply's own."""
    rows = {r["row_id"]: r for r in read_jsonl(out / "rows.jsonl")}
    ans = {arm: answers(out, arm) for arm in ARMS}
    jobs = []
    for arm in GRADED:
        for rid in rows:
            a = ans[arm][rid]
            jobs.append({"job": f"kept/{arm}/{rid}", "type": "kept", "arm": arm, "row_id": rid, "points_of": rid,
                         "text": a["answer"], "usable": usable(a)})
    for rid in rows:
        a = ans[PLAIN][rid]
        jobs.append({"job": f"reference/{rid}", "type": "reference", "arm": PLAIN, "row_id": rid, "points_of": rid,
                     "text": a["answer"], "usable": usable(a)})
    for kind in ("final", "narration"):
        d = derangement([i for i, r in rows.items() if r["kind"] == kind])
        for arm in GRADED:
            for rid, other in d.items():
                a = ans[arm][rid]
                jobs.append({"job": f"shuffled/{arm}/{rid}", "type": "shuffled", "arm": arm, "row_id": rid,
                             "points_of": other, "text": a["answer"], "usable": usable(a)})
    return jobs


def grade(h: dict, out: Path, phase: str, bus: str, part: str) -> dict:
    k, n = part_of(part)
    g = out / "grade"
    g.mkdir(exist_ok=True)
    name = f"{phase}-{k}of{n}"
    rows = read_jsonl(out / "rows.jsonl")
    if phase == "points":
        plain = answers(out, PLAIN)
        require(len(plain) == len(rows), "grade: the base-plain arm is not complete")
        todo = [plain[r["row_id"]] for i, r in enumerate(rows) if i % n == k]

        def work(srv, cfg, v):
            c = 0
            with open(g / f"{name}.jsonl", "x", encoding="utf-8") as f:
                for a in todo:
                    if not usable(a):
                        f.write(json.dumps({"row_id": a["row_id"], "raw": None, "points": [], "call": None,
                                            "fault": "no base-plain reply"}) + "\n")
                    else:
                        res = srv.call(POINTS_SYSTEM, "<<<MESSAGE\n" + a["answer"] + "\nMESSAGE>>>", POINTS_BUDGET)
                        text = res.pop("text", "")
                        pts = [] if res["failed"] else parse_points(text)
                        f.write(json.dumps({"row_id": a["row_id"], "raw": text, "points": pts, "call": res,
                                            "fault": None if pts else "no points"}) + "\n")
                    f.flush()
                    c += 1
            return c
        return serve(h, BASE, bus, g, name, work)
    require(phase == "verdicts", f"unknown phase {phase}")
    points = {}
    for p in sorted(g.glob("points-*.jsonl")):
        for r in read_jsonl(p):
            points[r["row_id"]] = r["points"]
    require(len(points) == len(rows), "grade: the key points are not complete")
    todo = [j for i, j in enumerate(grade_jobs(out)) if i % n == k]

    def work(srv, cfg, v):
        c = 0
        with open(g / f"{name}.jsonl", "x", encoding="utf-8") as f:
            for j in todo:
                pts = points[j["points_of"]]
                rec = {kk: j[kk] for kk in ("job", "type", "arm", "row_id", "points_of")}
                if not pts or not j["usable"]:
                    rec.update({"verdicts": None, "fault": "no points" if not pts else "no reply", "call": None})
                else:
                    res = srv.call(VERDICTS_SYSTEM, verdict_message(pts, j["text"]), VERDICTS_BUDGET)
                    text = res.pop("text", "")
                    vs = None if res["failed"] else parse_verdicts(text, len(pts))
                    rec.update({"raw": text, "verdicts": vs, "fault": None if vs else "parse", "call": res})
                f.write(json.dumps(rec) + "\n")
                f.flush()
                c += 1
        return c
    return serve(h, BASE, bus, g, name, work)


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


PLACEHOLDER = re.compile(r"\[\[C\d+\]\]")


def recheck(reply: str, masked_turn: str, lex, examples, limits) -> dict:
    """CS-MEASURE: the STE check on a composed reply. The checker runs with the reply as its own
    source, so the rules that compare a rewrite with its source cannot fire. A second check:
    every placeholder of the reply is one of the turn's."""
    import grader_checks as gc
    invented = sorted(set(PLACEHOLDER.findall(reply)) - set(PLACEHOLDER.findall(masked_turn)))
    return {"ste": gc.ste(reply, reply, lex, examples, limits), "invented_placeholders": invented}


def rechecked(out: Path) -> dict[str, dict[str, dict]]:
    """Every arm's answers, each with its score-time check (None for a failed call)."""
    lex, examples, limits = checker()
    turn = {t["row_id"]: t["masked"] for t in read_jsonl(out / "turns.jsonl")}
    ans = {arm: answers(out, arm) for arm in ARMS}
    for arm in ARMS:
        for rid, a in ans[arm].items():
            a["recheck"] = None if a["call"]["failed"] else recheck(a["reply"], turn[rid], lex, examples, limits)
    return ans


def ste_ok(a: dict) -> bool:
    """The score-time STE check (CS-MEASURE)."""
    return bool(a["recheck"]) and a["recheck"]["ste"]["ok"]


def ste_ok_as_run(a: dict) -> bool:
    """The check as first run, against the whole turn as a rewrite source: the flawed first reading."""
    return bool(a["checks"]) and a["checks"]["ste"]["ok"]


def kinds(rows: dict) -> dict[str, list[str]]:
    return {kind: sorted(rid for rid, r in rows.items() if kind == "all" or r["kind"] == kind)
            for kind in ("all", "final", "narration")}


def shares(grades: dict, prefix: str, ids: list[str]) -> list[float]:
    return [stated_share(grades[f"{prefix}/{rid}"]["verdicts"]) for rid in ids]


def content(grades: dict, prefix: str, ids: list[str]) -> dict:
    gs_ = [grades[f"{prefix}/{rid}"] for rid in ids]
    return mean_ci([stated_share(g["verdicts"]) for g in gs_]) | {
        "contradicted": share_ci(sum(bool(g["verdicts"]) and "contradicted" in g["verdicts"] for g in gs_), len(gs_)),
        "faults": dict(Counter(g["fault"] for g in gs_ if g["fault"]))}


def score(out: Path) -> dict:
    rows = {r["row_id"]: r for r in read_jsonl(out / "rows.jsonl")}
    vocab = lk.load(technical=False)
    grades = {}
    for p in sorted((out / "grade").glob("verdicts-*.jsonl")):
        for r in read_jsonl(p):
            grades[r["job"]] = r
    require(len(grades) == len(grade_jobs(out)), "score: the verdicts are not complete")
    pfaults = Counter(r["fault"] for p in sorted((out / "grade").glob("points-*.jsonl"))
                      for r in read_jsonl(p) if r["fault"])
    res = {"at": cl.now(), "build": json.loads((out / "build.json").read_text()),
           "turns": json.loads((out / "turns.json").read_text()), "arms": {}, "content": {}, "controls": {},
           "points_faults": dict(pfaults)}
    ans = rechecked(out)
    by = kinds(rows)
    for arm in ARMS:
        meta = json.loads((out / "arms" / f"{arm}.meta.json").read_text())
        res["arms"][arm] = {"meta": {k: meta.get(k) for k in ("verified", "started_at", "ended_at", "seconds", "bus",
                                                              "engine", "server_version", "flags", "cache", "server")}
                            | {"commit": meta["code"]["commit"]},
                            "kinds": {kind: score_set([ans[arm][rid] for rid in ids], vocab)
                                      for kind, ids in by.items()}}
    for arm in GRADED:
        res["content"][arm] = {kind: content(grades, f"kept/{arm}", ids) for kind, ids in by.items()}
        res["controls"][f"shuffled/{arm}"] = content(grades, f"shuffled/{arm}", by["all"]) | {
            "bar": f"under {SHUFFLED_UNDER}"}
    res["controls"]["reference"] = content(grades, "reference", by["all"]) | {"bar": f"over {REFERENCE_OVER}"}
    res["grade_usable"] = (all(res["controls"][f"shuffled/{a}"]["mean"] < SHUFFLED_UNDER for a in GRADED)
                           and res["controls"]["reference"]["mean"] > REFERENCE_OVER)
    res["paired"] = {}
    for kind, ids in by.items():
        res["paired"][kind] = {
            "n": len(ids),
            # what the adapter adds: epoch 4 minus base, both under the STE prompt
            "ste_pass": cl.paired([float(ste_ok(ans[BASE][r])) for r in ids],
                                  [float(ste_ok(ans[ADAPTED][r])) for r in ids], seed=SEED, b=BOOT),
            "content_kept": cl.paired(shares(grades, f"kept/{BASE}", ids), shares(grades, f"kept/{ADAPTED}", ids),
                                      seed=SEED, b=BOOT),
            # what the STE rules alone cost: the base STE reply minus base-plain against its own points
            "rules_cost": cl.paired(shares(grades, "reference", ids), shares(grades, f"kept/{BASE}", ids),
                                    seed=SEED, b=BOOT)}
    return res


def score_set(xs: list[dict], vocab) -> dict:
    calls = [a["call"] for a in xs]
    ok = [c for c in calls if not c.get("failed")]
    nopair = sum(1 for a in xs if not lk.pairs(a["reply"], vocab))
    sents = [s for a in xs for s in sentences(a["reply"])]
    sent_nopair = sum(1 for s in sents if not lk.pairs(s, vocab))
    return {"n": len(xs), "ste_pass": share_ci(sum(ste_ok(a) for a in xs), len(xs)),
            "ste_pass_as_run": share_ci(sum(ste_ok_as_run(a) for a in xs), len(xs)),
            "ste_hard": dict(Counter(k for a in xs if a["recheck"] for k in a["recheck"]["ste"]["hard"])),
            "invented_placeholders": share_ci(sum(bool(a["recheck"] and a["recheck"]["invented_placeholders"])
                                                  for a in xs), len(xs)),
            "budget_hits": share_ci(sum(c.get("reason") == "stop_limit" for c in calls), len(xs)),
            "failed": dict(Counter(c.get("reason") for c in calls if c.get("failed"))),
            "truncated": sum(bool(c.get("truncated")) for c in calls),
            "no_pair_answers": share_ci(nopair, len(xs)), "no_pair_sentences": share_ci(sent_nopair, len(sents)),
            "length": {"words": spread([len(words(a["reply"])) for a in xs]),
                       "sentences": spread([len(sentences(a["reply"])) for a in xs]),
                       "words_per_sentence": spread([len(words(s)) for s in sents]),
                       "tokens": spread([c.get("predicted_n") for c in ok])},
            "timing": {k: spread([c.get(k) for c in ok]) for k in ("prompt_n", "prompt_ms", "predicted_n",
                                                                    "predicted_ms", "wall_seconds")}}


def item_id(secret: bytes, row_id: str) -> str:
    return "s112-" + hmac.new(secret, f"s112\0{row_id}".encode("utf-8"), hashlib.sha256).hexdigest()[:12]


def handcheck(out: Path, csv_path: Path, key_path: Path) -> int:
    """CS-HANDCHECK: the 20 subset rows, the three replies side by side."""
    secret = os.environ.get("WEAVER_TRAIN_GRADER_ITEM_SECRET", "")
    require(len(secret) >= 32, "CS-HANDCHECK: WEAVER_TRAIN_GRADER_ITEM_SECRET is not set")
    rows = {r["row_id"]: r for r in read_jsonl(out / "rows.jsonl")}
    turns_by = {t["row_id"]: t for t in read_jsonl(out / "turns.jsonl")}
    points = {r["row_id"]: r["points"] for p in sorted((out / "grade").glob("points-*.jsonl")) for r in read_jsonl(p)}
    grades = {r["job"]: r for p in sorted((out / "grade").glob("verdicts-*.jsonl")) for r in read_jsonl(p)}
    ans = rechecked(out)
    base, e4, plain = ans[BASE], ans[ADAPTED], ans[PLAIN]
    out_rows, key = [], []
    for rid in sorted(r for r in rows if rows[r]["subset"]):
        t = turns_by[rid]
        task = unmask(t["masked"].split("\n\n# Work so far")[0].removeprefix("# Task\n\n"), t["codes"])
        gb, ge = grades[f"kept/{BASE}/{rid}"], grades[f"kept/{ADAPTED}/{rid}"]
        iid = item_id(secret.encode("utf-8"), rid)
        out_rows.append({"item_id": iid, "kind": rows[rid]["kind"], "task": task,
                         "base_plain_reply": plain[rid]["answer"],
                         "base_ste_reply": base[rid]["answer"], "epoch4_reply": e4[rid]["answer"],
                         "base_ste_check": "pass" if ste_ok(base[rid]) else "fail",
                         "epoch4_ste_check": "pass" if ste_ok(e4[rid]) else "fail",
                         "key_points_of_base_plain_reply": "\n".join(f"{i}. {p}"
                                                                     for i, p in enumerate(points[rid], 1)),
                         "grader_verdicts_base_ste": "\n".join(gb["verdicts"] or [gb["fault"] or ""]),
                         "grader_verdicts_epoch4": "\n".join(ge["verdicts"] or [ge["fault"] or ""]),
                         "epoch4_content_kept": "", "epoch4_ste_i_would_accept": "", "note": ""})
        key.append({"item_id": iid, "row_id": rid})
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
    L = ["This is a feasibility check of the adapter, not a measure of the agent.", "",
         "| Arm | Kind | n | STE pass | Invented placeholders | Reply budget hit | No-pair answers | "
         "Words median | Tokens median | Wall s median |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, a in res["arms"].items():
        for kind, s in a["kinds"].items():
            L.append(f"| {arm} | {kind} | {s['n']} | {fmt_share(s['ste_pass'])} | "
                     f"{fmt_share(s['invented_placeholders'])} | {fmt_share(s['budget_hits'])} | "
                     f"{fmt_share(s['no_pair_answers'])} | {s['length']['words'].get('median', '-')} | "
                     f"{s['length']['tokens'].get('median', '-')} | {s['timing']['wall_seconds'].get('median', '-')} |")
    L += ["", "STE pass is the score-time check: the checker's rules on the reply alone. A reply that hit "
          "the reply budget is a failed call and does not pass.", "",
          "| STE hard rule failed (score-time check) | " + " | ".join(res["arms"]) + " |",
          "|---|" + "---|" * len(res["arms"])]
    rules = sorted({k for a in res["arms"].values() for k in a["kinds"]["all"]["ste_hard"]})
    for k in rules:
        L.append(f"| {k} | " + " | ".join(str(a["kinds"]["all"]["ste_hard"].get(k, 0))
                                         for a in res["arms"].values()) + " |")
    L += ["", "| Flawed first reading: the check as run, against the whole turn as a rewrite source | "
          "STE pass |", "|---|---|"]
    for arm, a in res["arms"].items():
        L.append(f"| {arm} | {fmt_share(a['kinds']['all']['ste_pass_as_run'])} |")
    L += ["", "| Content kept (against the base-plain reply's key points) | Kind | Mean stated | Contradicted | "
          "Faults |", "|---|---|---|---|---|"]
    for arm, kk in res["content"].items():
        for kind, c in kk.items():
            L.append(f"| {arm} | {kind} | {fmt_mean(c)} | {fmt_share(c['contradicted'])} | {c['faults'] or '-'} |")
    L += ["", "| Paired over rows (points) | n | STE pass, epoch 4 minus base | Content kept, epoch 4 minus base | "
          "Content kept, base STE minus base-plain |", "|---|---|---|---|---|"]
    for kind, p in res["paired"].items():
        L.append(f"| {kind} | {p['n']} | {fmt_diff(p['ste_pass'])} | {fmt_diff(p['content_kept'])} | "
                 f"{fmt_diff(p['rules_cost'])} |")
    L += ["", "| Control | Mean stated | Contradicted | Faults | Bar |", "|---|---|---|---|---|"]
    for k, c in res["controls"].items():
        L.append(f"| {k} | {fmt_mean(c)} | {fmt_share(c['contradicted'])} | {c['faults'] or '-'} | {c['bar']} |")
    L += ["", f"Content grade usable: {res['grade_usable']}"]
    return "\n".join(L) + "\n"


def page(res: dict, out: Path) -> str:
    e = html.escape
    body = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>s112 feasibility: STE out</title><style>"
            "body{font-family:sans-serif;margin:2em;max-width:1300px}table{border-collapse:collapse;margin:1em 0}"
            "td,th{border:1px solid #bbb;padding:3px 7px;font-size:13px;text-align:left;vertical-align:top}"
            "th{background:#eee}pre{white-space:pre-wrap;font-size:12px;margin:0}</style></head><body>",
            "<h1>s112: English in, STE out (a feasibility check of the adapter)</h1>",
            f"<p>Generated {e(res['at'])}. Engine llama-cpp-gguf, the grader's server, greedy, cache off. "
            f"Content grade usable: <b>{res['grade_usable']}</b>.</p>"]
    for block in markdown(res).split("\n\n"):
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
    ans = rechecked(out)
    body.append("<h2>Rows</h2>")
    for rid, r in rows.items():
        body.append(f"<details><summary>{e(rid)} ({e(r['kind'])}{', hand-check' if r['subset'] else ''})</summary>"
                    "<table>")
        for arm in ARMS:
            a = ans[arm][rid]
            ok = "STE pass" if ste_ok(a) else "STE fail"
            body.append(f"<tr><th>{e(arm)}<br>{ok}</th><td><pre>{e(a['answer'])}</pre></td></tr>")
        body.append(f"<tr><th>Original message</th><td><pre>{e(r['reference'])}</pre></td></tr></table></details>")
    body.append("</body></html>")
    return "\n".join(body)


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "turns", "run", "grade", "score"):
        s = sub.add_parser(name)
        s.add_argument("--out", type=Path, required=True)
        if name in ("build", "run", "grade"):
            s.add_argument("--handover", type=Path, required=True)
        if name in ("run", "grade"):
            s.add_argument("--bus", required=True)
        if name == "grade":
            s.add_argument("--part", default="0/1")
            s.add_argument("--phase", required=True, choices=("points", "verdicts"))
        if name == "run":
            s.add_argument("--arm", required=True, choices=ARMS)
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
    elif a.cmd == "turns":
        print(json.dumps(turns(a.out), indent=1))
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
