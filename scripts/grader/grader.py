"""The headless grader of docs/grader-agent-Spec.md (s96, docs/grader-headless-brief.md).

One invocation is one turn. State is one SQLite file. Every model call goes to llama-server.

    grader.py init     --db STATE
    grader.py install  --db STATE --handover FILE         # HG-STATE: fill and seal the input tables
    grader.py handover --db STATE --handover FILE         # GRADER-ADAPTER: add a later handover's adapters
    grader.py new-run  --db STATE (--adapter NAME | --base) [--sets a,b] [--hops 3] [--cache]
    grader.py new-run  --db STATE (--adapter NAME | --base) --reverse [--hops 2] [--cache]
    grader.py step     --db STATE --run RUN [--rows N]    # one pass, or N rows of it
    grader.py run      --db STATE --run RUN               # steps until the run is complete
    grader.py pick-forward  --db STATE                    # GRADER-STAGE-FORWARD
    grader.py pick-stage-two --db STATE                   # GRADER-STAGE-TWO
    grader.py reverse-pairs --db STATE --run RUN          # GRADER-REVERSE-DATA
    grader.py review-out --db STATE --kind KIND --csv FILE [--runs R1,R2]
    grader.py review-in  --db STATE --csv FILE            # GRADER-VERDICT
    grader.py report  --db STATE [--out FILE]             # GRADER-REPORT
    grader.py status  --db STATE
    grader.py abandon --db STATE --run ID --reason TEXT    # an unfinished run, never resumed

Run it with the system python3 -I. It imports nothing outside the standard library except
scripts/ste_check.py (HG-PROGRAM).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import grader_checks as gc  # noqa: E402
import grader_server as gs  # noqa: E402
import grader_state as st  # noqa: E402
import ste_check  # noqa: E402

CONFIG = REPO / "config" / "grader.toml"
PROMPTS = HERE / "prompts"


class GraderError(RuntimeError):
    pass


def require(cond, message: str) -> None:
    if not cond:
        raise GraderError(message)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path: Path = CONFIG) -> dict:
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def env(name: str) -> str:
    v = os.environ.get(name, "")
    require(v, f"HG-SERVER: {name} is not set (.env)")
    return v


def server_binary(cfg: dict) -> Path:
    return Path(env("WEAVER_TRAIN_GGUF_CUDA_TOOLCHAIN")) / cfg["server"]["build_dir"] / "bin" / "llama-server"


# Finding 2: the checker's inputs and the program, pinned per run. Every pass recomputes them.
CODE_FILES = ("scripts/ste_check.py", "scripts/grader/grader.py", "scripts/grader/grader_checks.py",
              "scripts/grader/grader_server.py", "scripts/grader/grader_state.py",
              "scripts/grader/grader_review.py", "scripts/grader/grader_report.py",
              "scripts/grader/prompts/to_english.txt", "scripts/grader/prompts/grade.txt",
              "ste/technical-verbs.toml", "ste/technical-nouns.toml", "ste/technical-names.toml",
              "ste/fixed-mappings.toml", "config/grader.toml", "var/ste/approved-verbs.json")


def code_identity(cfg: dict) -> dict:
    """The commit and the sha256 of every file the program and the checker read."""
    files = list(CODE_FILES) + [f"var/ste/prompt-{cfg['checks']['checker_bundle'][:12]}.json"]
    hashes = {f: sha256_file(REPO / f) if (REPO / f).exists() else None for f in files}
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True,  # noqa: E731
                                    env={"PATH": "/usr/bin:/bin"}, timeout=60)
    head = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", *CODE_FILES)
    return {"commit": head.stdout.strip() if head.returncode == 0 else None,
            "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None, "files": hashes}


def require_same_code(cfg: dict, run: dict) -> dict:
    now_code = code_identity(cfg)
    want = run["decode"]["code"]["files"]
    changed = sorted(f for f in set(want) | set(now_code["files"]) if want.get(f) != now_code["files"].get(f))
    require(not changed, f"HG-RECORD: the run's code or checker inputs changed: {changed}")
    return now_code


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


# ------------------------------------------------------------------ install (HG-STATE)
def install(db, cfg: dict, handover_path: Path) -> dict:
    """Fill the input tables from a local handover file and seal each one."""
    h = tomllib.loads(Path(handover_path).read_text(encoding="utf-8"))
    files = h["files"]
    for name in st.INPUT_TABLES:
        require(db.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0] == 0,
                f"HG-STATE: {name} is already installed")
    pins = {
        "to_ste": cfg["prompts"]["to_ste"],
        "approved_verbs": cfg["checks"]["approved_verbs"],
        "base_gguf": cfg["base"]["gguf_sha256"],
        "samples": h["sha256"]["samples"],
        "adapters": h["sha256"]["adapters"],
    }
    got = {k: sha256_file(Path(files[k])) for k in pins}
    for k, want in pins.items():
        require(got[k] == want, f"HG-STATE: {k} sha256 {got[k]} differs from {want}")
    # the checker reads its word list from the repository: it must be the pinned one
    require(sha256_file(REPO / "var" / "ste" / "approved-verbs.json") == cfg["checks"]["approved_verbs"],
            "GRADER-CHECK: the repository's approved word list differs from the pin")
    bundle = checker_bundle(cfg)

    # prompts
    to_ste = Path(files["to_ste"]).read_text(encoding="utf-8")
    texts = {"to_ste": to_ste,
             "to_english": (PROMPTS / "to_english.txt").read_text(encoding="utf-8"),
             "grade": (PROMPTS / "grade.txt").read_text(encoding="utf-8")}
    for name, text in texts.items():
        require(sha256_text(text) == cfg["prompts"][name], f"HG-PROMPTS: {name} sha256 differs from the pin")
        st.insert(db, "prompts", {"name": name, "sha256": cfg["prompts"][name], "text": text})

    # adapters: the rows as WeaverTrain made them; each GGUF file is checked at new-run
    adapter_files = h.get("adapter_files", {})
    for row in read_jsonl(Path(files["adapters"])):
        require(row["base_sha256"] == cfg["base"]["gguf_sha256"],
                f"GRADER-ADAPTER: {row['name']} applies to another base")
        require(row["name"] in adapter_files, f"HG-STATE: no file for adapter {row['name']}")
        st.insert(db, "adapters", row)

    # samples
    order = cfg["samples"]["set_order"]
    for row in read_jsonl(Path(files["samples"])):
        sets = row["set"].split(",")
        require(sets and all(s in order for s in sets) and sets == sorted(sets, key=order.index),
                f"GRADER-SAMPLES: {row['row_id']} has an unknown set or order")
        require(row["kind"] in ("narration", "final", "typed", "reply"), f"GRADER-SAMPLES: kind of {row['row_id']}")
        st.insert(db, "samples", row)
    check_disjoint_sets(db, cfg)

    # ste_words from the approved word list and the committed technical lists
    install_words(db)

    sealed = {name: st.seal(db, name) for name in st.INPUT_TABLES}
    st.put_result(db, "handover", {"files": files, "adapter_files": adapter_files, "sha256": got,
                                   "checker_bundle": bundle["sha256"], "installed_at": now()})
    return sealed


def add_handover(db, cfg: dict, handover_path: Path) -> dict:
    """GRADER-ADAPTER: append a later handover's adapter rows (stage two) to an installed state.

    Rows already installed must come back unchanged. Nothing else changes: the sealed pairs, the
    picks and the verdicts stay. The adapters table is sealed again, and the record keeps the hash
    before and after.
    """
    before = st.verify_sealed(db)
    require("adapters" in before, "HG-STATE: install first")
    h = tomllib.loads(Path(handover_path).read_text(encoding="utf-8"))
    path = Path(h["files"]["adapters"])
    got = sha256_file(path)
    require(got == h["sha256"]["adapters"], f"HG-STATE: adapters sha256 {got} differs from the handover")
    record = st.result(db, "handover")
    files = dict(record["adapter_files"])
    added, kept = [], []
    db.execute("BEGIN")
    for row in read_jsonl(path):
        old = st.get(db, "adapters", name=row["name"])
        if old is not None:
            require(old == {c: row.get(c) for c, _ in st.TABLES["adapters"][1]},
                    f"GRADER-ADAPTER: {row['name']} differs from its installed row")
            require(h["adapter_files"].get(row["name"], files[row["name"]]) == files[row["name"]],
                    f"GRADER-ADAPTER: {row['name']} names another file")
            kept.append(row["name"])
            continue
        require(row["base_sha256"] == cfg["base"]["gguf_sha256"], f"GRADER-ADAPTER: {row['name']} applies to another base")
        require(row["name"] in h.get("adapter_files", {}), f"HG-STATE: no file for adapter {row['name']}")
        st.insert(db, "adapters", row)
        files[row["name"]] = h["adapter_files"][row["name"]]
        added.append(row["name"])
    require(added, "HG-STATE: the handover adds no adapter")
    st.put_result(db, "handover", {**record, "adapter_files": files})
    sealed = st.seal(db, "adapters")
    n = sum(1 for r in st.rows(db, "results") if r["name"].startswith("handover:"))
    rec = {"file": str(path), "sha256": got, "added": added, "kept": kept, "adapters_before": before["adapters"],
           "adapters_after": sealed["sha256"], "at": now()}
    st.put_result(db, f"handover:{n + 1}", rec)
    db.execute("COMMIT")
    return rec


def checker_bundle(cfg: dict) -> dict:
    """The R1 checker bundle (single_text_bundle): its example lines feed the guard."""
    path = REPO / "var" / "ste" / f"prompt-{cfg['checks']['checker_bundle'][:12]}.json"
    prompt = json.loads(path.read_text(encoding="utf-8"))
    digest = sha256_text(json.dumps([prompt["system"], prompt["examples"]]))
    require(digest == cfg["checks"]["checker_bundle"] == prompt["meta"]["prompt_sha256"],
            "GRADER-CHECK: the checker bundle sha256 differs")
    require(prompt["meta"]["verbs_sha256"] == cfg["checks"]["approved_verbs"] and
            (prompt["meta"]["limit_instruction"], prompt["meta"]["limit_description"]) ==
            (cfg["checks"]["limit_instruction"], cfg["checks"]["limit_description"]),
            "GRADER-CHECK: the bundle's word list or limits differ")
    return {"sha256": digest, "examples": gc.example_lines(prompt)}


def install_words(db) -> None:
    d = json.loads((REPO / "var" / "ste" / "approved-verbs.json").read_text(encoding="utf-8"))
    seen = set()

    def add(word, part, status, note=None):
        key = word.lower()
        if key in seen:
            return
        seen.add(key)
        st.insert(db, "ste_words", {"word": key, "part": part, "status": status, "note": note})

    for word, parts in sorted(d["approved_words"].items()):
        add(word, ",".join(parts), "approved")
    for word, parts in sorted(d["unapproved_words"].items()):
        add(word, ",".join(parts), "forbidden")
    for name in ("technical-verbs", "technical-nouns"):
        data = tomllib.loads((REPO / "ste" / f"{name}.toml").read_text(encoding="utf-8"))
        for word in sorted(data.get("verbs") or data.get("nouns") or []):
            add(word, "v" if name == "technical-verbs" else "n", "domain", name)


def check_disjoint_sets(db, cfg: dict) -> None:
    """GRADER-SAMPLES: heldout trajectories never appear in reverse_pool."""
    held = {r["uuid"] for r in st.rows(db, "samples") if "heldout" in r["set"].split(",")}
    rev = [r for r in st.rows(db, "samples") if "reverse_pool" in r["set"].split(",")]
    require(not [r for r in rev if r["uuid"] in held], "GRADER-DISJOINT: a heldout trajectory is in reverse_pool")


# ------------------------------------------------------------------ runs
def arm_files(db, cfg: dict, adapter: str | None) -> dict:
    h = st.result(db, "handover")
    out = {"base": h["files"]["base_gguf"], "lora": None}
    if adapter is not None:
        out["lora"] = h["adapter_files"][adapter]
    return out


def new_run(db, cfg: dict, *, adapter: str | None, sets: list[str] | None, hops: int, reverse: bool,
            cache: bool, label: str | None = None, only: list[str] | None = None) -> str:
    """A run over the sample sets (or the sealed reverse held-out pairs). ONLY limits it to named
    rows, for a smoke run; the run records the list."""
    st.verify_sealed(db)
    if adapter is not None:
        row = st.get(db, "adapters", name=adapter)
        require(row is not None, f"GRADER-ADAPTER: no adapter {adapter}")
    files = arm_files(db, cfg, adapter)
    # GRADER-ADAPTER: verify the files before the first use in this run
    verified = {"base": {"sha256": sha256_file(Path(files["base"])), **gs.file_stamp(files["base"])}}
    require(verified["base"]["sha256"] == cfg["base"]["gguf_sha256"], "GRADER-BASE: base GGUF sha256 differs")
    if adapter is not None:
        got = sha256_file(Path(files["lora"]))
        require(got == row["gguf_sha256"], f"GRADER-ADAPTER: {adapter} GGUF sha256 differs from its row")
        verified["lora"] = {"sha256": got, **gs.file_stamp(files["lora"])}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    arm = adapter or "base"
    n = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] + 1
    run_id = f"{n:03d}-{stamp}-{arm}" + (f"-{label}" if label else "")
    require(st.get(db, "runs", run_id=run_id) is None, f"HG-STATE: run {run_id} exists")
    if reverse:
        pairs = st.rows(db, "reverse_pairs", "split = 'heldout'")
        require(pairs, "GRADER-STAGE-TWO: no sealed reverse held-out pairs")
        sets = ["reverse_heldout"]
        hops = hops or 2
    else:
        require(sets, "GRADER-PASS: a run needs sample sets")
        # before anything is written: a misspelt set made a run with no row, or a shorter run than asked
        carried = {name for r in st.rows(db, "samples") for name in r["set"].split(",")}
        require(set(sets) <= carried,
                f"GRADER-PASS: no row of the sample is in the set {', '.join(sorted(set(sets) - carried))}")
        hops = hops or cfg["forward"]["hops"]
    columns = st.column_order(hops)
    if reverse:
        columns = columns[1:]
    s = cfg["server"]
    decode = {"engine": cfg["engine"], "base_sha256": cfg["base"]["gguf_sha256"],
              "server_version": s["version"], "build_caveat": cfg["build_caveat"],
              "flags": s["flags"] + (s["cache_on_flags"] if cache else s["cache_off_flags"]),
              "context": s["context"], "seed": s["seed"], "cache": cache, "decode": cfg["decode"],
              "columns": columns, "reverse": reverse, "verified": verified,
              "gpu_bus": env("WEAVER_TRAIN_GRADER_GPU_BUS"), "only": only, "code": code_identity(cfg)}
    prompts = {name: cfg["prompts"][name] for name in ("to_ste", "to_english", "grade")}
    st.insert(db, "runs", {"run_id": run_id, "adapter": adapter, "sets": sets, "hops": hops,
                           "prompts": prompts, "decode": decode, "started_at": now(), "ended_at": None,
                           "status": "open"})
    if reverse:
        for p in pairs:
            if only and p["row_id"] not in only:
                continue
            st.insert(db, "bounce", {"bounce_id": f"{run_id}/{p['row_id']}", "run_id": run_id,
                                     "row_id": p["row_id"], "a": p["english"], "b": p["ste"],
                                     "finish": {"b": {"source": "reverse_pairs", "pair_id": p["pair_id"]}},
                                     "checks": {}})
    else:
        for r in st.rows(db, "samples"):
            if set(r["set"].split(",")) & set(sets) and (not only or r["row_id"] in only):
                st.insert(db, "bounce", {"bounce_id": f"{run_id}/{r['row_id']}", "run_id": run_id,
                                         "row_id": r["row_id"], "a": r["a_text"], "finish": {}, "checks": {}})
    return run_id


def prompt_for(column: str) -> str:
    """B, D, E2, ... are STE (to_ste); C, E1, E3, ... are English (to_english)."""
    return "to_ste" if gc.is_ste_column(column) else "to_english"


def input_of(r: dict, column: str) -> str:
    order = st.column_order(st.MAX_HOPS)
    i = order.index(column)
    return r["a"] if i == 0 else st.column_value(r, order[i - 1])


def budget(cfg: dict, text: str) -> int:
    d = cfg["decode"]
    return min(d["budget_cap"], len(text) // 2 + d["budget_base"])


def set_column(db, r: dict, column: str, text: str) -> None:
    if column in ("b", "c", "d"):
        st.update(db, "bounce", {"bounce_id": r["bounce_id"]}, {column: text})
        return
    hop = int(column[1:])
    e = list(r["e"] or [])
    require(len(e) == hop - 1, f"GRADER-PASS: {r['bounce_id']} column {column} out of order")
    st.update(db, "bounce", {"bounce_id": r["bounce_id"]}, {"e": e + [text]})


def next_pass(db, run: dict) -> tuple[str, list[dict]] | None:
    for column in run["decode"]["columns"]:
        todo = st.pass_todo(db, run["run_id"], column)
        if todo:
            return column, todo
    todo = [r for r in st.rows(db, "bounce", "run_id = ?", (run["run_id"],)) if r["grade_ac"] is None]
    if todo:
        return "grade", todo
    return None


def start_server(db, cfg: dict, run: dict, arm: str | None, log: Path) -> gs.Server:
    files = arm_files(db, cfg, arm)
    v = run["decode"]["verified"]
    require(gs.file_stamp(files["base"]) == {"size": v["base"]["size"], "mtime_ns": v["base"]["mtime_ns"]},
            "GRADER-BASE: the base GGUF changed since the run verified it")
    lora = None
    if arm is not None:
        require(arm == run["adapter"], "HG-SERVER: a server serves only its run's arm")
        require(gs.file_stamp(files["lora"]) == {"size": v["lora"]["size"], "mtime_ns": v["lora"]["mtime_ns"]},
                "GRADER-ADAPTER: the adapter GGUF changed since the run verified it")
        lora = Path(files["lora"])
    return gs.Server(cfg, server_binary(cfg), Path(files["base"]), lora, run["decode"]["gpu_bus"], log,
                     run["decode"]["cache"])


def abandon(db, run_id: str, reason: str) -> dict:
    """Mark an unfinished run abandoned, with the reason. It is never resumed, picked or reviewed."""
    st.verify_sealed(db)
    run = st.get(db, "runs", run_id=run_id)
    require(run is not None, f"HG-STATE: no run {run_id}")
    require(run["status"] in ("open", "running"), f"HG-STATE: run {run_id} is {run['status']}")
    require(reason.strip(), "HG-STATE: give the reason")
    rec = {"run_id": run_id, "reason": reason.strip(), "status_before": run["status"], "at": now()}
    db.execute("BEGIN")
    st.update(db, "runs", {"run_id": run_id}, {"status": "abandoned", "ended_at": rec["at"]})
    st.put_result(db, f"abandoned:{run_id}", rec)
    db.execute("COMMIT")
    return rec


def step(db, cfg: dict, run_id: str, *, rows: int | None, logdir: Path) -> dict:
    """One turn: the next pass of the run (or ROWS rows of it), on a fresh server."""
    st.verify_sealed(db)
    run = st.get(db, "runs", run_id=run_id)
    require(run is not None, f"HG-STATE: no run {run_id}")
    require(run["status"] in ("open", "running"), f"HG-STATE: run {run_id} is {run['status']}")
    nxt = next_pass(db, run)
    if nxt is None:
        finish_run(db, run)
        return {"run_id": run_id, "pass": None, "status": "completed"}
    column, todo = nxt
    todo = todo[:rows] if rows else todo
    st.update(db, "runs", {"run_id": run_id}, {"status": "running"})
    prompts = {r["name"]: r["text"] for r in st.rows(db, "prompts")}
    for name, digest in run["prompts"].items():
        require(sha256_text(prompts[name]) == digest, f"HG-PROMPTS: {name} changed")
    code = require_same_code(cfg, run)
    log = logdir / f"{run_id}.server.log"
    t0 = time.time()
    if column == "grade":
        done = grade_pass(db, cfg, run, todo, prompts["grade"], log)
    else:
        done = translate_pass(db, cfg, run, column, todo, prompts[prompt_for(column)], log)
    out = {"run_id": run_id, "pass": column, "rows": done, "seconds": round(time.time() - t0, 1),
           "commit": code["commit"]}
    if next_pass(db, st.get(db, "runs", run_id=run_id)) is None:
        finish_run(db, st.get(db, "runs", run_id=run_id))
        out["status"] = "completed"
    return out


def translate_pass(db, cfg: dict, run: dict, column: str, todo: list[dict], system: str, log: Path) -> int:
    lex = ste_check.Lexicon.load()
    examples = checker_bundle(cfg)["examples"]
    limits = (cfg["checks"]["limit_instruction"], cfg["checks"]["limit_description"])
    done = 0
    with start_server(db, cfg, run, run["adapter"], log) as srv:
        server_facts(db, run["run_id"], column, srv.start_facts)
        for r in todo:
            source = input_of(r, column)
            res = srv.call(system, "<<<TEXT\n" + source + "\nTEXT>>>", budget(cfg, source))
            text = res.pop("text", "")
            fin = dict(r["finish"] or {})
            fin[column] = res
            checks = dict(r["checks"] or {})
            if res["failed"]:
                checks[column] = {"ok": False, "failed": ["finish"], "passed": []}
            else:
                checks[column] = gc.run_checks(column, text, r["a"], source, lex, examples, limits)
            db.execute("BEGIN")
            set_column(db, r, column, text)
            st.update(db, "bounce", {"bounce_id": r["bounce_id"]}, {"finish": fin, "checks": checks})
            db.execute("COMMIT")
            done += 1
    return done


def parse_grade(text: str) -> dict:
    """HG-GRADE: VERDICT, DRIFT and REASON lines, or unparsed."""
    verdicts = {"faithful", "minor drift", "meaning changed", "data altered"}
    drifts = {"omission", "addition", "changed fact", "changed intent", "data altered", "none"}
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    got = {}
    for ln in lines:
        key, _, val = ln.partition(":")
        got[key.strip().upper()] = val.strip()
    verdict = got.get("VERDICT", "").lower().strip("<> .")
    drift = got.get("DRIFT", "").lower().strip("<> .")
    reason = got.get("REASON", "")
    if len(lines) != 3 or verdict not in verdicts or drift not in drifts or not reason:
        return {"verdict": "unparsed", "drift": None, "reason": None}
    return {"verdict": verdict, "drift": drift, "reason": reason}


def grade_pass(db, cfg: dict, run: dict, todo: list[dict], system: str, log: Path) -> int:
    """GRADER-GRADE: A against C on the base, then B against D, settle and gap without a model."""
    done = 0
    callable_rows = [r for r in todo if r["c"] is not None and not ((r["finish"] or {}).get("c") or {}).get("failed")]
    skipped = [r for r in todo if r not in callable_rows]
    for r in skipped:
        mechanical(db, run, r, {"verdict": "skipped", "drift": None, "reason": None}, None)
        done += 1
    if not callable_rows:
        return done
    with start_server(db, cfg, run, None, log) as srv:
        server_facts(db, run["run_id"], "grade", srv.start_facts)
        for r in callable_rows:
            user = "<<<A\n" + r["a"] + "\nA>>>\n\n<<<C\n" + r["c"] + "\nC>>>"
            res = srv.call(system, user, cfg["decode"]["grade_budget"])
            text = res.pop("text", "")
            grade = {"verdict": "unparsed", "drift": None, "reason": None} if res["failed"] else parse_grade(text)
            mechanical(db, run, r, grade, {**res, "raw": text})
            done += 1
    return done


def mechanical(db, run: dict, r: dict, grade: dict, call: dict | None) -> None:
    fin = dict(r["finish"] or {})
    fin["grade"] = {"drift": grade["drift"], "call": call}
    ok = lambda col: (st.column_value(r, col) is not None and  # noqa: E731
                      not ((r["finish"] or {}).get(col) or {}).get("failed"))
    bd = gc.compare(r["b"], r["d"]) if ok("b") and ok("d") else None
    ste_cols = [st.column_value(r, c) if ok(c) else None
                for c in st.column_order(st.MAX_HOPS) if gc.is_ste_column(c)]
    settle = gc.settle(ste_cols)
    gap = bool(bd and bd["match"] and grade["verdict"] in ("minor drift", "meaning changed", "data altered"))
    db.execute("BEGIN")
    st.update(db, "bounce", {"bounce_id": r["bounce_id"]},
              {"grade_ac": grade["verdict"], "grade_ac_reason": grade["reason"], "grade_bd": bd,
               "settle": settle, "gap": gap, "finish": fin})
    db.execute("COMMIT")


def server_facts(db, run_id: str, column: str, facts: dict) -> None:
    key = f"server:{run_id}"
    rec = st.result(db, key) or []
    st.put_result(db, key, rec + [{"pass": column, "at": now(), **facts}])


def finish_run(db, run: dict) -> None:
    if run["status"] != "completed":
        st.update(db, "runs", {"run_id": run["run_id"]}, {"status": "completed", "ended_at": now()})


# ------------------------------------------------------------------ picks and reverse data
def heldout_rows(db) -> set[str]:
    return {r["row_id"] for r in st.rows(db, "samples") if "heldout" in r["set"].split(",")}


def accepted_count(db, run_id: str, row_ids: set[str]) -> int:
    return sum(gc.accepted((r["checks"] or {}).get("b")) for r in st.rows(db, "bounce", "run_id = ?", (run_id,))
               if r["row_id"] in row_ids)


def counts_as_forward(run: dict) -> bool:
    """The one rule of both picks for a forward run: completed, over heldout, and no smoke run."""
    return (run["status"] == "completed" and not run["decode"]["reverse"] and "heldout" in run["sets"]
            and not run["decode"].get("only"))


def forward_runs(db) -> list[dict]:
    return [r for r in st.rows(db, "runs") if counts_as_forward(r)]


def pick_forward(db, cfg: dict) -> dict:
    """GRADER-STAGE-FORWARD: the most accepted B on heldout among the new forward epochs; a tie goes
    to the earlier epoch."""
    require(st.result(db, "sealed:reverse_pairs") is None,
            "GRADER-STAGE-FORWARD: the reverse pairs are sealed on the current pick")
    held = heldout_rows(db)
    old = cfg["forward"]["old_adapter"]
    st.require_comparable(forward_runs(db), "GRADER-STAGE-FORWARD")
    cands = []
    for run in forward_runs(db):
        a = run["adapter"] and st.get(db, "adapters", name=run["adapter"])
        if not a or a["name"] == old or a["stage"] != "forward":
            continue
        cands.append({"run_id": run["run_id"], "adapter": a["name"], "epoch": a["epoch"],
                      "accepted": accepted_count(db, run["run_id"], held)})
    require(cands, "GRADER-STAGE-FORWARD: no completed forward epoch runs")
    epochs = [c["epoch"] for c in cands]
    require(len(epochs) == len(set(epochs)), "GRADER-STAGE-FORWARD: an epoch has two runs")
    best = sorted(cands, key=lambda c: (-c["accepted"], c["epoch"]))[0]
    rec = {"pick": best, "candidates": cands, "at": now()}
    st.put_result(db, "forward_pick", rec)
    return rec


def pick_stage_two(db, cfg: dict) -> dict:
    """GRADER-STAGE-TWO: one epoch for both directions, by accepted forward B on heldout plus reverse C
    passing checks 2 to 5; a tie goes to the earlier epoch."""
    held = heldout_rows(db)
    # a forward run on another set than heldout is no forward run of an epoch: its accepted held-out rows are 0
    runs = [r for r in st.rows(db, "runs") if r["status"] == "completed" and r["adapter"]
            and not r["decode"].get("only") and (r["decode"]["reverse"] or counts_as_forward(r))]
    cands = {}
    for run in runs:
        a = st.get(db, "adapters", name=run["adapter"])
        if a["stage"] != "stage_two":
            continue
        c = cands.setdefault(a["name"], {"adapter": a["name"], "epoch": a["epoch"]})
        key = "reverse_run" if run["decode"]["reverse"] else "forward_run"
        require(key not in c, f"GRADER-STAGE-TWO: {a['name']} has two {key}s")
        c[key] = run["run_id"]
    st.require_comparable([r for r in runs if r["adapter"] in cands], "GRADER-STAGE-TWO")
    for c in cands.values():
        require("forward_run" in c and "reverse_run" in c, f"GRADER-STAGE-TWO: {c['adapter']} lacks a run")
        c["forward_accepted"] = accepted_count(db, c["forward_run"], held)
        c["reverse_checks"] = sum(gc.checks_2_to_5((r["checks"] or {}).get("c"))
                                  for r in st.rows(db, "bounce", "run_id = ?", (c["reverse_run"],)))
        c["score"] = c["forward_accepted"] + c["reverse_checks"]
    require(cands, "GRADER-STAGE-TWO: no stage-two epochs with both runs")
    best = sorted(cands.values(), key=lambda c: (-c["score"], c["epoch"]))[0]
    rec = {"pick": best, "candidates": sorted(cands.values(), key=lambda c: c["epoch"]), "at": now()}
    st.put_result(db, "stage_two_pick", rec)
    return rec


def reverse_pairs(db, cfg: dict, run_id: str) -> dict:
    """GRADER-REVERSE-DATA: pairs from the picked epoch's reverse_pool run, split and sealed."""
    require(st.result(db, "sealed:reverse_pairs") is None, "GRADER-REVERSE-DATA: reverse_pairs is sealed")
    pick = st.result(db, "forward_pick")
    run = st.get(db, "runs", run_id=run_id)
    require(pick and run and run["adapter"] == pick["pick"]["adapter"],
            "GRADER-REVERSE-DATA: the run is not the picked forward epoch's")
    require(run["status"] == "completed" and run["sets"] == ["reverse_pool"] and not run["decode"].get("only"),
            "GRADER-REVERSE-DATA: the run must be a completed reverse_pool run")
    samples = {r["row_id"]: r for r in st.rows(db, "samples")}
    held_uuids = {r["uuid"] for r in samples.values() if "heldout" in r["set"].split(",")}
    kept, left = [], []
    for r in st.rows(db, "bounce", "run_id = ?", (run_id,)):
        s = samples[r["row_id"]]
        reasons = []
        if not gc.accepted((r["checks"] or {}).get("b")):
            reasons.append("b_not_accepted")
        if not gc.checks_2_to_5((r["checks"] or {}).get("c")):
            reasons.append("c_checks_2_to_5")
        if r["grade_ac"] not in ("faithful", "minor drift"):
            reasons.append(f"grade_{r['grade_ac']}")
        if s["uuid"] in held_uuids:  # GRADER-DISJOINT, by UUID
            reasons.append("heldout_uuid")
        if reasons:
            left.append({"row_id": r["row_id"], "reasons": reasons})
        else:
            kept.append((r, s))
    require(not any(s["uuid"] in held_uuids for _, s in kept), "GRADER-DISJOINT: a heldout UUID would be sealed")
    n = cfg["reverse"]["heldout_count"]
    require(len(kept) > n, f"GRADER-REVERSE-DATA: {len(kept)} pairs, need more than {n}")
    held_ids = st.balanced_sample([(s["length_bin"], r["row_id"]) for r, s in kept], n, cfg["reverse"]["split_seed"])
    for r, s in kept:
        st.insert(db, "reverse_pairs", {"pair_id": f"p-{r['row_id']}", "row_id": r["row_id"], "uuid": s["uuid"],
                                        "ste": r["b"], "english": r["a"], "bounce_id": r["bounce_id"],
                                        "split": "heldout" if r["row_id"] in held_ids else "training"})
    bins = sorted({s["length_bin"] for _, s in kept})
    rec = {"run_id": run_id, "seed": cfg["reverse"]["split_seed"], "bins": bins,
           "heldout_ids": sorted(held_ids), "training_ids": sorted(r["row_id"] for r, _ in kept
                                                                    if r["row_id"] not in held_ids),
           "left_out": left, "at": now()}
    st.put_result(db, "reverse_record", rec)
    rec["sealed"] = st.seal(db, "reverse_pairs")
    return rec


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    import grader_report
    import grader_review

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("init", "install", "handover", "new-run", "step", "run", "pick-forward", "pick-stage-two", "reverse-pairs",
                 "review-out", "review-in", "report", "status", "abandon"):
        p = sub.add_parser(name)
        p.add_argument("--db", required=True, type=Path)
        if name in ("install", "handover"):
            p.add_argument("--handover", required=True, type=Path)
        if name == "new-run":
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--adapter")
            g.add_argument("--base", action="store_true")
            p.add_argument("--sets", default=",".join(load_config()["forward"]["sets"]))
            p.add_argument("--hops", type=int, default=0)
            p.add_argument("--reverse", action="store_true")
            p.add_argument("--cache", action="store_true", help="keep the prompt cache on (off by default)")
            p.add_argument("--label")
            p.add_argument("--only", default="", help="comma-separated row IDs, for a smoke run")
        if name in ("step", "run"):
            p.add_argument("--run", required=True)
            p.add_argument("--rows", type=int)
            p.add_argument("--logdir", type=Path)
        if name == "reverse-pairs":
            p.add_argument("--run", required=True)
        if name == "abandon":
            p.add_argument("--run", required=True)
            p.add_argument("--reason", required=True)
        if name == "review-out":
            p.add_argument("--kind", required=True, choices=grader_review.KINDS)
            p.add_argument("--csv", required=True, type=Path)
            p.add_argument("--runs", default="")
        if name == "review-in":
            p.add_argument("--csv", required=True, type=Path)
        if name == "report":
            p.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    cfg = load_config()
    db = st.connect(a.db, create=a.cmd == "init")
    if a.cmd == "init":
        print(json.dumps({"db": str(a.db), "tables": list(st.TABLES)}))
    elif a.cmd == "install":
        print(json.dumps(install(db, cfg, a.handover), indent=1))
    elif a.cmd == "handover":
        print(json.dumps(add_handover(db, cfg, a.handover), indent=1))
    elif a.cmd == "new-run":
        print(new_run(db, cfg, adapter=None if a.base else a.adapter,
                      sets=[s for s in a.sets.split(",") if s], hops=a.hops, reverse=a.reverse,
                      cache=a.cache, label=a.label, only=[x for x in a.only.split(",") if x] or None))
    elif a.cmd in ("step", "run"):
        logdir = a.logdir or a.db.resolve().parent / "logs"
        while True:
            out = step(db, cfg, a.run, rows=a.rows, logdir=logdir)
            print(json.dumps(out), flush=True)
            if a.cmd == "step" or out.get("status") == "completed":
                break
    elif a.cmd == "pick-forward":
        print(json.dumps(pick_forward(db, cfg), indent=1))
    elif a.cmd == "pick-stage-two":
        print(json.dumps(pick_stage_two(db, cfg), indent=1))
    elif a.cmd == "reverse-pairs":
        rec = reverse_pairs(db, cfg, a.run)
        print(json.dumps({k: rec[k] for k in ("run_id", "seed", "bins", "sealed")} |
                         {"heldout": len(rec["heldout_ids"]), "training": len(rec["training_ids"]),
                          "left_out": len(rec["left_out"])}, indent=1))
    elif a.cmd == "review-out":
        print(json.dumps(grader_review.review_out(db, cfg, a.kind, a.csv,
                                                  [r for r in a.runs.split(",") if r]), indent=1))
    elif a.cmd == "review-in":
        print(json.dumps(grader_review.review_in(db, cfg, a.csv), indent=1))
    elif a.cmd == "report":
        text = grader_report.report(db, cfg)
        if a.out:
            a.out.write_text(text, encoding="utf-8")
        print(text)
    elif a.cmd == "abandon":
        print(json.dumps(abandon(db, a.run, a.reason), indent=1))
    elif a.cmd == "status":
        print(json.dumps(grader_report.status(db), indent=1))
    return 0


if __name__ == "__main__":
    from grader_review import ReviewError
    try:
        sys.exit(main())
    except (GraderError, st.StateError, gs.ServerError, ReviewError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
