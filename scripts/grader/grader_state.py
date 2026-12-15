"""HG-STATE: the grader's SQLite state, with the Spec's tables, columns and queries.

GRADER-STATE, GRADER-TABLES and GRADER-QUERIES in docs/grader-agent-Spec.md name every table,
column and query. JSON columns hold JSON text. Boolean columns hold 0 or 1.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from pathlib import Path

# GRADER-TABLES: name -> (key columns, [(column, type)], kind)
TABLES: dict[str, tuple[tuple[str, ...], list[tuple[str, str]], str]] = {
    "ste_words": (("word",), [("word", "text"), ("part", "text"), ("status", "text"),
                              ("note", "text")], "in"),
    "risky_words": (("word",), [("word", "text"), ("ste_verbs", "json"), ("rows", "json"),
                                ("count", "integer"), ("source", "text"), ("confirmed_by", "text"),
                                ("confirmed_at", "text")], "out"),
    "prompts": (("name",), [("name", "text"), ("sha256", "text"), ("text", "text")], "in"),
    "adapters": (("name",), [("name", "text"), ("gguf_sha256", "text"), ("peft_tree", "text"),
                             ("run_tree", "text"), ("epoch", "integer"), ("stage", "text"),
                             ("base_sha256", "text")], "in"),
    "samples": (("row_id",), [("row_id", "text"), ("set", "text"), ("kind", "text"),
                              ("uuid", "text"), ("a_text", "text"), ("code_map", "json"),
                              ("length_bin", "integer")], "in"),
    "runs": (("run_id",), [("run_id", "text"), ("adapter", "text"), ("sets", "json"),
                           ("hops", "integer"), ("prompts", "json"), ("decode", "json"),
                           ("started_at", "text"), ("ended_at", "text"), ("status", "text")], "out"),
    "bounce": (("bounce_id",), [("bounce_id", "text"), ("run_id", "text"), ("row_id", "text"),
                                ("a", "text"), ("b", "text"), ("c", "text"), ("d", "text"),
                                ("e", "json"), ("finish", "json"), ("checks", "json"),
                                ("grade_ac", "text"), ("grade_ac_reason", "text"),
                                ("grade_bd", "json"), ("settle", "text"), ("gap", "boolean")], "out"),
    "review_items": (("item_id",), [("item_id", "text"), ("kind", "text"), ("texts", "json"),
                                    ("marks", "json"), ("agent_grade", "json")], "out"),
    "review_key": (("item_id",), [("item_id", "text"), ("bounce_id", "text"), ("arm", "text"),
                                  ("epoch", "integer")], "out"),
    "verdicts": (("verdict_id",), [("verdict_id", "text"), ("item_id", "text"), ("verdict", "text"),
                                   ("reason", "text"), ("note", "text"), ("at", "text")], "out"),
    "reverse_pairs": (("pair_id",), [("pair_id", "text"), ("row_id", "text"), ("uuid", "text"),
                                     ("ste", "text"), ("english", "text"), ("bounce_id", "text"),
                                     ("split", "text")], "out"),
    "results": (("name",), [("name", "text"), ("value", "json")], "out"),
}
INPUT_TABLES = [name for name, (_, _, kind) in TABLES.items() if kind == "in"]
SQL_TYPE = {"text": "TEXT", "integer": "INTEGER", "boolean": "INTEGER", "json": "TEXT"}
JSON_COLUMNS = {(t, c) for t, (_, cols, _) in TABLES.items() for c, ty in cols if ty == "json"}


class StateError(RuntimeError):
    pass


def require(cond, message: str) -> None:
    if not cond:
        raise StateError(message)


def connect(path: Path, *, create: bool = False) -> sqlite3.Connection:
    path = Path(path)
    require(create or path.exists(), f"HG-STATE: no state file at {path}")
    db = sqlite3.connect(path, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA journal_mode = WAL")
    if create:
        for name, (key, cols, _) in TABLES.items():
            body = ", ".join(f'"{c}" {SQL_TYPE[t]}' for c, t in cols)
            db.execute(f'CREATE TABLE IF NOT EXISTS "{name}" ({body}, PRIMARY KEY ({", ".join(key)}))')
    return db


def dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def encode(table: str, row: dict) -> dict:
    out = {}
    for col, ty in TABLES[table][1]:
        v = row.get(col)
        if ty == "json" and v is not None:
            v = dump(v)
        elif ty == "boolean" and v is not None:
            v = int(bool(v))
        out[col] = v
    return out


def decode(table: str, row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    out = dict(row)
    for col, ty in TABLES[table][1]:
        if ty == "json" and out.get(col) is not None:
            out[col] = json.loads(out[col])
        elif ty == "boolean" and out.get(col) is not None:
            out[col] = bool(out[col])
    return out


def insert(db, table: str, row: dict) -> None:
    cols = [c for c, _ in TABLES[table][1]]
    unknown = set(row) - set(cols)
    require(not unknown, f"GRADER-TABLES: {table} has no column {sorted(unknown)}")
    enc = encode(table, row)
    db.execute(f'INSERT INTO "{table}" ({", ".join(chr(34) + c + chr(34) for c in cols)}) '
               f'VALUES ({", ".join("?" for _ in cols)})', [enc[c] for c in cols])


def update(db, table: str, key: dict, values: dict) -> None:
    cols = {c for c, _ in TABLES[table][1]}
    require(set(values) <= cols, f"GRADER-TABLES: {table} has no column {sorted(set(values) - cols)}")
    enc = {c: v for c, v in encode(table, {**values}).items() if c in values}
    sets = ", ".join(f'"{c}" = ?' for c in enc)
    where = " AND ".join(f'"{c}" = ?' for c in key)
    cur = db.execute(f'UPDATE "{table}" SET {sets} WHERE {where}', [*enc.values(), *key.values()])
    require(cur.rowcount == 1, f"HG-STATE: {table} {key} not found")


def rows(db, table: str, where: str = "", args=()) -> list[dict]:
    key = ", ".join(f'"{c}"' for c in TABLES[table][0])
    sql = f'SELECT * FROM "{table}"' + (f" WHERE {where}" if where else "") + f" ORDER BY {key}"
    return [decode(table, r) for r in db.execute(sql, args)]


def get(db, table: str, **key) -> dict | None:
    where = " AND ".join(f'"{c}" = ?' for c in key)
    return decode(table, db.execute(f'SELECT * FROM "{table}" WHERE {where}', list(key.values())).fetchone())


def content_sha256(db, table: str) -> str:
    """HG-STATE: the sha256 of a table's content, one canonical JSON line per row in key order."""
    h = hashlib.sha256()
    for r in rows(db, table):
        h.update(dump(r).encode("utf-8") + b"\n")
    return h.hexdigest()


def put_result(db, name: str, value) -> None:
    db.execute('INSERT INTO "results" (name, value) VALUES (?, ?) '
               'ON CONFLICT(name) DO UPDATE SET value = excluded.value', (name, dump(value)))


def result(db, name: str):
    r = get(db, "results", name=name)
    return None if r is None else r["value"]


def seal(db, table: str) -> dict:
    """Record a table's content hash under install:<table> or sealed:<table>."""
    kind = TABLES[table][2]
    value = {"sha256": content_sha256(db, table),
             "rows": db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]}
    put_result(db, ("install:" if kind == "in" else "sealed:") + table, value)
    return value


def verify_sealed(db) -> dict:
    """HG-STATE: every turn checks each installed or sealed table against its recorded hash."""
    checked = {}
    for name, (_, _, kind) in TABLES.items():
        rec = result(db, ("install:" if kind == "in" else "sealed:") + name)
        if rec is None:
            continue
        now = content_sha256(db, name)
        require(now == rec["sha256"], f"HG-STATE: {name} changed since it was installed or sealed")
        checked[name] = now
    return checked


# ------------------------------------------------------------------ GRADER-QUERIES
MAX_HOPS = 24


def pass_todo(db, run_id: str, column: str) -> list[dict]:
    """Rows of a run whose COLUMN is still empty and whose earlier columns did not fail."""
    out = []
    for r in rows(db, "bounce", "run_id = ?", (run_id,)):
        if column_value(r, column) is not None or failed_before(r, column):
            continue
        out.append(r)
    return out


def column_value(r: dict, column: str):
    if column in ("b", "c", "d"):
        return r[column]
    hop = int(column[1:])  # e1, e2, ...: bounce.e holds later hops in order
    e = r["e"] or []
    return e[hop - 1] if len(e) >= hop else None


def failed_before(r: dict, column: str) -> bool:
    finish = r["finish"] or {}
    order = column_order(MAX_HOPS)
    for col in order[:order.index(column)]:
        if (finish.get(col) or {}).get("failed"):
            return True
    return False


def column_order(hops: int) -> list[str]:
    """The translation columns of a run, in pass order: B, C, D, then E1, E2, ... in bounce.e."""
    require(1 <= hops <= MAX_HOPS, f"GRADER-PASS: hops must be 1 to {MAX_HOPS}")
    cols = ["b", "c", "d"] + [f"e{i}" for i in range(1, MAX_HOPS - 2)]
    return cols[:hops]


def next_ungraded(db) -> dict | None:
    """The first review item, in the fixed shuffled order (opaque ID order), with no verdict."""
    r = db.execute('SELECT * FROM review_items WHERE item_id NOT IN (SELECT item_id FROM verdicts) '
                   "ORDER BY item_id LIMIT 1").fetchone()
    return decode("review_items", r)


def latest_verdicts(db) -> dict[str, dict]:
    out = {}
    for r in db.execute("SELECT * FROM verdicts ORDER BY at, verdict_id"):
        out[r["item_id"]] = dict(r)
    return out


def item_after_verdict(db, item_id: str) -> dict | None:
    """One item's marks and agent grade; nothing until that item has a verdict."""
    if item_id not in latest_verdicts(db):
        return None
    r = get(db, "review_items", item_id=item_id)
    return None if r is None else {"item_id": item_id, "marks": r["marks"], "agent_grade": r["agent_grade"]}


def progress(db) -> dict[str, dict]:
    latest = latest_verdicts(db)
    out: dict[str, dict] = {}
    for r in rows(db, "review_items"):
        p = out.setdefault(r["kind"], {"graded": 0, "total": 0})
        p["total"] += 1
        p["graded"] += r["item_id"] in latest
    return out


def grading_closed(db, kind: str | None = None) -> bool:
    p = progress(db)
    kinds = [kind] if kind else list(p)
    return bool(kinds) and all(k in p and p[k]["graded"] == p[k]["total"] for k in kinds)


def arm_counts(db, kind: str) -> dict[str, dict]:
    """Accepted, Correct and Incorrect counts per arm, through review_key; only after grading closes."""
    require(grading_closed(db, kind), f"GRADER-VERDICT: grading of {kind} is still open")
    latest = latest_verdicts(db)
    out: dict[str, dict] = {}
    for item in rows(db, "review_items", "kind = ?", (kind,)):
        key = get(db, "review_key", item_id=item["item_id"])
        v = latest[item["item_id"]]
        reasons = [x for x in (v["reason"] or "").split(";") if x]
        c = out.setdefault(key["arm"], {"items": 0, "correct": 0, "incorrect": 0,
                                        "incorrect_counted": 0, "minor_drift_only": 0, "source_fault": 0})
        c["items"] += 1
        if v["verdict"] == "correct":
            c["correct"] += 1
            continue
        c["incorrect"] += 1
        if "STE source lost meaning" in reasons:
            c["source_fault"] += 1
        if reasons == ["minor drift"]:
            c["minor_drift_only"] += 1
        else:
            c["incorrect_counted"] += 1
    return out


def gaps(db, run_id: str | None = None) -> list[dict]:
    where, args = ("gap = 1 AND run_id = ?", (run_id,)) if run_id else ("gap = 1", ())
    return [{"bounce_id": r["bounce_id"], "a": r["a"], "b": r["b"],
             "words": (r["grade_bd"] or {}).get("removed", []) + (r["grade_bd"] or {}).get("added", [])}
            for r in rows(db, "bounce", where, args)]


def agreement(db, kind: str = "agree", minor_drift: str = "incorrect") -> dict:
    """GRADER-AGREE: agent grade against the person's verdict, as a 2x2 table and the share that agree.

    The agent's "faithful" counts as Correct; "meaning changed" and "data altered" as Incorrect.
    MINOR_DRIFT says on which side the agent's "minor drift" falls: the operator's call, so the
    report gives both until he picks. An unparsed grade is counted apart.
    """
    require(minor_drift in ("correct", "incorrect"), "GRADER-AGREE: minor drift counts as correct or incorrect")
    latest = latest_verdicts(db)
    table = {"agent_correct": {"correct": 0, "incorrect": 0},
             "agent_incorrect": {"correct": 0, "incorrect": 0}}
    by_verdict: dict[str, dict] = {}
    unparsed = 0
    for item in rows(db, "review_items", "kind = ?", (kind,)):
        v = latest.get(item["item_id"])
        if v is None:
            continue
        grade = (item["agent_grade"] or {}).get("verdict")
        if grade in (None, "unparsed", "skipped"):
            unparsed += 1
            continue
        correct = grade == "faithful" or (grade == "minor drift" and minor_drift == "correct")
        side = "agent_correct" if correct else "agent_incorrect"
        table[side][v["verdict"]] += 1
        by_verdict.setdefault(grade, {"correct": 0, "incorrect": 0})[v["verdict"]] += 1
    n = sum(sum(x.values()) for x in table.values())
    agree = table["agent_correct"]["correct"] + table["agent_incorrect"]["incorrect"]
    return {"minor_drift": minor_drift, "table": table, "by_agent_verdict": by_verdict, "n": n, "agree": agree,
            "share": (agree / n) if n else None, "unparsed": unparsed}


def balanced_sample(items: list[tuple], n: int, seed) -> set:
    """N items, balanced across strata (the first element), drawn with a fixed seed.

    Strata are visited in sorted order, round-robin; each stratum is shuffled once.
    """
    rng = random.Random(seed)
    strata: dict = {}
    for key, value in sorted(items, key=lambda x: (str(x[0]), str(x[1]))):
        strata.setdefault(key, []).append(value)
    for key in sorted(strata, key=str):
        rng.shuffle(strata[key])
    picked: list = []
    while len(picked) < n and any(strata.values()):
        for key in sorted(strata, key=str):
            if strata[key] and len(picked) < n:
                picked.append(strata[key].pop(0))
    require(len(picked) == n, f"HG-STATE: too few items: {len(picked)} of {n}")
    return set(picked)


# Finding 7: runs that a pick, a bar or a review batch compares must share these.
COMPARED = ("engine", "base_sha256", "server_version", "flags", "context", "seed", "cache", "decode")


def differences(runs: list[dict]) -> list[str]:
    """The settings in which RUNS differ: the decode settings, the prompts and the code."""
    if len(runs) < 2:
        return []
    key = lambda r: ({k: r["decode"].get(k) for k in COMPARED}, r["prompts"],  # noqa: E731
                     (r["decode"].get("code") or {}).get("files"))
    first = key(runs[0])
    out = set()
    for r in runs[1:]:
        k = key(r)
        out |= {name for name in COMPARED if k[0][name] != first[0][name]}
        if k[1] != first[1]:
            out.add("prompts")
        if k[2] != first[2]:
            out.add("code")
    return sorted(out)


def require_comparable(runs: list[dict], clause: str) -> None:
    diff = differences(runs)
    require(not diff, f"{clause}: the runs compared differ in {diff}")
