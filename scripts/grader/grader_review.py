"""HG-REVIEW: the hand checks in plain CSV files (GRADER-AGREE, GRADER-REVIEW, GRADER-BLIND, GRADER-VERDICT).

review-out writes one batch of items with opaque IDs, in their fixed shuffled order, with the
agent's grade and the marks left out. review-in appends each filled row to verdicts.
The files hold sample text: they stay on the machine and never enter the repository.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import os
from datetime import datetime, timezone
from pathlib import Path

import grader_checks as gc
import grader_state as st

KINDS = ("forward", "forward_final", "reverse", "agree")
HEADER = ["item_id", "kind", "label_1", "text_1", "label_2", "text_2", "label_3", "text_3",
          "verdict", "reasons", "note"]
REPO = Path(__file__).resolve().parents[2]


class ReviewError(RuntimeError):
    pass


def require(cond, message: str) -> None:
    if not cond:
        raise ReviewError(message)


def outside_repo(path: Path) -> None:
    require(not Path(path).resolve().is_relative_to(REPO), "HG-REVIEW: review files stay outside the repository")


def held_ids(db) -> set[str]:
    return {r["row_id"] for r in st.rows(db, "samples") if "heldout" in r["set"].split(",")}


def select(db, cfg: dict, kind: str, run_ids: list[str]) -> list[tuple[dict, dict, list]]:
    """(bounce row, run, texts) per item of the batch."""
    runs = [st.get(db, "runs", run_id=r) for r in run_ids]
    require(runs and all(r is not None and r["status"] == "completed" for r in runs),
            "HG-REVIEW: every run must exist and be completed")
    require(not any(r["decode"].get("only") for r in runs), "HG-REVIEW: a smoke run is never reviewed")
    st.require_comparable(runs, "HG-REVIEW")
    out = []
    if kind in ("forward", "forward_final"):
        held = held_ids(db)
        for run in runs:
            require(not run["decode"]["reverse"], "HG-REVIEW: a forward batch takes forward runs")
            for r in st.rows(db, "bounce", "run_id = ?", (run["run_id"],)):
                if r["row_id"] in held and gc.accepted((r["checks"] or {}).get("b")):
                    out.append((r, run, [["A", r["a"]], ["B", r["b"]]]))
    elif kind == "reverse":
        for run in runs:
            require(run["decode"]["reverse"], "HG-REVIEW: a reverse batch takes reverse runs")
            for r in st.rows(db, "bounce", "run_id = ?", (run["run_id"],)):
                out.append((r, run, [["English (known good)", r["a"]], ["STE the model saw", r["b"]],
                                     ["C", r["c"] or ""]]))
    else:  # agree: about 50 graded rows of the run under test, balanced by set and length bin
        require(len(runs) == 1, "GRADER-AGREE: one run under test")
        run = runs[0]
        samples = {s["row_id"]: s for s in st.rows(db, "samples")}
        graded = [r for r in st.rows(db, "bounce", "run_id = ?", (run["run_id"],))
                  if r["grade_ac"] not in (None, "skipped", "unparsed")]
        keys = [((samples[r["row_id"]]["set"].split(",")[0], samples[r["row_id"]]["length_bin"]), r["row_id"])
                for r in graded]
        n = min(cfg["review"]["agree_count"], len(keys))
        chosen = st.balanced_sample(keys, n, cfg["review"]["agree_seed"])
        for r in graded:
            if r["row_id"] in chosen:
                out.append((r, run, [["A", r["a"]], ["C", r["c"]]]))
    return out


def review_out(db, cfg: dict, kind: str, path: Path, run_ids: list[str]) -> dict:
    """Write a batch. The first call names its runs; a later call re-writes the same batch and
    refuses other runs."""
    outside_repo(path)
    st.verify_sealed(db)
    rec = st.result(db, f"review:{kind}")
    if rec is None:
        require(run_ids, "HG-REVIEW: name the runs of a new batch")
        create(db, cfg, kind, run_ids)
        st.put_result(db, f"review:{kind}", {"runs": sorted(run_ids), "at": st_now()})
    else:
        require(not run_ids or sorted(run_ids) == rec["runs"],
                f"HG-REVIEW: the {kind} batch holds runs {rec['runs']}; it cannot take others")
    latest = st.latest_verdicts(db)
    items = st.rows(db, "review_items", "kind = ?", (kind,))
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for it in items:  # opaque ID order is the fixed shuffled order
            cells = []
            for label, text in it["texts"]:
                cells += [label, text]
            cells += [""] * (6 - len(cells))
            v = latest.get(it["item_id"])
            w.writerow([it["item_id"], kind, *cells, v["verdict"] if v else "",
                        (v["reason"] or "") if v else "", (v["note"] or "") if v else ""])
    return {"kind": kind, "items": len(items), "csv": str(path), "progress": st.progress(db).get(kind)}


def st_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def item_secret() -> bytes:
    """Finding 5: the key of the opaque IDs lives in the machine's .env, never in the repository."""
    secret = os.environ.get("WEAVER_TRAIN_GRADER_ITEM_SECRET", "")
    require(len(secret) >= 32, "GRADER-BLIND: WEAVER_TRAIN_GRADER_ITEM_SECRET is not set (32 characters or more)")
    return secret.encode("utf-8")


def item_id_for(secret: bytes, kind: str, bounce_id: str) -> str:
    """An opaque ID keyed by the secret: it does not depend on the order of the runs, and without the
    secret it does not name the arm."""
    return "i" + hmac.new(secret, f"{kind}\0{bounce_id}".encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def create(db, cfg: dict, kind: str, run_ids: list[str]) -> None:
    picked = select(db, cfg, kind, run_ids)
    require(picked, f"HG-REVIEW: no items for {kind}")
    secret = item_secret()
    used = {r["item_id"] for r in st.rows(db, "review_items")}
    target = "b" if kind in ("forward", "forward_final") else "c"
    db.execute("BEGIN")
    for r, run, texts in picked:
        item_id = item_id_for(secret, kind, r["bounce_id"])
        require(item_id not in used, f"GRADER-BLIND: item ID {item_id} drawn twice")
        used.add(item_id)
        adapter = run["adapter"] and st.get(db, "adapters", name=run["adapter"])
        checks = (r["checks"] or {}).get(target) or {}
        st.insert(db, "review_items", {
            "item_id": item_id, "kind": kind, "texts": texts,
            "marks": {"column": target, "passed": checks.get("passed"), "failed": checks.get("failed")},
            "agent_grade": {"verdict": r["grade_ac"], "drift": ((r["finish"] or {}).get("grade") or {}).get("drift"),
                            "reason": r["grade_ac_reason"]}})
        st.insert(db, "review_key", {"item_id": item_id, "bounce_id": r["bounce_id"],
                                     "arm": run["adapter"] or "base",
                                     "epoch": adapter["epoch"] if adapter else None})
    db.execute("COMMIT")
    st.seal(db, "review_key")


def review_in(db, cfg: dict, path: Path) -> dict:
    """Append each filled row to verdicts with the time; an unchanged row adds nothing."""
    st.verify_sealed(db)
    allowed = set(cfg["review"]["reasons"])
    latest = st.latest_verdicts(db)
    added = unchanged = blank = 0
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    require(rows and list(rows[0].keys()) == HEADER, "HG-REVIEW: the file's columns differ")
    new = []
    for row in rows:
        item = st.get(db, "review_items", item_id=row["item_id"])
        require(item is not None and item["kind"] == row["kind"], f"HG-REVIEW: unknown item {row['item_id']}")
        verdict = row["verdict"].strip().lower()
        if not verdict:
            blank += 1
            continue
        require(verdict in ("correct", "incorrect"), f"HG-REVIEW: {row['item_id']}: verdict is correct or incorrect")
        reasons = [x.strip() for x in row["reasons"].split(";") if x.strip()]
        require(all(x in allowed for x in reasons), f"HG-REVIEW: {row['item_id']}: unknown reason")
        require(verdict == "incorrect" or not reasons, f"HG-REVIEW: {row['item_id']}: reasons go with incorrect")
        reason = ";".join(reasons) or None
        note = row["note"].strip() or None
        old = latest.get(row["item_id"])
        if old and (old["verdict"], old["reason"], old["note"]) == (verdict, reason, note):
            unchanged += 1
            continue
        n = db.execute("SELECT COUNT(*) FROM verdicts WHERE item_id = ?", (row["item_id"],)).fetchone()[0]
        new.append({"verdict_id": f"{row['item_id']}#{n + 1}", "item_id": row["item_id"], "verdict": verdict,
                    "reason": reason, "note": note, "at": at})
    db.execute("BEGIN")
    for v in new:
        st.insert(db, "verdicts", v)
        added += 1
    db.execute("COMMIT")
    return {"added": added, "unchanged": unchanged, "blank": blank, "progress": st.progress(db),
            "next_ungraded": (st.next_ungraded(db) or {}).get("item_id")}
