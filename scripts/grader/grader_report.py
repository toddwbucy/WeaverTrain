"""GRADER-REPORT: reads only state. No ASD-STE100 text and no sample text appear in it.

Every count goes with its 95% interval (GRADER-INTERVAL): Wilson for one count, Newcombe's
hybrid score interval for a difference between two arms.
"""

from __future__ import annotations

import json
import math
from collections import Counter

import grader_checks as gc
import grader_state as st

Z = 1.959963984540054


def wilson(k: int, n: int) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float] | None:
    """95% interval of p1 - p2."""
    if not n1 or not n2:
        return None
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    return (d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def no_rise_shown(diff_ci) -> bool:
    """GI-PART2: no rise these counts can show. The 95% interval of new minus old reaches zero or below."""
    return diff_ci is not None and diff_ci[0] <= 0


def fmt_ci(ci) -> str:
    return "n/a" if ci is None else f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def count(k: int, n: int) -> str:
    return f"{k}/{n} ({fmt_ci(wilson(k, n))})"


def held(db) -> set[str]:
    return {r["row_id"] for r in st.rows(db, "samples") if "heldout" in r["set"].split(",")}


def run_rows(db, run_id: str) -> list[dict]:
    return st.rows(db, "bounce", "run_id = ?", (run_id,))


def calls_of(finish: dict | None):
    """Each call record of a row: B, C, D and hops directly, the grade under its "call"."""
    for col, f in (finish or {}).items():
        call = f.get("call") if col == "grade" and isinstance(f, dict) else f
        if isinstance(call, dict):
            yield col, call


def reply_parse_faults(db, run: dict) -> int:
    """GRADER-REPLY-FAULT: calls whose reply was recovered from the server's 500."""
    return sum(1 for r in run_rows(db, run["run_id"]) for _, c in calls_of(r["finish"]) if c.get("reply_parse_fault"))


def run_summary(db, run: dict, samples: dict) -> dict:
    rows = run_rows(db, run["run_id"])
    by_set: dict = {}
    for r in rows:
        first = samples[r["row_id"]]["set"].split(",")[0] if r["row_id"] in samples else "reverse_heldout"
        s = by_set.setdefault(first, {"rows": 0, "accepted_b": 0, "c_checks_2_to_5": 0, "grades": Counter(),
                                      "bd_match": 0, "settle": Counter(), "gap": 0, "failed": Counter(),
                                      "ste_rules": Counter(), "reply_parse_faults": Counter()})
        s["rows"] += 1
        s["accepted_b"] += gc.accepted((r["checks"] or {}).get("b"))
        s["c_checks_2_to_5"] += gc.checks_2_to_5((r["checks"] or {}).get("c"))
        s["grades"][r["grade_ac"]] += 1
        s["bd_match"] += bool((r["grade_bd"] or {}).get("match"))
        s["settle"][r["settle"]] += 1
        s["gap"] += bool(r["gap"])
        for col, f in (r["finish"] or {}).items():
            if isinstance(f, dict) and f.get("failed"):
                s["failed"][f"{col}:{f.get('reason')}"] += 1
        for col, call in calls_of(r["finish"]):
            if call.get("reply_parse_fault"):
                s["reply_parse_faults"][col] += 1
        for rule in (((r["checks"] or {}).get("b") or {}).get("ste") or {}).get("hard", {}):
            s["ste_rules"][rule] += 1
    return by_set


def adapter_of(db, run: dict) -> dict | None:
    return run["adapter"] and st.get(db, "adapters", name=run["adapter"])


def accepted_heldout(db, run_id: str, h: set[str]) -> int:
    return sum(gc.accepted((b["checks"] or {}).get("b")) for b in run_rows(db, run_id) if b["row_id"] in h)


def c_checks(db, run_id: str) -> tuple[int, int]:
    rows = run_rows(db, run_id)
    return sum(gc.checks_2_to_5((b["checks"] or {}).get("c")) for b in rows), len(rows)


def forward_bar(db, cfg: dict, stage: str = "forward") -> dict | None:
    """GRADER-BAR-FORWARD on the picked forward epoch (stage "forward") or on the picked stage-two
    epoch (stage "stage_two", its forward held-out run and the forward_final review). The old
    adapter's forward verdicts are reused for the stage-two bar."""
    pick = st.result(db, "forward_pick" if stage == "forward" else "stage_two_pick")
    if not pick:
        return None
    p = pick["pick"]
    new_run = p["run_id"] if stage == "forward" else p["forward_run"]
    h = held(db)
    fwd = [r for r in st.rows(db, "runs") if r["status"] == "completed" and not r["decode"]["reverse"]
           and "heldout" in r["sets"] and not r["decode"].get("only")]
    bases = [r for r in fwd if r["adapter"] is None]
    olds = [r for r in fwd if r["adapter"] == cfg["forward"]["old_adapter"]]
    out = {"judges": {"stage": stage, "adapter": p["adapter"], "epoch": p["epoch"], "run": new_run},
           "base_runs": [r["run_id"] for r in bases], "old_runs": [r["run_id"] for r in olds], "n": len(h)}
    if len(bases) != 2 or len(olds) != 1:
        out["status"] = "needs two base runs and one old-adapter run"
        return out
    diff = st.differences(bases + olds + [st.get(db, "runs", run_id=new_run)])
    if diff:
        out["status"] = f"refused: the runs compared differ in {diff}"
        return out
    b1, b2 = accepted_heldout(db, bases[0]["run_id"], h), accepted_heldout(db, bases[1]["run_id"], h)
    margin = abs(b1 - b2)
    new_acc, old_acc = accepted_heldout(db, new_run, h), accepted_heldout(db, olds[0]["run_id"], h)
    out["part1"] = {"new_accepted": new_acc, "old_accepted": old_acc, "base_accepted": [b1, b2],
                    "margin": margin, "pass": new_acc >= old_acc - margin,
                    "new_ci": wilson(new_acc, len(h)), "old_ci": wilson(old_acc, len(h)),
                    "difference_ci": newcombe(new_acc, len(h), old_acc, len(h))}
    kind = "forward" if stage == "forward" else "forward_final"
    if st.grading_closed(db, kind) and st.grading_closed(db, "forward"):
        new = st.arm_counts(db, kind).get(p["adapter"])
        old = st.arm_counts(db, "forward").get(cfg["forward"]["old_adapter"])
        if new and old:
            diff_ci = newcombe(new["incorrect_counted"], new["items"], old["incorrect_counted"], old["items"])
            out["part2"] = {"new": new, "old": old, "review_kind_new": kind, "reading": "interval",
                            "pass": no_rise_shown(diff_ci),
                            "count_pass": new["incorrect_counted"] <= old["incorrect_counted"],
                            "new_ci": wilson(new["incorrect_counted"], new["items"]),
                            "old_ci": wilson(old["incorrect_counted"], old["items"]),
                            "difference_ci": diff_ci}
        else:
            out["part2"] = "no review items for one of the arms"
    else:
        out["part2"] = "grading open"
    return out


def reverse_bar(db, cfg: dict) -> dict | None:
    """GRADER-BAR-REVERSE on the picked stage-two epoch, with 95% intervals."""
    pick = st.result(db, "stage_two_pick")
    if not pick:
        return None
    p = pick["pick"]
    rev = [r for r in st.rows(db, "runs") if r["status"] == "completed" and r["decode"]["reverse"]
           and not r["decode"].get("only")]
    bases = [r for r in rev if r["adapter"] is None]
    out = {"judges": {"stage": "stage_two", "adapter": p["adapter"], "epoch": p["epoch"], "run": p["reverse_run"]},
           "base_runs": [r["run_id"] for r in bases]}
    if len(bases) != 2:
        out["status"] = "needs two base reverse runs"
        return out
    diff = st.differences(bases + [st.get(db, "runs", run_id=p["reverse_run"])])
    if diff:
        out["status"] = f"refused: the runs compared differ in {diff}"
        return out
    (k1, n1), (k2, n2) = c_checks(db, bases[0]["run_id"]), c_checks(db, bases[1]["run_id"])
    margin = abs(k1 - k2)
    new, n = c_checks(db, p["reverse_run"])
    base, nb = max((k1, n1), (k2, n2))
    out["part1"] = {"new_checks": new, "n": n, "base_checks": [k1, k2], "compared_base": base, "margin": margin,
                    "pass": new >= base - margin, "new_ci": wilson(new, n), "base_ci": wilson(base, nb),
                    "difference_ci": newcombe(new, n, base, nb)}
    if st.grading_closed(db, "reverse"):
        counts = st.arm_counts(db, "reverse")
        a, b = counts.get(p["adapter"]), counts.get("base")
        if a and b:
            k = lambda c: c["incorrect"] - c["source_fault"]  # noqa: E731
            m = lambda c: c["items"] - c["source_fault"]  # noqa: E731
            share = lambda c: k(c) / max(1, m(c))  # noqa: E731
            out["part2"] = {"new": a, "base": b, "pass": share(a) <= share(b),
                            "new_ci": wilson(k(a), m(a)), "base_ci": wilson(k(b), m(b)),
                            "difference_ci": newcombe(k(a), m(a), k(b), m(b))}
            out["part3"] = {"share": share(a), "pass": share(a) <= 0.10, "ci": wilson(k(a), m(a))}
    else:
        out["part2"] = out["part3"] = "grading open"
    return out


def diagnostic(db, run: dict, samples: dict) -> dict:
    """Failures (B not accepted) grouped by set, kind, length bin, placeholder count, checker rule,
    settle class and drift kind."""
    groups = {k: Counter() for k in ("set", "kind", "length_bin", "placeholders", "rule", "settle", "drift")}
    for r in run_rows(db, run["run_id"]):
        if gc.accepted((r["checks"] or {}).get("b")) or r["row_id"] not in samples:
            continue
        s = samples[r["row_id"]]
        groups["set"][s["set"].split(",")[0]] += 1
        groups["kind"][s["kind"]] += 1
        groups["length_bin"][s["length_bin"]] += 1
        groups["placeholders"][len(gc.PLACEHOLDER.findall(r["a"]))] += 1
        for rule in (((r["checks"] or {}).get("b") or {}).get("ste") or {}).get("hard", {}) or ["(none)"]:
            groups["rule"][rule] += 1
        groups["settle"][r["settle"]] += 1
        groups["drift"][((r["finish"] or {}).get("grade") or {}).get("drift")] += 1
    return {k: dict(sorted(((str(a), b) for a, b in v.items()))) for k, v in groups.items()}


def report(db, cfg: dict) -> str:
    st.verify_sealed(db)
    samples = {r["row_id"]: r for r in st.rows(db, "samples")}
    lines = ["# Grader report", "",
             f"Engine `{cfg['engine']}`. Base GGUF sha256 `{cfg['base']['gguf_sha256']}`.",
             f"Server: {cfg['server']['version']}. {cfg['build_caveat']}.", "",
             "## Inputs", ""]
    for name in st.INPUT_TABLES:
        rec = st.result(db, f"install:{name}")
        if rec:
            lines.append(f"- `{name}`: {rec['rows']} rows, content sha256 `{rec['sha256']}`")
    lines.append("- prompts: " + ", ".join(f"`{p['name']}` `{p['sha256']}`" for p in st.rows(db, "prompts")))
    lines += ["", "## Adapters", "", "| name | epoch | stage | gguf_sha256 |", "|---|---|---|---|"]
    for a in st.rows(db, "adapters"):
        lines.append(f"| {a['name']} | {a['epoch']} | {a['stage']} | `{a['gguf_sha256']}` |")
    lines += ["", "## Runs", ""]
    for run in st.rows(db, "runs"):
        a = adapter_of(db, run)
        lines.append(f"### {run['run_id']}")
        lines.append(f"- arm `{run['adapter'] or 'base'}`" + (f", epoch {a['epoch']}" if a else "") +
                     f"; sets {run['sets']}; hops {run['hops']}; cache {'on' if run['decode']['cache'] else 'off'}; "
                     f"status {run['status']}")
        for set_name, s in run_summary(db, run, samples).items():
            lines.append(f"- `{set_name}`: rows {s['rows']}; accepted B {count(s['accepted_b'], s['rows'])}; "
                         f"C passing checks 2 to 5 {count(s['c_checks_2_to_5'], s['rows'])}; "
                         f"B matches D {count(s['bd_match'], s['rows'])}; "
                         f"gap rows {s['gap']}")
            lines.append(f"  - A against C: {dict(sorted((str(k), v) for k, v in s['grades'].items()))}")
            lines.append(f"  - settle: {dict(sorted((str(k), v) for k, v in s['settle'].items()))}")
            if s["ste_rules"]:
                lines.append(f"  - checker defects on B by rule: {dict(sorted(s['ste_rules'].items()))}")
            if s["failed"]:
                lines.append(f"  - failed calls: {dict(sorted(s['failed'].items()))}")
            if s["reply_parse_faults"]:
                lines.append(f"  - replies recovered from a server parse fault (GRADER-REPLY-FAULT): "
                             f"{dict(sorted(s['reply_parse_faults'].items()))}")
        lines.append(f"- replies recovered from a server parse fault: {reply_parse_faults(db, run)}")
        if run["status"] == "abandoned":
            rec = st.result(db, f"abandoned:{run['run_id']}") or {}
            lines.append(f"- abandoned at {rec.get('at')}: {rec.get('reason')}")
        if not run["decode"]["reverse"]:
            lines.append(f"- diagnostic (B not accepted): `{json.dumps(diagnostic(db, run, samples), sort_keys=True)}`")
        lines.append("")
    arms: Counter = Counter()
    for run in st.rows(db, "runs"):
        arms[run["adapter"] or "base"] += reply_parse_faults(db, run)
    lines += ["## Replies recovered from a server parse fault, per arm (GRADER-REPLY-FAULT)", "",
              f"`{json.dumps(dict(sorted(arms.items())))}`", ""]
    pick = st.result(db, "forward_pick")
    if pick:
        lines += ["## Forward pick", "", f"`{json.dumps(pick['pick'], sort_keys=True)}`", ""]
    for name, bar in (("GRADER-BAR-FORWARD, the picked forward epoch", forward_bar(db, cfg, "forward")),
                      ("GRADER-BAR-FORWARD, the picked stage-two epoch", forward_bar(db, cfg, "stage_two")),
                      ("GRADER-BAR-REVERSE, the picked stage-two epoch", reverse_bar(db, cfg))):
        if bar is not None:
            lines += [f"## {name}", "", "```", json.dumps(bar, indent=1, sort_keys=True, default=str), "```", ""]
    prog = st.progress(db)
    if prog:
        lines += ["## Hand review", "", f"Progress: `{json.dumps(prog, sort_keys=True)}`"]
        for kind in prog:
            if st.grading_closed(db, kind) and kind != "agree":
                lines.append(f"- `{kind}` per arm: `{json.dumps(st.arm_counts(db, kind), sort_keys=True)}`")
        if "agree" in prog:
            setting = cfg["review"]["agree_minor_drift"]
            sides = [setting] if setting in ("correct", "incorrect") else ["incorrect", "correct"]
            for side in sides:
                ag = st.agreement(db, minor_drift=side)
                lines.append(f"- agreement (GRADER-AGREE), the agent's minor drift as {side}"
                             f"{'' if setting == side else ' (pending the operator)'}: {ag['agree']}/{ag['n']} agree "
                             f"({fmt_ci(wilson(ag['agree'], ag['n']))}); table `{json.dumps(ag['table'], sort_keys=True)}`; "
                             f"unparsed {ag['unparsed']}")
        lines.append("")
    lines += ["## Limits (GRADER-BLINDSPOTS)", "",
              "- The grade comes from the same base model that translated.",
              "- Two errors can cancel: the forward drifts and the return drifts back, so A against C can look faithful.",
              "- The A-against-C grade never sees B, so it cannot see an STE error that was repaired on the way back.",
              "- B against D, settle and agreement are reported, never bars.", ""]
    return "\n".join(lines)


def status(db) -> dict:
    out = {"runs": []}
    for run in st.rows(db, "runs"):
        rows = run_rows(db, run["run_id"])
        cols = {c: sum(st.column_value(r, c) is not None for r in rows) for c in run["decode"]["columns"]}
        out["runs"].append({"run_id": run["run_id"], "arm": run["adapter"] or "base", "status": run["status"],
                            "rows": len(rows), "columns": cols,
                            "graded": sum(r["grade_ac"] is not None for r in rows)})
    out["review"] = st.progress(db)
    return out
