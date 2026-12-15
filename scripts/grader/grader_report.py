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


def fmt_ci(ci) -> str:
    return "n/a" if ci is None else f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def count(k: int, n: int) -> str:
    return f"{k}/{n} ({fmt_ci(wilson(k, n))})"


def held(db) -> set[str]:
    return {r["row_id"] for r in st.rows(db, "samples") if "heldout" in r["set"].split(",")}


def run_rows(db, run_id: str) -> list[dict]:
    return st.rows(db, "bounce", "run_id = ?", (run_id,))


def run_summary(db, run: dict, samples: dict) -> dict:
    rows = run_rows(db, run["run_id"])
    by_set: dict = {}
    for r in rows:
        first = samples[r["row_id"]]["set"].split(",")[0] if r["row_id"] in samples else "reverse_heldout"
        s = by_set.setdefault(first, {"rows": 0, "accepted_b": 0, "c_checks_2_to_5": 0, "grades": Counter(),
                                      "bd_match": 0, "settle": Counter(), "gap": 0, "failed": Counter(),
                                      "ste_rules": Counter()})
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
        for rule in (((r["checks"] or {}).get("b") or {}).get("ste") or {}).get("hard", {}):
            s["ste_rules"][rule] += 1
    return by_set


def adapter_of(db, run: dict) -> dict | None:
    return run["adapter"] and st.get(db, "adapters", name=run["adapter"])


def forward_bar(db, cfg: dict) -> dict | None:
    """GRADER-BAR-FORWARD on the picked forward epoch."""
    pick = st.result(db, "forward_pick")
    if not pick:
        return None
    h = held(db)
    fwd = [r for r in st.rows(db, "runs") if r["status"] == "completed" and not r["decode"]["reverse"]
           and "heldout" in r["sets"] and not r["decode"].get("only")]
    bases = [r for r in fwd if r["adapter"] is None]
    olds = [r for r in fwd if r["adapter"] == cfg["forward"]["old_adapter"]]
    acc = lambda run: sum(gc.accepted((b["checks"] or {}).get("b")) for b in run_rows(db, run["run_id"])  # noqa: E731
                          if b["row_id"] in h)
    out = {"pick": pick["pick"], "base_runs": [r["run_id"] for r in bases],
           "old_runs": [r["run_id"] for r in olds], "n": len(h)}
    if len(bases) != 2 or len(olds) != 1:
        out["status"] = "needs two base runs and one old-adapter run"
        return out
    margin = abs(acc(bases[0]) - acc(bases[1]))
    new_acc, old_acc = pick["pick"]["accepted"], acc(olds[0])
    out["part1"] = {"new_accepted": new_acc, "old_accepted": old_acc, "margin": margin,
                    "pass": new_acc >= old_acc - margin,
                    "new_ci": wilson(new_acc, len(h)), "old_ci": wilson(old_acc, len(h)),
                    "difference_ci": newcombe(new_acc, len(h), old_acc, len(h))}
    if st.grading_closed(db, "forward"):
        counts = st.arm_counts(db, "forward")
        new, old = counts.get(pick["pick"]["adapter"]), counts.get(cfg["forward"]["old_adapter"])
        if new and old:
            out["part2"] = {"new": new, "old": old,
                            "pass": new["incorrect_counted"] <= old["incorrect_counted"],
                            "difference_ci": newcombe(new["incorrect_counted"], new["items"],
                                                      old["incorrect_counted"], old["items"])}
    else:
        out["part2"] = "grading open"
    return out


def reverse_bar(db, cfg: dict) -> dict | None:
    """GRADER-BAR-REVERSE on the picked stage-two epoch."""
    pick = st.result(db, "stage_two_pick")
    if not pick:
        return None
    rev = [r for r in st.rows(db, "runs") if r["status"] == "completed" and r["decode"]["reverse"]
           and not r["decode"].get("only")]
    bases = [r for r in rev if r["adapter"] is None]
    c_ok = lambda run: sum(gc.checks_2_to_5((b["checks"] or {}).get("c")) for b in run_rows(db, run["run_id"]))  # noqa: E731
    out = {"pick": pick["pick"], "base_runs": [r["run_id"] for r in bases]}
    if len(bases) != 2:
        out["status"] = "needs two base reverse runs"
        return out
    margin = abs(c_ok(bases[0]) - c_ok(bases[1]))
    new = c_ok(st.get(db, "runs", run_id=pick["pick"]["reverse_run"]))
    base = max(c_ok(bases[0]), c_ok(bases[1]))
    out["part1"] = {"new_checks": new, "base_checks": base, "margin": margin, "pass": new >= base - margin}
    if st.grading_closed(db, "reverse"):
        counts = st.arm_counts(db, "reverse")
        a, b = counts.get(pick["pick"]["adapter"]), counts.get("base")
        if a and b:
            share = lambda c: (c["incorrect"] - c["source_fault"]) / max(1, c["items"] - c["source_fault"])  # noqa: E731
            out["part2"] = {"new": a, "base": b, "pass": share(a) <= share(b)}
            out["part3"] = {"share": share(a), "pass": share(a) <= 0.10,
                            "ci": wilson(a["incorrect"] - a["source_fault"], a["items"] - a["source_fault"])}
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
                         f"C passing checks 2 to 5 {s['c_checks_2_to_5']}; B matches D {s['bd_match']}; "
                         f"gap rows {s['gap']}")
            lines.append(f"  - A against C: {dict(sorted((str(k), v) for k, v in s['grades'].items()))}")
            lines.append(f"  - settle: {dict(sorted((str(k), v) for k, v in s['settle'].items()))}")
            if s["ste_rules"]:
                lines.append(f"  - checker defects on B by rule: {dict(sorted(s['ste_rules'].items()))}")
            if s["failed"]:
                lines.append(f"  - failed calls: {dict(sorted(s['failed'].items()))}")
        if not run["decode"]["reverse"]:
            lines.append(f"- diagnostic (B not accepted): `{json.dumps(diagnostic(db, run, samples), sort_keys=True)}`")
        lines.append("")
    pick = st.result(db, "forward_pick")
    if pick:
        lines += ["## Forward pick", "", f"`{json.dumps(pick['pick'], sort_keys=True)}`", ""]
    for name, bar in (("GRADER-BAR-FORWARD", forward_bar(db, cfg)), ("GRADER-BAR-REVERSE", reverse_bar(db, cfg))):
        if bar is not None:
            lines += [f"## {name}", "", "```", json.dumps(bar, indent=1, sort_keys=True, default=str), "```", ""]
    prog = st.progress(db)
    if prog:
        lines += ["## Hand review", "", f"Progress: `{json.dumps(prog, sort_keys=True)}`"]
        for kind in prog:
            if st.grading_closed(db, kind) and kind != "agree":
                lines.append(f"- `{kind}` per arm: `{json.dumps(st.arm_counts(db, kind), sort_keys=True)}`")
        if "agree" in prog:
            ag = st.agreement(db)
            lines.append(f"- agreement (GRADER-AGREE): {ag['agree']}/{ag['n']} agree "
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
