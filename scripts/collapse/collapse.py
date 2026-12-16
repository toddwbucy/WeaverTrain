"""The paraphrase collapse test (docs/collapse-brief.md, s105).

    collapse.py apart --handover FILE --record OUT.json --against FILE ...     # PC-APART
    collapse.py run   --handover FILE --arm (base|ADAPTER) --bus BUS --out DIR  # PC-ARMS, one arm
    collapse.py score --out DIR --json FILE --md FILE --html FILE              # PC-SCORE

Run it with the system python3 -I, as the grader. It imports the grader's server and checks
unchanged, and nothing outside the standard library. The handover is the grader's local
handover file: it names the base GGUF, the frozen to_ste prompt, the sample file and the
adapter files. --against names the training batches' source and converted text (required;
the sample file and the to_ste prompt come from the handover). Every output stays outside
the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import statistics
import sys
import time
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO / "scripts" / "grader", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import lookup as lk  # noqa: E402

INTENTS = REPO / "ste" / "collapse-intents.toml"
LAYING = REPO / "ste" / "collapse-laying.toml"
NGRAM = 8
BOOT = 10000
SEED = 105
READINGS = [(tier, by) for tier in ("approved", "technical") for by in ("word", "kind")]


class CollapseError(RuntimeError):
    pass


def require(cond, message: str) -> None:
    if not cond:
        raise CollapseError(message)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ PC-INTENTS
def load_intents(path: Path = INTENTS) -> list[dict]:
    d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for it in d["intent"]:
        out.append({"id": it["id"], "verb": it["verb"], "kind": it["kind"],
                    "phrasings": [{"n": i, "text": t, "verb": v} for i, (t, v) in enumerate(it["phrasings"])]})
    return out


def check_intents(intents: list[dict], laying: dict) -> None:
    require(len(intents) == 24, f"PC-INTENTS: {len(intents)} intents, not 24")
    require(len({i["id"] for i in intents}) == 24, "PC-INTENTS: an intent id repeats")
    seen = set()
    for it in intents:
        require(len(it["phrasings"]) == 10, f"PC-INTENTS: {it['id']} has {len(it['phrasings'])} phrasings")
        require(it["kind"] in laying, f"PC-INTENTS: {it['id']} names kind {it['kind']}, not in the laying")
        require(sum(p["verb"] == "other" for p in it["phrasings"]) >= 5,
                f"PC-INTENTS: {it['id']} has fewer than 5 phrasings with another verb")
        for p in it["phrasings"]:
            t = p["text"]
            require(p["verb"] in ("approved", "other"), f"PC-INTENTS: {it['id']} verb tag {p['verb']}")
            require(t.isascii() and not re.search(r"[0-9/\\`_<>{}\[\]=]|\.\w", t),
                    f"PC-INTENTS: {it['id']} phrasing holds a name, path or code: {t}")
            require(norm(t) not in seen, f"PC-INTENTS: phrasing repeats: {t}")
            seen.add(norm(t))


# ------------------------------------------------------------------ PC-APART
def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def norm(text: str) -> str:
    return " ".join(tokens(text))


def grams(toks: list[str], n: int = NGRAM) -> list[tuple[str, ...]]:
    return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def strings_of(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings_of(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings_of(v)


def texts_of(path: Path):
    """Every string of a JSON-lines file, or the whole of a text file."""
    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield from strings_of(json.loads(line))
    else:
        yield path.read_text(encoding="utf-8")


def apart(intents: list[dict], files: list[Path]) -> dict:
    """8-gram overlap of every phrasing against FILES; a whole phrasing equal to a whole string is
    reported apart (a short phrasing has no 8-gram)."""
    want: dict[tuple, set] = {}
    whole: dict[str, str] = {}
    short = []
    for it in intents:
        for p in it["phrasings"]:
            pid = f"{it['id']}/{p['n']}"
            toks = tokens(p["text"])
            if len(toks) < NGRAM:
                short.append(pid)
            for g in grams(toks):
                want.setdefault(g, set()).add(pid)
            whole[norm(p["text"])] = pid
    per_file = []
    hits: dict[str, list] = {}
    equal: dict[str, list] = {}
    for path in files:
        n_strings = n_grams = 0
        for text in texts_of(path):
            n_strings += 1
            toks = tokens(text)
            n_grams += max(0, len(toks) - NGRAM + 1)
            for g in grams(toks):
                for pid in want.get(g, ()):
                    hits.setdefault(pid, []).append({"file": path.name, "gram": " ".join(g)})
            pid = whole.get(" ".join(toks))
            if pid:
                equal.setdefault(pid, []).append(path.name)
        per_file.append({"file": str(path), "sha256": sha256_file(path), "strings": n_strings, "grams": n_grams})
    return {"at": now(), "n": NGRAM, "phrasings": sum(len(i["phrasings"]) for i in intents),
            "intents_sha256": sha256_file(INTENTS), "files": per_file,
            "phrasings_shorter_than_n": len(short),
            "hits": {k: sorted({(h["file"], h["gram"]) for h in v}) for k, v in hits.items()},
            "whole_string_equal": {k: sorted(set(v)) for k, v in equal.items()},
            "pass": not hits}


# ------------------------------------------------------------------ PC-ARMS
def handover(path: Path) -> dict:
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def verify_arm(cfg: dict, h: dict, arm: str) -> dict:
    """PC-ARMS: the base, the to_ste prompt and the adapter, against the grader's pins and rows."""
    import grader
    files = h["files"]
    prompt = Path(files["to_ste"]).read_text(encoding="utf-8")
    require(grader.sha256_text(prompt) == cfg["prompts"]["to_ste"], "PC-ARMS: the to_ste prompt differs from the pin")
    base = Path(files["base_gguf"])
    got = {"base": {"path": str(base), "sha256": sha256_file(base)}}
    require(got["base"]["sha256"] == cfg["base"]["gguf_sha256"], "PC-ARMS: the base GGUF differs from the pin")
    lora = None
    if arm != "base":
        rows = {r["name"]: r for r in grader.read_jsonl(Path(files["adapters"]))}
        require(arm in rows, f"PC-ARMS: no adapter row {arm}")
        lora = Path(h["adapter_files"][arm])
        got["lora"] = {"path": str(lora), "sha256": sha256_file(lora), "epoch": rows[arm]["epoch"]}
        require(got["lora"]["sha256"] == rows[arm]["gguf_sha256"], f"PC-ARMS: {arm} GGUF differs from its row")
        require(rows[arm]["base_sha256"] == cfg["base"]["gguf_sha256"], f"PC-ARMS: {arm} applies to another base")
    return {"prompt": prompt, "base": base, "lora": lora, "verified": got}


def run_arm(h: dict, arm: str, bus: str, out: Path) -> dict:
    import grader
    import grader_checks as gc
    import grader_server as gs
    import ste_check
    cfg = grader.load_config()
    intents = load_intents()
    check_intents(intents, tomllib.loads(LAYING.read_text(encoding="utf-8"))["kinds"])
    out.mkdir(parents=True, exist_ok=True)
    rows_path, meta_path, log = out / f"{arm}.jsonl", out / f"{arm}.meta.json", out / f"{arm}.server.log"
    require(not rows_path.exists() and not meta_path.exists(), f"PC-ARMS: {arm} has a record in {out}")
    v = verify_arm(cfg, h, arm)
    lex = ste_check.Lexicon.load()
    examples = grader.checker_bundle(cfg)["examples"]
    limits = (cfg["checks"]["limit_instruction"], cfg["checks"]["limit_description"])
    s = cfg["server"]
    meta = {"arm": arm, "engine": cfg["engine"], "build_caveat": cfg["build_caveat"], "bus": bus,
            "server_version": s["version"], "flags": s["flags"] + s["cache_off_flags"], "cache": False,
            "context": s["context"], "seed": s["seed"], "decode": cfg["decode"], "to_ste": cfg["prompts"]["to_ste"],
            "verified": v["verified"], "code": grader.code_identity(cfg),
            "collapse_files": {f: sha256_file(REPO / f) for f in
                               ("scripts/collapse/collapse.py", "scripts/collapse/lookup.py",
                                "ste/collapse-intents.toml", "ste/collapse-laying.toml")},
            "started_at": now()}
    t0 = time.time()
    n = 0
    with gs.Server(cfg, grader.server_binary(cfg), v["base"], v["lora"], bus, log, False) as srv, \
            open(rows_path, "x", encoding="utf-8") as f:
        meta["server"] = srv.start_facts
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        for it in intents:
            for p in it["phrasings"]:
                res = srv.call(v["prompt"], "<<<TEXT\n" + p["text"] + "\nTEXT>>>", grader.budget(cfg, p["text"]))
                text = res.pop("text", "")
                checks = None if res["failed"] else gc.run_checks("b", text, p["text"], p["text"], lex, examples, limits)
                f.write(json.dumps({"intent": it["id"], "n": p["n"], "source": p["text"], "reply": text,
                                    "call": res, "checks": checks}) + "\n")
                f.flush()
                n += 1
    meta.update({"ended_at": now(), "calls": n, "seconds": round(time.time() - t0, 1)})
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return {"arm": arm, "calls": n, "seconds": meta["seconds"], "out": str(rows_path)}


# ------------------------------------------------------------------ PC-SCORE
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - w), min(1.0, c + w))


def bootstrap(values: list[float], seed: int = SEED, b: int = BOOT) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return (means[int(0.025 * b)], means[int(0.975 * b) - 1])


def paired(base: list[float], arm: list[float], seed: int = SEED, b: int = BOOT) -> dict:
    """Arm minus base, pooled over intents, with a bootstrap that resamples the same intents
    for both arms."""
    require(len(base) == len(arm) and base, "PC-SCORE: paired shares differ in length")
    rng = random.Random(seed)
    n = len(base)
    d = [y - x for x, y in zip(base, arm)]
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return {"diff": sum(d) / n, "ci": (means[int(0.025 * b)], means[int(0.975 * b) - 1])}


def modal(heads: list[str | None]) -> dict:
    """The mode of the head pairs (None = no pair), its share, ties, and the no-pair share."""
    n = len(heads)
    c = Counter(h for h in heads if h is not None)
    none = sum(h is None for h in heads)
    top = max(c.values()) if c else 0
    modes = sorted(k for k, v in c.items() if v == top) if top else []
    return {"n": n, "modal": modes, "tie": len(modes) > 1, "modal_k": top, "modal_share": top / n if n else 0.0,
            "modal_ci": wilson(top, n), "none_k": none, "none_share": none / n if n else 0.0,
            "none_ci": wilson(none, n), "counts": dict(c.most_common())}


def heads_of(rows: list[dict], vocab, by: str, verb_only: bool = False) -> list[str | None]:
    out = []
    for r in rows:
        if r["call"].get("failed"):
            out.append(None)
            continue
        h = lk.head(r["reply"], vocab)
        out.append(None if h is None else (h.verb if verb_only else h.key(by)))
    return out


def score_arm(rows: list[dict], intents: list[dict], vocabs: dict) -> dict:
    by_intent = {it["id"]: sorted([r for r in rows if r["intent"] == it["id"]], key=lambda r: r["n"])
                 for it in intents}
    for it in intents:
        require(len(by_intent[it["id"]]) == len(it["phrasings"]), f"PC-SCORE: {it['id']} rows incomplete")
    out = {"readings": {}}
    for tier, by in READINGS:
        per = {iid: modal(heads_of(rs, vocabs[tier], by)) for iid, rs in by_intent.items()}
        shares = [per[i]["modal_share"] for i in per]
        nones = [per[i]["none_share"] for i in per]
        modes = {i: set(per[i]["modal"]) for i in per}
        shared = sorted(i for i in modes if modes[i] and any(modes[i] & modes[j] for j in modes if j != i))
        verb = {iid: modal(heads_of(rs, vocabs[tier], by, verb_only=True)) for iid, rs in by_intent.items()}
        vshares = [verb[i]["modal_share"] for i in verb]
        out["readings"][f"{tier}/{by}"] = {
            "per_intent": per, "pooled_modal": statistics.mean(shares), "pooled_modal_ci": bootstrap(shares),
            "pooled_none": statistics.mean(nones), "pooled_none_ci": bootstrap(nones),
            "shared_modal": shared, "verb_only_pooled": statistics.mean(vshares),
            "verb_only_ci": bootstrap(vshares), "verb_only": {i: verb[i]["modal"] for i in verb}}
    calls = [r["call"] for r in rows]
    ok = [c for c in calls if not c.get("failed")]

    def spread(key):
        xs = [c[key] for c in ok if c.get(key) is not None]
        return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)} if xs else None
    out["timing"] = {k: spread(k) for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "wall_seconds")}
    out["calls"] = len(calls)
    out["failed"] = Counter(c.get("reason") for c in calls if c.get("failed"))
    out["stop_types"] = Counter(c.get("stop_type") for c in calls)
    out["truncated"] = sum(bool(c.get("truncated")) for c in calls)
    out["reply_parse_fault"] = sum(bool(c.get("reply_parse_fault")) for c in calls)
    ste_ok = sum(1 for r in rows if r["checks"] and r["checks"]["ste"]["ok"])
    out["ste_pass"] = {"k": ste_ok, "n": len(rows), "ci": wilson(ste_ok, len(rows))}
    return out


ARM_ORDER = ["base", "granite-r1-epoch-2", "granite-s81-a-epoch-1", "granite-s81-a-epoch-2",
             "granite-s81-a-epoch-3", "granite-s81-a-epoch-4"]


def score(out: Path) -> dict:
    intents = load_intents()
    intents_sha = sha256_file(INTENTS)
    vocabs = {"approved": lk.load(technical=False, laying=LAYING), "technical": lk.load(technical=True, laying=LAYING)}
    arms = {}
    for arm in ARM_ORDER:
        p = out / f"{arm}.jsonl"
        if p.exists():
            rows = [json.loads(ln) for ln in open(p, encoding="utf-8") if ln.strip()]
            meta = json.loads((out / f"{arm}.meta.json").read_text(encoding="utf-8"))
            got = (meta.get("collapse_files") or {}).get("ste/collapse-intents.toml")
            require(got == intents_sha, f"PC-SCORE: arm {arm} ran on intents {got}, not {intents_sha}")
            arms[arm] = {"meta": {k: meta.get(k) for k in ("verified", "started_at", "ended_at", "seconds", "bus",
                                                            "engine", "server_version", "flags", "cache")}
                         | {"commit": meta["code"]["commit"], "server": meta.get("server")},
                         "score": score_arm(rows, intents, vocabs), "rows": rows}
    if "base" in arms:
        for arm, a in arms.items():
            if arm != "base":
                a["score"]["vs_base"] = {
                    name: paired(*[[x["score"]["readings"][name]["per_intent"][it["id"]]["modal_share"]
                                    for it in intents] for x in (arms["base"], a)])
                    for name in a["score"]["readings"]}
    return {"at": now(), "intents": intents, "arms": arms, "bootstrap": {"b": BOOT, "seed": SEED},
            "intents_sha256": intents_sha}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def ci(c) -> str:
    return f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def markdown(res: dict) -> str:
    lines = ["| Arm | Reading | Modal share | 95% CI | No pair | 95% CI | Verb only | Shared modal |",
             "|---|---|---|---|---|---|---|---|"]
    for arm, a in res["arms"].items():
        for name, r in a["score"]["readings"].items():
            lines.append(f"| {arm} | {name} | {pct(r['pooled_modal'])} | {ci(r['pooled_modal_ci'])} | "
                         f"{pct(r['pooled_none'])} | {ci(r['pooled_none_ci'])} | {pct(r['verb_only_pooled'])} | "
                         f"{len(r['shared_modal'])} |")
    lines += ["", "| Arm | Reading | Modal share minus base | 95% CI (paired over intents) |", "|---|---|---|---|"]
    for arm, a in res["arms"].items():
        for name, c in a["score"].get("vs_base", {}).items():
            lines.append(f"| {arm} | {name} | {100 * c['diff']:+.1f} | {ci(c['ci'])} |")
    return "\n".join(lines) + "\n"


def page(res: dict) -> str:
    e = html.escape
    out = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>s105 paraphrase collapse</title><style>",
           "body{font-family:sans-serif;margin:2em;max-width:1200px}table{border-collapse:collapse;margin:1em 0}"
           "td,th{border:1px solid #bbb;padding:3px 7px;font-size:13px;text-align:left;vertical-align:top}"
           "th{background:#eee}details{margin:.3em 0}.n{text-align:right}</style></head><body>",
           "<h1>s105: paraphrase collapse onto STE verb and noun pairs</h1>",
           f"<p>Generated {e(res['at'])}. 24 intents x 10 phrasings per arm. Engine llama-cpp-gguf; one llama-server "
           "per arm, greedy, cache off, the grader's to_ste prompt. Pairs read as WeaverAgent Spec 15 VB-LOOKUP; "
           "the head pair is the first. Intervals: Wilson per intent, bootstrap over intents for the pooled share "
           f"(B={res['bootstrap']['b']}, seed {res['bootstrap']['seed']}).</p>",
           "<h2>Pooled per arm</h2><table><tr><th>Arm</th><th>Reading</th><th>Modal share</th><th>95% CI</th>"
           "<th>No pair</th><th>95% CI</th><th>Verb only</th><th>Intents sharing a modal pair</th></tr>"]
    for arm, a in res["arms"].items():
        for name, r in a["score"]["readings"].items():
            out.append(f"<tr><td>{e(arm)}</td><td>{e(name)}</td><td class=n>{pct(r['pooled_modal'])}</td>"
                       f"<td>{ci(r['pooled_modal_ci'])}</td><td class=n>{pct(r['pooled_none'])}</td>"
                       f"<td>{ci(r['pooled_none_ci'])}</td><td class=n>{pct(r['verb_only_pooled'])}</td>"
                       f"<td>{len(r['shared_modal'])}: {e(', '.join(r['shared_modal']))}</td></tr>")
    out.append("</table><h2>Each arm minus the base (modal share, paired bootstrap over intents)</h2><table>"
               "<tr><th>Arm</th><th>Reading</th><th>Difference (points)</th><th>95% CI</th></tr>")
    for arm, a in res["arms"].items():
        for name, c in a["score"].get("vs_base", {}).items():
            out.append(f"<tr><td>{e(arm)}</td><td>{e(name)}</td><td class=n>{100 * c['diff']:+.1f}</td>"
                       f"<td>{ci(c['ci'])}</td></tr>")
    out.append("</table><h2>Per arm: STE check, calls, timing</h2><table><tr><th>Arm</th><th>STE check pass</th>"
               "<th>Calls</th><th>Failed</th><th>Truncated</th><th>Prompt tokens</th><th>Prompt ms</th>"
               "<th>Generated tokens</th><th>Generated ms</th><th>Wall s</th><th>Adapter sha256</th></tr>")
    for arm, a in res["arms"].items():
        s = a["score"]
        t = s["timing"]

        def sp(k):
            x = t[k]
            return "" if not x else f"{x['median']:.1f} ({x['min']:.1f} to {x['max']:.1f})"
        lora = (a["meta"]["verified"] or {}).get("lora") or {}
        out.append(f"<tr><td>{e(arm)}</td><td>{s['ste_pass']['k']}/{s['ste_pass']['n']} {ci(s['ste_pass']['ci'])}</td>"
                   f"<td>{s['calls']}</td><td>{e(json.dumps(s['failed']))}</td><td>{s['truncated']}</td>"
                   f"<td>{sp('prompt_n')}</td><td>{sp('prompt_ms')}</td><td>{sp('predicted_n')}</td>"
                   f"<td>{sp('predicted_ms')}</td><td>{sp('wall_seconds')}</td><td><code>{e(lora.get('sha256', '(base)'))}</code></td></tr>")
    out.append("</table><h2>Per intent (approved verbs, noun kind)</h2><table><tr><th>Intent</th><th>Label</th>")
    out += [f"<th>{e(arm)}</th>" for arm in res["arms"]]
    out.append("</tr>")
    for it in res["intents"]:
        out.append(f"<tr><td>{e(it['id'])}</td><td>{e(it['verb'])} {e(it['kind'])}</td>")
        for arm, a in res["arms"].items():
            m = a["score"]["readings"]["approved/kind"]["per_intent"][it["id"]]
            out.append(f"<td>{e(' | '.join(m['modal']) or '(no pair)')}<br>{m['modal_k']}/10 {ci(m['modal_ci'])}"
                       f"{' tie' if m['tie'] else ''}; none {m['none_k']}</td>")
        out.append("</tr>")
    out.append("</table><h2>Replies</h2>")
    vocab = lk.load(technical=False, laying=LAYING)
    for arm, a in res["arms"].items():
        out.append(f"<details><summary>{e(arm)}</summary>")
        for it in res["intents"]:
            out.append(f"<details><summary>{e(it['id'])}</summary><table><tr><th>#</th><th>Phrasing</th><th>Reply</th>"
                       "<th>Pairs (approved, word)</th></tr>")
            for r in sorted((r for r in a["rows"] if r["intent"] == it["id"]), key=lambda r: r["n"]):
                ps = ", ".join(p.key("word") for p in lk.pairs(r["reply"], vocab))
                out.append(f"<tr><td>{r['n']}</td><td>{e(r['source'])}</td><td>{e(r['reply'])}</td><td>{e(ps)}</td></tr>")
            out.append("</table></details>")
        out.append("</details>")
    out.append("</body></html>")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("apart")
    a1.add_argument("--handover", type=Path, required=True)
    a1.add_argument("--record", type=Path, required=True)
    a1.add_argument("--against", type=Path, nargs="+", required=True,
                    help="the training batches' source and converted text (PC-APART)")
    a2 = sub.add_parser("run")
    a2.add_argument("--handover", type=Path, required=True)
    a2.add_argument("--arm", required=True)
    a2.add_argument("--bus", required=True)
    a2.add_argument("--out", type=Path, required=True)
    a3 = sub.add_parser("score")
    a3.add_argument("--out", type=Path, required=True)
    a3.add_argument("--json", type=Path, required=True)
    a3.add_argument("--md", type=Path, required=True)
    a3.add_argument("--html", type=Path, required=True)
    a = ap.parse_args(argv)
    for p in [getattr(a, k, None) for k in ("record", "out", "json", "md", "html")]:
        require(p is None or not p.resolve().is_relative_to(REPO), "PC-RECORD: outputs stay outside the repository")
    if a.cmd == "apart":
        h = handover(a.handover)
        intents = load_intents()
        check_intents(intents, tomllib.loads(LAYING.read_text(encoding="utf-8"))["kinds"])
        files = [Path(h["files"]["samples"]), Path(h["files"]["to_ste"])] + list(a.against)
        rec = apart(intents, files)
        a.record.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps({k: rec[k] for k in ("phrasings", "phrasings_shorter_than_n", "pass")}
                         | {"hits": len(rec["hits"]), "whole_string_equal": len(rec["whole_string_equal"])}, indent=1))
        return 0 if rec["pass"] else 1
    if a.cmd == "run":
        print(json.dumps(run_arm(handover(a.handover), a.arm, a.bus, a.out), indent=1))
        return 0
    res = score(a.out)
    a.json.write_text(json.dumps({k: v for k, v in res.items()} | {
        "arms": {arm: {k: x for k, x in v.items() if k != "rows"} for arm, v in res["arms"].items()}},
        indent=1, default=list), encoding="utf-8")
    a.md.write_text(markdown(res), encoding="utf-8")
    a.html.write_text(page(res), encoding="utf-8")
    print(markdown(res))
    return 0


if __name__ == "__main__":
    import grader
    import grader_server as gs
    try:
        sys.exit(main())
    except (CollapseError, gs.ServerError, lk.LayingError, lk.DictionaryError, grader.GraderError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
