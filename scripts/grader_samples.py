"""HG-SAMPLES: build the grader's sample file from the pinned sources (WeaverTrain's side of the handover).

    grader_samples.py --heldout-kit KIT --training-kit KIT --kit-100 SOURCE --kit-500 SOURCE \\
        --batch-200 SOURCE --batch-200-2 SOURCE --out FILE

- heldout and training_sample come from the frozen R1 kits unchanged (text, codes, bin).
- reverse_pool is the 500-segment kit minus every trajectory UUID of the 100-segment kit.
- existing is one segment per batch trajectory, drawn with config/grader.toml's seed, plus the
  500 kit segments.
- Every masked text is checked: the kit-500 and batch segments are masked with ste_convert.mask, and
  on every segment a frozen kit holds, the result must equal the kit's text and codes.

The output holds sample text. It stays outside the repository, with a record beside it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import ste_convert  # noqa: E402
import ste_kit_sample  # noqa: E402

CONFIG = REPO / "config" / "grader.toml"


class SamplesError(RuntimeError):
    pass


def require(cond, message: str) -> None:
    if not cond:
        raise SamplesError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: Path, pin: str | None, name: str) -> bytes:
    data = Path(path).read_bytes()
    if pin is not None:
        require(digest(data) == pin, f"HG-SAMPLES: {name} sha256 {digest(data)} differs from {pin}")
    return data


def jsonl(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def masked(raw: str) -> tuple[str, list[str]]:
    _, body, _ = ste_convert.split_ws(raw)
    return ste_convert.mask(body)


def build(cfg: dict, a) -> tuple[list[dict], dict]:
    s = cfg["samples"]
    order = s["set_order"]
    hk = json.loads(read(a.heldout_kit, None, "heldout kit"))
    tk = json.loads(read(a.training_kit, None, "training kit"))
    require(hk["input_sha256"] == s["heldout_input"] and hk["source_seed"] == s["heldout_seed"],
            "HG-SAMPLES: the heldout kit is not the Spec's")
    require(tk["input_sha256"] == s["training_input"] and tk["ordered_ids_sha256"] == s["training_ids"]
            and tk["source_seed"] == s["training_seed"], "HG-SAMPLES: the training kit is not the Spec's")
    for kit, name in ((hk, "heldout"), (tk, "training_sample")):
        inputs = b"".join(json.dumps({k: r[k] for k in ("id", "kind", "text")}, ensure_ascii=True,
                                    separators=(",", ":")).encode() + b"\n" for r in kit["rows"])
        require(digest(inputs) == kit["input_sha256"], f"HG-SAMPLES: {name} inputs differ from the kit's hash")
    require(len(hk["rows"]) == s["heldout_count"] and len(tk["rows"]) == s["training_count"],
            "HG-SAMPLES: kit sizes differ")
    k100 = jsonl(read(a.kit_100, s["kit_100"], "kit-100"))
    k500 = jsonl(read(a.kit_500, s["kit_500"], "kit-500"))
    batches = {"200": jsonl(read(a.batch_200, s["batch_200"], "batch-200")),
               "200-2": jsonl(read(a.batch_200_2, s["batch_200_2"], "batch-200-2"))}

    rows: dict[str, dict] = {}
    alias: dict[str, str] = {}  # source identity -> row_id

    def add(row_id, source, set_name, kind, uuid, text, codes):
        key = alias.get(source)
        if key is None:
            require(row_id not in rows, f"HG-SAMPLES: row_id {row_id} twice")
            alias[source] = row_id
            rows[row_id] = {"row_id": row_id, "set": [set_name], "kind": kind, "uuid": uuid, "a_text": text,
                            "code_map": codes, "length_bin": ste_kit_sample.bin_of(len(text))}
            return
        r = rows[key]
        require((r["a_text"], r["code_map"], r["uuid"], r["kind"]) == (text, codes, uuid, kind),
                f"HG-SAMPLES: {source} differs between sets")
        if set_name not in r["set"]:
            r["set"].append(set_name)

    k500_by_id = {r["id"]: r for r in k500}
    for r in hk["rows"]:  # heldout: the frozen kit, and its kit-500 segment must mask the same
        src = k500_by_id[r["from"]]
        require(masked(src["raw"]) == (r["text"], r["codes"]) and src["uuid"] == r["uuid"],
                f"HG-SAMPLES: {r['id']} differs from its kit-500 segment")
        require(r["bin"] == ste_kit_sample.bin_of(len(r["text"])), f"HG-SAMPLES: {r['id']} length bin")
        add(r["id"], f"kit/{r['from']}", "heldout", r["kind"], r["uuid"], r["text"], r["codes"])
    batch_by_id = {(b, r["id"]): r for b, rs in batches.items() for r in rs}
    for r in tk["rows"]:
        src = batch_by_id[(r["batch"], r["segment_id"])]
        require(masked(src["raw"]) == (r["text"], r["codes"]) and src["uuid"] == r["uuid"],
                f"HG-SAMPLES: {r['id']} differs from its batch segment")
        add(r["id"], f"{r['batch']}/{r['segment_id']}", "training_sample", r["kind"], r["uuid"], r["text"], r["codes"])
    held_uuids = {r["uuid"] for r in k100}
    require(held_uuids == {r["uuid"] for r in hk["rows"]}, "HG-SAMPLES: kit-100 and heldout UUIDs differ")
    rev = [r for r in k500 if r["uuid"] not in held_uuids]
    require(len(rev) == s["reverse_count"], f"HG-SAMPLES: reverse_pool has {len(rev)} rows")
    for r in rev:
        text, codes = masked(r["raw"])
        add(r["id"], f"kit/{r['id']}", "reverse_pool", r["kind"], r["uuid"], text, codes)
    rng = random.Random(s["existing_seed"])
    drawn = []
    for b in ("200", "200-2"):
        by_traj: dict[str, list] = {}
        for r in batches[b]:
            require(r["kind"] in ("narration", "final"), f"HG-SAMPLES: {b}/{r['id']} kind")
            by_traj.setdefault(r["traj"], []).append(r)
        for traj in sorted(by_traj):
            r = rng.choice(sorted(by_traj[traj], key=lambda x: x["id"]))
            drawn.append(f"{b}/{r['id']}")
            text, codes = masked(r["raw"])
            add(f"{b}/{r['id']}", f"{b}/{r['id']}", "existing", r["kind"], r["uuid"], text, codes)
    for r in k500:
        text, codes = masked(r["raw"])
        add(r["id"], f"kit/{r['id']}", "existing", r["kind"], r["uuid"], text, codes)
    out = []
    for r in sorted(rows.values(), key=lambda x: x["row_id"]):
        r["set"] = ",".join(sorted(r["set"], key=order.index))
        out.append(r)
    counts = {name: sum(name in r["set"].split(",") for r in out) for name in order}
    require(counts["existing"] == s["existing_count"], f"HG-SAMPLES: existing has {counts['existing']} rows")
    record = {"counts": counts, "rows": len(out), "existing_seed": s["existing_seed"], "existing_drawn": drawn,
              "overlaps": {f"{x}+{y}": sum(x in r["set"].split(",") and y in r["set"].split(",") for r in out)
                           for i, x in enumerate(order) for y in order[i + 1:]},
              "inputs": {"heldout_input": hk["input_sha256"], "training_input": tk["input_sha256"],
                         "training_ids": tk["ordered_ids_sha256"], "kit_100": s["kit_100"], "kit_500": s["kit_500"],
                         "batch_200": s["batch_200"], "batch_200_2": s["batch_200_2"]}}
    return out, record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("heldout-kit", "training-kit", "kit-100", "kit-500", "batch-200", "batch-200-2", "out"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    a = ap.parse_args(argv)
    require(not a.out.resolve().is_relative_to(REPO), "HG-SAMPLES: the sample file stays outside the repository")
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    rows, record = build(cfg, a)
    data = b"".join(json.dumps(r, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n" for r in rows)
    with open(a.out, "xb") as f:
        f.write(data)
    record["sha256"] = digest(data)
    Path(str(a.out) + ".record.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("counts", "rows", "overlaps", "sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SamplesError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
