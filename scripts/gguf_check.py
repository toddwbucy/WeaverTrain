"""Q8-CHECK: compare a Granite GGUF file with the reference safetensors, tensor by tensor.

This script runs in the converter environment (``gguf-py`` and numpy from the pinned
llama.cpp commit), not in the training environment. It imports nothing from
``weaver_train``: the caller passes paths and reads the JSON result.

Two checks for each Q8_0 tensor, so a fault in one does not hide in the other:

* **bytes** -- quantize the reference tensor with ``gguf.quants`` (the same routine
  the converter uses) and require byte equality with the file. This finds a wrong,
  moved or misshaped tensor.
* **bound** -- an independent numpy calculation. Each dequantized value is within half
  a step of the reference value, plus the effect of storing the scale in fp16, and each
  scale is within fp16 rounding of ``max(abs(block)) / 127``. It uses no ``gguf.quants``
  code.

F32, F16 and BF16 tensors must equal the reference exactly after the same conversion.

CLI::

    python gguf_check.py check --gguf FILE --reference DIR --gguf-py DIR --out JSON
    python gguf_check.py compare --a FILE --b FILE --gguf-py DIR --out JSON
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

QK8_0 = 32
Q8_0_BLOCK_BYTES = 2 + QK8_0
FP16_REL = 2.0 ** -11  # half an ulp of fp16, relative, for normal values
FP16_ABS = 2.0 ** -25  # half the smallest fp16 subnormal step
F32_SLACK = 4 * 2.0 ** -23  # a few f32 roundings, relative to the block maximum

# Granite (GraniteForCausalLM) names. Our own table, not gguf-py's TensorNameMap.
GLOBAL_NAMES = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}
LAYER_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}


class CheckError(Exception):
    """The reference tree or the GGUF file cannot be read as expected."""


# ------------------------------------------------------------------ reference tensors


SAFETENSORS_DTYPES = {"BF16": (np.uint16, 2), "F16": (np.float16, 2), "F32": (np.float32, 4)}


def read_safetensors_header(path: Path) -> tuple[int, dict]:
    """Return (data start offset, header dict) of one safetensors file."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return 8 + length, header


def reference_index(model_dir: Path) -> dict[str, tuple[Path, int, dict]]:
    """Map each tensor name to (file, data start, header entry), from the index or one file."""
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        files = sorted(set(weight_map.values()))
    else:
        files = ["model.safetensors"]
        weight_map = None
    out = {}
    for name in files:
        start, header = read_safetensors_header(model_dir / name)
        for tensor, entry in header.items():
            if weight_map is not None and weight_map.get(tensor) != name:
                raise CheckError(f"{tensor}: index names {weight_map.get(tensor)}, found in {name}")
            if tensor in out:
                raise CheckError(f"{tensor}: in more than one safetensors file")
            out[tensor] = (model_dir / name, start, entry)
    if weight_map is not None and set(weight_map) != set(out):
        raise CheckError("safetensors index and file headers list different tensors")
    return out


def read_reference(entry: tuple[Path, int, dict]) -> np.ndarray:
    """One reference tensor as float32, in its stored shape. BF16 widens exactly."""
    path, start, meta = entry
    dtype, size = SAFETENSORS_DTYPES.get(meta["dtype"], (None, None))
    if dtype is None:
        raise CheckError(f"{path.name}: unsupported dtype {meta['dtype']}")
    begin, end = meta["data_offsets"]
    count = int(np.prod(meta["shape"])) if meta["shape"] else 1
    if end - begin != count * size:
        raise CheckError(f"{path.name}: data size does not match shape {meta['shape']}")
    raw = np.memmap(path, dtype=dtype, mode="r", offset=start + begin, shape=(count,))
    if meta["dtype"] == "BF16":
        values = (raw.astype(np.uint32) << 16).view(np.float32)
    else:
        values = raw.astype(np.float32)
    return values.reshape(meta["shape"])


def permute(weights: np.ndarray, n_head: int) -> np.ndarray:
    """llama.cpp's q/k row order: interleaved rotary halves within each head."""
    rows = weights.shape[0]
    return (weights.reshape(n_head, 2, rows // n_head // 2, *weights.shape[1:])
            .swapaxes(1, 2).reshape(weights.shape))


def expected_names(n_layers: int) -> dict[str, str]:
    """Reference name -> GGUF name for a Granite model with n_layers blocks."""
    names = dict(GLOBAL_NAMES)
    for layer in range(n_layers):
        for hf, gguf_name in LAYER_NAMES.items():
            names[f"model.layers.{layer}.{hf}"] = f"blk.{layer}.{gguf_name}"
    return names


def reference_layout(config: dict, name: str, values: np.ndarray) -> np.ndarray:
    """Apply the converter's documented q/k permutation to a reference tensor."""
    if name.endswith("self_attn.q_proj.weight"):
        return permute(values, config["num_attention_heads"])
    if name.endswith("self_attn.k_proj.weight"):
        return permute(values, config["num_key_value_heads"])
    return values


# ------------------------------------------------------------------ independent bound


def q8_0_blocks(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split Q8_0 bytes into (fp16 scales as float32, int8 values), one row per block."""
    blocks = np.ascontiguousarray(raw).reshape(-1, Q8_0_BLOCK_BYTES)
    scales = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    values = blocks[:, 2:].copy().view(np.int8)
    return scales, values


def q8_0_bound(reference: np.ndarray, raw: np.ndarray) -> dict:
    """Independent check of Q8_0 data against the reference values. No gguf.quants code."""
    x = np.ascontiguousarray(reference, dtype=np.float32).reshape(-1, QK8_0)
    scales, q = q8_0_blocks(raw)
    if scales.shape[0] != x.shape[0]:
        return {"ok": False, "reason": f"{scales.shape[0]} blocks in file, {x.shape[0]} expected"}
    amax = np.abs(x).max(axis=1)
    d = amax / np.float32(127)
    scale_error = np.abs(scales.astype(np.float64) - d.astype(np.float64))
    scale_limit = np.maximum(FP16_REL * d.astype(np.float64), FP16_ABS) * (1 + 1e-6)
    # "not within the limit", never "over the limit": a scale or a value that is no number compares
    # false both ways, and so it would pass a test for "over".
    bad_scale = int(np.count_nonzero(~(scale_error <= scale_limit)))
    bad_range = int(np.count_nonzero(np.abs(q.astype(np.int16)) > 127))
    y = q.astype(np.float64) * scales.astype(np.float64)[:, None]
    error = np.abs(y - x.astype(np.float64))
    limit = (d.astype(np.float64) / 2 + 127 * scale_error +
             F32_SLACK * amax.astype(np.float64))[:, None]
    over = ~(error <= limit)
    bad_values = int(np.count_nonzero(over))
    worst = float((error / np.where(limit > 0, limit, 1)).max()) if error.size else 0.0
    return {"ok": bad_scale == 0 and bad_range == 0 and bad_values == 0,
            "blocks": int(x.shape[0]), "bad_scales": bad_scale, "bad_range": bad_range,
            "bad_values": bad_values, "max_error_to_limit": worst,
            "max_abs_error": float(error.max()) if error.size else 0.0}


# ------------------------------------------------------------------------- the check


def load_gguf(gguf_py: Path):
    """Import gguf-py from the pinned checkout only."""
    sys.path.insert(0, str(gguf_py))
    import gguf  # noqa: E402

    origin = Path(gguf.__file__).resolve()
    if gguf_py.resolve() not in origin.parents:
        raise CheckError(f"gguf imported from {origin}, not from the pinned checkout")
    return gguf


def scalar_fields(reader) -> dict:
    """Every non-array metadata field, plus the length of each array field."""
    out = {}
    for name, field in reader.fields.items():
        if name.startswith("GGUF."):
            continue
        main = field.types[0] if field.types else None
        if main is not None and main.name == "ARRAY":
            out[name] = {"array_length": len(field.data)}
        else:
            value = field.contents()
            out[name] = value
    return out


# Rows are checked in chunks of about this many values, so the float64 temporaries of the
# bound stay near 1 GB per worker even for the 4x10^8-value embedding and output tensors.
CHUNK_VALUES = 1 << 24


def failed_bound(reason: str) -> dict:
    """A bound result for a tensor that could not be checked, with every key of a full one."""
    return {"ok": False, "reason": reason, "blocks": 0, "bad_scales": 0, "bad_range": 0,
            "bad_values": 0, "max_error_to_limit": 0.0, "max_abs_error": 0.0}


def merge_bounds(parts: list[dict]) -> dict:
    out = {"ok": all(b["ok"] for b in parts), "blocks": 0, "bad_scales": 0, "bad_range": 0,
           "bad_values": 0, "max_error_to_limit": 0.0, "max_abs_error": 0.0}
    for b in parts:
        if "reason" in b:
            out.setdefault("reason", b["reason"])
            continue
        for key in ("blocks", "bad_scales", "bad_range", "bad_values"):
            out[key] += b[key]
        for key in ("max_error_to_limit", "max_abs_error"):
            out[key] = max(out[key], b[key])
    return out


def check_q8_0(gguf, values: np.ndarray, raw: np.ndarray, chunk_values: int = CHUNK_VALUES) -> dict:
    """Byte equality with gguf.quants and the independent bound, row chunk by row chunk.

    Q8_0 blocks never cross a row, so each chunk of whole rows has its own block bytes.
    """
    rows = values.reshape(-1, values.shape[-1]) if values.ndim > 1 else values.reshape(1, -1)
    cols = rows.shape[1]
    if cols % QK8_0:
        return {"bytes_equal": False, "chunks": 0,
                "bound": failed_bound(f"row length {cols} is not a multiple of {QK8_0}")}
    row_bytes = cols // QK8_0 * Q8_0_BLOCK_BYTES
    if raw.size != rows.shape[0] * row_bytes:
        return {"bytes_equal": False, "chunks": 0,
                "bound": failed_bound(f"{raw.size // Q8_0_BLOCK_BYTES} blocks in file, "
                                      f"{rows.size // QK8_0} expected")}
    step = max(1, chunk_values // cols)
    equal, parts = True, []
    for start in range(0, rows.shape[0], step):
        chunk = np.ascontiguousarray(rows[start:start + step], dtype=np.float32)
        stored = raw[start * row_bytes:(start + chunk.shape[0]) * row_bytes]
        expected = gguf.quants.quantize(chunk, gguf.GGMLQuantizationType.Q8_0)
        equal = equal and bool(np.array_equal(expected.reshape(-1).view(np.uint8), stored))
        parts.append(q8_0_bound(chunk, stored))
    return {"bytes_equal": equal, "bound": merge_bounds(parts), "chunks": len(parts)}


def check_tensor(gguf, config, ref_name, entry, tensor) -> dict:
    values = reference_layout(config, ref_name, read_reference(entry))
    shape = [int(n) for n in tensor.shape]
    while len(shape) > 1 and shape[-1] == 1:
        shape.pop()
    row = {"reference": ref_name, "gguf": tensor.name, "type": tensor.tensor_type.name,
           "shape": list(reversed(shape))}
    if list(values.shape) != row["shape"]:
        row.update(ok=False, reason=f"shape {list(values.shape)} != {row['shape']}")
        return row
    raw = np.asarray(tensor.data)
    qtype = tensor.tensor_type
    if qtype == gguf.GGMLQuantizationType.Q8_0:
        row.update(check_q8_0(gguf, values, raw.reshape(-1).view(np.uint8)))
        row["ok"] = row["bytes_equal"] and row["bound"]["ok"]
    elif qtype in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16,
                   gguf.GGMLQuantizationType.BF16):
        stored = gguf.quants.dequantize(raw, qtype).reshape(values.shape)
        target = gguf.quants.dequantize(gguf.quants.quantize(values, qtype), qtype).reshape(values.shape)
        row["exact"] = bool(np.array_equal(stored, target))
        row["ok"] = row["exact"]
    else:
        row.update(ok=False, reason=f"unexpected tensor type {qtype.name}")
    return row


def run_check(gguf_path: Path, model_dir: Path, gguf_py: Path, workers: int = 4) -> dict:
    gguf = load_gguf(gguf_py)
    config = json.loads((model_dir / "config.json").read_text())
    reader = gguf.GGUFReader(str(gguf_path))
    tensors = {t.name: t for t in reader.tensors}
    if len(tensors) != len(reader.tensors):
        raise CheckError("duplicate tensor names in the GGUF file")
    ref = reference_index(model_dir)
    names = expected_names(config["num_hidden_layers"])
    problems = []
    missing_ref = sorted(set(names) - set(ref))
    extra_ref = sorted(set(ref) - set(names))
    missing_gguf = sorted(set(names.values()) - set(tensors))
    extra_gguf = sorted(set(tensors) - set(names.values()))
    for label, items in (("reference tensor missing", missing_ref),
                         ("unmapped reference tensor", extra_ref),
                         ("GGUF tensor missing", missing_gguf),
                         ("unexpected GGUF tensor", extra_gguf)):
        problems += [f"{label}: {n}" for n in items]
    pairs = [(r, g) for r, g in sorted(names.items()) if r in ref and g in tensors]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(lambda p: check_tensor(gguf, config, p[0], ref[p[0]], tensors[p[1]]), pairs))
    problems += [f"tensor check failed: {r['gguf']} ({r.get('reason', 'values differ')})"
                 for r in rows if not r["ok"]]
    types: dict[str, int] = {}
    for r in rows:
        types[r["type"]] = types.get(r["type"], 0) + 1
    fields = scalar_fields(reader)
    template = fields.get("tokenizer.chat_template")
    return {
        "gguf_tensors": len(tensors), "reference_tensors": len(ref), "checked": len(rows),
        "types": types, "metadata": {k: v for k, v in fields.items() if k != "tokenizer.chat_template"},
        "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest() if template else None,
        "worst_bound_ratio": max((r["bound"]["max_error_to_limit"] for r in rows if "bound" in r), default=0.0),
        "rows": rows, "problems": problems, "ok": not problems,
    }


def run_compare(a: Path, b: Path, gguf_py: Path) -> dict:
    """Q8-CROSS: compare two GGUF files tensor by tensor (names, types, shapes, bytes)."""
    gguf = load_gguf(gguf_py)
    ra, rb = gguf.GGUFReader(str(a)), gguf.GGUFReader(str(b))
    ta, tb = {t.name: t for t in ra.tensors}, {t.name: t for t in rb.tensors}
    rows, same = [], 0
    for name in sorted(set(ta) | set(tb)):
        x, y = ta.get(name), tb.get(name)
        if x is None or y is None:
            rows.append({"tensor": name, "only_in": "a" if y is None else "b"})
            continue
        equal = (x.tensor_type == y.tensor_type and list(x.shape) == list(y.shape) and
                 np.array_equal(np.asarray(x.data).reshape(-1).view(np.uint8),
                                np.asarray(y.data).reshape(-1).view(np.uint8)))
        same += equal
        if not equal:
            rows.append({"tensor": name, "a_type": x.tensor_type.name, "b_type": y.tensor_type.name})
    fa, fb = scalar_fields(ra), scalar_fields(rb)
    meta = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
    return {"tensors_a": len(ta), "tensors_b": len(tb), "identical_tensors": int(same),
            "differences": rows, "metadata_differences": meta,
            "identical": not rows and not meta}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gguf_check.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--gguf", required=True, type=Path)
    c.add_argument("--reference", required=True, type=Path)
    c.add_argument("--gguf-py", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--workers", type=int, default=4)
    d = sub.add_parser("compare")
    d.add_argument("--a", required=True, type=Path)
    d.add_argument("--b", required=True, type=Path)
    d.add_argument("--gguf-py", required=True, type=Path)
    d.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            result = run_check(a.gguf, a.reference, a.gguf_py, a.workers)
            ok = result["ok"]
        else:
            result = run_compare(a.a, a.b, a.gguf_py)
            ok = True  # a difference is a finding to report, not a failure of the tool
    except CheckError as e:
        result, ok = {"ok": False, "problems": [str(e)]}, False
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
