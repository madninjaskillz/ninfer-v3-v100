"""Write a Qwen3.5/3.8 MTP head (a standalone ``mtp.*`` safetensors file) into a copy of an artifact.

The copy keeps every object of the base at its offset; only the payloads of the objects behind the
``mtp/*`` bindings are re-encoded, in their existing formats (Q8 row-split or BF16), so the
directory does not change. Every replaced object must be referenced only by ``mtp/*`` bindings.

    python3 -m tools.artifact.replace_mtp BASE.ninfer model-mtp.safetensors OUT.ninfer [--check]

``--check`` only compares the new head with the one in BASE (cosine per tensor) and writes nothing.

RMSNorm weights: the artifact stores the Hugging Face zero-centred offset (gamma = 1 + w). A file
saved with the effective gamma (MLX convention, as the looped-Qwen3.8 ``model-mtp.safetensors``)
has 1 subtracted; the choice is made per tensor from which form lies closer to the base head.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import torch

from ..convert.quantization.groupwise import quantize_matrix
from .codecs.row_split import dequantize_row_split, encode_row_split
from .reader import Artifact
from .schema import ArtifactError, TensorObject


def load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if info["dtype"] not in ("BF16", "F32", "F16"):
                raise ArtifactError(f"{name}: unsupported dtype {info['dtype']}")
            a, b = info["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if info["dtype"] == "BF16":
                arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            elif info["dtype"] == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=np.float32)
            out[name] = torch.from_numpy(arr.copy()).reshape(info["shape"])
    return {k[4:] if k.startswith("mtp.") else k: v for k, v in out.items()}


def binding_objects(binding: dict) -> list[tuple[str, tuple[int, int] | None]]:
    if "object" in binding:
        return [(binding["object"], None)]
    return [(p["object"], tuple(p["range"])) for p in binding["parts"]]


def logical_rows(head: dict[str, torch.Tensor], role: str, cfg: dict) -> torch.Tensor:
    """The [rows, K] float32 matrix the artifact binds as mtp/<role>."""
    d, heads = cfg["head_dim"], cfg["num_attention_heads"]
    if role == "input_projection":
        return head["fc.weight"]
    if role in ("layers/0/attention/query", "layers/0/attention/gate"):
        q = head["layers.0.self_attn.q_proj.weight"]
        gate = role.endswith("gate")
        rows = [q[h * 2 * d + int(gate) * d : h * 2 * d + (int(gate) + 1) * d] for h in range(heads)]
        return torch.cat(rows, 0)
    source = {
        "layers/0/attention/key": "layers.0.self_attn.k_proj.weight",
        "layers/0/attention/value": "layers.0.self_attn.v_proj.weight",
        "layers/0/attention/output": "layers.0.self_attn.o_proj.weight",
        "layers/0/mlp/gate": "layers.0.mlp.gate_proj.weight",
        "layers/0/mlp/up": "layers.0.mlp.up_proj.weight",
        "layers/0/mlp/down": "layers.0.mlp.down_proj.weight",
        "embedding_norm": "pre_fc_norm_embedding.weight",
        "hidden_norm": "pre_fc_norm_hidden.weight",
        "final_norm": "norm.weight",
        "layers/0/input_norm": "layers.0.input_layernorm.weight",
        "layers/0/post_attention_norm": "layers.0.post_attention_layernorm.weight",
        "layers/0/attention/query_norm": "layers.0.self_attn.q_norm.weight",
        "layers/0/attention/key_norm": "layers.0.self_attn.k_norm.weight",
    }[role]
    return head[source]


def decode(art: Artifact, obj: TensorObject) -> torch.Tensor:
    raw = art.read_object(obj.id)
    if obj.format == "bf16":
        arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(arr.copy()).reshape(obj.shape)
    return dequantize_row_split(raw, obj.format, obj.shape, dtype=torch.float32)


def encode(obj: TensorObject, values: torch.Tensor) -> bytes:
    if obj.format == "bf16":
        bits = values.to(torch.float32).contiguous().view(torch.int32).numpy().astype(np.uint32)
        # round to nearest even, as torch's float32 -> bfloat16
        rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        return rounded.tobytes()
    q = quantize_matrix(values, obj.format, device="cpu")
    return encode_row_split(q.codes, q.scales, obj.format, obj.shape)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    return float((a @ b) / (a.norm() * b.norm()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base", type=Path)
    ap.add_argument("mtp", type=Path)
    ap.add_argument("output", type=Path, nargs="?")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.check and args.output is None:
        ap.error("OUTPUT is required without --check")
    head = load_safetensors(args.mtp)
    with Artifact(args.base) as art:
        d = art.directory
        cfg = d.components["text"]["config"]
        bindings = d.bindings
        users: dict[str, set[str]] = {}
        for name, binding in bindings.items():
            for obj_id, _ in binding_objects(binding):
                users.setdefault(obj_id, set()).add(name)
        plan: dict[str, list[tuple[str, tuple[int, int] | None]]] = {}
        for name, binding in bindings.items():
            if not name.startswith("mtp/"):
                continue
            for obj_id, rng in binding_objects(binding):
                plan.setdefault(obj_id, []).append((name[4:], rng))
        writes: list[tuple[TensorObject, bytes]] = []
        for obj_id, parts in sorted(plan.items()):
            others = {u for u in users[obj_id] if not u.startswith("mtp/")}
            if others:
                raise ArtifactError(f"{obj_id} is also bound by {sorted(others)}")
            obj = art.object(obj_id)
            assert isinstance(obj, TensorObject)
            old = decode(art, obj)
            k = obj.shape[-1] if len(obj.shape) == 2 else None
            new = torch.zeros(obj.shape, dtype=torch.float32)
            for role, rng in parts:
                src = logical_rows(head, role, cfg).float()
                if rng is None:
                    if tuple(src.shape) != tuple(obj.shape):
                        raise ArtifactError(f"{role}: shape {tuple(src.shape)} != {obj.shape}")
                    new = src.clone()
                else:
                    r0, r1 = rng[0] // k, rng[1] // k
                    if rng[0] % k or rng[1] % k or tuple(src.shape) != (r1 - r0, k):
                        raise ArtifactError(f"{role}: range {rng} does not fit {tuple(src.shape)}")
                    new[r0:r1] = src
            note = ""
            if len(obj.shape) == 1:
                # Per-tensor convention: keep the form closer to the base head.
                if (new - 1.0 - old).abs().mean() < (new - old).abs().mean():
                    new = new - 1.0
                    note = " (minus 1: effective gamma in the file)"
            for role, rng in parts:
                if rng is None:
                    c = cosine(new, old)
                else:
                    r0, r1 = rng[0] // k, rng[1] // k
                    c = cosine(new[r0:r1], old[r0:r1])
                print(f"{obj_id} mtp/{role:34s} {obj.format:12s} cos(new, base) {c:.4f}{note}")
            payload = encode(obj, new)
            if len(payload) != obj.bytes:
                raise ArtifactError(f"{obj_id}: encoded {len(payload)} bytes, expected {obj.bytes}")
            writes.append((obj, payload))
        if args.check:
            return
        if len(d.files) != 1:
            raise ArtifactError("only single-file artifacts are supported")
        offset0 = art.payload_offset
    if args.output.exists():
        raise ArtifactError(f"{args.output} exists")
    tmp = args.output.with_name(args.output.name + ".partial")
    shutil.copyfile(args.base, tmp)
    fd = os.open(tmp, os.O_WRONLY)
    try:
        for obj, payload in writes:
            os.pwrite(fd, payload, offset0 + obj.offset)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, args.output)
    with Artifact(args.output) as out:
        for obj, payload in writes:
            if out.read_object(obj.id) != payload:
                raise ArtifactError(f"{obj.id}: read back differs")
    print(f"wrote {args.output} ({len(writes)} objects replaced)")


if __name__ == "__main__":
    main()
