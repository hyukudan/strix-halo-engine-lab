#!/usr/bin/env python3
"""Streaming CPU delta extractor for strix_steering_v1 sidecar files.

Extracts either:
  - Mode A (`--mode direction`): per-layer unit-normalized output direction vectors
    `layer.{l}.residual.direction` (F32, shape [hidden]) from dominant left singular
    vectors of weight deltas on residual-writing projections. Note: vectors are
    unit-normalized (ablation strength is controlled by runtime `scale`).
  - Mode B (`--mode lowrank`): truncated rank-r SVD factors
    `{tensor}.lora_A` (F32, [out, r]) and `{tensor}.lora_B` (F32, [r, in]).
    NOTE: This naming is the REVERSE of PEFT/HuggingFace LoRA (where lora_A is
    [r, in] and lora_B is [out, r]). In strix_steering_v1, lora_A @ lora_B ~= delta.

Supports single `.safetensors` files or sharded directories containing
`model.safetensors.index.json`. Never modifies source checkpoints and requires
only Python stdlib + numpy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


FORMAT_ID = "strix_steering_v1"
LAYER_RE = re.compile(r"(?:^|\.)layers?\.(\d+)\.")
RESIDUAL_PROJ_SUFFIXES = (
    "down_proj.weight",
    "o_proj.weight",
    "out_proj.weight",
    "c_proj.weight",
)


def _decode_bf16(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def _read_tensor_from_file(path: Path, info: dict, data_offset: int) -> np.ndarray:
    dtype = info["dtype"]
    shape = tuple(int(d) for d in info["shape"])
    start, end = info["data_offsets"]
    nbytes = end - start
    with path.open("rb") as f:
        f.seek(data_offset + start)
        raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError(f"short read for tensor in {path}: expected {nbytes}, got {len(raw)}")
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "BF16":
        return _decode_bf16(raw, shape).copy()
    raise ValueError(f"unsupported tensor dtype '{dtype}' in {path}")


class StreamingSafetensors:
    """Lazy, streaming reader for a single safetensors file or sharded directory."""

    def __init__(self, path: Path):
        self.root = path
        self.entries: Dict[str, Tuple[Path, int, dict]] = {}
        if path.is_dir():
            index_path = path / "model.safetensors.index.json"
            if index_path.exists():
                index_data = json.loads(index_path.read_text(encoding="utf-8"))
                weight_map = index_data.get("weight_map", {})
                shards = sorted(set(weight_map.values()))
                for shard in shards:
                    shard_path = path / shard
                    self._index_file(shard_path)
            else:
                self._index_file(path / "model.safetensors")
        else:
            self._index_file(path)

    def _index_file(self, shard_path: Path) -> None:
        with shard_path.open("rb") as f:
            header_len_bytes = f.read(8)
            if len(header_len_bytes) != 8:
                raise ValueError(f"invalid safetensors header in {shard_path}")
            (header_len,) = struct.unpack("<Q", header_len_bytes)
            header_bytes = f.read(header_len)
            if len(header_bytes) != header_len:
                raise ValueError(f"truncated safetensors header in {shard_path}")
        header = json.loads(header_bytes.decode("utf-8"))
        data_offset = 8 + header_len
        for name, info in header.items():
            if name == "__metadata__":
                continue
            self.entries[name] = (shard_path, data_offset, info)

    def names(self) -> List[str]:
        return sorted(self.entries.keys())

    def shape(self, name: str) -> Tuple[int, ...]:
        return tuple(int(d) for d in self.entries[name][2]["shape"])

    def read_f32(self, name: str) -> np.ndarray:
        shard_path, data_offset, info = self.entries[name]
        return _read_tensor_from_file(shard_path, info, data_offset)

    def index_digest(self) -> str:
        """Return a stable SHA-256 hex digest of tensor names, dtypes, shapes, and offsets.

        Avoids embedding local filesystem paths in published sidecars while tying
        the sidecar to the base checkpoint structure.
        """
        h = hashlib.sha256()
        for name in self.names():
            _, _, info = self.entries[name]
            rec = json.dumps(
                {
                    "name": name,
                    "dtype": info.get("dtype", ""),
                    "shape": info.get("shape", []),
                    "data_offsets": info.get("data_offsets", []),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            h.update(rec.encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()


def _load_model_config(path: Path) -> dict:
    cfg_path = (path / "config.json") if path.is_dir() else (path.parent / "config.json")
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError) as exc:
            print(f"warning: failed to read {cfg_path}: {exc}", file=sys.stderr)
    return {}


def _config_num_layers(cfg: dict) -> Optional[int]:
    for key in ("num_hidden_layers", "num_layers", "n_layer"):
        val = cfg.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _config_hidden_size(cfg: dict) -> Optional[int]:
    for key in ("hidden_size", "d_model", "n_embd"):
        val = cfg.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _is_non_hidden_weight(name: str) -> bool:
    return name.endswith(("lm_head.weight", "embed_tokens.weight", "wte.weight", "shared.weight"))


def write_safetensors(path: Path, tensors: Dict[str, np.ndarray], metadata: Dict[str, str]) -> None:
    """Write F32 tensors and __metadata__ to a valid safetensors file."""
    header: Dict[str, object] = {"__metadata__": {k: str(v) for k, v in metadata.items()}}
    payloads: List[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        raw = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        payloads.append(raw)
        cursor += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in payloads:
            f.write(chunk)
    os.replace(tmp_path, path)


def _top_left_singular_vector(delta: np.ndarray, iters: int = 16) -> Tuple[np.ndarray, float]:
    """Compute dominant left singular vector u and singular value sigma via power iteration."""
    m, n = delta.shape
    rng = np.random.default_rng(0)
    u = rng.standard_normal(m).astype(np.float64)
    u_norm = np.linalg.norm(u)
    if u_norm == 0.0:
        return np.zeros(m, dtype=np.float32), 0.0
    u /= u_norm

    d = delta.astype(np.float64, copy=False)
    sigma = 0.0
    for _ in range(iters):
        v = d.T @ u
        v_norm = float(np.linalg.norm(v))
        if v_norm <= 1e-12:
            return np.zeros(m, dtype=np.float32), 0.0
        v /= v_norm
        u_new = d @ v
        sigma = float(np.linalg.norm(u_new))
        if sigma <= 1e-12:
            return np.zeros(m, dtype=np.float32), 0.0
        u = u_new / sigma
    return u.astype(np.float32), sigma


def _layer_index(name: str) -> Optional[int]:
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def _is_residual_proj(name: str) -> bool:
    return any(name.endswith(sfx) for sfx in RESIDUAL_PROJ_SUFFIXES)


def extract_direction(
    base: StreamingSafetensors,
    ablit: StreamingSafetensors,
    tol: float,
    config_num_layers: Optional[int] = None,
    config_hidden: Optional[int] = None,
) -> Tuple[Dict[str, np.ndarray], int, int, int]:
    common = [n for n in base.names() if n in ablit.entries]
    per_layer: Dict[int, List[np.ndarray]] = {}
    hidden = config_hidden or 0
    max_layer = -1

    for name in common:
        if not _is_residual_proj(name):
            continue
        layer = _layer_index(name)
        if layer is None:
            continue
        if len(base.shape(name)) != 2 or base.shape(name) != ablit.shape(name):
            raise ValueError(f"shape mismatch for {name}: {base.shape(name)} vs {ablit.shape(name)}")

        w_base = base.read_f32(name)
        w_ablit = ablit.read_f32(name)
        delta = w_ablit - w_base
        del w_base, w_ablit

        max_abs = float(np.max(np.abs(delta))) if delta.size else 0.0
        if max_abs <= tol:
            continue

        u, sigma = _top_left_singular_vector(delta)
        if sigma <= tol:
            continue

        if hidden == 0:
            hidden = int(u.shape[0])
        elif int(u.shape[0]) != hidden:
            raise ValueError(f"inconsistent hidden dim for {name}: {u.shape[0]} vs {hidden}")
        max_layer = max(max_layer, layer)
        per_layer.setdefault(layer, []).append(u * np.float32(sigma))

    out_tensors: Dict[str, np.ndarray] = {}
    for layer in sorted(per_layer.keys()):
        vecs = per_layer[layer]
        combined = np.sum(np.stack(vecs, axis=0), axis=0).astype(np.float64)
        norm = float(np.linalg.norm(combined))
        if norm <= 1e-12:
            continue
        combined /= norm
        out_tensors[f"layer.{layer}.residual.direction"] = combined.astype(np.float32)

    if not out_tensors:
        raise ValueError("no non-zero residual projection deltas found between base and abliterated checkpoints")

    if config_num_layers is not None:
        if max_layer >= config_num_layers:
            raise ValueError(
                f"modified layer index {max_layer} exceeds model num_layers {config_num_layers}"
            )
        num_layers = config_num_layers
    else:
        num_layers = max_layer + 1
        print(
            f"warning: total model num_layers unknown (no --num-layers or config.json); "
            f"recording max_modified_layer+1={num_layers}",
            file=sys.stderr,
        )

    return out_tensors, hidden, num_layers, max_layer


def extract_lowrank(
    base: StreamingSafetensors,
    ablit: StreamingSafetensors,
    rank: int,
    tol: float,
    config_num_layers: Optional[int] = None,
    config_hidden: Optional[int] = None,
) -> Tuple[Dict[str, np.ndarray], int, int, int, float, int]:
    if rank <= 0:
        raise ValueError("--rank must be > 0")
    common = [n for n in base.names() if n in ablit.entries]
    out_tensors: Dict[str, np.ndarray] = {}
    hidden = config_hidden or 0
    max_layer = -1
    max_residual = 0.0
    skipped_3d = 0

    for name in common:
        shape = base.shape(name)
        if len(shape) != 2:
            if len(shape) >= 3:
                skipped_3d += 1
                print(
                    f"warning: skipping {len(shape)}D tensor '{name}' shape={shape} "
                    f"(3D MoE expert tensors are not decomposed in lowrank mode)",
                    file=sys.stderr,
                )
            continue
        if shape != ablit.shape(name):
            raise ValueError(f"shape mismatch for {name}: {shape} vs {ablit.shape(name)}")

        w_base = base.read_f32(name)
        w_ablit = ablit.read_f32(name)
        delta = w_ablit - w_base
        del w_base, w_ablit

        if delta.size == 0 or float(np.max(np.abs(delta))) <= tol:
            continue

        u, s, vt = np.linalg.svd(delta.astype(np.float64), full_matrices=False)
        k = min(rank, int(s.shape[0]))
        total_sq = float(np.dot(s, s))
        rem_sq = float(np.dot(s[k:], s[k:])) if k < int(s.shape[0]) else 0.0
        rel_err = float(np.sqrt(rem_sq / total_sq)) if total_sq > 0.0 else 0.0
        max_residual = max(max_residual, rel_err)
        print(f"  {name}: shape={shape} rank={k} rel_frob_residual={rel_err:.6g}", file=sys.stderr)

        sqrt_s = np.sqrt(np.maximum(s[:k], 0.0))
        lora_a = (u[:, :k] * sqrt_s[None, :]).astype(np.float32)
        lora_b = (sqrt_s[:, None] * vt[:k, :]).astype(np.float32)

        out_tensors[f"{name}.lora_A"] = lora_a
        out_tensors[f"{name}.lora_B"] = lora_b

        if hidden == 0 and _is_residual_proj(name) and not _is_non_hidden_weight(name):
            hidden = int(shape[0])
        layer = _layer_index(name)
        if layer is not None:
            max_layer = max(max_layer, layer)

    if not out_tensors:
        raise ValueError("no non-zero 2D weight deltas found between base and abliterated checkpoints")

    if hidden == 0:
        # Fallback: pick first modified non-lm_head/embedding tensor if no residual proj was modified.
        for name in common:
            shape = base.shape(name)
            if len(shape) == 2 and f"{name}.lora_A" in out_tensors and not _is_non_hidden_weight(name):
                hidden = int(shape[0])
                break
    if hidden == 0:
        raise ValueError(
            "could not infer model hidden size from modified tensors (only lm_head/embeddings modified); "
            "pass --hidden explicitly or provide config.json"
        )

    if config_num_layers is not None:
        if max_layer >= config_num_layers:
            raise ValueError(
                f"modified layer index {max_layer} exceeds model num_layers {config_num_layers}"
            )
        num_layers = config_num_layers
    else:
        num_layers = max_layer + 1 if max_layer >= 0 else 1
        print(
            f"warning: total model num_layers unknown (no --num-layers or config.json); "
            f"recording max_modified_layer+1={num_layers}",
            file=sys.stderr,
        )

    return out_tensors, hidden, num_layers, max_layer, max_residual, skipped_3d


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract strix_steering_v1 sidecar from base and abliterated checkpoints.")
    parser.add_argument("--base", required=True, type=Path, help="Base safetensors file or directory")
    parser.add_argument("--abliterated", required=True, type=Path, help="Abliterated safetensors file or directory")
    parser.add_argument("--mode", choices=("direction", "lowrank"), default="direction", help="Extraction mode")
    parser.add_argument("--rank", type=int, default=8, help="Rank for --mode lowrank (default: 8)")
    parser.add_argument("--tol", type=float, default=1e-7, help="Skip deltas with max abs <= tol")
    parser.add_argument("--hidden", type=int, default=None, help="Explicit model hidden size (overrides config.json)")
    parser.add_argument("--num-layers", type=int, default=None, help="Explicit total model num_layers (overrides config.json)")
    parser.add_argument("--out", required=True, type=Path, help="Output sidecar .safetensors path")
    args = parser.parse_args()

    if not args.base.exists():
        print(f"error: --base path does not exist: {args.base}", file=sys.stderr)
        return 1
    if not args.abliterated.exists():
        print(f"error: --abliterated path does not exist: {args.abliterated}", file=sys.stderr)
        return 1

    cfg = _load_model_config(args.base)
    cfg_hidden = args.hidden if args.hidden is not None else _config_hidden_size(cfg)
    cfg_num_layers = args.num_layers if args.num_layers is not None else _config_num_layers(cfg)

    base = StreamingSafetensors(args.base)
    ablit = StreamingSafetensors(args.abliterated)

    metadata = {
        "format": FORMAT_ID,
        "mode": args.mode,
        "base_index_sha256": base.index_digest(),
        "abliterated_index_sha256": ablit.index_digest(),
    }

    if args.mode == "direction":
        tensors, hidden, num_layers, max_layer = extract_direction(
            base, ablit, args.tol, config_num_layers=cfg_num_layers, config_hidden=cfg_hidden
        )
        meta_rank = 0
        summary_extra = ""
    else:
        tensors, hidden, num_layers, max_layer, max_residual, skipped_3d = extract_lowrank(
            base, ablit, args.rank, args.tol, config_num_layers=cfg_num_layers, config_hidden=cfg_hidden
        )
        meta_rank = args.rank
        metadata["factor_order"] = "strix_left_A_right_B"
        metadata["max_truncation_residual"] = f"{max_residual:.8g}"
        summary_extra = f" max_rel_residual={max_residual:.6g} skipped_3d={skipped_3d}"

    metadata["hidden"] = str(hidden)
    metadata["num_layers"] = str(num_layers)
    metadata["max_modified_layer"] = str(max_layer)
    metadata["rank"] = str(meta_rank)

    write_safetensors(args.out, tensors, metadata)
    print(
        f"wrote {args.out}: format={FORMAT_ID} mode={args.mode} "
        f"hidden={hidden} num_layers={num_layers} max_modified_layer={max_layer} "
        f"tensors={len(tensors)}{summary_extra}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
