#!/usr/bin/env python3
"""Aggregate expert routing traces into a deterministic residency seed JSON.

Zero external dependencies (Python 3 stdlib only).

Supported input formats (auto-detected by extension, or forced via --format):
  JSONL (one JSON object per non-empty line):
    - {"layer": 0, "experts": [3, 7, 12], "weight": 1.0}
    - {"layer": 0, "ids": [3, 7, 12], "weights": [1.0, 0.5, 0.2]}
    - {"layer": 0, "expert": 3, "count": 5}        (or "expert_id")
    - {"layer": 0, "counts": {"3": 10, "7": 4}}
  CSV (header row required):
    - layer,expert[,count|weight]                  (or expert_id)
    - layer,experts[,count|weight]                 (space/pipe/semicolon-separated)

Outputs:
  - Ranked residency seed order JSON (stdout by default, or --output PATH).
  - Optional tierstream-residency-v2 text seed (--seed-out PATH --sha256 HEX64).
  - Layer hot-coverage statistics (e.g. top-20% experts covering X% of hits).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


LayerCounts = Dict[int, Dict[int, float]]

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SPLIT_RE = re.compile(r"[\s|;,]+")


def _detect_format(path: Path, forced: str) -> str:
    if forced != "auto":
        return forced
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix in (".jsonl", ".ndjson", ".json"):
        return "jsonl"
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            return "jsonl" if stripped.startswith("{") else "csv"
    return "jsonl"


def _add_count(counts: LayerCounts, layer: int, expert: int, weight: float) -> None:
    if layer < 0 or expert < 0:
        raise ValueError(f"negative layer ({layer}) or expert ({expert}) id")
    if weight < 0.0 or not math.isfinite(weight):
        raise ValueError(f"invalid weight ({weight}) for layer {layer} expert {expert}")
    if weight == 0.0:
        return
    bucket = counts[layer]
    bucket[expert] = bucket.get(expert, 0.0) + weight


def _parse_int_list(raw: str) -> List[int]:
    tokens = [tok for tok in _SPLIT_RE.split(raw.strip()) if tok]
    return [int(tok) for tok in tokens]


def _ingest_jsonl(path: Path, counts: LayerCounts) -> int:
    records = 0
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict) or "layer" not in obj:
                raise ValueError(f"{path}:{lineno}: expected object with 'layer' key")
            layer = int(obj["layer"])
            if "counts" in obj and isinstance(obj["counts"], dict):
                for exp_k, val in obj["counts"].items():
                    _add_count(counts, layer, int(exp_k), float(val))
            elif "experts" in obj or "ids" in obj:
                ids = obj.get("experts") if "experts" in obj else obj.get("ids")
                if not isinstance(ids, list):
                    raise ValueError(f"{path}:{lineno}: 'experts'/'ids' must be a list")
                weights = obj.get("weights")
                if weights is not None:
                    if not isinstance(weights, list) or len(weights) != len(ids):
                        raise ValueError(f"{path}:{lineno}: 'weights' length must match 'ids'")
                    for exp_id, w in zip(ids, weights):
                        _add_count(counts, layer, int(exp_id), float(w))
                else:
                    w = float(obj.get("weight", obj.get("count", 1.0)))
                    for exp_id in ids:
                        _add_count(counts, layer, int(exp_id), w)
            elif "expert" in obj or "expert_id" in obj:
                exp_id = int(obj["expert"] if "expert" in obj else obj["expert_id"])
                w = float(obj.get("count", obj.get("weight", 1.0)))
                _add_count(counts, layer, exp_id, w)
            else:
                raise ValueError(
                    f"{path}:{lineno}: expected one of 'experts', 'ids', 'expert', 'expert_id', or 'counts'"
                )
            records += 1
    return records


def _ingest_csv(path: Path, counts: LayerCounts) -> int:
    records = 0
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return 0
        fields = {name.strip().lower(): name for name in reader.fieldnames if name}
        if "layer" not in fields:
            raise ValueError(f"{path}: CSV missing required 'layer' column")
        layer_col = fields["layer"]
        exp_col = fields.get("expert") or fields.get("expert_id")
        exps_col = fields.get("experts") or fields.get("ids")
        weight_col = fields.get("count") or fields.get("weight")
        if not exp_col and not exps_col:
            raise ValueError(f"{path}: CSV missing 'expert', 'expert_id', 'experts', or 'ids' column")
        for lineno, row in enumerate(reader, start=2):
            if not row or not (row.get(layer_col) or "").strip():
                continue
            layer = int(row[layer_col].strip())
            raw_w = row.get(weight_col, "").strip() if weight_col else ""
            weight = float(raw_w) if raw_w else 1.0
            if exps_col and (row.get(exps_col) or "").strip():
                for exp_id in _parse_int_list(row[exps_col]):
                    _add_count(counts, layer, exp_id, weight)
            elif exp_col and (row.get(exp_col) or "").strip():
                _add_count(counts, layer, int(row[exp_col].strip()), weight)
            else:
                raise ValueError(f"{path}:{lineno}: missing expert value")
            records += 1
    return records


def aggregate_traces(paths: Sequence[Path], fmt: str = "auto") -> Tuple[LayerCounts, int]:
    counts: LayerCounts = defaultdict(dict)
    total_records = 0
    for path in sorted(paths, key=lambda p: str(p)):
        detected = _detect_format(path, fmt)
        if detected == "jsonl":
            total_records += _ingest_jsonl(path, counts)
        elif detected == "csv":
            total_records += _ingest_csv(path, counts)
        else:
            raise ValueError(f"unsupported format '{detected}' for {path}")
    return counts, total_records


def _format_count(val: float) -> int | float:
    return int(val) if val.is_integer() else round(val, 6)


def build_prior_report(
    counts: LayerCounts,
    top_fraction: float = 0.20,
    n_experts: Optional[int] = None,
    sha256: Optional[str] = None,
) -> dict:
    if not (0.0 < top_fraction <= 1.0):
        raise ValueError("--top-fraction must be in (0, 1]")
    if n_experts is not None and n_experts <= 0:
        raise ValueError("--n-experts must be > 0")
    if sha256 is not None and not _HEX64_RE.match(sha256):
        raise ValueError("--sha256 must be 64 hex characters")

    layers_out: dict = {}
    global_entries: List[Tuple[float, int, int]] = []
    total_hits = 0.0
    total_top_hits = 0.0
    total_experts_seen = 0
    total_top_k = 0

    for layer in sorted(counts.keys()):
        bucket = counts[layer]
        ranked = sorted(bucket.items(), key=lambda item: (-item[1], item[0]))
        layer_total = sum(w for _, w in ranked)
        denom = n_experts if n_experts is not None else len(ranked)
        top_k = max(1, int(math.ceil(denom * top_fraction))) if denom > 0 else 0
        top_hits = sum(w for _, w in ranked[:top_k])
        coverage = (top_hits / layer_total) if layer_total > 0.0 else 0.0

        total_hits += layer_total
        total_top_hits += top_hits
        total_experts_seen += len(ranked)
        total_top_k += min(top_k, len(ranked))

        for exp_id, w in ranked:
            global_entries.append((-w, layer, exp_id))

        layers_out[str(layer)] = {
            "coverage": round(coverage, 6),
            "experts_seen": len(ranked),
            "ranked_experts": [
                {"count": _format_count(w), "expert": exp_id}
                for exp_id, w in ranked
            ],
            "top_fraction": top_fraction,
            "top_hits": _format_count(top_hits),
            "top_k": top_k,
            "total_hits": _format_count(layer_total),
        }

    global_entries.sort()
    residency_order = [
        {"count": _format_count(-neg_w), "expert": exp_id, "layer": layer}
        for neg_w, layer, exp_id in global_entries
    ]

    overall_coverage = (total_top_hits / total_hits) if total_hits > 0.0 else 0.0
    result = {
        "format": "nemochonk-expert-prior-v1",
        "layers": layers_out,
        "residency_order": residency_order,
        "summary": {
            "coverage": round(overall_coverage, 6),
            "experts_seen": total_experts_seen,
            "layers": len(layers_out),
            "top_fraction": top_fraction,
            "top_hits": _format_count(total_top_hits),
            "top_k_total": total_top_k,
            "total_hits": _format_count(total_hits),
        },
    }
    if sha256 is not None:
        result["sha256"] = sha256.lower()
    if n_experts is not None:
        result["n_experts"] = n_experts
    return result


def write_residency_seed_v2(
    path: Path,
    report: dict,
    sha256: str,
    n_layers: int,
    n_experts: int,
) -> None:
    if not _HEX64_RE.match(sha256):
        raise ValueError("--sha256 must be 64 hex characters for --seed-out")
    if n_layers <= 0 or n_experts <= 0:
        raise ValueError("--layers and --n-experts must be > 0 for --seed-out")
    entries = report["residency_order"]
    lines = [
        f"tierstream-residency-v2 sha256={sha256.lower()} layers={n_layers} "
        f"experts={n_experts} pinned=0 n={len(entries)}"
    ]
    for item in entries:
        count = max(1, int(round(float(item["count"]))))
        lines.append(f"{item['layer']}:{item['expert']}:{count}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_coverage_stats(report: dict, stream) -> None:
    pct = int(round(report["summary"]["top_fraction"] * 100))
    for layer_key, info in report["layers"].items():
        cov = info["coverage"] * 100.0
        print(
            f"layer {layer_key}: {info['experts_seen']} experts seen, "
            f"top-{pct}% ({info['top_k']} experts) cover {cov:.1f}% "
            f"of {info['total_hits']} routed hits",
            file=stream,
        )
    s = report["summary"]
    print(
        f"total: {s['layers']} layers, {s['experts_seen']} (layer,expert) pairs, "
        f"top-{pct}% cover {s['coverage'] * 100.0:.1f}% of {s['total_hits']} routed hits",
        file=stream,
    )


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        trace_a = root / "a.jsonl"
        trace_b = root / "b.csv"
        trace_a.write_text(
            "\n".join(
                [
                    json.dumps({"layer": 0, "experts": [1, 2, 1]}),
                    json.dumps({"layer": 0, "ids": [0, 2, 3], "weights": [1.0, 2.0, 0.5]}),
                    json.dumps({"layer": 1, "counts": {"4": 8, "1": 2, "2": 2}}),
                    json.dumps({"layer": 1, "expert_id": 0, "count": 1}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        trace_b.write_text(
            "\n".join(
                [
                    "layer,expert,count",
                    "0,1,3",
                    "0,4,1",
                    "1,4,2",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Verify determinism across repeated calls and reversed input order.
        c1, n1 = aggregate_traces([trace_a, trace_b])
        c2, n2 = aggregate_traces([trace_b, trace_a])
        assert n1 == 7 and n2 == 7, (n1, n2)
        r1 = build_prior_report(c1, top_fraction=0.20)
        r2 = build_prior_report(c2, top_fraction=0.20)
        j1 = json.dumps(r1, sort_keys=True, indent=2)
        j2 = json.dumps(r2, sort_keys=True, indent=2)
        assert j1 == j2, "non-deterministic output across input order"

        # Layer 0 counts: expert 1 -> 5, expert 2 -> 3, expert 0 -> 1, expert 4 -> 1, expert 3 -> 0.5
        # Total = 10.5; top-20% of 5 experts = 1 expert -> expert 1 covers 5 / 10.5
        l0 = r1["layers"]["0"]
        l0_order = [e["expert"] for e in l0["ranked_experts"]]
        assert l0_order == [1, 2, 0, 4, 3], f"unexpected layer 0 order: {l0_order}"
        assert l0["top_k"] == 1
        assert abs(l0["coverage"] - (5.0 / 10.5)) < 1e-5, l0["coverage"]

        # Layer 1 counts: expert 4 -> 10, expert 1 -> 2, expert 2 -> 2, expert 0 -> 1
        # Tie-breaking between experts 1 and 2 must be ascending expert id.
        l1 = r1["layers"]["1"]
        l1_order = [e["expert"] for e in l1["ranked_experts"]]
        assert l1_order == [4, 1, 2, 0], f"unexpected layer 1 order: {l1_order}"

        # Global residency order: (1,4):10, (0,1):5, (0,2):3, (1,1):2, (1,2):2, (0,0):1, (0,4):1, (1,0):1, (0,3):0.5
        g_order = [(e["layer"], e["expert"]) for e in r1["residency_order"]]
        expected_g = [
            (1, 4), (0, 1), (0, 2), (1, 1), (1, 2),
            (0, 0), (0, 4), (1, 0), (0, 3),
        ]
        assert g_order == expected_g, f"unexpected global order: {g_order}"

        # Verify tierstream-residency-v2 seed output.
        seed_path = root / "seed.txt"
        write_residency_seed_v2(seed_path, r1, "a" * 64, n_layers=2, n_experts=8)
        seed_lines = seed_path.read_text(encoding="utf-8").splitlines()
        assert seed_lines[0] == f"tierstream-residency-v2 sha256={'a'*64} layers=2 experts=8 pinned=0 n=9"
        assert seed_lines[1] == "1:4:10"
        assert seed_lines[2] == "0:1:5"

        print_coverage_stats(r1, sys.stdout)
    print("build_expert_prior.py --self-test: PASS")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate expert routing JSONL/CSV traces into a ranked residency seed JSON."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        help="Input JSONL/CSV trace files.",
    )
    parser.add_argument(
        "--format",
        choices=("auto", "jsonl", "csv"),
        default="auto",
        help="Input trace format (default: auto).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON path (default: stdout).",
    )
    parser.add_argument(
        "--top-fraction",
        type=float,
        default=0.20,
        help="Fraction of experts per layer used for hot-coverage stats (default: 0.20).",
    )
    parser.add_argument(
        "--n-experts",
        type=int,
        help="Total experts per layer (used as coverage denominator and for --seed-out).",
    )
    parser.add_argument(
        "--layers",
        type=int,
        help="Total model layers (required with --seed-out).",
    )
    parser.add_argument(
        "--sha256",
        type=str,
        help="Descriptor SHA-256 hex64 (optional metadata, required with --seed-out).",
    )
    parser.add_argument(
        "--seed-out",
        type=Path,
        help="Optional path to also write a tierstream-residency-v2 seed file.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in determinism, ranking, and coverage tests.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.inputs:
        print("error: --inputs is required unless --self-test is specified", file=sys.stderr)
        return 2
    counts, _ = aggregate_traces(args.inputs, fmt=args.format)
    report = build_prior_report(
        counts,
        top_fraction=args.top_fraction,
        n_experts=args.n_experts,
        sha256=args.sha256,
    )
    payload = json.dumps(report, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
        print_coverage_stats(report, sys.stdout)
    else:
        sys.stdout.write(payload)
        print_coverage_stats(report, sys.stderr)
    if args.seed_out:
        if not args.sha256 or not args.layers or not args.n_experts:
            print("error: --seed-out requires --sha256, --layers, and --n-experts", file=sys.stderr)
            return 2
        write_residency_seed_v2(args.seed_out, report, args.sha256, args.layers, args.n_experts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
