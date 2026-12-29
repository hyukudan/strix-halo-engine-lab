#!/usr/bin/env python3
"""Convert CSV or JSON sensitivity rows to a rot-lut table.

JSON accepts a row, an array, or an object containing a rows array.
Supply layer, matrix (or matrix_kind), target_bpw (or bpw), and optional
sensitivity (or sens). An explicit key, entry, tensor or name takes priority
over layer/matrix. Scores alone do not specify an allocation.
"""

import argparse
import csv
import json
import math
import sys
from bisect import bisect_right
from pathlib import Path


def quantize_bpw(bpw, ncrtlt01=False):
    # Match rot_lut_sensitivity.hpp, including upward ties for NCRTLT01.
    thresholds = (2.5, 3.0) if ncrtlt01 else (2.5, 3.0, 3.69, 5.13)
    return (225, 275, 325, 4, 6)[bisect_right(thresholds, bpw)]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        if path.suffix.lower() == ".csv":
            return list(csv.DictReader(src))
        data = json.load(src)
        if isinstance(data, dict):
            return data.get("rows", [data])
        return data


def row_key(row):
    for field in ("key", "entry", "tensor", "name"):
        if row.get(field):
            if not isinstance(row[field], str):
                raise ValueError(f"expected a string for {field}")
            return row[field].strip()
    layer = str(row.get("layer", "")).strip()
    matrix = row.get("matrix_kind") or row.get("matrix")
    if not layer.isascii() or not layer.isdigit() or not isinstance(matrix, str):
        raise ValueError("expected key or layer and matrix")
    kind = matrix.strip().removesuffix(".weight").split(".")[-1]
    if not kind:
        raise ValueError("empty matrix kind")
    return f"layer.{int(layer)}.{kind}"


def number(value, field):
    if isinstance(value, bool) or value is None or value == "":
        raise ValueError(f"expected numeric {field}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite {field}")
    return result


def convert(rows, ncrtlt01=False):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty list of rows")
    table = {}
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"row {index} must be an object")
        key = row_key(row)
        if not key or key.startswith(("#", "[", "{")) or any(c in key for c in "\t\r\n"):
            raise ValueError(f"invalid key at row {index}")
        if key in table:
            raise ValueError(f"duplicate key {key}")
        bpw = number(row.get("target_bpw", row.get("bpw")), "target_bpw")
        if bpw <= 0:
            raise ValueError("target_bpw must be positive")
        score = row.get("sensitivity", row.get("sens"))
        table[key] = dict(key=key, target_bpw=bpw,
                          sensitivity=number(0 if score in (None, "") else score, "sensitivity"),
                          bits_override=quantize_bpw(bpw, ncrtlt01))
    return list(table.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="default stdout")
    parser.add_argument("--format", choices=("tsv", "json"), help="default TSV unless output ends in .json")
    parser.add_argument("--ncrtlt01", action="store_true", help="restrict widths to 225, 275, 325")
    args = parser.parse_args(argv)
    try:
        rows = convert(read_rows(args.report), args.ncrtlt01)
        fmt = args.format or ("json" if args.output and args.output.suffix.lower() == ".json" else "tsv")
        if fmt == "json":
            text = json.dumps(rows, indent=2) + "\n"
        else:
            text = "".join("{key}\t{target_bpw}\t{sensitivity}\t{bits_override}\n".format(**r) for r in rows)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except (OSError, ValueError, TypeError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
