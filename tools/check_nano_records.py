r"""Gate one complete Nano log per invocation against a private all-time ledger.

Example (capture stdout and stderr together):
  python tools/check_nano_records.py run.log --ledger ../nano.json --hardware GPU \
    --backend cuda --profile exact --mtp off --workload cloned-512x128 \
    --eos-mode ignore --concurrency 4 --tolerance 0.5

Use distinct workload names for different prompts, lengths and slot policies.
--update attests that the run was independently verified. DISTINCT reports no
parity test. Exit 0 for accepted runs, 1 for regression or mismatch, 2 for errors.
"""
import argparse
import json
import os
from fractions import Fraction
from pathlib import Path
import re
import sys
import tempfile

FIELDS = ("hardware", "backend", "profile", "mtp", "workload", "eos_mode", "concurrency")
METRICS = ("prefill_tps", "decode_agg_tps", "decode_slot_tps", "vram_gib")
NUMBER = r"[0-9]+(?:\.[0-9]+)?"
RATE = rf"(?<![\w.+-])({NUMBER})\s+tok/s\b"


def parse_log(log, concurrency):
    def one(pattern, label):
        matches = re.findall(pattern, log, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f"expected one {label}, found {len(matches)}")
        return matches[0]

    prefill = one(r"^[ \t]*Prefill:(.*)$", "Prefill line")
    count, mode, decode = one(
        r"^[ \t]*Decode(?: \(C=(\d+)( distinct| cloned)?\))?:(.*)$", "Decode line")
    if int(count or 1) != concurrency:
        raise ValueError("Decode concurrency differs from key")
    rates = re.findall(RATE, prefill)
    if len(rates) != 1:
        raise ValueError("invalid Prefill throughput")
    parity = "N/A"
    if concurrency > 1 or "slot_parity=" in log:
        parity = one(r"\bslot_parity=(\w+)", "slot_parity")
        expected = "DISTINCT" if mode == " distinct" else "EXACT"
        if parity not in (expected, "MISMATCH"):
            raise ValueError(f"expected slot_parity={expected}")
    pair = re.search(RATE + r" agg,\s*" + RATE + r"/slot\b", decode)
    single = re.search(RATE + r"(?=\)|,)", decode)
    if pair:
        agg, slot = pair.groups()
    elif single and (concurrency == 1 or mode):
        agg = single[1]
        slot = str(Fraction(agg) / concurrency)
    else:
        raise ValueError("missing or invalid Decode throughput")
    samples = re.findall(rf"\bVRAM\s*[:=]\s*({NUMBER})(?:\s*/\s*{NUMBER})?\s+GiB\b", log)
    if not samples or len(samples) != len(re.findall(r"\bVRAM\s*[:=]", log)):
        raise ValueError("missing or invalid VRAM in GiB")
    values = (rates[0], agg, slot, max(samples, key=Fraction))
    if any(Fraction(v) <= 0 for v in values):
        raise ValueError("metrics must be positive")
    return dict(zip(METRICS, values)), parity


def read_ledger(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object keyed by encoded run tuples")
    for key, row in data.items():
        parts = json.loads(key)
        if (not isinstance(parts, list) or len(parts) != len(FIELDS)
                or json.dumps(parts, separators=(",", ":")) != key
                or not isinstance(row, dict) or set(row) != set(METRICS)
                or any(not isinstance(v, str) or Fraction(v) <= 0 for v in row.values())):
            raise ValueError(f"invalid ledger entry {key}")
    return data


def write_ledger(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                     delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(data, out, sort_keys=True, indent=2)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(temp, path)
        finally:
            out.close()
            temp.unlink(missing_ok=True)


def gate(path, key, values, parity, tolerance, update, report=print):
    data = read_ledger(path)
    best = data.get(key, {}).copy()
    failed = parity == "MISMATCH"
    report(f"key={key} slot_parity={parity} tolerance={tolerance}%")
    for name, value in values.items():
        old = best.get(name)
        if old is None:
            report(f"{name} NEW KEY candidate={value} delta=n/a")
            best[name] = value
            continue
        delta = 100 * (Fraction(value) - Fraction(old)) / Fraction(old)
        gain = -delta if name == "vram_gib" else delta
        if gain < -tolerance:
            status = "REGRESSION"
            failed = True
        elif gain > 0:
            status = "RECORD"
            best[name] = value
        else:
            status = "TIE" if not gain else "WITHIN TOLERANCE"
        report(f"{name} {status} best={old} candidate={value} "
               f"delta={float(delta):+.6f}% (exact {delta}%)")
    if failed:
        report("FAIL ledger unchanged")
        return 1
    if update and best != data.get(key):
        data[key] = best
        write_ledger(path, data)
        report("PASS ledger updated")
    else:
        report("PASS ledger unchanged")
    return 0


def smoke():
    from unittest.mock import patch

    log = ("load | VRAM=8 / 24 GiB\nsetup | VRAM=10 / 24 GiB\n"
           "Prefill: 100 tok in 1 s (100 tok/s)\n"
           "Decode (C=2): 40 tok (20 tok/slot) in 1 s "
           "(40 tok/s agg, 20 tok/s/slot) | slot_parity=EXACT\n")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "records.json"
        key = '["gpu","cuda","exact","off","test","ignore",2]'
        values, parity = parse_log(log, 2)
        assert values["vram_gib"] == "10" and parity == "EXACT"

        def run(expected, *, k=key, update=True, tol=0, check=parity, **changes):
            code = gate(path, k, values | changes, check, tol, update, lambda _: None)
            assert code == expected

        run(0, update=False)
        assert not path.exists()
        run(0)
        run(0, k=key.replace("gpu", "gpu2"))
        assert len(read_ledger(path)) == 2
        run(0, prefill_tps="110", vram_gib="9")
        values.update(prefill_tps="110", vram_gib="9")
        before = path.read_bytes()
        run(0)
        run(0, tol=1, prefill_tps="108.9")
        run(1, tol=1, prefill_tps="108.899", decode_agg_tps="50")
        for metric in METRICS:
            run(1, **{metric: "10" if metric == "vram_gib" else "1"})
        run(1, check="MISMATCH", prefill_tps="120")
        with patch.object(os, "replace", side_effect=OSError("simulated failure")):
            try:
                run(0, prefill_tps="120")
            except OSError as exc:
                assert str(exc) == "simulated failure"
            else:
                raise AssertionError("replacement not attempted")
        assert path.read_bytes() == before and list(path.parent.iterdir()) == [path]
        single = log.split("Decode")[0] + "Decode: 20 tok in 1 s (20 tok/s)\n"
        assert parse_log(single, 1)[0]["decode_slot_tps"] == "20"
    print("PASS smoke: parsing, missing keys, wins, ties, tolerance, regressions, parity, atomic update and rollback")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?", default="-", help="benchmark log (default stdin)")
    parser.add_argument("--ledger", type=Path)
    for field in FIELDS:
        parser.add_argument("--" + field.replace("_", "-"), type=int if field == "concurrency" else str.strip)
    parser.add_argument("--tolerance", default="0", help="allowed regression in percent (default 0)")
    parser.add_argument("--update", action="store_true", help="save verified improvements on pass")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
        return 0
    parts = [getattr(args, field) for field in FIELDS]
    if not args.ledger or not all(parts) or args.concurrency < 1:
        parser.error("--ledger and all seven key fields are required with positive concurrency")
    if not re.fullmatch(NUMBER, args.tolerance):
        parser.error("--tolerance must be a nonnegative decimal percentage")
    key = json.dumps(parts, separators=(",", ":"))
    try:
        log = sys.stdin.read() if args.log == "-" else Path(args.log).read_text(encoding="utf-8-sig")
        values, parity = parse_log(log, args.concurrency)
        if args.update:
            lock = args.ledger.with_name(args.ledger.name + ".lock")
            lock.touch(exist_ok=False)
            try:
                return gate(args.ledger, key, values, parity, Fraction(args.tolerance), True)
            finally:
                lock.unlink()
        return gate(args.ledger, key, values, parity, Fraction(args.tolerance), False)
    except (OSError, ValueError, ZeroDivisionError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
