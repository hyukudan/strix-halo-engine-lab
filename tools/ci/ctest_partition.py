"""Split the registered host CTest names across CI jobs and prove the parts cover every name exactly once.

  split  --registered R.json --moved-regex RE --kept-out K.json --moved-out M.json
         R.json is `ctest --show-only=json-v1`. K.json gets every name RE does not match (fully), M.json every
         name it matches; both are JSON name arrays in registration order (ctest_evidence.py --expected-names).
         Fails when either part is empty or a kept test is disabled.
  union  --registered R.json --part K.json --part M.json [--evidence E.json ...]
         Fails unless the parts are disjoint and together equal the registered names, and every evidence receipt
         (tools/qualification/ctest_evidence.py) reports complete coverage, all requested tests passed, and
         was produced from one of the given parts (its expected-names sha256 matches that part's bytes).

The registered inventory is host coverage only, not native or model qualification.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


def registered_tests(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    names = [row['name'] for row in data['tests']]
    if not names or len(set(names)) != len(names):
        raise ValueError(f'{path}: registered names are empty or not unique')
    return names, data['tests']


def split(names, pattern):
    regex = re.compile(pattern)
    moved = [n for n in names if regex.fullmatch(n)]
    kept = [n for n in names if not regex.fullmatch(n)]
    return kept, moved


def read_part(path):
    raw = Path(path).read_bytes()
    names = json.loads(raw)
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        raise ValueError(f'{path}: a part must be a nonempty JSON array of names')
    if len(set(names)) != len(names):
        raise ValueError(f'{path}: duplicate name in part')
    return names, hashlib.sha256(raw).hexdigest()


def check_union(registered, parts, receipts):
    """parts: [(path, names, sha256)]; receipts: [(path, dict)]. Returns a list of problems (empty = pass)."""
    problems = []
    seen = {}
    for path, names, _ in parts:
        for n in names:
            if n in seen:
                problems.append(f'{n} is in both {seen[n]} and {path}')
            seen[n] = path
    missing = sorted(set(registered) - set(seen))
    extra = sorted(set(seen) - set(registered))
    if missing:
        problems.append(f'{len(missing)} registered name(s) in no part, first: {missing[:5]}')
    if extra:
        problems.append(f'{len(extra)} part name(s) not registered, first: {extra[:5]}')
    by_sha = {sha: (path, names) for path, names, sha in parts}
    for path, receipt in receipts:
        sha = receipt.get('inputs', {}).get('expected_names', {}).get('sha256')
        if sha not in by_sha:
            problems.append(f'{path}: expected names match none of the parts')
            continue
        if receipt.get('expected_tests') != len(by_sha[sha][1]):
            problems.append(f'{path}: expected_tests disagrees with {by_sha[sha][0]}')
        if receipt.get('complete_coverage') is not True or receipt.get('all_requested_tests_passed') is not True:
            problems.append(f'{path}: coverage incomplete or a requested test did not pass')
    covered = {by_sha[r.get('inputs', {}).get('expected_names', {}).get('sha256')][0]
               for _, r in receipts if r.get('inputs', {}).get('expected_names', {}).get('sha256') in by_sha}
    if receipts and covered != {path for path, _, _ in parts}:
        problems.append(f'parts without an evidence receipt: {sorted({p for p, _, _ in parts} - covered)}')
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sp = sub.add_parser('split')
    sp.add_argument('--registered', required=True)
    sp.add_argument('--moved-regex', required=True)
    sp.add_argument('--kept-out', required=True)
    sp.add_argument('--moved-out', required=True)
    up = sub.add_parser('union')
    up.add_argument('--registered', required=True)
    up.add_argument('--part', action='append', required=True)
    up.add_argument('--evidence', action='append', default=[])
    args = ap.parse_args(argv)
    try:
        names, tests = registered_tests(args.registered)
        if args.cmd == 'split':
            kept, moved = split(names, args.moved_regex)
            if not kept or not moved:
                print(f'split: {len(kept)} kept, {len(moved)} moved; both parts must be nonempty', file=sys.stderr)
                return 1
            kept_names = set(kept)
            disabled = [test['name'] for test in tests if test['name'] in kept_names
                        and any(prop['name'] == 'DISABLED' and prop['value']
                                for prop in test.get('properties', []))]
            if disabled:
                print(f'split: DISABLED kept tests: {disabled}', file=sys.stderr)
                return 1
            for path, part in ((args.kept_out, kept), (args.moved_out, moved)):
                Path(path).write_text(json.dumps(part) + '\n', encoding='utf-8')
            print(f'split: {len(names)} registered = {len(kept)} kept + {len(moved)} moved')
            return 0
        parts = [(p, *read_part(p)) for p in args.part]
        receipts = [(p, json.loads(Path(p).read_text(encoding='utf-8'))) for p in args.evidence]
    except (OSError, ValueError, KeyError, TypeError, re.error) as exc:
        print(f'{args.cmd}: {exc}', file=sys.stderr)
        return 2
    problems = check_union(names, parts, receipts)
    for problem in problems:
        print(f'union: {problem}', file=sys.stderr)
    if problems:
        return 1
    print(f'union: {len(names)} registered names = ' + ' + '.join(str(len(n)) for _, n, _ in parts)
          + f', {len(receipts)} receipt(s) complete and passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
