"""Run one deterministic shard of a Python unittest module.

Usage: python -B tools/ci/unittest_shard.py MODULE INDEX COUNT
       python -B tools/ci/unittest_shard.py --verify MODULE

The module's test ids are sorted and test number k runs in shard k % COUNT, so the COUNT shards together
run every test exactly once (a test added later lands in some shard without a list to maintain). A
module that fails to import fails every shard. Skipped methods are not passes. Set UNITTEST_SHARD_DIR
to a fresh directory to record successful methods and verify their union after parallel CTest.
"""
import json
import os
from pathlib import Path
import sys
import unittest


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def shard(tests, index, count):
    ordered = sorted(tests, key=lambda t: t.id())
    return [t for k, t in enumerate(ordered) if k % count == index]


class ShardResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.append(test.id())


def discover(module):
    loader = unittest.TestLoader()
    tests = list(flatten(loader.loadTestsFromName(module)))
    if loader.errors:
        raise ValueError('\n'.join(loader.errors))
    if not tests or len({t.id() for t in tests}) != len(tests):
        raise ValueError(f'{module}: empty or duplicate test IDs')
    return tests


def verify(module, tests, directory):
    files = list(directory.glob('*.json'))
    if not files:
        raise ValueError(f'{module}: no shard results')
    ids = sorted(t.id() for t in tests)
    for index in range(len(files)):
        report = json.loads((directory / f'{index}.json').read_text(encoding='utf-8'))
        expected = ids[index::len(files)]
        if report != {'module': module, 'count': len(files), 'passed': expected}:
            raise ValueError(f'{module}: missing, duplicate or unexpected methods in shard {index}')
    print(f'{module}: all {len(tests)} methods passed exactly once in {len(files)} shards')


def main(argv):
    sys.path.insert(0, os.getcwd())  # import like python -m unittest
    directory = os.environ.get('UNITTEST_SHARD_DIR')
    if len(argv) == 3 and argv[1] == '--verify' and directory:
        verify(argv[2], discover(argv[2]), Path(directory))
        return 0
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    module, index, count = argv[1], int(argv[2]), int(argv[3])
    if count < 1 or not 0 <= index < count:
        print(f'bad shard {index} of {count}', file=sys.stderr)
        return 2
    tests = discover(module)
    picked = shard(tests, index, count)
    print(f'{module}: shard {index}/{count} runs {len(picked)} of {len(tests)} test(s)', flush=True)
    result = unittest.TextTestRunner(verbosity=2, resultclass=ShardResult).run(unittest.TestSuite(picked))
    if not result.wasSuccessful() or result.skipped or result.passed != [t.id() for t in picked]:
        print(f'{module}: shard {index} did not pass every selected method', file=sys.stderr)
        return 1
    if directory:
        path = Path(directory) / f'{index}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            json.dump({'module': module, 'count': count, 'passed': result.passed}, stream, indent=2)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
