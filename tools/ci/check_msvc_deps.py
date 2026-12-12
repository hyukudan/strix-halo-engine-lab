"""Verify Ninja decoded MSVC /showIncludes for a library and its test."""
import argparse
import re
import subprocess
import sys


# Both translation units include the header directly. A successful build
# alone cannot detect a mismatched console encoding or include prefix.
CONSUMERS = ('src/cpu/core/select.cpp.obj', 'tests/cpu_backend_host_tests.cpp.obj')
HEADER = '/src/cpu/core/backend.hpp'


def missing_deps(report):
    missing = set(CONSUMERS)
    current = None
    for line in report.replace('\\', '/').splitlines():
        if line.startswith('    '):
            if current and line.rstrip().endswith(HEADER):
                missing.discard(current)
        else:
            current = None
            match = re.fullmatch(r'(.+): #deps [1-9]\d*, deps mtime \d+ \(VALID\)', line)
            if match:
                current = next((name for name in CONSUMERS if match[1].endswith('/' + name)), None)
    return sorted(missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build')
    args = parser.parse_args()
    report = subprocess.check_output(['ninja', '-C', args.build, '-t', 'deps'],
                                     encoding='utf-8', errors='replace')
    missing = missing_deps(report)
    if missing:
        sys.exit(f'Ninja missing valid {HEADER} dependencies for {", ".join(missing)}')
    print(f'Ninja tracked {HEADER} for both CPU dispatch and its host test')


if __name__ == '__main__':
    main()
