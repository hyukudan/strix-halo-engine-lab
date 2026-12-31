"""Run independent CPU-only pre-push checks from any directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def fnv1a(data):
    value = 14695981039346656037
    for byte in data.replace(b"\r", b""):
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return value


def receipts(root):
    # Reuse the scope owned by the C++ test so new sources also fail locally.
    tests = root / "tests"
    cpp = (tests / "minimax_route_identity_tests.cpp").read_text(encoding="utf8")
    rules = cpp.split("scope_rules[] = {", 1)[1].split("\n};", 1)[0]
    exact = cpp.split("exact_scope_files[] = {", 1)[1].split("};", 1)[0]
    scope = {"CMakeLists.txt", *re.findall(r'"([^"]+)"', re.sub(r"//.*", "", exact))}
    errors = []
    for line in rules.strip().splitlines():
        match = re.match(r'\s*\{"([^"]+)", "([^"]*)", (true|false),', line)
        if not match:
            raise ValueError(f"unrecognized scope rule {line}")
        directory, prefix, recursive = match.groups()
        folder = root / directory
        if not folder.is_dir():
            errors.append(f"missing scope directory {directory}")
        files = folder.rglob("*") if recursive == "true" else folder.iterdir()
        scope.update(p.relative_to(root).as_posix() for p in files
                     if p.name.startswith(prefix) and p.is_file())

    manifest = tests / "minimax_route_identity_sources.inc"
    seen = set()
    for number, line in enumerate(manifest.read_text(encoding="utf8").splitlines(), 1):
        line = line.partition("//")[0].strip()
        if not line:
            continue
        match = re.fullmatch(r'\{"([^"]+)",\s*0x([\da-fA-F]+)ULL\},?', line)
        if not match:
            errors.append(f"{manifest.name}:{number} malformed receipt")
            continue
        path, digest = match.groups()
        if path in seen:
            errors.append(f"duplicate receipt {path}")
        seen.add(path)
        if path not in scope:
            errors.append(f"outside scope {path}")
        elif not (root / path).is_file() or fnv1a((root / path).read_bytes()) != int(digest, 16):
            errors.append(f"stale receipt {path}")
    return errors + [f"missing receipt {path}" for path in sorted(scope - seen)]


def run(command):
    start = time.monotonic()
    try:
        if command is None:
            errors = receipts(ROOT)
            failed, output = bool(errors), "\n".join(errors)
        else:
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", *command],
                                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf8", errors="replace")
            failed, output = result.returncode != 0, result.stdout
    except Exception as exc:
        failed, output = True, str(exc)
    return failed, time.monotonic() - start, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-levers", action="store_true", help="fail on lever registry drift")
    args = parser.parse_args()
    checks = {
        "Layering": ["-I", "tools/ci/check_layering.py"],
        "Switch census": ["tools/env_switch_census.py", "--check", "--root", "."],
        "Declines": ["tools/ci/check_declines.py", "--base", "HEAD^1"],
        "Lever registry": ["tools/levers_registry_gen.py", "--check"],
        "CI tests": ["-m", "unittest", "discover", "-s", "tools/ci"],
        "Blender tests": ["-m", "unittest", "discover", "-s", "tests", "-p", "blender_check*tests.py"],
        "MiniMax receipts": None,
        "Model registrations": ["tools/new_model.py", "--check"],
    }
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(checks)) as pool:
        results = list(pool.map(run, checks.values()))
    failures = 0
    print("Check                  Result    Time")
    for name, (failed, duration, output) in zip(checks, results):
        advisory = (name == "Lever registry" and not args.strict_levers
                    and output.startswith("levers registry: stale "))
        status = "PASS" if not failed else "WARN" if advisory else "FAIL"
        failures += status == "FAIL"
        print(f"{name:22} {status:5} {duration:6.1f}s")
    print(f"{failures} failed in {time.monotonic() - start:.1f}s")
    for name, (failed, _, output) in zip(checks, results):
        if failed:
            print(f"\n[{name}]\n{output.strip()}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
