"""Check one model by name or registry ID, or all registrations (Python 3.11+)."""
import argparse
import ast
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
# Family names whose layering owner has a different spelling.
OWNERS = {"glm5": "glm", "glm_loop": "glm", "hy4_flash": "hy4"}


def check(root, target=None):
    gaps = []

    def read(path, parse=str):
        try:
            return parse((root / path).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, SyntaxError) as exc:
            gaps.append(f"{path}: {exc}")
            return None

    registry = "models/registry.toml"
    rows = (read(registry, tomllib.loads) or {}).get("models", {})
    matrix = "support/matrix.toml"
    support = (read(matrix, tomllib.loads) or {}).get("support", [])
    if not isinstance(support, list):
        gaps.append(f"{matrix}: expected [[support]] rows")
        support = []
    columns = "family format backend arch os function state".split()
    entries = {tuple(str(row.get(k, "")) for k in columns)
               for row in support if isinstance(row, dict)}
    families = {entry[0] for entry in entries}
    docs = "docs/support-matrix.md"
    table = (read(docs) or "").split("## Shared component consumers")[0]
    published = {tuple(cell.strip() for cell in line.split("|")[1:8])
                 for line in table.splitlines() if line.startswith("|") and line.count("|") >= 8}
    documented = {entry[0] for entry in published}
    layering = "tools/ci/check_layering.py"
    tree = read(layering, ast.parse)
    aliases = {}
    if tree:
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "ALIASES" for t in node.targets):
                try:
                    aliases = ast.literal_eval(node.value)
                except ValueError:
                    gaps.append(f"{layering}: cannot inspect ALIASES")
    models = {}
    if not isinstance(rows, dict):
        gaps.append(f"{registry}: expected models table")
        rows = {}
    for key, row in rows.items():
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            gaps.append(f"{registry}: missing model name for {key}")
            row = {"name": key}
        name = row["name"]
        if name in models:
            gaps.append(f"{registry}: duplicate name {name}")
        models[name] = row
        if target == key:
            target = name

    names = set(models)
    names.update(p.stem for p in (root / "models").glob("*.toml")
                 if p.stem not in {"registry", "catalog"})
    headers = Path("include/strix/model_data")
    if target is None:
        known = {re.sub(r"[-.]", "_", n) for n in names}
        names.update(p.stem for p in (root / headers).glob("*.hpp") if p.stem not in known)
    else:
        names = {target}
    if not names:
        gaps.append(f"{registry}: no models found")
    selected = set()
    for name in sorted(names):
        if not re.fullmatch(r"[\w-][\w.-]*", name):
            gaps.append(f"{registry}: invalid model name {name!r}")
            continue
        row = models.get(name, {})
        description = f"models/{name}.toml"
        spec = read(description, tomllib.loads)
        if spec is not None and spec.get("name") != name:
            gaps.append(f"{description}: expected name {name}")
        if not row:
            gaps.append(f"{registry}: missing registration for {name}")
        else:
            if row.get("description") != description:
                gaps.append(f"{registry}: expected description {description}")
            if not row.get("family"):
                gaps.append(f"{registry}: missing family for {name}")
        family = row.get("family") or (spec or {}).get("family") or name
        if not isinstance(family, str):
            gaps.append(f"{registry}: invalid family for {name}")
            family = name
        selected.add(family)
        if family not in families:
            gaps.append(f"{matrix}: missing family {family} for {name}")
        if family not in documented:
            gaps.append(f"{docs}: missing family {family} for {name}")
        owner = OWNERS.get(family, family)
        if not aliases.get(owner):
            gaps.append(f"{layering}: missing ALIASES entry {owner} for {name}")
        header = headers / (re.sub(r"[-.]", "_", name) + ".hpp")
        if not (root / header).is_file():
            gaps.append(f"{header.as_posix()}: missing generated header")

    for source, missing in ((docs, entries - published), (matrix, published - entries)):
        for entry in sorted(missing):
            if entry[0] in selected and entry[0] in families & documented:
                gaps.append(f"{source}: missing row {' | '.join(entry)}")

    # Exemptions are per native header, not mandatory for every family.
    sdk = "tools/ci/shared_headers_sdk_free.py"
    if not (root / sdk).is_file() and (root / "tests/shared_headers_sdk_free.py").is_file():
        sdk = "tests/shared_headers_sdk_free.py"
    if not (root / sdk).is_file():
        gaps.append(f"{sdk}: missing SDK header checker")
    else:
        result = subprocess.run([sys.executable, "-B", sdk, "."], cwd=root,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf8", errors="replace")
        if result.returncode:
            gaps.append(f"{sdk}: {result.stdout.strip()}")
    return gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True, help="read-only registration audit")
    parser.add_argument("name", nargs="?", help="model name or registry ID")
    args = parser.parse_args()
    gaps = check(ROOT, args.name)
    if gaps:
        print(*gaps, sep="\n", file=sys.stderr)
        return 1
    print(f"Model registrations OK ({args.name or 'all models'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
