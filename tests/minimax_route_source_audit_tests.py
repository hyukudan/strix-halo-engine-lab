#!/usr/bin/env python3
"""Exercise the production MiniMax source census against disposable scoped trees."""
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
scratch = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else pathlib.Path(tempfile.gettempdir())
binary = pathlib.Path(sys.argv[1]).resolve()

# Read the reviewed tree once, including on slow cross-filesystem mounts.
# Keep one disposable tree. Restore each edited path from the immutable
# snapshot before the next case, avoiding repeated full copies on slow disks.
receipt = (root / "tests/minimax_route_identity_sources.inc").read_text(encoding="utf-8")
paths = re.findall(r'^\{"([^"]+)", 0x[0-9a-fA-F]+ULL\},$', receipt, re.M)
snapshot = {path: (root / path).read_bytes() for path in paths if (root / path).is_file()}


def copy_scope(dest):
    for parent in {(dest / relative).parent for relative in snapshot}:
        parent.mkdir(parents=True, exist_ok=True)
    for relative, data in snapshot.items():
        target = dest / relative
        target.write_bytes(data)


def audit(tree):
    return subprocess.run([str(binary), "--audit-sources", str(tree)], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

with tempfile.TemporaryDirectory(prefix="route-audit-", dir=scratch) as temp:
    tree = pathlib.Path(temp) / "tree"
    copy_scope(tree)
    owner = tree / "include/strix/prefill_headless.hpp"
    baseline_audit = audit(tree)
    # Unrelated stale receipts must not hide a missing receipt for this header.
    assert "include/strix/prefill_headless.hpp" not in baseline_audit.stdout, baseline_audit.stdout
    original = owner.read_bytes()
    for predicate in (b"q.stack_end", b"!q.observed"):
        assert predicate in original
        owner.write_bytes(original.replace(predicate, b"true", 1))
        edited = audit(tree)
        assert edited.returncode != 0 and "include/strix/prefill_headless.hpp" in edited.stdout, edited.stdout
    owner.unlink()
    removed = audit(tree)
    assert removed.returncode != 0 and "include/strix/prefill_headless.hpp" in removed.stdout, removed.stdout

    if len(sys.argv) > 3 and sys.argv[3] == "--headless-only":
        print("PASS shared headless policy edit/removal census (unrelated receipt drift excluded)")
        sys.exit(0)

    owner.write_bytes(original)
    fixtures = root / "tests/minimax_session_shared/fixtures"
    expected = json.loads((fixtures / "baseline.json").read_text(encoding="utf-8"))["fixture_sha256"]
    assert set(expected) == {"requests.json", "legacy_expected.json", "legacy_trace.json"}
    for name, digest in expected.items():
        assert hashlib.sha256((fixtures / name).read_bytes()).hexdigest() == digest, name
    good = audit(tree)
    assert good.returncode == 0, good.stdout
    moved = tree / "src/hip/weight/trellis_sources.hpp"
    original = moved.read_bytes()
    moved.write_bytes(original.replace(b"float materialize(", b"float changed_materialize("))
    changed_helper = audit(tree)
    assert changed_helper.returncode != 0 and "src/hip/weight/trellis_sources.hpp" in changed_helper.stdout, changed_helper.stdout
    moved.write_bytes(original)
    # The historical source snapshot is the reviewed receipt baseline. CRLF
    # must not create a mismatch because the production audit normalizes it.
    crlf = tree / "src/minimax/engine/mm_pack.cpp"
    crlf.write_bytes(crlf.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    normalized = audit(tree)
    assert normalized.returncode == 0, normalized.stdout
    # Moving identical bytes must surface both the lost and the uncovered path.
    renamed = crlf.with_name("relocated_pack.cpp")
    crlf.rename(renamed)
    relocated = audit(tree)
    assert relocated.returncode != 0, relocated.stdout
    assert "stale receipt: src/minimax/engine/mm_pack.cpp" in relocated.stdout, relocated.stdout
    assert "untracked in-scope: src/minimax/engine/relocated_pack.cpp" in relocated.stdout, relocated.stdout
    renamed.rename(crlf)
    victim = tree / "src/minimax/engine/mm_pack.cpp"
    victim.write_bytes(victim.read_bytes() + b"\n// disposable audit drift\n")
    edited = audit(tree)
    assert edited.returncode != 0 and "src/minimax/engine/mm_pack.cpp" in edited.stdout, edited.stdout
    victim.write_bytes(snapshot["src/minimax/engine/mm_pack.cpp"])

    extra = tree / "src/minimax/serve/new_owner.cpp"
    extra.write_text("// new in-scope source\n", encoding="utf-8")
    added = audit(tree)
    assert added.returncode != 0 and "src/minimax/serve/new_owner.cpp" in added.stdout, added.stdout
    extra.unlink()

    owner = tree / "src/session/kv.cpp"
    owner.unlink()
    removed = audit(tree)
    assert removed.returncode != 0 and "src/session/kv.cpp" in removed.stdout, removed.stdout
    owner.write_bytes(snapshot["src/session/kv.cpp"])

    owner.write_bytes(owner.read_bytes() + b"\n// shared owner drift\n")
    result = audit(tree)
    assert result.returncode != 0 and "src/session/kv.cpp" in result.stdout, result.stdout
    owner.write_bytes(snapshot["src/session/kv.cpp"])

    owner = tree / "src/serve/engine.cpp"
    owner.write_bytes(owner.read_bytes() + b"\n// shared queue owner drift\n")
    result = audit(tree)
    assert result.returncode != 0 and "src/serve/engine.cpp" in result.stdout, result.stdout
    owner.write_bytes(snapshot["src/serve/engine.cpp"])

    for relative in ("include/strix/pinned_host.hpp", "include/strix/lever.hpp", "src/dist_communicator.cpp",
                     "include/strix/serve/logit_transform_selection.hpp", "include/strix/token_penalties.hpp",
                     "src/minimax/serve/serve_runtime.cpp", "src/serve/cohort_decode.cpp",
                     "src/core/weight_file_source.hpp", "src/core/weight_load_queue.hpp",
                     "src/weight/adapters/minimax.cpp", "src/weight/adapters/schema.hpp"):
        owner = tree / relative
        original = owner.read_bytes()
        owner.write_bytes(original + b"\n// selector drift\n")
        edited = audit(tree)
        assert edited.returncode != 0 and relative in edited.stdout, edited.stdout
        owner.unlink()
        removed = audit(tree)
        assert removed.returncode != 0 and relative in removed.stdout, removed.stdout
        owner.write_bytes(original)

    # Each relocated selector must be covered independently. The executable
    # emits every stale path in one diagnostic, so these checks can share I/O.
    moved = ("cmake/StrixModelFamilies.cmake", "cmake/StrixServeSources.cmake", "cmake/families/builtin.cmake",
             "include/strix/model_binding.hpp", "include/strix/option_value.hpp", "include/strix/core/parse_number.hpp",
             "include/strix/serve/sampling_cli.hpp", "include/strix/spec/verify/row_rule.hpp")
    for relative in moved:
        (tree / relative).write_bytes(snapshot[relative] + b"\n// binding drift\n")
    extra = "cmake/families/unreviewed.cmake"
    (tree / extra).write_bytes(b"# new family\n")
    result = audit(tree)
    assert result.returncode != 0 and "untracked in-scope: " + extra in result.stdout, result.stdout
    for relative in moved:
        assert "stale receipt: " + relative in result.stdout, result.stdout
        (tree / relative).unlink()
    result = audit(tree)
    for relative in moved:
        assert result.returncode != 0 and "stale receipt: " + relative in result.stdout, result.stdout
    for relative in moved:
        (tree / relative).write_bytes(snapshot[relative])
    (tree / extra).unlink()

    restored = audit(tree)
    assert restored.returncode == 0, restored.stdout

print("PASS frozen fixture hashes, source audit, CRLF normalization, edit, addition and removal checks")
