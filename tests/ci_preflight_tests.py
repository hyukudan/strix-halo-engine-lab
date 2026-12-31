"""CPU-only regression tests for local preflight and registration diagnostics."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import new_model
from tools.ci import preflight


class PreflightTests(unittest.TestCase):
    def test_hash_and_scope(self):
        self.assertEqual(preflight.fnv1a(b"hello"), 0xa430d84680aabd0b)
        self.assertEqual(preflight.fnv1a(b"a\r\nb"), preflight.fnv1a(b"a\nb"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "tests"
            tests.mkdir()
            (tests / "minimax_route_identity_tests.cpp").write_text(
                'scope_rules[] = {\n{"src", "", true, "test"},\n};\nexact_scope_files[] = {};')
            (tests / "minimax_route_identity_sources.inc").write_text(
                '{"CMakeLists.txt", 0x0ULL},\n{"CMakeLists.txt", 0x0ULL},')
            (root / "CMakeLists.txt").write_text("changed")
            (root / "src").mkdir()
            (root / "src/new.hpp").touch()
            errors = preflight.receipts(root)
            self.assertIn("duplicate receipt CMakeLists.txt", errors)
            self.assertIn("stale receipt CMakeLists.txt", errors)
            self.assertIn("missing receipt src/new.hpp", errors)

    def test_only_stale_levers_are_advisory(self):
        def simulate(command):
            if command and command[0].endswith("levers_registry_gen.py"):
                return True, 0.1, message
            return False, 0.1, ""
        for flags, message, expected in [
            ([], "levers registry: stale files", 0),
            (["--strict-levers"], "levers registry: stale files", 1),
            ([], "generator crashed", 1),
        ]:
            with patch.object(sys, "argv", ["preflight", *flags]), patch.object(
                    preflight, "run", simulate), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(preflight.main(), expected)

    def test_all_missing_at_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            gaps = "\n".join(new_model.check(Path(tmp), "new-model"))
            for path in ("models/registry.toml", "models/new-model.toml", "support/matrix.toml",
                         "docs/support-matrix.md", "tools/ci/check_layering.py",
                         "shared_headers_sdk_free.py", "include/strix/model_data/new_model.hpp"):
                self.assertIn(path, gaps)

    def test_orphan_spec_and_device_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, contents in {
                "models/registry.toml": "[models]",
                "models/demo.toml": 'name="demo"\nfamily="demo"',
                "support/matrix.toml": '[[support]]\nfamily="demo"',
                "docs/support-matrix.md": "| demo | fmt | hip | arch | os | cli | declared | |",
                "tools/ci/check_layering.py": 'ALIASES = {"demo": "demo"}',
                "tests/shared_headers_sdk_free.py": 'raise SystemExit("unlisted demo/device.cuh")',
                "include/strix/model_data/demo.hpp": "",
            }.items():
                file = root / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(contents)
            errors = "\n".join(new_model.check(root))
            self.assertIn("missing registration for demo", errors)
            self.assertIn("unlisted demo/device.cuh", errors)
            self.assertIn("missing row", errors)
            self.assertNotIn("missing ALIASES", errors)


if __name__ == "__main__":
    unittest.main()
