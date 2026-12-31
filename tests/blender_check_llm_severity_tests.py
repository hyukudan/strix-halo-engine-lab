"""Host-only checks for ranking violations in compact feedback."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.blender_check import llm  # noqa: E402


class FeedbackSeverityTests(unittest.TestCase):
    def test_forward_axis_category(self):
        self.assertEqual(llm.checker_category({"code": "axis_forward_mismatch"}), "frame")

    def test_top_three_rank_relative_shortfalls_with_excesses(self):
        failures = [
            {"code": "boundary_edges", "measured": 11, "limit": 10},
            {"code": "contact_penetration", "measured": 3, "limit": 2},
            {"code": "silhouette_iou", "measured": 0.2, "limit": 0.8},
            {"code": "axis_up_mismatch", "measured": -0.5, "limit": 0.5},
        ]
        doc = json.loads(llm.format_feedback(turn=1, decision="test", state_label="", failures=failures))
        self.assertEqual([v["check"] for v in doc["why"]], ["frame", "silhouette_iou", "contact"])

    def test_scalar_bounds(self):
        for code, measured, limit, expected in (
            ("axis_dot", 0.25, 0.5, 0.5),
            ("axis_forward_mismatch", -0.25, 0, 0.25),
            ("silhouette_iou", 0.9, 0.8, 0),
            ("contact_penetration", 5, 2, 1.5),
            ("contact_penetration", 1, 2, 0),
            ("boundary_edges", 3, 0, 3),
        ):
            with self.subTest(code=code, measured=measured):
                row = {"code": code, "measured": measured, "limit": limit}
                self.assertEqual(llm._failure_severity(row), expected)

    def test_missing_or_invalid_numbers_use_existing_fallbacks(self):
        for fields in ({}, {"measured": None, "limit": 1}, {"measured": 0, "limit": "unknown"}):
            row = {"code": "axis_dot", **fields}
            self.assertEqual(llm._failure_severity(row), 0)
            self.assertEqual(llm._failure_severity(dict(row, severity=2)), 2)
