"""Wiring regressions for GPU-only entry points; arithmetic is tested in C++.

These check fail-closed admission stays before setup. They are not GPU execution
or a substitute for full logits/state comparisons when typed routes are enabled.
"""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RecurrentStateBoundaries(unittest.TestCase):
    def test_cuda_export_rejects_before_device_or_cache_setup_while_resident_admits_typed_state(self):
        source = (ROOT / "src/cuda/models/qwen/qwen_prefill_driver.cu").read_text()
        start = source.index("Prefill::Prefill(const Config& config)")
        startup = source[start:source.index("m.state_layer_floats = recurrent_state_bytes(", start)]
        self.assertIn("if (m.cfg.export_state)", startup)
        self.assertIn("require_f32_recurrent_state(m.state_type,", startup)
        self.assertIn("node handoff has no producer state contract", startup)
        self.assertNotIn("schedule-independent prefill and prefix reuse unqualified", startup)

    def test_tier_policy_wired_into_cuda_and_hip_resolvers(self):
        cuda_opts = (ROOT / "include/strix/cuda/qwen_options.hpp").read_text()
        hip_cfg = (ROOT / "apps/qwen_effective_config.hpp").read_text()
        hip_main = (ROOT / "apps/hip_decode_token_main.cpp").read_text()
        self.assertIn("recurrent_state_policy_for_tier(", cuda_opts)
        self.assertIn("recurrent_state_policy_for_tier(", hip_cfg)
        self.assertIn("recurrent_state_policy_for_tier(", hip_main)

    def test_sender_rejects_before_cached_layout_or_http(self):
        source = (ROOT / "src/cuda/models/qwen/qwen_handoff.cpp").read_text()
        start = source.index("const Layout& Sender::layout()")
        admission = source[start:source.index("if (impl_->have_layout)", start)]
        self.assertIn("require_f32_recurrent_state(recurrent_state_policy().type,", admission)

    def test_policy_uses_governed_environment_reader(self):
        source = (ROOT / "include/strix/recurrent_state_policy.hpp").read_text()
        self.assertNotIn("std::getenv", source)
        # Literal names at the governed read: the lever registry scans literals, and both switches change bits.
        self.assertIn('envcfg::text("STRIX_RECURRENT_STATE")', source)
        self.assertIn('envcfg::text("STRIX_RECURRENT_STATE_ACCUM")', source)

    def test_bit_changing_switches_have_registry_rows(self):
        registry = (ROOT / "include/strix/levers_registry.inc").read_text()
        self.assertIn('{"STRIX_RECURRENT_STATE", "text", "site", "fast",', registry)
        self.assertIn('{"STRIX_RECURRENT_STATE_ACCUM", "text", "site", "turbo",', registry)


if __name__ == "__main__":
    unittest.main()
