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
        self.assertIn("m.cfg.recurrent_state = m.state_type;", startup)
        self.assertIn("m.cfg.recurrent_state_cadence = m.state_cadence;", startup)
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

    def test_sender_and_rtx_import_check_resolved_state_not_tier_unaware_env(self):
        handoff = (ROOT / "src/cuda/models/qwen/qwen_handoff.cpp").read_text()
        start = handoff.index("const Layout& Sender::layout()")
        admission = handoff[start:handoff.index("if (impl_->have_layout)", start)]
        self.assertIn("require_f32_recurrent_state(impl_->opts.recurrent_state,", admission)
        self.assertNotIn("recurrent_state_policy().type", admission)

        rtx_import = (ROOT / "src/rtx_state_import.cpp").read_text()
        rtx_start = rtx_import.index("RtxStateStaging::RtxStateStaging(")
        rtx_admission = rtx_import[rtx_start:rtx_import.index("const auto& l = *layout_;", rtx_start)]
        self.assertIn("require_f32_recurrent_state(layout_->recurrent_state,", rtx_admission)

        hip_cache = (ROOT / "apps/hip_prefix_state_cache.hpp").read_text()
        self.assertIn("l.recurrent_state = recurrent_state_;", hip_cache)
        self.assertIn("require_f32_recurrent_state(recurrent_state_,", hip_cache)

    def test_cuda_turbo_tc_chunked_gdn_supports_bf16_window(self):
        gdn = (ROOT / "src/cuda/models/qwen/qwen_gdn.cu").read_text()
        self.assertIn("launch_scan_c32<RecurrentStateType::bf16>", gdn)
        self.assertIn("launch_scan_c32<RecurrentStateType::f16>", gdn)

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
