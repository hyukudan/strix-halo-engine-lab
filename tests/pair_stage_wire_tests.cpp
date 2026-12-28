// Unit tests for strix/stage-v1 backend-neutral stage-pipeline wire contract (include/strix/pair/stage_wire.hpp).
#include "strix/pair/stage_wire.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace {

int failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

namespace sw = strix::pair::stage_wire;
namespace st = strix::pair::state;

sw::StageHello make_stage(std::uint32_t idx, std::uint32_t count, std::uint32_t begin, std::uint32_t end,
                          sw::Backend backend, std::uint32_t hidden = 4096U, st::Dtype dtype = st::Dtype::f32,
                          st::Layout layout = st::Layout::row_major, std::uint64_t identity = 0xCAFEBABE12345678ULL,
                          std::uint32_t world = 0U, std::uint32_t tp = 1U, std::uint32_t ep = 1U) {
    sw::StageHello h;
    h.stage_index = idx;
    h.stage_count = count;
    h.layer_begin = begin;
    h.layer_end = end;
    h.hidden_dim = hidden;
    h.dtype = dtype;
    h.layout = layout;
    h.backend = backend;
    h.numeric_identity = identity;
    h.world_size = world == 0U ? count : world;
    h.tp_size = tp;
    h.ep_size = ep;
    return h;
}

template <class Fn>
bool throws_wire_error(Fn&& fn, std::string_view needle = {}) {
    try {
        (void)fn();
    } catch (const sw::WireError& e) {
        return needle.empty() || std::string_view(e.what()).find(needle) != std::string_view::npos;
    } catch (...) {
        return false;
    }
    return false;
}

void test_three_strix_contiguous_chain() {
    // 3x Strix (HIP) contiguous 60-layer pipeline: [0, 20), [20, 40), [40, 60)
    const std::array<sw::StageHello, 3> stages = {
        make_stage(0U, 3U, 0U, 20U, sw::Backend::hip, 5120U, st::Dtype::bf16, st::Layout::row_major),
        make_stage(1U, 3U, 20U, 40U, sw::Backend::hip, 5120U, st::Dtype::bf16, st::Layout::row_major),
        make_stage(2U, 3U, 40U, 60U, sw::Backend::hip, 5120U, st::Dtype::bf16, st::Layout::row_major),
    };

    const auto link01 = sw::validate_stage_link(stages[0], stages[1]);
    const auto link12 = sw::validate_stage_link(stages[1], stages[2]);
    const auto chain = sw::validate_stage_chain(stages);
    CHECK(link01.ok && link01.reason.empty());
    CHECK(link12.ok && link12.reason.empty());
    CHECK(chain.ok && chain.reason.empty());

    // Step header for a 64-token prefill window across stage 0 -> stage 1.
    const auto bytes = sw::checked_residual_bytes(64U, 5120U, st::Dtype::bf16);
    CHECK(bytes.has_value() && *bytes == 64ULL * 5120ULL * 2ULL);
    const sw::StageStepHeader step{
        .request_id = 42ULL,
        .step_id = 1ULL,
        .token_count = 64U,
        .seq_position = 0U,
        .residual_dtype = st::Dtype::bf16,
        .residual_bytes = *bytes,
        .flags = sw::kStepFlagPrefill,
    };
    const auto encoded = sw::encode_step_header(step);
    const auto decoded = sw::decode_step_header(encoded);
    CHECK(decoded.request_id == step.request_id);
    CHECK(decoded.step_id == step.step_id);
    CHECK(decoded.token_count == step.token_count);
    CHECK(decoded.seq_position == step.seq_position);
    CHECK(decoded.residual_dtype == step.residual_dtype);
    CHECK(decoded.residual_bytes == step.residual_bytes);
    CHECK(decoded.flags == step.flags);
    CHECK(sw::validate_step_header(decoded, stages[0], 128U).ok);
}

void test_rtx_cuda_plus_strix_hip_fp32_handoff() {
    // Heterogeneous RTX (CUDA) -> Strix (HIP) 2-stage FP32 residual handoff.
    const auto rtx = make_stage(0U, 2U, 0U, 32U, sw::Backend::cuda, 4096U, st::Dtype::f32, st::Layout::row_major,
                                0x0123456789ABCDEFULL, 2U, 1U, 1U);
    const auto strix = make_stage(1U, 2U, 32U, 64U, sw::Backend::hip, 4096U, st::Dtype::f32, st::Layout::row_major,
                                  0x0123456789ABCDEFULL, 2U, 1U, 1U);

    const auto link = sw::validate_stage_link(rtx, strix);
    CHECK(link.ok && link.reason.empty());
    const std::array<sw::StageHello, 2> chain_stages = {rtx, strix};
    CHECK(sw::validate_stage_chain(chain_stages).ok);

    // Decode step (1 token) FP32 residual handoff.
    const auto decode_bytes = sw::checked_residual_bytes(1U, 4096U, st::Dtype::f32);
    CHECK(decode_bytes.has_value() && *decode_bytes == 4096ULL * 4ULL);
    const sw::StageStepHeader step{
        .request_id = 7ULL,
        .step_id = 128ULL,
        .token_count = 1U,
        .seq_position = 255U,
        .residual_dtype = st::Dtype::f32,
        .residual_bytes = *decode_bytes,
        .flags = sw::kStepFlagDecode | sw::kStepFlagWantLogits,
    };
    const auto wire = sw::encode_step_header(step);
    const auto decoded = sw::decode_step_header(wire);
    CHECK(decoded.request_id == 7ULL && decoded.step_id == 128ULL);
    CHECK(decoded.token_count == 1U && decoded.seq_position == 255U);
    CHECK(decoded.residual_dtype == st::Dtype::f32 && decoded.residual_bytes == 16384ULL);
    CHECK(decoded.flags == (sw::kStepFlagDecode | sw::kStepFlagWantLogits));
    CHECK(sw::validate_step_header(decoded, strix, 1U).ok);

    // Backend tag parsing/naming sanity.
    CHECK(sw::backend_name(sw::Backend::cuda) == "cuda");
    CHECK(sw::backend_name(sw::Backend::hip) == "hip");
    CHECK(sw::backend_name(sw::Backend::cpu) == "cpu");
    CHECK(sw::parse_backend("cuda") == sw::Backend::cuda);
    CHECK(sw::parse_backend("hip") == sw::Backend::hip);
    CHECK(sw::parse_backend("cpu") == sw::Backend::cpu);
    CHECK(!sw::parse_backend("metal").has_value());
}

void test_fail_closed_link_rejections() {
    const auto base0 = make_stage(0U, 2U, 0U, 16U, sw::Backend::hip);
    const auto base1 = make_stage(1U, 2U, 16U, 32U, sw::Backend::hip);
    CHECK(sw::validate_stage_link(base0, base1).ok);

    // Layer gap: [0, 16) -> [17, 32)
    {
        auto b1 = base1;
        b1.layer_begin = 17U;
        const auto res = sw::validate_stage_link(base0, b1);
        CHECK(!res.ok && res.reason.find("gap") != std::string::npos);
    }

    // Layer overlap: [0, 16) -> [15, 32)
    {
        auto b1 = base1;
        b1.layer_begin = 15U;
        const auto res = sw::validate_stage_link(base0, b1);
        CHECK(!res.ok && res.reason.find("overlap") != std::string::npos);
    }

    // Empty / inverted layer range
    {
        auto b0 = base0;
        b0.layer_begin = 16U;
        b0.layer_end = 16U;
        CHECK(!sw::validate_stage_link(b0, base1).ok);
    }

    // Dtype mismatch & unspecified dtype
    {
        auto b1 = base1;
        b1.dtype = st::Dtype::bf16;
        const auto res = sw::validate_stage_link(base0, b1);
        CHECK(!res.ok && res.reason.find("dtype") != std::string::npos);

        auto u0 = base0;
        auto u1 = base1;
        u0.dtype = st::Dtype::unspecified;
        u1.dtype = st::Dtype::unspecified;
        CHECK(!sw::validate_stage_link(u0, u1).ok);
    }

    // Layout mismatch & unspecified layout
    {
        auto b1 = base1;
        b1.layout = st::Layout::planar;
        const auto res = sw::validate_stage_link(base0, b1);
        CHECK(!res.ok && res.reason.find("layout") != std::string::npos);

        auto u0 = base0;
        auto u1 = base1;
        u0.layout = st::Layout::unspecified;
        u1.layout = st::Layout::unspecified;
        CHECK(!sw::validate_stage_link(u0, u1).ok);
    }

    // Hidden dim mismatch & zero hidden dim
    {
        auto b1 = base1;
        b1.hidden_dim = 8192U;
        const auto res = sw::validate_stage_link(base0, b1);
        CHECK(!res.ok && res.reason.find("hidden_dim") != std::string::npos);

        auto z0 = base0;
        auto z1 = base1;
        z0.hidden_dim = 0U;
        z1.hidden_dim = 0U;
        CHECK(!sw::validate_stage_link(z0, z1).ok);
    }

    // Stage count mismatch & stage_count < 2
    {
        auto b1 = base1;
        b1.stage_count = 3U;
        b1.world_size = 3U;
        const auto res = sw::validate_stage_link(base0, b1);
        CHECK(!res.ok && res.reason.find("stage_count") != std::string::npos);

        auto s0 = make_stage(0U, 1U, 0U, 16U, sw::Backend::hip);
        auto s1 = make_stage(1U, 1U, 16U, 32U, sw::Backend::hip);
        CHECK(!sw::validate_stage_link(s0, s1).ok);
    }

    // Non-adjacent stage index (including uint32_t wraparound UINT32_MAX -> 0)
    {
        auto s0 = make_stage(0U, 3U, 0U, 16U, sw::Backend::hip);
        auto s2 = make_stage(2U, 3U, 16U, 32U, sw::Backend::hip);
        CHECK(!sw::validate_stage_link(s0, s2).ok);

        auto wrap_up = make_stage(std::numeric_limits<std::uint32_t>::max(), 2U, 0U, 16U, sw::Backend::hip);
        auto wrap_dn = make_stage(0U, 2U, 16U, 32U, sw::Backend::hip);
        const auto wrap_res = sw::validate_stage_link(wrap_up, wrap_dn);
        CHECK(!wrap_res.ok && wrap_res.reason.find("non-adjacent") != std::string::npos);
    }

    // Strict numeric_identity: zero rejected in strict mode, allowed in non-strict; mismatch always rejected
    {
        auto z0 = base0;
        auto z1 = base1;
        z0.numeric_identity = 0ULL;
        z1.numeric_identity = 0ULL;
        CHECK(!sw::validate_stage_link(z0, z1, true).ok);
        CHECK(sw::validate_stage_link(z0, z1, false).ok);

        auto m1 = base1;
        m1.numeric_identity = base0.numeric_identity + 1ULL;
        CHECK(!sw::validate_stage_link(base0, m1, true).ok);
        CHECK(!sw::validate_stage_link(base0, m1, false).ok);
    }

    // Mixed TP/EP across heterogeneous backends (CUDA -> HIP) must fail closed.
    {
        const auto cuda_tp2 = make_stage(0U, 2U, 0U, 32U, sw::Backend::cuda, 4096U, st::Dtype::f32,
                                         st::Layout::row_major, 0x1111ULL, 4U, 2U, 1U);
        const auto hip_tp2 = make_stage(1U, 2U, 32U, 64U, sw::Backend::hip, 4096U, st::Dtype::f32,
                                        st::Layout::row_major, 0x1111ULL, 4U, 2U, 1U);
        const auto res_tp = sw::validate_stage_link(cuda_tp2, hip_tp2);
        CHECK(!res_tp.ok && res_tp.reason.find("heterogeneous") != std::string::npos);

        const auto cuda_ep2 = make_stage(0U, 2U, 0U, 32U, sw::Backend::cuda, 4096U, st::Dtype::f32,
                                         st::Layout::row_major, 0x1111ULL, 4U, 1U, 2U);
        const auto hip_ep2 = make_stage(1U, 2U, 32U, 64U, sw::Backend::hip, 4096U, st::Dtype::f32,
                                        st::Layout::row_major, 0x1111ULL, 4U, 1U, 2U);
        const auto res_ep = sw::validate_stage_link(cuda_ep2, hip_ep2);
        CHECK(!res_ep.ok && res_ep.reason.find("heterogeneous") != std::string::npos);

        // Implicit intra-stage ranks via world_size > stage_count on heterogeneous link also rejected.
        const auto cuda_w4 = make_stage(0U, 2U, 0U, 32U, sw::Backend::cuda, 4096U, st::Dtype::f32,
                                        st::Layout::row_major, 0x1111ULL, 4U, 1U, 1U);
        const auto hip_w4 = make_stage(1U, 2U, 32U, 64U, sw::Backend::hip, 4096U, st::Dtype::f32,
                                       st::Layout::row_major, 0x1111ULL, 4U, 1U, 1U);
        CHECK(!sw::validate_stage_link(cuda_w4, hip_w4).ok);

        // Homogeneous HIP -> HIP with TP2 is allowed.
        auto hip0_tp2 = cuda_tp2;
        hip0_tp2.backend = sw::Backend::hip;
        CHECK(sw::validate_stage_link(hip0_tp2, hip_tp2).ok);
    }
}

void test_step_header_truncation_and_overflow() {
    const auto negotiated = make_stage(0U, 2U, 0U, 16U, sw::Backend::cuda, 4096U, st::Dtype::f32);
    const sw::StageStepHeader good{
        .request_id = 100ULL,
        .step_id = 5ULL,
        .token_count = 4U,
        .seq_position = 12U,
        .residual_dtype = st::Dtype::f32,
        .residual_bytes = 4ULL * 4096ULL * 4ULL,
        .flags = sw::kStepFlagPrefill,
    };
    const auto encoded = sw::encode_step_header(good);

    // Truncation: empty and every prefix shorter than kStepHeaderBytes must throw WireError.
    CHECK(throws_wire_error([&] { return sw::decode_step_header(std::span<const std::uint8_t>{}); }, "truncated"));
    CHECK(throws_wire_error(
        [&] { return sw::decode_step_header(std::span<const std::uint8_t>(encoded.data(), sw::kStepHeaderBytes - 1U)); },
        "truncated"));

    // Corruption: bad magic, bad version, non-zero reserved byte, bitflip checksum failure.
    {
        auto bad = encoded;
        bad[0] ^= 0xFFU;
        CHECK(throws_wire_error([&] { return sw::decode_step_header(bad); }, "magic"));
    }
    {
        auto bad = encoded;
        bad[4] = 2U;
        CHECK(throws_wire_error([&] { return sw::decode_step_header(bad); }, "version"));
    }
    {
        auto bad = encoded;
        bad[7] = 1U;
        CHECK(throws_wire_error([&] { return sw::decode_step_header(bad); }, "reserved"));
    }
    {
        auto bad = encoded;
        bad[20] ^= 0x01U;
        CHECK(throws_wire_error([&] { return sw::decode_step_header(bad); }, "checksum"));
    }

    // Bounds / overflow: residual_bytes exceeding caller cap rejected on decode and encode.
    CHECK(throws_wire_error([&] { return sw::decode_step_header(encoded, good.residual_bytes - 1U); }, "bounds"));
    {
        auto huge = good;
        huge.residual_bytes = sw::kMaxResidualBytes + 1U;
        CHECK(throws_wire_error([&] { return sw::encode_step_header(huge); }, "bounds"));
    }
    // Zero token_count and seq_position + token_count overflow rejected on encode.
    {
        auto zero_tok = good;
        zero_tok.token_count = 0U;
        CHECK(throws_wire_error([&] { return sw::encode_step_header(zero_tok); }, "token_count"));

        auto pos_ovf = good;
        pos_ovf.seq_position = std::numeric_limits<std::uint32_t>::max() - 1U;
        pos_ovf.token_count = 4U;
        CHECK(throws_wire_error([&] { return sw::encode_step_header(pos_ovf); }, "overflow"));
    }

    // checked_residual_bytes overflow (uint64_t overflow when streams is huge).
    CHECK(!sw::checked_residual_bytes(std::numeric_limits<std::uint32_t>::max(),
                                      std::numeric_limits<std::uint32_t>::max(), st::Dtype::f32,
                                      std::numeric_limits<std::uint32_t>::max())
               .has_value());

    // validate_step_header against negotiated link: rejects dtype mismatch, token cap, and residual_bytes mismatch.
    {
        auto bad_dtype = good;
        bad_dtype.residual_dtype = st::Dtype::bf16;
        CHECK(!sw::validate_step_header(bad_dtype, negotiated, 16U).ok);

        CHECK(!sw::validate_step_header(good, negotiated, 2U).ok);  // token_count 4 > max_tokens 2

        auto bad_size = good;
        bad_size.residual_bytes += 4U;
        CHECK(!sw::validate_step_header(bad_size, negotiated, 16U).ok);
    }
}

}  // namespace

int main() {
    test_three_strix_contiguous_chain();
    test_rtx_cuda_plus_strix_hip_fp32_handoff();
    test_fail_closed_link_rejections();
    test_step_header_truncation_and_overflow();

    if (failures != 0) {
        std::fprintf(stderr, "strix-pair-stage-wire-tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("strix-pair-stage-wire-tests: ok\n");
    return 0;
}
