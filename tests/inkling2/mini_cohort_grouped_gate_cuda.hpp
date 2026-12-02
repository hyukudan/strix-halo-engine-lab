#pragma once

#include "mini_cohort_grouped_gate.hpp"

#include <iostream>
#include <optional>

namespace strix::inkling2::test {

inline int run_grouped_decode_gate(const char* checkpoint, const std::filesystem::path& manifest,
    const std::filesystem::path& output, std::string_view arm, unsigned scored_rows,
    std::optional<unsigned> dense_width = {}) {
    const unsigned width = dense_width.value_or(64U);
    if (dense_width && (width <= serve::ResidentDensePolicy::short_rows || width > serve::ResidentDensePolicy::wide_rows))
        throw std::invalid_argument("wide dense gate expects 33..1024 lanes");
    const bool candidate = grouped_gate_candidate(arm);
    const auto windows = load_grouped_gate(manifest, arm, scored_rows);
    const auto context = grouped_gate_context(windows);
    MiniResidentDecoder decoder(checkpoint, context, std::min(context, 512U), true, false,
                                 weight::kBf16WeightStorage, 0U, false, width);
    decoder.keep_prefill_grouped();
    if (dense_width) {
        const auto policy = decoder.bind_dense_profile(candidate ? profile::Name::fast : profile::Name::standard);
        if (policy.prefers_cuda_tensor(width) != candidate)
            throw std::invalid_argument("wide dense gate candidate needs a STRIX_SERVE_WIDE_DENSE_GEMM band covering the lane count");
        if (policy.candidate)
            throw std::invalid_argument("wide dense gate requires STRIX_SERVE_WIDE_DENSE_GEMM_CANDIDATE=0");
        std::cerr << "wide dense gate rows=" << width << " gemm="
                  << (candidate ? serve::ResidentDensePolicy::cuda_candidate_identity : "off") << '\n';
    } else if (candidate) {
        int major = 0, minor = 0;
        const auto device = mini_gpu::current_device();
        mini_gpu::check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "read CUDA SM major");
        mini_gpu::check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "read CUDA SM minor");
        const auto caps = lowprec::grouped_decode_capability(lowprec::capabilities(
            lowprec::device_for_sm(static_cast<unsigned>(major), static_cast<unsigned>(minor))));
        if (caps.min_rows == 0U) throw std::invalid_argument("grouped decode gate requires an SM120 device");
        decoder.set_wide_grouped_decode(caps);
    }
    return capture_grouped_decode_gate(decoder, windows, output, arm, scored_rows, width);
}

} // namespace strix::inkling2::test
