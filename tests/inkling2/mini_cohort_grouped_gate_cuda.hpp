#pragma once

#include "mini_cohort_grouped_gate.hpp"

#include <iostream>

namespace strix::inkling2::test {

enum class CudaCohortGate { grouped_moe, controller, router, wide_dense };

// The first lane supplies the scored rows. The other lanes teacher-force held-out
// windows as well, so route replay includes the actual wide expert assignment mix.
inline int run_grouped_decode_gate(const char* checkpoint, const std::filesystem::path& manifest,
    const std::filesystem::path& output, std::string_view arm, unsigned scored_rows,
    unsigned width = 64U, CudaCohortGate lever = CudaCohortGate::grouped_moe) {
    if (lever == CudaCohortGate::wide_dense) {
        if (width <= serve::ResidentDensePolicy::short_rows || width > serve::ResidentDensePolicy::wide_rows)
            throw std::invalid_argument("wide dense gate expects 33..1024 lanes");
    } else if (width < serve::kCudaControllerMinRows || width > serve::kCudaControllerMaxRows) {
        throw std::invalid_argument("CUDA cohort gate expects 17..128 lanes");
    }
    const bool candidate = grouped_gate_candidate(arm);
    const auto windows = load_grouped_gate(manifest, arm, scored_rows);
    const auto context = grouped_gate_context(windows);
    MiniResidentDecoder decoder(checkpoint, context, std::min(context, 512U), true, false,
                                 weight::kBf16WeightStorage, 0U, false, width);
    decoder.keep_prefill_grouped();
    if (lever == CudaCohortGate::wide_dense) {
        const auto policy = decoder.bind_dense_profile(candidate ? profile::Name::fast : profile::Name::standard);
        if (policy.prefers_cuda_tensor(width) != candidate)
            throw std::invalid_argument("wide dense gate candidate needs a STRIX_SERVE_WIDE_DENSE_GEMM band covering the lane count");
        if (policy.candidate)
            throw std::invalid_argument("wide dense gate requires STRIX_SERVE_WIDE_DENSE_GEMM_CANDIDATE=0");
        std::cerr << "wide dense gate rows=" << width << " gemm="
                  << (candidate ? serve::ResidentDensePolicy::cuda_candidate_identity : "off") << '\n';
    } else if (lever != CudaCohortGate::grouped_moe) {
        const auto policy = decoder.bind_dense_profile(candidate ? profile::Name::fast : profile::Name::standard);
        const bool router = policy.prefers_cuda_router(width);
        const bool controller = serve::controller_fusion_enabled() &&
            policy.prefers_cuda_controller(serve::ResidentAppendKind::decode, width);
        if (policy.prefers_cuda_tensor(width) || router != (candidate && lever == CudaCohortGate::router) ||
            controller != (candidate && lever == CudaCohortGate::controller))
            throw std::invalid_argument("CUDA cohort gate requires exactly the named candidate at this lane count");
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
