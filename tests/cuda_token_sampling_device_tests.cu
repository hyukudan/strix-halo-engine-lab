#include "strix/cuda/token_sampling_device.hpp"
#include "strix/device/runtime.hpp"
#include <cuda_runtime.h>

#include <memory>
#include <stdexcept>

namespace {
constexpr unsigned kDefaultCases = 96U;
}

#define STRIX_TEST_TARGET CudaTokenSamplerDevice
#define STRIX_TEST_DRAFT_SAMPLER CudaTokenDraftSamplerDevice
#define STRIX_TEST_DECIDE cuda_decide_token_for_testing
#define STRIX_TEST_DRAFT cuda_draft_for_testing
#define STRIX_TEST_RT(name) cuda##name
#define STRIX_TEST_PREPARE_RESIDENT cuda_prepare_resident_verify
#define STRIX_TEST_RESIDENT_CASES cuda_resident_cases

#include "token_sampling_resident_cases.inl"
namespace {

void cuda_resident_cases() {
    resident_verify_cases();
    using namespace strix;
    namespace gpu = device::native;
    constexpr unsigned width = 512U, lanes = 64U, vocabulary = 257U;
    gpu::StreamOwner stream;
    gpu::Buffer<float> scores(width * vocabulary);
    std::vector<float> logits(scores.span().size());
    for (std::size_t i = 0U; i < logits.size(); ++i)
        logits[i] = static_cast<float>(static_cast<int>((i * 43U + i / vocabulary * 13U) % 521U) - 260) / 64.0F;
    gpu::copy(scores.data(), logits.data(), scores.span().size_bytes(), gpu::host_to_device, stream.get());
    std::array<DeviceSampleRow, lanes> rows{};
    std::array<DeviceSampleGroup, lanes> groups{};
    std::array<std::unique_ptr<TokenSampler>, lanes> samplers{}, singletons{};
    for (unsigned lane = 0U; lane < lanes; ++lane) {
        TokenSamplingPolicy policy;
        // TokenSampler requires positive temperature. A singleton top-k
        // keeps the greedy half deterministic, including ties.
        policy.temperature = 0.8F;
        policy.top_k = lane % 2U == 0U ? 16U : 1U;
        policy.seed = 731U + lane;
        const TokenSamplerOptions options{.acceptance = SampledAcceptance::coupled, .request_identity = lane + 1U};
        samplers[lane] = std::make_unique<TokenSampler>(policy, options);
        singletons[lane] = std::make_unique<TokenSampler>(policy, options);
        const auto row = lane * 8U + lane % 8U;
        ExecutionBufferAddress address{};
        address.address = reinterpret_cast<std::uintptr_t>(scores.data() + row * vocabulary);
        address.bytes = vocabulary * sizeof(float);
        // Only the final live score of a lane is supplied. Neither the
        // sampled nor last-token greedy lane consumes padded head rows.
        rows[lane] = {address, 79U + lane, nullptr};
        groups[lane] = {samplers[lane].get(), std::span(&rows[lane], 1U)};
    }
    // The device sampler admits up to 16 live rows per batch. Cover all
    // 64 final rows of the padded M512 score buffer in mixed batches.
    constexpr unsigned batch_rows = 16U;
    CudaTokenSamplerDevice batch(vocabulary, batch_rows), singleton(vocabulary, 1U);
    std::vector<TokenDecision> actual;
    for (unsigned first = 0; first < lanes; first += batch_rows) {
        const auto part = batch.decide(std::span(groups).subspan(first, batch_rows), stream.get());
        actual.insert(actual.end(), part.begin(), part.end());
    }
    if (actual.size() != lanes) throw std::runtime_error("M512 sampled extent");
    for (unsigned lane = 0U; lane < lanes; ++lane) {
        const auto expected = singleton.decide(*singletons[lane], groups[lane].rows, stream.get());
        if (expected.size() != 1U || actual[lane].token != expected.front().token ||
            actual[lane].drafted || actual[lane].accepted || actual[lane].residual || actual[lane].forced)
            throw std::runtime_error("M512 sampled or last-token greedy lane differs from M1");
    }
    if (batch.host_fallbacks() != 0U || singleton.host_fallbacks() != 0U)
        throw std::runtime_error("M512 sampled/last-token fixture used a host fallback");
}

}  // namespace

#include "token_sampling_device_cases.inl"
