// Root-build integration of the CPU queue double with the existing family adapters.
#include "hy4/ref/hy4_host_ref.hpp"
#include "intel/core/reference.hpp"

#if defined(STRIX_INTEL_TEST_GEMMA4)
#include "gemma4_gpu/fixture.hpp"
#endif
#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void equal_bits(const std::vector<float>& a, const std::vector<float>& b, const char* message) {
    require(!a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
            message);
}

intel::ReferenceOptions options(bool batch) {
    intel::ReferenceOptions result;
    result.batch_submissions = batch;
    result.reuse_scratch = batch;
    result.stats = std::make_shared<intel::ReferenceStats>();
    return result;
}

#if defined(STRIX_INTEL_TEST_GEMMA4)
// Retain the producer schedule, tied head and full per-layer embedding width.
gemma4::ModelManifest make_model() {
    using namespace gemma4;
    ModelManifest model;
    auto& config = model.config;
    config.hidden = 32;
    config.inter = 64;
    config.heads = 4;
    config.kv_heads = 1;
    config.vocab = 37;
    config.window = 8;
    config.max_positions = 32;
    for (std::uint32_t l = 0; l < config.layers; ++l) {
        const bool global = l % 6U == 5U;
        config.layer.push_back({global ? AttentionKind::global : AttentionKind::sliding, 32U,
                                l < 24 ? l : (global ? 23U : 22U)});
    }
    unsigned seed = 17;
    for (const auto& [name, shape] : required_tensors(config)) {
        const bool matrix = shape.size() == 2;
        const auto n = matrix ? static_cast<std::uint32_t>(shape[0]) : 1U;
        const auto k = static_cast<std::uint32_t>(shape.back());
        const auto format = matrix ? WeightFormat::q8_0 : WeightFormat::f32;
        auto data = std::make_shared<std::vector<std::uint8_t>>(fixture::packed(format, n, k, seed++));
        if (!matrix) {
            const float scale = name.ends_with("layer_scalar") ? 0.875F : 0.5F;
            for (std::size_t i = 0; i < k; ++i) std::memcpy(data->data() + i * sizeof(float), &scale, sizeof(float));
        }
        model.tensors.push_back({name, shape, {data->data(), n, k, packed_row_bytes(format, k), format}, {}});
        model.storage.push_back(data);
    }
    return model;
}
#endif
} // namespace

void intel_hy4_schedule_test() {
    sycl::test::execute = true;
    const auto config = hy4::Config::tiny();
    auto weights = hy4::synthetic_weights(config, 7);
    const auto control = options(false), candidate = options(true);
    auto baseline = intel::open_routed_reference(intel::LinearPolicy::reference, control);
    auto batched = intel::open_routed_reference(intel::LinearPolicy::reference, candidate);
    hy4::HostRef a(config, *weights, baseline.get()), b(config, *weights, batched.get());
    for (const auto token : {1U, 7U, 9U}) {
        const auto before = candidate.stats->allocations;
        equal_bits(a.step(token), b.step(token), "HY4 full logits");
        require(a.next_token() == b.next_token() && a.position() == b.position(), "HY4 token");
        for (const bool normed : {false, true}) equal_bits(a.last_hidden(normed), b.last_hidden(normed), "HY4 hidden");
        for (std::uint32_t l = 0; l < config.layers; ++l)
            equal_bits(a.latent_row(l, a.position() - 1), b.latent_row(l, b.position() - 1), "HY4 latent state");
        if (before) require(before == candidate.stats->allocations, "HY4 warm scratch grew");
    }
    require(candidate.stats->operators && candidate.stats->operators == candidate.stats->waits &&
            candidate.stats->operators == control.stats->operators && control.stats->waits > candidate.stats->waits,
            "HY4 operator completions");
    require(candidate.stats->fp32_weight_bytes && candidate.stats->fp32_weight_bytes == control.stats->fp32_weight_bytes,
            "HY4 per-call weight upload contract");
    const auto expert_bytes = 3ULL * config.latent * config.expert_ff * sizeof(float);
    std::uint64_t routed_layers = 0;
    for (const auto dense : config.dense) if (!dense) ++routed_layers;
    const auto expected = routed_layers * a.position() * config.top_k * expert_bytes;
    require(expected && expected == candidate.stats->selected_expert_bytes && expected == control.stats->selected_expert_bytes &&
            expected < candidate.stats->fp32_weight_bytes, "HY4 selected expert transfer accounting");
}

#if defined(STRIX_INTEL_TEST_GEMMA4)
void intel_gemma4_schedule_test() {
    using namespace gemma4;
    sycl::test::execute = true;
    const auto model = make_model();
    const fixture::Tables tables(model.config.max_positions);
    const auto control = options(false);
    auto candidate = options(true);
    candidate.gather_image_limit = 16U * 1024U;
    HostTarget a(bind_host_weights(model), tables.view(), 1, {}, intel::open_reference(control));
    HostTarget b(bind_host_weights(model), tables.view(), 1, {}, intel::open_reference(candidate));
    HostStream sa(model.config), sb(model.config);
    for (const std::size_t count : {1U, 8U, 1U}) {
        // First roll the exact same rows back, then commit a prefix and resume.
        for (const bool commit : {false, true}) {
            const auto prior = sa.digest();
            auto ta = sa.begin(), tb = sb.begin();
            std::vector<RowPlan> rows;
            for (std::size_t i = 0; i < count; ++i)
                rows.push_back({0, 0, sa.frontier() + i, static_cast<std::uint32_t>(3 + i), ta.get(), i, true, true});
            const auto before_a = *control.stats, before_b = *candidate.stats;
            const auto x = a.forward_rows(rows);
            for (auto& row : rows) row.transaction = tb.get();
            const auto y = b.forward_rows(rows);
            equal_bits(x.logits, y.logits, "Gemma full logits");
            equal_bits(x.hidden, y.hidden, "Gemma hidden");
            equal_bits(x.taps, y.taps, "Gemma layer taps");
            require(sa.digest() == prior && sb.digest() == prior, "tentative KV became visible");
            require(candidate.stats->waits - before_b.waits == (count == 1 ? 756U : 2156U) &&
                    candidate.stats->operators == candidate.stats->waits &&
                    candidate.stats->kernels == control.stats->kernels, "Gemma operator boundaries");
            require(candidate.stats->staged_row_bytes - before_b.staged_row_bytes == count * 11424U,
                    "only packed per-layer embedding rows should be staged");
            if (commit) {
                require(control.stats->waits - before_a.waits == (count == 1 ? 2736U : 8728U) &&
                        control.stats->allocations - before_a.allocations == (count == 1 ? 1914U : 6044U),
                        "Gemma warm control changed");
                require(candidate.stats->allocations == before_b.allocations, "Gemma fixed-shape scratch grew");
                const auto prefix = count == 1 ? 1U : 7U;
                ta->commit(prefix);
                tb->commit(prefix);
                require(sa.frontier() == sb.frontier() && sa.digest() == sb.digest(), "committed KV state");
            }
        }
    }
}
#endif
