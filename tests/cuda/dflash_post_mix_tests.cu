// Device unit tests for the CUDA PostMixDrafter (src/spec/dflash/post_mix_drafter.cu,
// src/spec/dflash/post_mix_target.hpp):
//   1. Causal-block DFlash-2 (is_causal=true, GQA-8, block=8) with TargetTapPoint::block_input, Q8_0 lent tables,
//      ring + batched tap capture on a separate producer stream, speculation arm (block_proposer), eager vs
//      STRIX_DFLASH_GRAPH=1 CUDA Graph bit-for-bit proposal parity, and coupled sampling admission.
//   2. Host reference (dflash::Drafter) proposal parity on the same synthetic weights, taps, and dequantized Q8_0 tables.
//   3. Acceptance arm (observe()) with post_mix_stream0 and post_mix_stream_mean (4 residual streams) + BF16 lent tables.
//   4. Non-finite tap fail-closed: a NaN tap closes the plane and declines subsequent drafts.
//   5. Optional real checkpoint smoke (--checkpoint DIR, read-only): loads the real DFlash-2 checkpoint (e.g.
//      Qwen4-35B-A3B-Dflash2) on CUDA with Q8_0 lent tables and checks eager vs CUDA Graph proposal parity.
#include "strix/device/runtime.hpp"
#include "strix/levers.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/dflash/post_mix_drafter.hpp"
#include "strix/weight/formats/ggml_exact.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace dflash = strix::spec::dflash;
namespace gpu = strix::device::native;
namespace sf = strix::weight::scalar_float;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const char* prefix) {
        const auto base = std::filesystem::temp_directory_path();
        for (unsigned attempt = 0U; attempt < 1000U; ++attempt) {
            auto candidate = base / (std::string(prefix) + "_" + std::to_string(attempt));
            std::error_code ec;
            if (std::filesystem::create_directory(candidate, ec) && !ec) {
                path = std::move(candidate);
                return;
            }
        }
        throw std::runtime_error("could not create temporary directory");
    }
    ~TempDir() {
        std::error_code ec;
        if (!path.empty()) std::filesystem::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

constexpr const char* kSyntheticConfig = R"({
    "hidden_size": 128,
    "intermediate_size": 192,
    "head_dim": 128,
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "num_hidden_layers": 2,
    "vocab_size": 96,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000000.0,
    "use_sliding_window": true,
    "sliding_window": 32,
    "is_causal": true,
    "dflash_config": {
        "block_size": 8,
        "mask_token_id": 95,
        "target_layer_ids": [1, 3],
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 32,
        "selector_top_k": 16
    }
})";

void write_synthetic_asset(const std::filesystem::path& dir, std::uint64_t seed) {
    const auto config_path = dir / "config.json";
    {
        std::ofstream out(config_path);
        out << kSyntheticConfig;
        if (!out) throw std::runtime_error("write synthetic config.json");
    }
    const auto config = dflash::load_config(dir);
    const auto weights = dflash::synthetic_weights(config, seed);
    std::string header = "{";
    std::vector<std::uint16_t> data;
    for (const auto& [name, extents] : dflash::inventory(config)) {
        std::string shape;
        for (const auto extent : extents) shape += (shape.empty() ? "" : ",") + std::to_string(extent);
        const auto first = data.size() * sizeof(std::uint16_t);
        for (const float v : weights->tensor(name)) data.push_back(sf::bf16_encode(v));
        if (header.size() > 1U) header += ',';
        header += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + shape + "],\"data_offsets\":[" +
                  std::to_string(first) + "," + std::to_string(data.size() * sizeof(std::uint16_t)) + "]}";
    }
    header += '}';
    while (header.size() % 8U != 0U) header += ' ';
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    const std::uint64_t size = header.size();
    out.write(reinterpret_cast<const char*>(&size), sizeof(size));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(std::span(data).size_bytes()));
    if (!out) throw std::runtime_error("write synthetic model.safetensors");
}

// Quantize a [rows][width] float matrix into GGML Q8_0 (type 8): 34 bytes per 32-element block
// (2-byte IEEE FP16 scale + 32 int8 codes).
std::vector<std::uint8_t> quantize_q8_0(std::span<const float> src, std::uint32_t rows, std::uint32_t width) {
    const std::size_t blocks_per_row = width / 32U;
    std::vector<std::uint8_t> dst(std::size_t{rows} * blocks_per_row * 34U, 0U);
    for (std::uint32_t r = 0U; r < rows; ++r) {
        for (std::size_t b = 0U; b < blocks_per_row; ++b) {
            const float* in = src.data() + std::size_t{r} * width + b * 32U;
            float amax = 0.0F;
            for (unsigned i = 0U; i < 32U; ++i) amax = std::max(amax, std::fabs(in[i]));
            const float scale = amax / 127.0F;
            std::uint16_t d_bits = 0U;
            if (!strix::weight::ieee_half::encode_finite(scale, d_bits))
                throw std::runtime_error("scale out of fp16 range");
            const float d_val = strix::weight::ieee_half::decode(d_bits);
            const float inv = d_val > 0.0F ? 1.0F / d_val : 0.0F;
            std::uint8_t* block = dst.data() + (std::size_t{r} * blocks_per_row + b) * 34U;
            std::memcpy(block, &d_bits, sizeof(d_bits));
            for (unsigned i = 0U; i < 32U; ++i) {
                const int q = std::clamp(static_cast<int>(std::lround(in[i] * inv)), -127, 127);
                block[2U + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
    }
    return dst;
}

std::vector<float> dequantize_q8_0(std::span<const std::uint8_t> src, std::uint32_t rows, std::uint32_t width) {
    const std::size_t blocks_per_row = width / 32U;
    std::vector<float> out(std::size_t{rows} * width, 0.0F);
    for (std::uint32_t r = 0U; r < rows; ++r) {
        for (std::size_t b = 0U; b < blocks_per_row; ++b) {
            const std::uint8_t* block = src.data() + (std::size_t{r} * blocks_per_row + b) * 34U;
            for (std::uint32_t i = 0U; i < 32U; ++i)
                out[std::size_t{r} * width + b * 32U + i] = strix::weight::ggml_exact::q8_0_value(block, i);
        }
    }
    return out;
}

class HostTableTarget final : public dflash::Target {
public:
    HostTableTarget(std::vector<float> embed, std::vector<float> head, std::uint32_t vocab, std::uint32_t hidden)
        : embed_(std::move(embed)), head_(std::move(head)), vocab_(vocab), hidden_(hidden) {}

    void embed(std::uint32_t token, std::span<float> row) override {
        std::memcpy(row.data(), embed_.data() + std::size_t{token} * hidden_, hidden_ * sizeof(float));
    }
    [[nodiscard]] std::uint32_t vocab_out() const override { return vocab_; }
    void head(std::span<const float> rows, std::uint32_t count, std::span<float> logits) override {
        for (std::uint32_t r = 0U; r < count; ++r) {
            for (std::uint32_t v = 0U; v < vocab_; ++v) {
                float sum = 0.0F;
                for (std::uint32_t c = 0U; c < hidden_; ++c)
                    sum += rows[std::size_t{r} * hidden_ + c] * head_[std::size_t{v} * hidden_ + c];
                logits[std::size_t{r} * vocab_ + v] = sum;
            }
        }
    }

private:
    std::vector<float> embed_, head_;
    std::uint32_t vocab_, hidden_;
};

std::vector<std::vector<std::uint32_t>> run_speculation_scenario(
    const std::filesystem::path& dir, const gpu::Buffer<std::uint8_t>& d_embed,
    const gpu::Buffer<std::uint8_t>& d_head, const gpu::Buffer<std::uint16_t>& d_taps_l1,
    const gpu::Buffer<std::uint16_t>& d_taps_l3, std::uint32_t hidden, std::uint32_t vocab,
    bool enable_graph, bool use_ring_batch) {
    strix::levers::publish_and_export("STRIX_DFLASH_GRAPH", enable_graph ? "1" : "0");
    gpu::StreamOwner drafter_stream;
    gpu::StreamOwner producer_stream;

    dflash::PostMixDrafterBinding b;
    b.directory = dir;
    b.tier = strix::profile::Name::standard;
    b.hidden = hidden;
    b.streams = 4U;
    b.target_layers = 6U;
    b.vocab = vocab;
    b.max_positions = 128U;
    b.tap_point = strix::spec::TargetTapPoint::block_input;
    b.embed = d_embed.data();
    b.embed_rows = vocab;
    b.embed_ggml_type = 8U;  // Q8_0
    b.head_table = d_head.data();
    b.head_ggml_type = 8U;   // Q8_0
    b.stream = drafter_stream.get();
    b.schedule.ring_requested = use_ring_batch;
    b.schedule.batch_requested = use_ring_batch;

    dflash::PostMixDrafter drafter(b);
    check(drafter.taps(1U) && drafter.taps(3U) && !drafter.taps(0U) && !drafter.taps(2U),
          "PostMixDrafter::taps reports configured tap layers");
    check(drafter.tap_point() == strix::spec::TargetTapPoint::block_input,
          "PostMixDrafter::tap_point is block_input");
    check(drafter.context_rows() == 32U, "PostMixDrafter::context_rows matches sliding_window");

    auto proposer = drafter.block_proposer();
    check(proposer != nullptr, "block_proposer returns controller");
    check(proposer->sampling(0.8, 42ULL), "CUDA PostMixDrafter admits coupled draft_exact");
    check(proposer->sampling(0.0, 0ULL), "CUDA PostMixDrafter admits greedy sampling(0.0)");

    proposer->begin_sequence();
    const auto capture_range = [&](std::uint64_t begin, std::uint64_t end) {
        const std::uint64_t row_bytes = std::uint64_t{hidden} * sizeof(std::uint16_t);
        for (std::uint64_t p = begin; p < end; ++p) {
            const auto a1 = reinterpret_cast<std::uintptr_t>(d_taps_l1.data() + p * hidden);
            if (use_ring_batch) {
                drafter.capture_step_row({1U, p, a1, row_bytes, 2U, 1ULL, producer_stream.get()});
            } else {
                drafter.capture(1U, reinterpret_cast<const void*>(a1), 2U, p, producer_stream.get());
            }
        }
        for (std::uint64_t p = begin; p < end; ++p) {
            const auto a3 = reinterpret_cast<std::uintptr_t>(d_taps_l3.data() + p * hidden);
            if (use_ring_batch) {
                drafter.capture_step_row({3U, p, a3, row_bytes, 2U, 1ULL, producer_stream.get()});
            } else {
                drafter.capture(3U, reinterpret_cast<const void*>(a3), 2U, p, producer_stream.get());
            }
        }
        if (use_ring_batch) drafter.finish_step();
    };

    // Prefill prompt of 10 positions.
    capture_range(0U, 10U);
    check(drafter.commit_through(10U), "commit_through(10) succeeds after prompt taps");

    std::vector<std::vector<std::uint32_t>> all_proposals;
    std::uint64_t frontier = 10U;
    std::uint32_t pending = 7U;
    constexpr std::array<std::uint32_t, 6> accepted_pattern{3U, 0U, 7U, 2U, 1U, 4U};
    for (std::size_t round = 0U; round < accepted_pattern.size(); ++round) {
        strix::spec::BlockProposal prop;
        proposer->propose(pending, frontier, 7U, prop);
        check(prop.tokens.size() == 7U, "propose produces block - 1 = 7 tokens");
        for (const auto id : prop.tokens) check(id < vocab, "proposed token id in range");
        all_proposals.push_back(prop.tokens);

        // Simulate target verify window of 1 + 7 = 8 rows: capture taps for positions [frontier, frontier + 8),
        // then commit only 1 + accepted rows (rollback unaccepted tail!).
        capture_range(frontier, frontier + 8U);
        const std::uint32_t acc = std::min<std::uint32_t>(accepted_pattern[round],
                                                          static_cast<std::uint32_t>(prop.tokens.size()));
        std::vector<std::uint32_t> emitted;
        for (std::uint32_t j = 0U; j < acc; ++j) emitted.push_back(prop.tokens[j]);
        const std::uint32_t bonus = (pending + 13U + static_cast<std::uint32_t>(round)) % (vocab - 1U);
        emitted.push_back(bonus);
        strix::spec::BlockCycle cycle;
        cycle.pending = pending;
        cycle.position = frontier;
        cycle.emitted = emitted;
        cycle.verified = static_cast<std::uint32_t>(prop.tokens.size());
        cycle.accepted = acc;
        cycle.proposed = true;
        proposer->committed(cycle);
        frontier += emitted.size();
        pending = bonus;
    }

    const auto stats = drafter.block_stats();
    check(stats.rounds == accepted_pattern.size(), "block_stats records every speculation round");
    const auto json = drafter.head_json();
    check(json.find("\"head\":\"q8_0-in-place\"") != std::string::npos, "head_json reports q8_0-in-place");
    if (use_ring_batch) {
        check(json.find("\"ring_reason\":\"enabled\"") != std::string::npos, "head_json reports ring enabled");
        check(json.find("\"batch\":true") != std::string::npos, "head_json reports tap batch enabled");
    }
    return all_proposals;
}

void test_synthetic_cuda_post_mix() {
    TempDir tmp("strix_cuda_dflash_post_mix");
    write_synthetic_asset(tmp.path, 41U);
    constexpr std::uint32_t hidden = 128U, vocab = 96U, total_positions = 128U;

    std::mt19937_64 rng(12345U);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    std::vector<float> h_embed_f(std::size_t{vocab} * hidden), h_head_f(std::size_t{vocab} * hidden);
    for (auto& v : h_embed_f) v = dist(rng);
    for (auto& v : h_head_f) v = dist(rng);

    const auto h_embed_q8 = quantize_q8_0(h_embed_f, vocab, hidden);
    const auto h_head_q8 = quantize_q8_0(h_head_f, vocab, hidden);
    check(dflash::post_mix_table_bytes(8U, vocab, hidden) == h_embed_q8.size(), "post_mix_table_bytes matches Q8_0");
    check(std::string_view(dflash::post_mix_table_name(8U)) == "q8_0", "post_mix_table_name(8) == q8_0");

    std::vector<std::uint16_t> h_taps_l1(std::size_t{total_positions} * hidden);
    std::vector<std::uint16_t> h_taps_l3(std::size_t{total_positions} * hidden);
    for (auto& x : h_taps_l1) x = sf::bf16_encode(dist(rng));
    for (auto& x : h_taps_l3) x = sf::bf16_encode(dist(rng));

    gpu::StreamOwner upload_stream;
    gpu::Buffer<std::uint8_t> d_embed_q8(h_embed_q8.size()), d_head_q8(h_head_q8.size());
    gpu::Buffer<std::uint16_t> d_taps_l1(h_taps_l1.size()), d_taps_l3(h_taps_l3.size());
    gpu::copy(d_embed_q8.data(), h_embed_q8.data(), h_embed_q8.size(), gpu::host_to_device, upload_stream.get());
    gpu::copy(d_head_q8.data(), h_head_q8.data(), h_head_q8.size(), gpu::host_to_device, upload_stream.get());
    gpu::copy(d_taps_l1.data(), h_taps_l1.data(), h_taps_l1.size() * sizeof(std::uint16_t), gpu::host_to_device,
              upload_stream.get());
    gpu::copy(d_taps_l3.data(), h_taps_l3.data(), h_taps_l3.size() * sizeof(std::uint16_t), gpu::host_to_device,
              upload_stream.get());
    gpu::synchronize(upload_stream.get());

    // 1. Eager vs CUDA Graph parity (flat plane AND ring + batch plane).
    const auto eager_flat =
        run_speculation_scenario(tmp.path, d_embed_q8, d_head_q8, d_taps_l1, d_taps_l3, hidden, vocab, false, false);
    const auto graph_flat =
        run_speculation_scenario(tmp.path, d_embed_q8, d_head_q8, d_taps_l1, d_taps_l3, hidden, vocab, true, false);
    const auto graph_ring =
        run_speculation_scenario(tmp.path, d_embed_q8, d_head_q8, d_taps_l1, d_taps_l3, hidden, vocab, true, true);
    check(eager_flat == graph_flat, "CUDA PostMixDrafter eager == CUDA Graph proposals (flat plane)");
    check(eager_flat == graph_ring, "CUDA PostMixDrafter eager == CUDA Graph proposals (ring + batch plane)");
    std::printf("PASS synthetic CUDA PostMixDrafter speculation + graph parity (%zu rounds)\n", eager_flat.size());

    // 2. Host reference (dflash::Drafter) parity on round 0 (position 10, anchor 7).
    {
        const auto config = dflash::load_config(tmp.path);
        auto weights = dflash::synthetic_weights(config, 41U);
        HostTableTarget host_target(dequantize_q8_0(h_embed_q8, vocab, hidden),
                                    dequantize_q8_0(h_head_q8, vocab, hidden), vocab, hidden);
        dflash::Drafter host_drafter(config, std::move(weights), host_target, 1U);
        std::vector<float> h_ctx(std::size_t{10U} * config.tap_width(), 0.0F);
        for (std::size_t p = 0U; p < 10U; ++p) {
            for (std::size_t c = 0U; c < hidden; ++c) {
                h_ctx[p * config.tap_width() + c] = sf::u2f(std::uint32_t{h_taps_l1[p * hidden + c]} << 16U);
                h_ctx[p * config.tap_width() + hidden + c] = sf::u2f(std::uint32_t{h_taps_l3[p * hidden + c]} << 16U);
            }
        }
        host_drafter.append_context(h_ctx, 10U);
        dflash::Draft host_draft;
        host_drafter.draft(7U, 7U, host_draft, dflash::Path::resident_map);
        check(host_draft.tokens == eager_flat[0],
              "CUDA PostMixDrafter matches host dflash::Drafter proposals on synthetic causal block");
        std::printf("PASS synthetic CUDA PostMixDrafter vs host dflash::Drafter parity\n");
    }

    // 3. Acceptance arm (observe()) with multi-stream residual (post_mix_stream0 & post_mix_stream_mean) + BF16 tables.
    {
        strix::levers::publish_and_export("STRIX_DFLASH_GRAPH", "1");
        std::vector<std::uint16_t> h_embed_bf16(h_embed_f.size()), h_head_bf16(h_head_f.size());
        for (std::size_t i = 0U; i < h_embed_f.size(); ++i) h_embed_bf16[i] = sf::bf16_encode(h_embed_f[i]);
        for (std::size_t i = 0U; i < h_head_f.size(); ++i) h_head_bf16[i] = sf::bf16_encode(h_head_f[i]);
        gpu::Buffer<std::uint16_t> d_embed_bf16(h_embed_bf16.size()), d_head_bf16(h_head_bf16.size());
        gpu::copy(d_embed_bf16.data(), h_embed_bf16.data(), h_embed_bf16.size() * sizeof(std::uint16_t),
                  gpu::host_to_device, upload_stream.get());
        gpu::copy(d_head_bf16.data(), h_head_bf16.data(), h_head_bf16.size() * sizeof(std::uint16_t),
                  gpu::host_to_device, upload_stream.get());

        // 4-stream post-mix source rows (FP32) for 20 positions.
        constexpr std::uint32_t streams = 4U;
        std::vector<float> h_mixed(std::size_t{20U} * streams * hidden);
        for (auto& v : h_mixed) v = dist(rng);
        gpu::Buffer<float> d_mixed(h_mixed.size());
        gpu::copy(d_mixed.data(), h_mixed.data(), h_mixed.size() * sizeof(float), gpu::host_to_device,
                  upload_stream.get());
        gpu::synchronize(upload_stream.get());

        for (const auto point :
             {strix::spec::TargetTapPoint::post_mix_stream0, strix::spec::TargetTapPoint::post_mix_stream_mean}) {
            gpu::StreamOwner drafter_stream, producer_stream;
            dflash::PostMixDrafterBinding b;
            b.directory = tmp.path;
            b.hidden = hidden;
            b.streams = streams;
            b.target_layers = 6U;
            b.vocab = vocab;
            b.max_positions = 64U;
            b.tap_point = point;
            b.embed = reinterpret_cast<const std::uint8_t*>(d_embed_bf16.data());
            b.embed_rows = vocab;
            b.embed_ggml_type = 30U;  // BF16
            b.head_table = reinterpret_cast<const std::uint8_t*>(d_head_bf16.data());
            b.head_ggml_type = 30U;   // BF16
            b.stream = drafter_stream.get();

            dflash::PostMixDrafter drafter(b);
            for (std::uint64_t p = 0U; p < 16U; ++p) {
                const float* row = d_mixed.data() + p * streams * hidden;
                drafter.observe(static_cast<std::uint32_t>((p * 5U + 3U) % (vocab - 1U)), p, p >= 4U);
                drafter.capture(1U, row, sizeof(float), p, producer_stream.get());
                drafter.capture(3U, row, sizeof(float), p, producer_stream.get());
                drafter.commit(p);
            }
            check(drafter.stats().rounds >= 1U && drafter.stats().closed.empty(),
                  "observe() acceptance arm completes rounds without closing plane");
            check(drafter.head_json().find("\"head\":\"bf16-in-place\"") != std::string::npos,
                  "head_json reports bf16-in-place");
        }
        std::printf("PASS synthetic CUDA PostMixDrafter observe() (stream0 & stream_mean, BF16 tables)\n");
    }

    // 4. Non-finite tap fail-closed.
    {
        strix::levers::publish_and_export("STRIX_DFLASH_GRAPH", "0");
        gpu::StreamOwner drafter_stream, producer_stream;
        std::vector<std::uint16_t> h_bad(hidden, sf::bf16_encode(0.25F));
        h_bad[7] = 0x7fc0U;  // BF16 qNaN
        gpu::Buffer<std::uint16_t> d_bad(hidden);
        gpu::copy(d_bad.data(), h_bad.data(), hidden * sizeof(std::uint16_t), gpu::host_to_device,
                  producer_stream.get());

        dflash::PostMixDrafterBinding b;
        b.directory = tmp.path;
        b.hidden = hidden;
        b.streams = 4U;
        b.target_layers = 6U;
        b.vocab = vocab;
        b.max_positions = 64U;
        b.tap_point = strix::spec::TargetTapPoint::block_input;
        b.embed = d_embed_q8.data();
        b.embed_rows = vocab;
        b.embed_ggml_type = 8U;
        b.head_table = d_head_q8.data();
        b.head_ggml_type = 8U;
        b.stream = drafter_stream.get();

        dflash::PostMixDrafter drafter(b);
        auto proposer = drafter.block_proposer();
        proposer->begin_sequence();
        drafter.capture(1U, d_bad.data(), sizeof(std::uint16_t), 0U, producer_stream.get());
        drafter.capture(3U, d_taps_l3.data(), sizeof(std::uint16_t), 0U, producer_stream.get());
        strix::spec::BlockProposal prop;
        proposer->propose(5U, 1U, 7U, prop);
        check(prop.tokens.empty() && !drafter.block_stats().closed.empty(),
              "non-finite tap closes plane and refuses proposal");
        std::printf("PASS synthetic CUDA PostMixDrafter non-finite tap fail-closed (%s)\n",
                    drafter.block_stats().closed.c_str());
    }
}

void test_real_checkpoint(const std::filesystem::path& dir) {
    const auto cfg = dflash::load_config(dir);
    std::printf("INFO real checkpoint %s: layers=%u hidden=%u vocab=%u heads=%u kv_heads=%u block=%u causal=%u taps=%zu\n",
                dir.string().c_str(), cfg.layers, cfg.hidden, cfg.vocab, cfg.heads, cfg.kv_heads, cfg.block,
                static_cast<unsigned>(cfg.causal_block), cfg.target_layers.size());
    std::uint32_t max_tap = 0U;
    for (const auto l : cfg.target_layers) max_tap = std::max(max_tap, l);
    const std::uint32_t target_layers = max_tap + 2U;

    // Build compact deterministic Q8_0 lent tables directly on host (fast periodic blocks) and upload once.
    const std::size_t blocks_per_row = cfg.hidden / 32U;
    const std::size_t row_bytes = blocks_per_row * 34U;
    const std::size_t table_bytes = std::size_t{cfg.vocab} * row_bytes;
    std::vector<std::uint8_t> h_table(table_bytes, 0U);
    std::uint16_t d_bits = 0U;
    (void)strix::weight::ieee_half::encode_finite(0.015625F, d_bits);
    for (std::uint32_t r = 0U; r < cfg.vocab; ++r) {
        std::uint8_t* row = h_table.data() + std::size_t{r} * row_bytes;
        for (std::size_t b = 0U; b < blocks_per_row; ++b) {
            std::uint8_t* blk = row + b * 34U;
            std::memcpy(blk, &d_bits, sizeof(d_bits));
            const std::uint32_t seed = r * 2654435761U + static_cast<std::uint32_t>(b) * 1597334677U;
            for (unsigned i = 0U; i < 32U; ++i) {
                const int q = static_cast<int>(((seed + i * 37U) % 15U)) - 7;
                blk[2U + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
    }

    constexpr std::uint32_t total_positions = 48U;
    std::vector<std::uint16_t> h_taps(cfg.target_layers.size() * total_positions * cfg.hidden, 0U);
    for (std::size_t i = 0U; i < h_taps.size(); ++i) {
        const float val = static_cast<float>(static_cast<int>((i * 19U) % 29U) - 14) / 32.0F;
        h_taps[i] = sf::bf16_encode(val);
    }

    gpu::StreamOwner upload_stream;
    gpu::Buffer<std::uint8_t> d_table(table_bytes);
    gpu::Buffer<std::uint16_t> d_taps(h_taps.size());
    gpu::copy(d_table.data(), h_table.data(), table_bytes, gpu::host_to_device, upload_stream.get());
    gpu::copy(d_taps.data(), h_taps.data(), h_taps.size() * sizeof(std::uint16_t), gpu::host_to_device,
              upload_stream.get());
    gpu::synchronize(upload_stream.get());

    const auto run_once = [&](bool enable_graph) {
        strix::levers::publish_and_export("STRIX_DFLASH_GRAPH", enable_graph ? "1" : "0");
        gpu::StreamOwner drafter_stream, producer_stream;
        dflash::PostMixDrafterBinding b;
        b.directory = dir;
        b.tier = strix::profile::Name::standard;
        b.hidden = cfg.hidden;
        b.streams = 4U;
        b.target_layers = target_layers;
        b.vocab = cfg.vocab;
        b.max_positions = 256U;
        b.tap_point = strix::spec::TargetTapPoint::block_input;
        b.embed = d_table.data();
        b.embed_rows = cfg.vocab;
        b.embed_ggml_type = 8U;
        b.head_table = d_table.data();
        b.head_ggml_type = 8U;
        b.stream = drafter_stream.get();
        b.schedule.ring_requested = false;
        b.schedule.batch_requested = true;

        dflash::PostMixDrafter drafter(b);
        auto proposer = drafter.block_proposer();
        proposer->begin_sequence();

        const auto capture_range = [&](std::uint64_t begin, std::uint64_t end) {
            const std::uint64_t bytes = std::uint64_t{cfg.hidden} * sizeof(std::uint16_t);
            for (std::size_t t = 0U; t < cfg.target_layers.size(); ++t) {
                const auto layer = cfg.target_layers[t];
                const auto* base = d_taps.data() + t * total_positions * cfg.hidden;
                for (std::uint64_t p = begin; p < end; ++p) {
                    drafter.capture_step_row({layer, p, reinterpret_cast<std::uintptr_t>(base + p * cfg.hidden), bytes,
                                              2U, 1ULL, producer_stream.get()});
                }
            }
            drafter.finish_step();
        };

        capture_range(0U, 8U);
        check(drafter.commit_through(8U), "real checkpoint commit_through(8)");

        std::vector<std::vector<std::uint32_t>> out;
        std::uint64_t frontier = 8U;
        std::uint32_t pending = 42U;
        for (unsigned round = 0U; round < 5U; ++round) {
            strix::spec::BlockProposal prop;
            proposer->propose(pending, frontier, cfg.block - 1U, prop);
            check(prop.tokens.size() == cfg.block - 1U, "real checkpoint proposes block - 1 tokens");
            for (const auto id : prop.tokens) check(id < cfg.vocab, "real checkpoint token id in vocab");
            out.push_back(prop.tokens);

            capture_range(frontier, frontier + cfg.block);
            const std::uint32_t acc = round % 3U;
            std::vector<std::uint32_t> emitted;
            for (std::uint32_t j = 0U; j < acc; ++j) emitted.push_back(prop.tokens[j]);
            const std::uint32_t bonus = (pending + 17U + round) % (cfg.vocab - 1U);
            emitted.push_back(bonus);
            strix::spec::BlockCycle cycle;
            cycle.pending = pending;
            cycle.position = frontier;
            cycle.emitted = emitted;
            cycle.verified = static_cast<std::uint32_t>(prop.tokens.size());
            cycle.accepted = acc;
            cycle.proposed = true;
            proposer->committed(cycle);
            frontier += emitted.size();
            pending = bonus;
        }
        return out;
    };

    const auto eager = run_once(false);
    const auto graphed = run_once(true);
    check(eager == graphed, "real checkpoint CUDA PostMixDrafter eager == CUDA Graph proposals");
    std::printf("PASS real checkpoint CUDA PostMixDrafter eager == CUDA Graph (%zu rounds, block=%u)\n",
                eager.size(), cfg.block);
}

}  // namespace

int main(int argc, char** argv) try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP no CUDA device available\n");
        return 77;
    }
    test_synthetic_cuda_post_mix();
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == "--checkpoint") {
            test_real_checkpoint(argv[i + 1]);
            ++i;
        }
    }
    if (failures != 0) {
        std::fprintf(stderr, "FAIL dflash_post_mix_tests (%d failures)\n", failures);
        return 1;
    }
    std::printf("PASS dflash_post_mix_tests\n");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL dflash_post_mix_tests exception: %s\n", error.what());
    return 1;
}
