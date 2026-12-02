#pragma once

#include "inkling2/inkling2_mini_resident_model.hpp"
#include "strix/session/cli_output.hpp"
#include "strix/session/gate_order_null.hpp"
#include "strix/session/head_gate_cli.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>
#include <vector>

namespace strix::inkling2::test {

// The first lane supplies the scored rows. The other lanes teacher-force held-out
// windows as well, so route replay includes the actual wide expert assignment mix.
inline int run_grouped_decode_gate(const char* checkpoint, const std::filesystem::path& manifest,
    const std::filesystem::path& output, std::string_view arm, unsigned scored_rows,
    std::optional<unsigned> dense_width = {}) {
    const unsigned width = dense_width.value_or(64U);
    if (dense_width && (width <= serve::ResidentDensePolicy::short_rows || width > serve::ResidentDensePolicy::wide_rows))
        throw std::invalid_argument("wide dense gate expects 33..1024 lanes");
    if (arm != "REF" && arm != "REF2" && arm != "NULL" && arm != "CAND" && arm != "NULLF" && arm != "CANDF")
        throw std::invalid_argument("grouped decode gate expects REF, REF2, NULL, CAND, NULLF or CANDF");
    const bool null = arm == "NULL" || arm == "NULLF";
    const bool replay = arm == "NULL" || arm == "CAND";
    const bool candidate = arm == "CAND" || arm == "CANDF";
    const auto windows = session::read_head_gate_manifest(manifest, session::HeadGateMode::decode,
                                                           scored_rows, kMaxContext, kOutputVocabulary);
    unsigned context = 0;
    for (const auto& window : windows) context = std::max(context, static_cast<unsigned>(window.ids.size()));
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
    decoder.allocate_slots(width);
    std::vector<unsigned> lanes(width), tokens(width), picks(width);
    std::iota(lanes.begin(), lanes.end(), 0U);
    std::vector<std::span<const unsigned>> suffixes(width);
    std::vector<float> logits(std::size_t{scored_rows} * kOutputVocabulary);
    std::filesystem::create_directories(output / "routes");
    std::filesystem::create_directories(output / "log");
    for (std::size_t test = 0; test < windows.size(); ++test) {
        const auto& label = windows[test].name;
        const auto stem = label + '.' + std::string(arm);
        const auto dump = output / (label + '-' + std::string(arm) + ".f32");
        const auto route = output / "routes" / (stem + ".rte");
        const auto receipt = output / "log" / (stem + ".stderr");
        if (exists(dump) || exists(route) || exists(receipt))
            throw std::invalid_argument("grouped decode gate output already exists for " + stem);
        for (const auto lane : lanes) {
            const std::span<const unsigned> ids = windows[(test + lane) % windows.size()].ids;
            const auto prefix = ids.size() - scored_rows;
            decoder.prefill_slot(lane, ids.first(prefix), true);
            suffixes[lane] = ids.last(scored_rows);
        }
        moe::RouteTapConfig config;
        if (replay) config.in_path = (output / "routes" / (label + ".REF.rte")).string();
        else config.out_path = route.string();
        moe::RouteTap tap(std::move(config));
        decoder.set_gate_route_tap(&tap);
        if (null) decoder.set_gate_order_null(true);
        for (unsigned row = 0; row < scored_rows; ++row) {
            for (const auto lane : lanes) tokens[lane] = suffixes[lane][row];
            decoder.decode_slots(lanes, tokens, picks);
            const auto work = decoder.decode_slot_work();
            if (work.passes != 1U || work.max_pass_rows != width)
                throw std::logic_error("grouped decode gate did not execute one wide pass");
            decoder.read_slot_logits(0U, std::span(logits).subspan(std::size_t{row} * kOutputVocabulary,
                                                                   kOutputVocabulary));
        }
        auto routes = tap.receipt();
        if (null) {
            routes = session::gate_order_null_receipt(std::move(routes), "relative-bias-reverse-fma@1",
                                                      decoder.gate_null_applications(), label);
            decoder.set_gate_order_null(false);
        }
        decoder.set_gate_route_tap(nullptr);
        session::write_logits(dump, logits);
        std::ofstream log(receipt);
        log << "strix-route-file/v1 " << routes << '\n';
        log.close();
        if (!log) throw std::runtime_error("could not write " + receipt.string());
    }
    return 0;
}

} // namespace strix::inkling2::test
