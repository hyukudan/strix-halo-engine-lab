#pragma once

#include "inkling2/inkling2_mini_resident_model.hpp"
#include "strix/session/cli_output.hpp"
#include "strix/session/gate_order_null.hpp"
#include "strix/session/head_gate_cli.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <vector>

namespace strix::inkling2::test {

inline int run_hip_decode_wmma_gate(const char* checkpoint, const std::filesystem::path& manifest,
    const std::filesystem::path& output, std::string_view arm, unsigned scored_rows, kv::Form candidate_form) {
    constexpr unsigned depth = 8U;
    if (arm != "REF" && arm != "REF2" && arm != "NULL" && arm != "CAND" && arm != "NULLF" && arm != "CANDF")
        throw std::invalid_argument("attention WMMA gate expects REF, REF2, NULL, CAND, NULLF or CANDF");
    if (scored_rows == 0U || scored_rows % depth != 0U)
        throw std::invalid_argument("attention WMMA gate rows must be a positive multiple of eight");
    const bool null = arm == "NULL" || arm == "NULLF";
    const bool replay = arm == "NULL" || arm == "CAND";
    const bool candidate = arm == "CAND" || arm == "CANDF";
    const auto windows = session::read_head_gate_manifest(manifest, session::HeadGateMode::decode,
                                                           scored_rows, kMaxContext, kOutputVocabulary);
    unsigned context = 0;
    for (const auto& window : windows) context = std::max(context, static_cast<unsigned>(window.ids.size()));
    const auto form = candidate ? candidate_form : kv::Form::bf16;
    MiniResidentDecoder decoder(checkpoint, context, std::min(context, 512U), true, false,
        weight::kBf16WeightStorage, depth, false, 1U, 0U, false, false, true, MiniLowBitRows{}, 1U,
        false, true, form, 0U, false, 0U, 0U, true);
    const auto tier = candidate ? profile::Name::fast : profile::Name::standard;
    if (decoder.step_program_backend().bind_hip_attention_profile(tier) != candidate)
        throw std::invalid_argument("attention WMMA gate requires gfx1151 and STRIX_HIP_DECODE_WMMA=1 on candidate arms");
    if (form == kv::Form::int8_token && !attn_core::dense::hip_paged_int8_read_enabled())
        throw std::invalid_argument("attention WMMA INT8 gate requires the paired paged reader");
    if (!attn_core::dense::packed_hip_decode_attention_enabled())
        throw std::invalid_argument("attention WMMA gate requires packed prepared attention");
    if (decoder.set_verify_rows(1U) == 0U || !decoder.set_slot_windows(true))
        throw std::logic_error("attention WMMA gate declined verify windows");

    std::array<unsigned, depth> picks{};
    std::vector<float> logits(std::size_t{scored_rows} * kOutputVocabulary);
    std::filesystem::create_directories(output / "routes");
    std::filesystem::create_directories(output / "log");
    for (const auto& window : windows) {
        const auto stem = window.name + '.' + std::string(arm);
        const auto dump = output / (window.name + '-' + std::string(arm) + ".f32");
        const auto route = output / "routes" / (stem + ".rte");
        const auto receipt = output / "log" / (stem + ".stderr");
        if (exists(dump) || exists(route) || exists(receipt))
            throw std::invalid_argument("attention WMMA gate output already exists for " + stem);
        const std::span<const unsigned> ids = window.ids;
        decoder.reset_gate_session();
        decoder.prefill_slot(0U, ids.first(ids.size() - scored_rows), true);
        moe::RouteTapConfig config;
        if (replay) config.in_path = (output / "routes" / (window.name + ".REF.rte")).string();
        else config.out_path = route.string();
        moe::RouteTap tap(std::move(config));
        decoder.set_gate_route_tap(&tap);
        if (null) decoder.set_gate_order_null(true);
        const auto suffix = ids.last(scored_rows);
        for (unsigned first = 0U; first < scored_rows; first += depth) {
            const auto chunk = suffix.subspan(first, depth);
            decoder.stage_slot_window(0U, chunk, picks, true);
            for (unsigned row = 0U; row < depth; ++row)
                decoder.read_slot_window_logits(0U, row, std::span(logits).subspan(
                    std::size_t{first + row} * kOutputVocabulary, kOutputVocabulary));
            decoder.commit_slot_window(0U, chunk, depth);
        }
        auto routes = tap.receipt();
        if (null) {
            routes = session::gate_order_null_receipt(std::move(routes), "relative-bias-reverse-fma@1",
                                                      decoder.gate_null_applications(), window.name);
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
