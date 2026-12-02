#pragma once

#include "inkling2/inkling2_mini_resident_model.hpp"
#include "strix/session/cli_output.hpp"
#include "strix/session/gate_order_null.hpp"
#include "strix/session/head_gate_cli.hpp"

#include <filesystem>
#include <fstream>
#include <numeric>
#include <vector>

namespace strix::inkling2::test {

inline bool grouped_gate_candidate(std::string_view arm) noexcept {
    return arm == "CAND" || arm == "CANDF";
}

inline auto load_grouped_gate(const std::filesystem::path& manifest, std::string_view arm, unsigned scored_rows) {
    if (arm != "REF" && arm != "REF2" && arm != "NULL" && arm != "CAND" && arm != "NULLF" && arm != "CANDF")
        throw std::invalid_argument("grouped decode gate expects REF, REF2, NULL, CAND, NULLF or CANDF");
    return session::read_head_gate_manifest(manifest, session::HeadGateMode::decode,
                                            scored_rows, kMaxContext, kOutputVocabulary);
}

inline unsigned grouped_gate_context(std::span<const session::HeadGateWindow> windows) {
    unsigned context = 0U;
    for (const auto& window : windows) context = std::max(context, static_cast<unsigned>(window.ids.size()));
    return context;
}

// The first lane supplies the scored rows. The other lanes teacher-force held-out
// windows as well, so route replay includes the actual wide expert assignment mix.
inline int capture_grouped_decode_gate(MiniResidentDecoder& decoder, std::span<const session::HeadGateWindow> windows,
    const std::filesystem::path& output, std::string_view arm, unsigned scored_rows, unsigned width) {
    const bool null = arm == "NULL" || arm == "NULLF";
    const bool replay = arm == "NULL" || arm == "CAND";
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

#if defined(__HIPCC__)
inline int run_grouped_w6_gate(const char* checkpoint, const std::filesystem::path& manifest,
    const std::filesystem::path& output, std::string_view arm, unsigned scored_rows, unsigned width) {
    if (width != 1U && width != 32U && width != 64U)
        throw std::invalid_argument("grouped W6 gate expects width 1, 32 or 64");
    const auto windows = load_grouped_gate(manifest, arm, scored_rows);
    const auto context = grouped_gate_context(windows);
    profile::Inputs tier;
    tier.profile = grouped_gate_candidate(arm) ? profile::Name::fast : profile::Name::standard;
    tier.env = [candidate = grouped_gate_candidate(arm)](const char* flag) -> const char* {
        return candidate && std::string_view(flag) == "STRIX_INK_W6_TILED_ATTENTION" ? "1" : nullptr;
    };
    const auto formats = mini_tensor_weights(profile::resolve(kMiniProfile, tier), true);
    MiniResidentDecoder decoder(checkpoint, context, std::min(context, 512U), true, false,
        weight::kBf16WeightStorage, 0U, false, width, 0U, false, false, false, {}, width, false, true,
        kv::Form::bf16, 0U, false, 0U, 0U, false, formats);
    decoder.set_wide_served_rows(true);
    decoder.keep_prefill_grouped();
    return capture_grouped_decode_gate(decoder, windows, output, arm, scored_rows, width);
}
#endif

} // namespace strix::inkling2::test
