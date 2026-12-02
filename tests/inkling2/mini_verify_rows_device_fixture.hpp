#pragma once

#include "inkling2/inkling2_mini_resident_model.hpp"
#include "../mixed_verify_repair_device.hpp"
#if defined(__HIPCC__)
#include "mini_window_program_device_fixture.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::inkling2::test {

// level / round_fold: the verify rows lever (STRIX_INK_VERIFY_ROWS) and the prepared-attention round fold, set on the
// decoder right after construction as configure_mini_decoder does. The reference is the decoder's own per-row decode
// (a one-row decode takes the same route at every level), so level 1 with the fold checks that a partial commit
// restores from the convolution tape the same BF16-rounded K/V history the replayed rows would leave.
inline void verify_rows(const char* checkpoint, weight::FormatId storage, bool packed, unsigned level = 0U,
                        bool round_fold = false, bool wide = false, bool served_window = false,
                        bool graph_replays = false) {
    // Cross a local KV ring wrap and global attention key tile boundaries.
    constexpr unsigned prefix_rows = 2047U;
    constexpr unsigned prefill_chunk = 128U;
    if (wide && !packed) throw std::invalid_argument("--wide requires packed decode");
    const bool served_graphs = MiniForwardBackend::kBackendHip && served_window && graph_replays;
    constexpr unsigned graph_slots = 3U;
    const unsigned max_width = mini_verify_limit(wide, packed);
    const unsigned decode_rows = max_width * (max_width + 1U) / 2U + (wide ? 3U * max_width : 0U);
    // Include full commits, one- and multi-row prefix replay, and discard.
    constexpr std::array<unsigned, kMiniMaxVerifyRows - 1U> kept_rows{2U, 1U, 4U, 3U, 6U, 0U, 8U};
    std::vector<unsigned> tokens(prefix_rows + decode_rows);
    for (std::size_t i = 0; i < tokens.size(); ++i)
        tokens[i] = 1000U + static_cast<unsigned>((i * 173U + i / 13U) % 20000U);
    const auto ids = std::span(tokens);
    MiniResidentDecoder decoder(checkpoint, static_cast<unsigned>(ids.size()), prefill_chunk,
                                 packed, MiniForwardBackend::resolve_step_graphs(), storage, served_graphs ? 0U : max_width,
                                 false, served_graphs ? graph_slots : 1U, 0U, false, false, false, {}, 0U, wide);
    if (decoder.max_verify_rows() != max_width) throw std::logic_error("verify width was declined");
    const bool folded = round_fold && decoder.set_prepared_round_fold(true);
    const auto admitted = decoder.set_verify_rows(level);
#if defined(__HIPCC__)
    decoder.set_window_programs(graph_replays);
#endif
    // Level 2 is admitted with the BF16 screened head (HIP); its lanes form screens up to `capacity` rows per pick.
    const unsigned capacity = decoder.lanes_pick_capacity();
    std::cout << "INFO verify rows level " << admitted << " (" << level << " selected), round fold "
              << (folded ? "on" : round_fold ? "declined" : "off") << ", lanes pick capacity " << capacity << '\n';
    // A fallback must not silently qualify the HIP verification route. CUDA deliberately declines it;
    // HIP level 2 may fall back to level 1 when the screened head cannot supply multiple lanes.
#if defined(__HIPCC__)
    const bool correct_level = level == 0U && !wide ? admitted == 0U :
                               level <= 1U ? admitted == 1U : (admitted == 1U || admitted == 2U);
#else
    const bool correct_level = admitted == 0U;
#endif
    if (!correct_level)
        throw std::logic_error("verify rows admission mismatch: selected " + std::to_string(level) +
                               ", admitted " + std::to_string(admitted));
    if ((admitted == 2U) != (capacity >= 2U)) throw std::logic_error("verify rows level 2 without its lanes capacity");
    if (served_window && (!decoder.set_slot_windows(true) || decoder.max_slot_window() != max_width))
        throw std::logic_error("served verify window admission mismatch");
    auto& programs = decoder.step_program_backend().programs();
    if (served_graphs) {
        decoder.allocate_slots(graph_slots);
        if (!programs.cohort_step_graphs())
            throw std::logic_error("served verify graph fixture needs cohort step graphs enabled");
    }
    const auto prompt = ids.first(prefix_rows);
    (void)decoder.prefill(prompt);

    std::vector<float> reference(std::size_t{decode_rows} * kOutputVocabulary);
    const auto serial_row = [&](unsigned row) {
        return std::span(reference).subspan(std::size_t{row} * kOutputVocabulary, kOutputVocabulary);
    };
    std::vector<unsigned> next(decode_rows);
    for (unsigned row = 0; row < decode_rows; ++row)
        next[row] = decoder.decode(ids[prefix_rows + row], serial_row(row));

    decoder.reset_gate_session();
    const auto graph_entries = static_cast<unsigned>(exec::kWidthGraphCacheEntries);
    const auto primary_graphs = std::min(max_width - 1U, graph_entries);
    if (served_graphs) {
        const auto prewarmed = decoder.prewarm_window_programs(true, true);
        if (prewarmed != primary_graphs + std::min((graph_slots - 1U) * primary_graphs, graph_entries))
            throw std::runtime_error("served verify prewarm did not retain the expected slot and width bindings");
    }
    const auto warm_captures = decoder.window_program_captures();
    (void)decoder.prefill(prompt);
    if (served_graphs) {
        decoder.prefill_slot(1U, prompt, true);
        const auto window = ids.subspan(prefix_rows, 2U);
        std::array<unsigned, 2U> top{};
        const auto runs = programs.window_runs();
        decoder.stage_slot_window(1U, window, top);
        if (decoder.window_program_captures() != warm_captures || programs.window_runs() != runs + 1U ||
            !std::equal(top.begin(), top.end(), next.begin()))
            throw std::runtime_error("served verify replay on slot 1 must match the eager picks");
        decoder.commit_slot_window(1U, window, 1U);
        const std::array slots{1U};
        std::array<unsigned, 1U> picked{};
        decoder.decode_slots(slots, window.last(1U), picked, true);
        std::vector<float> logits(kOutputVocabulary);
        decoder.read_slot_logits(0U, logits);
        if (picked.front() != next[1] ||
            std::memcmp(logits.data(), serial_row(1U).data(), serial_row(1U).size_bytes()) != 0)
            throw std::runtime_error("served verify replay on slot 1 changed continuation after a partial commit");

        decoder.prefill_slot(2U, prompt, true);
        const auto cold_window = ids.subspan(prefix_rows, max_width);
        std::array<unsigned, kMiniWideVerifyRows> cold_top{};
        const auto cold_picks = std::span(cold_top).first(max_width);
        decoder.stage_slot_window(2U, cold_window, cold_picks);
        if (decoder.window_program_captures() != warm_captures || programs.window_runs() != runs + 1U ||
            !std::equal(cold_picks.begin(), cold_picks.end(), next.begin()))
            throw std::runtime_error("served verify cache miss must run eagerly with identical picks");
        decoder.commit_slot_window(2U, cold_window, 0U);
        std::cout << "PASS Inkling Mini served window slot=1 replay and continuation, slot=2 eager miss\n";
    }
    std::vector<float> verified(std::size_t{max_width} * kOutputVocabulary);
    unsigned cursor = 0U;
    const auto storage_name = storage == weight::kQ8WeightStorage ? "q8_0" : "bf16";
    const auto moe = std::string(packed ? "packed" : "grouped") +
                     (admitted == 2U ? " lanes-pick" : admitted != 0U ? " verify-rows" : "") + (folded ? " round-fold" : "");
    unsigned lanes_windows = 0U, declined_windows = 0U;
    const auto test_window = [&](unsigned width, unsigned keep) {
        if (served_window) {
            const auto window = ids.subspan(prefix_rows + cursor, width);
            std::array<unsigned, kMiniWideVerifyRows> top{};
            const auto runs = programs.window_runs();
            decoder.stage_slot_window(0U, window, std::span(top).first(width));
            const auto expected = width - 1U <= primary_graphs ? 1U : 0U;
            if (served_graphs && (programs.window_runs() - runs != expected ||
                                  decoder.window_program_captures() != warm_captures))
                throw std::runtime_error("served verify replay mismatch at width " + std::to_string(width));
            for (unsigned row = 0; row < width; ++row)
                if (top[row] != next[cursor + row])
                    throw std::runtime_error("served verify mismatch at width " + std::to_string(width));
            decoder.commit_slot_window(0U, window, keep);
            cursor += keep;
            std::cout << "PASS Inkling Mini served window width=" << width << " keep=" << keep << '\n';
            return;
        }
        const auto window = ids.subspan(prefix_rows + cursor, width);
        // Level 2: windows 5 and 6 announce their scores (full head, bits against the serial rows); the others ask for
        // picks only (the lanes pick up to the capacity, the full head beyond it); the narrow ones commit none (2), some
        // (3) or all (4) of their rows (all three through the lanes pick on a device that screens four lanes).
        const bool picks_only = admitted == 2U && width != 5U && width != 6U && (!wide || width != max_width);
        const auto scores =
            picks_only ? std::span<float>{} : std::span(verified).first(std::size_t{width} * kOutputVocabulary);
        const bool expect_lanes = picks_only && width <= capacity;
        const auto run = [&] {
            const auto lanes_before = decoder.lanes_picks();
            const auto start = std::chrono::steady_clock::now();
            const auto result = decoder.forward_rows(window.data(), width, MiniResidentDecoder::LogitRows::all, scores);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            std::array<unsigned, kMiniWideVerifyRows> top{};
            decoder.read_top(result, width, top.data());
            if (decoder.lanes_picks() - lanes_before != (expect_lanes ? 1U : 0U))
                throw std::runtime_error("width " + std::to_string(width) +
                                         (expect_lanes ? ": the lanes pick did not run" : ": the lanes pick ran"));
            for (unsigned row = 0; row < width; ++row) {
                const bool bits_equal = picks_only || [&] {
                    const auto actual = scores.subspan(std::size_t{row} * kOutputVocabulary, kOutputVocabulary);
                    const auto expected = serial_row(cursor + row);
                    return std::memcmp(actual.data(), expected.data(), actual.size_bytes()) == 0;
                }();
                if (!bits_equal || top[row] != next[cursor + row])
                    throw std::runtime_error("verify mismatch: width " + std::to_string(width) +
                                             ", row " + std::to_string(row) + ", position " +
                                             std::to_string(prefix_rows + cursor + row));
            }
            return us;
        };
        const double initial = run();
        if (graph_replays) {
            std::array<double, 3> warm{};
            for (auto& elapsed : warm) {
                decoder.commit(0U);
                elapsed = run();
            }
            std::sort(warm.begin(), warm.end());
            std::cout << "WIDTH_GRAPH_VERIFY width=" << width << " initial_us=" << initial
                      << " warm_median_us=" << warm[1] << " warm_reps=" << warm.size() << '\n';
        }
        lanes_windows += expect_lanes ? 1U : 0U;
        declined_windows += picks_only && !expect_lanes ? 1U : 0U;
        decoder.commit(keep);
        cursor += keep;
        std::cout << "PASS Inkling Mini verify rows " << storage_name << ' ' << moe << " width=" << width
                  << (expect_lanes ? " lanes" : picks_only ? " picks-full-head" : "") << " keep=" << keep << '\n';
    };
    for (unsigned width = 2U; width <= max_width; ++width) {
        const auto keep = width > kMiniMaxVerifyRows ? (width == max_width ? width - 1U : width % 3U)
                        : admitted == 2U && width == 2U ? 0U : kept_rows[width - 2U];
        test_window(width, keep);
    }
    if (wide) {
        for (const unsigned keep : {0U, max_width / 2U, max_width})
            test_window(max_width, keep);
    }
    const auto actual = std::span(verified).first(kOutputVocabulary);
    if (decoder.decode(ids[prefix_rows + cursor], actual) != next[cursor] ||
        std::memcmp(actual.data(), serial_row(cursor).data(), actual.size_bytes()) != 0)
        throw std::runtime_error("decode mismatch after verify commits");
    std::cout << "PASS Inkling Mini verify continuation " << storage_name << ' ' << moe << '\n';
    if (admitted == 2U)
        std::cout << "INFO lanes pick windows " << lanes_windows << ", above capacity " << declined_windows << '\n';
}

}  // namespace strix::inkling2::test

int main(int argc, char** argv) {
    using namespace strix;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--mixed-repair") {
            serve::test::mixed_verify_repair(8U);
            serve::test::mixed_verify_repair(64U);
            return 0;
        }
#if defined(__HIPCC__)
        if (argc > 2 && std::string_view(argv[2]) == "--window-program")
            return inkling2::test::window_program_command(argv[1],
                std::span(argv + 3, static_cast<std::size_t>(argc - 3)));
#endif
        if (argc < 2)
            throw std::invalid_argument(
                "expected MODEL.safetensors [--qualify-q8] [--grouped-decode] [--verify-rows] [--lanes-pick] [--round-fold] [--wide] [--served-window] [--graph-replays]");
        auto storage = weight::kBf16WeightStorage;
        bool packed = true, round_fold = false, wide = false, served_window = false;
        bool graph_replays = false;
        unsigned level = 0U;
        for (int i = 2; i < argc; ++i) {
            const std::string_view option{argv[i]};
            if (option == "--qualify-q8") storage = weight::kQ8WeightStorage;
            else if (option == "--grouped-decode") packed = false;
            else if (option == "--verify-rows") level = 1U;
            else if (option == "--lanes-pick") level = 2U;
            else if (option == "--round-fold") round_fold = true;
            else if (option == "--wide") wide = true;
            else if (option == "--served-window") served_window = true;
            else if (option == "--graph-replays") graph_replays = true;
            else throw std::invalid_argument("unknown option: " + std::string(option));
        }
        if (graph_replays && served_window && !inkling2::MiniForwardBackend::kBackendHip)
            throw std::invalid_argument("--served-window --graph-replays requires HIP");
        inkling2::test::verify_rows(argv[1], storage, packed, level, round_fold, wide, served_window, graph_replays);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL Inkling Mini verify rows: " << error.what() << '\n';
        return 1;
    }
}
