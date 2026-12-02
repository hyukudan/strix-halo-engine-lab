#pragma once

// Serving cohort lanes against each lane decoded alone, bit for bit, plus canonical digests for build-to-build
// identity. Backend-neutral body: on CUDA decode_slots() runs the width-W cohort program (captured at the first
// step, replayed afterwards); on HIP it runs the lane-batched append. Every row's final logits, the K/V rows each
// lane appended at every visit and the lane's recurrent histories must equal those of the same sequence stepped
// alone through slot 0. The DIGEST lines (FNV-1a 64) let two builds be compared without logits leaving the process.

#include "inkling2/inkling2_mini_resident_cohort.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/prompt_piece.hpp"
#if defined(__HIPCC__)
#include "mini_cohort_grouped_gate.hpp"
#include "mini_hip_decode_wmma_gate.hpp"
#else
#include "mini_cohort_grouped_gate_cuda.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::inkling2::test {

struct Fnv64 {
    std::uint64_t value = 0xcbf29ce484222325ULL;
    void add(const void* data, std::size_t bytes) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < bytes; ++i) value = (value ^ p[i]) * 0x100000001b3ULL;
    }
    void add(std::uint64_t word) { add(&word, sizeof(word)); }
};

// One lane step: what the greedy pick saw and what the step left in the lane's state.
struct LaneStep {
    unsigned position = 0;
    unsigned top = 0;
    std::uint64_t logits = 0, kv = 0, history = 0;
    bool operator==(const LaneStep&) const = default;
};

inline constexpr unsigned kCohortSlots = 17U;
inline constexpr unsigned kCohortSteps = 12U;
inline constexpr unsigned kCohortContext = 2560U;
inline constexpr unsigned kCohortChunk = 512U;
// Every lane at its own position: below and past the 1024-key window / bias extent, and slot 7 crosses the
// 2048-row sliding ring (window 1024 + chunk 512 -> ring 2048) during its steps.
// Prompt lengths around the prefill chunk edges (512 / 1024 / 1536 / 2048).
inline constexpr std::array<unsigned, kCohortSlots> kPromptRows{517U, 301U, 1029U, 763U, 1250U, 640U, 1500U, 2040U,
                                                                 129U, 511U, 513U, 1023U, 1025U, 2047U, 777U, 64U, 1536U};
// 2..8 lanes run the verify route; 9 and 16 one pass of the decode route; 17 two passes (9 + 8) on HIP.
inline constexpr std::array<unsigned, 7> kCohortWidths{2U, 3U, 4U, 8U, 9U, 16U, 17U};

inline unsigned cohort_token(unsigned slot, unsigned index) {
    return 1000U + (index * 173U + slot * 7919U + index / 13U) % 20000U;
}

inline std::vector<unsigned> cohort_prompt(unsigned slot) {
    std::vector<unsigned> ids(kPromptRows[slot]);
    for (unsigned i = 0; i < ids.size(); ++i) ids[i] = cohort_token(slot, i);
    return ids;
}

// The K and V rows the last step appended at every visit (position committed - 1), and the whole histories.
inline void digest_state(MiniResidentDecoder& decoder, unsigned slot, LaneStep& step, std::vector<std::uint16_t>& row,
                         std::vector<float>& history) {
    const auto view = decoder.slot_view(slot);
    if (view.committed == 0U) throw std::logic_error("lane has no committed row");
    step.position = view.committed - 1U;
    Fnv64 kv;
    for (const auto visit : MiniSessionStatePlan::visits()) {
        const auto& layout = view.plan.visit(visit);
        const auto offset = static_cast<std::size_t>(layout.kv_offset + attn::cache_rows::row_offset(layout.kv, step.position));
        row.resize(layout.kv.width);
        for (const auto plane : {view.kv.keys, view.kv.values}) {
            mini_gpu::copy(row.data(), plane.data() + offset, row.size() * sizeof(std::uint16_t), mini_gpu::device_to_host,
                           nullptr);
            mini_gpu::synchronize(nullptr);
            kv.add(row.data(), row.size() * sizeof(std::uint16_t));
        }
    }
    step.kv = kv.value;
    history.resize(view.history.size());
    mini_gpu::copy(history.data(), view.history.data(), view.history.size_bytes(), mini_gpu::device_to_host, nullptr);
    mini_gpu::synchronize(nullptr);
    Fnv64 h;
    h.add(history.data(), history.size() * sizeof(float));
    step.history = h.value;
}

inline void print_digest(std::string_view route, unsigned width, unsigned step, unsigned slot, const LaneStep& s,
                         Fnv64& all) {
    char line[256];
    std::snprintf(line, sizeof(line), "DIGEST %.*s w=%u step=%u slot=%u pos=%u top=%u logits=%016llx kv=%016llx hist=%016llx",
                  static_cast<int>(route.size()), route.data(), width, step, slot, s.position, s.top,
                  static_cast<unsigned long long>(s.logits), static_cast<unsigned long long>(s.kv),
                  static_cast<unsigned long long>(s.history));
    all.add(line, std::strlen(line));
    std::cout << line << '\n';
}

// The serving construction (make_mini_device_cohort, inkling2_mini_serve_device.hpp) for an ADMITTED served route: with
// it the command line's decode form and packed cohort passes; without it (lever off, or a backend that declines it: the
// caller passes the production admission, mini_served_prefill_emits_first) the incumbent served decoder (HIP grouped
// decode; CUDA packed lanes at every cohort width, mini_served_packed_decode).
#if defined(__HIPCC__)
inline constexpr bool kFixtureHip = true;
#else
inline constexpr bool kFixtureHip = false;
#endif

inline std::unique_ptr<MiniResidentDecoder> served_decoder(const char* checkpoint, unsigned context, unsigned chunk,
                                                           weight::FormatId storage, unsigned lanes, unsigned tail,
                                                           bool admitted) {
    if (admitted)
        return std::make_unique<MiniResidentDecoder>(checkpoint, context, chunk, kMiniPackedDecodeDefault,
            MiniForwardBackend::resolve_step_graphs(), storage, 0U, false, lanes, tail, false, false, true);
    // The held-back route as make_mini_device_cohort builds it (keep_prefill_grouped included).
    auto decoder = std::make_unique<MiniResidentDecoder>(checkpoint, context, chunk,
        mini_served_packed_decode(kFixtureHip, false), MiniForwardBackend::resolve_step_graphs(), storage, 0U, false, lanes);
    decoder->keep_prefill_grouped();
    return decoder;
}

using MiniFixedCohort = serve::FixedKvCohort<MiniResidentDecoder>;

// One lane's prompt through the production adapter, as the server ingests it: emits-first prefills the whole prompt
// and takes the first id from its final row; the incumbent route prefills all but the last prompt token, which the
// first generated step feeds (decoded with the cohort).
inline void ingest_prompt(MiniFixedCohort& cohort, unsigned slot) {
    const auto prompt = cohort_prompt(slot);
    const auto tokens = cohort.prefill_emits_first() ? std::span<const unsigned>(prompt)
                                                     : std::span<const unsigned>(prompt).first(prompt.size() - 1U);
    cohort.prefill(slot, tokens, true);
}

// The id a lane feeds at generated step `step` (step 0 = the first generated id: on the incumbent route that step
// decodes the held-back prompt token; an emits-first lane takes step 0 from its prefill and calls this from step 1).
// Both routes feed input index prompt - 1 + step, so step 1 consumes index `prompt` on either route.
inline unsigned step_token(unsigned slot, unsigned step) { return cohort_token(slot, kPromptRows[slot] - 1U + step); }

// The last committed position after generated step `step` on either route: the held-back route commits prompt - 1 rows
// in prefill and one at step 0, emits-first commits the whole prompt in prefill; each later step commits one row.
inline unsigned step_position(unsigned slot, unsigned step) { return kPromptRows[slot] - 1U + step; }

inline int cohort_lanes(const char* checkpoint, weight::FormatId storage, bool requested, bool admitted, bool graph_times) {
    auto owned = served_decoder(checkpoint, kCohortContext, kCohortChunk, storage, kCohortSlots, 0U, admitted);
    auto& decoder = *owned;
    MiniFixedCohort cohort(std::move(owned), kCohortContext, kCohortSlots, kCohortSlots);
    const bool emits_first = cohort.prefill_emits_first();
    const bool packed_decode = decoder.packed_decode();
    std::cout << "ROUTE served_route " << (admitted ? "on" : requested ? "declined" : "off") << " prompt "
              << (emits_first ? "emits-first" : "held-back") << " moe_decode " << mini_decode_form_name(packed_decode)
              << " slots " << kCohortSlots << '\n';
    // The forms the server runs: admitted = the command line's route (emits-first, packed); otherwise the held-back
    // route with the served decode form (CUDA: packed rows at every width, mini_packed_cohort_rows).
    if (emits_first != admitted || packed_decode != mini_served_packed_decode(kFixtureHip, admitted))
        throw std::logic_error("served decoder runs a form its admission did not select");
    const std::size_t vocab = kOutputVocabulary;
    std::vector<std::uint16_t> row;
    std::vector<float> history;
    Fnv64 all;
    std::vector<serve::CohortGroup> groups;
    std::vector<std::uint32_t> keep, ids, top;

    // Generated step `step` of the given lanes through the adapter: step 0 of an emits-first lane is its prefill's
    // first id (prefill_top + its final row); every other step is one verify window of one row per lane + commit.
    // Calls `seen(r, top, logits)` per lane row before the commit.
    const auto run_step = [&](std::span<const unsigned> slots, unsigned step, auto&& seen) {
        if (step == 0U && emits_first) {
            for (unsigned r = 0; r < slots.size(); ++r) {
                ingest_prompt(cohort, slots[r]);
                const auto first = cohort.prefill_top(slots[r]);
                seen(r, first, cohort.read_final_logits(slots[r]));
            }
            return 0.0;
        }
        if (step == 0U)
            for (const auto slot : slots) ingest_prompt(cohort, slot);
        groups.clear();
        ids.resize(slots.size());
        top.resize(slots.size());
        for (unsigned r = 0; r < slots.size(); ++r) {
            groups.push_back({slots[r], 1U});
            ids[r] = step_token(slots[r], step);
        }
        const auto start = std::chrono::steady_clock::now();
        cohort.verify(groups, ids, top);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        for (unsigned r = 0; r < slots.size(); ++r) seen(r, top[r], cohort.read_final_logits(slots[r]));
        keep.assign(slots.size(), 1U);
        cohort.commit(keep);
        return us;
    };

    // Reference: every slot's sequence alone (the lone-lane route), the first generated id included.
    std::vector<float> lone_logits(std::size_t{kCohortSlots} * kCohortSteps * vocab);
    std::array<std::array<LaneStep, kCohortSteps>, kCohortSlots> lone{};
    for (unsigned slot = 0; slot < kCohortSlots; ++slot) {
        const std::array<unsigned, 1> one{slot};
        for (unsigned step = 0; step < kCohortSteps; ++step)
            run_step(one, step, [&](unsigned, unsigned pick, std::span<const float> logits) {
                const auto out = std::span(lone_logits).subspan((std::size_t{slot} * kCohortSteps + step) * vocab, vocab);
                if (logits.size() != out.size()) throw std::logic_error("lone lane logit width");
                std::memcpy(out.data(), logits.data(), out.size_bytes());
                auto& s = lone[slot][step];
                s.top = pick;
                Fnv64 h;
                h.add(out.data(), out.size_bytes());
                s.logits = h.value;
                digest_state(decoder, slot, s, row, history);
                if (s.position != step_position(slot, step))
                    throw std::logic_error("lone lane position: slot " + std::to_string(slot) + " step " +
                                           std::to_string(step) + " committed " + std::to_string(s.position) +
                                           " expected " + std::to_string(step_position(slot, step)));
                print_digest("lone", 1U, step, slot, s, all);
            });
    }

    unsigned failures = 0;
    const auto fail = [&](unsigned width, unsigned step, unsigned slot, const char* what) {
        if (++failures <= 20U)
            std::cout << "FAIL lanes != lone w=" << width << " step=" << step << " slot=" << slot << ' ' << what << '\n';
    };
    for (const auto width : kCohortWidths) {
        // Lane row r is slot (r + 1) % width: lane 0 of the cohort is not slot 0.
        std::vector<unsigned> slots(width);
        for (unsigned r = 0; r < width; ++r) slots[r] = (r + 1U) % width;
#if !defined(__HIPCC__)
        // Replay counters before this lane count: the witness below credits only replays of THIS arm (a lifetime
        // per-width flag could have been set by a smaller lane count padded to the same program width).
        const std::array<std::uint64_t, 2> replays_before{decoder.cohort_replay_count(false),
                                                          decoder.cohort_replay_count(true)};
#endif
        std::array<double, kCohortSteps - 2U> warm{};
        for (unsigned step = 0; step < kCohortSteps; ++step) {
            const double us = run_step(slots, step, [&](unsigned r, unsigned pick, std::span<const float> scores) {
                const auto slot = slots[r];
                LaneStep s;
                s.top = pick;
                Fnv64 h;
                h.add(scores.data(), scores.size_bytes());
                s.logits = h.value;
                digest_state(decoder, slot, s, row, history);
                print_digest("lanes", width, step, slot, s, all);
                const auto expected = std::span(lone_logits).subspan((std::size_t{slot} * kCohortSteps + step) * vocab, vocab);
                // The incumbent served decoder (grouped, the whole cohort in one forward) keeps the lone bits up to the
                // verify rows (each row on the decode arithmetic) and makes no lane contract past them: those rows are
                // printed as UNCHECKED; their identity with the base build is the served base/head identity ticket
                // (complete ids + raw logits of the real server at 9 lanes), not this fixture.
                if (!packed_decode && width > kMiniMaxVerifyRows) {
                    std::cout << "UNCHECKED w=" << width << " step=" << step << " slot=" << slot << '\n';
                    return;
                }
                if (scores.size() != expected.size() ||
                    std::memcmp(scores.data(), expected.data(), expected.size_bytes()) != 0)
                    fail(width, step, slot, "logits");
                if (s.top != lone[slot][step].top) fail(width, step, slot, "top");
                if (s.position != lone[slot][step].position) fail(width, step, slot, "position");
                if (s.kv != lone[slot][step].kv) fail(width, step, slot, "kv rows");
                if (s.history != lone[slot][step].history) fail(width, step, slot, "histories");
            });
            if (step >= 2U) warm[step - 2U] = us;
        }
        if (graph_times) {
            std::sort(warm.begin(), warm.end());
            const auto mid = warm.size() / 2U;
            std::cout << "WIDTH_GRAPH_COHORT width=" << width << " warm_median_us=" << (warm[mid - 1U] + warm[mid]) / 2.0
                      << " warm_reps=" << warm.size() << '\n';
        }
#if !defined(__HIPCC__)
        // The program width the policy resolves for these lanes (STRIX_COHORT_WIDTHS=classes: 3 lanes replay the width-4
        // program, 9 lanes the width-16 one); readiness, a declined capture and a COMPLETED replay are read at that width.
        // A width whose class cannot round up inside the slot capacity (exec::cohort_width_class: 17 lanes with classes
        // and capacity 17) resolves no program and runs eagerly: a valid outcome, not a miss.
        const auto graph_width = decoder.cohort_programs().width(width, kCohortSlots);
        const bool program = graph_width != 0U && decoder.cohort_graphs().policy().ready(graph_width) &&
                             !decoder.cohort_graphs().policy().failed(graph_width);
        // The mode this lane count implies: padded when the program is wider than the lanes, else full-width. This arm
        // must have completed at least one replay in that mode and none in the other.
        const bool padded = graph_width > width;
        const auto replays = decoder.cohort_replay_count(padded) - replays_before[padded ? 1U : 0U];
        const auto other = decoder.cohort_replay_count(!padded) - replays_before[padded ? 0U : 1U];
        const bool replayed = graph_width != 0U && replays != 0U;
        std::cout << "COHORT w=" << width << " graph_width=" << graph_width
                  << " program=" << (program ? "ready" : graph_width != 0U ? "declined" : "eager")
                  << " replay=" << (replayed ? "complete" : "none") << " mode=" << (padded ? "padded" : "full")
                  << " replays=" << replays << " other_mode=" << other << '\n';
        if (graph_width != 0U && !program) fail(width, 0U, 0U, "no cohort program at this width");
        if (graph_width != 0U && !replayed) fail(width, 0U, 0U, "this lane count completed no replay of its program");
        if (other != 0U) fail(width, 0U, 0U, "this lane count replayed a program in the other padding mode");
#endif
    }
    char line[64];
    std::snprintf(line, sizeof(line), "%016llx", static_cast<unsigned long long>(all.value));
    std::cout << "DIGEST ALL " << line << '\n';
    if (failures != 0U) {
        std::cout << "FAIL Inkling Mini cohort lanes: " << failures << " mismatches\n";
        return 1;
    }
    std::cout << "PASS Inkling Mini cohort lanes == lone (" << mini_decode_form_name(packed_decode)
              << (packed_decode ? ", widths 2 3 4 8 9 16 17, " : ", widths 2 3 4 8 (9 16 17 digests only), ") << kCohortSteps
              << " steps from the first id through the serving adapter, logits + KV rows + histories bitwise)\n";
    return 0;
}

// Served prefill call forms (--served-prefill), lever ON. One decoder in the served construction (chunk = the command
// line's, tail capacity, two lanes). For each prompt length around the chunk, tail and key-split edges:
//   single : prefill() of slot 0 (the single-session call form) on THIS construction, host logits = the full head;
//   served : prefill_slot_first() of the whole prompt as the cohort issues it with no other lane decoding (regions of
//            prompt_slice_rows with the decoder's tail capacity), the first id from it, scores read_slot_logits(0);
//   pieces : the same prompt in the cohort's pieces beside a decoding lane (prompt_piece_rows inside each chunk of a
//            region, prefill_call_chunk_rows / prefill_piece_rule), one decode step of lane 1 between pieces;
//   repeat : served again (two identical served requests).
// First id, raw final scores (memcmp), the K/V rows of every committed position and the histories after the prompt, then four decode
// steps (ids, scores, last K/V rows, histories) must be equal across the four arms.
// SCOPE: this is call-form invariance of one served decoder, not the native command line's decoder (built per prompt:
// chunk clamped to the prompt, tail = the actual remainder) and not the served scheduler; the host test
// inkling2-mini-schedule-test proves those calls give every row the same chunk forms, and native CLI == real server
// (seeded and greedy, prompts 8192..8209 + an absorbed tail, a decode lane overlapping the prefill) is the HTTP
// identity kit's lever-on arm.
inline constexpr unsigned kServedContext = 8320U;
inline constexpr unsigned kServedSteps = 4U;
inline constexpr std::array<unsigned, 8> kServedPrompt{1U, 17U, 127U, 128U, 129U, 4113U, 8193U, 8209U};

// --served-prompts LIST: prompt lengths instead of kServedPrompt, comma-separated, each N or A-B (inclusive), every
// length in 1..kServedContext - kServedSteps - 1 (e.g. 8193-8208,8234: one row past the 8192 chunk up to a 16-row
// remainder, and a remainder the final chunk absorbs).
inline std::vector<unsigned> parse_served_prompts(std::string_view list) {
    const auto number = [](std::string_view text) {
        unsigned value = 0;
        if (text.empty() || text.size() > 6U) throw std::invalid_argument("bad --served-prompts length");
        for (const char c : text) {
            if (c < '0' || c > '9') throw std::invalid_argument("bad --served-prompts length");
            value = value * 10U + static_cast<unsigned>(c - '0');
        }
        if (value == 0U || value + kServedSteps + 1U > kServedContext)
            throw std::invalid_argument("--served-prompts length outside 1.." + std::to_string(kServedContext - kServedSteps - 1U));
        return value;
    };
    std::vector<unsigned> lengths;
    while (!list.empty()) {
        const auto comma = list.find(',');
        const auto item = list.substr(0, comma);
        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1U);
        const auto dash = item.find('-');
        const unsigned first = number(item.substr(0, dash));
        const unsigned last = dash == std::string_view::npos ? first : number(item.substr(dash + 1U));
        if (last < first) throw std::invalid_argument("bad --served-prompts range");
        for (unsigned rows = first; rows <= last; ++rows) lengths.push_back(rows);
    }
    if (lengths.empty()) throw std::invalid_argument("empty --served-prompts");
    return lengths;
}

struct PrefillArm {
    unsigned first = 0;
    std::vector<float> scores;
    std::uint64_t kv = 0, history = 0;
    std::array<LaneStep, kServedSteps> steps{};
};

inline std::uint64_t digest_planes(MiniResidentDecoder& decoder, unsigned slot, std::vector<std::uint16_t>& plane,
                                   std::vector<float>& history, std::uint64_t& history_hash) {
    // The K and V rows of every live committed position at every visit: all of them on a full-attention visit, the
    // last kSlidingWindow on a sliding-window visit (older rows are never read again; a ring keeps them only until it
    // wraps, and whether the visit is a ring at all depends on the chunk the decoder was built for: RTX q38 / q40, an
    // 8192-row decoder at this context holds a full cache where a 128-row one holds a 2048-row ring). Rows past the
    // frontier are not state either.
    const auto view = decoder.slot_view(slot);
    Fnv64 kv;
    for (const auto device : {view.kv.keys, view.kv.values}) {
        plane.resize(device.size());
        mini_gpu::copy(plane.data(), device.data(), device.size_bytes(), mini_gpu::device_to_host, nullptr);
        mini_gpu::synchronize(nullptr);
        for (const auto visit : MiniSessionStatePlan::visits()) {
            const auto& layout = view.plan.visit(visit);
            const unsigned live =
                uses_sliding_attention(visit) ? std::min(view.committed, kSlidingWindow) : view.committed;
            for (unsigned position = view.committed - live; position < view.committed; ++position) {
                const auto offset =
                    static_cast<std::size_t>(layout.kv_offset + attn::cache_rows::row_offset(layout.kv, position));
                kv.add(plane.data() + offset, std::size_t{layout.kv.width} * sizeof(std::uint16_t));
            }
        }
    }
    history.resize(view.history.size());
    mini_gpu::copy(history.data(), view.history.data(), view.history.size_bytes(), mini_gpu::device_to_host, nullptr);
    mini_gpu::synchronize(nullptr);
    Fnv64 h;
    h.add(history.data(), history.size() * sizeof(float));
    history_hash = h.value;
    return kv.value;
}

inline int served_prefill(const char* checkpoint, weight::FormatId storage, std::span<const unsigned> prompt_lengths) {
#if defined(__HIPCC__)
    constexpr bool kHip = true;
#else
    constexpr bool kHip = false;
#endif
    const auto schedule = mini_prefill_schedule(kHip, profile::Name::standard);  // the EXACT command line
    const unsigned tail = mini_prefill_tail_capacity(schedule.chunk, schedule.tail_divisor, kServedContext);
    const auto owned = served_decoder(checkpoint, kServedContext, schedule.chunk, storage, 2U, tail, true);
    auto& decoder = *owned;
    // The served route under test: the command line's (the served route lever, admitted on both backends).
    if (!decoder.prefill_emits_first()) throw std::logic_error("served route admission");
    decoder.allocate_slots(2U);
    const bool packed_decode = kMiniPackedDecodeDefault;
    const auto capacity = decoder.prefill_tail_rows();
    const auto rule = decoder.prefill_piece_rule();
    std::cout << "ROUTE served_prefill chunk " << schedule.chunk << " tail " << capacity << " pieces "
              << (rule.cuttable() ? kMiniServeDecodingRows : 0U) << " moe_decode " << mini_decode_form_name(packed_decode)
              << '\n';
    const std::size_t vocab = kOutputVocabulary;
    std::vector<std::uint16_t> plane, row;
    std::vector<float> history;
    Fnv64 all;
    unsigned failures = 0;
    // Lane 1: a short decoding request beside the pieces arm.
    std::vector<unsigned> other(40U);
    for (unsigned i = 0; i < other.size(); ++i) other[i] = cohort_token(3U, i);

    const auto finish = [&](PrefillArm& arm) {
        arm.kv = digest_planes(decoder, 0U, plane, history, arm.history);
        unsigned token = arm.first;
        for (unsigned step = 0; step < kServedSteps; ++step) {
            const std::array<unsigned, 1> slots{0U};
            const std::array<unsigned, 1> ids{token};
            std::array<unsigned, 1> top{};
            decoder.decode_slots(slots, ids, top);
            std::vector<float> scores(vocab);
            decoder.read_slot_logits(0U, scores);
            auto& s = arm.steps[step];
            s.top = top[0];
            Fnv64 h;
            h.add(scores.data(), scores.size() * sizeof(float));
            s.logits = h.value;
            digest_state(decoder, 0U, s, row, history);
            token = top[0];
        }
    };
    for (const auto rows : prompt_lengths) {
        std::vector<unsigned> prompt(rows);
        for (unsigned i = 0; i < rows; ++i) prompt[i] = cohort_token(5U, i);
        const std::span<const unsigned> ids(prompt);
        std::array<PrefillArm, 4> arms;
        // single
        arms[0].scores.resize(vocab);
        decoder.reset_gate_session();  // a fresh single session, as the command line starts
        arms[0].first = decoder.prefill(ids, arms[0].scores);
        finish(arms[0]);
        // served (whole regions) and repeat
        for (const unsigned a : {1U, 3U}) {
            bool first_call = true;
            for (std::size_t at = 0; at < rows;) {
                const auto region = static_cast<std::size_t>(
                    serve::prompt_slice_rows(schedule.chunk, schedule.chunk, rows - at, capacity));
                arms[a].first = decoder.prefill_slot_piece(0U, ids.subspan(at, region), first_call, at + region == rows);
                first_call = false;
                at += region;
            }
            arms[a].scores.resize(vocab);
            decoder.read_slot_logits(0U, arms[a].scores);
            finish(arms[a]);
        }
        // pieces beside a decoding lane
        {
            unsigned other_token = decoder.prefill_slot_first(1U, other, true);
            bool first_call = true;
            for (std::size_t at = 0; at < rows;) {
                const auto region = serve::prompt_slice_rows(schedule.chunk, schedule.chunk, rows - at, capacity);
                const auto head = decoder.prefill_call_chunk_rows(region);
                for (const auto part : {head, region - head}) {
                    for (std::uint64_t left = part; left != 0U;) {
                        const auto piece = static_cast<std::size_t>(
                            serve::prompt_piece_rows(left, kMiniServeDecodingRows, schedule.chunk, rule));
                        arms[2].first =
                            decoder.prefill_slot_piece(0U, ids.subspan(at, piece), first_call, at + piece == rows);
                        first_call = false;
                        at += piece;
                        left -= piece;
                        if (at < rows) {
                            const std::array<unsigned, 1> slots{1U};
                            const std::array<unsigned, 1> next{other_token};
                            std::array<unsigned, 1> top{};
                            decoder.decode_slots(slots, next, top);
                            other_token = top[0];
                        }
                    }
                }
            }
            arms[2].scores.resize(vocab);
            decoder.read_slot_logits(0U, arms[2].scores);
            finish(arms[2]);
        }
        static constexpr std::array<const char*, 4> kNames{"single", "served", "pieces", "repeat"};
        for (unsigned a = 0; a < 4U; ++a) {
            Fnv64 h;
            h.add(arms[a].scores.data(), arms[a].scores.size() * sizeof(float));
            char line[256];
            std::snprintf(line, sizeof(line), "DIGEST prefill rows=%u arm=%s first=%u scores=%016llx kv=%016llx hist=%016llx",
                          rows, kNames[a], arms[a].first, static_cast<unsigned long long>(h.value),
                          static_cast<unsigned long long>(arms[a].kv), static_cast<unsigned long long>(arms[a].history));
            all.add(line, std::strlen(line));
            std::cout << line << '\n';
            if (a == 0U) continue;
            const auto fail = [&](const char* what) {
                if (++failures <= 20U) std::cout << "FAIL " << kNames[a] << " != cli rows=" << rows << ' ' << what << '\n';
            };
            if (arms[a].first != arms[0].first) fail("first id");
            if (std::memcmp(arms[a].scores.data(), arms[0].scores.data(), vocab * sizeof(float)) != 0) fail("scores");
            if (arms[a].kv != arms[0].kv) fail("kv planes");
            if (arms[a].history != arms[0].history) fail("histories");
            for (unsigned step = 0; step < kServedSteps; ++step)
                if (!(arms[a].steps[step] == arms[0].steps[step])) fail("decode step");
        }
    }
    char line[64];
    std::snprintf(line, sizeof(line), "%016llx", static_cast<unsigned long long>(all.value));
    std::cout << "DIGEST ALL " << line << '\n';
    if (failures != 0U) {
        std::cout << "FAIL Inkling Mini served prefill: " << failures << " mismatches\n";
        return 1;
    }
    std::cout << "PASS Inkling Mini served prefill call forms single == served == pieces == repeat (" << prompt_lengths.size()
              << " prompt lengths, whole / pieces beside a decoding lane / repeat; first id, scores, KV planes, "
                 "histories, " << kServedSteps << " decode steps bitwise)\n";
    return 0;
}

// --served-held-back CHUNK [--held-back-levers] [--held-back-incumbent]: the held-back served route of a
// chunk-invariant backend (CUDA, mini_prefill_chunk_invariant) on the serving decoder built at CHUNK rows (2 lanes, no
// tail). Arms per prompt length (prompt tokens; the server holds the last one back and decodes it as the lane's first
// decode row):
//   incumbent  128-row calls (kMiniServedHeldBackChunk: every served prompt before the CUDA chunk change);
//   whole      calls of up to CHUNK rows (a prompt alone on the server);
//   fallback   2048-row calls (the chunk ladder's middle candidate);
//   pieces     calls of up to CHUNK rows cut by the decoder's piece rule into kMiniServeDecodingRows pieces, with a
//              neighbour lane decoding one step between pieces (mixed service, serve::prompt_piece_rows);
//   staggered  two pieces beside the neighbour, then the rest of the call and whole calls (the neighbour finished).
// Each arm must equal the incumbent bitwise: the first id and its scores, the KV planes of every committed position and
// the histories, then kServedSteps decode steps (top, logits, appended KV, histories). The neighbour's tokens and
// logits must equal its solo run. --held-back-incumbent runs the incumbent arm only (a decoder at 128 rows: the
// incumbent's own KV ring layout); the ticket compares the DIGEST fields across decoders (8192 / 128 rows) and lever
// settings.
inline int served_held_back(const char* checkpoint, weight::FormatId storage, std::span<const unsigned> prompt_lengths,
                            unsigned chunk, bool levers, bool incumbent_only) {
#if defined(__HIPCC__)
    (void)checkpoint;
    (void)storage;
    (void)prompt_lengths;
    (void)chunk;
    (void)levers;
    (void)incumbent_only;
    std::cout << "SKIP served_held_back: HIP keeps its 128-row held-back route\n";
    return 0;
#else
    const auto owned = served_decoder(checkpoint, kServedContext, chunk, storage, 2U, 0U, false);
    auto& decoder = *owned;
    if (decoder.prefill_emits_first()) throw std::logic_error("held-back route admission");
    decoder.set_attention_projected_bias(levers);
    (void)decoder.set_screened_head(levers);
    decoder.allocate_slots(2U);
    const auto rule = decoder.prefill_piece_rule();
    std::cout << "ROUTE served_held_back chunk " << decoder.prefill_chunk_rows() << " rule " << rule.align << '/'
              << rule.short_rows << " pieces " << kMiniServeDecodingRows << " levers " << (levers ? "on" : "off")
              << " arms " << (incumbent_only ? "incumbent" : "all") << '\n';
    if (!rule.cuttable()) throw std::logic_error("the CUDA held-back route states no piece rule");
    const std::size_t vocab = kOutputVocabulary;
    std::vector<std::uint16_t> plane, row;
    std::vector<float> history;
    Fnv64 all;
    unsigned failures = 0;

    // The neighbour lane (slot 1): its held-back prefill, then one width-1 decode step per call.
    struct Neighbour {
        unsigned token = 0;
        std::vector<unsigned> tops;
        std::vector<std::uint64_t> logits;
    };
    std::vector<unsigned> other(40U);
    for (unsigned i = 0; i < other.size(); ++i) other[i] = cohort_token(3U, i);
    const auto neighbour_start = [&](Neighbour& n) {
        decoder.prefill_slot(1U, std::span<const unsigned>(other).first(other.size() - 1U), true);
        n = Neighbour{other.back(), {}, {}};
    };
    std::vector<float> scratch(vocab);
    const auto neighbour_step = [&](Neighbour& n) {
        const std::array<unsigned, 1> slots{1U};
        const std::array<unsigned, 1> ids{n.token};
        std::array<unsigned, 1> top{};
        decoder.decode_slots(slots, ids, top);
        decoder.read_slot_logits(0U, scratch);
        Fnv64 h;
        h.add(scratch.data(), scratch.size() * sizeof(float));
        n.tops.push_back(top[0]);
        n.logits.push_back(h.value);
        n.token = top[0];
    };
    Neighbour solo;
    neighbour_start(solo);
    for (unsigned step = 0; step < 72U; ++step) neighbour_step(solo);

    enum Kind : unsigned { incumbent, whole, fallback, pieces, staggered, kinds };
    static constexpr std::array<const char*, kinds> kNames{"incumbent", "whole", "fallback", "pieces", "staggered"};
    const unsigned arm_count = incumbent_only ? 1U : unsigned{kinds};
    for (const auto length : prompt_lengths) {
        if (length < 2U) throw std::invalid_argument("--served-held-back needs prompts of at least 2 tokens");
        std::vector<unsigned> prompt(length);
        for (unsigned i = 0; i < length; ++i) prompt[i] = cohort_token(5U, i);
        const std::span<const unsigned> ids(prompt);
        const std::size_t rows = length - 1U;  // the held-back prefill rows
        std::array<PrefillArm, kinds> arms;
        for (unsigned kind = 0; kind < arm_count; ++kind) {
            auto& arm = arms[kind];
            Neighbour n;
            const bool mixed = kind == pieces || kind == staggered;
            if (mixed) neighbour_start(n);
            unsigned pieces_left = kind == pieces ? ~0U : 2U;
            bool first_call = true;
            const auto call = [&](std::size_t at, std::size_t count) {
                decoder.prefill_slot(0U, ids.subspan(at, count), first_call);
                first_call = false;
            };
            for (std::size_t at = 0; at < rows;) {
                const std::size_t left = rows - at;
                if (!mixed) {
                    const std::size_t count = std::min<std::size_t>(
                        left, kind == incumbent ? kMiniServedHeldBackChunk : kind == whole ? chunk : 2048U);
                    call(at, count);
                    at += count;
                    continue;
                }
                // One region (the call a lone prompt runs: prompt_slice_rows, no tail), cut while the neighbour
                // decodes.
                const std::size_t end = at + std::min<std::size_t>(left, chunk);
                while (at < end) {
                    std::size_t piece = end - at;
                    const bool beside = pieces_left != 0U;
                    if (beside) {
                        piece = static_cast<std::size_t>(
                            serve::prompt_piece_rows(end - at, kMiniServeDecodingRows, chunk, rule));
                        if (pieces_left != ~0U) --pieces_left;
                    }
                    call(at, piece);
                    at += piece;
                    if (beside && at < rows) neighbour_step(n);
                }
            }
            const std::array<unsigned, 1> slots{0U};
            const std::array<unsigned, 1> held{ids[rows]};
            std::array<unsigned, 1> top{};
            decoder.decode_slots(slots, held, top);
            arm.first = top[0];
            arm.scores.resize(vocab);
            decoder.read_slot_logits(0U, arm.scores);
            arm.kv = digest_planes(decoder, 0U, plane, history, arm.history);
            unsigned token = arm.first;
            for (unsigned step = 0; step < kServedSteps; ++step) {
                const std::array<unsigned, 1> next{token};
                decoder.decode_slots(slots, next, top);
                decoder.read_slot_logits(0U, scratch);
                auto& s = arm.steps[step];
                s.top = top[0];
                Fnv64 h;
                h.add(scratch.data(), scratch.size() * sizeof(float));
                s.logits = h.value;
                digest_state(decoder, 0U, s, row, history);
                token = top[0];
            }
            if (mixed) {
                const bool same = n.tops.size() <= solo.tops.size() &&
                                  std::equal(n.tops.begin(), n.tops.end(), solo.tops.begin()) &&
                                  std::equal(n.logits.begin(), n.logits.end(), solo.logits.begin());
                if (!same && ++failures <= 20U)
                    std::cout << "FAIL neighbour != solo rows=" << rows << " arm=" << kNames[kind] << " steps "
                              << n.tops.size() << '\n';
            }
        }
        for (unsigned kind = 0; kind < arm_count; ++kind) {
            const auto& arm = arms[kind];
            Fnv64 scores, steps;
            scores.add(arm.scores.data(), arm.scores.size() * sizeof(float));
            for (const auto& s : arm.steps) {
                steps.add((std::uint64_t{s.position} << 32U) | s.top);
                steps.add(s.logits);
                steps.add(s.kv);
                steps.add(s.history);
            }
            char line[256];
            std::snprintf(line, sizeof(line),
                          "DIGEST held_back rows=%zu first=%u scores=%016llx kv=%016llx hist=%016llx steps=%016llx",
                          rows, arm.first, static_cast<unsigned long long>(scores.value),
                          static_cast<unsigned long long>(arm.kv), static_cast<unsigned long long>(arm.history),
                          static_cast<unsigned long long>(steps.value));
            if (kind == incumbent) all.add(line, std::strlen(line));
            std::cout << line << " arm=" << kNames[kind] << '\n';
            if (kind == incumbent) continue;
            const auto fail = [&](const char* what) {
                if (++failures <= 20U)
                    std::cout << "FAIL " << kNames[kind] << " != incumbent rows=" << rows << ' ' << what << '\n';
            };
            const auto& base = arms[incumbent];
            if (arm.first != base.first) fail("first id");
            if (std::memcmp(arm.scores.data(), base.scores.data(), vocab * sizeof(float)) != 0) fail("scores");
            if (arm.kv != base.kv) fail("kv planes");
            if (arm.history != base.history) fail("histories");
            for (unsigned step = 0; step < kServedSteps; ++step)
                if (!(arm.steps[step] == base.steps[step])) fail("decode step");
        }
    }
    char line[64];
    std::snprintf(line, sizeof(line), "%016llx", static_cast<unsigned long long>(all.value));
    std::cout << "DIGEST HELD_BACK " << line << '\n';
    if (failures != 0U) {
        std::cout << "FAIL Inkling Mini served held-back route: " << failures << " mismatches\n";
        return 1;
    }
    std::cout << "PASS Inkling Mini served held-back route chunk " << chunk << " levers " << (levers ? "on" : "off")
              << ": "
              << (incumbent_only ? "incumbent arm digests" : "whole == fallback == pieces == staggered == incumbent")
              << " (" << prompt_lengths.size() << " prompt lengths; first id, scores, KV planes, histories, "
              << kServedSteps << " decode steps bitwise; neighbour == solo)\n";
    return 0;
#endif
}

#if !defined(__HIPCC__)
// Fill the resident image and compare the CLI's resident session with the production serving cohort.
inline int w4a4_prompt_parity(const char* checkpoint, weight::FormatId storage,
                              moe_core::grouped_w4a4::Activations activations) {
    constexpr unsigned chunk = 128U, generated = 4U, context = chunk + 1U + generated;
    constexpr std::array lengths{2U, chunk - 1U, chunk, chunk + 1U};
    std::array<std::vector<unsigned>, lengths.size()> prompts, expected_ids;
    std::array<std::vector<float>, lengths.size()> expected_scores;
    for (std::size_t i = 0; i < lengths.size(); ++i)
        for (unsigned row = 0; row < lengths[i]; ++row) prompts[i].push_back(cohort_token(0U, row));
    {
        // Match the server's grouped decode arithmetic and use a singleton tail at chunk + 1.
        MiniResidentDecoder decoder(checkpoint, context, chunk, false, MiniForwardBackend::default_step_graphs, storage);
        std::vector<float> bf16_scores(kOutputVocabulary);
        (void)decoder.prefill(prompts[2U], bf16_scores);
        decoder.set_moe_w4a4(activations);
        static_assert(MiniMoeConfig::format(0U) == weight::microscaled::MatrixFormat::nvfp4);
        if (decoder.step_program_backend().moe_w4a4_class(0U) != activations)
            throw std::logic_error("resident NVFP4 layer did not bind the selected W4A4 class");
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            decoder.reset_gate_session();
            auto& scores = expected_scores[i];
            auto& ids = expected_ids[i];
            scores.resize(kOutputVocabulary);
            ids.push_back(decoder.prefill(prompts[i], scores));
            while (ids.size() < generated && ids.back() != kMiniEosToken) ids.push_back(decoder.decode(ids.back()));
        }
        if (std::memcmp(expected_scores[2U].data(), bf16_scores.data(), bf16_scores.size() * sizeof(float)) == 0)
            throw std::logic_error("W4A4 matched the BF16 control at full resident capacity");
    }

    auto decoder = std::make_unique<MiniResidentDecoder>(checkpoint, context, chunk, false,
        MiniForwardBackend::default_step_graphs, storage);
    decoder->set_moe_w4a4(activations);
    serve::FixedKvCohort<MiniResidentDecoder> backend(std::move(decoder), context, 1U, 1U);
    serve::CohortConfig config;
    config.context_draft = false;
    config.max_draft = 0U;
    config.prompt_slice = chunk;
    serve::CohortDecoder cohort(backend, config);
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        bool saw_final_scores = false;
        serve::CohortRequest request;
        request.id = i + 1U;
        request.prompt = prompts[i];
        request.max_tokens = generated;
        request.stop = {kMiniEosToken};
        request.prefilled = [&](std::uint64_t rows) {
            if (rows != lengths[i]) return;
            const auto scores = backend.read_final_logits(0U);
            if (scores.size() != expected_scores[i].size() ||
                std::memcmp(scores.data(), expected_scores[i].data(), scores.size_bytes()) != 0)
                throw std::logic_error("W4A4 CLI and served prompt logits differ");
            saw_final_scores = true;
        };
        cohort.submit(std::move(request));
        cohort.run();
        const auto results = cohort.take_finished();
        if (results.size() != 1U || !results[0].error.empty() || !results[0].first_from_prefill ||
            !saw_final_scores || results[0].ids != expected_ids[i])
            throw std::logic_error("W4A4 CLI and served generation differ");
        std::cout << "PASS " << moe_core::grouped_w4a4::identity(activations) << " prompt rows " << lengths[i]
                  << " (raw logits and all generated IDs)\n";
    }
    return 0;
}
#endif

inline int split_slot_lanes(const char* checkpoint, weight::FormatId storage, bool wide) {
    constexpr unsigned context = 32U, slots = 64U, steps = 2U;
    const unsigned physical = wide ? slots : MiniResidentDecoder::kMixedVerifyPassLimit;
    auto owned = std::make_unique<MiniResidentDecoder>(checkpoint, context, 8U, true,
        MiniForwardBackend::default_step_graphs, storage, 0U, false, kFixtureHip ? slots : physical,
        0U, false, false, false, MiniLowBitRows{}, slots, false, kFixtureHip);
    auto& decoder = *owned;
    if constexpr (kFixtureHip) decoder.set_wide_served_rows(wide);
    decoder.keep_prefill_grouped();
    MiniFixedCohort cohort(std::move(owned), context, physical, slots, {}, slots);
    std::array<serve::CohortGroup, slots> groups;
    std::array<unsigned, slots> tokens{}, picks{}, keep{};
    keep.fill(1U);
    std::vector<std::uint16_t> row;
    std::vector<float> history;
    std::array<std::array<LaneStep, steps>, slots> expected{};
    const auto observe = [&](unsigned slot, unsigned step, unsigned pick, LaneStep& record) {
        record.top = pick;
        const auto logits = cohort.read_final_logits(slot);
        Fnv64 hash;
        hash.add(logits.data(), logits.size_bytes());
        record.logits = hash.value;
        digest_state(decoder, slot, record, row, history);
        if (record.position != 3U + step) throw std::logic_error("split cohort frontier differs");
    };
    for (unsigned slot = 0; slot < slots; ++slot) {
        const unsigned prompt[] = {cohort_token(slot, 0U), cohort_token(slot, 1U), cohort_token(slot, 2U)};
        cohort.prefill(slot, prompt, true);
        const serve::CohortGroup single{slot, 1U, true};
        for (unsigned step = 0; step < steps; ++step) {
            const unsigned input[] = {cohort_token(slot, 3U + step)};
            unsigned pick[1] = {};
            cohort.verify(std::span(&single, 1U), input, pick);
            const auto work = cohort.verify_work();
            if (work.physical_rows != 1U || work.max_pass_rows != 1U)
                throw std::logic_error("one live lane did not use a one-row pass");
            observe(slot, step, pick[0], expected[slot][step]);
            cohort.commit(std::span(keep).first(1U));
        }
        cohort.release(slot);
        cohort.prefill(slot, prompt, true);
    }
    for (unsigned step = 0; step < steps; ++step) {
        for (unsigned i = 0; i < slots; ++i) {
            const unsigned slot = (i * 13U + step) % slots;
            groups[i] = {slot, 1U, true, slot + 1U, 3U + step, i};
            tokens[i] = cohort_token(slot, 3U + step);
        }
        cohort.verify(groups, tokens, picks);
        const auto work = cohort.verify_work();
        if (work.passes != slots / physical || work.physical_rows != slots || work.max_pass_rows != physical)
            throw std::logic_error("cohort ran an unexpected physical pass plan");
#if defined(__HIPCC__)
        if (wide && exec::resolve_cohort_programs().capture_enabled(MiniForwardBackend::default_step_graphs, true) &&
            MiniResidentModel::hip_eager_lanes() &&
            (step == 0U ? work.captures != 1U : work.replays != 1U))
            throw std::logic_error("wide HIP cohort did not capture and replay its live width");
#else
        if (wide && decoder.cohort_programs().enabled && MiniForwardBackend::default_step_graphs) {
            if (work.h2d_bytes != std::size_t{physical} * sizeof(exec::CohortTableRow) ||
                (step == 0U ? work.captures != 1U : work.replays != 1U))
                throw std::logic_error("wide cohort did not capture and replay its row table");
        }
#endif
        for (unsigned i = 0; i < slots; ++i) {
            const auto slot = groups[i].lane;
            LaneStep got;
            observe(slot, step, picks[i], got);
            if (got != expected[slot][step]) throw std::logic_error("split cohort lane differs from solo");
        }
        cohort.commit(keep);
    }
    std::cout << "PASS serve cohort slots=64 physical_rows=" << physical << '\n';
    return 0;
}

inline int decode_advance_identity(const char* checkpoint, unsigned lanes, std::string_view form) {
    if (!kFixtureHip || (lanes != 1U && lanes != 32U && lanes != 64U))
        throw std::invalid_argument("advance identity requires HIP and 1, 32 or 64 lanes");
    const auto kv_form = form == "int8" ? kv::Form::int8_token : form == "int4" ? kv::Form::int4_g16 : kv::Form::bf16;
    if (form != "bf16" && form != "bf16-paged" && form != "int8" && form != "int4")
        throw std::invalid_argument("advance identity KV must be bf16, bf16-paged, int8 or int4");
    const bool paged = form != "bf16";
    constexpr unsigned context = 256U, chunk = 128U, rounds = 4U;
    MiniResidentDecoder decoder(checkpoint, context, chunk, true, true, weight::kBf16WeightStorage,
        0U, false, lanes, 0U, false, false, false, MiniLowBitRows{}, lanes, false, true, kv_form, 0U, false, 0U, 0U, paged);
    decoder.set_wide_served_rows(false);
    decoder.allocate_slots(lanes);
    const auto first = (paged ? decoder.paged_kv_block_rows() : 16U) - 2U;
    std::vector<unsigned> slots(lanes), ids(lanes), picks(lanes);
    for (unsigned slot = 0; slot < lanes; ++slot) {
        slots[slot] = slot;
        std::vector<unsigned> prompt(first + slot % 2U);
        for (unsigned position = 0; position < prompt.size(); ++position)
            prompt[position] = cohort_token(slot, position);
        decoder.prefill_slot(slot, prompt, true);
        ids[slot] = cohort_token(slot, static_cast<unsigned>(prompt.size()));
    }
    Fnv64 tokens;
    for (unsigned round = 0; round < rounds; ++round) {
        auto prepare = []() noexcept {};
        serve::DecodeOverlap overlap(prepare, serve::decode_advance_enabled());
        decoder.with_decode_overlap(overlap, [&] { decoder.decode_slots(slots, ids, picks, false); });
        const auto work = decoder.decode_slot_work();
        if (work.passes != (lanes == 1U ? 1U : lanes / 16U) || work.physical_rows != lanes)
            throw std::logic_error("advance identity did not run the requested physical passes");
        tokens.add(picks.data(), picks.size() * sizeof(unsigned));
        ids.swap(picks);
    }
    decoder.discard_plain_decode_advance();
    Fnv64 raw_kv, histories, continuation;
    std::vector<std::uint8_t> row;
    std::vector<float> history, scores(decoder.logit_width());
    for (const auto slot : slots) {
        const auto view = decoder.slot_view(slot);
        if (view.committed != first + slot % 2U + rounds)
            throw std::logic_error("advance identity published a wrong frontier");
        for (const auto visit : MiniSessionStatePlan::visits()) {
            const auto& layout = view.plan.visit(visit);
            const auto kv_rows = session::slice_kv_visit(view.plan, visit, view.kv);
            row.resize(layout.kv_row_words() * sizeof(std::uint16_t));
            for (unsigned position = first; position < view.committed; ++position) {
                const auto physical = kv_rows.wrapped ? position % kv_rows.slots : position;
                for (const bool value : {false, true}) {
                    const auto* device_row = paged ? kv_rows.host_pages.row(physical, value, row.size()) :
                        reinterpret_cast<const std::uint8_t*>(value ? kv_rows.values : kv_rows.keys) + physical * row.size();
                    mini_gpu::copy(row.data(), device_row, row.size(), mini_gpu::device_to_host, nullptr);
                    mini_gpu::synchronize(nullptr);
                    raw_kv.add(row.data(), row.size());
                }
            }
        }
        history.resize(view.history.size());
        mini_gpu::copy(history.data(), view.history.data(), view.history.size_bytes(), mini_gpu::device_to_host, nullptr);
        mini_gpu::synchronize(nullptr);
        histories.add(history.data(), view.history.size_bytes());
    }
    // The following scored append reuses the discarded frontier and proves
    // the restored histories and KV still produce the same raw continuation.
    decoder.decode_slots(slots, ids, picks, true);
    for (const auto slot : slots) {
        decoder.read_slot_logits(slot, scores);
        continuation.add(scores.data(), scores.size() * sizeof(float));
    }
    tokens.add(picks.data(), picks.size() * sizeof(unsigned));
    std::cout << "ADVANCE-IDENTITY lanes=" << lanes << " kv=" << form << std::hex
              << " ids=" << tokens.value << " raw_kv=" << raw_kv.value << " history=" << histories.value
              << " resumed_logits=" << continuation.value << std::dec << '\n';
    return 0;
}

inline int greedy_prefix_probe() {
    constexpr unsigned vocabulary = 16U, lanes = core::ResidentGreedy::max_device_pick_rows >= 128U ? 64U : 8U;
    constexpr unsigned rows = lanes * 2U, rounds = 200U;
    std::array<session::SlotRows, lanes> groups{};
    std::array<std::span<const unsigned>, lanes> stops{};
    std::array<unsigned, rows> ids{}, picks{};
    std::array<unsigned, lanes> expected{}, keep{};
    std::array<float, rows * vocabulary> scores{};
    for (unsigned lane = 0; lane < lanes; ++lane) {
        groups[lane] = {lane, 2U};
        const auto row = lane * 2U;
        ids[row + 1U] = 4U;
        picks[row] = lane % 3U == 0U ? 3U : 4U;
        picks[row + 1U] = 5U;
        if (lane % 3U == 1U) stops[lane] = std::span(picks).subspan(row, 1U);
        scores[row * vocabulary + picks[row]] = 1.0F;
        scores[(row + 1U) * vocabulary + picks[row + 1U]] = 1.0F;
        expected[lane] = serve::greedy_window_keep(std::span(ids).subspan(row, 2U),
                                                  std::span(picks).subspan(row, 2U), stops[lane]);
    }
    device::native::StreamOwner stream;
    device::native::Buffer<float> logits(scores.size());
    device::native::copy(logits.data(), scores.data(), sizeof(scores), device::native::host_to_device, stream.get());
    device::native::synchronize(stream.get());
    core::ResidentGreedy picker(rows, vocabulary);
    core::CohortGreedyPrefix prefix;
    const auto run = [&](bool gpu) {
        if (gpu && !prefix.prepare(groups, ids, stops)) throw std::logic_error("prefix probe geometry declined");
        picker.enqueue_rows(logits.span(), rows, vocabulary, stream.get());
        if (gpu) prefix.enqueue(lanes, picker, stream.get());
        device::native::synchronize(stream.get());
        if (gpu) prefix.read(keep);
        else for (unsigned lane = 0; lane < lanes; ++lane) {
            const auto row = lane * 2U;
            const std::array<unsigned, 2U> top{picker.token(row), picker.token(row + 1U)};
            keep[lane] = serve::greedy_window_keep(std::span(ids).subspan(row, 2U), top, stops[lane]);
        }
        if (keep != expected) throw std::runtime_error("batched greedy prefix probe differs from host decisions");
    };
    run(false);
    run(true);
    std::array<double, 2U> us{};
    for (unsigned i = 0; i < rounds; ++i) for (unsigned arm = 0; arm < 2U; ++arm) {
        const auto mode = (arm + i) % 2U;
        const auto start = std::chrono::steady_clock::now();
        run(mode != 0U);
        us[mode] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    }
    std::cout << "PASS greedy prefixes lanes=" << lanes << " rows=" << rows << " mean_host_us=" << us[0] / rounds
              << " mean_device_us=" << us[1] / rounds << '\n';
    return 0;
}

inline int mixed_windows(const char* checkpoint, weight::FormatId storage, bool wide = false) {
    constexpr unsigned context = 256U;
    const unsigned slots = wide ? 64U : 8U, physical = wide ? 128U : 16U;
#if defined(__HIPCC__)
    if (wide) throw std::invalid_argument("wide mixed windows require the CUDA row table");
#endif
    constexpr unsigned depth = MiniResidentDecoder::kMaxVerifyRows;
    auto owned = std::make_unique<MiniResidentDecoder>(checkpoint, context, wide ? 128U : 64U, true,
        MiniForwardBackend::resolve_step_graphs(), storage, depth, false, slots, 0U, false, false, true,
        MiniLowBitRows{}, slots, false, true, kv::Form::bf16, 0U, false, 0U, physical);
    auto& decoder = *owned;
    if (!decoder.set_slot_windows(true)) throw std::logic_error("mixed fixture declined windows");
    const auto round_rows = decoder.max_mixed_round_rows();
    MiniFixedCohort cohort(std::move(owned), context, physical, slots, {}, round_rows);
    std::vector<serve::CohortGroup> groups(slots);
    std::vector<unsigned> keep(slots);
    std::vector<std::size_t> offsets(slots);
    std::vector<unsigned> input, expected, actual;
    for (unsigned slot = 0; slot < slots; ++slot) {
        const auto count = wide ? 2U : 2U + slot % (depth - 1U);
        groups[slot] = {slot, count, false};
        keep[slot] = slot % (count + 1U);
        offsets[slot] = input.size();
        for (unsigned row = 0; row < count; ++row)
            input.push_back(cohort_token(slot, 19U + slot + row));
    }
    expected.resize(input.size());
    actual.resize(input.size());

    const auto prefill = [&](unsigned slot) {
        std::vector<unsigned> prompt(19U + slot);
        for (unsigned row = 0; row < prompt.size(); ++row) prompt[row] = cohort_token(slot, row);
        cohort.prefill(slot, prompt, true);
    };
    std::vector<std::uint16_t> kv_row;
    std::vector<float> history;
    const auto observe = [&](unsigned slot) {
        LaneStep step;
        digest_state(decoder, slot, step, kv_row, history);
        if (step.position + 1U != 19U + slot + keep[slot]) throw std::logic_error("mixed fixture frontier");
        const serve::CohortGroup group{slot, 1U, true};
        const auto token = cohort_token(slot, step.position + 1U);
        cohort.verify(std::span(&group, 1U), std::span(&token, 1U), std::span(&step.top, 1U));
        Fnv64 hash;
        const auto logits = cohort.read_final_logits(slot);
        hash.add(logits.data(), logits.size_bytes());
        step.logits = hash.value;
        const unsigned one = 1U;
        cohort.commit(std::span(&one, 1U));
        return step;
    };

    std::vector<LaneStep> solo(slots);
    for (unsigned slot = 0; slot < slots; ++slot) {
        prefill(slot);
        const auto rows = groups[slot].rows;
        const auto group = std::span(groups).subspan(slot, 1U);
        const auto window = std::span(input).subspan(offsets[slot], rows);
        const auto picks = std::span(expected).subspan(offsets[slot], rows);
        if (slot % 3U == 0U) {
            // Make an accepted draft so the matching-stop case exercises the
            // difference between a kept input and the emitted terminal pick.
            cohort.verify(group, window, picks);
            const unsigned discard = 0U;
            cohort.commit_or_abort(std::span(&discard, 1U));
            window[1] = picks[0];
        }
        cohort.verify(group, window, picks);
        cohort.commit_or_abort(std::span(keep).subspan(slot, 1U));
        solo[slot] = observe(slot);
        cohort.release(slot);
        prefill(slot);
    }

    std::vector<std::span<const unsigned>> stops(slots);
    for (unsigned slot = 0; slot < slots; slot += 6U) stops[slot] = std::span(expected).subspan(offsets[slot], 1U);
    std::vector<unsigned> device_keep(slots);
    const bool prefix = envcfg::flag("STRIX_SERVE_DEVICE_GREEDY_PREFIX", false);
    const auto verify = [&] {
        if (prefix) {
            if (!cohort.verify_greedy_prefixes(groups, input, actual, stops, device_keep))
                throw std::logic_error("mixed fixture declined batched greedy decisions");
            for (unsigned slot = 0; slot < slots; ++slot) {
                const auto n = groups[slot].rows;
                const auto verdict = serve::greedy_window_keep(std::span(input).subspan(offsets[slot], n),
                    std::span(actual).subspan(offsets[slot], n), stops[slot]);
                if (device_keep[slot] != verdict) throw std::logic_error("mixed greedy prefix differs from host decision");
            }
        } else {
            cohort.verify(groups, input, actual);
        }
    };
    verify();
    if (wide) {
        std::vector<unsigned> discard(slots, 0U);
        cohort.commit_or_abort(discard);
        verify();
    }
    const auto work = cohort.verify_work();
    if ((wide ? work.passes != 1U : work.passes < 2U) || work.max_pass_rows > physical || actual != expected)
        throw std::runtime_error("mixed window pass plan or verified picks differ");
#if !defined(__HIPCC__)
    if (wide && serve::mixed_program_enabled() && decoder.cohort_programs().enabled &&
        MiniForwardBackend::resolve_step_graphs() && work.replays != 1U)
        throw std::runtime_error("wide mixed window graph did not replay");
#endif
    cohort.commit_or_abort(keep);
    for (unsigned slot = 0; slot < slots; ++slot)
        if (observe(slot) != solo[slot]) throw std::runtime_error("mixed window resumed logits or committed state differ");
    std::cout << "PASS mixed windows slots=" << slots << " rows=" << input.size() << " passes=" << work.passes
              << " ids=equal resumed_logits=bitwise kv=bitwise history=bitwise\n";
    return 0;
}

}  // namespace strix::inkling2::test

int main(int argc, char** argv) {
    using namespace strix;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--greedy-prefix-no-model")
            return inkling2::test::greedy_prefix_probe();
        if (argc < 2)
            throw std::invalid_argument("expected MODEL.safetensors [--qualify-q8] [--served-route] [--served-prefill | --served-held-back CHUNK "
                 "[--held-back-levers] [--held-back-incumbent]] [--served-prompts LIST] [--graph-times] "
                 "[--mixed-windows | --wide-mixed-windows] [--split-slots | --wide-slots]");
        if (argc > 2 && std::string_view(argv[2]) == "--decode-advance-identity") {
            if (argc != 5) throw std::invalid_argument("expected MODEL --decode-advance-identity LANES KV");
            return inkling2::test::decode_advance_identity(argv[1], session::head_gate_u32(argv[3]), argv[4]);
        }
#if defined(__HIPCC__)
        if (argc > 2 && std::string_view(argv[2]) == "--wide-w6-gate") {
            if (argc != 8)
                throw std::invalid_argument("expected MODEL --wide-w6-gate MANIFEST OUT ARM ROWS WIDTH");
            return inkling2::test::run_grouped_w6_gate(argv[1], argv[3], argv[4], argv[5],
                session::head_gate_u32(argv[6]), session::head_gate_u32(argv[7]));
        }
        if (argc > 2 && std::string_view(argv[2]) == "--attn-wmma-gate") {
            if (argc != 8)
                throw std::invalid_argument("expected MODEL --attn-wmma-gate MANIFEST OUT ARM ROWS bf16|int8");
            const std::string_view format = argv[7];
            if (format != "bf16" && format != "int8")
                throw std::invalid_argument("attention WMMA gate KV format must be bf16 or int8");
            return inkling2::test::run_hip_decode_wmma_gate(argv[1], argv[3], argv[4], argv[5],
                session::head_gate_u32(argv[6]), format == "int8" ? kv::Form::int8_token : kv::Form::bf16);
        }
#else
        if (argc > 2 && std::string_view(argv[2]) == "--cuda-controller-router-gate") {
            if (argc != 9)
                throw std::invalid_argument("expected MODEL --cuda-controller-router-gate LEVER MANIFEST OUT ARM ROWS LANES");
            using inkling2::test::CudaCohortGate;
            const std::string_view lever{argv[3]};
            if (lever != "controller" && lever != "router")
                throw std::invalid_argument("CUDA cohort gate lever must be controller or router");
            return inkling2::test::run_grouped_decode_gate(argv[1], argv[4], argv[5], argv[6],
                session::head_gate_u32(argv[7]), session::head_gate_u32(argv[8]),
                lever == "controller" ? CudaCohortGate::controller : CudaCohortGate::router);
        }
        if (argc > 2 && std::string_view(argv[2]) == "--wide-gate") {
            if (argc != 7)
                throw std::invalid_argument("expected MODEL --wide-gate MANIFEST OUT ARM ROWS");
            return inkling2::test::run_grouped_decode_gate(argv[1], argv[3], argv[4], argv[5],
                                                            session::head_gate_u32(argv[6]));
        }
        if (argc > 2 && std::string_view(argv[2]) == "--wide-dense-gate") {
            if (argc != 8)
                throw std::invalid_argument("expected MODEL --wide-dense-gate MANIFEST OUT ARM ROWS LANES");
            return inkling2::test::run_grouped_decode_gate(argv[1], argv[3], argv[4], argv[5],
                session::head_gate_u32(argv[6]), session::head_gate_u32(argv[7]),
                inkling2::test::CudaCohortGate::wide_dense);
        }
#endif
        auto storage = weight::kBf16WeightStorage;
        bool served_route = false;  // the served route lever (off: the incumbent served decoder)
        bool served_prefill = false, graph_times = false, mixed_windows = false, wide_mixed_windows = false;
        bool split_slots = false, wide_slots = false;
        unsigned held_back = 0;  // --served-held-back CHUNK
        bool held_back_levers = false, held_back_incumbent = false;
        std::vector<unsigned> prompt_lengths(inkling2::test::kServedPrompt.begin(), inkling2::test::kServedPrompt.end());
        for (int i = 2; i < argc; ++i) {
            const std::string_view option{argv[i]};
            if (option == "--qualify-q8") storage = weight::kQ8WeightStorage;
            else if (option == "--served-route") served_route = true;
            else if (option == "--served-prefill") served_prefill = true;
            else if (option == "--graph-times") graph_times = true;
            else if (option == "--mixed-windows") mixed_windows = true;
            else if (option == "--wide-mixed-windows") wide_mixed_windows = true;
            else if (option == "--split-slots") split_slots = true;
            else if (option == "--wide-slots") wide_slots = true;
            else if (option == "--served-held-back" && i + 1 < argc)
                held_back = static_cast<unsigned>(std::stoul(argv[++i]));
            else if (option == "--held-back-levers") held_back_levers = true;
            else if (option == "--held-back-incumbent") held_back_incumbent = true;
            else if (option == "--served-prompts" && i + 1 < argc)
                prompt_lengths = inkling2::test::parse_served_prompts(argv[++i]);
            else throw std::invalid_argument("unknown option: " + std::string(option));
        }
        if (mixed_windows || wide_mixed_windows)
            return inkling2::test::mixed_windows(argv[1], storage, wide_mixed_windows);
        if (served_prefill)
            return inkling2::test::served_prefill(argv[1], storage, prompt_lengths);
        if (held_back != 0U)
            return inkling2::test::served_held_back(argv[1], storage, prompt_lengths, held_back, held_back_levers,
                                                    held_back_incumbent);
        if (split_slots && wide_slots) throw std::invalid_argument("choose one slot pass plan");
        if (split_slots || wide_slots) return inkling2::test::split_slot_lanes(argv[1], storage, wide_slots);
#if !defined(__HIPCC__)
        inkling2::MiniWeightOptions options;
        options.tier.profile = profile::Name::fast;
        const auto activations = inkling2::admit_mini_moe_w4a4(inkling2::resolve_mini_profile(options, true), "cuda");
        if (moe_core::grouped_w4a4::w4a4_gate_up(activations))
            return inkling2::test::w4a4_prompt_parity(argv[1], storage, activations);
#endif
        // The production admission (the server's, inkling2_mini_serve.cpp), decided before the decoder is built.
#if defined(__HIPCC__)
        constexpr bool hip_backend = true;
#else
        constexpr bool hip_backend = false;
#endif
        const bool admitted = inkling2::mini_served_prefill_emits_first(hip_backend, served_route);
        if (served_route && !admitted) std::cout << "NOTE served route lever declined by this backend\n";
        return inkling2::test::cohort_lanes(argv[1], storage, served_route, admitted, graph_times);
    } catch (const std::exception& error) {
        std::cerr << "FAIL Inkling Mini cohort lanes: " << error.what() << '\n';
        return 1;
    }
}
