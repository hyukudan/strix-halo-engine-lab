#pragma once
// The session command line on the shared serving trunk (every engine whose server is a CohortSession with a KV home):
// one named session prefilled from a prompt file, generated, saved to / loaded from disk through the home's disk tier
// (CohortLaneStore::save_turn / load_turn), continued with a suffix, and optionally compared with a cold control that
// never saved. Token files are raw little-endian u32 ids; an output writes <output>.u32 (the continuation's ids) and
// <output>.fnv64 (hex fnv-64 of those bytes). The caller drives nothing else while it runs (the owner thread).
#include "strix/serve/cohort_session.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strix::serve {

struct CohortCliOptions {
    std::string id = "session";        // the named session (CohortTurn conversation)
    std::string prompt;                // u32 file: the first turn's prompt (not with load)
    std::string load, save;            // directories of the home's disk tier
    std::string suffix;                // u32 file: appended after the first turn's ids
    std::string output, control_output;
    std::uint32_t generate = 8, suffix_generate = 64;
};

struct CohortCliResult {
    std::vector<std::uint32_t> history;   // prompt + first turn ids (as saved / loaded)
    std::vector<std::uint32_t> suffix_ids, control_ids;
    std::uint64_t restored = 0;           // rows the suffix turn restored from the home

    [[nodiscard]] bool suffix_matches_after_restore(std::uint64_t alignment) const {
        return alignment && restored && restored % alignment == 0U &&
               !control_ids.empty() && control_ids == suffix_ids;
    }
};

// Runs the command line on `session` (whose queue is `queue`); throws std::runtime_error on a refused job, a session
// the home cannot keep, or a save / load failure. turn(id) gives the session's turn metadata (as the server's hook).
CohortCliResult run_cohort_cli(CohortSession& session, GenerationQueue& queue, const CohortCliOptions& options,
                               const std::function<std::shared_ptr<const CohortTurn>(const std::string&)>& turn);

[[nodiscard]] std::vector<std::uint32_t> read_token_file(const std::string& path);

// Execute one greedy request with the service's queue and scheduler before
// starting any listener. The receipt contains the full generated token IDs.
[[nodiscard]] Json run_token_cli(SessionRuntime&, GenerationQueue&, const std::string& prompt,
                                 std::uint32_t generate, std::span<const std::uint32_t> stops);

// Submit the prompts together through the same scheduler, returning one receipt per input in submission order.
[[nodiscard]] Json run_token_cli_batch(SessionRuntime&, GenerationQueue&, std::span<const std::string> prompts,
                                       std::uint32_t generate, std::span<const std::uint32_t> stops);

} // namespace strix::serve
