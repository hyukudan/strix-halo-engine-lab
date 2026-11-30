#pragma once
// Two-node Gemma 4 route (--rank 0|1 [--transport usb4auto|usb4gpu|tcp --peer HOST]), selected by a --deploy spec
// pinning a staged topology (pipeline | disaggregated) or STRIX_G4_PAIR=1 (deployment.hpp: pair_route_selected).
// Prompt prefill is pipeline-parallel over the two nodes (prefill/pair.hpp): rank 0 runs layers [0, cut) of
// every prompt chunk, rank 1 layers [cut, 42) of the previous chunk at the same time. Rank 1 receives rank
// 0's K/V rows with the seam and commits them, so after the prompt it holds the complete stream and
// decodes alone ("prefill on two nodes, decode on one"; no separate KV hand-off).
// Session: rank 1 owns the requests (CLI or server). Before the first chunk of every fresh prompt of two or more
// chunks (shared pair::choose) it sends rank 0 one header and the prompt ids; rank 0 runs its stage and waits for
// the next header; a header with no prompt closes the session. STRIX_G4_PAIR_CUT selects the cut (deployment.hpp).
#include "coordinator.hpp"
#include "deployment.hpp"
#include "runtime.hpp"
#include <memory>
#include <span>
#include <vector>

namespace strix::gemma4::engine {
[[nodiscard]] bool pair_enabled(); // pair_route_selected()
// Chunks the coordinator gives prefill_rows for this prompt alone (both ranks size the pipe with it).
[[nodiscard]] std::size_t pair_chunk_count(std::size_t prompt, std::size_t chunk);
// Rank 1: binds the coordinator's prompt prefill hook for its lifetime (one live decoder per process); every fresh
// prompt that the shared regime sends to the pipeline is announced to rank 0 and prefilled through the seam. The
// destructor closes the session. last() is the "pair" receipt of the most recent prompt.
class PairDecoder {
public:
    PairDecoder(const Options& options, const Runtime& runtime);
    ~PairDecoder();
    PairDecoder(const PairDecoder&) = delete;
    PairDecoder& operator=(const PairDecoder&) = delete;
    [[nodiscard]] strix::serve::Json last() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// Rank 0: serves announced prompts until rank 1 closes the session. A non-empty `expect` (the CLI's own prompt)
// refuses any other prompt. emit receives the stage receipt of every prompt.
int run_pair_stage(const Options& options, const Runtime& runtime, std::span<const std::uint32_t> expect,
                   const std::function<void(strix::serve::Json)>& emit);
// CLI: one request. Rank 1 returns the coordinator's receipt (with "pair" fields), rank 0 its stage receipt.
// emit receives ids (empty on rank 0) and the receipt.
int run_pair(const Options& options, const Runtime& runtime, std::span<const std::uint32_t> prompt,
             const std::function<void(std::span<const std::uint32_t>, strix::serve::Json)>& emit);
} // namespace strix::gemma4::engine
