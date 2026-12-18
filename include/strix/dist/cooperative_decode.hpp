#pragma once

#include "strix/dist/transport.hpp"
#include "strix/pair/argmax_status.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace strix::dist::coop {

// A window is a single, ordered job. The owner alone selects and commits.
inline constexpr unsigned max_rows = 16;
struct Request {
    std::uint64_t sequence;
    std::uint32_t rows, vocabulary;
};
inline constexpr auto busy_id = pair::kNonFiniteId - 1U;
struct Slice {
    std::uint32_t first, count;
};
struct Candidate {
    float value;
    std::uint32_t id;  // global id, or pair::kNonFiniteId
    std::uint64_t ticket;
};
static_assert(sizeof(Candidate) == 16 && offsetof(Candidate, ticket) == 8);
using Window = std::array<Candidate, max_rows>;
enum class Peer { idle, busy, absent };
enum class Route { split, local, declined, lost };

// enqueue starts the projection and greedy reduction without waiting. finish
// fences that stream and returns global IDs. Neither callback advances state.
struct Projection {
    std::function<void(Slice)> enqueue;
    std::function<void(std::span<Candidate>)> finish;
};

class Head {
public:
    // One session per ordered link. Both ends agree model, arithmetic, shape
    // and owner before construction. Frame storage can be pinned by the caller.
    static constexpr std::size_t prefix = sizeof(Request);
    // rows is capacity. Each select uses output.size() active rows.
    Head(Transport* link, unsigned vocabulary, unsigned rows, std::span<std::byte> frame);
    [[nodiscard]] std::span<std::byte> hidden() const { return frame_.subspan(prefix); }
    [[nodiscard]] Route select(Peer availability, const Projection& local, std::span<Candidate> output);
    [[nodiscard]] bool connected() const noexcept { return link_ != nullptr; }
    void stop();
    // Receive one job. stage returns false for a busy helper, before GPU work.
    [[nodiscard]] bool assist(const std::function<bool(std::span<const std::byte>)>& stage,
                              const Projection& remote);

private:
    Transport* link_;
    unsigned vocabulary_, rows_;
    std::span<std::byte> frame_;
    std::uint64_t sequence_ = 0;
};

// Shared validation and merge. Commit only after every row is valid.
void finish_window(unsigned vocabulary, std::uint64_t sequence, std::span<Candidate> local,
                   std::span<const Candidate> peer, std::span<Candidate> output);

// Window grouped BF16 hook after the native router and before expert dispatch.
// All views are on the caller's device stream. False keeps the incumbent.
class SlotHook {
public:
    virtual ~SlotHook() = default;
    [[nodiscard]] virtual bool admits_rows(unsigned rows) const = 0;
    virtual bool dispatch(unsigned layer, unsigned rows, const float* input, const unsigned* ids, const float* weights,
                          const unsigned* status, unsigned* failure, float* output, void* stream) = 0;
};

} // namespace strix::dist::coop
