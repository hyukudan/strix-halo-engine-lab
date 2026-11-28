#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::pair::state {

using ImportBinding = std::array<std::uint8_t, 32>;

// A negative vote permits both ranks to discard and retry locally. An exchange failure propagates separately.
struct ImportRejected : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void log_import_fallback(std::uint32_t rank, std::uint32_t slot, std::uint64_t id, const char* reason) {
    std::fprintf(stderr, "handoff: rank %u discarded slot %u, transaction %016llx, fallback local: %s\n", rank, slot,
                 static_cast<unsigned long long>(id), reason);
}

// The receiver can abandon a queued import up to its commit vote. Once the scheduler claims it the receiver
// waits for the verdict, so a timeout cannot report an abort that is followed by publication.
class ImportPublication {
    enum class Status { open, cancelled, committing };
    std::atomic<Status> status_{Status::open};

public:
    bool cancel() {
        auto expected = Status::open;
        return status_.compare_exchange_strong(expected, Status::cancelled) || expected == Status::cancelled;
    }
    bool cancelled() const { return status_.load() == Status::cancelled; }
    bool begin_commit() {
        auto expected = Status::open;
        return status_.compare_exchange_strong(expected, Status::committing);
    }
};

// Preserve the import vote record: status and frontier followed by the engine's binding bytes.
template <class Exchange>
void import_vote(const char* phase, bool ok, std::string_view why, const ImportBinding& binding, std::uint64_t frontier,
                 Exchange&& exchange, std::uint64_t seq) {
    std::array<std::uint8_t, 48> local{}, remote{};
    const std::uint64_t head[2] = {ok ? 1U : 0U, frontier};
    std::memcpy(local.data(), head, sizeof head);
    std::memcpy(local.data() + sizeof head, binding.data(), binding.size());
    bool paired = true;
    if constexpr (requires { static_cast<bool>(exchange); }) paired = static_cast<bool>(exchange);
    if (paired) exchange(std::as_bytes(std::span(local)), std::as_writable_bytes(std::span(remote)), seq);
    if (!ok) throw ImportRejected(std::string("import ") + phase + ": this rank: " + std::string(why.empty() ? "not ready" : why));
    if (!paired) return;
    std::uint64_t peer[2]{};
    std::memcpy(peer, remote.data(), sizeof peer);
    if (peer[0] != 1U) throw ImportRejected(std::string("import ") + phase + ": the peer rank failed");
    if (peer[1] != frontier || std::memcmp(remote.data() + sizeof peer, binding.data(), binding.size()) != 0)
        throw ImportRejected(std::string("import ") + phase + ": the ranks staged different hand-offs (binding / frontier mismatch)");
}

template <class Exchange, class Work>
void import_phase(const char* phase, const ImportBinding& binding, std::uint64_t frontier,
                  Exchange&& exchange, std::uint64_t seq, Work&& work) {
    try {
        work();
    } catch (const std::exception& e) {
        import_vote(phase, false, e.what(), binding, frontier, exchange, seq);
        return;
    }
    import_vote(phase, true, {}, binding, frontier, exchange, seq);
}

// Neither rank can publish until both have restored into private slots. The relay must complete or refuse on
// both ranks. The binding describes the transaction, and each adapter prepares its own rank-local state.
template <class Exchange, class Prepare, class Relay, class Restore>
void stage_and_restore(const ImportBinding& binding, std::uint64_t frontier, Exchange&& exchange,
                       Prepare&& prepare, Relay&& relay, Restore&& restore) {
    import_phase("prepare", binding, frontier, exchange, 1, prepare);
    relay();
    import_phase("restore", binding, frontier, exchange, 2, restore);
}

}  // namespace strix::pair::state
