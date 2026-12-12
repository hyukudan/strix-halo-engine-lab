#pragma once

#include "../src/spec/wide_copy_cycle.hpp"
#include "strix/rotary_descriptor.hpp"
#include "strix/serial_session.hpp"
#include <array>

namespace strix::spec::test {

// Exercise the same external-owner transaction with host buffers. Serial
// replay recycles a single tap, so retaining its pointer instead of its bytes
// would corrupt every teacher row before the final handoff.
struct HostWide {
    struct DeviceView { std::uintptr_t address; std::uint64_t bytes, rows; };
    struct Ticket {
        unsigned token = 0;
        std::uint64_t position = 0;
        unsigned short* tap = nullptr;
        bool valid() const { return tap != nullptr; }
        unsigned predicted_token() const { return token; }
        std::uint64_t source_position() const { return position; }
        DeviceView view() const { return {reinterpret_cast<std::uintptr_t>(tap), 2, 1}; }
        std::optional<ModelContentIdentity> terminal_logits_digest() const {
            std::array<float, 16> scores{};
            scores.at(token) = 1;
            return raw_fp32_logits_digest(scores);
        }
    };
    struct Target {
        unsigned vocab_size = 16, hidden_size = 1, hc_count = 1;
        struct Step { SerialOp op; };
        struct { std::array<Step, 2> steps{Step{SerialOp::mlp_inject}, Step{SerialOp::final_hyper_mix}}; } execution;
        Target& model() { return *this; }
        Target& compiled() { return *this; }
        RotaryIdentity rotary_identity() const { return {}; }
        int stream() const { return 0; }
        Ticket adopt_prefill_row(SerialSessionContext&, unsigned, DeviceView, std::span<const float>, RotaryIdentity) {
            throw std::logic_error("partial window cannot adopt its wide terminal ticket");
        }
    };
    struct Owner {
        using PrefillStepObserver = std::function<void(std::size_t,
            const std::function<ExecutionDispatchContext(unsigned)>&)>;
        void set_prefill_step_observer(PrefillStepObserver) {}
        void discard_deferred() {}
        bool supports_tiled_prefill() const { return true; }
        KnownWindowOutputPolicy output_policy() const { return KnownWindowOutputPolicy::all_rows; }
        unsigned logical_rows() const { return 8; }
        RotaryIdentity rotary_identity() const { return {}; }
        float scores[8][16]{};
        struct Rows {
            std::vector<ExecutionBufferAddress> logits;
            std::vector<unsigned> logit_row_indices;
        };
        Rows execute(SerialSessionContext& session, std::span<const unsigned> inputs) {
            Rows result;
            for (unsigned r = 0; r < inputs.size(); ++r) {
                scores[r][r + 2] = 1;
                auto& row = result.logits.emplace_back();
                row.address = reinterpret_cast<std::uintptr_t>(scores[r]);
                row.bytes = sizeof(scores[r]);
                result.logit_row_indices.push_back(r);
                ++session.next_position;
                ++session.committed_tokens;
            }
            return result;
        }
    };
    struct Result {
        unsigned accepted_candidates = 0;
        std::vector<std::optional<ModelContentIdentity>> output_logits_digests;
    };
    struct GreedyRuntime {
        SerialSessionContext session;
        unsigned short tap = 0;
        unsigned publications = 0;
        bool disagree = false, abandoned = false;
        SerialSessionContext& target_session() { return session; }
        GreedyRuntime* window_verifier() { return this; }
        void flush_pending_window() {}
        void skip_cycle_sample() {}
        void fail_cycle() {}
        void abandon_wide_cycle(std::span<const unsigned>) { abandoned = true; }
        std::vector<unsigned> propose_wide(const Ticket&, unsigned, unsigned, std::span<const unsigned>,
                                           std::span<const unsigned> forced) { return {forced.begin(), forced.end()}; }
        Ticket replay_wide_row(unsigned input) {
            tap = static_cast<unsigned short>(input);
            ++session.committed_tokens;
            return {input + (disagree && input == 2 ? 2U : 1U), session.next_position++, &tap};
        }
        Result finish_wide_cycle(const Ticket&, Ticket pending, std::span<const DeviceView> teachers,
                                 std::span<const unsigned> inputs, std::span<const unsigned> emitted,
                                 unsigned verified, unsigned width, unsigned, std::span<const unsigned>) {
            if (width != 8 || verified != 4 || inputs.size() != 4 || teachers.size() != 4 ||
                emitted.size() != 4 || emitted.back() != 5 || pending.predicted_token() != 5 ||
                *pending.tap != 4 || session.next_position != 4 || session.committed_tokens != 4)
                throw std::logic_error("wrong pending ticket or frontier");
            for (unsigned r = 0; r < 4; ++r)
                if (inputs[r] != r + 1 || emitted[r] != r + 2 ||
                    *reinterpret_cast<const unsigned short*>(teachers[r].address) != r)
                    throw std::logic_error("predictor received a rejected or recycled tap");
            ++publications;
            return {3, {}};
        }
    };
    struct GreedyReply { unsigned status = 1, token = 0; };
    static constexpr unsigned greedy_rows_max = 8;
    static unsigned greedy_rows_scratch_bytes(unsigned, unsigned) { return 1; }
    static int execution_stream() { return 0; }
    static std::byte* allocate_device(std::size_t n, const char*) { return new std::byte[n]; }
    static void free_device(std::byte* p) { delete[] p; }
    static GreedyReply* allocate_replies(unsigned n) { return new GreedyReply[n]; }
    static void free_replies(GreedyReply* p) { delete[] p; }
    static void synchronize_device(const char*) {}
    static void synchronize_stream(int, const char*) {}
    static void download(void* d, const void* s, std::size_t n, const char*) { std::memcpy(d, s, n); }
    static void copy_device(void* d, const void* s, std::size_t n, int, const char*) { std::memcpy(d, s, n); }
    static void enqueue_greedy_rows(std::span<const ExecutionBufferAddress>, unsigned, ExecutionBufferAddress,
                                    GreedyReply*, int) {}
};

inline void wide_handoff() {
    SerialSessionStateLayout layout;
    SessionStateMemoryBinding memory;
    ExecutionRuntimeResources resources;
    resources.session_state_layout = &layout;
    resources.session_state_memory = &memory;
    HostWide::Target target;
    unsigned short initial = 0;
    const unsigned proposal[]{2, 3, 4, 12, 13, 14, 15};
    MtpWideCopyCycle<HostWide> cycle({std::make_shared<HostWide::Owner>()}, target, resources, true);
    for (bool disagree : {false, true}) {
        HostWide::GreedyRuntime greedy;
        greedy.disagree = disagree;
        const auto result = cycle.cycle(greedy, {1, 0, &initial}, 8, {}, proposal);
        if (result.has_value() == disagree || greedy.abandoned != disagree ||
            greedy.publications != (disagree ? 0U : 1U) || greedy.session.next_position != (disagree ? 0U : 4U))
            throw std::logic_error("wide transaction published the wrong prefix");
    }
    const auto stats = cycle.stats();
    if (stats.partial != 1 || stats.replayed_rows != 4 || stats.rows_accepted != 3 || stats.abandoned != 1)
        throw std::logic_error("wide transaction counters");
}

}  // namespace strix::spec::test
