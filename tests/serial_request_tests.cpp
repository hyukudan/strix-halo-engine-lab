#include "strix/serial_request.hpp"
#include "strix/dist/lockstep_generation.hpp"
#include "../apps/bitcalc_measurement.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

// Row for (input, position): ties on purpose so first-max matters.
std::vector<float> scalar_seam_row(std::uint32_t input, std::uint64_t position) {
    std::vector<float> row(6, -1.0F);
    const auto best = static_cast<std::size_t>((input + position) % 5U);
    row[best] = 2.0F;
    row[best + 1U] = 2.0F;
    return row;
}

class ScalarSeamBackend final : public strix::SerialGreedyStepBackend {
public:
    std::vector<float> execute(std::uint32_t input, std::uint64_t position) override {
        ++full_rows;
        return scalar_seam_row(input, position);
    }
    std::uint32_t execute_greedy(std::uint32_t input, std::uint64_t position, std::uint64_t vocab) override {
        ++scalar_rows;
        expect(vocab == 6U, "scalar seam receives the request vocabulary");
        const auto row = scalar_seam_row(input, position);
        // Device-side stand-in: first index of the maximum.
        return static_cast<std::uint32_t>(std::max_element(row.begin(), row.end()) - row.begin());
    }
    int full_rows = 0;
    int scalar_rows = 0;
};

void continuation_scalar_seam_tests() {
    const std::vector<float> initial{0.0F, 3.0F, 3.0F, 1.0F, 0.0F, 0.0F};
    strix::SerialGreedyContinuationRequest continuation;
    continuation.initial_logits = initial;
    continuation.start_position = 4;
    continuation.vocab_size = 6;
    continuation.context_capacity = 64;
    continuation.max_new_tokens = 9;
    continuation.eos_token_id = 5;

    ScalarSeamBackend scalar;
    const auto device = strix::execute_serial_greedy_continuation(continuation, scalar);
    expect(scalar.full_rows == 0 && scalar.scalar_rows == static_cast<int>(device.steps_executed) &&
        device.steps_executed == 8U, "hookless continuation selects through the scalar seam, no full rows");

    // Reference: an identity hook forces the full-logits host first-max path.
    ScalarSeamBackend host;
    auto hooked = continuation;
    hooked.emission_hook = [](std::uint64_t, std::uint64_t, std::uint32_t argmax, std::span<const float>) {
        return argmax;
    };
    const auto reference = strix::execute_serial_greedy_continuation(hooked, host);
    expect(host.scalar_rows == 0 && host.full_rows == static_cast<int>(reference.steps_executed),
        "hooked continuation keeps the full-logits path");
    expect(device.generated_tokens == reference.generated_tokens && device.generated_tokens.front() == 1U &&
        device.final_position == reference.final_position && device.stop_reason == reference.stop_reason,
        "scalar seam continuation emits the same ids as the host first-max path");

    // Zero budget: the terminal prefix row is not selected (no finiteness check, no step).
    auto zero_budget = continuation;
    std::vector<float> poisoned(6, std::numeric_limits<float>::quiet_NaN());
    zero_budget.initial_logits = poisoned;
    zero_budget.max_new_tokens = 0;
    ScalarSeamBackend idle;
    const auto none = strix::execute_serial_greedy_continuation(zero_budget, idle);
    expect(none.generated_tokens.empty() && idle.scalar_rows == 0 && idle.full_rows == 0,
        "zero-budget continuation selects nothing");

    // EOS from the scalar seam stops without a further step.
    auto eos = continuation;
    eos.eos_token_id = 3;  // ids 1,0,0,1,3: stops after four scalar steps
    ScalarSeamBackend eos_backend;
    auto eos_host = eos;
    eos_host.emission_hook = hooked.emission_hook;
    ScalarSeamBackend eos_ref_backend;
    const auto eos_device = strix::execute_serial_greedy_continuation(eos, eos_backend);
    const auto eos_reference = strix::execute_serial_greedy_continuation(eos_host, eos_ref_backend);
    expect(eos_device.generated_tokens == eos_reference.generated_tokens &&
        eos_device.stop_reason == eos_reference.stop_reason &&
        eos_backend.scalar_rows == eos_ref_backend.full_rows && eos_backend.scalar_rows == 4 &&
        eos_device.generated_tokens == std::vector<std::uint32_t>({1, 0, 0, 1, 3}) &&
        eos_device.stop_reason == strix::SerialRequestStopReason::eos,
        "scalar seam EOS stop matches the host path step for step");
}

std::uint32_t synthetic_pick(std::uint32_t input, std::uint64_t position) {
    return ((input ^ static_cast<std::uint32_t>(position)) * 1664525U + 1013904223U) & 0xffffU;
}

class FakeResidentQueue final : public strix::ResidentDecodeQueue {
public:
    std::uint64_t position = 0, stop_at = UINT64_MAX;
    std::uint32_t begins = 0, submissions = 0, waits = 0, queued_at_first_wait = 0;
    bool aborted = false, fail_second_submit = false, fail_first_wait = false, corrupt_reply = false;

    std::uint32_t window_size() const noexcept override { return width; }
    void begin(const strix::SerialTokenContinuationRequest& request) override {
        ++begins;
        position = request.start_position;
        pending_ = request.initial_token;
        eos_ = request.eos_token_id;
        stop_on_eos_ = request.stop_on_eos;
        active_ = true;
    }
    void enqueue(std::uint32_t slot, std::uint32_t steps) override {
        if (++submissions == 2U && fail_second_submit) throw std::runtime_error("fake submit failure");
        if (outstanding_[slot]) throw std::logic_error("reply slot reused before its fence");
        outstanding_[slot] = true;
        auto& count = counts_[slot];
        count = 0;
        while (count < steps && active_) {
            pending_ = position == stop_at ? eos_ : synthetic_pick(pending_, position);
            ++position;
            replies_[slot][count++] = pending_;
            active_ = !stop_on_eos_ || pending_ != eos_;
        }
    }
    std::span<const std::uint32_t> wait(std::uint32_t slot) override {
        if (++waits == 1U) {
            queued_at_first_wait = submissions;
            if (fail_first_wait) throw std::runtime_error("fake wait failure");
        }
        if (!outstanding_[slot]) throw std::logic_error("wait without a submission");
        outstanding_[slot] = false;
        if (corrupt_reply) replies_[slot][0] = UINT32_MAX;
        return std::span(replies_[slot]).first(counts_[slot]);
    }
    void abort() noexcept override {
        aborted = true;
        outstanding_.fill(false);
    }

private:
    static constexpr std::uint32_t width = 8;
    std::array<bool, slots> outstanding_{};
    std::array<std::uint32_t, slots> counts_{};
    std::array<std::array<std::uint32_t, width>, slots> replies_{};
    std::uint32_t pending_ = 0, eos_ = 0;
    bool active_ = false, stop_on_eos_ = true;
};

// A model whose turn ends on more than one marker: every stop id ends the request like eos_token_id.
void multi_stop_tests() {
    // Replies 1, 2, 3, ... (the next id after the one consumed).
    const auto count_up = [](std::uint32_t token, std::uint64_t) { return token + 1U; };
    const std::array<std::uint32_t, 2> extra{5U, 3U};
    strix::SerialTokenContinuationRequest request{0U, 4U, 16U, 64U, 12U, 9U};
    const auto single = strix::execute_serial_token_continuation(request, count_up);
    expect(single.generated_tokens == std::vector<std::uint32_t>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) &&
        single.stop_reason == strix::SerialRequestStopReason::eos, "one stop id keeps the single-EOS behavior");
    expect(request.stops_at(9U) && !request.stops_at(3U), "no extra stop is consulted by default");

    request.extra_stop_tokens = extra;
    std::vector<std::uint32_t> emitted;
    std::uint32_t steps = 0;
    const auto stopped = strix::execute_serial_token_continuation(request,
        [&](std::uint32_t token, std::uint64_t position) { ++steps; return count_up(token, position); },
        [&](std::uint32_t token) { emitted.push_back(token); });
    expect(stopped.generated_tokens == std::vector<std::uint32_t>({0, 1, 2, 3}) && emitted == stopped.generated_tokens &&
        stopped.stop_reason == strix::SerialRequestStopReason::eos && steps == 3U,
        "the first extra stop ends the request without a further step");
    expect(request.stops_at(3U) && request.stops_at(5U) && request.stops_at(9U) && !request.stops_at(4U),
        "stop membership covers the EOS and every extra id");

    // An extra stop as the first selected id ends the request before any decode.
    auto at_once = request;
    at_once.initial_token = 5U;
    steps = 0;
    const auto immediate = strix::execute_serial_token_continuation(at_once,
        [&](std::uint32_t token, std::uint64_t position) { ++steps; return count_up(token, position); });
    expect(immediate.generated_tokens == std::vector<std::uint32_t>({5}) && steps == 0U,
        "an initial stop id needs no decode step");

    // stop_on_eos off: no id stops (fixed-length benchmarks), and the extra ids are not even validated.
    auto fixed = request;
    fixed.stop_on_eos = false;
    const std::array<std::uint32_t, 1> outside{99U};
    fixed.extra_stop_tokens = outside;
    const auto full = strix::execute_serial_token_continuation(fixed, count_up);
    expect(full.generated_tokens.size() == 12U && !fixed.stops_at(3U) && !fixed.stops_at(9U),
        "a fixed-length request ignores every stop id");

    auto invalid = request;
    invalid.extra_stop_tokens = outside;
    bool rejected = false;
    try { (void)strix::execute_serial_token_continuation(invalid, count_up); }
    catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected, "an extra stop outside the vocabulary is refused");

    // Windows: a stop may only be the last id of a window, whichever stop it is.
    const auto windowed = strix::execute_window_token_continuation(request, 4U,
        [](std::uint32_t anchor, std::uint64_t, std::uint32_t room, std::vector<std::uint32_t>& out) {
            for (std::uint32_t i = 1U; i <= room; ++i) {
                out.push_back(anchor + i);
                if (out.back() == 3U) break;
            }
        });
    expect(windowed.generated_tokens == stopped.generated_tokens &&
        windowed.stop_reason == strix::SerialRequestStopReason::eos, "a window ends on an extra stop");
    rejected = false;
    try {
        (void)strix::execute_window_token_continuation(request, 4U,
            [](std::uint32_t anchor, std::uint64_t, std::uint32_t room, std::vector<std::uint32_t>& out) {
                for (std::uint32_t i = 1U; i <= room; ++i) out.push_back(anchor + i);
            });
    } catch (const std::logic_error&) { rejected = true; }
    expect(rejected, "a window that runs past an extra stop is refused");

    // The resident queue selects against one id on the device: it refuses a request that names more.
    FakeResidentQueue queue;
    rejected = false;
    try { (void)strix::execute_resident_decode(request, queue); }
    catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected && queue.begins == 0U, "the resident queue must refuse extra stop ids before it starts");
}

void resident_decode_tests() {
    constexpr std::uint32_t eos = 65536U;
    using Reason = strix::SerialRequestStopReason;
    for (std::uint64_t budget = 0; budget < 30U; ++budget) {
        for (std::uint64_t room = 0; room < 25U; ++room) {
            for (std::uint64_t stop = 2U; stop < 27U; ++stop) {
                const strix::SerialTokenContinuationRequest request{
                    stop == 2U ? eos : 1U, 3U, eos + 1U, 3U + room, budget, eos};
                FakeResidentQueue fake;
                fake.stop_at = stop;
                const auto scalar = strix::execute_serial_token_continuation(request, [&](auto token, auto position) {
                    return position == stop ? eos : synthetic_pick(token, position);
                });
                const auto window = strix::execute_window_token_continuation(request, 8U,
                    [&](std::uint32_t token, std::uint64_t position, std::uint32_t count,
                        std::vector<std::uint32_t>& ready) {
                        for (std::uint32_t i = 0U; i < count; ++i) {
                            token = position + i == stop ? eos : synthetic_pick(token, position + i);
                            ready.push_back(token);
                            if (token == eos) break;
                        }
                    });
                expect(window.generated_tokens == scalar.generated_tokens && window.final_position == scalar.final_position &&
                       window.stop_reason == scalar.stop_reason && window.steps_executed == scalar.steps_executed,
                       "verified window continuation preserves serial budget, EOS and frontier");
                std::vector<std::uint32_t> emitted;
                const auto resident = strix::execute_resident_decode(request, fake, [&](auto ids) {
                    emitted.insert(emitted.end(), ids.begin(), ids.end());
                });
                expect(emitted == resident.generated_tokens && emitted == scalar.generated_tokens &&
                    resident.steps_executed == scalar.steps_executed && resident.final_position == scalar.final_position &&
                    resident.stop_reason == scalar.stop_reason, "resident and scalar continuation parity");
                expect(!fake.aborted && fake.waits == fake.submissions, "resident decode retires both slots");
                expect(fake.begins == (scalar.steps_executed != 0U ? 1U : 0U), "skip admission without a target step");
                expect(fake.begins == 0U || fake.position == scalar.final_position, "leave the final ID pending");
                expect(fake.begins == 0U || std::min(budget - 1U, room) <= 8U || fake.queued_at_first_wait == 2U,
                    "enqueue the next window before the first read");
            }
        }
    }

    const strix::SerialTokenContinuationRequest request{1U, 3U, eos + 1U, 100U, 40U, eos};
    for (auto failure : {&FakeResidentQueue::fail_second_submit, &FakeResidentQueue::fail_first_wait,
                         &FakeResidentQueue::corrupt_reply}) {
        FakeResidentQueue fake;
        fake.*failure = true;
        try {
            static_cast<void>(strix::execute_resident_decode(request, fake));
            expect(false, "resident decode must propagate queue failures");
        } catch (const std::runtime_error&) {
            expect(fake.aborted, "resident decode aborts on a queue or reply failure");
        }
    }
    FakeResidentQueue fake;
    try {
        static_cast<void>(strix::execute_resident_decode(request, fake, [](auto ids) {
            if (ids.size() > 1U) throw std::runtime_error("fake sink closed");
        }));
        expect(false, "resident decode must propagate sink failures");
    } catch (const std::runtime_error&) {
        expect(fake.aborted, "resident decode drains in-flight work on a sink failure");
    }
    constexpr std::uint32_t seed = 1U;
    FakeResidentQueue fixed;
    const auto result = strix::execute_resident_decode({seed, 3U, eos, 100U, 2U, seed, false}, fixed);
    expect(result.stop_reason == Reason::max_new_tokens && result.steps_executed == 1U,
        "fixed-budget continuation ignores the EOS word");
}

int benchmark_resident_decode() {
    constexpr std::uint64_t requests = 20000U, steps = 255U;
    const strix::SerialTokenContinuationRequest request{1U, 2048U, 65536U, 4096U, steps + 1U, UINT32_MAX, false};
    const auto measure = [&](const auto& run) {
        std::uint64_t checksum = 0;
        const auto start = std::chrono::steady_clock::now();
        for (std::uint64_t i = 0; i < requests; ++i)
            checksum += run().generated_tokens.back();
        const auto elapsed = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
        return std::pair{elapsed / static_cast<double>(requests * steps), checksum};
    };
    const auto scalar = [&] { return measure([&] {
        return strix::execute_serial_token_continuation(request, synthetic_pick);
    }); };
    const auto resident = [&] { return measure([&] {
        FakeResidentQueue fake;
        return strix::execute_resident_decode(request, fake);
    }); };
    for (unsigned pair = 0; pair < 6U; ++pair) {
        const auto a = pair % 2U == 0U ? scalar() : resident();
        const auto b = pair % 2U == 0U ? resident() : scalar();
        if (a.second != b.second) return 1;
        std::cout << "scalar_ns/token " << (pair % 2U == 0U ? a.first : b.first)
                  << " resident_ns/token " << (pair % 2U == 0U ? b.first : a.first)
                  << " checksum " << a.second << '\n';
    }
    return 0;
}

class ScriptedBackend final
    : public strix::SerialGreedyStepBackend {
public:
    std::vector<std::vector<float>> outputs;
    std::vector<std::pair<std::uint32_t, std::uint64_t>> calls;

    std::vector<float> execute(
        std::uint32_t token,
        std::uint64_t position) override {
        calls.emplace_back(
            token,
            position);
        const auto index =
            calls.size() - 1U;
        if (index >= outputs.size()) {
            throw std::runtime_error(
                "scripted backend exhausted");
        }
        return outputs[index];
    }
};

std::vector<float> logits(
    std::size_t vocab,
    std::uint32_t best,
    float best_value = 10.0F) {
    std::vector<float> values(
        vocab,
        -10.0F);
    values[best] =
        best_value;
    return values;
}

struct PromptCall {
    char kind;
    std::uint32_t first;
    std::uint32_t second;
    std::uint64_t position;
    bool operator==(const PromptCall&) const = default;
};

class PrefixBackend : public strix::SerialGreedyStepBackend {
public:
    std::optional<strix::GreedyPrefixRestore> restored;
    std::vector<std::pair<std::uint32_t,std::uint64_t>> calls;
    std::vector<std::uint32_t> captured;
    std::uint64_t position=0;
    std::uint32_t pending=0, restores=0, captures=0;
    bool fail_restore=false,fail_capture=false;
    std::vector<float> execute(std::uint32_t token,std::uint64_t p) override {
        return logits(8,execute_greedy(token,p,8));
    }
    std::uint32_t execute_greedy(std::uint32_t token,std::uint64_t p,std::uint64_t) override {
        expect(p==position,"restored cursor never replays an already consumed input");
        calls.emplace_back(token,p);++position;return(token+1U)%8U;
    }
    void execute_state(std::uint32_t token,std::uint64_t p) override { (void)execute_greedy(token,p,8); }
    std::optional<strix::GreedyPrefixRestore> try_restore_greedy_prefix(const strix::SerialGreedyRequest&) override {
        ++restores;if(fail_restore)throw std::runtime_error("contained restore failure");
        if(restored)position=restored->consumed_prefix;
        return restored;
    }
    void capture_greedy_prefix(std::span<const std::uint32_t> prefix,std::uint32_t next,std::uint64_t vocab) override {
        ++captures;if(fail_capture)throw std::runtime_error("contained capture failure");
        expect(position==prefix.size() && next<vocab,"prefix capture occurs at the consumed prompt/pending token frontier");
        captured.assign(prefix.begin(),prefix.end());pending=next;
    }
};

// Host policy fixture only. No native batching or performance is inferred.
class ChunkBackend final : public PrefixBackend {
public:
    std::uint32_t width=4, chunk_calls=0;
    bool malformed=false, throw_chunk=false;
    strix::SerialGreedyTokenCursor* cancel_during=nullptr;
    std::vector<std::vector<std::uint32_t>> known_chunks;
    std::uint32_t prefill_chunk_rows() const noexcept override {return width;}
    std::optional<std::uint32_t> execute_prefill_chunk(std::span<const std::uint32_t> tokens,
        std::uint64_t p,std::uint64_t vocabulary,bool terminal) override {
        ++chunk_calls;known_chunks.emplace_back(tokens.begin(),tokens.end());
        expect(tokens.size()==width && p==position,"chunk receives a complete known span at its actual frontier");
        if(throw_chunk) throw std::runtime_error("contained chunk failure");
        std::uint32_t next=0;
        for(const auto token:tokens) next=execute_greedy(token,position,vocabulary);
        if(cancel_during) cancel_during->cancel();
        if(malformed) return terminal?std::nullopt:std::optional<std::uint32_t>{next};
        return terminal?std::optional<std::uint32_t>{next}:std::nullopt;
    }
};
void chunk_cursor_tests() {
    for(const unsigned length:{4U,5U,7U,8U}) for(const unsigned width:{2U,4U}) {
        std::vector<std::uint32_t> prefix(length);for(unsigned i=0;i<length;++i) prefix[i]=i%6U;
        strix::SerialGreedyRequest request{prefix,8,20,3,7};
        PrefixBackend scalar;const auto reference=strix::execute_serial_greedy_token_request(request,scalar);
        ChunkBackend backend;backend.width=width;strix::SerialGreedyTokenCursor cursor(request);
        while(!cursor.done()) cursor.advance(backend,4);
        const auto actual=cursor.take_result();
        expect(actual.generated_tokens==reference.generated_tokens && actual.final_position==reference.final_position &&
            actual.steps_executed==reference.steps_executed && actual.stop_reason==reference.stop_reason &&
            backend.calls==scalar.calls && backend.captures==scalar.captures && backend.captured==prefix,
            "chunk/scalar tails preserve consumed inputs, pending outputs, EOS, cache capture and actual row accounting");
        expect(backend.chunk_calls>0U,"explicit complete known-input chunks actually use the capability");
        ChunkBackend paired;
        paired.width = width;
        strix::dist::lockstep::GreedyContinuation continuation(paired, {});
        std::ostringstream receipt;
        continuation.run(request, 1, {}, receipt);
        expect(paired.known_chunks == backend.known_chunks && paired.calls == scalar.calls,
            "lockstep forwards complete chunks and preserves the exact scalar suffix and decode inputs");
        std::size_t offset=0;for(const auto& chunk:backend.known_chunks) {
            expect(offset+chunk.size()<=prefix.size() && std::equal(chunk.begin(),chunk.end(),prefix.begin()+offset),
                "chunk capability never consumes an unknown generated input");offset+=chunk.size();
        }
    }
    const std::vector<std::uint32_t> prefix{1,2,3,4};
    for(const unsigned scenario:{0U,1U,2U,3U}) {
        auto request=strix::SerialGreedyRequest{prefix,8,16,scenario==0U?0U:3U,7};
        ChunkBackend backend;strix::SerialGreedyTokenCursor cursor(request);
        if(scenario==1U) backend.cancel_during=&cursor;
        if(scenario==2U) backend.malformed=true;
        if(scenario==3U) backend.throw_chunk=true;
        bool rejected=false;try {cursor.advance(backend,4);}catch(const std::exception&) {rejected=true;}
        if(scenario<2U) {
            expect(!rejected && cursor.done() && !cursor.failed() && cursor.result().final_position==4U &&
                cursor.result().steps_executed==4U && cursor.result().generated_tokens.empty() && backend.captures==0U,
                "zero emission or post-submit cancellation retains complete consumed prompt without pending publication");
            expect(cursor.cancelled()==(scenario==1U),"cancellation remains distinct from a zero emission budget");
        } else expect(rejected && cursor.failed() && cursor.result().generated_tokens.empty(),
            "failed or malformed chunk permanently disables cursor without emitting a token");
    }
    for(const unsigned width:{1U,2049U}) {
        ChunkBackend backend;backend.width=width;strix::SerialGreedyTokenCursor cursor({prefix,8,16,1,7});
        bool rejected=false;try {cursor.advance(backend,4);}catch(const std::invalid_argument&) {rejected=true;}
        expect(rejected && cursor.failed() && backend.calls.empty() && !backend.chunk_calls,
            "invalid capability rejects before model execution");
    }
    {
        ChunkBackend backend;strix::SerialGreedyTokenCursor cursor({prefix,8,16,1,7});
        while(!cursor.done()) cursor.advance(backend,3);
        expect(!backend.chunk_calls && cursor.result().final_position==4U,
            "scheduler chunk budget smaller than native width retains bounded scalar progress");
    }
    {
        const std::vector<std::uint32_t> cached_prefix{0,1,2,3,4};
        ChunkBackend backend;backend.restored=strix::GreedyPrefixRestore{1,std::nullopt};
        strix::SerialGreedyTokenCursor cursor({cached_prefix,8,16,1,7});cursor.advance(backend,4);
        expect(cursor.done() && backend.chunk_calls==1U && backend.known_chunks.front()==std::vector<std::uint32_t>({1,2,3,4}) &&
            cursor.result().restored_prefix_tokens==1U && cursor.result().steps_executed==4U &&
            cursor.result().generated_tokens==std::vector<std::uint32_t>{5},
            "proper-prefix restore chunks only the actual known suffix and preserves pending selection");
    }
}

void prefix_cursor_tests() {
    const std::vector<std::uint32_t> prefix{1,2,3};
    strix::SerialGreedyRequest request{prefix,8,16,3,7};
    PrefixBackend baseline;
    const auto expected=strix::execute_serial_greedy_token_request(request,baseline);
    expect(expected.generated_tokens==std::vector<std::uint32_t>{4,5,6} && expected.steps_executed==5U &&
        baseline.restores==1U && baseline.captures==1U && baseline.captured==prefix && baseline.pending==4U,
        "cache miss preserves greedy calls and captures the unconsumed first output exactly once");
    for(const std::uint64_t consumed:{1ULL,2ULL,3ULL}) {
        PrefixBackend backend;
        backend.restored=strix::GreedyPrefixRestore{consumed,consumed==prefix.size()?std::optional<std::uint32_t>{4}:std::nullopt};
        strix::SerialGreedyTokenCursor cursor(request);
        while(!cursor.done())cursor.advance(backend,1);
        const auto result=cursor.take_result();
        expect(result.generated_tokens==expected.generated_tokens && result.final_position==expected.final_position &&
            result.stop_reason==expected.stop_reason && result.restored_prefix_tokens==consumed &&
            result.steps_executed+consumed==expected.steps_executed && backend.restores==1U,
            "proper/exact restored prefixes retain greedy output, frontier and actual execution counts");
        expect(backend.calls.size()==result.steps_executed && backend.calls.front().second==consumed &&
            backend.calls.back()==std::pair<std::uint32_t,std::uint64_t>{5,4},
            "cached pending token is consumed once only when another output is requested");
        expect(backend.captures==(consumed==prefix.size()?0U:1U),"exact hits do not capture another identical snapshot");
    }
    for(const unsigned boundary:{0U,1U,2U,3U}) {
        auto bounded=request;
        PrefixBackend backend;backend.restored=strix::GreedyPrefixRestore{3,4};
        if(boundary==0U)bounded.max_new_tokens=0;
        if(boundary==1U)bounded.max_new_tokens=1;
        if(boundary==2U)bounded.context_capacity=prefix.size();
        if(boundary==3U)backend.restored->pending_token=7;
        const auto result=strix::execute_serial_greedy_token_request(bounded,backend);
        expect(result.steps_executed==0U && result.restored_prefix_tokens==3U && result.final_position==3U &&
            backend.calls.empty() && backend.captures==0U && result.generated_tokens.size()==(boundary==0U?0U:1U),
            "zero budget/EOS/output budget/capacity leave the cached final output unconsumed");
    }
    {
        PrefixBackend backend;backend.restored=strix::GreedyPrefixRestore{3,4};
        strix::SerialGreedyTokenCursor cursor(request);cursor.advance(backend);cursor.cancel();
        expect(cursor.cancelled() && cursor.result().generated_tokens==std::vector<std::uint32_t>{4} &&
            backend.calls.empty() && backend.position==3U,"cancellation after a hit retains its unconsumed bonus");
        PrefixBackend before;strix::SerialGreedyTokenCursor cancelled(request);cancelled.cancel();cancelled.advance(before);
        expect(before.restores==0U && before.calls.empty(),"pre-start cancellation cannot restore target state");
    }
    for(const auto bad:std::array<strix::GreedyPrefixRestore,5>{{{0,std::nullopt},{4,std::nullopt},{3,std::nullopt},{1,4},{3,8}}}) {
        PrefixBackend backend;backend.restored=bad;strix::SerialGreedyTokenCursor cursor(request);
        bool rejected=false;try{cursor.advance(backend);}catch(const std::invalid_argument&){rejected=true;}
        bool sticky=false;try{cursor.advance(backend);}catch(const std::logic_error&){sticky=true;}
        expect(rejected && sticky && cursor.failed() && backend.calls.empty() && backend.restores==1U,
            "malformed restore frontiers fail without target calls or a second restore attempt");
    }
    for(const bool capture:{false,true}) {
        PrefixBackend backend;backend.fail_restore=!capture;backend.fail_capture=capture;
        strix::SerialGreedyTokenCursor cursor(request);
        bool failed=false;try{cursor.advance(backend,8);}catch(const std::runtime_error&){failed=true;}
        expect(failed && cursor.failed() && cursor.result().generated_tokens.empty() &&
            backend.calls.size()==(capture?3U:0U),"contained cache transfer errors stop before any output publication");
    }
    {
        const std::array<std::uint32_t,1> short_prefix{1};
        PrefixBackend backend;
        strix::SerialGreedyTokenCursor cursor({short_prefix,8,UINT64_MAX,UINT64_MAX,7});
        bool rejected=false;try{cursor.advance(backend);}catch(const std::length_error&){rejected=true;}
        expect(rejected && backend.restores==0U && backend.calls.empty(),"response capacity is reserved before any cache restoration");
    }
}

// Position-derived full rows make a wrong tail/frontier observable without
// sharing the production scheduler's pair-selection logic.
struct PromptScript {
    std::vector<PromptCall> calls;
    std::size_t window_calls = 0;
    std::size_t throw_window = 0;
    bool return_eos = false;

    std::vector<float> row(std::uint64_t position) const {
        return logits(8, return_eos ? 7U :
            static_cast<std::uint32_t>((position + 2U) % 7U));
    }
};

class PromptWindows final : public strix::KnownPromptWindowBackend {
public:
    explicit PromptWindows(PromptScript& script) : script_(script) {}
    std::vector<float> execute_window(std::array<std::uint32_t, 2> tokens,
        std::uint64_t position) override {
        script_.calls.push_back({'W', tokens[0], tokens[1], position});
        ++script_.window_calls;
        if (script_.throw_window && script_.window_calls == script_.throw_window)
            throw std::runtime_error("window failure witness");
        return script_.row(position + 1U);
    }
private:
    PromptScript& script_;
};

class PromptSerial final : public strix::SerialGreedyStepBackend {
public:
    explicit PromptSerial(PromptScript& script) : script_(script) {}
    std::vector<float> execute(std::uint32_t token, std::uint64_t position) override {
        script_.calls.push_back({'S', token, 0, position});
        return script_.row(position);
    }
    void execute_state(std::uint32_t token, std::uint64_t position) override {
        script_.calls.push_back({'X', token, 0, position});
        throw std::logic_error("known prompt must retain full heads");
    }
    // The continuation uses the scalar seam; the base default (full row + host
    // first-max) keeps this script's 'S' trace for every generated step.
private:
    PromptScript& script_;
};

strix::KnownPromptGreedyRequest prompt_request(std::span<const std::uint32_t> tokens) {
    strix::KnownPromptGreedyRequest request;
    request.prompt_tokens = tokens;
    request.vocab_size = 8;
    request.context_capacity = 32;
    request.max_new_tokens = 2;
    request.eos_token_id = 7;
    return request;
}

void known_prompt_tests() {
    const std::vector<std::vector<std::uint32_t>> prompts{
        {1}, {1, 2}, {1, 2, 3, 4}, {1, 2, 7, 3, 4}};
    const std::vector<std::vector<PromptCall>> expected{
        {{'S', 1, 0, 0}, {'S', 2, 0, 1}},
        {{'W', 1, 2, 0}, {'S', 3, 0, 2}},
        {{'W', 1, 2, 0}, {'W', 3, 4, 2}, {'S', 5, 0, 4}},
        {{'W', 1, 2, 0}, {'W', 7, 3, 2}, {'S', 4, 0, 4}, {'S', 6, 0, 5}}};
    for (std::size_t index = 0; index < prompts.size(); ++index) {
        PromptScript script;
        PromptWindows windows(script);
        PromptSerial serial(script);
        auto request = prompt_request(prompts[index]);
        std::vector<std::uint64_t> boundaries;
        request.stop_between_windows = [&](std::uint64_t position) {
            boundaries.push_back(position);
            return false;
        };
        const auto result = strix::execute_known_prompt_greedy_request(request, windows, serial);
        const auto count = static_cast<std::uint64_t>(prompts[index].size());
        expect(script.calls == expected[index], "known prompt exact pair/tail/full-head continuation call order");
        expect(result.consumed_prompt_tokens == count && result.windows_executed == count / 2U &&
            result.serial_prompt_steps == count % 2U, "known prompt reports only actually consumed prompt work");
        expect(result.generation && result.generation->steps_executed == 1U &&
            result.generation->final_position == count + 1U &&
            result.generation->stop_reason == strix::SerialRequestStopReason::max_new_tokens &&
            result.generation->generated_tokens == std::vector<std::uint32_t>{
                static_cast<std::uint32_t>((count + 1U) % 7U),
                static_cast<std::uint32_t>((count + 2U) % 7U)},
            "generation begins from terminal prompt logits and leaves last output unconsumed");
        expect(boundaries == (count >= 4U ? std::vector<std::uint64_t>{2} :
            std::vector<std::uint64_t>{}), "predicate runs only before a subsequent complete pair");
    }
    {
        PromptScript script;
        PromptWindows windows(script);
        PromptSerial serial(script);
        auto request = prompt_request(prompts[2]);
        request.start_position = 2;
        const auto result = strix::execute_known_prompt_greedy_request(request, windows, serial);
        expect(script.calls == std::vector<PromptCall>{{'W', 1, 2, 2}, {'W', 3, 4, 4}, {'S', 0, 0, 6}} &&
            result.generation && result.generation->final_position == 7U,
            "nonzero start offsets both known windows and continuation without replaying prefix");
    }
    {
        PromptScript script;
        script.return_eos = true;
        PromptWindows windows(script);
        PromptSerial serial(script);
        const auto result = strix::execute_known_prompt_greedy_request(prompt_request(prompts[3]), windows, serial);
        expect(script.calls == std::vector<PromptCall>{{'W', 1, 2, 0}, {'W', 7, 3, 2}, {'S', 4, 0, 4}} &&
            result.consumed_prompt_tokens == 5U && result.generation &&
            result.generation->generated_tokens == std::vector<std::uint32_t>{7} &&
            result.generation->stop_reason == strix::SerialRequestStopReason::eos &&
            result.generation->steps_executed == 0U && result.generation->final_position == 5U,
            "interior prompt EOS is data; first generated EOS is emitted and never consumed");
    }
    {
        PromptScript script;
        PromptWindows windows(script);
        PromptSerial serial(script);
        auto request = prompt_request(prompts[3]);
        request.max_new_tokens = 0;
        const auto result = strix::execute_known_prompt_greedy_request(request, windows, serial);
        expect(script.calls == std::vector<PromptCall>{{'W', 1, 2, 0}, {'W', 7, 3, 2}, {'S', 4, 0, 4}} &&
            result.consumed_prompt_tokens == 5U && result.generation &&
            result.generation->generated_tokens.empty() && result.generation->steps_executed == 0U &&
            result.generation->final_position == 5U,
            "zero generation budget still consumes the entire known prompt and returns continuation result");
    }
    {
        PromptScript script;
        PromptWindows windows(script);
        PromptSerial serial(script);
        auto request = prompt_request(prompts[1]);
        request.start_position = 2;
        request.context_capacity = 4;
        request.max_new_tokens = 5;
        const auto result = strix::execute_known_prompt_greedy_request(request, windows, serial);
        expect(script.calls == std::vector<PromptCall>{{'W', 1, 2, 2}} && result.generation &&
            result.generation->generated_tokens == std::vector<std::uint32_t>{5} &&
            result.generation->stop_reason == strix::SerialRequestStopReason::context_capacity &&
            result.generation->steps_executed == 0U && result.generation->final_position == 4U,
            "exact capacity exposes one terminal prediction without executing it");
    }
    {
        const std::vector<std::uint32_t> three{1, 2, 3};
        PromptScript script;
        PromptWindows windows(script);
        PromptSerial serial(script);
        auto request = prompt_request(three);
        request.stop_between_windows = [](std::uint64_t) -> bool {
            throw std::logic_error("no boundary before the tail or continuation");
        };
        const auto result = strix::execute_known_prompt_greedy_request(request, windows, serial);
        expect(result.generation && script.calls == std::vector<PromptCall>{
            {'W', 1, 2, 0}, {'S', 3, 0, 2}, {'S', 4, 0, 3}},
            "N3 never queries cancellation before tail or generation");
    }
    {
        PromptScript uninterrupted;
        PromptWindows uw(uninterrupted);
        PromptSerial us(uninterrupted);
        auto request = prompt_request(prompts[3]);
        request.max_new_tokens = 4;
        const auto reference = strix::execute_known_prompt_greedy_request(request, uw, us);
        PromptScript resumed;
        PromptWindows rw(resumed);
        PromptSerial rs(resumed);
        std::vector<std::uint64_t> stops;
        request.stop_between_windows = [&](std::uint64_t position) { stops.push_back(position); return true; };
        const auto cut = strix::execute_known_prompt_greedy_request(request, rw, rs);
        expect(!cut.generation && cut.consumed_prompt_tokens == 2U && cut.windows_executed == 1U &&
            cut.serial_prompt_steps == 0U && stops == std::vector<std::uint64_t>{2} &&
            resumed.calls == std::vector<PromptCall>{{'W', 1, 2, 0}},
            "cancellation observes first completed window and returns before second without generation");
        request.prompt_tokens = std::span<const std::uint32_t>(prompts[3]).subspan(2);
        request.start_position = 2;
        const auto suffix = strix::execute_known_prompt_greedy_request(request, rw, rs);
        expect(resumed.calls == uninterrupted.calls && stops == std::vector<std::uint64_t>{2} &&
            suffix.consumed_prompt_tokens + cut.consumed_prompt_tokens == 5U &&
            suffix.generation && reference.generation &&
            suffix.generation->generated_tokens == reference.generation->generated_tokens &&
            suffix.generation->steps_executed == reference.generation->steps_executed &&
            suffix.generation->final_position == reference.generation->final_position &&
            suffix.generation->stop_reason == reference.generation->stop_reason,
            "stop/resume keeps exact combined backend calls, terminal logits and controller frontier");
    }
    {
        auto valid = prompt_request(prompts[2]);
        auto invalid_requests = std::vector<strix::KnownPromptGreedyRequest>(10, valid);
        invalid_requests[0].prompt_tokens = {};
        invalid_requests[1].context_capacity = 3;
        invalid_requests[2].vocab_size = 0;
        invalid_requests[3].context_capacity = 0;
        invalid_requests[4].eos_token_id = 8;
        invalid_requests[5].start_position = std::numeric_limits<std::uint64_t>::max() - 1U;
        invalid_requests[5].context_capacity = std::numeric_limits<std::uint64_t>::max();
        const std::vector<std::uint32_t> early{8, 1, 2, 3}, late{1, 2, 3, 8};
        invalid_requests[6].prompt_tokens = early;
        invalid_requests[7].prompt_tokens = late;
        invalid_requests[8].start_position = 33;
        invalid_requests[9].vocab_size = static_cast<std::uint64_t>(
            std::numeric_limits<std::uint32_t>::max()) + 2ULL;
        for (auto request : invalid_requests) {
            PromptScript script;
            PromptWindows windows(script);
            PromptSerial serial(script);
            std::size_t predicates = 0;
            request.stop_between_windows = [&](std::uint64_t) { ++predicates; return false; };
            bool rejected = false;
            try { static_cast<void>(strix::execute_known_prompt_greedy_request(request, windows, serial)); }
            catch (const std::invalid_argument&) { rejected = true; }
            catch (const std::overflow_error&) { rejected = true; }
            expect(rejected && script.calls.empty() && predicates == 0U,
                "complete suffix/geometry/EOS/overflow admission precedes all callbacks including late invalid token");
        }
    }
    {
        PromptScript script;
        script.throw_window = 2;
        PromptWindows windows(script);
        PromptSerial serial(script);
        std::size_t predicates = 0;
        auto request = prompt_request(prompts[3]);
        request.stop_between_windows = [&](std::uint64_t) { ++predicates; return false; };
        bool failed = false;
        try { static_cast<void>(strix::execute_known_prompt_greedy_request(request, windows, serial)); }
        catch (const std::runtime_error&) { failed = true; }
        expect(failed && predicates == 1U && script.calls == std::vector<PromptCall>{
            {'W', 1, 2, 0}, {'W', 7, 3, 2}},
            "second window exception propagates without retry, tail or continuation callbacks");
    }
}

void prepared_target_cursor_tests() {
    const std::vector<std::uint32_t> prefix{1,2,3};
    for(const std::uint64_t restored:{0ULL,1ULL,2ULL,3ULL})
    for(const std::uint64_t budget:{0ULL,1ULL,3ULL})
    for(const std::uint64_t capacity:{3ULL,16ULL})
    for(const std::uint32_t eos:{4U,7U}) {
        const strix::SerialGreedyRequest request{prefix,8,capacity,budget,eos};
        PrefixBackend ordinary,split;
        if(restored) ordinary.restored=split.restored=strix::GreedyPrefixRestore{restored,
            restored==prefix.size()?std::optional<std::uint32_t>{4U}:std::nullopt};
        const auto expected=strix::execute_serial_greedy_token_request(request,ordinary);
        strix::SerialGreedyTokenCursor cursor(request);
        while(!cursor.done()) {
            const auto calls=split.calls;
            const auto input=cursor.prepare_target(split);
            expect(split.calls==calls,"preparing a cohort input never executes its target");
            if(!input) continue; // Exact cached frontier needs no target input.
            expect(input->position==cursor.result().final_position && input->vocab_size==8U && input->ticket,
                "prepared input carries its original position/vocabulary and nonzero lease");
            bool twice=false;try{(void)cursor.prepare_target(split);}catch(const std::logic_error&){twice=true;}
            expect(twice && split.calls==calls,"second preparation cannot duplicate a leased target input");
            std::optional<std::uint32_t> selected;
            if(input->state_only) split.execute_state(input->token,input->position);
            else selected=split.execute_greedy(input->token,input->position,input->vocab_size);
            cursor.accept_target(split,*input,selected);
        }
        const auto result=cursor.take_result();
        expect(result.generated_tokens==expected.generated_tokens && result.steps_executed==expected.steps_executed &&
            result.final_position==expected.final_position && result.stop_reason==expected.stop_reason &&
            result.restored_prefix_tokens==expected.restored_prefix_tokens && split.calls==ordinary.calls &&
            split.captures==ordinary.captures && split.restores==ordinary.restores,
            "split target completion preserves cache/prefill/greedy/EOS/capacity/budget and call ordering");
    }
    for(const unsigned mutation:{0U,1U,2U,3U,4U}) {
        PrefixBackend backend;strix::SerialGreedyTokenCursor cursor({prefix,8,16,3,7});
        const auto lease=cursor.prepare_target(backend);auto forged=*lease;
        if(mutation==0U) ++forged.token;
        if(mutation==1U) ++forged.position;
        if(mutation==2U) ++forged.ticket;
        if(mutation==3U) forged.state_only=false;
        if(mutation==4U) ++forged.vocab_size;
        bool rejected=false;try{cursor.accept_target(backend,forged,std::nullopt);}catch(const std::invalid_argument&){rejected=true;}
        expect(rejected && cursor.failed() && backend.calls.empty() && !cursor.result().steps_executed,
            "forged target lease fails before cursor publication and cannot resume");
    }
    {
        PrefixBackend a,b;strix::SerialGreedyTokenCursor ca({prefix,8,16,3,7}),cb({prefix,8,16,3,7});
        const auto la=ca.prepare_target(a),lb=cb.prepare_target(b);
        expect(la->ticket==lb->ticket && la->token==lb->token,"foreign lease fixture has identical public value fields");
        bool rejected=false;try{ca.accept_target(a,*lb,std::nullopt);}catch(const std::invalid_argument&){rejected=true;}
        expect(rejected && ca.failed() && a.calls.empty(),"private cursor ownership prevents borrowing another request's equal lease");
    }
    {
        PrefixBackend original,foreign;strix::SerialGreedyTokenCursor cursor({prefix,8,16,3,7});
        const auto lease=cursor.prepare_target(original);
        bool rejected=false;try{cursor.accept_target(foreign,*lease,std::nullopt);}catch(const std::invalid_argument&){rejected=true;}
        expect(rejected && cursor.failed() && original.calls.empty() && foreign.calls.empty(),
            "target lease completion cannot switch its borrowed backend/capture owner");
    }
    {
        PrefixBackend backend;strix::SerialGreedyTokenCursor cursor({prefix,8,16,3,7});
        const auto lease=cursor.prepare_target(backend);
        cursor.cancel_prepared_target(*lease);
        const auto result=cursor.take_result();
        expect(cursor.cancelled() && !cursor.failed() && backend.calls.empty() && result.generated_tokens.empty() &&
            result.steps_executed==0U && result.final_position==0U,
            "pre-enqueue cancellation abandons exactly one lease without fake completed work");
    }
    for(const bool state_only:{false,true}) {
        const std::vector<std::uint32_t> prompt=state_only?prefix:std::vector<std::uint32_t>{1U};
        PrefixBackend backend;strix::SerialGreedyTokenCursor cursor({prompt,8,16,3,7});
        const auto lease=cursor.prepare_target(backend);std::optional<std::uint32_t> selected;
        if(lease->state_only)backend.execute_state(lease->token,lease->position);
        else selected=backend.execute_greedy(lease->token,lease->position,lease->vocab_size);
        cursor.cancel();cursor.accept_target(backend,*lease,selected);
        const auto result=cursor.take_result();
        expect(result.steps_executed==1U && result.final_position==1U && result.generated_tokens.empty() &&
            backend.position==1U && backend.captures==0U && cursor.cancelled() && !cursor.failed(),
            "cancellation after submission accounts completed state but emits/captures no pending result");
    }
    {
        PrefixBackend backend;strix::SerialGreedyTokenCursor cursor({prefix,8,16,3,7});
        const auto lease=cursor.prepare_target(backend);backend.execute_state(lease->token,lease->position);
        cursor.accept_target(backend,*lease,std::nullopt);
        bool rejected=false;try{cursor.accept_target(backend,*lease,std::nullopt);}catch(const std::invalid_argument&){rejected=true;}
        expect(rejected && cursor.failed() && cursor.result().steps_executed==1U && backend.calls.size()==1U,
            "completed target lease cannot publish or consume twice");
    }
    for(const bool state_only:{false,true}) {
        const std::vector<std::uint32_t> prompt=state_only?prefix:std::vector<std::uint32_t>{1U};
        PrefixBackend backend;strix::SerialGreedyTokenCursor cursor({prompt,8,16,3,7});const auto lease=cursor.prepare_target(backend);
        bool rejected=false;try{cursor.accept_target(backend,*lease,state_only?std::optional<std::uint32_t>{2U}:std::nullopt);}
        catch(const std::invalid_argument&){rejected=true;}
        expect(rejected && cursor.failed() && backend.calls.empty(),"target completion requires exactly the selection intent leased");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--bench-resident-decode") return benchmark_resident_decode();
    resident_decode_tests();
    multi_stop_tests();
    {
        const auto set_environment=[](const char* name,const char* value) {
#if defined(_WIN32)
            _putenv_s(name,value?value:"");
#else
            if(value) setenv(name,value,1);else unsetenv(name);
#endif
        };
        const auto saved_environment=[](const char* name)->std::optional<std::string> {
            if(const char* value=std::getenv(name)) return std::string(value);
            return std::nullopt;
        };
        const auto out=saved_environment("STRIX_BITCALC_LOGITS_OUT");
        const auto force=saved_environment("STRIX_BITCALC_FORCE_TOKENS");
        set_environment("STRIX_BITCALC_LOGITS_OUT",nullptr);
        set_environment("STRIX_BITCALC_FORCE_TOKENS",nullptr);
        strix::decode_cli::BitcalcMeasurement disabled;
        expect(!disabled.enabled() && !disabled.hook(),"no environment leaves measurement disabled");
        const char* capture="bitcalc-measurement-test.bin";
        const char* tokens="bitcalc-measurement-test.tokens";
        {std::ofstream file(tokens,std::ios::binary);file<<"2, 0\n";}
        set_environment("STRIX_BITCALC_LOGITS_OUT",capture);
        set_environment("STRIX_BITCALC_FORCE_TOKENS",tokens);
        {
            strix::decode_cli::BitcalcMeasurement measured;
            measured.prepare(4,16,3);
            expect(measured.force_tokens_sha256()==strix::model_content_identity_hex(strix::sha256_bytes(
                std::as_bytes(std::span<const char>("2, 0\n",5U)))),"forcing receipt hashes the exact input bytes");
            const auto hook=measured.hook();
            const std::array<float,4> values{0.0F,5.0F,5.0F,-0.0F};
            expect(hook(0,15,1,values)==2 && hook(1,16,1,values)==0 && hook(2,17,1,values)==1 &&
                measured.forced_steps()==2,"forcing uses only supplied steps and retains unforced argmax");
            measured.finish();
            std::ifstream file(capture,std::ios::binary);
            std::array<std::uint32_t,6> header{};
            file.read(reinterpret_cast<char*>(header.data()),sizeof(header));
            std::array<float,4> copied{};
            file.read(reinterpret_cast<char*>(copied.data()),sizeof(copied));
            expect(header==std::array<std::uint32_t,6>{0x42434C47U,0,15,1,2,4} &&
                std::bit_cast<std::array<std::uint32_t,4>>(copied)==std::bit_cast<std::array<std::uint32_t,4>>(values) &&
                std::filesystem::file_size(capture)==3U*(24U+16U),
                "finalized binary records preserve exact logits bits and metadata");
        }
        {std::ofstream file(tokens);file<<"4294967296";}
        bool rejected=false;
        try {strix::decode_cli::BitcalcMeasurement bad;bad.prepare(4,16,3);} catch(const std::invalid_argument&) {rejected=true;}
        expect(rejected,"forcing rejects overflowing token IDs");
        {std::ofstream file(tokens);file<<"4";}
        rejected=false;
        try {strix::decode_cli::BitcalcMeasurement bad;bad.prepare(4,16,3);}
        catch(const std::invalid_argument&) {rejected=true;}
        expect(rejected,"forcing validates tokens against vocabulary before execution");
        std::filesystem::remove(capture);std::filesystem::remove(tokens);
        set_environment("STRIX_BITCALC_LOGITS_OUT",out?out->c_str():nullptr);
        set_environment("STRIX_BITCALC_FORCE_TOKENS",force?force->c_str():nullptr);
    }
    {
        ScriptedBackend backend;
        backend.outputs = {{1.0F, 4.0F, 4.0F, 0.0F}, {0.0F, 0.0F, 9.0F, 0.0F}};
        const std::array<std::uint32_t, 1> prefix{0};
        strix::SerialGreedyRequest request{prefix, 4, 8, 3, 3};
        unsigned selections = 0;
        request.emission_hook = [&](std::uint64_t step, std::uint64_t position,
                                    std::uint32_t argmax, std::span<const float> values) {
            expect(step == selections && position == step, "emission observes each actual logits row");
            expect(argmax == (step ? 2U : 1U) && std::equal(values.begin(), values.end(), backend.outputs[step].begin()),
                "emission retains engine firstmax ties and exact selection logits");
            ++selections;
            return step ? 3U : 0U;
        };
        const auto result = strix::execute_serial_greedy_request(request, backend);
        expect(result.generated_tokens == std::vector<std::uint32_t>({0, 3}) && selections == 2 &&
            backend.calls == std::vector<std::pair<std::uint32_t, std::uint64_t>>({{0, 0}, {0, 1}}) &&
            result.stop_reason == strix::SerialRequestStopReason::eos,
            "emitted tokens drive decode inputs, receipt and inclusive EOS instead of argmax");
    }
    prefix_cursor_tests();
    prepared_target_cursor_tests();
    {
        const std::vector<std::uint32_t> prefix{
            1, 2,
        };
        ScriptedBackend backend;
        backend.outputs = {
            logits(8, 5),
            logits(8, 6),
            logits(8, 7),
        };

        strix::SerialGreedyRequest request;
        request.prefix_tokens =
            prefix;
        request.vocab_size = 8;
        request.context_capacity = 8;
        request.max_new_tokens = 2;
        request.eos_token_id = 7;

        const auto result =
            strix::execute_serial_greedy_request(
                request,
                backend);

        expect(
            result.generated_tokens ==
                std::vector<std::uint32_t>({6, 7}),
            "greedy request samples from last prefix logits then generated logits");
        expect(
            backend.calls ==
                std::vector<std::pair<std::uint32_t, std::uint64_t>>({
                    {1, 0},
                    {2, 1},
                    {6, 2},
                }),
            "greedy request prefills prefix then advances generated token position");
        expect(
            result.steps_executed == 3 &&
                result.final_position == 3 &&
                result.stop_reason ==
                    strix::SerialRequestStopReason::eos,
            "EOS stops without executing EOS as a new input token");
    }

    {
        const std::vector<std::uint32_t> prefix{3};
        ScriptedBackend backend;
        auto tie = logits(6, 4);
        tie[2] = tie[4];
        backend.outputs = {tie};

        strix::SerialGreedyRequest request;
        request.prefix_tokens = prefix;
        request.vocab_size = 6;
        request.context_capacity = 4;
        request.max_new_tokens = 1;
        request.eos_token_id = 5;

        const auto result =
            strix::execute_serial_greedy_request(
                request,
                backend);
        expect(
            result.generated_tokens ==
                std::vector<std::uint32_t>({2}),
            "greedy ties resolve to the lower token index");
        expect(
            result.stop_reason ==
                strix::SerialRequestStopReason::
                    max_new_tokens,
            "token budget stops after requested generation count");
    }

    {
        const std::vector<std::uint32_t> prefix{
            1, 2,
        };
        ScriptedBackend backend;
        backend.outputs = {
            logits(5, 3),
            logits(5, 3),
        };

        strix::SerialGreedyRequest request;
        request.prefix_tokens = prefix;
        request.vocab_size = 5;
        request.context_capacity = 2;
        request.max_new_tokens = 3;
        request.eos_token_id = 4;

        const auto result =
            strix::execute_serial_greedy_request(
                request,
                backend);
        expect(
            result.generated_tokens ==
                std::vector<std::uint32_t>({3}) &&
                result.stop_reason ==
                    strix::SerialRequestStopReason::
                        context_capacity &&
                result.steps_executed == 2,
            "full context can expose one next token but cannot execute another step");
    }

    {
        const std::vector<std::uint32_t> prefix{1};
        ScriptedBackend backend;
        auto invalid =
            logits(4, 2);
        invalid[3] =
            std::numeric_limits<float>::quiet_NaN();
        backend.outputs = {invalid};

        strix::SerialGreedyRequest request;
        request.prefix_tokens = prefix;
        request.vocab_size = 4;
        request.context_capacity = 4;
        request.max_new_tokens = 1;
        request.eos_token_id = 3;

        bool rejected = false;
        try {
            static_cast<void>(
                strix::execute_serial_greedy_request(
                    request,
                    backend));
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        expect(
            rejected,
            "greedy request rejects non-finite logits before sampling");
    }

    {
        ScriptedBackend backend;
        backend.outputs = {
            logits(7, 6),
        };

        const auto initial =
            logits(7, 4);
        strix::SerialGreedyContinuationRequest continuation;
        continuation.initial_logits =
            initial;
        continuation.start_position = 3;
        continuation.vocab_size = 7;
        continuation.context_capacity = 8;
        continuation.max_new_tokens = 2;
        continuation.eos_token_id = 6;

        std::vector<std::uint64_t> captured_positions;
        std::vector<std::vector<float>> captured_logits;
        continuation.emission_hook = [&](std::uint64_t step, std::uint64_t position,
            std::uint32_t argmax, std::span<const float> row) {
            expect(step == captured_positions.size(), "continuation capture emission order");
            captured_positions.push_back(position);
            captured_logits.emplace_back(row.begin(), row.end());
            return argmax;
        };

        const auto result =
            strix::execute_serial_greedy_continuation(
                continuation,
                backend);
        expect(
            result.generated_tokens ==
                std::vector<std::uint32_t>({4, 6}),
            "continuation samples directly from cached prefix logits");
        expect(captured_positions == std::vector<std::uint64_t>({2U, 3U}) &&
            captured_logits == std::vector<std::vector<float>>({initial, backend.outputs.front()}),
            "continuation hook captures terminal and decode rows at consumed-input positions");
        expect(
            backend.calls ==
                std::vector<std::pair<std::uint32_t, std::uint64_t>>({
                    {4, 3},
                }),
            "continuation skips prefix prefill and starts at restored position");
        expect(
            result.steps_executed == 1 &&
                result.final_position == 4 &&
                result.stop_reason ==
                    strix::SerialRequestStopReason::eos,
            "continuation tracks only post-prefix execution steps");
    }

    known_prompt_tests();
    chunk_cursor_tests();
    continuation_scalar_seam_tests();

    if (failures == 0) {
        std::cout
            << "serial request tests passed\n";
    }
    return failures == 0 ? 0 : 1;
}
