#include "serve/resident_async_decode.hpp"
#include "serve/speculative_target_preview.hpp"
#include "strix/exec/width_graphs.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <thread>

namespace {
namespace gpu = strix::device::native;
using strix::serve::ResidentAsyncDecode;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Picks {
    const unsigned* ids;
    __device__ unsigned operator()(unsigned row) const { return ids[row]; }
};

struct Forward {
    const strix::session::StepDescriptor* step;
    unsigned* picks;
    float* history;
    unsigned* status;

    __device__ void operator()(std::size_t) const {
        *picks = step->token + 1U;
        *history = static_cast<float>(step->position);
        *status = 0U;
    }
};

struct Stall {
    std::atomic<bool> release{false};
};

#if defined(__HIPCC__)
void wait_host(void* data) {
#else
void CUDART_CB wait_host(void* data) {
#endif
    auto& gate = static_cast<Stall*>(data)->release;
    while (!gate.load(std::memory_order_acquire)) std::this_thread::yield();
}

void test_forward_pipeline() {
    using namespace strix;
    gpu::StreamOwner producer;
    gpu::Buffer<unsigned> picks{1U}, flags{1U};
    gpu::Buffer<float> history{1U};
    gpu::StepGraph graph;
    ResidentAsyncDecode reply;
    const std::array<ResidentAsyncDecode::Row, 1> rows{{{3U, 2U, history.span()}}};
    require(reply.reserve(rows, 1U), "reserve decode pipeline");

    const auto launch = [&] {
        gpu::check(core::pointwise::elements(1U, Forward{graph.capture_descriptor(), picks.data(),
            history.data(), flags.data()}, producer.get()), "launch fixture target");
    };
    require(graph.try_launch(producer.get(), true, 1U, true, true, {1U, 9U}, launch), "capture fixture target");
    const auto replay = [&] {
        gpu::check(core::pointwise::elements(1U,
            serve::AdvanceDecodeRows<Picks>{{picks.data()}, nullptr, nullptr, graph.replay_descriptor(), 32U},
            producer.get()), "advance fixture descriptor");
        graph.replay_device_descriptor(producer.get(), 1U);
    };

    // Hold the successor on the compute stream until the first reply reads.
    // The watchdog bounds a failure even if a copy accidentally joins compute.
    Stall gate;
    std::atomic<bool> expired{false};
    std::jthread watchdog([&](std::stop_token stop) {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!stop.stop_requested() && std::chrono::steady_clock::now() < limit)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (!stop.stop_requested()) {
            expired.store(true);
            gate.release.store(true, std::memory_order_release);
        }
    });
    const auto validate = [](std::span<const unsigned> status, unsigned auxiliary) {
        require(status.size() == 1U && status.front() == 0U && auxiliary == 0U, "invalid target status");
    };
    try {
        reply.submit(producer.get(), Picks{picks.data()}, flags.span(), nullptr, [&] {
#if defined(__HIPCC__)
            gpu::check(hipLaunchHostFunc(producer.get(), wait_host, &gate), "defer fixture successor");
#else
            gpu::check(cudaLaunchHostFunc(producer.get(), wait_host, &gate), "defer fixture successor");
#endif
            replay();
        }, validate);
    } catch (...) {
        gate.release.store(true, std::memory_order_release);
        throw;
    }
    require(!expired.load(), "first reply waited for successor");
    gate.release.store(true, std::memory_order_release);
    watchdog.request_stop();

    const unsigned slot = 3U, seed = 10U, wrong = 0U;
    require(reply.pending() && reply.matches(std::span<const unsigned>(&slot, 1U),
        std::span<const unsigned>(&seed, 1U)), "successor lease");
    require(!reply.matches(std::span<const unsigned>(&slot, 1U), std::span<const unsigned>(&wrong, 1U)),
            "changed successor rejected");
    reply.advance(producer.get(), Picks{picks.data()}, flags.span(), nullptr, replay, validate);
    require(reply.current_tokens().front() == 11U && reply.rows().front().position == 3U,
            "consuming the queued successor advances one position");
    reply.discard(producer.get());
    float restored{};
    gpu::copy(&restored, history.data(), sizeof(restored), gpu::device_to_host, producer.get());
    gpu::synchronize(producer.get());
    require(restored == 2.0F, "discard restores the last published recurrent state");
}

struct CopyWord {
    const unsigned* input;
    unsigned* output;
    __device__ void operator()(std::size_t) const { *output = *input; }
};

void test_recorded_reply_dependency() {
    using namespace strix;
    gpu::StreamOwner producer;
    gpu::Buffer<unsigned> input{1U}, result{1U};
    serve::SpeculativeRoundHostBuffer<unsigned> host{1U};
    serve::SpeculativeReplyFence ready;
    serve::SpeculativeReplyCopy copy;
    gpu::StepGraph graph;
    ready.reserve();
    for (const unsigned word : {271U, 314U}) {
        host.host().front() = 0U;
        gpu::copy(input.data(), &word, sizeof(word), gpu::host_to_device, producer.get());
        const auto forward = [&] {
            gpu::check(core::pointwise::elements(1U, CopyWord{input.data(), result.data()}, producer.get()),
                       "write fixture speculative reply");
            ready.record(producer.get(), graph.capturing());
        };
        require(graph.try_launch_resident(producer.get(), 1U, forward), "capture fixture reply event");
        copy.submit(ready, [&](auto transfer) {
            gpu::copy(host.host().data(), result.data(), sizeof(word), gpu::device_to_host, transfer);
        });
        copy.wait();
        require(host.host().front() == word, "copy stream observed the current graph event");
    }
}

#if defined(__HIPCC__)
using NativePick = strix::HipGreedyRowsReply;
#else
using NativePick = unsigned;
#endif

struct FixtureBucketForward {
    const strix::exec::CohortTableRow* table;
    NativePick* picks;

    __device__ void operator()(std::size_t row) const {
        const auto& input = table[row];
        const auto id = (input.flags & strix::exec::step_valid) != 0U ? input.token + input.slot : 0U;
#if defined(__HIPCC__)
        picks[row] = {id, 0U};
#else
        picks[row] = id;
#endif
    }
};

void test_padded_descriptor() {
    using namespace strix;
    gpu::StreamOwner stream;
    gpu::Buffer<exec::CohortTableRow> descriptor{4U};
    gpu::Buffer<unsigned> picks{2U};
    std::array<exec::CohortTableRow, 4> lanes{};
    const std::array active{exec::CohortLane{3U, 15U, 11U}, exec::CohortLane{1U, 9U, 7U}};
    const auto input = exec::fill_cohort_decode_table(lanes, active, 4U, 32U);
    const std::array<unsigned, 2> selected{13U, 8U};
    gpu::copy(descriptor.data(), lanes.data(), sizeof(lanes), gpu::host_to_device, stream.get());
    gpu::copy(picks.data(), selected.data(), sizeof(selected), gpu::host_to_device, stream.get());
    gpu::check(core::pointwise::elements(input.header.width,
        serve::AdvanceDecodeRows<Picks>{{picks.data()}, nullptr, descriptor.data(), nullptr, 32U, input.header.active_rows},
        stream.get()), "advance active rows in the padded descriptor");
    std::array<exec::CohortTableRow, 4> next{};
    gpu::copy(next.data(), descriptor.data(), sizeof(next), gpu::device_to_host, stream.get());
    gpu::synchronize(stream.get());
    require(next[0].token == 13U && next[0].position == 16U && next[0].slot == 3U &&
            next[1].token == 8U && next[1].position == 10U && next[1].slot == 1U,
            "a padded replay advances both active slots from device picks");
    require(next[2].flags == 0U && next[2].token == 0U && next[2].position == next[0].position &&
            next[3].flags == 0U && next[3].token == 0U && next[3].position == next[0].position,
            "table padding stays inactive and tracks the first slot's position");

    gpu::Buffer<exec::StepBlock> block{1U};
    auto step = exec::make_cohort_step(active, input.header.width, 4U, 32U);
    gpu::copy(block.data(), &step, sizeof(step), gpu::host_to_device, stream.get());
    gpu::check(core::pointwise::elements(input.header.width,
        serve::AdvanceDecodeRows<Picks>{{picks.data()}, block.data(), nullptr, nullptr, 32U, input.header.active_rows},
        stream.get()), "advance the padded step block");
    gpu::copy(&step, block.data(), sizeof(step), gpu::device_to_host, stream.get());
    gpu::synchronize(stream.get());
    require(step.row[2].flags == 0U && step.row[2].token == step.row[0].token && step.row[2].position == step.row[0].position,
            "step block padding stays inactive and repeats the updated first row");
}

struct SplitForward {
    const strix::exec::StepBlock* block;
    unsigned* picks;
    unsigned* flags;
    float* histories;
    unsigned increment;

    __device__ void operator()(std::size_t row) const {
        const auto& input = block->row[row];
        if ((input.flags & strix::exec::step_valid) == 0U) return;
        picks[row] = input.token + increment;
        histories[input.slot] = static_cast<float>(input.position);
        if (row == 0U) {
            flags[0] = increment;
            flags[1] = input.slot + 17U;
        }
    }
};

void test_split_decode() {
    using namespace strix;
    gpu::StreamOwner stream;
    gpu::Buffer<unsigned> picks{2U}, flags{2U};
    gpu::Buffer<float> histories{4U};
    gpu::Buffer<exec::StepBlock> saved{2U};
    exec::KeyedWidthStepGraphs<exec::CohortProgramKey, 2U> graphs;
    graphs.use_external_upload();
    auto* const block = graphs.block();
    ResidentAsyncDecode reply;
    const std::array<exec::CohortLane, 4U> lanes{{{2U, 5U, 10U}, {1U, 7U, 20U}, {0U, 9U, 30U}, {3U, 11U, 40U}}};
    std::array<ResidentAsyncDecode::Row, 4U> rows{};
    for (std::size_t lane = 0; lane < lanes.size(); ++lane)
        rows[lane] = {lanes[lane].slot, lanes[lane].position + 1U, histories.span().subspan(lanes[lane].slot, 1U)};
    require(reply.reserve(rows, 2U, 2U), "reserve split decode replies");
    constexpr unsigned width = 4U, live = 2U;
    const std::array keys{exec::CohortProgramKey{.width = width, .layout = 1U},
                          exec::CohortProgramKey{.width = width, .layout = 3U}};
    const auto record = [&](unsigned pass) {
        reply.record_pass(stream.get(), pass, pass * live, live, Picks{picks.data()}, flags.span().first(1U),
                          pass == 0U ? nullptr : flags.data() + 1U);
    };
    for (unsigned pass = 0; pass < keys.size(); ++pass) {
        const auto input = exec::make_cohort_step(std::span(lanes).subspan(pass * live, live), width, 4U, 32U);
        require(graphs.try_launch(stream.get(), true, true, input, [&] {
            gpu::check(core::pointwise::elements(width, SplitForward{block, picks.data(), flags.data(), histories.data(),
                static_cast<unsigned>(keys[pass].layout)}, stream.get()), "launch split fixture pass");
        }, keys[pass]), "capture split fixture pass");
        gpu::copy(saved.data() + pass, block, exec::step_block_bytes(width), gpu::device_to_device, stream.get());
        record(pass);
        if (pass + 1U < keys.size()) gpu::synchronize(stream.get());
    }
    const auto submit = [&] {
        for (unsigned pass = 0; pass < keys.size(); ++pass) {
            gpu::check(core::pointwise::elements(width, serve::AdvanceSavedDecodeRows<ResidentAsyncDecode::PackedPicks>{
                reply.pass_picks(pass * live), block, saved.data() + pass, 64U, live},
                stream.get()), "prepare split fixture pass");
            graphs.replay_device_descriptor(stream.get(), live, width, keys[pass]);
            record(pass);
        }
    };
    unsigned checks = 0U;
    const auto validate = [&](std::span<const unsigned> status, unsigned auxiliary) {
        const auto pass = checks++ % 2U;
        require(status.size() == 1U && status.front() == keys[pass].layout && auxiliary == (pass == 0U ? 0U : 17U),
                "status is from the correct split graph");
    };
    reply.submit(stream.get(), Picks{picks.data()}, {}, nullptr, submit, validate);
    require(std::ranges::equal(reply.current_tokens(), std::array{11U, 21U, 33U, 43U}),
            "first split reply keeps logical lane order");
    reply.advance(stream.get(), Picks{picks.data()}, {}, nullptr, submit, validate);
    require(std::ranges::equal(reply.current_tokens(), std::array{12U, 22U, 36U, 46U}) && checks == 4U,
            "split successor uses the correct descriptor, graph key and pick slice for each pass");
    bool rejected = false;
    std::array<unsigned, 4U> output{};
    try {
        reply.receive(output, [&](std::span<const unsigned> status, unsigned auxiliary) {
            validate(status, auxiliary);
            if (checks == 6U) throw std::runtime_error("injected second-pass failure");
        });
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected && reply.pending() && std::ranges::all_of(output, [](unsigned id) { return id == 0U; }),
            "failed split reply publishes no picks");
    reply.discard(stream.get());
    std::array<float, 4U> restored{};
    gpu::copy(restored.data(), histories.data(), sizeof(restored), gpu::device_to_host, stream.get());
    gpu::synchronize(stream.get());
    require(restored == std::array{10.0F, 8.0F, 6.0F, 12.0F}, "discard restores every pass's last published history");
    graphs.invalidate();
    require(graphs.device_replay_nodes(width, keys.front()) == 0U, "a missing split graph cannot be replayed");
}

void test_bucket_churn() {
    using namespace strix;
    gpu::StreamOwner stream;
    gpu::Buffer<NativePick> picks{4U};
    serve::SpeculativeRoundGraph graph(stream.get(), 4U);
    require(graph.native_reply(), "reserve fixture round reply");
    std::array<exec::CohortTableRow, 4> table{};
    const serve::SpeculativeForwardBinding binding{0U, 1U, 0U, 2U};
    std::size_t continuations = 0U;
    for (const unsigned rows : {4U, 2U, 4U, 3U, 2U, 4U}) {
        const auto slot = static_cast<unsigned>(continuations);
        for (unsigned row = 0U; row < table.size(); ++row) {
            table[row] = {row + rows, 0U, slot, row < rows ? exec::step_valid : 0U, 0U, 0U, 0U};
        }
        auto route = binding;
        if (continuations == 3U) ++route.kind;
        const auto work = [&](const auto* input) {
            gpu::check(core::pointwise::elements(table.size(), FixtureBucketForward{input, picks.data()}, stream.get()),
                       "replay fixture round table");
        };
        const exec::CohortProgramKey finish{.width = 4U, .layout = continuations == 5U ? 0U : continuations};
        const auto submitted = graph.submit_bucket(table, route, rows, finish, [](auto*) {}, work,
            [&](const auto*, bool capturing) { graph.enqueue_reply({}, capturing, {picks.data()}, rows); },
            [](bool) {});
        ++continuations;
        require(submitted.launched && submitted.captured == (continuations == 1U) &&
                submitted.continuation_captured == (continuations == 1U) &&
                submitted.eager_target == (route != binding), "capture once per bucket under membership churn");
        require(graph.wait_reply() == 0U, "fixture round status");
        for (unsigned row = 0U; row < rows; ++row)
            require(graph.pick(row) == row + rows + slot, "replay reads the current slot and token table");
    }
    require(continuations == 6U, "one continuation submission per round");
}

void test_draft_packing() {
    using namespace strix;
    gpu::StreamOwner stream;
    gpu::Buffer<spec::RoundDraftNext> frontier{2U};
    gpu::Buffer<spec::resident_block_detail::Pick> picks{4U};
    gpu::Buffer<serve::PreparedRoundTokens> output{2U};
    std::array<spec::RoundDraftNext, 2> seeds{};
    seeds[0].frontier = {76U, 9U, 11U, 2U, true};
    seeds[1].frontier = {79U, 12U, 21U, 2U, false};
    std::array<spec::resident_block_detail::Pick, 4> proposals{};
    proposals[0].token = 14U;
    proposals[1].token = 16U;
    proposals[1].failure = 1U;
    gpu::copy(frontier.data(), seeds.data(), sizeof(seeds), gpu::host_to_device, stream.get());
    gpu::copy(picks.data(), proposals.data(), sizeof(proposals), gpu::host_to_device, stream.get());
    const serve::ResidentRoundInputs input{nullptr, frontier.data(), picks.data(), 2U, 32U, 2U};
    gpu::check(core::pointwise::elements(2U, serve::PackRoundTokens{input, output.data()}, stream.get()),
               "pack fixture draft window");
    std::array<serve::PreparedRoundTokens, 2> prepared{};
    gpu::copy(prepared.data(), output.data(), sizeof(prepared), gpu::device_to_host, stream.get());
    gpu::synchronize(stream.get());
    require(prepared[0].frontier == seeds[0].frontier && prepared[0].usable == 2U &&
            prepared[0].ids[0] == 11U && prepared[0].ids[1] == 14U, "accepted pick and valid draft prefix");
    require(prepared[1].usable == 0U, "terminal draft frontier stays inactive");

    // A stopped lane can only write beyond its entire outgoing window.
    gpu::Buffer<exec::CohortTableRow> current{8U}, successor{8U};
    gpu::Buffer<core::GreedyPrefixPass> batch{1U};
    gpu::Buffer<unsigned> kept{2U}, usable{2U}, current_picks{6U};
    std::array<exec::CohortTableRow, 8> initial{};
    for (unsigned row = 0U; row < 3U; ++row) {
        initial[row].position = 8U + row;
        initial[row + 3U].position = 10U + row;
        initial[row + 3U].slot = 1U;
    }
    initial[6].position = initial[7].position = initial[0].position;
    core::GreedyPrefixPass geometry{};
    geometry.rows[1] = 3U;
    geometry.rows[2] = 6U;
    const std::array<unsigned, 2> accepted{1U, 2U};
    const std::array<unsigned, 6> selected{11U, 0U, 0U, 0U, 21U, 0U};
    gpu::copy(current.data(), initial.data(), sizeof(initial), gpu::host_to_device, stream.get());
    gpu::copy(batch.data(), &geometry, sizeof(geometry), gpu::host_to_device, stream.get());
    gpu::copy(kept.data(), accepted.data(), sizeof(accepted), gpu::host_to_device, stream.get());
    gpu::copy(current_picks.data(), selected.data(), sizeof(selected), gpu::host_to_device, stream.get());
    gpu::check(core::pointwise::elements(4U, serve::PrepareSpeculativeTarget<Picks>{
        current.data(), successor.data(), batch.data(), kept.data(), output.data(), {current_picks.data()}, usable.data(),
        2U, 6U},
        stream.get()), "assemble speculative target fixture");
    std::array<unsigned, 2> count{};
    gpu::copy(initial.data(), successor.data(), sizeof(initial), gpu::device_to_host, stream.get());
    gpu::copy(count.data(), usable.data(), sizeof(count), gpu::device_to_host, stream.get());
    gpu::synchronize(stream.get());
    require(count[0] == 2U && initial[0].position == 9U && initial[0].token == 11U &&
            initial[1].position == 10U && initial[1].token == 14U, "ready target starts at the accepted prefix");
    require(count[1] == 0U && initial[3].position == 13U && initial[3].slot == 1U,
            "discardable target cannot overwrite a committed row");
    require(initial[6].flags == 0U && initial[7].flags == 0U && initial[6].position == initial[0].position &&
            initial[7].position == initial[0].position, "speculative padding follows the first window without becoming live");
}
}  // namespace

int main() {
    try {
        test_forward_pipeline();
        test_recorded_reply_dependency();
        test_draft_packing();
        test_padded_descriptor();
        test_split_decode();
        test_bucket_churn();
        std::cout << "resident async decode: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "resident async decode: " << error.what() << '\n';
        return 1;
    }
}
