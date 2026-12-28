#include <hip/hip_runtime.h>

#include "strix/hip_check.hpp"
#include "strix/hip_generation_output.hpp"
#include "strix/spec/mtp/hip_mtp_device_accept.hpp"
#include "strix/spec/mtp/mtp_frontier_ring.hpp"
#include "../src/spec/mtp/hip/hip_mtp_window_graph.hpp"

#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace {
using strix::hip_check;

struct Streams {
    hipStream_t producer = nullptr, consumer = nullptr;
    ~Streams() {
        if (consumer) (void)hipStreamDestroy(consumer);
        if (producer) (void)hipStreamDestroy(producer);
    }
};
struct MappedRows {
    std::array<strix::HipGreedyRowsReply, 4> replies;
    strix::GdnRowSpanControl gdn;
};
struct Readback {
    std::uint64_t position;
    std::uint32_t token;
    bool valid;
};

__global__ void read_continuation(strix::spec::MtpContinuationRead next, std::uint64_t position, Readback* result) {
    if (strix::spec::mtp_continuation_matches(next, position))
        *result = {next.packet->predictor_position, next.packet->plan.next_input, true};
    else
        *result = {};
}

__global__ void test_resolve_frontier_ring_kernel(strix::spec::MtpFrontierRing* ring) {
    if (blockIdx.x != 0U || threadIdx.x != 0U) return;
    const std::uint64_t seq = ring->device_cursor;
    ring->device_cursor = seq + 1U;
    const auto idx = strix::spec::mtp_frontier_ring_slot_index(seq);
    const auto depth = __hip_atomic_load(
        &ring->slots[idx].depth, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    strix::spec::MtpFrontierRingSlot slot = ring->slots[idx];
    slot.depth = depth;
    strix::spec::resolve_mtp_frontier_slot(slot, ring->active);
}

__global__ void read_resolved_frontier_kernel(const strix::spec::MtpResolvedFrontier* active, Readback* result) {
    if (blockIdx.x != 0U || threadIdx.x != 0U) return;
    *result = {active->positions[2], active->token0, active->matched != 0U};
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
} // namespace

int main() {
    try {
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return 77;
        Streams streams;
        hip_check(hipStreamCreateWithFlags(&streams.producer,hipStreamNonBlocking),"continuation producer stream");
        hip_check(hipStreamCreateWithFlags(&streams.consumer,hipStreamNonBlocking),"continuation consumer stream");
        void* observed = nullptr;
        hip_check(hipMalloc(&observed,sizeof(Readback)),"continuation device readback");
        const auto free_device = [](void* p) { (void)hipFree(p); };
        const std::unique_ptr<void,decltype(free_device)> device_readback(observed,free_device);
        struct HostFree { void operator()(MappedRows* p) const noexcept { (void)hipHostFree(p); } };
        std::array<std::unique_ptr<MappedRows,HostFree>,2> rows;
        std::array<const MappedRows*,2> mapped{};
        for (std::size_t slot = 0; slot < rows.size(); ++slot) {
            void* allocation = nullptr;
            hip_check(hipHostMalloc(&allocation,sizeof(MappedRows),hipHostMallocMapped | hipHostMallocCoherent),
                "continuation mapped verification rows");
            rows[slot].reset(static_cast<MappedRows*>(allocation));
            void* device_rows = nullptr;
            hip_check(hipHostGetDevicePointer(&device_rows,allocation,0),"continuation device verification rows");
            mapped[slot] = static_cast<const MappedRows*>(device_rows);
        }

        const std::array<std::uint32_t,3> drafts{4U,5U,6U};
        void* resident = nullptr;
        hip_check(hipMalloc(&resident,sizeof(drafts)),"continuation resident draft words");
        const std::unique_ptr<void,decltype(free_device)> device_drafts(resident,free_device);
        hip_check(hipMemcpy(resident,drafts.data(),sizeof(drafts),hipMemcpyHostToDevice),"upload continuation draft words");
        constexpr std::uint64_t start = (1ULL<<32U)+17U;
        std::array slots{std::make_shared<strix::HipMtpDeviceAccept>(),std::make_shared<strix::HipMtpDeviceAccept>()};
        const auto enqueue = [&](std::size_t slot, std::uint64_t epoch, std::uint64_t position,
                                 std::array<strix::HipGreedyRowsReply,4> replies, std::uint32_t bank,
                                 std::span<const std::uint32_t> stops = {}) {
            *rows[slot] = {replies,{2U,bank}};
            if (slot == 1U) {
                slots[slot]->enqueue_resident(rows[slot]->replies.data(),&mapped[slot]->gdn,streams.producer,
                    position,3U,static_cast<const std::uint32_t*>(resident),static_cast<std::uint32_t>(drafts.size()),
                    4U,5U,stops,epoch);
            } else {
                slots[slot]->enqueue(rows[slot]->replies.data(),&mapped[slot]->gdn,streams.producer,
                    position,3U,drafts,4U,5U,stops,epoch);
            }
        };
        enqueue(0U,UINT64_MAX,start,{{{4U,0U},{9U,0U},{6U,0U},{1U,0U}}},0U);
        enqueue(1U,1U,start+2U,{{{4U,0U},{5U,0U},{6U,0U},{2U,0U}}},1U);
        auto a=slots[0]->continuation({{start+2U,9U,1U,{2U,1U},false},UINT64_MAX,start+1U},2U,true);
        const auto read = [&](const strix::HipMtpDeviceSeed& seed) {
            require(static_cast<bool>(seed.packet),"continuation packet was not authorized");
            seed.feedback->wait_for_packet(streams.consumer);
            hipLaunchKernelGGL(read_continuation,dim3(1),dim3(1),0,streams.consumer,seed.continuation(),
                seed.position-1U,static_cast<Readback*>(observed));
            hip_check(hipGetLastError(),"consume continuation");
            hip_check(hipStreamSynchronize(streams.consumer),"complete continuation consumer");
            Readback host{};
            hip_check(hipMemcpy(&host,observed,sizeof(host),hipMemcpyDeviceToHost),"read continuation consumer");
            require(host.valid && host.position==seed.position-1U && host.token==seed.token,"wrong continuation input");
        };
        // The producer event is sufficient to launch a consumer before either D2H is collected.
        read(a);
        a.collect_feedback();
        a={};
        require(slots[0]->ready_for_reuse(),"first slot did not retire");

        // Reuse the retired slot while the other epoch is still awaiting collection.
        const std::uint32_t stop=2U;
        enqueue(0U,2U,start+6U,{{{2U,0U},{5U,0U},{6U,0U},{7U,0U}}},0U,{&stop,1U});
        const auto b=slots[1]->continuation({{start+6U,2U,3U,{4U,0U},false},1U,start+5U},4U,true);
        read(b);
        b.collect_feedback();
        const auto terminal=slots[0]->continuation({{start+7U,2U,0U,{1U,1U},true},2U,start+6U},0U,true);
        require(!terminal.packet,"cancelled terminal epoch was published");
        terminal.collect_feedback();

        // Exercise MtpFrontierRing graph replay across alternating continuation slots and ring wrap-around (> 4 rounds).
        void* raw_ring = nullptr;
        hip_check(hipHostMalloc(&raw_ring, sizeof(strix::spec::MtpFrontierRing),
            hipHostMallocMapped | hipHostMallocCoherent), "frontier ring allocation");
        struct RingHostFree { void operator()(strix::spec::MtpFrontierRing* p) const noexcept { (void)hipHostFree(p); } };
        const std::unique_ptr<strix::spec::MtpFrontierRing, RingHostFree> ring_host(
            static_cast<strix::spec::MtpFrontierRing*>(raw_ring));
        *ring_host = {};
        void* raw_ring_dev = nullptr;
        hip_check(hipHostGetDevicePointer(&raw_ring_dev, raw_ring, 0), "frontier ring device view");
        auto* ring_dev = static_cast<strix::spec::MtpFrontierRing*>(raw_ring_dev);

        strix::HipMtpWindowGraph ring_graph;
        const strix::spec::MtpWindowGraphKey ring_key{3U, 128U, start + 1024U, 1U, 2U, 1U,
            {reinterpret_cast<std::uintptr_t>(&ring_dev->active.token0), 0U, 0U, 0U, 0U},
            strix::spec::MtpWindowFrontierSource::continuation_packet,
            reinterpret_cast<std::uintptr_t>(ring_dev), 1U};
        std::uint64_t ring_cursor = 0U;
        for (std::uint64_t round = 0; round < 6U; ++round) {
            const std::size_t slot_id = static_cast<std::size_t>(round % 2U);
            const std::uint64_t pos = start + 16U + round * 4U;
            const std::uint64_t ep = 10U + round;
            const std::uint32_t expected_tok = static_cast<std::uint32_t>(100U + round);
            strix::HipMtpDeviceSeed seed;
            if (round > 0U) {
                enqueue(slot_id, ep, pos, {{{expected_tok, 0U}, {5U, 0U}, {6U, 0U}, {7U, 0U}}},
                    static_cast<std::uint32_t>(round % 2U));
                seed = slots[slot_id]->continuation(
                    {{pos + 1U, expected_tok, 0U, {1U, static_cast<std::uint32_t>((round % 2U) ^ 1U)}, false},
                     ep, pos},
                    1U, true);
                require(static_cast<bool>(seed.packet), "frontier ring continuation packet missing");
                seed.feedback->wait_for_packet(streams.consumer);
            }
            const strix::spec::MtpWindowFrontier frontier{pos, expected_tok, seed.expected.epoch};
            const auto action = ring_graph.action(ring_key, frontier);
            require(action == (round == 0U ? strix::spec::MtpWindowGraphAction::capture
                                           : strix::spec::MtpWindowGraphAction::replay),
                "frontier ring did not capture once and replay across alternating continuation slots");
            if (action == strix::spec::MtpWindowGraphAction::capture) {
                require(ring_graph.record(ring_key, frontier, streams.consumer, [&] {
                    hipLaunchKernelGGL(test_resolve_frontier_ring_kernel, dim3(1), dim3(1), 0,
                        streams.consumer, ring_dev);
                    hip_check(hipGetLastError(), "record resolve frontier ring");
                    hipLaunchKernelGGL(read_resolved_frontier_kernel, dim3(1), dim3(1), 0,
                        streams.consumer, &ring_dev->active, static_cast<Readback*>(observed));
                    hip_check(hipGetLastError(), "record read resolved frontier");
                }), "frontier ring graph capture failed");
            }
            const auto ring_idx = strix::spec::mtp_frontier_ring_slot_index(ring_cursor);
            auto& dst = ring_host->slots[ring_idx];
            dst.expected_pos0 = pos;
            dst.device_token0 = nullptr;
            dst.fallback_token0 = expected_tok;
            dst.continuation = seed.packet ? seed.continuation() : strix::spec::MtpContinuationRead{};
            __atomic_store_n(&dst.depth, 3U, __ATOMIC_RELEASE);
            ring_graph.launch(streams.consumer);
            ++ring_cursor;
            hip_check(hipStreamSynchronize(streams.consumer), "complete frontier ring round");
            Readback host{};
            hip_check(hipMemcpy(&host, observed, sizeof(host), hipMemcpyDeviceToHost), "read frontier ring output");
            require(host.token == expected_tok && host.position == pos + 2U && host.valid == (round > 0U),
                "frontier ring resolved wrong token or position");
            if (seed.packet) {
                seed.collect_feedback();
                seed = {};
                require(slots[slot_id]->ready_for_reuse(), "frontier ring continuation slot did not retire");
            }
        }
        std::puts("MTP continuation: two slots, delayed collection, terminal cancellation and frontier ring replay PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
