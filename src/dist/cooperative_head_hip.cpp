#include "strix/dist/cooperative_head_hip.hpp"

#include "strix/hip_check.hpp"
#include "strix/core/hip_greedy_candidates.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <stdexcept>

namespace strix::dist::coop {
namespace {
template<bool Host>
struct Storage {
    void* data = nullptr;
    explicit Storage(std::size_t bytes) {
        if (!bytes) return;
        if constexpr (Host)
            hip_check(hipHostMalloc(&data, bytes, hipHostMallocMapped | hipHostMallocCoherent), "head staging");
        else
            hip_check(hipMalloc(&data, bytes), "head workspace");
    }
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    ~Storage() {
        if (!data) return;
        if constexpr (Host) (void)hipHostFree(data);
        else (void)hipFree(data);
    }
};
__global__ void pack_hidden(Transaction job, Frame frame, const unsigned char* input) {
    if (!threadIdx.x) *job.header = frame;
    if (frame.bytes % 16U == 0U && reinterpret_cast<std::uintptr_t>(input) % 16U == 0U) {
        const auto* src = reinterpret_cast<const uint4*>(input);
        auto* dst = static_cast<uint4*>(job.tx.data);
        for (unsigned i = threadIdx.x; i < frame.bytes / 16U; i += blockDim.x) dst[i] = src[i];
    } else {
        auto* out = static_cast<unsigned char*>(job.tx.data);
        for (unsigned i = threadIdx.x; i < frame.bytes; i += blockDim.x) out[i] = input[i];
    }
    publish_frame(job.tx);
}

__global__ void reply_candidates(ProducerStage stage, Slice slice, unsigned rows,
                                 const HipGreedyRowsPartial* picks) {
    const unsigned r = threadIdx.x;
    if (r < rows) {
        Candidate candidate{0, busy_id, stage.token * max_rows + r};
        if (picks) {
            const auto p = picks[r];
            candidate.value = p.value;
            candidate.id = p.bad || !p.valid || p.token >= slice.count ? pair::kNonFiniteId : slice.first + p.token;
        }
        static_cast<Candidate*>(stage.data)[r] = candidate;
    }
    publish_frame(stage);
}
} // namespace

struct HipHead::State {
    unsigned vocab, capacity, stride;
    Project project;
    Greedy greedy;
    Storage<true> replies;
    Storage<false> logits, scratch;
    HipGreedyRowsPartial* mapped{};
    hipStream_t packing{};
    hipEvent_t hidden_ready{}, terminal{};
    std::unique_ptr<HipAsyncChannel> channel;
    State(unsigned v, unsigned n, unsigned bytes, Project dense, Greedy fused)
        : vocab(v), capacity(n), stride(bytes), project(std::move(dense)), greedy(std::move(fused)),
          replies(n * sizeof(HipGreedyRowsPartial)), logits(greedy ? 0 : sizeof(float) * v * n),
          scratch(n * hip_greedy_rows_scratch_bytes(1U, v)) {
        hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(&mapped), replies.data, 0));
    }
    ~State() {
        if (packing) (void)hipStreamSynchronize(packing);
        channel.reset();
        if (terminal) (void)hipEventDestroy(terminal);
        if (hidden_ready) (void)hipEventDestroy(hidden_ready);
        if (packing) (void)hipStreamDestroy(packing);
    }

    void enqueue(Slice slice, const void* input, unsigned rows, hipStream_t stream) {
        const ExecutionBufferAddress work{{}, reinterpret_cast<std::uintptr_t>(scratch.data),
                                           rows * hip_greedy_rows_scratch_bytes(1U, slice.count), 0U};
        if (greedy) {
            greedy(slice, input, rows, work, stream);
            enqueue_hip_greedy_candidates_finish(work, rows, slice.count, mapped, stream);
            return;
        }
        auto* out = static_cast<float*>(logits.data);
        project(slice, input, rows, out, stream);
        // Keep the existing dense readout ABI (eight views per launch).
        for (unsigned first = 0; first < rows; first += hip_greedy_rows_max) {
            const unsigned n = std::min(rows - first, hip_greedy_rows_max);
            std::array<ExecutionBufferAddress, hip_greedy_rows_max> views{};
            for (unsigned r = 0; r < n; ++r)
                views[r] = {{}, reinterpret_cast<std::uintptr_t>(out + std::size_t{first + r} * slice.count),
                            sizeof(float) * slice.count, 0U};
            enqueue_hip_greedy_candidates(std::span(views).first(n), slice.count, work, mapped + first, stream);
        }
    }
    void finish(Slice slice, std::span<Candidate> output, hipStream_t stream) {
        hip_check(hipEventRecord(terminal, stream));
        hip_check(hipEventSynchronize(terminal), "cooperative token readout");
        const auto* picks = static_cast<const HipGreedyRowsPartial*>(replies.data);
        for (unsigned r = 0; r < output.size(); ++r) {
            const auto& p = picks[r];
            output[r] = {p.value, p.bad || !p.valid || p.token >= slice.count
                            ? pair::kNonFiniteId : slice.first + p.token, 0};
        }
    }
};

HipHead::HipHead(OpenedTransport& link, unsigned rank, unsigned vocabulary, unsigned rows,
                 std::size_t row_bytes, Project project, Greedy greedy) {
    if (rank > 1 || !rows || rows > max_rows || vocabulary < 2 || vocabulary > busy_id || bool(project) == bool(greedy) ||
        !row_bytes || row_bytes > UINT32_MAX / rows || (rank && !link.host))
        throw std::invalid_argument("invalid cooperative HIP head");
    state_ = std::make_unique<State>(vocabulary, rows, static_cast<unsigned>(row_bytes),
                                      std::move(project), std::move(greedy));
    auto& s = *state_;
    hip_check(hipEventCreateWithFlags(&s.terminal, hipEventDisableTiming));
    if (link.host) {
        const auto bytes = static_cast<unsigned>(rows * std::max(row_bytes, sizeof(Candidate)));
        s.channel = std::make_unique<HipAsyncChannel>(link, rank, bytes);
        if (!rank) {
            hip_check(hipEventCreateWithFlags(&s.hidden_ready, hipEventDisableTiming));
            hip_check(hipStreamCreateWithFlags(&s.packing, hipStreamNonBlocking));
            s.channel->start();
        }
    }
}
HipHead::~HipHead() = default;

Route HipHead::select(const void* device_hidden, void* stream, std::span<Candidate> output, Peer availability) {
    auto& s = *state_;
    if (!device_hidden || output.empty() || output.size() > s.capacity)
        throw std::invalid_argument("cooperative head input or row count");
    const auto queue = static_cast<hipStream_t>(stream);
    const auto rows = static_cast<unsigned>(output.size());
    const Slice left{0, s.vocab / 2U}, full{0, s.vocab};
    Window own{};
    auto local = std::span(own).first(rows);
    std::span<const Candidate> peer;
    Route route = Route::local;
    std::uint64_t ticket = 0;
    if (availability == Peer::idle && s.channel && s.channel->connected()) {
        auto job = s.channel->reserve();
        ticket = job.tx.token;
        const Frame frame{ticket, s.vocab, rows, rows * s.stride, static_cast<unsigned>(output.size_bytes()), 0, 0};
        hip_check(hipEventRecord(s.hidden_ready, queue));
        hip_check(hipStreamWaitEvent(s.packing, s.hidden_ready, 0));
        pack_hidden<<<1, 256, 0, s.packing>>>(job, frame, static_cast<const unsigned char*>(device_hidden));
        hip_check(hipGetLastError());
        s.enqueue(left, device_hidden, rows, queue);
        s.channel->acquire(job, queue);
        s.finish(left, local, queue);
        route = Route::lost;
        if (s.channel->connected()) {
            peer = {static_cast<const Candidate*>(job.host_reply), rows};
            for (unsigned r = 0; r < rows; ++r)
                if (peer[r].ticket != ticket * max_rows + r) throw std::runtime_error("stale cooperative head reply");
            route = std::all_of(peer.begin(), peer.end(), [](Candidate c) { return c.id == busy_id; })
                ? Route::declined : Route::split;
        }
    }
    if (route != Route::split) {
        peer = {};
        s.enqueue(full, device_hidden, rows, queue);
        s.finish(full, local, queue);
    }
    finish_window(s.vocab, ticket, local, peer, output);
    return route;
}

void HipHead::serve(void* stream, const std::function<bool()>& available) {
    auto& s = *state_;
    if (!s.channel) throw std::logic_error("cooperative helper without link");
    s.channel->serve(static_cast<hipStream_t>(stream),
        [&](Frame frame, const void* hidden, ProducerStage tx, hipStream_t queue) {
            if (frame.tag != s.vocab || frame.rows > s.capacity || frame.bytes != frame.rows * s.stride ||
                frame.reply_bytes != frame.rows * sizeof(Candidate))
                throw std::runtime_error("cooperative head job mismatch");
            const Slice right{s.vocab / 2U, s.vocab - s.vocab / 2U};
            const bool busy = available && !available();
            if (!busy) s.enqueue(right, hidden, frame.rows, queue);
            reply_candidates<<<1, 32, 0, queue>>>(tx, right, frame.rows, busy ? nullptr : s.mapped);
            hip_check(hipGetLastError());
        });
}
void HipHead::stop() { if (state_->channel) state_->channel->stop(); }
} // namespace strix::dist::coop
