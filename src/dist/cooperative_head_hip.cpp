#include "strix/dist/cooperative_head_hip.hpp"

#include "strix/dist/link_layout.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_generation_output.hpp"

#include <hip/hip_runtime.h>
#include <array>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace strix::dist::coop {
namespace {
template<bool Host>
struct Storage {
    void* data = nullptr;
    explicit Storage(std::size_t bytes) {
        if constexpr (Host)
            hip_check(hipHostMalloc(&data, bytes, hipHostMallocMapped | hipHostMallocCoherent), "head staging");
        else
            hip_check(hipMalloc(&data, bytes), "head workspace");
    }
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    ~Storage() {
        if constexpr (Host) (void)hipHostFree(data);
        else (void)hipFree(data);
    }
};
} // namespace

std::unique_ptr<Transport> open_helper_link(unsigned rank) {
    if (rank > 1U) throw std::invalid_argument("invalid cooperative rank");
    OpenTransportOptions opts;
    opts.usb.rank = rank;
    OpenedTransport opened;
    try {
        opened = open_transport("usb4auto", opts);
    } catch (const std::runtime_error& error) {
        if (rank) throw;
        std::fprintf(stderr, "cooperative peer unavailable, owner runs locally: %s\n", error.what());
        return {};
    }
    if (!opened.host || !opened.host->verifies_delivery())
        throw std::runtime_error("cooperative decode requires checked USB4 delivery");
    const auto layout = classify_link(opened.usb4_topology.streams, false);
    std::fprintf(stderr, "cooperative rank=%u transport=usb4auto layout=%s %s\n", rank,
                 layout.key().c_str(), opened.receipt.c_str());
    return std::move(opened.host);
}

struct HipHead::State {
    unsigned rows;
    Project project;
    Storage<true> frame, replies;
    Storage<false> input, logits, scratch;
    Head head;
    void* mapped = nullptr;
    State(Transport* link, unsigned vocab, unsigned n, std::size_t bytes, Project projection)
        : rows(n), project(std::move(projection)), frame(Head::prefix + bytes),
          replies(n * sizeof(HipGreedyRowsPartial)), input(bytes), logits(sizeof(float) * vocab * n),
          scratch(hip_greedy_rows_scratch_bytes(n, vocab)),
          head(link, vocab, n, {static_cast<std::byte*>(frame.data), Head::prefix + bytes}) {
        hip_check(hipHostGetDevicePointer(&mapped, replies.data, 0), "map cooperative head replies");
    }

    Slice active{};
    Projection bind(const void* hidden, hipStream_t stream) {
        return {
            [this, hidden, stream](Slice slice) {
                active = slice;
                auto* out = static_cast<float*>(logits.data);
                project(slice, hidden, rows, out, stream);
                std::array<ExecutionBufferAddress, max_rows> views{};
                for (unsigned r = 0; r < rows; ++r)
                    views[r] = {{}, reinterpret_cast<std::uintptr_t>(out + std::size_t{r} * slice.count),
                                sizeof(float) * slice.count, 0U};
                const ExecutionBufferAddress work{{}, reinterpret_cast<std::uintptr_t>(scratch.data),
                                                  hip_greedy_rows_scratch_bytes(rows, slice.count), 0U};
                enqueue_hip_greedy_candidates(std::span(views).first(rows), slice.count, work,
                                             static_cast<HipGreedyRowsPartial*>(mapped), stream);
            },
            [this, stream](std::span<Candidate> output) {
                hip_check(hipStreamSynchronize(stream), "cooperative head completion");
                const auto* picks = static_cast<const HipGreedyRowsPartial*>(replies.data);
                for (unsigned r = 0; r < rows; ++r) {
                    const auto& p = picks[r];
                    const auto id = p.bad || !p.valid || p.token >= active.count
                        ? pair::kNonFiniteId : active.first + p.token;
                    output[r] = {p.value, id, 0};
                }
            }};
    }
};

HipHead::HipHead(Transport* link, unsigned vocabulary, unsigned rows, std::size_t row_bytes, Project project) {
    if (!rows || rows > max_rows || vocabulary < 2 || !project || !row_bytes ||
        row_bytes > (std::numeric_limits<std::size_t>::max() - Head::prefix) / rows)
        throw std::invalid_argument("invalid cooperative HIP head");
    state_ = std::make_unique<State>(link, vocabulary, rows, row_bytes * rows, std::move(project));
}
HipHead::~HipHead() = default;

Route HipHead::select(const void* device_hidden, void* stream, std::span<Candidate> output, Peer availability) {
    auto& s = *state_;
    auto queue = static_cast<hipStream_t>(stream);
    if (availability == Peer::idle && s.head.connected()) {
        auto bytes = s.head.hidden();
        hip_check(hipMemcpyAsync(bytes.data(), device_hidden, bytes.size(), hipMemcpyDeviceToHost, queue), "stage hidden");
        hip_check(hipStreamSynchronize(queue), "publish hidden");
    }
    return s.head.select(availability, s.bind(device_hidden, queue), output);
}

void HipHead::serve(void* stream, const std::function<bool()>& available) {
    auto& s = *state_;
    auto queue = static_cast<hipStream_t>(stream);
    const auto projection = s.bind(s.input.data, queue);
    const auto stage = [&](std::span<const std::byte> bytes) {
        if (available && !available()) return false;
        hip_check(hipMemcpyAsync(s.input.data, bytes.data(), bytes.size(), hipMemcpyHostToDevice, queue), "install hidden");
        return true;
    };
    while (s.head.assist(stage, projection)) {}
}
void HipHead::stop() { state_->head.stop(); }
} // namespace strix::dist::coop
