#pragma once

#include "strix/spec/verify/pair_verify.hpp"

#include <bit>
#include <span>
#include <stdexcept>

namespace strix::serve {

// Interpret the reply after the caller has retired its transport and stream.
template <class Out, class Control, unsigned MaxRows>
[[nodiscard]] Out reply_to_verify(const spec::PairVerifyReply<Control, MaxRows>& reply,
                                  unsigned rows, Control& control) {
    if (reply.mismatch) throw std::runtime_error("spec control word mismatch between ranks (cycle / step / kind)");
    if (rows == 0U || rows > MaxRows) throw std::invalid_argument("invalid pair verify reply row count");
    control = reply.control;
    const auto has_bits = [](float value) { return std::bit_cast<std::uint32_t>(value) != 0U; };
    if (has_bits(control.mtp_max) || has_bits(control.mtp_sum) || has_bits(reply.rank1_max) || has_bits(reply.rank1_sum))
        spec::merge_pair_verify_normalizer(control, reply.rank1_max, reply.rank1_sum);
    Out out;
    out.replay_flag = control.replay_flag != 0;
    out.id.reserve(rows);
    out.flag.reserve(rows);
    for (const auto& pick : std::span<const spec::PairVerifyPick>(reply.picks, rows)) {
        out.id.push_back(pick.id);
        out.flag.push_back(pick.flag);
    }
    return out;
}

}  // namespace strix::serve

#if defined(__HIPCC__) || defined(__CUDACC__)

#include "strix/device/runtime.hpp"
#include "strix/serve/forward_graphs.hpp"

#if defined(__HIPCC__)
#include "strix/pair/producer_publish_hip.hpp"
#endif

namespace strix::serve {

namespace pair_verify_detail {

template <class Control, class Publish>
__global__ void pack(std::byte* frame, const Control* control, const unsigned* replay,
                     const float* values, const std::uint32_t* ids, const unsigned* flags,
                     unsigned rows, Publish publish) {
    if (threadIdx.x == 0) {
        Control c = *control;
        c.replay_flag = *replay;
        *reinterpret_cast<Control*>(frame) = c;
    }
    auto* out = reinterpret_cast<spec::PairVerifyRow*>(frame + sizeof(Control));
    for (unsigned i = threadIdx.x; i < rows; i += blockDim.x)
        out[i] = {values[i], ids[i], flags[i]};
    publish();
}

template <class Control, unsigned MaxRows>
__global__ void merge(const std::byte* local, const std::byte* remote,
                      spec::PairVerifyReply<Control, MaxRows>* reply, unsigned rows, unsigned rank) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const auto& mine = *reinterpret_cast<const Control*>(local);
        const auto& peer = *reinterpret_cast<const Control*>(remote);
        reply->mismatch = spec::pair_verify_control_matches(mine, peer) ? 0U : 1U;
        reply->control = rank == 0U ? mine : peer;
        reply->control.replay_flag = mine.replay_flag | peer.replay_flag;
        const auto& rank1 = rank == 0U ? peer : mine;
        reply->rank1_max = rank1.mtp_max;
        reply->rank1_sum = rank1.mtp_sum;
    }
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const auto* mine = reinterpret_cast<const spec::PairVerifyRow*>(local + sizeof(Control));
    const auto* peer = reinterpret_cast<const spec::PairVerifyRow*>(remote + sizeof(Control));
    const auto best = spec::merge_pair_verify_row(mine[i], peer[i], rank);
    reply->picks[i] = {best.id, best.flag};
}

#if !defined(__HIPCC__)
template <class Kernel, class... Args>
void launch_cuda(Kernel kernel, unsigned blocks, unsigned threads, cudaStream_t stream, const char* operation, Args... args) {
    void* arguments[] = {&args...};
    device::native::check(cudaLaunchKernel(reinterpret_cast<const void*>(kernel), dim3(blocks), dim3(threads),
                                          arguments, 0U, stream), operation);
}
#endif

}  // namespace pair_verify_detail

#if defined(__HIPCC__)
struct PairVerifyPublish {
    pair::ProducerPublish target;
    __device__ void operator()() const { pair::producer_publish(target, 1U); }
};
#endif

// The forward owns this buffer, shares it across physical widths and retires
// the stream before reusing its pinned control or reading its captured reply.
template <class Control, unsigned MaxRows>
class PairVerifyIo {
public:
    using Reply = spec::PairVerifyReply<Control, MaxRows>;

    void stage(const Control& control) {
        reply_ = storage_.device_data();
        storage_.staging()->control = control;
    }

    template <class Publish, class Exchange>
    void enqueue(std::byte* local, const float* values, const std::uint32_t* ids, const unsigned* flags,
                 const unsigned* replay, unsigned rows, unsigned rank, device::native::Stream stream,
                 Publish publish, Exchange&& exchange) {
        if (!reply_ || rows == 0U || rows > MaxRows || rank > 1U)
            throw std::invalid_argument("invalid pair verify reply geometry");
        storage_.enqueue_bytes(stream, sizeof(Control));
        constexpr unsigned threads = 128;
#if defined(__HIPCC__)
        pair_verify_detail::pack<<<1, threads, 0, stream>>>(local, &reply_->control, replay, values, ids, flags, rows, publish);
        device::native::check(hipGetLastError(), "pack pair verify candidates");
#else
        pair_verify_detail::launch_cuda(pair_verify_detail::pack<Control, Publish>, 1U, threads, stream,
                                       "pack pair verify candidates", local, &reply_->control, replay, values, ids, flags, rows, publish);
#endif
        const auto* peer = exchange(spec::pair_verify_bytes<Control>(rows));
        const auto blocks = 1U + (rows - 1U) / threads;
#if defined(__HIPCC__)
        pair_verify_detail::merge<<<blocks, threads, 0, stream>>>(local, peer, reply_, rows, rank);
        device::native::check(hipGetLastError(), "merge pair verify candidates");
#else
        pair_verify_detail::launch_cuda(pair_verify_detail::merge<Control, MaxRows>, blocks, threads, stream,
                                       "merge pair verify candidates", local, peer, reply_, rows, rank);
#endif
        if (!storage_.zero_copy())
            device::native::copy(storage_.staging(), reply_, offsetof(Reply, picks) + std::size_t{rows} * sizeof(spec::PairVerifyPick),
                                 device::native::device_to_host, stream);
    }

    [[nodiscard]] const Reply& reply() const { return *storage_.staging(); }

private:
    ForwardGraphInput<Reply> storage_;
    Reply* reply_ = nullptr;
};

}  // namespace strix::serve

#endif
