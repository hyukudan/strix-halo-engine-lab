#pragma once
// Pair exchange adapter, device half (HIP backend core): the decode join of one xport::Channel message in the wire
// format an engine resolved with xport/pair_exchange_adapter.hpp. One object per channel owner.
//
//   send()     packs the engine's FP32 partial into the channel's next TX slot (exchange_join_hip.hpp pack kernel,
//              whose last block publishes the message) and hands the message to the progress thread.
//   receive()  the operands of the join in rank order for an engine whose consumer kernel widens and sums in
//              registers (the local operand is the packed TX slot, never the FP32 partial: both ranks then sum the
//              same two wire payloads and hold the same bits).
//   join()     the shared peer-sum kernel for an engine whose consumer is not fused: out = [base +] (rank 0 + rank 1).
//   settle()   the invalid-value verdict of the step (PackedInvalidGate), read from a host-coherent counter the pack
//              kernels add to: no device readback, valid once the step's exchanges are complete.
//
// f32 never constructs a counter and is never routed here by the bindings: their incumbent path stays as it is.
// Home: shared (backend core, HIP).
#include <hip/hip_runtime.h>
#if defined(__HIPCC__)
#include "exchange_join_hip.hpp"
#endif
#include "pair_exchange_adapter.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::xport::hip {

// One 32-bit counter in host-coherent memory: the pack kernels add with system scope, the host reads the word.
class PackedInvalidCounter {
public:
    PackedInvalidCounter() = default;
    explicit PackedInvalidCounter(bool allocate) {
        if (!allocate) return;
        void* host = nullptr;
        if (hipHostMalloc(&host, kBytes, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess)
            throw std::runtime_error("xport pair join: invalid-value counter allocation failed");
        host_ = static_cast<std::uint32_t*>(host);
        *host_ = 0;
        void* device = nullptr;
        if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess) {
            (void)hipHostFree(host);
            host_ = nullptr;
            throw std::runtime_error("xport pair join: invalid-value counter has no device alias");
        }
        device_ = static_cast<unsigned*>(device);
    }
    ~PackedInvalidCounter() {
        if (host_ != nullptr) (void)hipHostFree(host_);
    }
    PackedInvalidCounter(const PackedInvalidCounter&) = delete;
    PackedInvalidCounter& operator=(const PackedInvalidCounter&) = delete;
    PackedInvalidCounter(PackedInvalidCounter&& other) noexcept
        : host_(std::exchange(other.host_, nullptr)), device_(std::exchange(other.device_, nullptr)) {}
    PackedInvalidCounter& operator=(PackedInvalidCounter&& other) noexcept {
        if (this != &other) {
            if (host_ != nullptr) (void)hipHostFree(host_);
            host_ = std::exchange(other.host_, nullptr);
            device_ = std::exchange(other.device_, nullptr);
        }
        return *this;
    }
    [[nodiscard]] unsigned* device() const noexcept { return device_; }
    [[nodiscard]] std::uint32_t* host() const noexcept { return host_; }

private:
    static constexpr std::size_t kBytes = 4096;  // its own page: no other host word shares the coherent mapping
    std::uint32_t* host_ = nullptr;
    unsigned* device_ = nullptr;
};

class PackedPairJoin {
public:
#if defined(__HIPCC__)
    // The operands of one join for a fused consumer. rank1 == nullptr: `rank0` is the folded FP32 sum.
    struct Operands {
        const void* rank0 = nullptr;
        const void* rank1 = nullptr;
        ExchangeFormat format = ExchangeFormat::f32;
        RxView view{};  // the in-kernel wait of the consumer; default when the stream already waited
    };
#endif

    PackedPairJoin() = default;
    PackedPairJoin(std::string engine, ExchangeFormat format)
        : format_(format), counter_(format != ExchangeFormat::f32), gate_(std::move(engine), format) {}

    [[nodiscard]] ExchangeFormat format() const noexcept { return format_; }
    [[nodiscard]] bool packed() const noexcept { return format_ != ExchangeFormat::f32; }
    [[nodiscard]] const PackedInvalidGate& gate() const noexcept { return gate_; }
    [[nodiscard]] unsigned* invalid_device() const noexcept { return counter_.device(); }

    template<class ChannelType>
    [[nodiscard]] PairJoinPlan plan(const ChannelType& x, std::size_t rows, std::size_t width) const {
        return plan_pair_join(format_, rows, width, x.options().capacity);
    }

#if defined(__HIPCC__)
    // `fold`: the binding's row-fold switch admits this message; the progress thread then sums the two payloads into
    // the FP32 fold slot (the same rank-order sum) when the channel has fold slots for it.
    template<class ChannelType, class Tag>
    void send(ChannelType& x, const PairJoinPlan& plan, const float* local, const Tag& tag, bool fold,
              std::size_t split_rows = 0) {
        if (fold) {
            const RowFold op = pair_join_fold(plan);
            if (plan.packed()) {
                if (x.can_fold(plan.bytes, plan.elems, op)) x.fold_next(op, plan.elems);
            } else if (x.can_fold(plan.bytes)) {
                x.fold_next(op);
            }
        }
        send_packed(x, plan.format, local, plan.elems, tag, counter_.device(), packed_row_head(plan, split_rows));
    }

    // Producer already packed into the channel's TX slot and published it (Publish::producer); skips enqueue_pack.
    template<class ChannelType, class Tag>
    void send_produced(ChannelType& x, const PairJoinPlan& plan, const Tag& tag, bool fold) {
        if (fold) {
            const RowFold op = pair_join_fold(plan);
            if (plan.packed()) {
                if (x.can_fold(plan.bytes, plan.elems, op)) x.fold_next(op, plan.elems);
            } else if (x.can_fold(plan.bytes)) {
                x.fold_next(op);
            }
        }
        x.send(plan.bytes, tag, Publish::producer);
    }

    // `in_kernel`: the consumer waits for the RX flag itself (recv_view); otherwise the stream waits (recv).
    template<class ChannelType>
    [[nodiscard]] Operands receive(ChannelType& x, const PairJoinPlan& plan, bool in_kernel) {
        Operands o;
        const void* peer = nullptr;
        if (in_kernel) {
            o.view = x.recv_view();
            peer = o.view.payload;
        } else {
            peer = x.recv();
        }
        if (const void* folded = x.last_folded(); folded != nullptr) {
            o.rank0 = folded;
            return o;
        }
        const PeerOrder<const void*> order = peer_order<const void*>(x.last_local(), peer, x.options().rank);
        o.rank0 = order.rank0;
        o.rank1 = order.rank1;
        o.format = plan.format;
        return o;
    }

    template<class ChannelType>
    void join(ChannelType& x, const PairJoinPlan& plan, float* out, const float* base) {
        join_packed(x, plan.format, out, base, plan.elems);
    }
#endif

    // Call when every exchange posted for the step is complete (after Channel::drain(), or after the step's own
    // readback on the exchange stream): all its pack kernels have then retired their counts.
    void settle(std::uint64_t step) {
        if (counter_.host() == nullptr) return;
        std::uint32_t lanes = __atomic_load_n(counter_.host(), __ATOMIC_ACQUIRE);
        const std::uint32_t seen = lanes;
        try {
            gate_.settle(lanes, step);
        } catch (...) {
            (void)__atomic_fetch_sub(counter_.host(), seen, __ATOMIC_ACQ_REL);
            throw;
        }
    }

private:
    ExchangeFormat format_ = ExchangeFormat::f32;
    PackedInvalidCounter counter_;
    PackedInvalidGate gate_;
};

}  // namespace strix::xport::hip
