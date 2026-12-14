#pragma once

// Block-diffusion drafter (the DFlash family), device-resident forward: the declared FP32 arithmetic policy (HIP).
// Home: shared (strix::spec::dflash). The BF16 policy of the family is spec/dflash_resident.hpp (BF16 KV rows and
// BF16-rounded projections, theta RoPE, the shared controller). This policy keeps every activation, residual and context
// K/V row in FP32 and runs every operation in a declared order, so a drafter whose contract is "bitwise equal to its host
// reference" binds it:
//   - context: per layer one FP32 K and V ring of Plan::kWindow positions (slot = position % window), each slot tagged with
//     its absolute position; an append is staged (fc taps -> context norm -> per layer W_k / W_v, K norm + table RoPE)
//     before the target commits and published after it (attn_core::kv_publication), so a rejected row never enters;
//   - block: per layer norm -> Q/K/V -> per-head norm + RoPE -> attn_core/tagged_block_attention.hpp (query-relative left
//     window, absolute chunk partials) -> W_o -> residual -> norm -> gate / up -> Policy::silu(gate) * up -> W_down ->
//     residual; final norm; proposal j reads block row j + 1 through the head, then scale / cap (Policy::tanh) and argmax;
//   - every intermediate is checked finite on the device (one failure word read at the synchronization boundaries).
// The geometry is the drafter's spec::dflash::Config (block and window must equal the policy's plan). The target supplies
// the operations whose arithmetic it owns (the Ops concept): its dense rows, RMS rows, per-head norm + table RoPE,
// residual add, finite check, embedding boundary and argmax (ties: lower id). One instance owns one stream's rings and
// scratch; calls are synchronous at the validation / publication boundaries and serialized per instance.
//
// Policy: using Plan = attn::tagged_block::Plan<Window, Block, 64>; kGroup; kScale; kPositionLimit (a full block never
// crosses it); __device__ static float exp(float), silu(float), tanh(float).
// Ops:
//   using Matrix;                                                    a resident weight view (matrix or gain vector)
//   void bind_stream(hipStream_t queue);                            all operations run on this queue
//   void linear(const Matrix&, const float* in, unsigned rows, float* out, unsigned* failure);
//   void norm(const float* in, const Matrix& gain, float* out, unsigned rows, unsigned width);
//   void rotate(float* rows, const Matrix& gain, unsigned rows, unsigned heads, unsigned dim, const std::uint64_t* positions);
//   void residual(float* x, const float* branch, std::size_t count);
//   void finite(const float* values, std::size_t count, unsigned* failure);
//   void embed(const std::uint32_t* tokens, unsigned rows, float* out);
//   void argmax(const float* logits, unsigned rows, unsigned width);
//   const Candidate* winner_data() const;                           device rows with a .id field

#include <hip/hip_runtime.h>

#include "attn_core/kv_publication_device.hpp"
#include "attn_core/tagged_block_attention.hpp"
#include "strix/device/runtime.hpp"
#include "strix/hip_stream_readback.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/dflash/resident_ring.hpp"
#include "strix/spec/prompt_taps.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::spec::dflash {

namespace f32_device {

__device__ inline void finite(float x, unsigned* failure) {
    if ((__builtin_bit_cast(unsigned, x) & 0x7f800000U) == 0x7f800000U) atomicOr(failure, 1U);
}
// gate <- Policy::silu(gate) * up, every input and result checked finite.
template <class P>
__global__ void silu_kernel(float* gate, const float* up, unsigned n, unsigned* failure) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        finite(gate[i], failure); finite(up[i], failure);
        gate[i] = P::silu(gate[i]) * up[i];
        finite(gate[i], failure);
    }
}
// Draft logit policy: x * scale, then (cap > 0) tanh(x / cap) * cap, every step checked finite.
template <class P>
__global__ void policy_kernel(float* x, unsigned n, float scale, float cap, unsigned* failure) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float value = x[i] * scale;
        finite(value, failure);
        if (cap > 0.0F) {
            const float scaled = value / cap;
            finite(scaled, failure);
            value = P::tanh(scaled) * cap;
        }
        x[i] = value;
        finite(value, failure);
    }
}

}  // namespace f32_device

struct F32Timings {
    double block_ms = 0, head_ms = 0, append_ms = 0, verify_ms = 0, commit_ms = 0;
};

// Resident views of the drafter's matrices and gains (owned by the loaded-model owner, shared by every stream).
template <class Matrix>
struct F32Model {
    struct Layer {
        Matrix q, k, v, o, gate, up, down, input_norm, ffn_norm, q_norm, k_norm;
    };
    Config config;
    Matrix fc, context_norm, final_norm, head;
    std::vector<Layer> layers;
    unsigned head_outputs = 0;      // rows of the head (ids >= it are never proposed)
    unsigned table_positions = 0;   // positions of the RoPE table (a block must fit)
    float logit_scale = 1.0F, logit_cap = 0.0F;  // the drafter's own logit policy (never the target's)
};

template <class Policy, class Ops>
class F32Resident {
    using Plan = typename Policy::Plan;
    static constexpr unsigned kBlock = Plan::kBlock, kWindow = Plan::kWindow;

public:
    using Matrix = typename Ops::Matrix;
    using Model = F32Model<Matrix>;
    static constexpr unsigned kDrafts = kBlock - 1U;

    F32Resident(const Model& model, Ops ops)
        : m_(validated(model)), ops_(std::move(ops)), c_(m_.config),
          k_(std::size_t{c_.layers} * kWindow * kv_width()), v_(k_.span().size()), tags_(kWindow),
          staged_k_(std::size_t{c_.layers} * kBlock * kv_width()), staged_v_(staged_k_.span().size()),
          taps_(std::size_t{kBlock} * c_.tap_width()), context_(std::size_t{kBlock} * c_.hidden),
          projected_(context_.span().size()), residual_(context_.span().size()), x_(context_.span().size()),
          output_(context_.span().size()), normalized_(context_.span().size()),
          q_(std::size_t{kBlock} * c_.heads * c_.head_dim), att_(q_.span().size()), kb_(std::size_t{kBlock} * kv_width()),
          vb_(kb_.span().size()), gate_(std::size_t{kBlock} * c_.intermediate), up_(gate_.span().size()),
          logits_(std::size_t{kDrafts} * m_.head_outputs), positions_(kBlock), tokens_(kBlock),
          scores_(std::size_t{kBlock} * c_.heads * Plan::max_chunks() * Plan::kChunk),
          maxima_(std::size_t{kBlock} * c_.heads * (Plan::max_chunks() + 1U)),
          partials_(std::size_t{kBlock} * c_.heads * Plan::max_chunks() * (c_.head_dim + 1U)), failure_(1U) {
        ops_.bind_stream(queue_.get());
        checked(hipMemsetAsync(tags_.data(), 0xff, tags_.span().size_bytes(), queue_.get()));
    }
    ~F32Resident() { (void)hipStreamSynchronize(queue_.get()); }
    F32Resident(const F32Resident&) = delete;
    F32Resident& operator=(const F32Resident&) = delete;

    [[nodiscard]] const Config& config() const noexcept { return c_; }
    [[nodiscard]] std::uint64_t frontier() const noexcept { return ring_.frontier(); }
    [[nodiscard]] const F32Timings& timings() const noexcept { return times_; }
    [[nodiscard]] F32Timings& timings() noexcept { return times_; }
    [[nodiscard]] bool reusable() const noexcept { return !poisoned_ && !ring_.poisoned() && ring_.idle(); }
    [[nodiscard]] Ops& ops() noexcept { return ops_; }

    void reset() {
        good();
        ring_.reset();
        checked(hipMemsetAsync(k_.data(), 0, k_.span().size_bytes(), queue_.get()));
        checked(hipMemsetAsync(v_.data(), 0, v_.span().size_bytes(), queue_.get()));
        checked(hipMemsetAsync(tags_.data(), 0xff, tags_.span().size_bytes(), queue_.get()));
        times_ = {};
    }

    void stage_append(std::span<const float> taps, std::span<const std::uint64_t> positions) {
        require(taps.size() == positions.size() * c_.tap_width(), "append geometry");
        stage(taps, {}, positions, true, true);
    }
    void stage_device(const PromptGroup& group) {
        require(group.device.valid() && group.device.rows == group.positions.size() &&
                    group.device.width == c_.tap_width() && group.taps.empty(), "resident append geometry");
        require(group.first || (group.device.ready == ready_ && group.device.producer == producer_ &&
                                group.device.data == next_taps_), "invalid resident prompt continuation");
        stage({}, group.device, group.positions, group.first, group.last);
    }

    // Only the last resident group needs a separate publication fence. The
    // next projection validates after all earlier work on this same queue.
    void publish_append() {
        good();
        ring_.publish(more_, [&](unsigned rows) {
            const auto width = static_cast<unsigned>(kv_width());
            hipLaunchKernelGGL(HIP_KERNEL_NAME(attn_core::kv_publication::publish_ring_kernel<kWindow>),
                               dim3((rows * width + 255U) / 256U, c_.layers), dim3(256), 0, queue_.get(), k_.data(), v_.data(),
                               static_cast<const float*>(staged_k_.data()), static_cast<const float*>(staged_v_.data()),
                               static_cast<const std::uint64_t*>(positions_.data()), rows, width, 0U, nullptr);
            checked(hipGetLastError());
        }, [&](unsigned slot, unsigned source, unsigned count) {
            // The staged absolute positions are the tag bytes, including a split across slot zero.
            ::strix::device::native::copy(tags_.data() + slot, positions_.data() + source, count * sizeof(std::uint64_t),
                                 ::strix::device::native::device_to_device, queue_.get());
        }, [&] {
            published_.record(queue_.get());
            if (producer_) Event::depend(producer_, published_.get());
            published_.wait();
        });
    }
    void discard_append() noexcept { ring_.discard(); }
    void append(std::span<const float> taps, std::span<const std::uint64_t> positions) {
        if (positions.empty()) {
            require(taps.empty(), "empty append shape");
            return;
        }
        stage_append(taps, positions);
        publish_append();
    }

    // Block [anchor, mask, ...] at `position` (the frontier): kDrafts proposals.
    std::array<std::uint32_t, kDrafts> draft(std::uint32_t anchor, std::uint64_t position) {
        std::array<std::uint32_t, kBlock> tokens;
        tokens.fill(c_.mask_token);
        tokens[0] = anchor;
        DrainOnError drain(queue_.get(), poisoned_);
        upload(tokens_.data(), tokens.data(), sizeof(tokens));
        ops_.embed(tokens_.data(), kBlock, residual_.data());
        block_forward(position);
        return select();
    }
    // Diagnostic entrypoints (host input / output, the same device block and head).
    std::vector<float> forward(std::span<const float> embedded, std::uint64_t position) {
        require(embedded.size() == std::size_t{kBlock} * c_.hidden, "embedded shape");
        DrainOnError drain(queue_.get(), poisoned_);
        upload(residual_.data(), embedded.data(), embedded.size_bytes());
        block_forward(position);
        std::vector<float> result(embedded.size());
        download(result.data(), normalized_.data(), result.size() * sizeof(float));
        return result;
    }
    std::array<std::uint32_t, kDrafts> select(std::span<const float> normalized) {
        require(normalized.size() == std::size_t{kBlock} * c_.hidden, "normalized shape");
        DrainOnError drain(queue_.get(), poisoned_);
        upload(normalized_.data(), normalized.data(), normalized.size_bytes());
        return select();
    }
    [[nodiscard]] std::vector<float> selected_logits() const {
        good();
        std::vector<float> result(std::size_t{kDrafts} * m_.head_outputs);
        download(result.data(), logits_.data(), result.size() * sizeof(float));
        return result;
    }
    [[nodiscard]] std::vector<float> context_key(std::uint32_t layer, std::uint64_t position) const {
        return context_row(k_, layer, position, "missing key");
    }
    [[nodiscard]] std::vector<float> context_value(std::uint32_t layer, std::uint64_t position) const {
        return context_row(v_, layer, position, "missing value");
    }

private:
    using Event = ::strix::device::native::StreamEvent;
    using DrainOnError = ::strix::device::native::StreamDrainOnError;

    void stage(std::span<const float> taps, DeviceTapRows device_taps, std::span<const std::uint64_t> positions,
               bool first, bool last) {
        good();
        require(first == ring_.idle(), "invalid append order");
        ring_.begin(positions, std::min<std::uint64_t>(Policy::kPositionLimit, m_.table_positions));
        try {
            DrainOnError drain(queue_.get(), poisoned_);
            producer_ = static_cast<hipStream_t>(device_taps.producer);
            ready_ = static_cast<hipEvent_t>(device_taps.ready);
            next_taps_ = last ? nullptr : device_taps.data + device_taps.rows * device_taps.width;
            more_ = !last;
            if (device_taps) {
                if (first) Event::depend(queue_.get(), ready_);
            } else {
                upload(taps_.data(), taps.data(), taps.size_bytes());
            }
            upload(positions_.data(), positions.data(), positions.size_bytes());
            project(device_taps ? device_taps.data : taps_.data(), static_cast<unsigned>(positions.size()));
        } catch (...) {
            discard_append();
            throw;
        }
    }

    void project(const float* taps, unsigned rows) {
        begin();
        ops_.finite(taps, std::size_t{rows} * c_.tap_width(), failure_.data());
        ops_.linear(m_.fc, taps, rows, projected_.data(), failure_.data());
        norm(projected_.data(), m_.context_norm, context_.data(), rows, c_.hidden);
        const auto kvw = kv_width();
        for (unsigned l = 0; l < c_.layers; ++l) {
            auto* k = staged_k_.data() + std::size_t{l} * rows * kvw;
            auto* v = staged_v_.data() + std::size_t{l} * rows * kvw;
            ops_.linear(m_.layers[l].k, context_.data(), rows, k, failure_.data());
            ops_.linear(m_.layers[l].v, context_.data(), rows, v, failure_.data());
            rotate(k, m_.layers[l].k_norm, rows, c_.kv_heads);
        }
        times_.append_ms = finish();
    }

    using Floats = ::strix::device::native::Buffer<float>;
    using Tags = ::strix::device::native::Buffer<std::uint64_t>;

    static const Model& validated(const Model& m) {
        const auto& c = m.config;
        if (c.causal_block || c.block != kBlock || c.window != kWindow || c.heads != c.kv_heads * Policy::kGroup || c.layers == 0U ||
            c.layers != m.layers.size() || c.target_layers.empty() || c.head_dim == 0U || m.head_outputs == 0U ||
            m.table_positions < kBlock)
            throw std::invalid_argument("DFlash FP32 drafter: geometry outside the bound policy");
        return m;
    }
    static void require(bool ok, const char* text) {
        if (!ok) throw std::runtime_error(std::string("device dflash: ") + text);
    }
    static void checked(hipError_t e) {
        if (e != hipSuccess) throw std::runtime_error(std::string("device dflash: ") + hipGetErrorString(e));
    }
    void upload(void* device_ptr, const void* host, std::size_t bytes) {
        ::strix::device::native::copy(device_ptr, host, bytes, ::strix::device::native::host_to_device, queue_.get());
    }
    void download(void* host, const void* device_ptr, std::size_t bytes) const {
        ::strix::device::native::copy(host, device_ptr, bytes, ::strix::device::native::device_to_host, queue_.get());
        ::strix::device::native::synchronize(queue_.get());
    }
    [[nodiscard]] std::size_t kv_width() const noexcept { return std::size_t{c_.kv_heads} * c_.head_dim; }
    void good() const { require(!poisoned_ && !ring_.poisoned(), "instance poisoned by failed publication"); }
    void begin() {
        good();
        ::strix::device::native::clear(failure_.data(), sizeof(unsigned), queue_.get());
        start_.record(queue_.get());
    }
    struct Reply { unsigned failure; std::array<typename Ops::Candidate, kDrafts> winners; };
    double finish(std::array<std::uint32_t, kDrafts>* ids = nullptr) {
        stop_.record(queue_.get());
        const auto reply = status_.receive(queue_.get(), [&](Reply& result, const auto& copy) {
            copy(std::span<unsigned>(&result.failure, 1U), failure_.data(), "read draft failure word");
            if (ids) copy(std::span(result.winners), ops_.winner_data(), "read draft proposals");
        }, "validate draft arithmetic");
        ring_.confirm();
        require(!reply.failure, "nonfinite arithmetic or missing context tag");
        if (ids) for (unsigned i = 0; i < kDrafts; ++i) (*ids)[i] = reply.winners[i].id;
        float ms = 0;
        checked(hipEventElapsedTime(&ms, start_.get(), stop_.get()));
        return ms;
    }
    void norm(const float* in, const Matrix& gain, float* out, unsigned rows, unsigned width) {
        ops_.norm(in, gain, out, rows, width);
        ops_.finite(out, std::size_t{rows} * width, failure_.data());
    }
    void rotate(float* values, const Matrix& gain, unsigned rows, unsigned heads) {
        ops_.rotate(values, gain, rows, heads, c_.head_dim, positions_.data());
        ops_.finite(values, std::size_t{rows} * heads * c_.head_dim, failure_.data());
    }
    std::vector<float> context_row(const Floats& ring, std::uint32_t layer, std::uint64_t position, const char* what) const {
        good();
        require(layer < c_.layers && position < Policy::kPositionLimit && ring_.contains(position), what);
        std::vector<float> result(kv_width());
        download(result.data(), ring.data() + (std::size_t{layer} * kWindow + position % kWindow) * result.size(),
                 result.size() * sizeof(float));
        return result;
    }

    void block_forward(std::uint64_t p) {
        require(p == ring_.frontier() && p <= Policy::kPositionLimit - kBlock && p + kBlock <= m_.table_positions &&
                    ring_.idle(), "invalid block frontier/reservation");
        const auto left = Plan::first(p, 0U);
        for (auto j = left; j < p; ++j) require(ring_.contains(j), "incomplete context tail");
        std::array<std::uint64_t, kBlock> pos;
        std::iota(pos.begin(), pos.end(), p);
        DrainOnError drain(queue_.get(), poisoned_);
        upload(positions_.data(), pos.data(), sizeof(pos));
        const auto base = Plan::base(p);
        const auto chunks = Plan::chunks(p);
        const unsigned hidden = c_.hidden;
        const std::size_t kvw = kv_width();
        begin();
        ops_.finite(residual_.data(), std::size_t{kBlock} * hidden, failure_.data());
        for (unsigned l = 0; l < c_.layers; ++l) {
            const auto& w = m_.layers[l];
            norm(residual_.data(), w.input_norm, x_.data(), kBlock, hidden);
            ops_.linear(w.q, x_.data(), kBlock, q_.data(), failure_.data());
            ops_.linear(w.k, x_.data(), kBlock, kb_.data(), failure_.data());
            ops_.linear(w.v, x_.data(), kBlock, vb_.data(), failure_.data());
            rotate(q_.data(), w.q_norm, kBlock, c_.heads);
            rotate(kb_.data(), w.k_norm, kBlock, c_.kv_heads);
            const attn_core::tagged_block::Read read{k_.data() + std::size_t{l} * kWindow * kvw,
                v_.data() + std::size_t{l} * kWindow * kvw, tags_.data(), kb_.data(), vb_.data(), p, base, c_.heads,
                c_.head_dim, static_cast<unsigned>(kvw), chunks};
            checked(attn_core::tagged_block::enqueue<Policy>(q_.data(), read, scores_.data(), maxima_.data(),
                                                             partials_.data(), att_.data(), failure_.data(), queue_.get()));
            ops_.linear(w.o, att_.data(), kBlock, output_.data(), failure_.data());
            ops_.residual(residual_.data(), output_.data(), std::size_t{kBlock} * hidden);
            ops_.finite(residual_.data(), std::size_t{kBlock} * hidden, failure_.data());
            norm(residual_.data(), w.ffn_norm, x_.data(), kBlock, hidden);
            ops_.linear(w.gate, x_.data(), kBlock, gate_.data(), failure_.data());
            ops_.linear(w.up, x_.data(), kBlock, up_.data(), failure_.data());
            const unsigned n = kBlock * c_.intermediate;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(f32_device::silu_kernel<Policy>), dim3((n + 255U) / 256U), dim3(256), 0,
                               queue_.get(), gate_.data(), static_cast<const float*>(up_.data()), n, failure_.data());
            checked(hipGetLastError());
            ops_.linear(w.down, gate_.data(), kBlock, output_.data(), failure_.data());
            ops_.residual(residual_.data(), output_.data(), std::size_t{kBlock} * hidden);
            ops_.finite(residual_.data(), std::size_t{kBlock} * hidden, failure_.data());
        }
        norm(residual_.data(), m_.final_norm, normalized_.data(), kBlock, hidden);
        times_.block_ms = finish();
    }
    std::array<std::uint32_t, kDrafts> select() {
        begin();
        ops_.finite(normalized_.data(), std::size_t{kBlock} * c_.hidden, failure_.data());
        ops_.linear(m_.head, normalized_.data() + c_.hidden, kDrafts, logits_.data(), failure_.data());
        const unsigned n = kDrafts * m_.head_outputs;
        hipLaunchKernelGGL(HIP_KERNEL_NAME(f32_device::policy_kernel<Policy>), dim3((n + 255U) / 256U), dim3(256), 0,
                           queue_.get(), logits_.data(), n, m_.logit_scale, m_.logit_cap, failure_.data());
        checked(hipGetLastError());
        ops_.argmax(logits_.data(), kDrafts, m_.head_outputs);
        std::array<std::uint32_t, kDrafts> result{};
        times_.head_ms = finish(&result);
        return result;
    }

    const Model& m_;
    Ops ops_;
    const Config& c_;
    Floats k_, v_;
    Tags tags_;
    Floats staged_k_, staged_v_, taps_, context_, projected_, residual_, x_, output_, normalized_, q_, att_, kb_, vb_;
    Floats gate_, up_, logits_;
    Tags positions_;
    ::strix::device::native::Buffer<std::uint32_t> tokens_;
    Floats scores_, maxima_, partials_;
    ::strix::device::native::Buffer<unsigned> failure_;
    ResidentRing<kWindow, kBlock> ring_;
    ::strix::device::native::StreamOwner queue_;
    ::strix::device::HipStreamReadback<Reply> status_;
    Event start_{true}, stop_{true}, published_;
    hipStream_t producer_ = nullptr;
    hipEvent_t ready_ = nullptr;
    const float* next_taps_ = nullptr;
    bool more_ = false, poisoned_ = false;
    F32Timings times_;
};

}  // namespace strix::spec::dflash
