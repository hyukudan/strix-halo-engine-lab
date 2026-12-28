#pragma once
// The GLM exchange module behind the engine's Exchange seam (design notes
// section 2). Drop-in for the engine's CommExchange with the same results bit for bit:
//   reduce(p):  send_copy(p) -> the stream waits for the peer's partial (no CPU in the chain) -> p = p0 + p1 (R17,
//               rank 0's first) in place;
//   argmax:     one kernel packs (value bits, id) per row into the TX slot and publishes it; after the exchange a merge
//               kernel applies R18 (larger value, ties -> lower id) on both ranks; then drain() (the step's CPU sync,
//               which also seals the deferred CRC of the last reduction).
// All calls must come on one stream (the module's rule); the Exchanger is created on the first call with that stream.
// The faster forms (producer writing the TX slot in place, in-kernel wait inside the post-exchange kernel, the C X
// bracket in the wire window) need the boundary hook proposed in design notes section 2; this class is the seam-compatible form.
#include "glm_xfer.hpp"
#include "strix/glm/engine.hpp"
#include "strix/serve/pair_forward_exchange.hpp"
#include "strix/serve/pair_forward_graph.hpp"
#include "xport/pair_exchange_adapter_hip.hpp"

#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <string>

namespace strix::glm::xfer {

// Resolved wire format of the sequence-parallel per-layer AG/RS exchanges: STRIX_TP2_WIRE_INT8=1 selects i8b64,
// STRIX_GLM_PF_WIRE_BF16=1 selects bf16, otherwise exact f32.
[[nodiscard]] inline strix::xport::ExchangeFormat prefill_wire_format() {
    if (prefill_wire_int8()) return strix::xport::ExchangeFormat::i8b64;
    if (prefill_wire_bf16()) return strix::xport::ExchangeFormat::bf16;
    return strix::xport::ExchangeFormat::f32;
}

// Prefill-only owner policy. The caller retires the ordinary exchange owner
// before entry, and drains this one before returning to head/decode.
class SeqparExchange {
public:
    SeqparExchange(dist::Transport& transport, unsigned rank, unsigned max_rows, hipStream_t stream,
                   unsigned compute_streams = 2, const std::string& qualification = "unresolved");
    ~SeqparExchange();
    static std::size_t workspace_bytes(unsigned max_rows);
    void materialize_last(float* residual, unsigned rows);
    void gather_index_rows(unsigned lane, std::uint32_t* tokens, std::uint32_t* counts,
                           unsigned rows, unsigned width, unsigned origin, unsigned capacity, hipStream_t producer);
    hipStream_t compute(unsigned lane) const { return side_.compute.at(lane == 1 && side_.streams == 1 ? 0 : lane); }
    float* normalized() const { return side_.normalized_dev; }
    // Column scratch and attention recurrence remain ordered A then B with
    // either one shared compute queue or the legacy per-half compute queues.
    void column_begin(unsigned lane);
    void column_end(unsigned lane);
    void join();  // both compute tails -> original engine stream
    void start_reduce_scatter(float* partial, SeqparRows tile, unsigned lane, hipStream_t producer);
    const float* finish_reduce_scatter(unsigned lane, hipStream_t consumer);
    void release_reduce_scatter(unsigned lane, hipStream_t consumer);
    // `image` / `format` is the wire image of this gather: the per-layer AG passes layer_format(); final hidden gathers
    // (LM head, MTP prompt cache, drafter seed) always pass fp32. Packed gathers need STRIX_GLM_PF_WIRE_BF16=1 or
    // STRIX_TP2_WIRE_INT8=1.
    void start_gather(float* normalized, SeqparRows tile, unsigned lane, hipStream_t producer, pair::NormImage image);
    void start_gather(float* normalized, SeqparRows tile, unsigned lane, hipStream_t producer,
                      strix::xport::ExchangeFormat format);
    [[nodiscard]] pair::NormImage layer_image() const noexcept {
        return side_.packed ? pair::NormImage::bf16 : pair::NormImage::fp32;
    }
    [[nodiscard]] strix::xport::ExchangeFormat layer_format() const noexcept { return side_.wire_fmt; }
    void finish(unsigned lane, hipStream_t consumer);
    void complete() { channel_.drain(); }
    // BF16 wire verdict of one layer range: begin_wire() clears the pack counter (side queue idle), wire_verdict()
    // reads and clears it after the caller's exit synchronization, so a counted overflow fails that prefill only.
    void begin_wire();
    void wire_verdict();
private:
    struct Side {
        hipStream_t stream = nullptr;
        std::array<hipStream_t, 2> compute{};
        unsigned streams;
        std::array<hipEvent_t, 2> ready{}, done{};
        std::array<hipEvent_t, 64> consumed{};
        hipEvent_t column = nullptr;
        strix::xport::ExchangeFormat wire_fmt = prefill_wire_format();
        bool packed = wire_fmt != strix::xport::ExchangeFormat::f32;
        strix::xport::hip::PackedInvalidCounter invalid{packed};
        std::uint16_t* wire_host = nullptr;  // AG packed images (coherent; sized for bf16, also fits i8b64)
        std::uint16_t* wire_dev = nullptr;
        float* peer_dev = nullptr;           // RS peer partials widened for the mHC consumer
        float* normalized_host = nullptr;
        float* normalized_dev = nullptr;
        bool retired = true;
        Side(unsigned max_rows, unsigned compute_streams);
        ~Side();
    } side_;  // destroyed after Channel has stopped its progress owner
    unsigned rank_, max_rows_;
    hipStream_t stream_;
    std::uint64_t site_ = 0;
    std::array<bool, 2> pending_{};
    std::array<bool, 2> reduction_{}, holding_{};
    std::array<unsigned, 2> slot_{};
    std::array<const float*, 2> peer_{};
    std::array<bool, 64> slot_live_{}, slot_recorded_{};
    bool column_recorded_ = false;
    void produce(unsigned lane, hipStream_t producer);
    void produced(unsigned lane);
    SeqparChannel channel_;
};

class XferExchange final : public engine::Exchange {
public:
    // `transport` is borrowed (the communicator's, between its own uses) or owned; options as Options::from_env().
    XferExchange(dist::Transport& transport, std::uint32_t rank, unsigned max_rows);
    XferExchange(std::unique_ptr<dist::Transport> transport, std::uint32_t rank, unsigned max_rows);
    ~XferExchange() override;
    void reduce(float* p, unsigned rows, hipStream_t s) override;
    void argmax(float* value, std::uint32_t* id, const unsigned* nonfinite, unsigned rows, hipStream_t s) override;
    bool prepare_run_ahead(hipStream_t s);
    void enqueue_argmax(float* value, std::uint32_t* id, const unsigned* nonfinite, unsigned rows, hipStream_t s);
    void retire_forward();

    // ---- Decode-join wire format and late round retirement (xport/pair_exchange_adapter.hpp) ----
    // Both are fixed before the first exchange (bind_wire / bind_run_ahead throw afterwards). The defaults, f32 and
    // off, are the paths above with nothing added.
    //
    // A packed wire (STRIX_GLM_XPORT_FMT, FAST / TURBO): reduce() packs the partial into the TX slot and the shared
    // peer-sum kernel writes widen(rank 0) + widen(rank 1) back; fused_boundary / fused_boundary_rows pack the partial
    // into the TX slot and fuse widen(rank 0) + widen(rank 1) + hc_expand into post_expand_packed (or its bracket form),
    // eliminating the peer-sum kernel and intermediate FP32 partial round-trip. Producer slots still answer "not provided"
    // because producers emit FP32 partials for the pack kernel. complete() reads the invalid-value counter of the step's
    // pack kernels and throws when a value could not be carried.
    void set_packed_split(bool enabled) noexcept { packed_split_ = enabled; }
    void bind_wire(const strix::xport::PairWire& wire);
    [[nodiscard]] strix::xport::ExchangeFormat wire_format() const noexcept { return join_.format(); }
    // Late retirement (STRIX_GLM_PAIR_RUN_AHEAD=1, an EXACT schedule): a recorded round is launched with
    // serve::run_pair_forward_ahead; its exchanges are verified (identity, size, CRC seal) while the next round
    // runs, by settle_forward(), instead of before its own result is read. launch_forward() advances the step of a
    // round launched that way; check_forward() is the cheap verdict available with the round's own readback (a failed
    // exchange so far, the invalid counter). complete() verifies every round in flight.
    using ForwardEpochs = ::strix::serve::PairForwardEpochs<std::uint64_t>;  // token: the round's step number
    void bind_run_ahead(bool on);
    [[nodiscard]] bool pair_run_ahead() const noexcept { return run_ahead_; }
    [[nodiscard]] ForwardEpochs& forward_epochs() noexcept { return epochs_; }
    [[nodiscard]] std::uint64_t forward_step() const noexcept { return step_; }
    void harvest_forward(const ForwardEpochs::Epoch& epoch);
    void launch_forward();
    void settle_forward();
    void check_forward();
    struct VerifyFrame {
        std::byte* local;
        ProducerTarget publish;
    };
    [[nodiscard]] VerifyFrame verify_frame(hipStream_t stream);
    [[nodiscard]] const std::byte* exchange_verify(std::size_t bytes, hipStream_t stream);
    [[nodiscard]] unsigned reduction_messages(unsigned rows) const { return chunks(rows).count(); }
    using ForwardReplay = Exchanger::Replay;
    [[nodiscard]] std::optional<unsigned> forward_replay_phase(hipStream_t s);
    template <class Work>
    void record_forward(ForwardReplay& replay, std::size_t messages, Work&& work) {
        struct Restore {
            XferExchange& exchange;
            std::uint64_t layer;
            ~Restore() {
                exchange.layer_ = layer;
                exchange.produced_ = nullptr;
                exchange.split_cols_ = 0;
                exchange.recording_forward_ = false;
            }
        } restore{*this, layer_};
        recording_forward_ = true;
        xf_->record_replay(replay, messages, work);
    }
    [[nodiscard]] bool prepare_forward(const ForwardReplay& replay, std::size_t messages) {
        return xf_->prepare_replay(replay, messages);
    }
    void submit_forward(const ForwardReplay& replay, unsigned reductions) {
        xf_->submit_replay(replay, step_);
        layer_ += reductions;
    }
    [[noreturn]] void fail_forward() { xf_->fail_replay(); }

    void merge(MergeRow* rows, unsigned n, MergeCtl& ctl, hipStream_t s) override;
    void merge_batch(std::span<MergeRow> rows, std::span<MergeCtl> controls,
                     std::span<const unsigned> ends, hipStream_t s) override;
    // The fused boundary (design notes section 3), for an engine hook in place of `reduce(part)` + `dev::hc_expand(X, mix, part,
    // Xout, flag)`: send_copy(part), [the C X bracket while the message travels], then R17 + R7 expand in one kernel that
    // waits for the peer in-kernel (or after a stream wait). Same bits as reduce + hc_expand (bench gates). Form from
    // STRIX_GLMX_BOUNDARY = kw (default) | kw-br | br | plain. `part` is not modified.
    void boundary(const float* part, const float* X, const float* mix, float* Xout, unsigned* flag, unsigned rows, hipStream_t s);
    // The engine seam's hook (Exchange::fused_boundary, added by the integrator): always the fused form here.
    bool fused_boundary(const float* part, const float* X, const float* mix, float* Xout, unsigned* flag, unsigned rows,
                        hipStream_t s) override {
        boundary(part, X, mix, Xout, flag, rows, s);
        return true;
    }
    bool fused_boundary_rows(const float* part, const float* X, const float* mix, float* Xout, unsigned* flags,
                             unsigned rows, unsigned flag_stride, hipStream_t s) override;
    // The next reduction's TX slot for a producer that writes and publishes it (boundary_rows then only posts it).
    ProducerSlot producer_slot(unsigned rows, hipStream_t s) override;
    // Split-producer chunk frame (xport/split_frame.hpp): the same slot produced in two column parts. The payload layout is
    // SplitLayout{rows, 4096, head_cols}; the next boundary reads it with post_expand_split. Only the kernel-wait form
    // without the bracket (the default) supports it; otherwise nullptr data (the engine then runs unsplit).
    SplitSlot producer_slot_split(unsigned rows, unsigned head_cols, hipStream_t s) override;
    void split_head(unsigned rows, unsigned head_cols) override;
    // Completion point for callers that end without the head (prefill chunks, gate_residual, G3 dumps): waits for every
    // posted exchange, seals the last deferred CRC and throws if any exchange failed. Results of the call are trusted
    // only after this (argmax() calls it itself). The engine's seam has no such hook yet: proposed as
    // Exchange::complete(s), called before residual / state results are returned.
    void complete();
    void complete(hipStream_t) override { complete(); }
    [[nodiscard]] const Exchanger* exchanger() const noexcept { return xf_.get(); }
    // Attention shares this owner with Xfer TP. With communicator TP, callers
    // must retire that owner before entry and complete() + sync before exit.
    Exchanger& attention_channel(hipStream_t s) { return ensure(s); }
    void reserve_attention_bytes(std::size_t bytes) {
        if (xf_ != nullptr) throw std::logic_error("glm xfer: capacity already fixed");
        attention_bytes_ = bytes;
    }

    // Exchange row fold (xport/row_fold.hpp; STRIX_GLMX_FOLD=rows gives the module its fold slots): process-wide
    // switch for in-process A/B runs. Same bits either way.
    static void set_fold_enabled(bool on) { fold_enabled_.store(on, std::memory_order_relaxed); }
    [[nodiscard]] static bool fold_enabled() { return fold_enabled_.load(std::memory_order_relaxed); }
private:
    [[nodiscard]] ::strix::serve::PairForwardChunks chunks(unsigned rows) const { return {rows, frame_rows_}; }
    void boundary_chunk(const float* part, const float* X, const float* mix, float* Xout, unsigned* flags,
                        unsigned rows, unsigned flag_stride, hipStream_t stream, const Tag& tag);
    void boundary_rows(const float* part, const float* X, const float* mix, float* Xout, unsigned* flags,
                       unsigned rows, unsigned flag_stride, hipStream_t s);
    Exchanger& ensure(hipStream_t s);
    Exchanger& raw_channel(hipStream_t s);
    void drain_checked();
    void reduce_packed(Exchanger& x, float* p, unsigned rows, const Tag& tag);
    std::unique_ptr<dist::Transport> owned_;
    dist::Transport* transport_ = nullptr;
    std::uint32_t rank_ = 0;
    unsigned max_rows_ = 0;
    unsigned frame_rows_ = 0;
    std::size_t attention_bytes_ = 0;
    std::unique_ptr<Exchanger> xf_;
    std::uint64_t step_ = 0, layer_ = 0;
    bool packed_split_ = false;  // split the row-major pack, never the FP32 producer slot
    unsigned split_cols_ = 0;  // head columns of the split slot handed out by producer_slot_split() for the next boundary
    const float* produced_ = nullptr;  // the TX slot handed out by producer_slot() for the next boundary
    float* bracket_ = nullptr;  // [frame_rows][4][4096], allocated on first boundary()
    bool kwait_ = true, use_bracket_ = false;
    strix::xport::hip::PackedPairJoin join_;  // f32: unused (no counter, no kernel)
    bool run_ahead_ = false;
    bool recording_forward_ = false;  // inside record_forward(): the round's own calls never settle older rounds
    ForwardEpochs epochs_;
    static inline std::atomic<bool> fold_enabled_{true};
};

}  // namespace strix::glm::xfer
