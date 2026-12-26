#include "xport/selected_row_split_hip.hpp"
#include "glm/prefill/glm_pf_idx_split.hpp"
#include "strix/pair/selected_row_split.hpp"
#include "xport/transport_backend.hpp"
#include "strix/pinned_host.hpp"
// The GLM exchange module behind the engine's Exchange seam (see glm_xfer_exchange.hpp).
#include "glm_xfer_exchange.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/replicated_state.hpp"
#include "strix/pair/segmented_merge.hpp"
#include "strix/pair/argmax_status.hpp"
#include "strix/exec/step_lanes.hpp"
#include "glm_post_exchange.hpp"
#include "glm_xfer_device.hpp"
#include "strix/levers.hpp"

#include "glm/common/glm_math.hpp"

#include <chrono>
#include <cstring>
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>

#include <stdexcept>
#include <string>
#include <utility>

namespace strix::glm::xfer {

namespace {

void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("glm xfer exchange: ") + what + ": " + hipGetErrorString(e));
}

// R17 in place: p = p0 + p1 with p0 = rank 0's partial (the engine's sum2_kernel order).
__global__ void reduce_kernel(float* p, const float* peer, unsigned rank, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n) return;
    const float a = p[i], b = peer[i];
    p[i] = rank == 0 ? a + b : b + a;
}

// (value bits | id << 32) per row into the TX slot; the single block publishes it.
// A set sticky non-finite flag makes this rank's candidates the shared sentinel (local id too), so both ranks see it.
__global__ void pack_kernel(const float* value, std::uint32_t* id, const unsigned* nonfinite, std::uint64_t* tx, unsigned rows,
                            ProducerTarget t) {
    const bool bad = nonfinite != nullptr && *nonfinite != 0U;
    for (unsigned r = threadIdx.x; r < rows; r += blockDim.x) {
        tx[r] = strix::pair::argmax_pack(__builtin_bit_cast(std::uint32_t, value[r]), id[r], bad);
        if (bad) id[r] = strix::pair::kNonFiniteId;
    }
    glmx_publish(t, gridDim.x);
}

// R18 merge on both ranks, the engine's rule verbatim (shared): take the peer's when pv > v || (pv == v && pi < i);
// the non-finite sentinel is sticky.
__global__ void merge_kernel(float* value, std::uint32_t* id, const std::uint64_t* peer, unsigned rows) {
    for (unsigned r = threadIdx.x; r < rows; r += blockDim.x) {
        const float pv = __builtin_bit_cast(float, static_cast<std::uint32_t>(peer[r]));
        const auto pi = static_cast<std::uint32_t>(peer[r] >> 32U);
        if (strix::pair::argmax_take_peer(value[r], id[r], pv, pi)) {
            value[r] = pv;
            id[r] = pi;
        }
    }
}

}  // namespace

namespace {
strix::xport::ChannelOptions<GlmSeqparTraits> seqpar_options(unsigned rank, unsigned rows, hipStream_t stream) {
    strix::xport::ChannelOptions<GlmSeqparTraits> o;
    o.rank = rank;
    const auto fmt = prefill_wire_format();
    if (fmt == strix::xport::ExchangeFormat::bf16)
        o.plan ^= 0x4246313600000000ULL;  // distinct BF16 wire ABI: an FP32 or INT8 peer is refused
    else if (fmt == strix::xport::ExchangeFormat::i8b64)
        o.plan ^= 0x4938363400000000ULL;  // distinct i8b64 wire ABI: an FP32 or BF16 peer is refused
    // FP32 capacity in both settings: final hidden gathers and materialize_last stay FP32.
    o.capacity = std::max(GlmSchedule::row_bytes((rows + 1U) / 2U), std::size_t{4} * kRowF32);
    o.stream = stream;
    o.from_env();
    if (pf::index_split_requested()) o.plan ^= 0x49445853504C0002ULL;
    return o;
}
}

SeqparExchange::SeqparExchange(dist::Transport& transport, unsigned rank, unsigned max_rows, hipStream_t stream,
                             unsigned compute_streams, const std::string& qualification)
    : side_(max_rows, compute_streams), rank_(rank), max_rows_(max_rows), stream_(stream),
      channel_(transport, seqpar_options(rank, max_rows, side_.stream)) {
    if (side_.packed) {
        const bool i8 = side_.wire_fmt == strix::xport::ExchangeFormat::i8b64;
        std::printf("rank %u: glm prefill wire=%s identity=%s (layer AG/RS; final hidden fp32) "
                    "qualification=%s workspace=%zu\n",
                    rank_, strix::xport::exchange_format_name(side_.wire_fmt),
                    i8 ? "glm-pf-wire-i8b64-maxabs-v1" : "glm-pf-wire-bf16-v1",
                    qualification.c_str(), workspace_bytes(max_rows_));
    }
}

SeqparExchange::~SeqparExchange() {
    // Retire device users BEFORE Channel frees its RX slots, including after
    // an enqueue failure. A progress failure releases all flag wait packets.
    try { channel_.drain(); } catch (...) {}
    for (auto s : side_.compute) if (s) side_.retired &= hipStreamSynchronize(s) == hipSuccess;
    side_.retired &= hipStreamSynchronize(side_.stream) == hipSuccess;
    side_.retired &= hipStreamSynchronize(stream_) == hipSuccess;
    channel_.consumers_retired(side_.retired);
}

SeqparExchange::Side::Side(unsigned max_rows, unsigned compute_streams) : streams(compute_streams) {
    if (streams != 1 && streams != 2) throw std::invalid_argument("glm seqpar: compute streams must be 1 or 2");
    try {
        int least = 0, greatest = 0;
        ok(hipDeviceGetStreamPriorityRange(&least, &greatest), "seqpar priority range");
        ok(hipStreamCreateWithPriority(&stream, hipStreamNonBlocking, least), "seqpar transfer queue");
        for (unsigned i = 0; i < ready.size(); ++i) {
            if (i < streams) ok(hipStreamCreateWithFlags(&compute[i], hipStreamNonBlocking), "seqpar compute queue");
            ok(hipEventCreateWithFlags(&ready[i], hipEventDisableTiming), "seqpar ready event");
            ok(hipEventCreateWithFlags(&done[i], hipEventDisableTiming), "seqpar done event");
        }
        for (auto& e : consumed) ok(hipEventCreateWithFlags(&e, hipEventDisableTiming), "seqpar slot retirement event");
        ok(hipEventCreateWithFlags(&column, hipEventDisableTiming), "seqpar column handoff");
        // The transport writes peer rows straight into this consumer buffer.
        // Ordinary hipMalloc storage is not assumed host-coherent or CPU writable.
        ok(strix::host_pin::allocate(reinterpret_cast<void**>(&normalized_host), GlmSchedule::row_bytes(max_rows),
                         hipHostMallocMapped | hipHostMallocCoherent), "seqpar normalized buffer");
        ok(hipHostGetDevicePointer(reinterpret_cast<void**>(&normalized_dev), normalized_host, 0), "seqpar normalized alias");
        if (packed) {
            // Sized for BF16 (8192 B/row), which also holds i8b64 (4352 B/row) with room to spare.
            ok(strix::host_pin::allocate(reinterpret_cast<void**>(&wire_host), GlmSchedule::row_bytes(max_rows) / 2,
                                        hipHostMallocMapped | hipHostMallocCoherent), "seqpar packed AG images");
            ok(hipHostGetDevicePointer(reinterpret_cast<void**>(&wire_dev), wire_host, 0), "seqpar packed AG alias");
            ok(hipMalloc(reinterpret_cast<void**>(&peer_dev), GlmSchedule::row_bytes(max_rows)), "seqpar widened RS peer");
        }
    } catch (...) {
        if (wire_host) (void)strix::host_pin::release(wire_host);
        if (peer_dev) (void)hipFree(peer_dev);
        if (normalized_host) (void)strix::host_pin::release(normalized_host);
        if (column) (void)hipEventDestroy(column);
        for (auto e : consumed) if (e) (void)hipEventDestroy(e);
        for (auto e : ready) if (e) (void)hipEventDestroy(e);
        for (auto e : done) if (e) (void)hipEventDestroy(e);
        for (auto s : compute) if (s) (void)hipStreamDestroy(s);
        if (stream) (void)hipStreamDestroy(stream);
        throw;
    }
}
SeqparExchange::Side::~Side() {
    // Consumers may still be queued during exception unwinding. Channel's
    // failure path releases RX flags before its owner and slots are destroyed;
    // normal execution joins and synchronizes the compute queues before exit.
    for (auto s : compute) if (s) (void)hipStreamSynchronize(s);
    if (stream) (void)hipStreamSynchronize(stream);
    if (wire_host && retired) (void)strix::host_pin::release(wire_host);
    if (peer_dev && retired) (void)hipFree(peer_dev);
    if (normalized_host && retired) (void)strix::host_pin::release(normalized_host);
    if (column) (void)hipEventDestroy(column);
    for (auto e : consumed) if (e) (void)hipEventDestroy(e);
    for (auto e : ready) if (e) (void)hipEventDestroy(e);
    for (auto e : done) if (e) (void)hipEventDestroy(e);
    for (auto s : compute) if (s) (void)hipStreamDestroy(s);
    if (stream) (void)hipStreamDestroy(stream);
}

void SeqparExchange::column_begin(unsigned lane) {
    if (column_recorded_) ok(hipStreamWaitEvent(compute(lane), side_.column, 0), "seqpar shared column scratch");
}
void SeqparExchange::column_end(unsigned lane) {
    ok(hipEventRecord(side_.column, compute(lane)), "seqpar column complete");
    column_recorded_ = true;
}
void SeqparExchange::begin_wire() {
    if (!side_.packed) return;
    // Normally idle here (the previous range ended with its exit sync); a range that threw may still have side work.
    if (hipStreamQuery(side_.stream) != hipSuccess) ok(hipStreamSynchronize(side_.stream), "seqpar packed wire entry");
    *side_.invalid.host() = 0U;
}
void SeqparExchange::wire_verdict() {
    if (!side_.packed) return;
    // Every side-queue pack / round precedes a done event the engine stream joined, so after the caller's exit sync
    // the query succeeds and no extra synchronization is paid.
    if (hipStreamQuery(side_.stream) != hipSuccess) ok(hipStreamSynchronize(side_.stream), "seqpar packed verdict");
    const auto invalid = std::exchange(*side_.invalid.host(), 0U);
    if (invalid != 0U)
        throw std::runtime_error(std::string("glm seqpar: ") + strix::xport::exchange_format_name(side_.wire_fmt) +
                                 " wire carried an invalid value (" + std::to_string(invalid) +
                                 " lanes); this prefill is discarded");
}
void SeqparExchange::join() {
    for (unsigned lane = 0; lane < 2; ++lane) {
        if (pending_[lane] || holding_[lane]) throw std::logic_error("glm seqpar: join with unretired exchange");
        ok(hipEventRecord(side_.ready[lane], compute(lane)), "seqpar compute tail");
        ok(hipStreamWaitEvent(stream_, side_.ready[lane], 0), "seqpar compute join");
    }
}
void SeqparExchange::produce(unsigned lane, hipStream_t producer) {
    if (lane >= pending_.size() || pending_[lane] || holding_[lane]) throw std::logic_error("glm seqpar: busy lane");
    const auto slot = static_cast<unsigned>(channel_.sent() % channel_.options().depth);
    // The CPU progress owner cannot reuse an RS slot until the actual mHC
    // consumer has retired. Gate producer publication, not just the next GPU read.
    if (slot_live_[slot]) throw std::logic_error("glm seqpar: missing RS consumer retirement");
    if (slot_recorded_[slot])
        ok(hipStreamWaitEvent(side_.stream, side_.consumed[slot], 0), "seqpar slot reuse");
    slot_[lane] = slot;
    ok(hipEventRecord(side_.ready[lane], producer), "seqpar producer ready");
    ok(hipStreamWaitEvent(side_.stream, side_.ready[lane], 0), "seqpar producer wait");
}
void SeqparExchange::produced(unsigned lane) {
    ok(hipEventRecord(side_.done[lane], side_.stream), "seqpar consumer ready");
    pending_[lane] = true;
}
void SeqparExchange::finish(unsigned lane, hipStream_t consumer) {
    if (lane >= pending_.size() || !pending_[lane]) throw std::logic_error("glm seqpar: idle lane");
    ok(hipStreamWaitEvent(consumer, side_.done[lane], 0), "seqpar first consumer");
    pending_[lane] = false;
}
const float* SeqparExchange::finish_reduce_scatter(unsigned lane, hipStream_t consumer) {
    if (lane >= reduction_.size() || !reduction_[lane]) throw std::logic_error("glm seqpar: expected RS");
    finish(lane, consumer);
    holding_[lane] = true;
    return peer_[lane];
}
void SeqparExchange::release_reduce_scatter(unsigned lane, hipStream_t consumer) {
    if (lane >= holding_.size() || !holding_[lane]) throw std::logic_error("glm seqpar: no RS consumer");
    ok(hipEventRecord(side_.consumed[slot_[lane]], consumer), "seqpar mHC consumed peer");
    slot_live_[slot_[lane]] = false;
    slot_recorded_[slot_[lane]] = true;
    holding_[lane] = reduction_[lane] = false;
}

std::size_t SeqparExchange::workspace_bytes(unsigned max_rows) {
    const auto o = seqpar_options(0, max_rows, nullptr);
    return seqpar_workspace_bytes(max_rows, o.depth, o.capacity, prefill_wire_format() != strix::xport::ExchangeFormat::f32);
}

void SeqparExchange::start_reduce_scatter(float* partial, SeqparRows tile, unsigned lane, hipStream_t producer) {
    if (tile.first > max_rows_ || tile.count > max_rows_ - tile.first) throw std::invalid_argument("glm seqpar: capacity");
    const auto peer_rows = seqpar_owner(tile, 1U - rank_);
    produce(lane, producer);
    const Tag tag{Kind::shard_partial, static_cast<std::uint32_t>(site_ % 90U), site_ / 90U};
    if (side_.packed) {
        using namespace strix::xport;
        const auto fmt = side_.wire_fmt;
        const auto own = seqpar_owner(tile, rank_);
        const std::size_t own_elems = std::size_t{own.count} * kHidden;
        // Peer rows: packed from the partial straight into the TX slot (the pack's last block publishes).
        hip::send_packed(channel_, fmt, partial + peer_rows.elements(),
                         std::size_t{peer_rows.count} * kHidden, tag, side_.invalid.device());
        // Own rows never travel. Each row is summed only by its owner; rounding the local term in place makes that
        // sum independent of which rank owns the row (and of the tile layout): always widen(pack(r0)) + widen(pack(r1)).
        // Peer rows of `partial` are never read again locally, so only the owner half is touched.
        if (exchange_block_bits(fmt) == 0) {
            ok(hip::enqueue_round<ExchangeFormat::bf16>(side_.stream, partial + own.elements(), own_elems,
                                                        side_.invalid.device()), "seqpar RS local round");
        } else {
            auto* own_wire = reinterpret_cast<std::byte*>(side_.wire_dev) + exchange_segment_bytes(fmt, own.elements());
            ok(hip::enqueue_pack(fmt, side_.stream,
                                 {own_wire, partial + own.elements(), own_elems, side_.invalid.device(), {}}),
               "seqpar RS local pack");
            ok(hip::enqueue_widen(fmt, side_.stream, own_wire, partial + own.elements(), own_elems),
               "seqpar RS local widen");
        }
        auto* out = side_.peer_dev + own.elements();
        ok(hip::enqueue_widen(fmt, side_.stream, channel_.recv(), out, own_elems), "seqpar RS peer widen");
        peer_[lane] = out;
    } else {
        channel_.send_copy(partial + peer_rows.elements(), peer_rows.bytes(), tag);
        // Only the low-priority transfer queue waits. The owner mHC will add the
        // rank partials on load; no polling or standalone reduction kernel here.
        peer_[lane] = static_cast<const float*>(channel_.recv());
    }
    reduction_[lane] = slot_live_[slot_[lane]] = true;
    produced(lane);
    ++site_;
}

void SeqparExchange::start_gather(float* normalized, SeqparRows tile, unsigned lane, hipStream_t producer,
                                  pair::NormImage image) {
    start_gather(normalized, tile, lane, producer,
                 image == pair::NormImage::bf16 ? strix::xport::ExchangeFormat::bf16 : strix::xport::ExchangeFormat::f32);
}

void SeqparExchange::start_gather(float* normalized, SeqparRows tile, unsigned lane, hipStream_t producer,
                                  strix::xport::ExchangeFormat format) {
    if (tile.first > max_rows_ || tile.count > max_rows_ - tile.first) throw std::invalid_argument("glm seqpar: capacity");
    if (normalized != side_.normalized_dev) throw std::invalid_argument("glm seqpar: AG needs coherent consumer buffer");
    if (format != strix::xport::ExchangeFormat::f32 && format != side_.wire_fmt)
        throw std::logic_error("glm seqpar: packed gather format does not match configured wire");
    const auto own = seqpar_owner(tile, rank_), peer_rows = seqpar_owner(tile, 1U - rank_);
    const Tag tag{Kind::gather, static_cast<std::uint32_t>(site_ % 90U), site_ / 90U};
    produce(lane, producer);
    if (format != strix::xport::ExchangeFormat::f32) {
        using namespace strix::xport;
        auto* own_dev = reinterpret_cast<std::byte*>(side_.wire_dev) + exchange_segment_bytes(format, own.elements());
        auto* own_host = reinterpret_cast<std::byte*>(side_.wire_host) + exchange_segment_bytes(format, own.elements());
        auto* peer_host = reinterpret_cast<std::byte*>(side_.wire_host) + exchange_segment_bytes(format, peer_rows.elements());
        auto* tile_dev = reinterpret_cast<std::byte*>(side_.wire_dev) + exchange_segment_bytes(format, tile.elements());
        ok(hip::enqueue_pack(format, side_.stream,
                             {own_dev, normalized + own.elements(), std::size_t{own.count} * kHidden,
                              side_.invalid.device(), {}}), "seqpar AG pack");
        channel_.exchange_host(own_host, peer_host, exchange_payload_bytes(format, own.count, kHidden),
                               tag, SeqparChannel::HostOrdering::stream);
        // Owner and peer rows both widen from their wire images: both ranks project the same full-row image.
        ok(hip::enqueue_widen(format, side_.stream, tile_dev, normalized + tile.elements(),
                              std::size_t{tile.count} * kHidden), "seqpar AG widen");
    } else {
        channel_.exchange_host(side_.normalized_host + own.elements(), side_.normalized_host + peer_rows.elements(), own.bytes(),
                               tag, SeqparChannel::HostOrdering::stream);
    }
    produced(lane);
    ++site_;
}

void SeqparExchange::gather_index_rows(unsigned lane, std::uint32_t* tokens, std::uint32_t* counts,
                                      unsigned rows, unsigned width, unsigned origin, unsigned capacity, hipStream_t producer) {
    if (rows > max_rows_) throw std::invalid_argument("glm index split: capacity");
    const auto columns = static_cast<unsigned>(strix::pair::selected_row_wire_width(width, std::uint64_t{origin} + rows));
    const auto plan = strix::pair::selected_row_split(rows, rank_, columns);
    const auto exchange = [&]<class Wire>() {
        const auto bytes = plan.wire_elements() * sizeof(Wire);
        if (bytes > channel_.options().capacity) throw std::invalid_argument("glm index split: wire capacity");
        produce(lane, producer);
        auto* tx = static_cast<Wire*>(channel_.tx());
        strix::pair::selected_rows_pack_kernel<Wire><<<static_cast<unsigned>((plan.wire_elements() + 255U) / 256U), 256, 0, side_.stream>>>(
            tx, tokens, counts, plan.first, plan.count, plan.wire_rows, columns, width);
        ok(hipGetLastError(), "index split pack");
        channel_.send(bytes, Tag{Kind::gather, 0xFFFFFFFEU, site_++}, Publish::kernel);
        const auto* peer = static_cast<const Wire*>(channel_.recv());
        if (plan.peer_count != 0) {
            strix::pair::selected_rows_unpack_kernel<Wire><<<static_cast<unsigned>((std::size_t{plan.peer_count} * columns + 255U) / 256U), 256, 0, side_.stream>>>(
                peer, tokens, counts, plan.peer_first, plan.peer_count, plan.wire_rows, columns, width, origin, capacity);
            ok(hipGetLastError(), "index split unpack");
        }
        produced(lane);
        // Caller queues independent local attention before finish() inserts the RX dependency.
    };
    if (strix::pair::selected_row_wire_u16(capacity)) exchange.template operator()<std::uint16_t>();
    else exchange.template operator()<std::uint32_t>();
}

void SeqparExchange::materialize_last(float* residual, unsigned rows) {
    (void)seqpar_rows(rows, rank_);
    const unsigned source = seqpar_last_source(rows, rank_);
    produce(0, stream_);
    channel_.send_copy(residual + std::size_t{source} * 4U * 4096U, 4U * kRowF32, Tag{Kind::gather, 0xFFFFFFFFU, site_});
    const auto* peer = channel_.recv();
    if (rank_ == 0)
        ok(hipMemcpyAsync(residual + std::size_t{rows - 1U} * 4U * 4096U, peer, 4U * kRowF32,
                          hipMemcpyDeviceToDevice, side_.stream), "seqpar final residual");
    produced(0);
    finish(0, stream_);
}

namespace {
void boundary_form(bool& kwait, bool& bracket) {
    const char* v = ::strix::levers::raw("STRIX_GLMX_BOUNDARY");
    // Default kw: measured token level (N = 1 / 8) kw 16.35 / 22.36 ms vs kw-br 16.50 / 22.41 ms; the separate bracket kernel
    // costs +0.20 / +0.49 ms/token locally (slower rank; 90 extra launches) and its overlap inside the wire window does
    // not pay it back (design notes).
    const std::string f = v == nullptr || *v == '\0' ? "kw" : v;
    if (f != "kw-br" && f != "kw" && f != "br" && f != "plain") throw std::invalid_argument("STRIX_GLMX_BOUNDARY must be kw-br, kw, br or plain");
    kwait = f == "kw-br" || f == "kw";
    bracket = f == "kw-br" || f == "br";
}
}  // namespace

XferExchange::XferExchange(dist::Transport& transport, std::uint32_t rank, unsigned max_rows)
    : transport_(&transport), rank_(rank), max_rows_(max_rows),
      frame_rows_(::strix::serve::pair_forward_frame_rows(max_rows, kRowF32)) {
    boundary_form(kwait_, use_bracket_);
}
XferExchange::XferExchange(std::unique_ptr<dist::Transport> transport, std::uint32_t rank, unsigned max_rows)
    : owned_(std::move(transport)), transport_(owned_.get()), rank_(rank), max_rows_(max_rows),
      frame_rows_(::strix::serve::pair_forward_frame_rows(max_rows, kRowF32)) {
    boundary_form(kwait_, use_bracket_);
}
XferExchange::~XferExchange() {
    // Not a completion point (destructors cannot report): callers trust results only after complete() / argmax().
    // A failure that was never checked is still printed so it cannot vanish silently.
    if (xf_ != nullptr) {
        try {
            xf_->drain();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "glm xfer exchange: unchecked exchange failure at destruction: %s\n", e.what());
        }
    }
    if (bracket_ != nullptr) (void)hipFree(bracket_);
}

// Waits for every posted exchange, then gives the verdicts that need them complete: the channel's own (identity, size,
// CRC seal) and, for a packed wire, the invalid-value counter of the pack kernels (all retired before the last message
// of the step was published on the ordered stream).
void XferExchange::drain_checked() {
    if (xf_ == nullptr) return;
    xf_->drain();
    join_.settle(step_);
}

void XferExchange::complete() {
    drain_checked();
    // The drain covered every round in flight; a drain that throws leaves them in the ledger (the failure is sticky).
    ::strix::serve::retire_pair_forward(epochs_, [](const ForwardEpochs::Epoch&) {});
}

void XferExchange::bind_wire(const strix::xport::PairWire& wire) {
    if (xf_ != nullptr) throw std::logic_error("glm xfer exchange: wire format already fixed");
    static_assert(kHidden % strix::dist::block_partials::kValues == 0);  // every row is whole scale groups
    join_ = strix::xport::hip::PackedPairJoin("glm", wire.format);
    if (wire.packed())
        std::fprintf(stderr, "glm xfer exchange rank %u: decode joins in %s (%s)\n", rank_, wire.name(), wire.identity.c_str());
}

void XferExchange::bind_run_ahead(bool on) {
    if (xf_ != nullptr) throw std::logic_error("glm xfer exchange: round retirement already fixed");
    run_ahead_ = on;
}

// The round `epoch` is complete on the progress thread once at most the rounds launched after it are outstanding
// (rounds complete in launch order). Never waits for a newer round.
void XferExchange::harvest_forward(const ForwardEpochs::Epoch& epoch) {
    if (xf_ == nullptr) throw std::logic_error("glm xfer exchange: round harvested without a channel");
    const auto newer = static_cast<unsigned>(epochs_.launched() - epoch.id - 1U);
    const auto deadline = std::chrono::steady_clock::now() + xf_->options().timeout;
    while (xf_->replay_outstanding() > newer) {
        xf_->check();
        if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("glm xfer exchange: round of step " + std::to_string(epoch.token) +
                                     " not complete within the timeout");
        _mm_pause();
    }
    xf_->check();
}

void XferExchange::launch_forward() {
    ++step_;
    layer_ = 0;
}

void XferExchange::settle_forward() {
    while (epochs_.in_flight() > 1U)
        ::strix::serve::retire_oldest_pair_forward(epochs_, [&](const ForwardEpochs::Epoch& epoch) { harvest_forward(epoch); });
}

void XferExchange::check_forward() {
    if (xf_ == nullptr) return;
    xf_->check();
    join_.settle(step_ == 0 ? 0 : step_ - 1U);
}

// Every eager entry: rounds retired late are verified before work that is not a recorded round.
Exchanger& XferExchange::ensure(hipStream_t s) {
    Exchanger& x = raw_channel(s);
    if (!recording_forward_ && epochs_.in_flight() != 0) complete();
    return x;
}

Exchanger& XferExchange::raw_channel(hipStream_t s) {
    if (xf_ == nullptr) {
        Options o;
        o.rank = rank_;
        o.capacity = std::max(GlmSchedule::row_bytes(frame_rows_), attention_bytes_);
        o.stream = s;
        o.from_env();
        o.replicated_state_check = strix::envcfg::flag(pair::kReplicatedStateEnv, false, strix::EnvFlagMatch::exact);
        xf_ = std::make_unique<Exchanger>(*transport_, o);
    } else if (xf_->options().stream != s) {
        throw std::logic_error("glm xfer exchange: every call must use the stream of the first one");
    }
    return *xf_;
}

void XferExchange::reduce(float* p, unsigned rows, hipStream_t s) {
    if (rows == 0 || rows > max_rows_) throw std::invalid_argument("glm xfer exchange: rows");
    Exchanger& x = ensure(s);
    strix::xport::TransportBackend<Exchanger> backend(x);
    static_assert(strix::xport::Backend<decltype(backend)>);
    const Tag tag{layer_ % 2 == 0 ? Kind::attn_sum : Kind::ffn_sum, static_cast<std::uint32_t>(layer_ / 2), step_};
    if (join_.packed()) {
        reduce_packed(x, p, rows, tag);
        x.verify_replicated_device_state(p, GlmSchedule::row_bytes(rows), Tag{Kind::control, tag.layer, tag.step});
        ++layer_;
        return;
    }
    chunks(rows).each([&](unsigned first, unsigned count) {
        auto* local = p + std::size_t{first} * kHidden;
        const std::size_t bytes = GlmSchedule::row_bytes(count);
        const auto ticket = backend.post_copy(tag, local, bytes);
        strix::xport::finish_half_sum(backend, ticket, s, [&](auto received) {
            const auto* peer = static_cast<const float*>(received.remote);
            const std::size_t n = bytes / sizeof(float);
            reduce_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(local, peer, rank_, n);
            ok(hipGetLastError(), "reduce");
        });
    });
    x.verify_replicated_device_state(p, GlmSchedule::row_bytes(rows), Tag{Kind::control, tag.layer, tag.step});
    ++layer_;
}

// R17 on a packed wire: the partial is packed into the TX slot, and the join writes
// widen(rank 0's wire) + widen(rank 1's wire) over it, rank 0 first on both ranks. This rank's own operand is its
// packed TX slot, so both ranks hold the same sum. Same messages, tags and chunking as the FP32 path.
void XferExchange::reduce_packed(Exchanger& x, float* p, unsigned rows, const Tag& tag) {
    chunks(rows).each([&](unsigned first, unsigned count) {
        auto* local = p + std::size_t{first} * kHidden;
        const auto plan = join_.plan(x, count, kHidden);
        join_.send(x, plan, local, tag, fold_enabled());
        join_.join(x, plan, local, nullptr);
    });
}

void XferExchange::boundary(const float* part, const float* X, const float* mix, float* Xout, unsigned* flag, unsigned rows,
                            hipStream_t s) {
    boundary_rows(part, X, mix, Xout, flag, rows, 0, s);
}

bool XferExchange::fused_boundary_rows(const float* part, const float* X, const float* mix, float* Xout, unsigned* flags,
                                       unsigned rows, unsigned flag_stride, hipStream_t s) {
    boundary_rows(part, X, mix, Xout, flags, rows, flag_stride, s);
    return true;
}

XferExchange::ProducerSlot XferExchange::producer_slot(unsigned rows, hipStream_t s) {
    // Packed wires fall back to exchange_pack_kernel (PackedPairJoin::send) until the producer seam carries
    // a void* wire slot + invalid counter (returning a float* slot would overflow a 16-bit/block TX buffer).
    if (rows == 0 || rows > frame_rows_ || join_.packed()) return {};
    Exchanger& x = ensure(s);
    const auto t = x.producer_target();
    auto* data = static_cast<float*>(x.tx());
    produced_ = data;
    return {data, t};
}

XferExchange::SplitSlot XferExchange::producer_slot_split(unsigned rows, unsigned head_cols, hipStream_t s) {
    if (rows < 2 || rows > frame_rows_ || head_cols == 0 || head_cols >= 4096U || !kwait_ || use_bracket_ || join_.packed())
        return {};
    Exchanger& x = ensure(s);
    const auto h = x.head_target();
    const auto t = x.producer_target();
    auto* data = static_cast<float*>(x.tx());
    produced_ = data;
    split_cols_ = head_cols;
    return {data, h, t};
}

// Host call between the head producer's launch and the tail producer's launch: the head (rows x head_cols floats) is
// published by its producer's last block; the progress thread moves it while the tail is computed.
void XferExchange::split_head(unsigned rows, unsigned head_cols) {
    if (xf_ == nullptr || split_cols_ != head_cols) throw std::logic_error("glm xfer exchange: split_head without producer_slot_split");
    xf_->split_head(std::size_t{rows} * head_cols * sizeof(float), Publish::producer);
}

void XferExchange::boundary_rows(const float* part, const float* X, const float* mix, float* Xout, unsigned* flag,
                                  unsigned rows, unsigned flag_stride, hipStream_t s) {
    if (rows == 0 || rows > max_rows_) throw std::invalid_argument("glm xfer exchange: rows");
    const Tag tag{layer_ % 2 == 0 ? Kind::attn_sum : Kind::ffn_sum, static_cast<std::uint32_t>(layer_ / 2), step_};
    if (rows > frame_rows_ && produced_) throw std::logic_error("glm xfer exchange: chunked boundary needs a full local partial");
    chunks(rows).each([&](unsigned first, unsigned count) {
        const auto offset = std::size_t{first} * kHidden;
        boundary_chunk(part + offset, X + offset * kHc, mix + std::size_t{first} * kHcMix, Xout + offset * kHc,
                       flag ? flag + std::size_t{first} * flag_stride : nullptr, count, flag_stride, s, tag);
    });
    xf_->verify_replicated_device_state(Xout, GlmSchedule::row_bytes(rows) * kHc,
                                        Tag{Kind::control, tag.layer, tag.step});
    ++layer_;
}

void XferExchange::boundary_chunk(const float* part, const float* X, const float* mix, float* Xout, unsigned* flag,
                                  unsigned rows, unsigned flag_stride, hipStream_t s, const Tag& tag) {
    Exchanger& x = ensure(s);
    const std::size_t bytes = GlmSchedule::row_bytes(rows);
    strix::xport::TransportBackend<Exchanger> backend(x);
    // A partial produced in the slot of producer_slot() is already written and published by its last kernel.
    const bool produced = produced_ != nullptr && part == produced_;
    if (produced_ != nullptr && !produced) throw std::logic_error("glm xfer exchange: producer slot taken but not used by the next boundary");
    produced_ = nullptr;
    const bool split = split_cols_ != 0;
    if (split && !produced) throw std::logic_error("glm xfer exchange: split slot taken but not used by the next boundary");
    split_cols_ = 0;
    if (join_.packed()) {
        if (produced || split) throw std::logic_error("glm xfer exchange: packed wire does not support producer slots");
        const auto plan = join_.plan(x, rows, kHidden);
        // Keep post_expand_packed row-major. The pack publishes a whole-row prefix while
        // packing the tail. The column-split FP32 producer above would reorder the payload.
        join_.send(x, plan, part, tag, fold_enabled(), packed_split_ ? rows : 0);
        if (use_bracket_) {
            if (bracket_ == nullptr) ok(hipMalloc(reinterpret_cast<void**>(&bracket_), GlmSchedule::row_bytes(frame_rows_) * kHc), "bracket");
            hc_bracket(X, mix, bracket_, rows, s);  // inside the wire window
        }
        const auto o = join_.receive(x, plan, kwait_);
        const float* in = use_bracket_ ? bracket_ : X;
        if (o.rank1 == nullptr) {  // folded FP32 slot (already rank 0 + rank 1)
            RxView fv = kwait_ ? o.view : RxView{};
            if (kwait_) fv.payload = o.rank0;
            const float* peer = kwait_ ? nullptr : static_cast<const float*>(o.rank0);
            if (use_bracket_) post_expand_bracket(in, mix, nullptr, peer, fv, rank_, Xout, flag, rows, s, flag_stride);
            else post_expand(in, mix, nullptr, peer, fv, rank_, Xout, flag, rows, s, flag_stride);
        } else if (o.format == strix::xport::ExchangeFormat::f32) {  // plan fell back to f32 for this chunk
            const auto* local = static_cast<const float*>(rank_ == 0 ? o.rank0 : o.rank1);
            const auto* peer = kwait_ ? nullptr : static_cast<const float*>(rank_ == 0 ? o.rank1 : o.rank0);
            const RxView v = kwait_ ? o.view : RxView{};
            if (use_bracket_) post_expand_bracket(in, mix, local, peer, v, rank_, Xout, flag, rows, s, flag_stride);
            else post_expand(in, mix, local, peer, v, rank_, Xout, flag, rows, s, flag_stride);
        } else {
            const RxView v = kwait_ ? o.view : RxView{};
            if (use_bracket_) post_expand_packed_bracket(o.format, in, mix, o.rank0, o.rank1, v, Xout, flag, rows, s, flag_stride);
            else post_expand_packed(o.format, in, mix, o.rank0, o.rank1, v, Xout, flag, rows, s, flag_stride);
        }
        return;
    }
    // STRIX_GLMX_FOLD=N (xport row fold): boundaries of at most N rows have their pair sum (R17, rank 0's partial
    // first) computed by the exchange progress thread; post_expand then reads one folded slot. Same bits.
    if (fold_enabled() && x.can_fold(bytes)) x.fold_next(strix::xport::RowFold::sum_f32);
    const auto ticket = backend.post_half_sum(tag, bytes, part, produced, Publish::producer);
    if (use_bracket_) {
        if (bracket_ == nullptr) ok(hipMalloc(reinterpret_cast<void**>(&bracket_), GlmSchedule::row_bytes(frame_rows_) * kHc), "bracket");
        hc_bracket(X, mix, bracket_, rows, s);  // inside the wire window
    }
    const RxView none{};
    if (kwait_) {
        RxView v = backend.wait_view(ticket, s);
        const float* local = part;
        if (const void* folded = x.last_folded()) {  // the kernel reads the folded slot after its wait (local == nullptr)
            v.payload = folded;
            local = nullptr;
        }
        if (use_bracket_) post_expand_bracket(bracket_, mix, local, nullptr, v, rank_, Xout, flag, rows, s, flag_stride);
        else if (split) post_expand_split(X, mix, local, nullptr, v, rank_, Xout, flag, rows, s, flag_stride);
        else post_expand(X, mix, local, nullptr, v, rank_, Xout, flag, rows, s, flag_stride);
    } else {
        if (split) throw std::logic_error("glm xfer exchange: split payload needs the kernel-wait form");
        const auto* peer = static_cast<const float*>(backend.wait(ticket, s).remote);
        const float* local = part;
        if (const void* folded = x.last_folded()) {
            peer = static_cast<const float*>(folded);
            local = nullptr;
        }
        if (use_bracket_) post_expand_bracket(bracket_, mix, local, peer, none, rank_, Xout, flag, rows, s, flag_stride);
        else post_expand(X, mix, local, peer, none, rank_, Xout, flag, rows, s, flag_stride);
    }
    backend.release(ticket, s);
}

void XferExchange::merge(MergeRow* rows, unsigned n, MergeCtl& ctl, hipStream_t s) {
    merge_batch({rows, n}, {&ctl, 1}, {&n, 1}, s);
}

void XferExchange::merge_batch(std::span<MergeRow> rows, std::span<MergeCtl> controls,
                               std::span<const unsigned> ends, hipStream_t s) {
    if (rows.size() > max_rows_) throw std::invalid_argument("glm xfer exchange: merge rows");
    const auto exchange = [&](std::span<const std::byte> mine, std::span<std::byte> peer) {
        // Host control shares the channel and its integrity checks with the activation reductions.
        ensure(s).exchange_control(mine, peer, Tag{Kind::control, static_cast<std::uint32_t>(layer_ / 2), step_});
    };
    const auto merge = [&](auto mine, auto& ctl, auto peer, const auto& pc) {
        spec::merge_rank_order(mine, ctl, peer, pc, rank_);
    };
    pair::exchange_segmented_merge(rows, controls, ends, exchange, merge);
    ++step_;
    layer_ = 0;
}

bool XferExchange::prepare_run_ahead(hipStream_t s) {
    return !use_bracket_ && ensure(s).options().run_ahead_jobs != 0U;
}

std::optional<unsigned> XferExchange::forward_replay_phase(hipStream_t s) {
    if ((use_bracket_ && bracket_ == nullptr) || layer_ != 0 || produced_ != nullptr || split_cols_ != 0)
        return std::nullopt;
    auto& x = raw_channel(s);  // not an eager entry: a round retired late stays in flight while the next one launches
    if (!x.supports_replay()) return std::nullopt;
    return x.replay_phase();
}

void XferExchange::argmax(float* value, std::uint32_t* id, const unsigned* nonfinite, unsigned rows, hipStream_t s) {
    enqueue_argmax(value, id, nonfinite, rows, s);
    retire_forward();
}

void XferExchange::enqueue_argmax(float* value, std::uint32_t* id, const unsigned* nonfinite, unsigned rows, hipStream_t s) {
    if (rows == 0 || rows > max_rows_) throw std::invalid_argument("glm xfer exchange: rows");
    Exchanger& x = ensure(s);
    auto* tx = static_cast<std::uint64_t*>(x.tx());
    pack_kernel<<<1, 64, 0, s>>>(value, id, nonfinite, tx, rows, x.producer_target());
    ok(hipGetLastError(), "argmax pack");
    x.send(std::size_t{rows} * 8, Tag{Kind::argmax, GlmSchedule::kLayers, step_}, Publish::producer);
    const auto* peer = static_cast<const std::uint64_t*>(x.recv());
    merge_kernel<<<1, 64, 0, s>>>(value, id, peer, rows);
    ok(hipGetLastError(), "argmax merge");
}

XferExchange::VerifyFrame XferExchange::verify_frame(hipStream_t stream) {
    auto& channel = ensure(stream);
    return {static_cast<std::byte*>(channel.tx()), channel.producer_target()};
}

const std::byte* XferExchange::exchange_verify(std::size_t bytes, hipStream_t stream) {
    auto& channel = ensure(stream);
    channel.send(bytes, Tag{Kind::control, static_cast<std::uint32_t>(layer_ / 2), step_}, Publish::producer);
    return static_cast<const std::byte*>(channel.recv());
}

void XferExchange::retire_forward() {
    complete();  // every exchange of the step checked (identity, size, CRC) before use
    ++step_;
    layer_ = 0;
}

}  // namespace strix::glm::xfer
