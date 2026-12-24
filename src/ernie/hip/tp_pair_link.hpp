#pragma once
// ERNIE tensor-parallel pair: the resident rank with its pair gather, as the native rank and the HTTP server open it.
// Order (both ranks): open the pair link, agree the layout (strix/pair/rank_layout.hpp) before any weight loads, load
// the rank's halves with the gather bound late, then bind the pair gather on the opened link.
#include "ernie/hip/tp_rank.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/env_flags.hpp"
#include "strix/ernie/pair_session.hpp"
#include "strix/pair/link.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "xport/tp_gather_hip.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::ernie::device {

// The gather callback of a TpRank, bound once the pair transport is open (after the load).
struct LateGather {
    xport::tp_gather::HipPairGather* gather = nullptr;
    static void fn(void* ctx, void* stream, void* slots, std::size_t slot_bytes, std::size_t bytes) {
        auto* self = static_cast<LateGather*>(ctx);
        if (self->gather == nullptr) throw std::logic_error("ernie tp: gather before the pair transport opened");
        xport::tp_gather::HipPairGather::Link::fn(&self->gather->link(), stream, slots, slot_bytes, bytes);
    }
    static void hint(void* ctx, std::size_t next_bytes) noexcept {
        auto* self = static_cast<LateGather*>(ctx);
        if (self->gather != nullptr) self->gather->set_next_direct_hint(next_bytes);
    }
};

// Both ranks size their join buffers and prompt steps by the same row bound (TpRank::prefill_rows_from_env): one control
// word right after the gather binds refuses a pair whose ranks set different values.
inline void agree_tp_prefill_rows(xport::tp_gather::HipPairGather& gather, std::uint64_t& control, unsigned rows) {
    std::uint64_t mine = rows, peer = 0;
    gather.exchange_control(&mine, &peer, sizeof(mine), control++);
    if (mine != peer)
        throw std::invalid_argument("ERNIE TP: the ranks set different STRIX_ERNIE_TP_PREFILL_ROWS (" +
                                    std::to_string(mine) + " and " + std::to_string(peer) + ")");
}

// The pair link of the tensor layout: STRIX_TP_TRANSPORT names a transport of its own, else the ERNIE pair link.
[[nodiscard]] inline dist::OpenedTransport open_tp_link(unsigned rank, std::uint16_t port) {
    const char* transport = envcfg::text("STRIX_TP_TRANSPORT");
    return transport ? dist::open_pair(transport, rank) : ::strix::pair::open_device_link(rank, "ERNIE", port);
}

// One rank of a pair that both ranks launched as tensor-parallel (the served route: the layout is an option both
// ranks pass, so a peer that declines it is a launch error, not a fallback).
class TpPairRank {
public:
    // drafter: this rank binds the DSpark tensors (rank kTpDrafterRank with a model drafter).
    TpPairRank(const pair::Settings& settings, pair::RankOptions offer, bool drafter) {
        check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "tp stream");
        try {
            auto opened = open_tp_link(settings.rank, settings.port);
            offer.layout = pair::RankLayout::tensor;
            offer.channel = pair::tp_channel_requested(opened.direct != nullptr);
            plan_ = pair::agree_rank_layout(*opened.host, settings.rank, offer);
            if (plan_.layout != pair::RankLayout::tensor) throw std::runtime_error("ernie tp: the pair did not agree the tensor layout");
            receipt_ = opened.receipt;
            const unsigned prefill_rows = TpRank::prefill_rows_from_env();
            rank_ = std::make_unique<TpRank>(settings.rank, settings.model, settings.context,
                                             ::strix::pair::GatherFn{&late_, &LateGather::fn, &LateGather::hint}, stream_, drafter,
                                             plan_.wide_prefill, plan_.split_head, settings.prompt_e4m3_f16, prefill_rows,
                                             settings.decoded_tile, settings.index_bf16, settings.schedule,
                                             settings.product.is_turbo());
            gather_ = std::make_unique<xport::tp_gather::HipPairGather>(
                std::move(opened), settings.rank, TpRank::gather_bytes(plan_.wide_prefill, prefill_rows), stream_,
                plan_.channel);
            late_.gather = gather_.get();
            agree_tp_prefill_rows(*gather_, control_, prefill_rows);
        } catch (...) {
            close();
            throw;
        }
    }
    TpPairRank(const TpPairRank&) = delete;
    TpPairRank& operator=(const TpPairRank&) = delete;
    ~TpPairRank() { close(); }

    [[nodiscard]] TpRank& rank() { return *rank_; }
    [[nodiscard]] const pair::RankOptions& plan() const { return plan_; }
    [[nodiscard]] const std::string& transport_receipt() const { return receipt_; }
    [[nodiscard]] dist::Transport& host() { return gather_->host_transport(); }
    [[nodiscard]] auto route() { return ::strix::pair::gather_route_name(gather_->link().route()); }
    // One control sequence for every host message of the pair: the rounds of both ranks advance it in lockstep.
    [[nodiscard]] spec::pair_round::Exchange exchange() {
        return [this](const std::uint8_t* mine, std::uint8_t* peer) {
            gather_->exchange_control(mine, peer, spec::pair_round::kMessageBytes, control_++);
        };
    }

private:
    void close() {
        late_.gather = nullptr;
        gather_.reset();
        rank_.reset();
        if (stream_) (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }

    hipStream_t stream_ = nullptr;
    LateGather late_;
    pair::RankOptions plan_;
    std::string receipt_;
    std::unique_ptr<TpRank> rank_;
    std::unique_ptr<xport::tp_gather::HipPairGather> gather_;
    std::uint64_t control_ = std::uint64_t{1} << 32U;
};

}  // namespace strix::ernie::device
