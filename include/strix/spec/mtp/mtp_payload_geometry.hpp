#pragma once
#include "strix/arithmetic_lineage.hpp"
#include "strix/execution_buffers.hpp"
#include "strix/indexed_attention_state.hpp"
#include "strix/indexed_attention_workspace.hpp"
#include "strix/spec/mtp/mtp_forward_payload.hpp"
#include "strix/spec/verify/mtp_target_window_payload.hpp"
#include "strix/core/hip_greedy_output.hpp"
#include "strix/deferred_moe_status.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace strix::mtp_payload {
inline std::uint64_t add(std::uint64_t a,std::uint64_t b) {
    if(b>UINT64_MAX-a) throw std::overflow_error("MTP payload addition overflow");
    return a+b;
}
inline std::uint64_t mul(std::uint64_t a,std::uint64_t b) {
    if(a && b>UINT64_MAX/a) throw std::overflow_error("MTP payload multiplication overflow");
    return a*b;
}
inline std::uint64_t align(std::uint64_t n,std::uint64_t alignment=256U) {
    if(!alignment) throw std::invalid_argument("MTP payload alignment is zero");
    return mul(add(n,alignment-1U)/alignment,alignment);
}
inline std::uint64_t selector(std::uint64_t vocabulary) {
    if(!vocabulary || vocabulary>UINT32_MAX) throw std::invalid_argument("MTP selector vocabulary differs");
    return add(mul((vocabulary-1U)/256U+1U,16U),64U + (single_drain_greedy() ? sizeof(DeferredMoeFirstError) : 0U));
}
struct Runtime {
    // HipMtpBuffer order; retired roles have zero storage and zero padding.
    std::array<std::uint64_t,24> sizes{},offsets{};
    std::uint64_t pool=0,reader=0,retained=0;
};
inline Runtime runtime(const ModelContract& m,std::uint64_t capacity) {
    if(!capacity || capacity>m.effective_max_positions()) throw std::invalid_argument("MTP runtime capacity differs");
    const auto buffers=build_serial_execution_buffer_plan(m,{});
    const auto attention=build_indexed_attention_workspace_layout(m);
    auto predictor=m;predictor.attention_kv_storage=AttentionKvStorage::bf16;
    const auto state=build_indexed_attention_state_layout(predictor);
    const auto wide=mul(mul(m.hidden_size,m.hc_count),2U);
    const auto input=mul(mul(m.hidden_size,add(m.hc_count,1U)),4U);
    Runtime p;
    p.sizes={wide,wide,0U,mul(m.hidden_size,2U),input,input,wide,wide,
        buffers.hidden_bytes,buffers.hidden_bytes,buffers.hidden_bytes,buffers.injection_weight_bytes,
        buffers.route_index_bytes,buffers.route_weight_bytes,buffers.hyper_workspace_bytes,attention.total_bytes,
        buffers.mlp_intermediate_bytes,mul(m.num_experts,4U),buffers.logits_bytes,
        mul(capacity,state.kv_row_bytes),mul(capacity,state.raw_index_row_bytes),0U,0U,8U};
    for(std::size_t i=0;i<p.sizes.size();++i) if(p.sizes[i]) {
        p.pool=align(p.pool);p.offsets[i]=p.pool;p.pool=add(p.pool,p.sizes[i]);
    }
    p.reader=selector(m.vocab_size);p.retained=add(add(p.pool,255U),p.reader);
    return p;
}
// Only automatically selected budgets grow with context. Explicit budgets remain ceilings;
// admission and the native owner reject a retained payload exceeding the returned ceiling.
// Invalid capacities keep the declared value for the owner's own refusal.
inline std::uint64_t runtime_budget(const ModelContract& m,std::uint64_t capacity,std::uint64_t declared,
    bool automatic=false) {
    if(!automatic || !capacity || capacity>m.effective_max_positions()) return declared;
    const auto need=runtime(m,capacity).retained;
    return need>declared?need:declared;
}
// A window capture lease retains two lineage handles (base and committed session). The history
// is a shared copy-on-write interval log, so a lease owns at most two private tail chunks
// regardless of history length; the shared history is charged once per session.
inline constexpr std::uint64_t window_capture_lineage_lease_bytes=2U*4096U;
static_assert(sizeof(ArithmeticIntervalLog::Chunk)<=4096U,"lease charge covers one lineage tail chunk");
// Mirrors runtime_budget(): the automatically selected history bound grows with context, so a
// valid in-context session (intervals <= next_position < capacity) never exhausts history before
// context. An explicit --mtp-window-history-intervals stays a hard ceiling. Invalid capacities
// keep the declared value for the owner's own refusal.
inline std::uint64_t history_intervals(const ModelContract& m,std::uint64_t capacity,std::uint64_t declared,
    bool automatic=false) noexcept {
    if(!automatic || !capacity || capacity>m.effective_max_positions()) return declared;
    return capacity>declared?capacity:declared;
}
// The session's shared interval history at its bound (one charge per session, not per lease).
inline std::uint64_t session_lineage_spine_bytes(std::uint64_t history) {
    return mul(history,sizeof(ArithmeticRowInterval));
}
inline std::uint64_t target_capture(const ModelContract& m,std::uint64_t rows,
    const SerialSessionStateLayout* deferred) {
    if(!rows) throw std::invalid_argument("MTP target capture rows are zero");
    const auto extra=deferred?add(263U,add(deferred->host_total_bytes,deferred->host_alignment-1U)):0U;
    return add(extra,add(selector(m.vocab_size),mul(rows,add(mul(mul(m.hidden_size,m.hc_count),2U),255U))));
}
inline std::uint64_t window_capture(const ModelContract& m,std::uint64_t rows,
    std::uint64_t history,std::uint64_t tensors) {
    if(!rows || rows>8U || !history) throw std::invalid_argument("MTP window capture geometry differs");
    auto bytes=add(add(mul(mul(mul(m.hidden_size,m.hc_count),2U),rows),255U),mul(rows,selector(m.vocab_size)));
    bytes=add(bytes,window_capture_lineage_lease_bytes);
    // MtpDeviceView consists of three address/size/generation words.
    bytes=add(bytes,mul(rows,2U*sizeof(std::uint32_t)+sizeof(unsigned char)+2U*sizeof(ExecutionBufferAddress)+24U));
    return add(add(bytes,sizeof(MtpTargetWindowLease)),mul(tensors,sizeof(RuntimeTensorBinding)));
}
inline std::uint64_t golden_file(std::uint64_t rows,std::uint64_t width,std::uint64_t vocabulary,
    std::uint64_t header) {
    return add(header,mul(rows,add(24U,add(mul(width,4U),mul(vocabulary,4U)))));
}
inline std::uint64_t golden_host(std::uint64_t rows,std::uint64_t width,std::uint64_t vocabulary) {
    return add(sizeof(HipMtpForwardGolden),mul(rows,add(sizeof(HipMtpForwardGoldenRow),add(mul(width,4U),mul(vocabulary,4U)))));
}
inline std::uint64_t replay_host(std::uint64_t rows,std::uint64_t width,std::uint64_t vocabulary) {
    const auto row=add(mul(width,4U),mul(vocabulary,4U));
    return add(add(row,mul(rows,add(sizeof(HipMtpForwardReplayRowReceipt)+2U*sizeof(std::uint32_t),row))),mul(add(rows,1U),192U));
}
// Largest golden file header of any version (v1 168, v2 184, v3 288 bytes).
inline constexpr std::uint64_t golden_header_bound=288U;
// A golden holds exactly its calibration rows (the tiled prompt's calibration rows, or every predictor pair of a
// serial prompt): its file and the independent replay are bounded by that row count. The configured byte budgets
// stay hard caps. Admission charges this payload, never the caps alone; the golden read uses golden_file as limit.
struct CalibrationCharge { std::uint64_t golden_file=0, golden=0, replay=0; };
inline CalibrationCharge calibration_charge(std::uint64_t rows,std::uint64_t width,std::uint64_t vocabulary,
    std::uint64_t golden_cap,std::uint64_t replay_cap) {
    if(!rows || !width || !vocabulary) throw std::invalid_argument("MTP calibration payload geometry is zero");
    const auto file=std::min(golden_cap,golden_file(rows,width,vocabulary,golden_header_bound));
    // The encoded file and the decoded rows coexist while the golden is read.
    return {file,std::min(golden_cap,add(file,golden_host(rows,width,vocabulary))),
        std::min(replay_cap,replay_host(rows,width,vocabulary))};
}
} // namespace strix::mtp_payload
