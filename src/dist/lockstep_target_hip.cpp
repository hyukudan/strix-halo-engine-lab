#include "strix/dist/lockstep_target_hip.hpp"
#include "dist/lockstep_int8_hip.hpp"
#include "strix/dist/lockstep_hybrid_hip.hpp"
#include "strix/device/runtime.hpp"
#include "strix/hip_check.hpp"
#include "strix/q51_known_rows.hpp"
#include <ostream>
#include <utility>

namespace strix::dist::lockstep {
std::size_t TargetGeometry::capacity() const {
    if (!width || width > 65536U || !top_k || !vocabulary || !max_rows || max_rows > coop::max_rows ||
        mode > WireMode::int8_g256 || top_k > 256U / max_rows ||
        column_bytes % 64U || !experts || experts < top_k ||
        (output_sum && (!column_bytes || mode == WireMode::exact_slots)) ||
        (output_columns && (!column_bytes || output_sum)))
        throw std::invalid_argument("invalid lockstep target geometry");
    (void)q51_known_rows::exact_union_layout(std::max(max_rows, 2U), experts, top_k);
    return std::max({wire_bytes(mode, max_rows, width, top_k), head_bytes(max_rows), column_bytes});
}

struct LockstepTarget::State {
    LockstepLink& link;
    TargetGeometry shape;
    device::native::Buffer<std::byte> serial, plan, tx, rx;
    CompactParts parts;
    device::native::Buffer<float> raw;
    device::native::Buffer<unsigned> map;
    device::native::Buffer<std::uint16_t> hidden;
    std::unique_ptr<HybridJoin> join;
    LockstepHead head;
    Execution execution;
    LockstepGraph graph;

    State(LockstepLink& owner, TargetGeometry g, LockstepHead::Greedy project, bool replay)
        : link(owner), shape(g), serial(q51_known_rows::exact_union_layout(2U, g.experts, g.top_k).bytes),
          plan(RoutedWork::plan_bytes(g.experts)), tx(wire_bytes(g.mode, g.max_rows, g.width, g.top_k)),
          rx(tx.span().size()), parts(g.mode == WireMode::int8_g256 ? g.max_rows * g.width : 0U),
          raw(g.mode == WireMode::exact_slots ? 1U : exact_slot_cap(g.max_rows, g.top_k) * g.width),
          map(g.max_rows * g.top_k), hidden(g.max_rows * g.width),
          head(owner, g.vocabulary, 2U * g.width, std::move(project)), graph(owner, true) {
        hip_check(hipMemsetAsync(tx.data(), 0, tx.span().size(), link.stream()));
        execution.stream = link.stream();
        execution.routed = {link.rank(), g.width, g.top_k, g.experts, g.max_rows, g.mode, serial.data(), plan.data(),
            map.data(), g.mode == WireMode::exact_slots ? reinterpret_cast<float*>(tx.data()) + 1U : raw.data(),
            g.mode == WireMode::int8_g256 ? static_cast<void*>(parts.local.data()) : tx.data(),
            g.mode == WireMode::int8_g256 ? static_cast<void*>(parts.peer.data()) : rx.data(),
            [this](std::size_t bytes, unsigned rows) {
                if (bytes > tx.span().size()) throw std::invalid_argument("routed exchange exceeds capacity");
                const Tag tag{static_cast<unsigned>(TagKind::raw_slots), 0, link.exchanges() + 1U};
                const auto work = std::exchange(execution.during_routed, {});
                const auto transfer = [&] {
                    link.exchange(link.stream(), tx.data(), rx.data(), bytes, 0, tag, Payload::experts, work);
                };
                if (shape.mode == WireMode::int8_g256) {
                    if (!rows || rows > shape.max_rows || bytes != wire_bytes(shape.mode, rows, shape.width, shape.top_k))
                        throw std::invalid_argument("invalid compact routed message");
                    parts.exchange(rows * shape.width, tx.data(), rx.data(), link.stream(), transfer);
                } else transfer();
            }};
        execution.shared_temporary = std::as_writable_bytes(hidden.span());
        execution.greedy = [this](std::span<const void* const> rows, HipGreedyRowsReply* replies) {
            if (rows.empty() || rows.size() > shape.max_rows || !replies)
                throw std::invalid_argument("invalid split greedy rows");
            const auto* base = static_cast<const std::uint16_t*>(rows.front());
            bool packed = true;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                if (!rows[i]) throw std::invalid_argument("null split head input");
                packed &= rows[i] == base + i * shape.width;
            }
            if (!packed) {
                for (std::size_t i = 0; i < rows.size(); ++i)
                    hip_check(hipMemcpyAsync(hidden.data() + i * shape.width, rows[i], 2U * shape.width,
                        hipMemcpyDeviceToDevice, link.stream()));
                base = hidden.data();
            }
            head.enqueue(base, static_cast<unsigned>(rows.size()), link.exchanges() + 1U, 0, replies, link.stream());
        };
        if (replay) execution.replay = [this](std::uint64_t program, unsigned rows, std::size_t messages,
                                              const Execution::Work& work) {
            graph.run(program, rows, messages, work);
        };
        if (g.column_bytes) {
            join = std::make_unique<HybridJoin>(link, g.column_bytes);
            execution.output_columns = g.output_columns;
            if (g.output_sum)
                execution.project_output = [this](const OutputProjection& p) { join->project_sum(p); };
            else if (g.output_columns)
                execution.project_output = [this](const OutputProjection& p) { join->project_columns(p); };
            execution.columns = [this](std::size_t bytes) { return join->local(bytes); };
            execution.gather = [this](const ColumnGroup& group, const Execution::Work& independent) {
                join->gather(group, independent);
            };
        }
    }
};

LockstepTarget::LockstepTarget(LockstepLink& link, TargetGeometry g, LockstepHead::Greedy project, bool replay) {
    (void)g.capacity();
    state_ = std::make_unique<State>(link, g, std::move(project), replay);
}
LockstepTarget::~LockstepTarget() = default;
Execution& LockstepTarget::binding() noexcept { return state_->execution; }
void LockstepTarget::clear() noexcept { state_->graph.clear(); }
unsigned LockstepTarget::divergence_traps() const {
    return state_->head.divergence_traps() + (state_->join ? state_->join->failures() : 0U);
}
unsigned LockstepTarget::captures() const noexcept { return state_->graph.captures(); }
std::uint64_t LockstepTarget::launches() const noexcept { return state_->graph.launches(); }
struct TargetSession::State {
    Options options;
    LockstepLink link;
    std::unique_ptr<LockstepTarget> target;
    std::unique_ptr<LockstepDraft> draft;
    std::unique_ptr<LockstepSelector> selector;
    PairAbortOnUnwind guard;

    State(OpenedTransport opened, const Options& opts, pair::PairHello hello, TargetGeometry geometry,
          hipStream_t stream, LockstepHead::Greedy project, bool parallel)
        : options(opts), link(std::move(opened), *opts.rank,
              std::max({geometry.capacity(), draft_bytes(geometry.max_rows, 16U),
                  opts.trunk != spec::DraftTrunk::replicated
                      ? wire_bytes(WireMode::exact_slots, geometry.max_rows, geometry.width, geometry.top_k) : 0U}), stream),
          guard(&link.transport(), *opts.rank) {
        if (geometry.mode != opts.wire || (geometry.column_bytes != 0) != opts.columns ||
            geometry.output_sum != opts.output_sum || geometry.output_columns != opts.output_columns)
            throw std::invalid_argument("lockstep target geometry differs from request");
        if (!parallel && !opts.mtp_head && opts.trunk != spec::DraftTrunk::replicated)
            throw std::invalid_argument("split draft trunk requires a parallel drafter");
        hello.rank = *opts.rank;
        hello.max_rows = geometry.max_rows;
        hello.placement = static_cast<unsigned>(opts.wire);
        hello.transport_capabilities = unsigned(opts.graph) | (unsigned(opts.columns) << 1U) |
            (unsigned(parallel) << 2U) | (unsigned(opts.transport == "usb4gpu") << 3U) | (unsigned(opts.trunk) << 4U) |
            (unsigned(opts.output_sum) << 6U) | (unsigned(opts.mtp_head) << 7U) | (unsigned(opts.balance_tiles) << 8U) |
            (unsigned(opts.logit_witness) << 9U) | (unsigned(opts.down_columns) << 10U) |
            (unsigned(opts.output_columns) << 11U);
        (void)pair::exchange_hello(hello, [&](auto out, auto in) { link.exchange_host(out, in); });
        link.configure_pulse(opts.pulse_us);
        target = std::make_unique<LockstepTarget>(link, geometry, std::move(project), opts.graph);
        target->binding().routed.balance_tiles = opts.balance_tiles;
        target->binding().down_columns = opts.down_columns;
        if (opts.mtp_head) {
            if (parallel || !opts.graph) throw std::invalid_argument("split chain head requires native chain graphs");
            selector = std::make_unique<LockstepSelector>(link, geometry.vocabulary, opts.trunk);
        }
        if (parallel) draft = std::make_unique<LockstepDraft>(link, opts.graph, opts.trunk);
    }
};
TargetSession::TargetSession(OpenedTransport opened, const Options& opts, pair::PairHello hello,
    TargetGeometry geometry, hipStream_t stream, LockstepHead::Greedy project, bool parallel) {
    if (!opts.paired() || !stream || !opened.host) throw std::invalid_argument("missing lockstep pair");
    state_ = std::make_unique<State>(std::move(opened), opts, hello, geometry, stream, std::move(project), parallel);
}
TargetSession::~TargetSession() = default;
Execution& TargetSession::binding() noexcept { return state_->target->binding(); }
LockstepDraft* TargetSession::draft() noexcept { return state_->draft.get(); }
LockstepSelector* TargetSession::selector() noexcept { return state_->selector.get(); }
void TargetSession::agree(std::span<const std::byte> bytes, std::string_view name) { state_->link.agree(bytes, name); }
void TargetSession::finish(std::ostream& receipt) {
    auto& s = *state_;
    s.link.quiesce(s.link.stream());
    const auto& t = s.link.traffic();
    const auto traps = s.target->divergence_traps() + (s.draft ? s.draft->divergence_traps() : 0U) +
        (s.selector ? s.selector->divergence_traps() : 0U);
    receipt << "lockstep-target-v1 rank=" << s.link.rank() << " wire=" << wire_name(s.options.wire)
            << " wire_identity=" << s.options.identity()
            << " balance_tiles=" << unsigned(s.options.balance_tiles)
            << " down_columns=" << unsigned(s.options.down_columns)
            << " output_projection=" << (s.options.output_sum ? "partial_q8_sum@1" :
                s.options.output_columns ? "q8_columns@1" : "native")
            << " transport=" << s.options.transport << " split_visits=" << t.experts << " split_heads=" << t.heads
            << " joins=" << t.joins << " draft_heads=" << t.drafts << " target_graphs=" << s.target->launches()
            << " target_captures=" << s.target->captures() << " draft_graphs=" << (s.draft ? s.draft->launches() : 0U)
            << " mtp_head_graphs=" << (s.selector ? s.selector->launches() : 0U)
            << " mtp_head_hidden_drift=" << (s.selector ? s.selector->hidden_drifts() : 0U)
            << " draft_tp=" << unsigned(s.options.trunk)
            << " draft_joins=" << t.trunk << " pulse_us=" << s.options.pulse_us << " pulses=" << s.link.pulses()
            << " divergence_traps=" << traps << " prepost_misses=" << s.link.prepost_misses() << '\n';
    if (traps || !t.experts || !t.heads || (s.options.graph && !s.target->launches()) ||
        (s.options.trunk != spec::DraftTrunk::replicated && !t.trunk) ||
        (s.options.columns && !t.joins) || (s.draft && !t.drafts) || (s.selector && !s.selector->launches()))
        throw std::runtime_error("incomplete or divergent lockstep target");
    s.target->clear();
}
} // namespace strix::dist::lockstep
