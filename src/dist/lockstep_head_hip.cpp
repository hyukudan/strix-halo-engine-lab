#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/dist/lockstep_head_hip.hpp"
#include "strix/dist/lockstep_witness_hip.hpp"
#include "strix/model_content_hash.hpp"
#include <ostream>
#include <vector>
#include "strix/dist/lockstep_hybrid_hip.hpp"
#include "core/hip_screened_head.hpp"
#include "strix/device/runtime.hpp"
#include "strix/hip_check.hpp"
#include "strix/pair/producer_publish_hip.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "spec/dflash/dflash_rows.hpp"

namespace strix::dist::lockstep {
namespace {
using coop::Candidate;
template<class T> using Buffer = device::native::Buffer<T>;

struct ObservedRow { unsigned index, count; };
__global__ __launch_bounds__(256) void retain_head_input(const std::uint16_t* source, unsigned width,
    ObservedRow row, unsigned capacity, unsigned* cursor, ObservedRow* ledger, std::uint16_t* tape) {
    __shared__ unsigned slot;
    if (!threadIdx.x) {
        slot = atomicAdd(cursor, 1U);
        if (slot < capacity) ledger[slot] = row;
    }
    __syncthreads();
    if (slot < capacity)
        for (unsigned c = threadIdx.x; c < width; c += blockDim.x)
            tape[std::size_t{slot} * width + c] = source[c];
}

// A screened reply carries the ID and status. Re-evaluate only that
// winning row with the very same tight BF16 body to obtain its score.
__global__ __launch_bounds__(128) void score_screened_pick(core::dense_linear::View matrix,
    const float* hidden, float cap, const HipGreedyRowsReply* ids, HipGreedyRowsPartial* picks) {
    const unsigned r = blockIdx.x;
    const auto pick = ids[r];
    if (pick.status || pick.token >= matrix.outputs) {
        if (!threadIdx.x) picks[r] = {0, 0, 1, 0};
        return;
    }
    __shared__ float score[1];
    matrix.data += pick.token * matrix.row_bytes;
    matrix.outputs = 1U;
    core::dense_linear::body<1U, 1U, core::weight_decode::Format::bf16, core::dense_linear::Epilogue::store_tight_rows>(
        matrix, matrix, hidden + r * matrix.inputs, score, 1U, 0U);
    __syncthreads();
    if (!threadIdx.x) picks[r] = {core::row_transforms::bf16_softcap(score[0], cap), pick.token, 0U, 1U};
}

// FNV-1a is order-sensitive. Cooperatively load one 128-byte stripe per
// wave, then fold the words in lane order, preserving the byte recurrence.
__device__ __forceinline__ unsigned row_digest(const unsigned* hidden, unsigned words, unsigned lane) {
    unsigned hash = 2166136261U;
    for (unsigned base = 0; base < words; base += 32U) {
        const unsigned value = base + lane < words ? hidden[base + lane] : 0U;
        for (unsigned j = 0; j < 32U && base + j < words; ++j) {
            const unsigned word = __shfl(value, static_cast<int>(j), 32);
#pragma unroll
            for (unsigned b = 0; b < 32U; b += 8U) hash = (hash ^ ((word >> b) & 255U)) * 16777619U;
        }
    }
    return hash;
}

__global__ __launch_bounds__(32) void stamp_selector(const unsigned* hidden, unsigned words,
    unsigned count, unsigned step, unsigned sequence, uint4* packet) {
    const auto hash = row_digest(hidden, words, threadIdx.x);
    if (!threadIdx.x) *packet = {hash, count, step, sequence};
}

__global__ __launch_bounds__(256) void pack_lockstep_candidates_kernel(
    const unsigned* hidden, unsigned words, coop::Slice slice, const HipGreedyRowsPartial* picks,
    unsigned rows, Ticket step, Candidate* tx) {
    const unsigned r = blockIdx.x * 8U + threadIdx.x / 32U, lane = threadIdx.x % 32U;
    if (r >= rows) {
        if (!lane && r < head_bytes(rows) / sizeof(Candidate)) tx[r] = {};
        return;
    }
    const auto hash = row_digest(hidden + r * words, words, lane);
    if (!lane) {
        const auto p = picks[r];
        tx[r] = {p.value, p.bad || !p.valid || p.token >= slice.count ? pair::kNonFiniteId : slice.first + p.token,
                 ticket(pair::device_sequence(step.number, step.base), hash)};
    }
}

__global__ void merge_lockstep_candidates_kernel(const Candidate* part0, const Candidate* part1,
                                                 unsigned rows, unsigned* traps, HipGreedyRowsReply* replies) {
    const auto r = threadIdx.x;
    if (r >= rows) return;
    const auto a = part0[r], b = part1[r];
    const unsigned status = merge_status(a, b, pair::kNonFiniteId);
    if (status & kMergeTicketDrift) atomicAdd(traps, 1U);
    replies[r] = {status ? pair::kNonFiniteId : winner(a, b).id, status};
}

// The first word of each row carries (digest, message number). The
// remaining words are the exact FP32 values and original vocabulary IDs.
__global__ __launch_bounds__(256) void pack_draft_rows(spec::DraftCandidates p, Ticket step, uint2* tx) {
    const unsigned r = blockIdx.x * 8U + threadIdx.x / 32U;
    const unsigned lane = threadIdx.x % 32U;
    const unsigned stride = p.support + 1U;
    if (r >= p.rows) return;
    if (r == 0U && lane < draft_bytes(p.rows, p.support) / sizeof(uint2) - p.rows * stride)
        tx[p.rows * stride + lane] = {};
    auto* out = tx + r * stride;
    const auto* row = reinterpret_cast<const unsigned*>(p.hidden + r * p.width);
    const auto hash = row_digest(row, p.width, lane);
    if (!lane) out[0] = {hash, static_cast<unsigned>(pair::device_sequence(step.number, step.base))};
    if (lane < p.support) {
        const auto i = r * p.support + lane;
        const auto id = p.ids[i];
        const bool ok = !*p.failure && id < p.vocabulary - p.offset;
        out[1U + lane] = {__float_as_uint(p.values[i]), ok ? id + p.offset : pair::kNonFiniteId};
    }
}

// Merge two sorted supports. Every excluded element already has at least
// K predecessors on its own rank, so it cannot enter the union's first K.
__global__ void merge_draft_rows(spec::DraftCandidates p, const uint2* left, const uint2* right, unsigned* traps) {
    const unsigned r = threadIdx.x;
    if (r >= p.rows) return;
    const auto start = r * (p.support + 1U);
    const auto a = left[start], b = right[start];
    const bool drift = a.x != b.x || a.y != b.y;
    if (drift) atomicAdd(traps, 1U);
    unsigned i = start + 1U, j = i;
    bool bad = drift;
    for (unsigned k = 0U; k < p.support; ++k) {
        const auto u = left[i], v = right[j];
        const float x = __uint_as_float(u.x), y = __uint_as_float(v.x);
        bad |= u.y >= p.vocabulary || v.y >= p.vocabulary ||
               !spec::dflash::row_ops::finite(x) || !spec::dflash::row_ops::finite(y);
        const bool take = spec::dflash::row_ops::better(y, v.y, x, u.y);
        p.values[r * p.support + k] = take ? y : x;
        p.ids[r * p.support + k] = take ? v.y : u.y;
        if (take) ++j;
        else ++i;
    }
    if (bad) atomicOr(p.failure, 1U);
}
} // namespace

struct LockstepHead::State {
    LockstepLink& link;
    coop::Slice slice;
    unsigned words;
    Greedy greedy;
    Buffer<std::byte> scratch;
    Buffer<HipGreedyRowsPartial> picks{coop::max_rows};
    Buffer<Candidate> tx{coop::max_rows}, rx{coop::max_rows};
    Buffer<unsigned> traps{1};
    Buffer<HipGreedyRowsReply> ids{coop::max_rows};
    std::unique_ptr<core::hip_screened_head::ResidentScreen> screen;
    core::dense_linear::View matrix{};
    float cap = 0;
    State(LockstepLink& l, unsigned v, unsigned bytes, Greedy g)
        : link(l), slice(head_slice(v, l.rank())),
          words(bytes / 4U), greedy(std::move(g)),
          scratch(coop::max_rows * hip_greedy_rows_scratch_bytes(1U, slice.count)) {
        hip_check(hipMemset(traps.data(), 0, sizeof(unsigned)));
    }
};

LockstepHead::LockstepHead(LockstepLink& link, unsigned vocabulary, unsigned row_bytes, Greedy greedy) {
    if (vocabulary < 2U || !row_bytes || row_bytes % 4U || !greedy)
        throw std::invalid_argument("invalid lockstep head");
    state_ = std::make_unique<State>(link, vocabulary, row_bytes, std::move(greedy));
}
LockstepHead::~LockstepHead() = default;
bool LockstepHead::bind_bf16_screen(const std::uint16_t* matrix, unsigned width, float cap, hipStream_t stream) {
    auto& s = *state_;
    if (!matrix || width != s.words) throw std::invalid_argument("invalid lockstep screen shape");
    if (!core::screened_head_plan::enabled()) return false;
    const auto* local = matrix + std::size_t{s.slice.first} * width;
    auto screen = std::make_unique<core::hip_screened_head::ResidentScreen>(
        local, s.slice.count, width, cap, stream, core::screened_head_plan::plane_bits(), coop::max_rows);
    if (!screen->usable()) return false;
    s.matrix = {reinterpret_cast<const std::uint8_t*>(local), width, s.slice.count, width * sizeof(std::uint16_t)};
    s.cap = cap;
    s.screen = std::move(screen);
    return true;
}
void LockstepHead::enqueue(const void* hidden, unsigned rows, std::uint64_t step, std::size_t next_hint,
                           HipGreedyRowsReply* replies, hipStream_t stream) {
    auto& s = *state_;
    if (!hidden || !replies || !rows || rows > coop::max_rows)
        throw std::invalid_argument("invalid lockstep head window");
    const ExecutionBufferAddress work{{}, reinterpret_cast<std::uintptr_t>(s.scratch.data()),
                                      rows * hip_greedy_rows_scratch_bytes(1U, s.slice.count), 0U};
    if (s.screen) {
        auto* input = static_cast<const float*>(hidden);
        hip_check(s.screen->enqueue_lanes(input, rows, s.words, s.ids.data(), stream, true));
        score_screened_pick<<<rows, 128, 0, stream>>>(s.matrix, input, s.cap, s.ids.data(), s.picks.data());
        hip_check(hipGetLastError());
    } else {
        s.greedy(s.slice, hidden, rows, work, stream);
        enqueue_hip_greedy_candidates_finish(work, rows, s.slice.count, s.picks.data(), stream);
    }
    pack_lockstep_candidates_kernel<<<(rows + 7U) / 8U, 256, 0, stream>>>(
        static_cast<const unsigned*>(hidden), s.words, s.slice, s.picks.data(), rows, s.link.ticket(step), s.tx.data());
    hip_check(hipGetLastError());
    s.link.exchange(stream, s.tx.data(), s.rx.data(), head_bytes(rows), next_hint,
                    {static_cast<unsigned>(TagKind::argmax), rows, step}, Payload::head);
    const auto rank = s.link.rank();
    merge_lockstep_candidates_kernel<<<1, 32, 0, stream>>>(rank ? s.rx.data() : s.tx.data(),
        rank ? s.tx.data() : s.rx.data(), rows, s.traps.data(), replies);
    hip_check(hipGetLastError());
}
unsigned LockstepHead::divergence_traps() const {
    unsigned result{};
    hip_check(hipMemcpy(&result, state_->traps.data(), sizeof(result), hipMemcpyDeviceToHost));
    return result;
}

struct LockstepDraft::State {
    struct Variant {
        exec::DraftGraphShape shape;
        bool shortlist, fused_tail;
        bool operator==(const Variant&) const = default;
    };
    static constexpr auto words = draft_bytes(coop::max_rows, resident_draft_max_support) / sizeof(uint2);
    LockstepLink& link;
    Buffer<uint2> tx{words}, rx{words};
    Buffer<unsigned> traps{1};
    serve::ForwardGraphInput<exec::DraftGraphInput> input;
    std::vector<Variant> programs;
    std::unique_ptr<LockstepGraph> graph;

    spec::DraftTrunk trunk;
    std::size_t joins = 0;
    std::unique_ptr<HybridJoin> columns;

    State(LockstepLink& owner, bool replay, spec::DraftTrunk mode) : link(owner), trunk(mode) {
        if (mode != spec::DraftTrunk::replicated && !replay)
            throw std::invalid_argument("draft trunk requires a fixed graph binding");
        hip_check(hipMemset(traps.data(), 0, sizeof(unsigned)));
        if (replay) graph = std::make_unique<LockstepGraph>(link, true);
    }
};
LockstepDraft::LockstepDraft(LockstepLink& link, bool replay, spec::DraftTrunk trunk)
    : state_(std::make_unique<State>(link, replay, trunk)) {}
LockstepDraft::~LockstepDraft() = default;
unsigned LockstepDraft::rank() const noexcept { return state_->link.rank(); }
bool LockstepDraft::graphs() const noexcept { return bool(state_->graph); }
unsigned LockstepDraft::captures() const noexcept { return graphs() ? state_->graph->captures() : 0U; }
std::uint64_t LockstepDraft::launches() const noexcept { return graphs() ? state_->graph->launches() : 0U; }
unsigned LockstepDraft::divergence_traps() const {
    unsigned result{};
    hip_check(hipMemcpy(&result, state_->traps.data(), sizeof(result), hipMemcpyDeviceToHost));
    return result;
}
spec::DraftTrunk LockstepDraft::trunk() const noexcept { return state_->trunk; }
void LockstepDraft::prepare(const spec::DraftTrunkShape& shape) {
    auto& s = *state_;
    if (s.columns || !s.programs.empty() || shape.mode != s.trunk)
        throw std::logic_error("incompatible parallel draft binding");
    if (const auto bytes = aligned_bytes(shape.storage())) {
        if (bytes > s.link.capacity()) throw std::invalid_argument("draft columns exceed lockstep capacity");
        s.columns = std::make_unique<HybridJoin>(s.link, bytes);
        s.joins = shape.messages();
    }
}
void LockstepDraft::gather(unsigned rows, std::span<const spec::DraftColumns> columns) {
    auto& s = *state_;
    if (!s.columns || columns.empty()) throw std::logic_error("missing block drafter columns");
    ColumnGroup group;
    for (const auto& col : columns) {
        if (col.local % 2U) throw std::invalid_argument("odd block drafter columns");
        group.append(col.output, rows, col.local / 2U);
    }
    s.columns->gather_rounded(group, Payload::trunk);
}
void LockstepDraft::run(const exec::DraftGraphShape& shape, bool shortlist, bool fused_tail,
                        const exec::DraftGraphInput& input, const Work& work) {
    if (!graphs()) throw std::logic_error("parallel draft replay is disabled");
    auto& s = *state_;
    const State::Variant key{shape, shortlist, fused_tail};
    const auto it = std::find(s.programs.begin(), s.programs.end(), key);
    const auto index = static_cast<std::uint64_t>(it - s.programs.begin());
    if (it == s.programs.end()) s.programs.push_back(key);
    auto* device_input = s.input.device_data();
    *s.input.staging() = input;
    s.graph->run(index, shape.proposals, 1U + s.joins, [&] {
        s.input.enqueue(s.link.stream(), 1U);
        work(device_input);
    });
}
void LockstepDraft::merge(const spec::DraftCandidates& p) {
    auto& s = *state_;
    const auto stream = s.link.stream();
    if (p.stream != stream || !p.hidden || !p.values || !p.ids || !p.failure ||
        !p.rows || p.rows > coop::max_rows || !p.width || !p.support || p.support > resident_draft_max_support ||
        p.offset >= p.vocabulary || p.support > p.vocabulary - p.offset)
        throw std::invalid_argument("invalid parallel block head");
    const auto sequence = s.link.exchanges() + 1U;
    pack_draft_rows<<<(p.rows + 7U) / 8U, 256, 0, stream>>>(p, s.link.ticket(sequence), s.tx.data());
    hip_check(hipGetLastError());
    s.link.exchange(stream, s.tx.data(), s.rx.data(), draft_bytes(p.rows, p.support), 0U,
                    {static_cast<unsigned>(TagKind::argmax), (p.support << 16U) | p.rows, sequence}, Payload::draft);
    merge_draft_rows<<<1, 32, 0, stream>>>(p, rank() ? s.rx.data() : s.tx.data(),
        rank() ? s.tx.data() : s.rx.data(), s.traps.data());
    hip_check(hipGetLastError());
}

struct LockstepSelector::State {
    LockstepLink& link;
    Buffer<std::byte> tx, rx;
    Buffer<unsigned> traps{spec::mtp_selector_trap_words};
    LockstepGraph graph;
    spec::DraftTrunk trunk;
    std::unique_ptr<HybridJoin> columns;
    std::unique_ptr<LockstepGraph> joins;
    struct Edge {
        hipEvent_t event = nullptr;
        Edge() { hip_check(hipEventCreateWithFlags(&event, hipEventDisableTiming)); }
        ~Edge() { if (event) (void)hipEventDestroy(event); }
        Edge(const Edge&) = delete;
        Edge& operator=(const Edge&) = delete;
        void order(hipStream_t from, hipStream_t to) const {
            if (from != to) {
                hip_check(hipEventRecord(event, from));
                hip_check(hipStreamWaitEvent(to, event, 0));
            }
        }
    } ready, consumed;

    State(LockstepLink& owner, unsigned vocabulary, spec::DraftTrunk mode)
        : link(owner), tx(spec::MtpSelectorSplit::make(vocabulary, owner.rank()).bytes()),
          rx(tx.span().size()), graph(owner), trunk(mode) {
        if (trunk != spec::DraftTrunk::replicated) {
            columns = std::make_unique<HybridJoin>(link, link.capacity());
            joins = std::make_unique<LockstepGraph>(link);
        }
        if (tx.span().size() > link.capacity()) throw std::invalid_argument("selector exceeds lockstep capacity");
        hip_check(hipMemset(tx.data(), 0, tx.span().size()));
        hip_check(hipMemset(traps.data(), 0, traps.span().size_bytes()));
    }
    [[nodiscard]] unsigned trap(unsigned word) {
        unsigned result = 0;
        hip_check(hipMemcpy(&result, traps.data() + word, sizeof(result), hipMemcpyDeviceToHost));
        return result;
    }
};

LockstepSelector::LockstepSelector(LockstepLink& link, unsigned vocabulary, spec::DraftTrunk trunk)
    : state_(std::make_unique<State>(link, vocabulary, trunk)) {}
LockstepSelector::~LockstepSelector() = default;
unsigned LockstepSelector::rank() const noexcept { return state_->link.rank(); }
std::uint64_t LockstepSelector::launches() const noexcept { return state_->graph.launches(); }
unsigned LockstepSelector::divergence_traps() const { return state_->trap(spec::mtp_selector_protocol_trap); }
unsigned LockstepSelector::hidden_drifts() const { return state_->trap(spec::mtp_selector_hidden_trap); }
spec::DraftTrunk LockstepSelector::trunk() const noexcept { return state_->trunk; }
void LockstepSelector::agree(std::span<const std::byte> contract) {
    state_->link.agree(contract, "MTP draft vocabulary and arithmetic");
}
void LockstepSelector::gather(std::initializer_list<spec::DraftPlane> planes, void* stream) {
    auto& s = *state_;
    if (!stream || !s.columns || !planes.size()) throw std::invalid_argument("invalid MTP draft join");
    ColumnGroup group;
    group.resident = true;
    for (const auto& plane : planes) group.append(plane.output, 1U, plane.half_words);
    const auto producer = static_cast<hipStream_t>(stream);
    s.ready.order(producer, s.link.stream());
    s.columns->gather(group, {}, s.joins.get());
    s.consumed.order(s.link.stream(), producer);
}
LockstepSelector::Views LockstepSelector::views(std::size_t bytes) {
    auto& s = *state_;
    if (!bytes || bytes > s.tx.span().size()) throw std::invalid_argument("invalid ordered selector payload");
    return {s.tx.data(), s.rx.data(), s.traps.data()};
}
void LockstepSelector::exchange(const std::uint16_t* hidden, unsigned width, unsigned count,
                                unsigned step, unsigned id_hash, void* stream) {
    auto& s = *state_;
    auto& link = s.link;
    const auto producer = static_cast<hipStream_t>(stream);
    if (!producer || !hidden || reinterpret_cast<std::uintptr_t>(hidden) % 4U || !width || width % 2U)
        throw std::invalid_argument("invalid selector row");
    const auto bytes = spec::MtpSelectorSplit::make(count, rank()).bytes();
    const auto packet = views(bytes);
    const auto sequence = link.exchanges() + 1U;
    stamp_selector<<<1, 32, 0, producer>>>(reinterpret_cast<const unsigned*>(hidden), width / 2U,
        count, step, static_cast<unsigned>(sequence) ^ id_hash, static_cast<uint4*>(packet.local));
    hip_check(hipGetLastError());
    // The drafter may own a different stream. Neither stream waits on the
    // CPU. The four graph phases retain only our stable packet buffers.
    s.ready.order(producer, link.stream());
    s.graph.run(bytes, 1U, 1U, [&] {
        link.exchange(link.stream(), s.tx.data(), s.rx.data(), bytes, 0U,
            {static_cast<unsigned>(TagKind::argmax), 0U, sequence}, Payload::draft);
    });
    s.consumed.order(link.stream(), producer);
}

struct LogitWitness::State {
    unsigned width, vocab, capacity;
    Project project;
    Buffer<unsigned> cursor{1U};
    Buffer<ObservedRow> ledger;
    Buffer<std::uint16_t> tape;
    Hook hook;

    State(unsigned w, unsigned n, unsigned rows, bool window, Project projector)
        : width(w), vocab(n), capacity(rows), project(std::move(projector)), ledger(rows),
          tape(std::size_t{rows} * w), hook{window, [this](unsigned index, unsigned count, std::uintptr_t address,
              std::uint64_t bytes, hipStream_t stream) {
            if (!address || address % alignof(std::uint16_t) || bytes < 2ULL * width)
                throw std::invalid_argument("invalid target row for logit witness");
            retain_head_input<<<1, 256, 0, stream>>>(reinterpret_cast<const std::uint16_t*>(address), width,
                ObservedRow{index, count}, capacity, cursor.data(), ledger.data(), tape.data());
            hip_check(hipGetLastError());
        }} {
        const unsigned zero = 0;
        hip_check(hipMemcpy(cursor.data(), &zero, sizeof(zero), hipMemcpyHostToDevice));
    }
};

LogitWitness::LogitWitness(unsigned width, unsigned vocabulary, std::size_t capacity, bool window, Project project) {
    if (current_ || !width || width > UINT32_MAX - 256U || !vocabulary || !capacity ||
        capacity >= UINT32_MAX || capacity > SIZE_MAX / width / sizeof(std::uint16_t) || !project)
        throw std::invalid_argument("invalid logit witness request");
    state_ = std::make_unique<State>(width, vocabulary, static_cast<unsigned>(capacity), window, std::move(project));
    current_ = &state_->hook;
}
LogitWitness::~LogitWitness() { current_ = nullptr; }

void LogitWitness::finish(std::ostream& receipt) {
    const auto& s = *state_;
    hip_check(hipDeviceSynchronize());
    unsigned count{};
    hip_check(hipMemcpy(&count, s.cursor.data(), sizeof(count), hipMemcpyDeviceToHost));
    if (!count || count > s.capacity) throw std::runtime_error("missing or overflowed logit witness");
    std::vector<ObservedRow> rows(count);
    hip_check(hipMemcpy(rows.data(), s.ledger.data(), count * sizeof(ObservedRow), hipMemcpyDeviceToHost));
    device::native::StreamOwner stream;
    Buffer<float> output(s.vocab);
    std::vector<float> logits(s.vocab);
    unsigned index = 0, expected = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto row = rows[i];
        if (!index) expected = row.count;
        if (!expected || row.index != index || row.count != expected)
            throw std::runtime_error("out-of-order target rows in logit witness");
        if (++index == expected) index = 0;
        s.project(s.tape.data() + std::size_t{i} * s.width, output.data(), stream.get());
        hip_check(hipMemcpyAsync(logits.data(), output.data(), output.span().size_bytes(), hipMemcpyDeviceToHost, stream.get()));
        hip_check(hipStreamSynchronize(stream.get()));
        const auto digest = sha256_bytes_fast(std::as_bytes(std::span(logits)));
        receipt << "lockstep-logits-v1 ordinal=" << i << " row=" << row.index << " rows=" << row.count
                << " vocab=" << s.vocab << " sha256=" << model_content_identity_hex(digest) << '\n';
    }
    if (index) throw std::runtime_error("incomplete target rows in logit witness");
}
} // namespace strix::dist::lockstep
