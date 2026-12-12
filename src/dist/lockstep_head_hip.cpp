#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/dist/lockstep_head_hip.hpp"
#include "core/hip_screened_head.hpp"
#include "strix/device/runtime.hpp"
#include "strix/hip_check.hpp"

namespace strix::dist::lockstep {
namespace {
using coop::Candidate;
template<class T> using Buffer = device::native::Buffer<T>;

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
__global__ __launch_bounds__(256) void pack_lockstep_candidates_kernel(
    const unsigned* hidden, unsigned words, coop::Slice slice, const HipGreedyRowsPartial* picks,
    unsigned rows, std::uint64_t step, Candidate* tx) {
    const unsigned r = blockIdx.x * 8U + threadIdx.x / 32U, lane = threadIdx.x % 32U;
    if (r >= rows) {
        if (!lane && r < head_bytes(rows) / sizeof(Candidate)) tx[r] = {};
        return;
    }
    unsigned hash = 2166136261U;
    for (unsigned base = 0; base < words; base += 32U) {
        const unsigned value = base + lane < words ? hidden[r * words + base + lane] : 0U;
#pragma unroll 4
        for (unsigned j = 0; j < 32U && base + j < words; ++j) {
            const unsigned word = __shfl(value, static_cast<int>(j), 32);
#pragma unroll
            for (unsigned b = 0; b < 32U; b += 8U) hash = (hash ^ ((word >> b) & 255U)) * 16777619U;
        }
    }
    if (!lane) {
        const auto p = picks[r];
        tx[r] = {p.value, p.bad || !p.valid || p.token >= slice.count ? pair::kNonFiniteId : slice.first + p.token,
                 ticket(step, hash)};
    }
}

__global__ void merge_lockstep_candidates_kernel(const Candidate* part0, const Candidate* part1,
                                                 unsigned rows, unsigned* traps, HipGreedyRowsReply* replies) {
    const auto r = threadIdx.x;
    if (r >= rows) return;
    const auto a = part0[r], b = part1[r];
    const bool drift = a.ticket != b.ticket;
    if (drift) atomicAdd(traps, 1U);
    const bool bad = drift || a.id == pair::kNonFiniteId || b.id == pair::kNonFiniteId;
    replies[r] = {bad ? pair::kNonFiniteId : winner(a, b).id, unsigned(bad)};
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
        : link(l), slice{l.rank() ? v / 2U : 0U, l.rank() ? v - v / 2U : v / 2U},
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
        static_cast<const unsigned*>(hidden), s.words, s.slice, s.picks.data(), rows, step, s.tx.data());
    hip_check(hipGetLastError());
    s.link.exchange(stream, s.tx.data(), s.rx.data(), head_bytes(rows), next_hint,
                    {static_cast<unsigned>(TagKind::argmax), rows, step});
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
} // namespace strix::dist::lockstep
