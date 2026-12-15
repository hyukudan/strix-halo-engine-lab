// Host control paths extracted from the driver. CUDA handles are opaque to the graph key.
#include "strix/engram/hasher.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {
using cudaGraphExec_t = void*;
using EngramHasher = strix::engram::Hasher;
struct ExpertWeights {};
void cudaGraphExecDestroy(cudaGraphExec_t) {}
void cudaStreamSynchronize(int) {}
#define STRIX_CUDA_CHECK(call) call

struct Impl {
    struct Seq {
        std::uint32_t last_T = 0;
        std::unique_ptr<int> engram_host;
    } selected;
#include "graph_state.inc"
    Seq& seq0() { return selected; }
    struct Io { int waits = 0; void wait_idle() { ++waits; } } io;
    struct Decode {
        Io* engram_io = nullptr;
        std::vector<int> check_offsets, check_outs;
#include "pending.inc"
    } decode;
    Decode* dec = &decode;
    int st = 0;
    std::uint32_t sequence = 0;
    struct Slot { std::unique_ptr<EngramHasher> history; std::uint32_t length = 0; };
    std::array<Slot, 2> sequences;
    std::unique_ptr<EngramHasher> hasher;
    void swap_sequence(Slot& slot) {
        hasher.swap(slot.history);
        std::swap(selected.last_T, slot.length);
    }
};

bool bind_graph(Impl& m, Impl::Seq* Q, std::uint32_t T, bool fa) {
    constexpr bool use_graphs = true;
    struct { unsigned num_hidden_layers = 1; } c;
#include "graph_bind.inc"
    const bool captured = G.a.at(0) == nullptr;
    G.a[0] = Q;
    return captured;
}

void select(Impl& m, std::uint32_t slot) {
#include "select.inc"
}

#include "same_floats.inc"
bool check_spares(std::uint32_t spares, std::uint32_t pressure_spares, [[maybe_unused]] bool arena_auto) {
    constexpr unsigned slots = 64;
    constexpr bool direct_pairs = false;  // the tiered route; only the direct resident pair pack reserves no spares
    struct { unsigned residents; } tin{};
    struct { unsigned spare_slots; } bi{}, to{};
#include "spares.inc"
    return tin.residents == slots - to.spare_slots && bi.spare_slots == to.spare_slots &&
           to.spare_slots == std::max(spares, pressure_spares);
}

int batch_status(bool batch_solo, float value, unsigned hash) {
    struct Result { std::vector<float> logits; unsigned stream_hashes; };
    const Result rs[] = {{{value}, hash}};
    const std::vector<float> solo_logits[] = {{0.0F}};
    const unsigned solo_hashes[] = {7};
    constexpr unsigned k = 0;
#include "batch_check.inc"
    return 0;
}

bool test_history(std::uint32_t token) {
    strix::engram::Spec spec;
    spec.layer_ids = {1};
    spec.max_ngram_size = 3;
    spec.heads_per_order = 1;
    spec.moduli = {107, 109};
    spec.multipliers = {3, 5, 7};
    spec.compress = {0, 1, 2, 3};
    spec.row.elements = 1;
    Impl m;
    m.hasher = std::make_unique<EngramHasher>(spec);
    m.sequences[1].history = std::make_unique<EngramHasher>(spec);
    m.dec->engram_io = &m.io;
    std::array<std::uint64_t, 2> rows{}, expected{};
    EngramHasher serial(spec);
    serial.push(1, expected);
    serial.push(token, expected);
    m.hasher->push(1, rows);
    m.seq0().last_T = 1;
    m.hasher->push(2, rows);
    m.dec->pf_position = 1;
    m.dec->pf_token = 2;
    m.dec->pf_pending = true;
    select(m, 0);
    if (!m.dec->pf_pending || m.io.waits) return false;
    select(m, 1);
    if (m.dec->pf_pending || !m.io.waits || m.hasher->positions() != 0) return false;
    select(m, 0);
    m.hasher->push(token, rows);
    return rows == expected && m.hasher->positions() == serial.positions();
}
}  // namespace

int main() {
    Impl m;
    Impl::Seq other;
    bool ok = true;
    for (bool automatic : {true, false})
        if (!check_spares(4, 8, automatic) || !check_spares(8, 4, automatic)) {
            std::fprintf(stderr, "tier plan, budget and initial resident sets disagree\n");
            ok = false;
        }
    if (batch_status(true, 0.0F, 7) || !batch_status(true, -0.0F, 7) ||
        !batch_status(true, 0.0F, 8) || batch_status(false, 1.0F, 8)) {
        std::fprintf(stderr, "incorrect bitwise batch verification status\n");
        ok = false;
    }
    for (const bool fast : {false, true, false}) {
        if (!bind_graph(m, &m.selected, 16, fast) || bind_graph(m, &m.selected, 16, fast)) {
            std::fprintf(stderr, "incorrect graph reuse for fast attention %d\n", fast);
            ok = false;
        }
    }
    if (!bind_graph(m, &other, 16, false) || !bind_graph(m, &other, 17, false)) ok = false;
    for (const auto token : {2U, 3U}) {
        if (!test_history(token)) {
            std::fprintf(stderr, "incorrect Engram history after slot switch, token %u\n", token);
            ok = false;
        }
    }
    return ok ? 0 : 1;
}
