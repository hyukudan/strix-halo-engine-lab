// Hy4-flash verify rows (device side), included INSIDE struct Forward::Impl (hy4_hip_forward.hip): the rows stages reuse
// the step's private helpers (linear, norm, engram, index_keys, index_select) and caches. Contract and host replay:
// hy4_hip_rows.hpp. No kernel of its own: every launch is the step's shared entry, with Rows = R where the entry's
// per-row arithmetic does not depend on the row count:
//  - Q8_0 Linears: shared q8_rows with a Rows = R Site (q8_rows::LinearRowsF32, the stock site of the step's LinearF32): every (output,
//    row) accumulator gets the same products in the same column order and the same lane / leaf tree for any Rows
//    (hip_q8_rows_gemv.hpp reduce: lane bits 16..1, leaf bits 2..0, whatever the pair count);
//  - absorb heads K_b / V_b: q8_rows launch_heads_rows_f32 (one launch for the R <= 8 rows; launch_heads admits 1..8 rows);
//  - other Linears (router): launch_hip_dense_rows with rows = R (rows tile, w5b: bits equal; row_loop = the reference);
//  - row-independent kernels in one launch over R rows: HC mixes / collapse / expand, rmsnorm (one block per row), rope
//    (positions[r]), cache row stores (positions iota + p0), query images, route wave, swiglu, epilogues, combine, the
//    kv latent rmsnorm (strided rows, one block per row);
//  - per row, in row order: indexer keys / select, flash at the row's own
//    position, routed experts (the C1 A8 probe / down admit one logical row), Engram (n-gram history up to the row).
// Cache stores of all R rows precede the rows' reads: legal because every ring is sized for the verify rows
// (rows::cache_rows -> layer_caches max_rows; rows::check_rewind replays it).

#include "core/engram_window_read.inc"
#include "attn_core/group_key_window.inc"
#include "attn_core/group_key_window_hip.inc"

struct PinnedRows {  // pinned host buffer owned by the verify rows (freed after the stream: ~Forward syncs first)
    void* p = nullptr;
    PinnedRows() = default;
    PinnedRows(const PinnedRows&) = delete;
    PinnedRows& operator=(const PinnedRows&) = delete;
    ~PinnedRows() {
        if (p) (void)hipHostFree(p);
    }
    void* get(std::size_t bytes, unsigned flags) {
        check(hipHostMalloc(&p, std::max<std::size_t>(bytes, 16U), flags), "verify rows pinned staging");
        return p;
    }
};
struct VerifyRows {
    std::uint32_t max = 0;               // ForwardOptions::verify_rows (0: no rows forward)
    std::uint32_t p0 = 0, rows = 0;      // the last pass (rows 0: committed)
    // Groups of a multi-slot pass (forward_groups): ng > 1 only inside it. Group g = rows [row0, row0 + rows) of slot
    // `slot` at positions pos0 ..; rpos[r] = row r's position (host), rpos_dev the same on the device (rope / RowBind).
    // ng == 1 is the lone sequence of every other path: rows 0 .. R-1 at p0 + r, the incumbent launches unchanged.
    std::uint32_t ng = 1;
    std::vector<strix::session::SlotBook::Group> grp;
    std::vector<std::uint32_t> rpos;
    std::uint32_t* rpos_dev = nullptr;
    float *x0 = nullptr, *x1 = nullptr, *u = nullptr, *xn = nullptr, *f = nullptr, *partial = nullptr;
    hcc::MixRow<kSub>* mix = nullptr;
    hcc::MixRow<kHead>* mixh = nullptr;
    float *gate = nullptr, *qa = nullptr, *qv = nullptr, *ckv = nullptr, *qfull = nullptr, *olat = nullptr, *o = nullptr;
    std::uint16_t* qt = nullptr;
    float *g = nullptr, *up = nullptr, *act = nullptr, *rlog = nullptr, *rw = nullptr, *z = nullptr, *rawdots = nullptr,
          *acc = nullptr, *routed = nullptr, *shared = nullptr, *logits = nullptr;
    std::uint32_t *ids = nullptr, *dpos = nullptr;
    std::uint32_t *ilists = nullptr, *list_ns = nullptr;  // [max] selection list / count of the selecting rows (one launch)
    // the selecting rows' indexer scratch (select_vrows): query [max][heads][dim], head weights [max][heads], score keys
    // [max][group_cap], top-byte histograms [max][256]
    float *iq = nullptr, *hwraw = nullptr;
    std::uint32_t *skeys = nullptr, *hist0 = nullptr;
    // routed experts of the window in the shared A8 union rows form (strix/moe/expert_union.hpp): per-row A8 scratch + plan
    std::uint8_t *ucodes = nullptr, *udeltas = nullptr, *usums = nullptr, *upout = nullptr, *udcodes = nullptr,
                 *uddeltas = nullptr, *udsums = nullptr, *uplan = nullptr;
    // the window's routed experts in the union rows form (each distinct expert read once; bitwise == the per-row loop).
    // Default from STRIX_HY4_ROWS_EXPERT_UNION; Forward::set_rows_expert_union overrides.
    bool expert_union = false;
    // Same-input Q8_0 verify-row attention group (STRIX_HY4_VERIFY_ATTN_GROUP) and paired FFN GLU (STRIX_HY4_VERIFY_Q8_GLU).
    bool attn_group = true;
    bool q8_glu = true;
    std::uint8_t* greedy_partials = nullptr;
    std::uint64_t greedy_bytes = 0;
    std::size_t engram_row_bytes = 0;
    PinnedRows pos_pin, reply_pin, engram_pin;
    std::uint32_t* pos_host = nullptr;          // [max][4] position words
    strix::HipGreedyRowsReply* device_replies = nullptr;
    strix::HipGreedyRowsReply* replies = nullptr;  // host-mapped coherent, [max]
    std::uint8_t* engram_host = nullptr;        // [max] x the step's Engram staging (one slot per ordinal)
    PinnedRows engram_window_pin;
    std::uint8_t* engram_window_host = nullptr;  // [ordinal][max][heads x dim]
    std::uint32_t* group_positions = nullptr;
    float* group_output = nullptr;
    std::uint8_t* erows = nullptr;              // [max][heads x dim] the window's Engram rows (batched form)
    float *e = nullptr, *kvout = nullptr, *ik = nullptr;  // [max] Engram prepared rows / kv rows (5 x hidden) / indexer key rows
    std::vector<float> logits_host;
    std::vector<std::uint32_t> greedy;
    bool logits_full = false;
};
VerifyRows vr;

void allocate_verify() {
    if (!vrows_graphs && strix::serve::resolve_forward_graph_opt_in("STRIX_HY4_WIDTH_GRAPHS"))
        vrows_graphs.emplace(2U * std::size_t{last - first} + 1U);
    const std::size_t R = vr.max, h = c.hidden, hmax = 64U * c.v_head, row = c.kv_lora + c.qk_rope, K = c.top_k, L = c.latent;
    const std::size_t qmax = 64U * std::size_t{c.qk_head()};
    vr.expert_union = rows::expert_union_enabled();
    vr.attn_group = rows::verify_attn_group_enabled();
    vr.q8_glu = rows::verify_q8_glu_enabled();
    vr.x0 = alloc<float>(R * 4U * h); vr.x1 = alloc<float>(R * 4U * h);
    vr.u = alloc<float>(R * h); vr.xn = alloc<float>(R * h); vr.f = alloc<float>(R * h);
    vr.partial = alloc<float>(std::max(hcc::mix_partial_floats<kSub>(vr.max, c.hidden), hcc::mix_partial_floats<kHead>(vr.max, c.hidden)));
    vr.mix = alloc<hcc::MixRow<kSub>>(R); vr.mixh = alloc<hcc::MixRow<kHead>>(R);
    vr.gate = alloc<float>(R * hmax); vr.qa = alloc<float>(R * c.q_lora); vr.qv = alloc<float>(R * qmax);
    vr.ckv = alloc<float>(R * row); vr.qfull = alloc<float>(R * 64U * row); vr.qt = alloc<std::uint16_t>(R * 64U * row);
    vr.olat = alloc<float>(R * 64U * c.kv_lora); vr.o = alloc<float>(R * hmax);
    vr.ilists = alloc<std::uint32_t>(R * kIndexListStride); vr.list_ns = alloc<std::uint32_t>(R);
    vr.iq = alloc<float>(R * kIdxHeads * kIdxDim); vr.hwraw = alloc<float>(R * kIdxHeads);
    vr.skeys = alloc<std::uint32_t>(R * std::max<std::size_t>(group_cap, 1U)); vr.hist0 = alloc<std::uint32_t>(R * 256U);
    const std::size_t ff = std::max(c.dense_ff, c.shared_ff);
    vr.g = alloc<float>(R * ff); vr.up = alloc<float>(R * ff); vr.act = alloc<float>(R * ff);
    vr.rlog = alloc<float>(R * c.experts); vr.rw = alloc<float>(R * K); vr.ids = alloc<std::uint32_t>(R * K);
    vr.z = alloc<float>(R * L); vr.rawdots = alloc<float>(R * K * L); vr.acc = alloc<float>(R * L);
    {
        const std::size_t I = c.expert_ff;
        vr.ucodes = alloc<std::uint8_t>(R * L); vr.udeltas = alloc<std::uint8_t>(R * (L / 32U) * 4U);
        vr.usums = alloc<std::uint8_t>(R * (L / 32U) * 4U); vr.upout = alloc<std::uint8_t>(R * K * 2U * I * 4U);
        vr.udcodes = alloc<std::uint8_t>(R * K * I); vr.uddeltas = alloc<std::uint8_t>(R * K * (I / 32U) * 4U);
        vr.udsums = alloc<std::uint8_t>(R * K * (I / 32U) * 4U);
        const auto plan_bytes = strix::moe_core::expert_batch_decode::selected()
            ? a8::compact_union_plan_bytes(vr.max, c.top_k, c.experts) : 0U;
        vr.uplan = alloc<std::uint8_t>(std::max<std::size_t>(plan_bytes, strix::moe::expert_union::plan_bytes));
    }
    vr.routed = alloc<float>(R * h); vr.shared = alloc<float>(R * h);
    vr.dpos = alloc<std::uint32_t>(4U * R);
    vr.rpos.resize(R);
    vr.rpos_dev = alloc<std::uint32_t>(R);
    // [R][4] position words, then [R] row positions (multi-slot passes only)
    vr.pos_host = static_cast<std::uint32_t*>(vr.pos_pin.get(5U * R * sizeof(std::uint32_t), hipHostMallocDefault));
    {
        const std::size_t eh = std::max<std::size_t>(1U, std::size_t{c.engram_heads()} * c.engram_dim);
        const std::size_t eh_raw = std::max<std::size_t>(1U, std::size_t{c.engram_heads()} * engram_raw_row_bytes());
        vr.erows = alloc<std::uint8_t>(R * eh_raw); vr.e = alloc<float>(R * eh); vr.kvout = alloc<float>(R * 5U * h);
        vr.ik = alloc<float>(R * kIdxDim);
    }
    vr.engram_row_bytes = std::max<std::size_t>(1U, c.engram_layers.size()) * c.engram_heads() * engram_raw_row_bytes();
    vr.engram_host = static_cast<std::uint8_t*>(vr.engram_pin.get(R * vr.engram_row_bytes, hipHostMallocDefault));
    if (verify_window && vr.max > 1U && !c.engram_layers.empty() &&
        strix::envcfg::flag("STRIX_ENGRAM_WINDOW_READ", true))
        vr.engram_window_host = static_cast<std::uint8_t*>(vr.engram_window_pin.get(R * vr.engram_row_bytes, hipHostMallocDefault));
    if (verify_window && vr.max > kIdxRatio && strix::envcfg::flag("STRIX_INDEX_GROUP_WINDOW", true)) {
        std::vector<std::uint32_t> starts(context / kIdxRatio);
        for (std::size_t group = 0; group < starts.size(); ++group) starts[group] = static_cast<std::uint32_t>(group * kIdxRatio);
        if (!starts.empty()) {
            vr.group_positions = alloc<std::uint32_t>(starts.size());
            vr.group_output = alloc<float>(((R + kIdxRatio - 1U) / kIdxRatio) * kIdxDim);
            check(hipMemcpy(vr.group_positions, starts.data(), starts.size() * sizeof(starts.front()), hipMemcpyHostToDevice),
                  "verify index group positions");
        }
    }
    if (last == c.layers) {
        vr.logits = alloc<float>(R * c.vocab);
        vr.greedy_bytes = strix::hip_greedy_rows_scratch_bytes(std::min(vr.max, strix::hip_greedy_rows_max), c.vocab);
        vr.greedy_partials = alloc<std::uint8_t>(vr.greedy_bytes);
        vr.replies = static_cast<strix::HipGreedyRowsReply*>(
            vr.reply_pin.get(R * sizeof(strix::HipGreedyRowsReply), hipHostMallocMapped | hipHostMallocCoherent));
        void* mapped_replies = nullptr;
        check(hipHostGetDevicePointer(&mapped_replies, vr.replies, 0), "verify reply mapping");
        vr.device_replies = static_cast<strix::HipGreedyRowsReply*>(mapped_replies);
    }
}

// The single-row stages that read Impl state (position, position words, xn, normalised q_a, Engram staging) run for
// verify row r; the previous state comes back at scope exit.
struct RowBind {
    Impl& m;
    std::uint32_t saved_pos;
    std::uint32_t* saved_dpos;
    float *saved_xn, *saved_qa;
    std::uint8_t* saved_stage;
    RowBind(Impl& impl, std::uint32_t r)
        : m(impl), saved_pos(impl.pos), saved_dpos(impl.dpos), saved_xn(impl.xn), saved_qa(impl.qa), saved_stage(impl.engram_stage) {
        impl.pos = impl.vr.ng > 1U ? impl.vr.rpos[r] : impl.vr.p0 + r;
        impl.dpos = impl.vr.dpos + 4U * r;
        impl.xn = impl.vr.xn + std::size_t{r} * impl.c.hidden;
        impl.qa = impl.vr.qa + std::size_t{r} * impl.c.q_lora;
        impl.engram_stage = impl.vr.engram_host + r * impl.vr.engram_row_bytes;
    }
    RowBind(const RowBind&) = delete;
    RowBind& operator=(const RowBind&) = delete;
    ~RowBind() {
        m.pos = saved_pos;
        m.dpos = saved_dpos;
        m.xn = saved_xn;
        m.qa = saved_qa;
        m.engram_stage = saved_stage;
    }
};

// linear() over R rows x[R][width] -> y[R][outputs] (tight rows); R == 1 is linear() itself.
void linear_vrows(const std::string& name, const float* x, std::uint32_t width, std::uint32_t outputs, std::uint32_t R, float* y,
                  bool round = true, const float* bias = nullptr) {
    if (R == 1U) {
        linear(name, x, width, outputs, y, round, bias);
        return;
    }
    if (rot_linear_rows(name, x, width, outputs, R, y, round, bias)) return;  // the step's rot-lut head/dense, R rows
    const auto& tw = t(name);
    // The FAST head copy (head_q8) is the step's decode head (linear("output.weight")): the verify rows read the same Q8_0
    // rows through the shared q8 rows form, so a row stays bitwise the step at that position with the copy on too.
    if (head_q8 != nullptr && name == "output.weight") {
        if (tw.dims.at(0) != width) throw std::runtime_error("hy4 hip forward: shape of " + name);
        linear_vrows_w(head_q8, 8U, x, width, outputs, R, y, round, bias);
        return;
    }
    if (tw.dims.at(0) != width || tw.bytes != row_bytes(tw.type, width) * outputs)
        throw std::runtime_error("hy4 hip forward: shape of " + name);
    linear_vrows_w(tw.p, tw.type, x, width, outputs, R, y, round, bias);
}
// The output rows [r.first, r.first + r.count) of a Linear over R rows -> y[R][r.count] (tight): a tensor-parallel share.
// Every output's arithmetic is independent of the range (the step's linear_rows over R rows).
void linear_vrows_range(const std::string& name, const float* x, std::uint32_t width, std::uint32_t outputs, htp::Range r,
                        std::uint32_t R, float* y, bool round = true) {
    const auto& tw = t(name);
    if (tw.dims.at(0) != width || r.first + r.count > outputs)
        throw std::runtime_error("hy4 hip forward: shape of " + name);
    const bool q8_head = head_q8 != nullptr && name == "output.weight";
    if (!q8_head && tw.bytes != row_bytes(tw.type, width) * outputs)
        throw std::runtime_error("hy4 hip forward: shape of " + name);
    const std::uint8_t* const base = q8_head ? head_q8 : tw.p;
    const std::uint32_t type = q8_head ? 8U : tw.type;
    const std::uint8_t* const wptr = base + row_bytes(type, width) * r.first;
    const auto n = static_cast<std::uint32_t>(r.count);
    if (R == 1U) linear(wptr, type, x, width, n, y, round);
    else linear_vrows_w(wptr, type, x, width, n, R, y, round, nullptr);
}
// linear_vrows over a weight pointer (R >= 2): rows of `outputs` weight rows of GGUF `type`.
void linear_vrows_w(const std::uint8_t* weights, std::uint32_t type, const float* x, std::uint32_t width, std::uint32_t outputs,
                    std::uint32_t R, float* y, bool round, const float* bias) {
    const std::size_t total = std::size_t{R} * outputs;
    if (type == 8U && width % 32U == 0U) {
        strix::q8_rows::launch_linear_rows_f32(weights, width, outputs, x, y, R, round && store_epilogue, bias, s);
        if (round && !store_epilogue) glu::launch_epilogue<glu::Round::bf16>(y, bias, outputs, total, y, s);
        check(hipGetLastError(), "q8 verify rows launch");
        return;
    }
    HipDenseRowsView v;
    v.x = x;
    v.input = HipActivationStorage::fp32;
    v.weights = weights;
    v.ggml_type = type;
    v.width = width;
    v.outputs = outputs;
    v.rows = R;
    v.out = y;
    launch_hip_dense_rows(v, s);
    if (round) glu::launch_epilogue<glu::Round::bf16>(y, bias, outputs, total, y, s);
    check(hipGetLastError(), "linear verify rows launch");
}
// Same-input Q8_0 verify-row projections (each a rounded linear_vrows / linear_vrows_range call) in ONE launch per
// <= 8-row window of the shared q8_rows::LinearGroupF32 / LinearGroupRowsF32<R>. Each part writes tight rows
// [R][p.r.count] starting at p.y (no + p.r.first offset, matching linear_vrows_range). Returns false without launching
// if any part cannot join the group (rot-lut, mixed/sliced IU4, mixed Q6, non-Q8_0, unaligned count, or switch off).
bool try_linear_group_vrows(const float* x, std::uint32_t width, std::uint32_t R,
                            std::initializer_list<GroupPart> parts) {
    if (!decode_fuse || !store_epilogue || !attn_group || !vr.attn_group || R == 0U || width % 32U != 0U ||
        parts.size() == 0U || parts.size() > strix::q8_rows::kMaxSegments || strix::q6p::iu4::tap_active())
        return false;
    std::array<strix::q8_rows::LinearGroupSegment, strix::q8_rows::kMaxSegments> segs{};
    std::size_t count = 0U, with_q6 = 0U, with_iu4 = 0U;
    for (const auto& p : parts) {
        if (rot_dense.count(p.name) != 0U) return false;
        const auto& weight = t(p.name);
        if (iu4.sources.count(weight.p) != 0U) {
            // The IU4 registry matches whole tensors by original address and row count.
            if (p.r.first != 0U || p.r.count != p.outputs) return false;
            ++with_iu4;
        }
        if (weight.type != 8U || weight.dims.at(0) != width || weight.bytes != row_bytes(8U, width) * p.outputs ||
            p.r.first > p.outputs || p.r.count == 0U || p.r.count > p.outputs - p.r.first || p.r.count % 4U != 0U)
            return false;
        with_q6 += q6.sources.count(weight.p);
        const auto seg_outputs = static_cast<std::uint32_t>(p.r.count);
        segs[count++] = {weight.p + row_bytes(8U, width) * p.r.first, seg_outputs, p.y, seg_outputs, nullptr, true};
    }
    if (with_iu4 != 0U && with_iu4 != count) return false;
    if (with_q6 != 0U && with_q6 != count) return false;
    strix::q8_rows::launch_linear_group_rows_f32(std::span<const strix::q8_rows::LinearGroupSegment>(segs.data(), count),
                                                 width, x, R, s);
    check(hipGetLastError(), "q8 verify rows group launch");
    return true;
}
// launch_heads_f32() over R rows: the shared window plan (one launch for the R <= 8 verify rows: the weight read once).
void absorb_vrows(const std::uint8_t* wt, std::uint32_t heads, std::uint32_t width, std::uint32_t head_outputs, const float* x,
                  std::uint32_t x_stride, std::size_t x_row, float* y, std::uint32_t y_stride, std::size_t y_row, std::uint32_t R) {
    strix::q8_rows::launch_heads_rows_f32(wt, heads, width, head_outputs, x, x_stride, x_row, y, y_stride, y_row, R, s);
}

// Engram of the window's R rows (rows vr.p0 .. vr.p0 + R - 1) into the stream vr.x0 [R][4 x hidden]: the host steps (n-gram
// hash, table read into the row's pinned slot) stay per row in row order; the device side is one launch per stage over the R
// rows: row prep (one wave per head row), engram_kv (shared rows Linear, the weight read once), inject (one block per row).
// Every stage's per-row arithmetic does not depend on the row count, so a row keeps the bits of the single-row engram().
// A window with a masked (pad) row, or R = 1, runs the per-row path.
// f(row0, rows, p0) once per group of the pass with the group's slot bound (one group: rows 0 .. R-1 at vr.p0).
template <class F>
void for_groups(std::uint32_t R, F&& fn) {
    if (vr.ng <= 1U) {
        fn(0U, R, vr.p0);
        return;
    }
    for (std::uint32_t i = 0; i < vr.ng; ++i) {
        const auto& grp = vr.grp[i];
        bind_slot(grp.slot);
        fn(grp.row0, grp.rows, grp.pos0);
    }
}
// Row positions of the pass on the device: the iota table for one group, the uploaded rows for several.
const std::uint32_t* vrows_positions() const { return vr.ng > 1U ? vr.rpos_dev : iota + vr.p0; }
// Host position of verify row i (RowBind's rule).
std::uint32_t vrow_position(std::uint32_t i) const { return vr.ng > 1U ? vr.rpos[i] : vr.p0 + i; }

using VrowsSelection = std::array<std::pair<std::uint32_t*, std::uint32_t*>, rows::kMaxVerifyRows>;
// index_select(l, true, row slot) of the selecting verify rows [row0 + a, row0 + n) of one slot group, each stage one launch
// over the rows (the prompt window's index_select_rows form): rows Linear q_b, rope, rows Linear head weights, histogram
// clear, score scan over (tiles, rows), then one G6 select per run of output slots at the list stride (list_run_end).
// Row r's output slot is the one index_select picks, taken in row order: its DFly2 capture slot, else the window's row
// slot. A row's bits do not depend on the row count: the q8 rows Linear keeps the step's bits per row (linear_vrows), the
// score CTA (tile, row) and the select block of a row read only that row's query, weights, keys, histogram and tpos[r].
// sel[r] (r in [a, n)) receives the row's list / count. 6 launches per selecting row -> 5 + runs per group.
void select_vrows(std::uint32_t l, std::uint32_t row0, std::uint32_t a, std::uint32_t n, VrowsSelection& sel) {
    if (a >= n) return;
    namespace rp = strix::ops::rope;
    namespace gs = strix::attn_core::group_scan;
    const std::uint32_t i0 = row0 + a, m = n - a;
    std::array<gi::ListSlot, rows::kMaxVerifyRows> slots{};
    for (std::uint32_t r = a; r < n; ++r) {
        const std::uint32_t i = row0 + r, p = vrow_position(i);
        if (r > a && p != vrow_position(i - 1U) + 1U)
            throw std::logic_error("hy4 hip forward: verify rows of one group at non-consecutive positions");
        auto out = dfly_capture_output(l, p);
        if (out.first == ilist) out = {vr.ilists + std::size_t{i} * kIndexListStride, vr.list_ns + i};
        sel[r] = out;
        slots[r - a] = {reinterpret_cast<std::uintptr_t>(out.first), reinterpret_cast<std::uintptr_t>(out.second)};
    }
    const std::uint32_t* const tpos = vrows_positions() + i0;
    linear_vrows(blk(l, "indexer.attn_q_b.weight"), vr.qa + std::size_t{i0} * c.q_lora, c.q_lora, kIdxHeads * kIdxDim, m, vr.iq);
    const auto [cs_idx, sn_idx] = rope_tables_for_slot(bound, true, vrow_position(i0), vrow_position(i0) + m);
    rp::launch<rp::Round::bf16>({vr.iq, m, kIdxHeads, kIdxHeads * kIdxDim, kIdxDim, kIdxDim / 2U, kIdxDim / 4U, cs_idx, sn_idx, tpos, false}, s);
    linear_vrows(blk(l, "indexer.proj.weight"), vr.xn + std::size_t{i0} * c.hidden, c.hidden, kIdxHeads, m, vr.hwraw, false);
    check(hipMemsetAsync(vr.hist0, 0, std::size_t{m} * 256U * sizeof(std::uint32_t), s), "score histogram verify rows clear");
    const unsigned P = vrows_score_groups(vrow_position(i0), m);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gs::score_kernel<ScanView>), dim3((P + gs::kThreads - 1U) / gs::kThreads, m), dim3(gs::kThreads), 0, s,
                       ScanRows{gkeys[l], tpos}, static_cast<const float*>(vr.iq), static_cast<const float*>(vr.hwraw), vr.skeys, group_cap,
                       vr.hist0);
    check(hipGetLastError(), "group score verify rows launch");
    for (std::uint32_t r = 0; r < m;) {
        const std::uint32_t run_end = gi::list_run_end(slots.data(), r, m, kIndexListStride);
        strix::attn_core::group_select::enqueue_select<SelectView>(strix::attn_core::group_select::PositionRows{tpos + r}, run_end - r,
                                                                  vr.skeys + std::size_t{r} * group_cap, group_cap, vr.hist0 + std::size_t{r} * 256U,
                                                                  sel[a + r].first, sel[a + r].second, s);
        check(hipGetLastError(), "group select verify rows launch");
        r = run_end;
    }
}


static constexpr std::uint32_t kMaxVrowsEngramNgram = 8U;

[[nodiscard]] std::uint32_t engram_tail_at(
    std::uint32_t position,
    std::array<std::uint32_t, kMaxVrowsEngramNgram>& tail) const noexcept {
    const std::uint32_t max_n = std::min<std::uint32_t>(std::max<std::uint32_t>(1U, c.ngram), kMaxVrowsEngramNgram);
    const std::uint32_t n = std::min<std::uint32_t>(position, max_n - 1U) + 1U;
    for (std::uint32_t k = 0; k < n; ++k) {
        const std::uint32_t pos_k = position + 1U - n + k;
        tail[k] = engram_token_at(pos_k, tokens[pos_k]);
    }
    return n;
}

[[nodiscard]] strix::engram::StepPrefetch::Scope start_vrows_engram_async(std::uint32_t R, bool& preloaded) {
    preloaded = false;
    tp_engram_ex.reset();
    if (!engram_async || c.engram_layers.empty()) {
        cancel_bonus_engram();
        if (engram_reader) engram_reader->discard_speculative();
        return {};
    }
    const std::uint32_t saved_slot = bound;
    bool any_pad = false;
    std::vector<std::uint8_t> active(R, 1U);
    for_groups(R, [&](std::uint32_t row0, std::uint32_t nr, std::uint32_t p0) {
        for (std::uint32_t i = 0; i < nr; ++i) {
            if (engram_position_off(p0 + i, tokens[std::size_t{p0} + i])) {
                active[row0 + i] = 0U;
                any_pad = true;
            }
        }
    });
    if (vr.ng > 1U) bind_slot(saved_slot);

    const bool window = R >= 2U && verify_window && !any_pad;
    const bool use_window_buf = window && vr.engram_window_host != nullptr;
    const auto shard = (!any_pad && (R == 1U || use_window_buf)) ? tp_engram_shard_plan() : htp::EngramShardPlan{};
    std::uint32_t ord_begin = 0U, ord_count = 0U, ord_step = 1U;
    if (shard.active) {
        ord_begin = shard.local_ordinals.front();
        ord_count = static_cast<std::uint32_t>(shard.local_ordinals.size());
        ord_step = 2U;
    } else {
        std::tie(ord_begin, ord_count) = local_engram_ordinal_range();
    }
    if (ord_count == 0U) {
        cancel_bonus_engram();
        if (engram_reader) engram_reader->discard_speculative();
        return {};
    }
    ensure_engram_reader();
    if (!engram_reader) {
        cancel_bonus_engram();
        return {};
    }
    const std::uint32_t eheads = c.engram_heads();
    const std::size_t rb = engram_raw_row_bytes();
    const std::size_t bytes = std::size_t{eheads} * rb;

    strix::engram::StepPrefetch::StepPlan plan;
    plan.reader = engram_reader.get();
    plan.rows = R;
    plan.heads = eheads;
    plan.raw_row_bytes = rb;
    plan.speculative = true;
    plan.has_inactive_row = any_pad;
    if (any_pad) plan.row_active = active;
    plan.ordinals.reserve(ord_count);
    for (std::uint32_t k = 0; k < ord_count; ++k) {
        const std::uint32_t ord = ord_begin + k * ord_step;
        if (use_window_buf) {
            std::uint8_t* const dst = vr.engram_window_host + std::size_t{ord} * vr.max * bytes;
            plan.ordinals.push_back({ord, dst, bytes});
            if (shard.active) tp_engram_ex.local_host[ord] = dst;
        } else {
            std::uint8_t* const dst = vr.engram_host + std::size_t{ord} * bytes;
            plan.ordinals.push_back({ord, dst, vr.engram_row_bytes});
            if (shard.active) tp_engram_ex.local_host[ord] = dst;
        }
    }
    if (shard.active) {
        tp_engram_ex.active = true;
        tp_engram_ex.rows = R;
        tp_engram_ex.ord_bytes = std::size_t{R} * bytes;
        tp_engram_ex.plan = shard;
    }

    bool bonus_hit = false;
    if (vr.ng == 1U && active[0] != 0U) {
        const auto key = make_engram_bonus_key(
            vr.p0, std::span<const std::uint32_t>(tokens.data(), vr.p0), tokens[vr.p0], ord_begin, ord_count, ord_step);
        bonus_hit = engram_prefetch.consume_bonus(key, plan.ordinals, bytes, engram_reader.get());
    } else {
        cancel_bonus_engram();
    }
    if (!bonus_hit) {
        engram_reader->discard_speculative();
    } else if (R == 1U) {
        preloaded = true;
        return {};
    }

    plan.row_begin = bonus_hit ? 1U : 0U;
    std::size_t active_tail = 0U;
    for (std::uint32_t r = plan.row_begin; r < R; ++r)
        if (active[r] != 0U) ++active_tail;
    if (active_tail == 0U) {
        preloaded = true;
        return {};
    }
    plan.stage1_requests.reserve(active_tail * eheads);
    if (ord_count > 1U) plan.stage2_requests.reserve(active_tail * std::size_t{ord_count - 1U} * eheads);

    auto& row_ids = engram_row_ids;
    row_ids.resize(eheads);
    std::array<std::uint32_t, kMaxVrowsEngramNgram> tail{};
    for_groups(R, [&](std::uint32_t row0, std::uint32_t nr, std::uint32_t p0) {
        for (std::uint32_t i = 0; i < nr; ++i) {
            const std::uint32_t r = row0 + i;
            if (r < plan.row_begin || active[r] == 0U) continue;
            const std::uint32_t n = engram_tail_at(p0 + i, tail);
            const std::span<const std::uint32_t> tail_span(tail.data(), n);
            fill_engram_requests(tail_span, n - 1U, ord_begin, row_ids, plan.stage1_requests);
            for (std::uint32_t k = 1U; k < ord_count; ++k)
                fill_engram_requests(tail_span, n - 1U, ord_begin + k * ord_step, row_ids, plan.stage2_requests);
        }
    });
    if (vr.ng > 1U) bind_slot(saved_slot);

    if (!engram_ready) engram_ready.emplace();
    preloaded = true;
    return engram_prefetch.start(
        std::move(plan),
        [this](std::uint64_t seq) { engram_ready->publish(seq); },
        [this] { if (s) (void)hipStreamSynchronize(s); });
}

void engram_vrows(std::uint32_t l, std::uint32_t ordinal, std::uint32_t R,
                  bool preloaded = false, std::uint64_t wait_seq = 0U) {
    const bool remote_ready = tp_engram_ex.active && (tp_engram_ex.exchanged_mask & (1U << ordinal)) != 0U;
    if (!remote_ready && preloaded && wait_seq != 0U) engram_ready->wait_on_stream(s, wait_seq);
    const std::size_t n = 4U * std::size_t{c.hidden};
    // The window form needs every group's rows active for Engram (no pad token or image position).
    const std::uint32_t saved_slot = bound;
    bool window = R >= 2U && verify_window;
    if (window) {
        for_groups(R, [&](std::uint32_t, std::uint32_t nr, std::uint32_t p0) {
            for (std::uint32_t r = 0; window && r < nr; ++r)
                if (engram_position_off(p0 + r, tokens[std::size_t{p0} + r])) window = false;
        });
        if (vr.ng > 1U) bind_slot(saved_slot);
    }
    if (!window) {
        for (std::uint32_t r = 0; r < R; ++r) {
            if (vr.ng > 1U) bind_slot(slot_row_slot[r]);  // the row's own token history (before RowBind saves pos)
            const RowBind bind(*this, r);
            engram(l, ordinal, vr.x0 + r * n, true, r, preloaded, 0U);
        }
        return;
    }
    const std::uint32_t eheads = c.engram_heads();
    const std::size_t bytes = std::size_t{eheads} * engram_raw_row_bytes();
    const std::uint8_t* rows_dev = vr.erows;
    if (remote_ready) {
        rows_dev = tp.engram_remote + std::size_t{ordinal} * tp.engram_remote_stride;
    } else {
        auto& row_ids = engram_row_ids;
        row_ids.resize(eheads);
        std::array<std::uint32_t, kMaxVrowsEngramNgram> tail{};
        const auto request_row = [&](std::uint32_t position, auto& requests) {
            const std::uint32_t n = engram_tail_at(position, tail);
            fill_engram_requests(std::span<const std::uint32_t>(tail.data(), n), n - 1U, ordinal, row_ids, requests);
        };
        if (vr.engram_window_host != nullptr) {
            const std::span<std::uint8_t> host(vr.engram_window_host + std::size_t{ordinal} * vr.max * bytes,
                                               std::size_t{R} * bytes);
            if (!preloaded) {
                read_engram_window_speculative(*engram_reader, engram_row_requests, std::size_t{R} * eheads, host, eheads, [&](auto& requests) {
                    for_groups(R, [&](std::uint32_t, std::uint32_t nr, std::uint32_t p0) {
                        for (std::uint32_t r = 0; r < nr; ++r) request_row(p0 + r, requests);
                    });
                });
                if (vr.ng > 1U) bind_slot(saved_slot);
            }
            check(hipMemcpyAsync(vr.erows, host.data(), host.size(), hipMemcpyHostToDevice, s), "engram verify window upload");
        } else {
            for_groups(R, [&](std::uint32_t row0, std::uint32_t nr, std::uint32_t p0) {
                for (std::uint32_t r = row0; r < row0 + nr; ++r) {
                    const std::span<std::uint8_t> host(vr.engram_host + r * vr.engram_row_bytes + std::size_t{ordinal} * bytes, bytes);
                    if (!preloaded) {
                        auto& req = engram_row_requests;
                        req.clear();
                        request_row(p0 + (r - row0), req);
                        engram_reader->read_speculative(req, host, eheads, r);
                    }
                    check(hipMemcpyAsync(vr.erows + r * bytes, host.data(), host.size(), hipMemcpyHostToDevice, s), "engram verify rows upload");
                }
            });
            if (vr.ng > 1U) bind_slot(saved_slot);
        }
    }
    strix::engram::RowPrepView pv;
    pv.form = strix::engram::RowPrepForm::head_rms_bf16;
    pv.fmt = engram_row_format;
    pv.rows = rows_dev;
    pv.row_count = std::size_t{R} * eheads;
    pv.out = vr.e;
    pv.norm_weight = t(blk(l, "engram_lookup_norm.weight")).f();
    pv.heads = eheads;
    pv.eps = c.engram_norm_eps;
    enqueue_engram_head_rms(pv);
    linear_vrows(blk(l, "engram_kv.weight"), vr.e, eheads * c.engram_dim, 5U * c.hidden, R, vr.kvout, true, t(blk(l, "engram_kv_b.weight")).f());
    strix::engram::InjectView iv;
    iv.form = strix::engram::InjectForm::normalized_bf16;
    iv.stream = vr.x0;
    iv.kv = vr.kvout;
    iv.w0 = t(blk(l, "engram_gate.weight")).f();
    iv.w1 = engram_w1.at(l);
    iv.rows = R;
    iv.hidden = c.hidden;
    iv.copies = 4;
    iv.eps = c.engram_norm_eps;
    strix::engram::hip::enqueue_inject<strix::engram::InjectForm::normalized_bf16>(iv, s);
    check(hipGetLastError(), "engram verify rows launch");
}

void index_groups_vrows(std::uint32_t l, GroupKeyWindow groups) {
    constexpr std::uint64_t q8_square = std::uint64_t{kIdxDim} * (kIdxDim / 32U) * 34U;
    constexpr std::uint64_t bf16_square = std::uint64_t{kIdxDim} * kIdxDim * sizeof(std::uint16_t);
    const auto* ape = tensor_of(l, "indexer_compressor_ape.weight", 0U, std::uint64_t{kIdxRatio} * kIdxDim * sizeof(float)).f();
    const auto* nw = tensor_of(l, "indexer_compressor_norm.weight", 0U, std::uint64_t{kIdxDim} * sizeof(float)).f();
    const auto [cs_idx, sn_idx] = rope_tables_for_slot(
        bound, true, groups.first * kIdxRatio, (groups.first + groups.count - 1U) * kIdxRatio + 1U);
    const auto enqueue = [&](auto weights) {
        const PoolViewOf<decltype(weights)> view{tkeys[l], tk_rows[l].ring, iota + groups.first, weights, vr.group_output};
        check(publish_group_keys<strix::hip::arch::LaunchRequirement::Rdna3Layout>(
                  view, groups.count, vr.group_positions + groups.first, kIdxDim / 2U, kIdxDim / 4U,
                  cs_idx, sn_idx, gkeys[l], flag, s), "verify index groups publish");
    };
    if (t(blk(l, "indexer_compressor_value.weight")).type == kTypeBf16) {
        const auto& wv = tensor_of(l, "indexer_compressor_value.weight", kTypeBf16, bf16_square);
        const auto& wg = tensor_of(l, "indexer_compressor_gate.weight", kTypeBf16, bf16_square);
        enqueue(Bf16Ape{reinterpret_cast<const std::uint16_t*>(wv.p), reinterpret_cast<const std::uint16_t*>(wg.p), ape, nw, c.rms_eps});
    } else {
        const auto& wv = tensor_of(l, "indexer_compressor_value.weight", strix::hip_ggml::type_q8_0, q8_square);
        const auto& wg = tensor_of(l, "indexer_compressor_gate.weight", strix::hip_ggml::type_q8_0, q8_square);
        enqueue(Q8Ape{wv.p, wg.p, ape, nw, c.rms_eps});
    }
}

// The cache side of attention_vrows: rows vr.p0 .. vr.p0 + R - 1 of layer l's latent (kv_a -> kv norm -> rope -> store) and,
// indexed, its token / group keys, from vr.xn alone (never from the rows' attention or FFN output). attention_vrows calls
// it at this point of its launch order; nextn_rows calls it alone for the rows whose outputs the caller never reads.
void cache_vrows(std::uint32_t l, std::uint32_t R, bool kv_projected = false, bool ik_projected = false) {  // vr.xn -> latent[l] (+ tkeys[l] / gkeys[l])
    namespace rp = strix::ops::rope;
    namespace dcr = strix::attn_core::cache_rows;
    const std::uint32_t kl = c.kv_lora, rope = c.qk_rope, row = kl + rope;
    const bool idx = indexed_of(l);
    const std::uint32_t* positions = vrows_positions();
    const bool want_ik = idx && !dfly_block_id(l) && (R == 1U || verify_window);
    if (!kv_projected && !ik_projected && want_ik) {
        const GroupPart kv_part{blk(l, "attn_kv_a_mqa.weight"), row, {0U, row}, vr.ckv};
        const GroupPart ik_part{blk(l, "indexer.attn_k.weight"), kIdxDim, {0U, kIdxDim}, vr.ik};
        if (try_linear_group_vrows(vr.xn, c.hidden, R, {kv_part, ik_part})) {
            kv_projected = true;
            ik_projected = true;
        }
    }
    if (!kv_projected) linear_vrows(blk(l, "attn_kv_a_mqa.weight"), vr.xn, c.hidden, row, R, vr.ckv);
    const float* kvn = t(blk(l, "attn_kv_a_norm.weight")).f();
    // the R rows' kv norm in one launch (the shared strided row form: each row the bits of norm() on that row)
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(strix::ops::norm::rmsnorm_strided_kernel<NormTraits, 256>), dim3(R), dim3(256), 0, s,
                         vr.ckv, std::size_t{row}, kvn, 0, kl, c.rms_eps, vr.ckv, std::size_t{row});
    check(hipGetLastError(), "rmsnorm verify rows launch");
    if (vr.ng > 1U) {
        bool any_mrope = false;
        for (const auto& grp : vr.grp) {
            const auto* img = slot_image(grp.slot);
            if (img && grp.pos0 < img->override_until) { any_mrope = true; break; }
        }
        if (!any_mrope) {
            rp::launch<rp::Round::bf16>({vr.ckv, R, 1U, row, row, kl, rope / 2U, idx ? cos_idx : cos_swa, idx ? sin_idx : sin_swa, positions, false}, s);
        } else {
            for_groups(R, [&](std::uint32_t row0, std::uint32_t n, std::uint32_t p0) {
                const auto [cs, sn] = rope_tables_for_slot(bound, idx, p0, p0 + n);
                rp::launch<rp::Round::bf16>({vr.ckv + std::size_t{row0} * row, n, 1U, row, row, kl, rope / 2U, cs, sn, iota + p0, false}, s);
            });
        }
    } else {
        const auto [cs, sn] = rope_tables_for_slot(bound, idx, vr.p0, vr.p0 + R);
        rp::launch<rp::Round::bf16>({vr.ckv, R, 1U, row, row, kl, rope / 2U, cs, sn, positions, false}, s);
    }
    // each group's rows into its slot's caches (one group: the incumbent single store over the R rows)
    for_groups(R, [&](std::uint32_t row0, std::uint32_t n, std::uint32_t p0) {
        check(dcr::store_rows({vr.ckv + std::size_t{row0} * row, row, iota + p0, 0U, n, latent_rows[l], latent[l], flag}, s),
              "latent verify rows store");
    });
    if (idx && !dfly_block_id(l)) {  // a DFly2 block has no indexer: it never writes the KV-share layer's keys
        if (ik_projected || (R >= 2U && verify_window)) {
            // The R rows' token keys in one launch each (projection, norm: the weight read once over the rows of every
            // group, one block per row, the row's own bits); then per group the ring store into its slot and the group
            // tail for the rows that close a group, in row order.
            if (!ik_projected) linear_vrows(blk(l, "indexer.attn_k.weight"), vr.xn, c.hidden, kIdxDim, R, vr.ik);
            norm_rows(vr.ik, t(blk(l, "indexer.k_norm.weight")).f(), kIdxDim, R, vr.ik);
            for_groups(R, [&](std::uint32_t row0, std::uint32_t n, std::uint32_t p0) {
                check(dcr::store_rows({vr.ik + std::size_t{row0} * kIdxDim, kIdxDim, iota + p0, 0U, n, tk_rows[l], tkeys[l], flag}, s),
                      "token key verify rows store");
                if (vr.group_positions != nullptr) {
                    const auto closed = group_key_window(p0, n, kIdxRatio, tk_rows[l].ring);
                    if (closed.count > 1U) {
                        index_groups_vrows(l, closed);
                        return;
                    }
                }
                for (std::uint32_t r = 0; r < n; ++r) {
                    if (!rows::closes_group(p0 + r, kIdxRatio)) continue;
                    const RowBind bind(*this, row0 + r);
                    index_group(l);
                }
            });
        } else {
            for_groups(R, [&](std::uint32_t row0, std::uint32_t n, std::uint32_t) {
                for (std::uint32_t r = row0; r < row0 + n; ++r) {
                    const RowBind bind(*this, r);
                    index_keys(l, false);  // verify rows: no shared same-input projection ran, project here
                }
            });
        }
    }
}

// Text layers and the next-token block (l = c.layers, the rows form of nextn_rows): heads_of / indexed_of read its form.
void attention_vrows(std::uint32_t l, std::uint32_t R) {  // vr.xn -> vr.f
    namespace rp = strix::ops::rope;
    namespace dcr = strix::attn_core::cache_rows;
    const std::uint32_t H = heads_of(l), qk = c.qk_head(), kl = c.kv_lora, rope = c.qk_rope, vd = c.v_head, h = c.hidden;
    const bool idx = indexed_of(l);
    if (idx ? H != 32U : H != 64U) throw std::runtime_error("hy4 hip forward: head count outside the flash presets");
    const std::uint32_t row = kl + rope;
    const std::size_t qrow = std::size_t{H} * qk, orow = std::size_t{H} * vd, frow = std::size_t{H} * row, lrow = std::size_t{H} * kl;
    const std::uint32_t* positions = vrows_positions();  // positions[r] = p0 + r (one group), else row r's slot position
    const bool want_ik = idx && !dfly_block_id(l) && (R == 1U || verify_window);
    const GroupPart gate_part{blk(l, "attn_gate.weight"), H * vd, {0U, orow}, vr.gate};
    const GroupPart qa_part{blk(l, "attn_q_a.weight"), c.q_lora, {0U, c.q_lora}, vr.qa};
    const GroupPart kv_part{blk(l, "attn_kv_a_mqa.weight"), row, {0U, row}, vr.ckv};
    bool grouped = false;
    if (want_ik) {
        const GroupPart ik_part{blk(l, "indexer.attn_k.weight"), kIdxDim, {0U, kIdxDim}, vr.ik};
        grouped = try_linear_group_vrows(vr.xn, h, R, {gate_part, qa_part, kv_part, ik_part});
    } else {
        grouped = try_linear_group_vrows(vr.xn, h, R, {gate_part, qa_part, kv_part});
    }
    if (!grouped) {
        linear_vrows(blk(l, "attn_gate.weight"), vr.xn, h, H * vd, R, vr.gate);
        linear_vrows(blk(l, "attn_q_a.weight"), vr.xn, h, c.q_lora, R, vr.qa);
    }
    norm_rows(vr.qa, t(blk(l, "attn_q_a_norm.weight")).f(), c.q_lora, R, vr.qa);
    linear_vrows(blk(l, "attn_q_b.weight"), vr.qa, c.q_lora, H * qk, R, vr.qv);
    if (vr.ng > 1U) {
        bool any_mrope = false;
        for (const auto& grp : vr.grp) {
            const auto* img = slot_image(grp.slot);
            if (img && grp.pos0 < img->override_until) { any_mrope = true; break; }
        }
        if (!any_mrope) {
            const float* cs = idx ? cos_idx : cos_swa;
            const float* sn = idx ? sin_idx : sin_swa;
            rp::launch<rp::Round::bf16>({vr.qv, R, H, H * qk, qk, c.qk_nope, rope / 2U, cs, sn, positions, false}, s);
        } else {
            for_groups(R, [&](std::uint32_t row0, std::uint32_t n, std::uint32_t p0) {
                const auto [cs, sn] = rope_tables_for_slot(bound, idx, p0, p0 + n);
                rp::launch<rp::Round::bf16>({vr.qv + std::size_t{row0} * qrow, n, H, H * qk, qk, c.qk_nope, rope / 2U, cs, sn, iota + p0, false}, s);
            });
        }
    } else {
        const auto [cs, sn] = rope_tables_for_slot(bound, idx, vr.p0, vr.p0 + R);
        rp::launch<rp::Round::bf16>({vr.qv, R, H, H * qk, qk, c.qk_nope, rope / 2U, cs, sn, positions, false}, s);
    }
    cache_vrows(l, R, grouped, grouped && want_ik);
    const auto& kb = t(blk(l, "attn_k_b.weight"));
    if (kb.type == 8U) absorb_vrows(kb.p, H, c.qk_nope, kl, vr.qv, qk, qrow, vr.qfull, row, frow, R);
    else {  // one grouped launch per row over the H head slices (the step's form; bitwise == one linear() per head)
        const auto kb_head = row_bytes(kb.type, c.qk_nope) * kl;
        for (std::uint32_t r = 0; r < R; ++r)
            linear_groups(kb.p, kb.type, kb_head, H, nullptr, H, vr.qv + r * qrow, qk, c.qk_nope, kl, vr.qfull + r * frow, row);
    }
    check(hipMemcpy2DAsync(vr.qfull + kl, row * 4U, vr.qv + c.qk_nope, qk * 4U, rope * 4U, std::size_t{H} * R, hipMemcpyDeviceToDevice, s),
          "q rope copy rows");
    check(dcr::store_rows({vr.qfull, row, nullptr, 0U, H * R, {row, 0U}, vr.qt, flag}, s), "query operand images");
    const float* sinks = t(blk(l, "attn_sinks.weight")).f();
    // Flash: one launch over the rows that need no per-row selection (vrows_flash_split), as forward_rows does. The core
    // runs one work-group per (row, head group) and a work-group reads only its own row's query, list and count, so a
    // row's output bits do not depend on the grid; the batched launch lets the rows' 1-2 work-groups run side by side
    // instead of one launch after another (41 R flash launches per pass -> 41 + the selecting rows).
    // Several groups (multi-slot pass): the same launches per group over its rows, on its slot's cache.
    for_groups(R, [&](std::uint32_t row0, std::uint32_t n, std::uint32_t p0) {
        std::uint16_t* const g_qt = vr.qt + std::size_t{row0} * frow;
        float* const g_olat = vr.olat + std::size_t{row0} * lrow;
        if (dfly_block_id(l) && !gi::dense(preset::indexer, p0 - 1U)) {
            const auto offset = dfly_selection(l - df.first, p0 - 1U);
            const auto& history = df.history[bound];
            DsaDraftPolicy::Args a{latent[l], history.lists + offset * kIndexListStride, history.counts + offset,
                                   0U, p0, 0U, 0U, g_qt, sinks, g_olat};
            strix::attn_core::sparse::launch_flash_rows<DsaDraftPolicy, 32U>(a, n * DsaSpec::kGroups, s, kIndexListStride + n);
            check(hipGetLastError(), "flash draft rows launch");
            return;
        }
        const VrowsFlashSplit fs = dfly_block_id(l) ? VrowsFlashSplit{n, 0U} : vrows_flash_split(idx, p0, n);
        if (fs.batched != 0U) {
            if (idx) {  // the causal prefix: list = iota (stride 0), length of row r = iota[p0 + 1 + r] = p0 + r + 1
                DsaPolicy::Args a{latent[l], iota, iota + p0 + 1U, 0U, 0U, 0U, 0U, g_qt, sinks, g_olat};
                strix::attn_core::sparse::launch_flash_rows<DsaPolicy, 32U>(a, fs.batched * DsaSpec::kGroups, s, p0 + fs.batched);
            } else {  // window rows: row r at position p0 + r
                SwaPolicy::Args a{latent[l], nullptr, nullptr, 0U, p0, c.window, latent_rows[l].ring - 1U, g_qt, sinks, g_olat};
                strix::attn_core::sparse::launch_flash_rows<SwaPolicy, 32U>(a, fs.batched * SwaSpec::kGroups, s,
                                                                            std::min(p0 + fs.batched, c.window));
            }
            check(hipGetLastError(), "flash verify rows launch");
        }
        // selecting rows: each row's selection into its own slot (its DFly2 capture slot, else the window's row slot) by
        // one rows launch per stage (select_vrows), then one flash launch per run of slots at one stride (list_run_end;
        // bitwise one launch per row).
        VrowsSelection sel{};
        std::array<gi::ListSlot, rows::kMaxVerifyRows> slots{};
        select_vrows(l, row0, fs.batched, n, sel);
        for (std::uint32_t r = fs.batched; r < n; ++r)
            slots[r] = {reinterpret_cast<std::uintptr_t>(sel[r].first), reinterpret_cast<std::uintptr_t>(sel[r].second)};
        for (std::uint32_t r = fs.batched; r < n;) {
            const std::uint32_t run_end = gi::list_run_end(slots.data(), r, n, kIndexListStride);
            DsaPolicy::Args a{latent[l], sel[r].first, sel[r].second, kIndexListStride, 0U, 0U, 0U, g_qt + r * frow, sinks, g_olat + r * lrow};
            strix::attn_core::sparse::launch_flash_rows<DsaPolicy, 32U>(a, (run_end - r) * DsaSpec::kGroups, s, index_list_tokens(p0 + run_end - 1U));
            check(hipGetLastError(), "flash verify selecting rows launch");
            r = run_end;
        }
    });
    const auto& vb = t(blk(l, "attn_v_b.weight"));
    if (vb.type == 8U) absorb_vrows(vb.p, H, kl, vd, vr.olat, kl, lrow, vr.o, vd, orow, R);
    else {  // one grouped launch per row (the step's form)
        const auto vb_head = row_bytes(vb.type, kl) * vd;
        for (std::uint32_t r = 0; r < R; ++r)
            linear_groups(vb.p, vb.type, vb_head, H, nullptr, H, vr.olat + r * lrow, kl, kl, vd, vr.o + r * orow, vd);
    }
    glu::launch_epilogue<glu::Round::bf16>(vr.o, nullptr, H * vd, R * orow, vr.o, s);
    glu::launch_sigmoid_gate<glu::DeclaredExp, glu::Round::bf16>(vr.o, vr.gate, R * orow, vr.o, s);
    linear_vrows(blk(l, "attn_output.weight"), vr.o, H * vd, h, R, vr.f);
    norm_rows(vr.f, t(blk(l, "post_attention_norm.weight")).f(), h, R, vr.f);
    check(hipGetLastError(), "attention verify rows launch");
}

// The step's routed experts for one row: A8 probe (gate + up) and down raw dots of the row's top-k -> raw[K][latent].
void expert_row(std::uint32_t l, const float* z_r, const std::uint32_t* ids_r, float* raw_r, std::uint32_t kslots = 0U) {
    const std::uint32_t nk = kslots != 0U ? kslots : c.top_k;  // a TP rank's share: its top_k / 2 slots
    if (w4a4_int4_decode_active(l)) {
        experts_decode_w4a4_row(l, z_r, ids_r, raw_r, nk);
        return;
    }
    const auto& wg = t(blk(l, "ffn_gate_exps.weight"));
    const auto& wu = t(blk(l, "ffn_up_exps.weight"));
    const auto& wd = t(blk(l, "ffn_down_exps.weight"));
    std::uint32_t* const ps = dstatus_all + 8U * std::size_t{l};
    std::uint32_t* const ds = ps + 4;
    const auto dev = [](const void* p, std::uint64_t bytes) { return a8::DeviceBytes{reinterpret_cast<std::uintptr_t>(p), bytes}; };
    const std::uint64_t K = nk, I = c.expert_ff, L = c.latent;
    const a8::WeightOperand gate_op = weight_operand_of(wg.type);
    const a8::WeightOperand up_op = weight_operand_of(wu.type);
    const a8::WeightOperand down_op = weight_operand_of(wd.type);
    if (int4_g128_fp32_ref && gate_op == a8::WeightOperand::int4_g128 &&
        up_op == a8::WeightOperand::int4_g128 && down_op == a8::WeightOperand::int4_g128) {
        const a8::Int4G128Fp32RefShape rs{c.latent, c.expert_ff, c.experts, nk, 1U};
        const a8::Int4G128Fp32RefBindings rb{z_r, wg.p, wu.p, wd.p, ids_r, nullptr, pout, raw_r, nullptr, ps};
        a8::enqueue_int4_g128_fp32_reference(rs, a8::InputKind::fp32, c.swiglu_limit, rb, s);
        return;
    }
    a8::Request rq;
    rq.enabled = true;
    rq.approved_numerical_identity = a8::numerical_identity_for_gate(gate_op);
    rq.input = a8::InputKind::fp32;
    rq.shape = {c.latent, c.expert_ff, c.experts, nk, 1U};
    rq.gate_type = a8::ggml_type_of(gate_op);
    rq.up_type = a8::ggml_type_of(up_op);
    rq.gate_operand = gate_op;
    rq.up_operand = up_op;
    a8::Bindings b{dev(z_r, L * 4U), dev(wg.p, wg.bytes), dev(wu.p, wu.bytes), dev(ids_r, K * 4U), dev(pcodes, L),
                   dev(pdeltas, L / 32U * 4U), dev(psums, L / 32U * 4U), dev(ps, 4U), dev(pout, K * 2U * I * 4U)};
    a8::enqueue_probe(rq, b, s);
    a8::DownRequest dq;
    dq.enabled = true;
    dq.approved_numerical_identity = a8::down_numerical_identity(down_op);
    dq.shape = {c.latent, c.expert_ff, c.experts, nk};
    dq.weight_type = a8::ggml_type_of(down_op);
    dq.weight_operand = down_op;
    dq.swiglu_limit = c.swiglu_limit;
    dq.allow_graph_capture = true;
    a8::DownBindings db{dev(pout, K * 2U * I * 4U), dev(wd.p, wd.bytes), dev(ids_r, K * 4U), dev(dcodes, K * I),
                        dev(ddeltas, K * I / 32U * 4U), dev(dsums, K * I / 32U * 4U), dev(raw_r, K * L * 4U), dev(ds, 4U), {0U, 0U}};
    a8::enqueue_down_activation_quantize(dq, db, s);
    a8::enqueue_down_rawdots(dq, db, s);
}

// The window's routed experts in the shared union rows form: every distinct expert of the R rows is read once (Q4_K / int4_g128
// gate / up, K-quant / int4_g128 down) and the rows that chose it are computed with their own A8 codes: raw[r][K][latent]
// bitwise == expert_row(r) for every r (tests/hip_moe_a8_union_tests.hip, tests/hip_moe_int4_g128_tests.hip);
// 5 launches per layer instead of 5 x R.
void expert_rows_union(std::uint32_t l, std::uint32_t R, const std::uint32_t* row_ids = nullptr, std::uint32_t kslots = 0U,
                       float* raw_out = nullptr, const float* input = nullptr) {
    // A TP share passes its own ids. The compact plan covers the entire forward.
    const std::uint32_t nk = kslots != 0U ? kslots : c.top_k;
    const std::uint32_t* const sid = row_ids != nullptr ? row_ids : vr.ids;
    float* const raw = raw_out != nullptr ? raw_out : vr.rawdots;
    const bool compact = strix::moe_core::expert_batch_decode::selected();
    if (w4a4_int4_decode_active(l)) {
        std::uint32_t* const ps = dstatus_all + 8U * std::size_t{l};
        std::uint32_t* const ds = ps + 4;
        w4_int4::DecodeUnionArgs args{};
        args.bank = &*w4a4_int4_layers[l];
        args.input = input ? input : vr.z;
        args.routes = sid;
        args.rows = R;
        args.top_k = nk;
        args.swiglu_limit = c.swiglu_limit;
        args.tok_a8 = {reinterpret_cast<std::int8_t*>(vr.ucodes), reinterpret_cast<float*>(vr.udeltas),
                       reinterpret_cast<std::int32_t*>(vr.usums)};
        args.pout = reinterpret_cast<float*>(vr.upout);
        args.inner_a8 = {reinterpret_cast<std::int8_t*>(vr.udcodes), reinterpret_cast<float*>(vr.uddeltas),
                         reinterpret_cast<std::int32_t*>(vr.udsums)};
        args.rawdots = raw;
        args.plan_buf = vr.uplan;
        args.plan_bytes = compact ? a8::compact_union_plan_bytes(R, nk, c.experts)
                                  : strix::moe::expert_union::plan_bytes;
        args.compact_plan = compact;
        args.gate_status = ps;
        args.down_status = ds;
        check(w4_int4::enqueue_decode_w4a8_union(args, s), "w4a4 int4 decode union");
        return;
    }
    const auto& wg = t(blk(l, "ffn_gate_exps.weight"));
    const auto& wu = t(blk(l, "ffn_up_exps.weight"));
    const auto& wd = t(blk(l, "ffn_down_exps.weight"));
    const a8::WeightOperand gate_op = weight_operand_of(wg.type);
    const a8::WeightOperand up_op = weight_operand_of(wu.type);
    const a8::WeightOperand down_op = weight_operand_of(wd.type);
    std::uint32_t* const ps = dstatus_all + 8U * std::size_t{l};
    std::uint32_t* const ds = ps + 4;
    const auto dev = [](const void* p, std::uint64_t bytes) { return a8::DeviceBytes{reinterpret_cast<std::uintptr_t>(p), bytes}; };
    const std::uint64_t K = nk, I = c.expert_ff, L = c.latent, n = R;
    const auto layout = compact ? a8::UnionPlanLayout::compact : a8::UnionPlanLayout::row_mask;
    const auto plan = dev(vr.uplan, compact ? a8::compact_union_plan_bytes(R, nk, c.experts)
                                          : strix::moe::expert_union::plan_bytes);
    a8::Request rq;
    rq.enabled = true;
    rq.approved_numerical_identity = a8::numerical_identity_for_gate(gate_op);
    rq.input = a8::InputKind::fp32;
    rq.shape = {c.latent, c.expert_ff, c.experts, nk, R};
    rq.gate_type = a8::ggml_type_of(gate_op);
    rq.up_type = a8::ggml_type_of(up_op);
    rq.gate_operand = gate_op;
    rq.up_operand = up_op;
    a8::Bindings b{dev(input ? input : vr.z, n * L * 4U), dev(wg.p, wg.bytes), dev(wu.p, wu.bytes), dev(sid, n * K * 4U), dev(vr.ucodes, n * L),
                   dev(vr.udeltas, n * (L / 32U) * 4U), dev(vr.usums, n * (L / 32U) * 4U), dev(ps, 4U), dev(vr.upout, n * K * 2U * I * 4U)};
    a8::enqueue_probe_union(rq, b, plan, s, layout);
    a8::DownRequest dq;
    dq.enabled = true;
    dq.approved_numerical_identity = a8::down_numerical_identity(down_op);
    dq.shape = {c.latent, c.expert_ff, c.experts, nk};
    dq.weight_type = a8::ggml_type_of(down_op);
    dq.weight_operand = down_op;
    dq.swiglu_limit = c.swiglu_limit;
    dq.allow_graph_capture = true;
    a8::DownBindings db{dev(vr.upout, n * K * 2U * I * 4U), dev(wd.p, wd.bytes), dev(sid, n * K * 4U), dev(vr.udcodes, n * K * I),
                        dev(vr.uddeltas, n * K * (I / 32U) * 4U), dev(vr.udsums, n * K * (I / 32U) * 4U),
                        dev(raw, n * K * L * 4U), dev(ds, 4U), {0U, 0U}};
    a8::enqueue_down_activation_quantize_union(dq, db, R, plan, s, layout);
    a8::enqueue_down_rawdots_union(dq, db, R, plan, s, layout);
}

// Same-input Q8_0 verify-row GLU group (optional plain projection + gate/up -> BF16 epilogue + SwiGLU) in ONE launch
// per <= 8-row window of the shared glu::Q8RowsGluPair. Every (output, row) keeps the exact bits of separate
// linear_vrows + launch_swiglu. TP changes the gate/up output slice only.
bool q8_vrows_glu(std::uint32_t l, const char* gate_name, const char* up_name, std::uint32_t ff,
                  std::size_t first_out, std::size_t count, std::uint32_t R, float* act_out,
                  const char* plain_name = nullptr, std::uint32_t plain_outputs = 0U, float* plain_out = nullptr) {
    if (!decode_fuse || !store_epilogue || !vr.q8_glu || R == 0U || count == 0U || first_out > ff ||
        count > ff - first_out || c.hidden % 32U != 0U || strix::q6p::iu4::tap_active())
        return false;
    if (plain_name != nullptr && (plain_outputs == 0U || plain_outputs % 2U != 0U || plain_out == nullptr))
        return false;
    const std::string gn = blk(l, gate_name), un = blk(l, up_name);
    if (rot_dense.count(gn) != 0U || rot_dense.count(un) != 0U) return false;
    const auto& wg = t(gn);
    const auto& wu = t(un);
    const auto pitch = row_bytes(8U, c.hidden);
    if (wg.type != 8U || wu.type != 8U || wg.dims.at(0) != c.hidden || wu.dims.at(0) != c.hidden ||
        wg.bytes != pitch * ff || wu.bytes != pitch * ff ||
        !strix::decode::original_q8_only(q6.sources, iu4.sources, {wg.p, wu.p}))
        return false;
    const std::uint8_t* wp_ptr = nullptr;
    if (plain_name != nullptr) {
        const std::string pn = blk(l, plain_name);
        if (rot_dense.count(pn) != 0U) return false;
        const auto& wp = t(pn);
        if (wp.type != 8U || wp.dims.at(0) != c.hidden || wp.bytes != pitch * plain_outputs ||
            !strix::decode::original_q8_only(q6.sources, iu4.sources, {wp.p}))
            return false;
        wp_ptr = wp.p;
    }
    const auto* const wg_ptr = wg.p + pitch * first_out;
    const auto* const wu_ptr = wu.p + pitch * first_out;
    const auto count_u32 = static_cast<std::uint32_t>(count);
    std::uint32_t first_row = 0U;
    const auto run = [&]<unsigned Rows>() {
        const auto site = glu::q8_rows_glu_pair<glu::DeclaredExp, glu::Round::bf16, Rows>(
            vr.xn + std::size_t{first_row} * c.hidden, c.hidden, wp_ptr, plain_outputs,
            wp_ptr ? plain_out + std::size_t{first_row} * plain_outputs : nullptr,
            wg_ptr, wu_ptr, count_u32, act_out + std::size_t{first_row} * count, glu::no_clamp);
        strix::q8_rows::launch(site, false, s);
    };
    while (R - first_row >= strix::decode::kQ8WindowRows) {
        run.template operator()<strix::decode::kQ8WindowRows>();
        first_row += strix::decode::kQ8WindowRows;
    }
    switch (R - first_row) {
    case 1U: run.template operator()<1U>(); break;
    case 2U: run.template operator()<2U>(); break;
    case 3U: run.template operator()<3U>(); break;
    case 4U: run.template operator()<4U>(); break;
    case 5U: run.template operator()<5U>(); break;
    case 6U: run.template operator()<6U>(); break;
    case 7U: run.template operator()<7U>(); break;
    default: break;
    }
    check(hipGetLastError(), "paired Q8 verify GLU");
    return true;
}

void ffn_vrows(std::uint32_t l, std::uint32_t R) {  // vr.xn -> vr.f
    const std::uint32_t h = c.hidden;
    if (dense_of(l)) {
        if (!q8_vrows_glu(l, "ffn_gate.weight", "ffn_up.weight", c.dense_ff, 0U, c.dense_ff, R, vr.act)) {
            linear_vrows(blk(l, "ffn_gate.weight"), vr.xn, h, c.dense_ff, R, vr.g);
            linear_vrows(blk(l, "ffn_up.weight"), vr.xn, h, c.dense_ff, R, vr.up);
            glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(vr.g, vr.up, std::size_t{R} * c.dense_ff, glu::no_clamp, vr.act, s);
        }
        linear_vrows(blk(l, "ffn_down.weight"), vr.act, c.dense_ff, h, R, vr.f);
    } else {
        const std::size_t K = c.top_k, L = c.latent;
        linear_vrows(blk(l, "ffn_gate_inp.weight"), vr.xn, h, c.experts, R, vr.rlog, false);
        strix::moe_core::enqueue_route_wave<preset::route, glu::DeclaredExp>(vr.rlog, t(blk(l, "exp_probs_b.bias")).f(), vr.ids, vr.rw, R, s);
        strix::moe_core::route_tap(l, R, c.top_k, c.experts, vr.ids, vr.rw, s);
        const bool shared_fused = q8_vrows_glu(l, "ffn_gate_shexp.weight", "ffn_up_shexp.weight", c.shared_ff, 0U, c.shared_ff,
                                               R, vr.act, "ffn_routed_down.weight", c.latent, vr.z);
        if (!shared_fused) linear_vrows(blk(l, "ffn_routed_down.weight"), vr.xn, h, c.latent, R, vr.z);
        if (w4a4_int4_decode_active(l)) {
            if (vr.expert_union && R > 1U) {
                const auto width = strix::moe_core::expert_batch_decode::selected() ? R : strix::moe::expert_union::max_rows;
                for (std::uint32_t base = 0; base < R; base += width) {
                    const auto at = std::size_t{base};
                    expert_rows_union(l, std::min(width, R - base), vr.ids + at * K, c.top_k,
                                      vr.rawdots + at * K * L, vr.z + at * L);
                }
            } else {
                for (std::uint32_t r = 0; r < R; ++r) expert_row(l, vr.z + r * L, vr.ids + r * K, vr.rawdots + r * K * L);
            }
        } else {
            const auto& wg = t(blk(l, "ffn_gate_exps.weight"));
            const auto& wu = t(blk(l, "ffn_up_exps.weight"));
            const auto& wd = t(blk(l, "ffn_down_exps.weight"));
            const a8::WeightOperand gate_op = weight_operand_of(wg.type);
            const a8::WeightOperand up_op = weight_operand_of(wu.type);
            const a8::WeightOperand down_op = weight_operand_of(wd.type);
            const bool union_gate_ok =
                (gate_op == a8::WeightOperand::q4_k || gate_op == a8::WeightOperand::int4_g128) && up_op == gate_op;
            const bool union_down_ok = down_op == a8::WeightOperand::q4_k || down_op == a8::WeightOperand::q6_k ||
                                       down_op == a8::WeightOperand::int4_g128;
            const bool use_fp32_ref = int4_g128_fp32_ref && gate_op == a8::WeightOperand::int4_g128 &&
                                      up_op == a8::WeightOperand::int4_g128 && down_op == a8::WeightOperand::int4_g128;
            if (rot_moe_active(l))
                experts_rot_lut(l, R, vr.z, vr.ids, vr.rawdots);
            // The union reader below cannot decode these operands. Batching needs a dense
            // reader with row-strided inputs, IDs and outputs, preserving each row's reduction.
            else if (wg.type == kTypeBf16 || wg.type == 8U)  // next-token block (BF16 or compact Q8_0)
                for (std::uint32_t r = 0; r < R; ++r)
                    experts_dense(wg, wu, wd, vr.z + r * L, vr.ids + r * K, vr.rawdots + r * K * L);
            else if (!use_fp32_ref && vr.expert_union && R > 1U && union_gate_ok && union_down_ok) {
                const auto width = strix::moe_core::expert_batch_decode::selected() ? R : strix::moe::expert_union::max_rows;
                for (std::uint32_t base = 0; base < R; base += width) {
                    const auto at = std::size_t{base};
                    expert_rows_union(l, std::min(width, R - base), vr.ids + at * K, c.top_k,
                                      vr.rawdots + at * K * L, vr.z + at * L);
                }
            }
            else
                for (std::uint32_t r = 0; r < R; ++r) expert_row(l, vr.z + r * L, vr.ids + r * K, vr.rawdots + r * K * L);
        }
        if (verify_combine_fuse) {
            strix::moe_core::enqueue_combine_rounded_eo<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(
                vr.rw, vr.rawdots, nullptr, vr.acc, R, s);
        } else {
            glu::launch_epilogue<glu::Round::bf16>(vr.rawdots, nullptr, L, R * K * L, vr.rawdots, s);
            strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(
                vr.rw, vr.rawdots, nullptr, vr.acc, R, s);
        }
        linear_vrows(blk(l, "ffn_routed_up.weight"), vr.acc, c.latent, h, R, vr.routed);
        if (!shared_fused && !q8_vrows_glu(l, "ffn_gate_shexp.weight", "ffn_up_shexp.weight", c.shared_ff, 0U, c.shared_ff, R, vr.act)) {
            linear_vrows(blk(l, "ffn_gate_shexp.weight"), vr.xn, h, c.shared_ff, R, vr.g);
            linear_vrows(blk(l, "ffn_up_shexp.weight"), vr.xn, h, c.shared_ff, R, vr.up);
            glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(vr.g, vr.up, std::size_t{R} * c.shared_ff, glu::no_clamp, vr.act, s);
        }
        linear_vrows(blk(l, "ffn_down_shexp.weight"), vr.act, c.shared_ff, h, R, vr.shared);
        strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(nullptr, vr.routed, vr.shared, vr.f, R, s);
    }
    norm_rows(vr.f, t(blk(l, "post_ffw_norm.weight")).f(), h, R, vr.f);
    check(hipGetLastError(), "ffn verify rows launch");
}

// ---- verify rows under tensor parallelism (Forward::enable_tp): the step's shares (attention() / ffn()) over R rows ----
// Each split result is written tight into this rank's slot of a tp.rows swap buffer ([R][count]: slot q = rank q's share),
// the shared gather swaps the two slots, and two 2D copies place them into the one-node [R][n] rows (slot q -> columns
// [q count, (q + 1) count), the order of htp::half). Every split output is a whole per-output / per-head / per-slot result
// of the same entry as the one-node rows form (Q8_0 / dense rows over an output range, absorb / flash over a head range,
// the A8 probe / down over a slot range), the joins are concatenations and the combine reads the 16 slot rows in slot
// order: bitwise the one-node pass. Replicated as in the step: q_a, the latent / indexer cache rows, the router, routed
// down / up, shared down, HC, norms, Engram, and full-logits passes of the head (greedy TP2 passes split the head
// across vocab halves and exchange only 8 B/row finite picks, matching step()'s exact split argmax).
float* tp_rows_mine(std::size_t slot_floats) const {
    return tp.rows + std::size_t{tp.flip} * 2U * tp.rows_slot + std::size_t{tp.rank} * slot_floats;
}
// The swap of a join. Every verify join carries BF16-rounded shares (rounded Linear rows, the BF16 gate / GLU / expert
// epilogues), so with tp.bf16 this rank's slot crosses as high halves (tp_join's wire; a word that is not a bfloat16
// raises the flag and the pass refuses) and the place widens them back: the FP32 words of the FP32 swap.
void tp_rows_swap(std::size_t slot_floats, std::size_t next_slot_floats = 0U) {
    tp.rows_piggy_buf = nullptr;
    tp.rows_piggy_stride = 0U;
    if (slot_floats > tp.rows_slot) throw std::logic_error("hy4 hip forward: tp verify rows join larger than its slot");
    float* const base = tp.rows + std::size_t{tp.flip} * 2U * tp.rows_slot;
    const std::size_t next_bytes = next_slot_floats ? tp_join_bytes(next_slot_floats) : 0U;
    if (tp.int8_wire) {
        namespace xiw = strix::xport::int8_g256_wire;
        tp.rows_wire_i8 = tp_wire_i8(slot_floats);
        const std::size_t w_words = xiw::contract::wire_words(slot_floats);
        const std::size_t w_bytes = xiw::contract::wire_bytes(slot_floats);
        const std::size_t mine = std::size_t{tp.rank} * slot_floats;
        check(xiw::enqueue_pack(base + mine, tp.rows_wire_i8 + std::size_t{tp.rank} * w_words, slot_floats, s),
              "tp verify rows join int8 pack");
        strix::xport::tp_join_exec::swap(tp.gather, s, tp.rows_wire_i8, w_bytes, w_bytes, tp.calls, next_bytes);
        return;
    }
    if (!tp.bf16) {
        strix::xport::tp_join_exec::swap(tp.gather, s, base, slot_floats * 4U, slot_floats * 4U, tp.calls, next_bytes);
        return;
    }
    tp.rows_wire = tp_wire(slot_floats);
    const std::size_t mine = std::size_t{tp.rank} * slot_floats;
    check(xbw::enqueue_pack(base + mine, tp.rows_wire + mine, slot_floats, flag, s), "tp verify rows join pack");
    strix::xport::tp_join_exec::swap(tp.gather, s, tp.rows_wire, bf16_wire::wire_bytes(slot_floats),
                                     bf16_wire::wire_bytes(slot_floats), tp.calls, next_bytes);
}
// Same as tp_rows_swap, but piggybacks this rank's local Engram ordinal on L0/L10 FFN joins (0 extra RTTs).
void tp_rows_swap_layer(std::size_t slot_floats, std::uint32_t layer, std::size_t next_slot_floats = 0U) {
    const int pair = tp_engram_ex.active ? htp::engram_exchange_pair_at_layer(tp_engram_ex.plan, layer) : -1;
    if (pair < 0) {
        tp_rows_swap(slot_floats, next_slot_floats);
        return;
    }
    if (slot_floats > tp.rows_slot) throw std::logic_error("hy4 hip forward: tp verify rows join larger than its slot");
    const std::uint32_t local_ord = htp::engram_local_ordinal_for_pair(static_cast<std::uint32_t>(pair), tp.rank);
    const std::uint32_t peer_ord = htp::engram_peer_ordinal_for_pair(static_cast<std::uint32_t>(pair), tp.rank);
    if (tp_engram_ex.job != nullptr) {
        if (const auto wseq = tp_engram_ex.job->wait_seq(local_ord); wseq != 0U) {
            engram_ready->wait_on_stream(s, wseq);
            tp_engram_ex.waited_mask |= (1U << local_ord);
        }
    }
    float* const base = tp.rows + std::size_t{tp.flip} * 2U * tp.rows_slot;
    const std::size_t mine = std::size_t{tp.rank} * slot_floats;
    const auto layout = htp::make_piggyback_layout(tp_join_bytes(slot_floats), tp_engram_ex.ord_bytes);
    std::uint8_t* const pbuf = tp_engram_wire_next(layout.slot_bytes);
    std::uint8_t* const slot_mine = pbuf + std::size_t{tp.rank} * layout.slot_bytes;
    std::uint8_t* const slot_peer = pbuf + std::size_t{1U - tp.rank} * layout.slot_bytes;
    if (tp.int8_wire) {
        namespace xiw = strix::xport::int8_g256_wire;
        check(xiw::enqueue_pack(base + mine, reinterpret_cast<std::uint32_t*>(slot_mine), slot_floats, s),
              "tp verify rows engram piggyback int8 pack");
    } else if (tp.bf16) {
        check(xbw::enqueue_pack(base + mine, reinterpret_cast<std::uint16_t*>(slot_mine), slot_floats, flag, s),
              "tp verify rows engram piggyback bf16 pack");
    } else {
        check(hipMemcpyAsync(slot_mine, base + mine, layout.payload_bytes, hipMemcpyDeviceToDevice, s),
              "tp verify rows engram piggyback f32 pack");
    }
    check(hipMemcpyAsync(slot_mine + layout.engram_offset, tp_engram_ex.local_host[local_ord], layout.engram_bytes,
                         hipMemcpyHostToDevice, s),
          "tp verify rows engram piggyback upload");
    const std::size_t next_bytes = next_slot_floats ? tp_join_bytes(next_slot_floats) : 0U;
    strix::xport::tp_join_exec::swap(tp.gather, s, pbuf, layout.slot_bytes, layout.slot_bytes, tp.calls, next_bytes);
    check(hipMemcpyAsync(tp.engram_remote + std::size_t{peer_ord} * tp.engram_remote_stride,
                         slot_peer + layout.engram_offset, layout.engram_bytes, hipMemcpyDeviceToDevice, s),
          "tp verify rows engram piggyback store peer");
    tp_engram_ex.exchanged_mask |= (1U << peer_ord);
    tp.rows_piggy_buf = pbuf;
    tp.rows_piggy_stride = layout.slot_bytes;
}
// slot q's rows [R][count] at element `at` (row pitch `pitch`) of the swapped buffer -> full[R][n] columns q count ..
void tp_rows_place(float* full, std::size_t cols, std::uint32_t R, std::size_t count, std::size_t slot_floats, std::size_t at,
                   std::size_t pitch) {
    if (tp.rows_piggy_buf != nullptr) {
        if (tp.int8_wire) {
            namespace xiw = strix::xport::int8_g256_wire;
            check(xiw::enqueue_place({reinterpret_cast<const std::uint32_t*>(tp.rows_piggy_buf), tp.rows_piggy_stride / 4U,
                                      xiw::contract::groups(slot_floats), at, pitch, count, R, full, cols},
                                     s),
                  "tp verify rows engram piggyback int8 widen");
            return;
        }
        if (tp.bf16) {
            check(xbw::enqueue_place({reinterpret_cast<const std::uint16_t*>(tp.rows_piggy_buf), tp.rows_piggy_stride / 2U,
                                      at, pitch, count, R, full, cols},
                                     s),
                  "tp verify rows engram piggyback bf16 widen");
            return;
        }
        const float* const base = reinterpret_cast<const float*>(tp.rows_piggy_buf) + at;
        const std::size_t stride_f = tp.rows_piggy_stride / 4U;
        for (std::size_t q = 0; q < 2U; ++q)
            check(hipMemcpy2DAsync(full + q * count, cols * 4U, base + q * stride_f, pitch * 4U, count * 4U, R,
                                   hipMemcpyDeviceToDevice, s),
                  "tp verify rows engram piggyback f32 place");
        return;
    }
    if (tp.int8_wire) {
        namespace xiw = strix::xport::int8_g256_wire;
        check(xiw::enqueue_place({tp.rows_wire_i8, xiw::contract::wire_words(slot_floats), xiw::contract::groups(slot_floats),
                                  at, pitch, count, R, full, cols}, s),
              "tp verify rows join int8 widen");
        return;
    }
    if (tp.bf16) {
        check(xbw::enqueue_place({tp.rows_wire, slot_floats, at, pitch, count, R, full, cols}, s), "tp verify rows join widen");
        return;
    }
    const float* const base = tp.rows + std::size_t{tp.flip} * 2U * tp.rows_slot + at;
    for (std::size_t q = 0; q < 2U; ++q)
        check(hipMemcpy2DAsync(full + q * count, cols * 4U, base + q * slot_floats, pitch * 4U, count * 4U, R, hipMemcpyDeviceToDevice, s),
              "tp verify rows join");
}
void tp_rows_next() noexcept {
    tp.rows_piggy_buf = nullptr;
    tp.rows_piggy_stride = 0U;
    tp.flip ^= 1U;
}  // the other buffer for the next join

void attention_vrows_tp(std::uint32_t l, std::uint32_t R) {  // vr.xn -> vr.f, this rank's heads
    namespace rp = strix::ops::rope;
    namespace dcr = strix::attn_core::cache_rows;
    const std::uint32_t H = heads_of(l), qk = c.qk_head(), kl = c.kv_lora, rope = c.qk_rope, vd = c.v_head, h = c.hidden;
    const bool idx = indexed_of(l);
    if (idx ? H != 32U : H != 64U) throw std::runtime_error("hy4 hip forward: head count outside the flash presets");
    const std::uint32_t row = kl + rope;
    const auto hs = share(H);
    const auto h0 = static_cast<std::uint32_t>(hs.first), Hs = static_cast<std::uint32_t>(hs.count);
    // this rank's heads, tight per row: q [R][Hs qk], query image [R][Hs row], latent out [R][Hs kl], o [R][Hs vd]
    const std::size_t qs = std::size_t{Hs} * qk, fs = std::size_t{Hs} * row, ls = std::size_t{Hs} * kl, os = std::size_t{Hs} * vd;
    const std::uint32_t* positions = iota + vr.p0;
    const bool want_ik = idx && !dfly_block_id(l) && (R == 1U || verify_window);
    const GroupPart gate_part{blk(l, "attn_gate.weight"), H * vd, {std::size_t{h0} * vd, os}, vr.gate};
    const GroupPart qa_part{blk(l, "attn_q_a.weight"), c.q_lora, {0U, c.q_lora}, vr.qa};
    const GroupPart kv_part{blk(l, "attn_kv_a_mqa.weight"), row, {0U, row}, vr.ckv};
    bool grouped = false;
    if (want_ik) {
        const GroupPart ik_part{blk(l, "indexer.attn_k.weight"), kIdxDim, {0U, kIdxDim}, vr.ik};
        grouped = try_linear_group_vrows(vr.xn, h, R, {gate_part, qa_part, kv_part, ik_part});
    } else {
        grouped = try_linear_group_vrows(vr.xn, h, R, {gate_part, qa_part, kv_part});
    }
    if (!grouped) {
        linear_vrows_range(blk(l, "attn_gate.weight"), vr.xn, h, H * vd, {std::size_t{h0} * vd, os}, R, vr.gate);
        linear_vrows(blk(l, "attn_q_a.weight"), vr.xn, h, c.q_lora, R, vr.qa);
    }
    norm_rows(vr.qa, t(blk(l, "attn_q_a_norm.weight")).f(), c.q_lora, R, vr.qa);
    linear_vrows_range(blk(l, "attn_q_b.weight"), vr.qa, c.q_lora, H * qk, {std::size_t{h0} * qk, qs}, R, vr.qv);
    const auto [cs, sn] = rope_tables_for_slot(bound, idx, vr.p0, vr.p0 + R);
    rp::launch<rp::Round::bf16>({vr.qv, R, Hs, Hs * qk, qk, c.qk_nope, rope / 2U, cs, sn, positions, false}, s);
    cache_vrows(l, R, grouped, grouped && want_ik);
    const auto& kb = t(blk(l, "attn_k_b.weight"));
    const auto kb_head = row_bytes(kb.type, c.qk_nope) * kl;
    if (kb.type == 8U) absorb_vrows(kb.p + h0 * kb_head, Hs, c.qk_nope, kl, vr.qv, qk, qs, vr.qfull, row, fs, R);
    else
        for (std::uint32_t r = 0; r < R; ++r)
            linear_groups(kb.p + h0 * kb_head, kb.type, kb_head, Hs, nullptr, Hs, vr.qv + r * qs, qk, c.qk_nope, kl, vr.qfull + r * fs, row);
    check(hipMemcpy2DAsync(vr.qfull + kl, row * 4U, vr.qv + c.qk_nope, qk * 4U, rope * 4U, std::size_t{Hs} * R, hipMemcpyDeviceToDevice, s),
          "q rope copy rows (tp)");
    check(dcr::store_rows({vr.qfull, row, nullptr, 0U, Hs * R, {row, 0U}, vr.qt, flag}, s), "query operand images (tp)");
    const float* sinks = t(blk(l, "attn_sinks.weight")).f() + h0;
    // this rank's head group (one 16-head tile indexed / one of the two 32-head groups sliding): ONE launch over the rows
    // that need no per-row selection (attention_vrows' split; row = token of the tight [R][Hs][row] image), then the
    // selecting rows one launch each after their index_select. A work-group reads only its own row's query, list and
    // count, so a row's bits do not depend on the grid (the per-row launches it replaces: R x layers -> layers).
    const VrowsFlashSplit split = vrows_flash_split(idx, vr.p0, R);
    if (split.batched != 0U) {
        if (idx) {  // the causal prefix: list = iota (stride 0), length of row r = iota[p0 + 1 + r] = p0 + r + 1
            DsaHalfPolicy::Args a{latent[l], iota, iota + vr.p0 + 1U, 0U, 0U, 0U, 0U, vr.qt, sinks, vr.olat};
            strix::attn_core::sparse::launch_flash_rows<DsaHalfPolicy, 32U>(a, split.batched, s, vr.p0 + split.batched);
        } else {  // window rows: row r at position p0 + r
            SwaHalfPolicy::Args a{latent[l], nullptr, nullptr, 0U, vr.p0, c.window, latent_rows[l].ring - 1U, vr.qt, sinks, vr.olat};
            strix::attn_core::sparse::launch_flash_rows<SwaHalfPolicy, 32U>(a, split.batched, s, std::min(vr.p0 + split.batched, c.window));
        }
        check(hipGetLastError(), "flash verify rows launch (tp)");
    }
    // indexed rows that select: own slot per row, then one launch per run of slots (as the one-node rows form)
    VrowsSelection sel{};
    std::array<gi::ListSlot, rows::kMaxVerifyRows> slots{};
    select_vrows(l, 0U, split.batched, R, sel);
    for (std::uint32_t r = split.batched; r < R; ++r)
        slots[r] = {reinterpret_cast<std::uintptr_t>(sel[r].first), reinterpret_cast<std::uintptr_t>(sel[r].second)};
    for (std::uint32_t r = split.batched; r < R;) {
        const std::uint32_t run_end = gi::list_run_end(slots.data(), r, R, kIndexListStride);
        DsaHalfPolicy::Args a{latent[l], sel[r].first, sel[r].second, kIndexListStride, 0U, 0U, 0U, vr.qt + r * fs, sinks, vr.olat + r * ls};
        strix::attn_core::sparse::launch_flash_rows<DsaHalfPolicy, 32U>(a, run_end - r, s, index_list_tokens(vr.p0 + run_end - 1U));
        check(hipGetLastError(), "flash verify selecting rows launch (tp)");
        r = run_end;
    }
    const auto& vb = t(blk(l, "attn_v_b.weight"));
    const auto vb_head = row_bytes(vb.type, kl) * vd;
    const std::size_t so = std::size_t{R} * os;
    const bool ar85 = tp.ar85.active && l < c.layers;
    float* const om = ar85 ? vr.o : tp_rows_mine(so);
    if (vb.type == 8U) absorb_vrows(vb.p + h0 * vb_head, Hs, kl, vd, vr.olat, kl, ls, om, vd, os, R);
    else
        for (std::uint32_t r = 0; r < R; ++r)
            linear_groups(vb.p + h0 * vb_head, vb.type, vb_head, Hs, nullptr, Hs, vr.olat + r * ls, kl, kl, vd, om + r * os, vd);
    glu::launch_epilogue<glu::Round::bf16>(om, nullptr, Hs * vd, so, om, s);
    glu::launch_sigmoid_gate<glu::DeclaredExp, glu::Round::bf16>(om, vr.gate, so, om, s);
    if (ar85) {
        linear_col_split(tp.ar85_attn_out[l], om, R, vr.f);
        tp_allreduce_hidden(vr.f, vr.f, R, -1, tp_ar85_layer_bytes(R, l));
    } else {
        tp_rows_swap(so);  // o = [rank 0 heads | rank 1 heads] per row: the one-node o rows
        tp_rows_place(vr.o, std::size_t{H} * vd, R, os, so, 0U, os);
        tp_rows_next();
        const auto fr = share(h);
        const std::size_t sf = std::size_t{R} * fr.count;
        float* const fm = tp_rows_mine(sf);
        linear_vrows_range(blk(l, "attn_output.weight"), vr.o, H * vd, h, fr, R, fm);
        tp_rows_swap(sf);
        tp_rows_place(vr.f, h, R, fr.count, sf, 0U, fr.count);
        tp_rows_next();
    }
    norm_rows(vr.f, t(blk(l, "post_attention_norm.weight")).f(), h, R, vr.f);
    check(hipGetLastError(), "attention verify rows launch (tp)");
}

template <class PreHook, class PostHook, class RunStage>
void ffn_vrows_tp_body(std::uint32_t l, std::uint32_t R, PreHook&& pre_hook, PostHook&& post_hook, RunStage&& run_stage) {
    const std::uint32_t h = c.hidden;
    const bool ar85 = tp.ar85.active && l < c.layers;
    if (dense_of(l)) {
        const auto fr = share(c.dense_ff), hr = share(h);
        const std::size_t sa = std::size_t{R} * fr.count;
        if (ar85) {
            run_stage(false, [&] {
                pre_hook();
                if (!q8_vrows_glu(l, "ffn_gate.weight", "ffn_up.weight", c.dense_ff, fr.first, fr.count, R, vr.act)) {
                    linear_vrows_range(blk(l, "ffn_gate.weight"), vr.xn, h, c.dense_ff, fr, R, vr.g);
                    linear_vrows_range(blk(l, "ffn_up.weight"), vr.xn, h, c.dense_ff, fr, R, vr.up);
                    glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(vr.g, vr.up, sa, glu::no_clamp, vr.act, s);
                }
                linear_col_split(tp.ar85_ffn_down[l], vr.act, R, vr.f);
            });
            const std::size_t next_b = (l + 1U < last) ? tp_ar85_bytes(R) : 0U;
            tp_allreduce_hidden(vr.f, vr.f, R, static_cast<int>(l), next_b);
            run_stage(true, post_hook);
            return;
        }
        float* const am = tp_rows_mine(sa);
        run_stage(false, [&] {
            pre_hook();
            if (!q8_vrows_glu(l, "ffn_gate.weight", "ffn_up.weight", c.dense_ff, fr.first, fr.count, R, am)) {
                linear_vrows_range(blk(l, "ffn_gate.weight"), vr.xn, h, c.dense_ff, fr, R, vr.g);
                linear_vrows_range(blk(l, "ffn_up.weight"), vr.xn, h, c.dense_ff, fr, R, vr.up);
                glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(vr.g, vr.up, sa, glu::no_clamp, am, s);
            }
        });
        tp_rows_swap(sa);
        tp_rows_place(vr.act, c.dense_ff, R, fr.count, sa, 0U, fr.count);
        tp_rows_next();
        const std::size_t sf = std::size_t{R} * hr.count;
        float* const fm = tp_rows_mine(sf);
        linear_vrows_range(blk(l, "ffn_down.weight"), vr.act, c.dense_ff, h, hr, R, fm);
        tp_rows_swap_layer(sf, l);
        tp_rows_place(vr.f, h, R, hr.count, sf, 0U, hr.count);
        tp_rows_next();
        run_stage(true, post_hook);
    } else {
        const std::size_t K = c.top_k, L = c.latent;
        const bool ep2 = tp.ep2.active && l < c.layers;
        if (ep2) {
            const auto sr = share(c.shared_ff);
            const std::size_t acc_n = std::size_t{R} * L, sa = acc_n + std::size_t{R} * sr.count;
            float* const mine = ar85 ? vr.acc : tp_rows_mine(sa);
            float* const act_dst = ar85 ? vr.act : (mine + acc_n);
            run_stage(false, [&] {
                pre_hook();
                linear_vrows(blk(l, "ffn_gate_inp.weight"), vr.xn, h, c.experts, R, vr.rlog, false);
                strix::moe_core::enqueue_route_wave<preset::route, glu::DeclaredExp>(vr.rlog, t(blk(l, "exp_probs_b.bias")).f(), vr.ids, vr.rw, R, s);
                strix::moe_core::route_tap(l, R, c.top_k, c.experts, vr.ids, vr.rw, s);
                const bool shared_fused = q8_vrows_glu(l, "ffn_gate_shexp.weight", "ffn_up_shexp.weight", c.shared_ff, sr.first, sr.count,
                                                       R, act_dst, "ffn_routed_down.weight", c.latent, vr.z);
                if (!shared_fused) linear_vrows(blk(l, "ffn_routed_down.weight"), vr.xn, h, c.latent, R, vr.z);
                if (vr.expert_union && R > 1U) {
                    const auto width = strix::moe_core::expert_batch_decode::selected() ? R : strix::moe::expert_union::max_rows;
                    for (std::uint32_t base = 0; base < R; base += width) {
                        const auto at = std::size_t{base};
                        expert_rows_ep2(l, std::min(width, R - base), vr.ids + at * K,
                                        vr.rawdots + at * K * L, vr.z + at * L, false);
                    }
                } else {
                    for (std::uint32_t r = 0; r < R; ++r) {
                        expert_rows_ep2(l, 1U, vr.ids + std::size_t{r} * K,
                                        vr.rawdots + std::size_t{r} * K * L, vr.z + std::size_t{r} * L, false);
                    }
                }
                if (!shared_fused && !q8_vrows_glu(l, "ffn_gate_shexp.weight", "ffn_up_shexp.weight", c.shared_ff, sr.first, sr.count, R, act_dst)) {
                    linear_vrows_range(blk(l, "ffn_gate_shexp.weight"), vr.xn, h, c.shared_ff, sr, R, vr.g);
                    linear_vrows_range(blk(l, "ffn_up_shexp.weight"), vr.xn, h, c.shared_ff, sr, R, vr.up);
                    glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(vr.g, vr.up, std::size_t{R} * sr.count, glu::no_clamp, act_dst, s);
                }
                a8::enqueue_combine_owned_bf16(vr.rw, vr.rawdots, vr.ids, mine, R, c.top_k, c.latent,
                                               tp.ep2.expert_first, tp.ep2.expert_end, true, s);
                if (ar85) {
                    linear_vrows(blk(l, "ffn_routed_up.weight"), vr.acc, c.latent, h, R, vr.routed);
                    linear_col_split(tp.ar85_ffn_down[l], act_dst, R, vr.shared);
                    strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(
                        nullptr, vr.routed, vr.shared, vr.f, R, s);
                }
            });
            if (ar85) {
                const std::size_t next_b = (l + 1U < last) ? tp_ar85_bytes(R) : 0U;
                tp_allreduce_hidden(vr.f, vr.f, R, static_cast<int>(l), next_b);
                run_stage(true, post_hook);
                return;
            }
            tp_rows_swap_layer(sa, l);
            tp_rows_place(vr.rawdots, 2U * L, R, L, sa, 0U, L);
            tp_rows_place(vr.act, c.shared_ff, R, sr.count, sa, acc_n, sr.count);
            tp_rows_next();
            run_stage(true, [&] {
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 2U, 1536U>(
                    nullptr, vr.rawdots, nullptr, vr.acc, R, s);
                linear_vrows(blk(l, "ffn_routed_up.weight"), vr.acc, c.latent, h, R, vr.routed);
                linear_vrows(blk(l, "ffn_down_shexp.weight"), vr.act, c.shared_ff, h, R, vr.shared);
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(nullptr, vr.routed, vr.shared, vr.f, R, s);
                post_hook();
            });
            return;
        }
        // this rank's slots (htp::moe: top_k / 2 from slot_first) and shared-expert activations, one join per layer:
        // slot = [R][Ks][L] routed slot rows | [R][shared_ff / 2] activations
        const htp::MoeLayout m = htp::moe(tp.rank, c.top_k, c.latent, c.shared_ff);
        const auto Ks = static_cast<std::uint32_t>(m.slots);
        const auto sr = share(c.shared_ff);
        const std::size_t raw_n = std::size_t{R} * Ks * L, sa = raw_n + std::size_t{R} * sr.count;
        float* const mine = ar85 ? vr.rawdots : tp_rows_mine(sa);
        float* const act_dst = ar85 ? vr.act : (mine + raw_n);
        const bool fuse_tp_combine = ar85 ? (verify_combine_fuse && decode_fuse)
                                          : (!tp.bf16 && !tp.int8_wire && verify_combine_fuse);
        run_stage(false, [&] {
            pre_hook();
            linear_vrows(blk(l, "ffn_gate_inp.weight"), vr.xn, h, c.experts, R, vr.rlog, false);
            strix::moe_core::enqueue_route_wave<preset::route, glu::DeclaredExp>(vr.rlog, t(blk(l, "exp_probs_b.bias")).f(), vr.ids, vr.rw, R, s);
            strix::moe_core::route_tap(l, R, c.top_k, c.experts, vr.ids, vr.rw, s);
            const bool shared_fused = q8_vrows_glu(l, "ffn_gate_shexp.weight", "ffn_up_shexp.weight", c.shared_ff, sr.first, sr.count,
                                                   R, act_dst, "ffn_routed_down.weight", c.latent, vr.z);
            if (!shared_fused) linear_vrows(blk(l, "ffn_routed_down.weight"), vr.xn, h, c.latent, R, vr.z);
            check(hipMemcpy2DAsync(tp.tids, Ks * 4U, vr.ids + m.slot_first, K * 4U, Ks * 4U, R, hipMemcpyDeviceToDevice, s), "tp slot ids");
            if (w4a4_int4_decode_active(l)) {
                if (vr.expert_union && R > 1U) {
                    const auto width = strix::moe_core::expert_batch_decode::selected() ? R : strix::moe::expert_union::max_rows;
                    for (std::uint32_t base = 0; base < R; base += width) {
                        const auto at = std::size_t{base};
                        expert_rows_union(l, std::min(width, R - base), tp.tids + at * Ks, Ks,
                                          mine + at * Ks * L, vr.z + at * L);
                    }
                } else {
                    for (std::uint32_t r = 0; r < R; ++r) expert_row(l, vr.z + r * L, tp.tids + r * Ks, mine + std::size_t{r} * Ks * L, Ks);
                }
            } else {
                const auto& wg = t(blk(l, "ffn_gate_exps.weight"));
                const auto& wu = t(blk(l, "ffn_up_exps.weight"));
                const auto& wdt = t(blk(l, "ffn_down_exps.weight"));
                const a8::WeightOperand gate_op = weight_operand_of(wg.type);
                const a8::WeightOperand up_op = weight_operand_of(wu.type);
                const a8::WeightOperand down_op = weight_operand_of(wdt.type);
                const bool union_gate_ok =
                    (gate_op == a8::WeightOperand::q4_k || gate_op == a8::WeightOperand::int4_g128) && up_op == gate_op;
                const bool union_down_ok = down_op == a8::WeightOperand::q4_k || down_op == a8::WeightOperand::q6_k ||
                                           down_op == a8::WeightOperand::int4_g128;
                const bool use_fp32_ref = int4_g128_fp32_ref && gate_op == a8::WeightOperand::int4_g128 &&
                                          up_op == a8::WeightOperand::int4_g128 && down_op == a8::WeightOperand::int4_g128;
                if (wg.type == kTypeBf16 || wg.type == 8U)  // next-token block (BF16 or compact Q8_0)
                    for (std::uint32_t r = 0; r < R; ++r)
                        experts_dense(wg, wu, wdt, vr.z + r * L, tp.tids + r * Ks, mine + std::size_t{r} * Ks * L, Ks);
                else if (!use_fp32_ref && vr.expert_union && R > 1U && union_gate_ok && union_down_ok) {
                    const auto width = strix::moe_core::expert_batch_decode::selected() ? R : strix::moe::expert_union::max_rows;
                    for (std::uint32_t base = 0; base < R; base += width) {
                        const auto at = std::size_t{base};
                        expert_rows_union(l, std::min(width, R - base), tp.tids + at * Ks, Ks,
                                          mine + at * Ks * L, vr.z + at * L);
                    }
                }
                else
                    for (std::uint32_t r = 0; r < R; ++r) expert_row(l, vr.z + r * L, tp.tids + r * Ks, mine + std::size_t{r} * Ks * L, Ks);
            }
            if (!shared_fused && !q8_vrows_glu(l, "ffn_gate_shexp.weight", "ffn_up_shexp.weight", c.shared_ff, sr.first, sr.count, R, act_dst)) {
                linear_vrows_range(blk(l, "ffn_gate_shexp.weight"), vr.xn, h, c.shared_ff, sr, R, vr.g);
                linear_vrows_range(blk(l, "ffn_up_shexp.weight"), vr.xn, h, c.shared_ff, sr, R, vr.up);
                glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(vr.g, vr.up, std::size_t{R} * sr.count, glu::no_clamp, act_dst, s);
            }
            if (ar85) {
                const float* rw_local = vr.rw + m.slot_first;
                if (R > 1U) {
                    check(hipMemcpy2DAsync(tp.trw, Ks * 4U, vr.rw + m.slot_first, K * 4U, Ks * 4U, R, hipMemcpyDeviceToDevice, s),
                          "tp slot weights");
                    rw_local = tp.trw;
                }
                if (fuse_tp_combine)
                    strix::moe_core::enqueue_combine_rounded_eo<strix::moe::CombineForm::bf16_steps, 8U, 1536U>(
                        rw_local, mine, nullptr, vr.acc, R, s);
                else {
                    glu::launch_epilogue<glu::Round::bf16>(mine, nullptr, L, raw_n, mine, s);
                    strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 8U, 1536U>(
                        rw_local, mine, nullptr, vr.acc, R, s);
                }
                linear_vrows(blk(l, "ffn_routed_up.weight"), vr.acc, c.latent, h, R, vr.routed);
                linear_col_split(tp.ar85_ffn_down[l], act_dst, R, vr.shared);
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(
                    nullptr, vr.routed, vr.shared, vr.f, R, s);
            } else if (!fuse_tp_combine) {
                glu::launch_epilogue<glu::Round::bf16>(mine, nullptr, L, raw_n, mine, s);  // each expert's down output
            }
        });
        if (ar85) {
            const std::size_t next_b = (l + 1U < last) ? tp_ar85_bytes(R) : 0U;
            tp_allreduce_hidden(vr.f, vr.f, R, static_cast<int>(l), next_b);
            run_stage(true, post_hook);
            return;
        }
        tp_rows_swap_layer(sa, l);
        tp_rows_place(vr.rawdots, K * L, R, std::size_t{Ks} * L, sa, 0U, std::size_t{Ks} * L);  // 16 slot rows per row, slot order
        tp_rows_place(vr.act, c.shared_ff, R, sr.count, sa, raw_n, sr.count);
        tp_rows_next();
        run_stage(true, [&] {
            if (fuse_tp_combine)
                strix::moe_core::enqueue_combine_rounded_eo<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(
                    vr.rw, vr.rawdots, nullptr, vr.acc, R, s);
            else
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(vr.rw, vr.rawdots, nullptr, vr.acc, R, s);
            linear_vrows(blk(l, "ffn_routed_up.weight"), vr.acc, c.latent, h, R, vr.routed);
            linear_vrows(blk(l, "ffn_down_shexp.weight"), vr.act, c.shared_ff, h, R, vr.shared);
            strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(nullptr, vr.routed, vr.shared, vr.f, R, s);
            post_hook();
        });
    }
}

void ffn_vrows_tp(std::uint32_t l, std::uint32_t R) {  // vr.xn -> vr.f (post_ffw_norm), no hyper-connections (used by MTP block)
    ffn_vrows_tp_body(
        l, R, [] {},
        [&] {
            norm_rows(vr.f, t(blk(l, "post_ffw_norm.weight")).f(), c.hidden, R, vr.f);
            check(hipGetLastError(), "ffn verify rows launch (tp)");
        },
        [](bool, auto&& fn) { fn(); });
}

// Post-FFN HC boundary for verify/cohort rows: expands vr.f + vr.x1 (post-attn stream) -> vr.x0, fusing with either
// next layer's hc_attn (when l+1 < last and not an Engram layer) or the output head (when l+1 == last == c.layers).
void hc_vrows_ffn_out(std::uint32_t l, std::uint32_t R) {
    if (l + 1U < last && !is_engram_layer(l + 1U)) {
        hc_expand_mix_collapse_norm<kSub, kSub>(vr.f, vr.x1, vr.mix, t(blk(l + 1U, "hc_attn_fn.weight")).f(),
                                                t(blk(l + 1U, "hc_attn_base.weight")).f(),
                                                t(blk(l + 1U, "hc_attn_scale.weight")).f(),
                                                t(blk(l + 1U, "attn_norm.weight")).f(), R, vr.x0, vr.mix, vr.partial,
                                                vr.u, vr.xn, "hc expand+next_attn verify rows");
        return;
    }
    if (l + 1U == last && last == c.layers) {
        hc_expand_mix_collapse_norm<kSub, kHead>(vr.f, vr.x1, vr.mix, t("output_hc_fn.weight").f(),
                                                 t("output_hc_base.weight").f(), t("output_hc_scale.weight").f(),
                                                 t("output_norm.weight").f(), R, vr.x0, vr.mixh, vr.partial, vr.u,
                                                 vr.xn, "hc expand+head verify rows");
        return;
    }
    check(hcc::enqueue_expand<kSub>(hcc::SubSum{vr.f, nullptr, nullptr}, vr.x1, vr.mix, R, c.hidden, vr.x0, s),
          "hc expand verify rows");
}

// Segmented TP2 verify-rows FFN site for trunk layers: captures pre-collective (fused attn->ffn HC boundary +
// router/experts/shexp) and post-collective (combine + routed_up + shexp_down + post_ffw_norm + fused ffn->next HC
// boundary) around the live collective boundary.
void run_vrows_ffn_tp(std::uint32_t l, std::uint32_t R, VrowsGraphs::Programs* programs) {  // vr.x0 -> vr.x1 -> vr.x0
    const std::size_t pre_stage = 2U * std::size_t{l - first};
    const std::size_t post_stage = pre_stage + 1U;
    const std::uint32_t h = c.hidden;
    const auto hc_in = [&] {
        hc_expand_mix_collapse_norm<kSub, kSub>(vr.f, vr.x0, vr.mix, t(blk(l, "hc_ffn_fn.weight")).f(),
                                                t(blk(l, "hc_ffn_base.weight")).f(),
                                                t(blk(l, "hc_ffn_scale.weight")).f(),
                                                t(blk(l, "ffn_norm.weight")).f(), R, vr.x1, vr.mix, vr.partial, vr.u,
                                                vr.xn, "hc expand+ffn verify rows");
    };
    const auto hc_out = [&] {
        norm_rows(vr.f, t(blk(l, "post_ffw_norm.weight")).f(), h, R, vr.f);
        check(hipGetLastError(), "ffn verify rows launch (tp)");
        hc_vrows_ffn_out(l, R);
    };
    ffn_vrows_tp_body(l, R, hc_in, hc_out, [&](bool post, auto&& fn) {
        run_vrows_stage(programs, post ? post_stage : pre_stage, std::forward<decltype(fn)>(fn));
    });
}

// One verify pass: rows r = 0 .. R-1 = tokens[r] at positions pos + r; greedy id per row (vr.greedy), logits rows on the
// host when asked (vr.logits_host [R][vocab]). Synchronises. commit_rows(k) must follow before the next pass / step.
void forward_rows(std::span<const std::uint32_t> toks, bool want_logits, bool need_device_logits = false,
                  bool skip_head = false) {
    if (skip_head && (want_logits || need_device_logits))
        throw std::logic_error("hy4 hip forward: skipped prompt head cannot supply logits");
    if (vr.max == 0U) throw std::logic_error("hy4 hip forward: forward_rows needs ForwardOptions::verify_rows");
    if (vr.rows != 0U) throw std::logic_error("hy4 hip forward: forward_rows before commit_rows of the previous pass");
    if (toks.empty() || toks.size() > std::min(vr.max, rows::kMaxVerifyRows))
        throw std::invalid_argument("hy4 hip forward: verify rows outside the single-slot window");
    const auto R = static_cast<std::uint32_t>(toks.size());
    if (seqs.empty() && (first != 0U || last != c.layers))
        throw std::logic_error("hy4 hip forward: split verify rows need configured slots");
    if (pos + R > context) throw std::runtime_error("hy4 hip forward: context full");
    for (const auto tk : toks)
        if (tk >= c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
    vr.p0 = pos;
    vr.rows = R;
    tokens.insert(tokens.end(), toks.begin(), toks.end());
    times = {};
    const auto start = std::chrono::steady_clock::now();
    for (std::uint32_t r = 0; r < R; ++r) {
        const auto words = rows::position_words(vr.p0 + r, kIdxRatio);
        std::copy(words.begin(), words.end(), vr.pos_host + 4U * r);
    }
    check(hipMemcpyAsync(vr.dpos, vr.pos_host, 16U * R, hipMemcpyHostToDevice, s), "verify position words upload");
    vrows_run(toks.data(), R, want_logits, need_device_logits, start, skip_head);
}

void enqueue_vrows_greedy(std::uint32_t count_rows, strix::HipGreedyRowsReply* out) {
    std::array<strix::ExecutionBufferAddress, strix::hip_greedy_rows_max> row_logits{};
    const strix::ExecutionBufferAddress partials{
        {}, reinterpret_cast<std::uintptr_t>(vr.greedy_partials), vr.greedy_bytes, 0U};
    for (std::uint32_t base = 0; base < count_rows; base += strix::hip_greedy_rows_max) {
        const auto count = std::min(strix::hip_greedy_rows_max, count_rows - base);
        for (std::uint32_t r = 0; r < count; ++r) {
            row_logits[r] = {{}, reinterpret_cast<std::uintptr_t>(vr.logits + std::size_t{base + r} * c.vocab),
                         std::uint64_t{c.vocab} * 4U, 0U};
        }
        strix::enqueue_hip_greedy_rows_device(std::span(row_logits).first(count), c.vocab, partials,
                                             out + base, s);
    }
}

// The rows pass after the position words are uploaded: embedding, layers, head, greedy, checks (forward_rows and
// forward_groups). The row positions come from vr.p0 (one group) or vr.rpos / vr.grp (several); after the layers every
// row's sequence position moves past its rows.
void vrows_run(const std::uint32_t* toks, std::uint32_t R, bool want_logits, bool need_device_logits,
               std::chrono::steady_clock::time_point start, bool skip_head = false) {
    if (tp.ep2_sharded && (tp.world != 2U || !tp.ep2.active)) {
        throw std::logic_error(
            "hy4 hip forward: EP2-sharded trunk experts require active TP2 (all 512 experts not resident)");
    }
    TpEngramExchangeGuard engram_ex_guard(tp_engram_ex);
    bool vrows_engram_preloaded = false;
    auto vrows_engram_job = start_vrows_engram_async(R, vrows_engram_preloaded);
    if (tp_engram_ex.active) tp_engram_ex.job = &vrows_engram_job;
    check(hipMemsetAsync(dstatus_all, 0, 8U * c.layers * 4U, s), "expert status clear");
    const std::size_t n = 4U * std::size_t{c.hidden};
    if (first == 0U) {
        const auto& te = t("token_embd.weight");
        std::vector<std::uint32_t> four(4U * std::size_t{R});
        for (std::size_t i = 0; i < four.size(); ++i) four[i] = toks[i / 4U];
        launch_hip_embedding_rows({te.p, te.type, c.hidden, c.vocab}, HipActivationStorage::fp32, four, vr.x0, c.hidden, s);
        glu::launch_epilogue<glu::Round::bf16>(vr.x0, nullptr, n * R, n * R, vr.x0, s);  // the BF16 embedding module's output
        if (vr.ng > 1U) {
            for (const auto& grp : vr.grp)
                splice_image_embeddings_range(slot_image(grp.slot), toks + grp.row0, grp.pos0, grp.rows, 4U,
                                              vr.x0 + std::size_t{grp.row0} * n);
        } else {
            splice_image_embeddings_range(slot_image(bound), toks, vr.p0, R, 4U, vr.x0);
        }
    }
    // Attention binds positions, cache slots, and position-dependent tiles.
    // Keep those launches and Engram uploads on the stream between captured
    // FFN stages. The TP path also contains host-driven joins.
    bool vrows_has_image = false;
    if (vr.ng > 1U) {
        for (const auto& grp : vr.grp) {
            const auto* img = slot_image(grp.slot);
            if (img && grp.pos0 < img->override_until) { vrows_has_image = true; break; }
        }
    } else {
        const auto* img = slot_image(bound);
        vrows_has_image = img && vr.p0 < img->override_until;
    }
    const bool split_head = tp.world == 2U && tp.verify_split_head && !want_logits && !need_device_logits;
    const bool use_screened_head =
        last == c.layers && !skip_head && verify_screened_head_on && !want_logits && !need_device_logits &&
        tp.world == 1U && R >= 1U && R <= kVerifyScreenedMaxRows && (c.hidden % 4U) == 0U &&
        screened_head && screened_head->usable() && R <= screened_head->max_lanes();
    if (tp.world == 2U) tp.flip = 0U;  // deterministic per-layer ping-pong buffer pointer for TP2 graph replay
    VrowsGraphs::Programs* programs = nullptr;
    if (vrows_graphs && (tp.world == 1U || tp.width_graphs) && !strix::moe_core::route_tap_active() && !vrows_has_image) {
        using strix::exec::WidthGraphKind;
        // FFN and output use flat rows independent of vr.ng (group partition). Keying without vr.ng avoids
        // multi-slot LRU thrashing across varying active lane counts with the same physical row width R.
        const std::uint32_t mode = (tp.world == 2U && !split_head) ? 2U : (use_screened_head ? 3U : 1U);
        programs = vrows_graphs->programs({{WidthGraphKind::verify, R, mode}, vr.x0, vr.expert_union, tp.world,
                                           tp.world == 2U && tp.ar85.active, tp.world == 2U && tp.ep2.active,
                                           tp.ownership_epoch});
    }
    bool attn_ready = false;
    bool head_ready = false;
    for (std::uint32_t l = first; l < last; ++l) {
        const auto found = std::find(c.engram_layers.begin(), c.engram_layers.end(), l);
        if (found != c.engram_layers.end()) {
            const auto ordinal = static_cast<std::uint32_t>(found - c.engram_layers.begin());
            engram_vrows(l, ordinal, R, vrows_engram_preloaded, engram_wait_seq(vrows_engram_job, ordinal));
        }
        if (!attn_ready) {
            hc_mix_collapse_norm<kSub>(vr.x0, t(blk(l, "hc_attn_fn.weight")).f(),
                                       t(blk(l, "hc_attn_base.weight")).f(),
                                       t(blk(l, "hc_attn_scale.weight")).f(), t(blk(l, "attn_norm.weight")).f(), R,
                                       vr.mix, vr.partial, vr.u, vr.xn, "hc site verify rows");
        }
        if (tp.world == 2U) attention_vrows_tp(l, R);
        else attention_vrows(l, R);
        if (tp.world == 2U) {
            run_vrows_ffn_tp(l, R, programs);
        } else {
            run_vrows_stage(programs, l - first, [&] {
                hc_expand_mix_collapse_norm<kSub, kSub>(vr.f, vr.x0, vr.mix, t(blk(l, "hc_ffn_fn.weight")).f(),
                                                        t(blk(l, "hc_ffn_base.weight")).f(),
                                                        t(blk(l, "hc_ffn_scale.weight")).f(),
                                                        t(blk(l, "ffn_norm.weight")).f(), R, vr.x1, vr.mix, vr.partial,
                                                        vr.u, vr.xn, "hc expand+ffn verify rows");
                ffn_vrows(l, R);
                hc_vrows_ffn_out(l, R);
            });
        }
        attn_ready = (l + 1U < last && !is_engram_layer(l + 1U));
        if (l + 1U == last && last == c.layers) head_ready = true;
    }
    if (vr.ng > 1U)
        for (std::uint32_t i = 0; i < vr.ng; ++i) {
            bind_slot(vr.grp[i].slot);
            pos = vr.grp[i].pos0 + vr.grp[i].rows;
        }
    else
        pos = vr.p0 + R;
    // The final FFN already produced vr.xn for prompt feeds. Keep the common status checks and sync.
    if (skip_head) {
        vr.logits_full = false;
        vr.logits_host.clear();
        vr.greedy.clear();
    } else if (last == c.layers) {
        vr.logits_full = !split_head && !use_screened_head;
        if (tp.world == 2U && split_head) {
            // Exact 8 B/row split argmax across TP2 ranks (each rank projects vocab/2 rows):
            // bitwise identical to full head + enqueue_hip_greedy_rows_device (lowest token on ties, NaN/Inf status).
            run_vrows_stage(programs, 2U * std::size_t{last - first}, [&] {
                if (!head_ready) {
                    hc_mix_collapse_norm<kHead>(vr.x0, t("output_hc_fn.weight").f(), t("output_hc_base.weight").f(),
                                                t("output_hc_scale.weight").f(), t("output_norm.weight").f(), R,
                                                vr.mixh, vr.partial, vr.u, vr.xn, "head site verify rows");
                }
                const auto vocab_rows = share(c.vocab);
                const auto count = static_cast<unsigned>(vocab_rows.count);
                linear_vrows_range("output.weight", vr.xn, c.hidden, c.vocab, vocab_rows, R, vr.logits, false);
                hipLaunchKernelGGL(strix::core::tp_join::tp_pick_rows_finite_kernel, dim3(R), dim3(1024U), 0U, s,
                                   vr.logits, count, count, static_cast<unsigned>(vocab_rows.first),
                                   tp.pick + std::size_t{tp.rank} * 2U * R);
                check(hipGetLastError(), "tp verify split argmax pick");
            });
            tp_gather(tp.pick, std::size_t{2U} * R * sizeof(float));
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(strix::core::tp_join::tp_pick_join_rows_finite_kernel<strix::HipGreedyRowsReply>),
                dim3((R + 63U) / 64U), dim3(64U), 0U, s, tp.pick, 2U, 2U * R, R, vr.device_replies);
            check(hipGetLastError(), "tp verify split argmax join");
        } else {
            const std::size_t head_stage = tp.world == 2U ? 2U * std::size_t{last - first} : std::size_t{last - first};
            run_vrows_stage(programs, head_stage, [&] {
                if (!head_ready) {
                    hc_mix_collapse_norm<kHead>(vr.x0, t("output_hc_fn.weight").f(), t("output_hc_base.weight").f(),
                                                t("output_hc_scale.weight").f(), t("output_norm.weight").f(), R,
                                                vr.mixh, vr.partial, vr.u, vr.xn, "head site verify rows");
                }
                if (use_screened_head) {
                    check(screened_head->enqueue_lanes(vr.xn, R, c.hidden, vr.device_replies, s),
                          "verify screened head");
                } else {
                    linear_vrows("output.weight", vr.xn, c.hidden, c.vocab, R, vr.logits, false);
                    enqueue_vrows_greedy(R, vr.device_replies);
                }
            });
        }
        if (want_logits) {
            vr.logits_host.resize(std::size_t{R} * c.vocab);
            check(hipMemcpyAsync(vr.logits_host.data(), vr.logits, vr.logits_host.size() * 4U, hipMemcpyDeviceToHost, s), "verify logits read");
        } else vr.logits_host.clear();
    }
    std::uint32_t bad = 0;
    check(hipMemcpyAsync(&bad, flag, 4, hipMemcpyDeviceToHost, s), "flag read");
    check(hipMemcpyAsync(stage->status, dstatus_all, 8U * c.layers * 4U, hipMemcpyDeviceToHost, s), "expert status read");
    check(hipStreamSynchronize(s), "verify rows sync");
    vrows_engram_job.finish();
    times.total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    for (std::uint32_t l = first; l < last; ++l)
        if (stage->status[8U * l] != 0U || stage->status[8U * l + 4U] != 0U)
            throw std::runtime_error("hy4 hip forward: verify rows layer " + std::to_string(l) + " expert status probe " +
                                     std::to_string(stage->status[8U * l]) + " down " + std::to_string(stage->status[8U * l + 4U]));
    if (bad & bf16_wire::kInexactFlag) throw std::runtime_error("hy4 hip forward: a TP join value is not a bfloat16 (verify rows, exact wire refused)");
    if (bad) throw std::runtime_error("hy4 hip forward: non-finite value in a cache / operand row (verify rows)");
    if (skip_head || last != c.layers) return;
    vr.greedy.resize(R);
    for (std::uint32_t r = 0; r < R; ++r) {
        if (vr.replies[r].status != 0U) throw std::runtime_error("hy4 hip forward: non-finite logit (verify rows greedy status)");
        vr.greedy[r] = vr.replies[r].token;
    }
}
// Keep the first k rows of the last pass (0 <= k <= rows): position p0 + k, token history cut there. The rejected rows'
// cache rows are rewritten by the next pass / step at their positions before any read (rings sized for the verify rows).
void commit_rows(std::uint32_t k) {
    if (vr.rows == 0U) throw std::logic_error("hy4 hip forward: commit_rows without a verify pass");
    if (k > vr.rows) throw std::invalid_argument("hy4 hip forward: commit_rows beyond the pass");
    if (engram_reader) engram_reader->commit_speculative(k);
    pos = vr.p0 + k;
    tokens.resize(pos);
    vr.rows = 0U;
}

// ---- slots (Forward::configure_slots ... commit_slots; bookkeeping in the shared session::SlotBook) ----
// One rows pass over the groups of several slots (2 .. verify_rows rows): forward_rows' launches over all rows, the cache
// stores / indexer / flash per group on its slot (for_groups) and Engram per row on its slot's history (vrows_run).
void forward_groups(const std::vector<strix::session::SlotBook::Group>& plan, const std::uint32_t* toks, std::uint32_t R) {
    if (vr.max == 0U || R == 0U || R > vr.max) throw std::invalid_argument("hy4 hip forward: slot rows outside 1 .. verify_rows");
    if (tp.world != 1U) throw std::logic_error("hy4 hip forward: multi-slot rows under tensor parallelism");
    if (vr.rows != 0U) throw std::logic_error("hy4 hip forward: slot pass before the previous window was committed");
    slot_row_slot.assign(R, 0U);
    for (const auto& grp : plan) {
        bind_slot(grp.slot);
        tokens.insert(tokens.end(), toks + grp.row0, toks + grp.row0 + grp.rows);
        for (std::uint32_t i = 0; i < grp.rows; ++i) {
            vr.rpos[grp.row0 + i] = grp.pos0 + i;
            slot_row_slot[grp.row0 + i] = grp.slot;
        }
    }
    vr.grp = plan;
    vr.ng = static_cast<std::uint32_t>(plan.size());
    vr.p0 = plan.front().pos0;
    vr.rows = R;
    struct OneGroup {  // every other path sees the lone-sequence form again, also after a throw
        VerifyRows& v;
        ~OneGroup() { v.ng = 1U; }
    } restore{vr};
    times = {};
    const auto start = std::chrono::steady_clock::now();
    std::uint32_t* const rows_host = vr.pos_host + 4U * vr.max;
    for (std::uint32_t r = 0; r < R; ++r) {
        const auto words = rows::position_words(vr.rpos[r], kIdxRatio);
        std::copy(words.begin(), words.end(), vr.pos_host + 4U * r);
        rows_host[r] = vr.rpos[r];
    }
    check(hipMemcpyAsync(vr.dpos, vr.pos_host, 16U * R, hipMemcpyHostToDevice, s), "slot position words upload");
    check(hipMemcpyAsync(vr.rpos_dev, rows_host, 4U * R, hipMemcpyHostToDevice, s), "slot row positions upload");
    vrows_run(toks, R, false, true, start);
}

// A prompt piece on the bound slot: prefill() (prompt_rows windows) or rows passes of verify_rows; with the next-token block
// the piece's output_norm rows land in slot_ph (the MTP teacher input), else nullptr.
const float* slot_prompt(const std::uint32_t* toks, std::uint32_t n) {
    const bool keep = nx.on;
    const std::uint32_t p_start = pos;
    const std::size_t h = c.hidden;
    if (keep && n > slot_prefill_cap) throw std::invalid_argument("hy4 hip forward: prompt piece above the slot prefill cap");
    const bool use_windows = rmax != 0U && (prompt_window_band == 0U || p_start + n <= prompt_window_band);
    if (use_windows) {
        auto saved = std::move(nx.sink);
        struct Restore {
            Nextn& block;
            std::function<void(const float*, std::uint32_t, std::uint32_t)>& kept;
            ~Restore() { block.sink = std::move(kept); }
        } restore{nx, saved};
        nx.sink = {};
        if (keep || df.on)
            nx.sink = [this, p_start, h, n, keep](const float* rows, std::uint32_t p0, std::uint32_t k) {
                if (keep)
                    check(hipMemcpyAsync(slot_ph + std::size_t{p0 - p_start} * h, rows, std::size_t{k} * h * 4U, hipMemcpyDeviceToDevice, s),
                          "slot prompt hidden copy");
                if (df.on && p0 + k == p_start + n) dfly_hidden(rows + (k - 1U) * h, p0 + k - 1U);
            };
        slot_last = prefill(std::vector<std::uint32_t>(toks, toks + n));  // the last row's logits (the lone serve's)
    } else {
        const auto width = std::min(vr.max, rows::kMaxVerifyRows);
        for (std::uint32_t off = 0; off < n; off += width) {
            const std::uint32_t k = std::min(width, n - off);
            forward_rows({toks + off, k}, false, off + k == n);
            if (keep)
                check(hipMemcpyAsync(slot_ph + std::size_t{off} * h, vr.xn, std::size_t{k} * h * 4U, hipMemcpyDeviceToDevice, s),
                      "slot prompt hidden copy");
            if (off + k == n) {  // the piece's last row: its logits row of the last rows pass
                if (df.on) dfly_hidden(vr.xn + (k - 1U) * h, p_start + n - 1U);
                slot_last.resize(c.vocab);
                check(hipMemcpyAsync(slot_last.data(), vr.logits + std::size_t{k - 1U} * c.vocab, std::size_t{c.vocab} * 4U,
                                     hipMemcpyDeviceToHost, s), "slot prompt logits read");
                check(hipStreamSynchronize(s), "slot prompt logits sync");
            }
            commit_rows(k);
        }
    }
    if (pos != p_start + n) throw std::logic_error("hy4 hip forward: slot prompt position");
    return keep ? slot_ph : nullptr;
}

void configure_slots(std::uint32_t n, std::uint32_t prefill_cap) {
    if (!seqs.empty()) throw std::logic_error("hy4 hip forward: slots already configured");
    if (n == 0U) throw std::invalid_argument("hy4 hip forward: slots must be >= 1");
    if (vr.max == 0U) throw std::logic_error("hy4 hip forward: slots need verify rows");
    if (tp.world != 1U) throw std::logic_error("hy4 hip forward: slots under tensor parallelism");
    if (vr.rows != 0U) throw std::logic_error("hy4 hip forward: slots configured inside a verify window");
    book.configure(n, context, vr.max);
    book.set_committed(0U, pos);
    seqs.resize(n);
    slot_images.resize(n);
    slot_cache_bytes = 0;
    auto own = [this](std::uint16_t* p) -> std::uint16_t* {
        if (p == nullptr) return nullptr;
        const auto it = seq_bytes.find(p);
        if (it == seq_bytes.end()) return nullptr;  // not a per-sequence allocation
        slot_cache_bytes += it->second;
        return alloc<std::uint16_t>(it->second / 2U);
    };
    for (std::uint32_t q = 1; q < n; ++q) {
        auto& sq = seqs[q];
        sq.latent.resize(latent.size());
        sq.tkeys.resize(tkeys.size());
        sq.gkeys.resize(gkeys.size());
        // DFly2 reads this slot's target cache. An independent allocation at
        // the draft layer would never receive the target's KV writes.
        for (std::size_t l = 0; l < latent.size(); ++l)
            sq.latent[l] = dfly_block_id(static_cast<std::uint32_t>(l)) ? sq.latent[df.share[l - df.first]] : own(latent[l]);
        if (df.on) allocate_dfly_slot();
        for (std::size_t l = 0; l < tkeys.size(); ++l) sq.tkeys[l] = own(tkeys[l]);
        for (std::size_t l = 0; l < gkeys.size(); ++l) sq.gkeys[l] = own(gkeys[l]);
    }
    slot_prefill_cap = std::max(prefill_cap, vr.max);
    slot_hidden = alloc<float>(std::size_t{vr.max} * c.hidden);
    if (nx.on) slot_ph = alloc<float>(std::size_t{slot_prefill_cap} * c.hidden);
}

void reset_slot(std::uint32_t slot) {
    cancel_bonus_engram();
    if (seqs.empty()) throw std::logic_error("hy4 hip forward: configure_slots first");
    for (const auto& grp : book.pending())
        if (grp.slot == slot) {  // the window is dropped (SlotBook::reset): its rows leave every slot of it
            for (const auto& h : book.pending()) {
                bind_slot(h.slot);
                pos = h.pos0;
                tokens.resize(pos);
            }
            if (engram_reader) engram_reader->discard_speculative();
            vr.rows = 0U;
            break;
        }
    book.reset(slot);
    bind_slot(slot);
    if (df.on) {
        auto& history = df.history[bound];
        history.predecessor = ~0U;
        std::ranges::fill(history.selected, ~0U);
    }
    pos = 0U;
    tokens.clear();
    res_start = kNoResident;
    clear_slot_image(slot);
}

const float* forward_slots(const strix::session::SlotRows* groups, std::uint32_t n, const std::uint32_t* toks,
                           std::uint32_t eager) {
    if (seqs.empty()) throw std::logic_error("hy4 hip forward: configure_slots first");
    if (!book.pending().empty() || vr.rows != 0U) throw std::logic_error("hy4 hip forward: commit_slots before the next forward_slots");
    if (eager > n || (n > 1U && eager != 0U && rmax != 0U))
        throw std::invalid_argument("hy4 hip forward: grouped prompts require the solo verify row prefill");
    if (eager != 0U && rmax != 0U && (first != 0U || last != c.layers))
        throw std::invalid_argument("hy4 hip forward: a split stage's prompt piece runs forward_slot_prompt (prompt windows)");
    const bool prompt = n == 1U && eager == 1U && first == 0U && last == c.layers;
    const auto& plan = book.plan(std::span(groups, n), prompt ? slot_prefill_cap : 0U,
                                 prompt ? 0U : rows::kMaxVerifyRows);
    const std::uint32_t R = book.planned_rows();
    for (std::uint32_t i = 0; i < R; ++i)
        if (toks[i] >= c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
    for (const auto& grp : plan) {
        bind_slot(grp.slot);
        if (pos != grp.pos0) throw std::logic_error("hy4 hip forward: slot position out of step with the slot book");
    }
    if (prompt) {
        bind_slot(plan.front().slot);
        try {
            const float* hidden = slot_prompt(toks, R);
            book.finish(true);
            return hidden;
        } catch (...) {
            bind_slot(plan.front().slot);
            pos = plan.front().pos0;
            tokens.resize(pos);
            vr.rows = 0U;
            throw;
        }
    }
    const float* hidden = vr.xn;
    try {
        if (plan.size() == 1U) {
            bind_slot(plan.front().slot);
            forward_rows({toks, R}, false, true);
        } else {
            forward_groups(plan, toks, R);
        }
        if (df.on) for (std::uint32_t i = 0; i < eager; ++i) {
            const auto& grp = plan[i];
            bind_slot(grp.slot);
            dfly_hidden(vr.xn + std::size_t{grp.row0 + grp.rows - 1U} * c.hidden, grp.pos0 + grp.rows - 1U);
        }
        if (nx.on) {  // the next-token pass reuses vr.xn
            check(hipMemcpyAsync(slot_hidden, vr.xn, std::size_t{R} * c.hidden * 4U, hipMemcpyDeviceToDevice, s), "slot hidden copy");
            hidden = slot_hidden;
        }
    } catch (...) {
        if (engram_reader) engram_reader->discard_speculative();
        for (const auto& grp : plan) {
            bind_slot(grp.slot);
            pos = grp.pos0;
            tokens.resize(pos);
        }
        vr.rows = 0U;
        throw;
    }
    if (eager == n) {
        if (engram_reader) engram_reader->commit_speculative(R);
        vr.rows = 0U;
    }
    book.finish_eager(eager);
    return hidden;
}

// A lone prompt piece of a layer split stage (Forward::forward_slot_prompt): prefill_range on the slot, the cut by `hand`.
void forward_slot_prompt(const strix::session::SlotRows& piece, const std::uint32_t* toks, const Forward::SeamHand& hand) {
    if (seqs.empty()) throw std::logic_error("hy4 hip forward: configure_slots first");
    if (rmax == 0U || (first == 0U && last == c.layers))
        throw std::logic_error("hy4 hip forward: slot prompt windows run on a layer split stage with prompt rows");
    if (!book.pending().empty() || vr.rows != 0U) throw std::logic_error("hy4 hip forward: commit_slots before the next forward_slots");
    const auto& plan = book.plan(&piece, 1U, slot_prefill_cap);
    const std::uint32_t R = book.planned_rows();
    for (std::uint32_t i = 0; i < R; ++i)
        if (toks[i] >= c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
    bind_slot(plan.front().slot);
    const std::uint32_t p_start = pos;
    if (p_start != plan.front().pos0) throw std::logic_error("hy4 hip forward: slot position out of step with the slot book");
    try {
        if (prompt_window_band == 0U || std::uint64_t{p_start} + R <= prompt_window_band) {
            const auto& last_logits = prefill_range(std::vector<std::uint32_t>(toks, toks + R), &hand);
            if (last == c.layers) slot_last = last_logits;
        } else {
            const auto width = std::min(vr.max, rows::kMaxVerifyRows);
            std::vector<float> seam_buf;
            for (std::uint32_t off = 0; off < R; off += width) {
                const std::uint32_t k = std::min(width, R - off);
                if (first != 0U) {
                    seam_buf.resize(std::size_t{k} * 4U * c.hidden);
                    hand.receive(std::as_writable_bytes(std::span(seam_buf)));
                    check(hipMemcpyAsync(vr.x0, seam_buf.data(), seam_buf.size() * sizeof(float), hipMemcpyHostToDevice, s),
                          "Hy4 slot prompt seam import");
                }
                forward_rows({toks + off, k}, false, last == c.layers && off + k == R);
                if (last != c.layers) {
                    seam_buf.resize(std::size_t{k} * 4U * c.hidden);
                    check(hipMemcpy(seam_buf.data(), vr.x0, seam_buf.size() * sizeof(float), hipMemcpyDeviceToHost),
                          "Hy4 slot prompt seam export");
                    hand.send(std::as_bytes(std::span(seam_buf)));
                } else if (off + k == R) {
                    slot_last.resize(c.vocab);
                    check(hipMemcpyAsync(slot_last.data(), vr.logits + std::size_t{k - 1U} * c.vocab,
                                         std::size_t{c.vocab} * 4U, hipMemcpyDeviceToHost, s), "slot prompt logits read");
                    check(hipStreamSynchronize(s), "slot prompt logits sync");
                }
                commit_rows(k);
            }
        }
    } catch (...) {  // the slot keeps its committed rows; the cohort resets it before reuse
        pos = p_start;
        tokens.resize(pos);
        vr.rows = 0U;
        throw;
    }
    if (pos != p_start + R) throw std::logic_error("hy4 hip forward: slot prompt position");
    book.finish(true);
}

void commit_slots(const std::uint32_t* accept) {
    cancel_bonus_engram();
    book.check_accept(accept);
    const auto pend = book.pending();
    if (engram_reader && vr.rows != 0U) {
        std::vector<std::uint8_t> keep(vr.rows, 0U);
        for (std::size_t i = 0; i < pend.size(); ++i)
            for (std::uint32_t j = 0; j < accept[i]; ++j)
                if (pend[i].row0 + j < vr.rows) keep[pend[i].row0 + j] = 1U;
        engram_reader->commit_speculative_mask(keep);
    }
    for (std::size_t i = 0; i < pend.size(); ++i) {
        bind_slot(pend[i].slot);
        pos = pend[i].pos0 + accept[i];
        tokens.resize(pos);
        if (df.on && accept[i]) {
            const auto row = pend[i].row0 + accept[i] - 1U;
            dfly_hidden((nx.on ? slot_hidden : vr.xn) + std::size_t{row} * c.hidden, pos - 1U);
        }
    }
    vr.rows = 0U;
    book.commit(accept);
}
