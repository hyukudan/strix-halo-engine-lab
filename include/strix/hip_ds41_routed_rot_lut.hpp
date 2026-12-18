#pragma once
#include <memory>
// DeepSeek-V4.1 HIP routed MoE seam for rot-lut275 / rot-lut325 overlay banks (including intra-layer mixed
// gate/up@275 + down@325 and gate/up@325 + down@275). Shared by BatchForward and DeviceForward.
//
// No device kernels are defined here: staging, compact route planning, clamped SwiGLU walks (decode walk_a8 and
// bit-exact WMMA iu8 tiled prefill), slot-indexed down projections all call the shared strix_hip_rot_lut
// launchers (strix/hip_rot_lut325_launcher.hpp, strix/hip_rot_lut275_launcher.hpp).
#include "strix/ds41_hybrid_rot_lut.hpp"
#include "strix/ds41_rot_lut_routes.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_rot_lut225_launcher.hpp"
#include "strix/hip_rot_lut275_launcher.hpp"
#include "strix/hip_rot_lut325_launcher.hpp"
#include "strix/profile/decline.hpp"
#include "strix/weight/hybrid_rot_lut_overlay.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::ds41::hip_routed_rot_lut {

namespace hy = weight::hybrid_rot_lut;
namespace rl = weight::rot_lut;
namespace hrl = ds41::hybrid_rot_lut;

inline constexpr unsigned kWmmaRowThreshold = 64U;

struct LayerBank {
    std::shared_ptr<std::uint8_t> storage;
    const std::uint8_t* gate = nullptr;
    const std::uint8_t* up = nullptr;
    const std::uint8_t* down = nullptr;
    hy::LayerPairWidths widths{};
    hrl::RoutedLayerBytes bytes{};

    [[nodiscard]] bool on() const noexcept { return storage != nullptr && widths.valid() && bytes.valid(); }
};

class State {
public:
    State() = default;
    ~State() { release(); }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&& other) noexcept { move_from(std::move(other)); }
    State& operator=(State&& other) noexcept {
        if (this != &other) {
            release();
            move_from(std::move(other));
        }
        return *this;
    }

    void release() noexcept {
        banks_.clear();
        for (void* p : ws_blocks_)
            if (p != nullptr) (void)hipFree(p);
        ws_blocks_.clear();
        x_codes_ = nullptr;
        x_steps_ = nullptr;
        act_ = nullptr;
        a_codes_ = nullptr;
        a_steps_ = nullptr;
        plan_count_ = nullptr;
        plan_experts_ = nullptr;
        plan_begins_ = nullptr;
        plan_rows_ = nullptr;
        plan_slots_ = nullptr;
        bank_bytes_ = 0U;
        ws_bytes_ = 0U;
        loaded_layers_ = 0U;
        identity_suffix_.clear();
    }

    // Separate streams share immutable bank storage only. Each enqueue sequence owns its plan and A8 workspace.
    [[nodiscard]] State share_banks(unsigned prompt_rows) const {
        State view;
        if (!active()) return view;
        view.copy_geometry(*this);
        view.max_rows_ = hip_rot_lut325::prefill_window_rows(prompt_rows);
        if (!view.max_rows_) throw std::invalid_argument("ds41 routed rot-lut: empty prefill workspace");
        view.banks_ = banks_;
        view.loaded_layers_ = loaded_layers_;
        view.identity_suffix_ = identity_suffix_;
        view.allocate_workspace();
        return view;
    }
    [[nodiscard]] unsigned capacity() const noexcept { return max_rows_; }
    [[nodiscard]] bool covers_layers(unsigned first, unsigned end) const noexcept {
        for (unsigned l = first; l < end; ++l)
            if (!replaces(l)) return false;
        return first < end;
    }
    [[nodiscard]] std::uint64_t prompt_workspace_bytes(unsigned rows) const noexcept {
        return hrl::routed_workspace_bytes(rows, top_k_, hidden_, inter_, bank_experts_);
    }

    // Loads every replaced layer in [first_layer, layers) from `overlay` according to `plan` and allocates the
    // routed pair workspace. Leaves this object inactive (0 device bytes) if no active layer is replaced.
    void load(const hy::Overlay& overlay, const hy::RoutedPlan& plan, unsigned first_layer, unsigned layers,
              unsigned hidden, unsigned expert_width, unsigned total_experts, unsigned expert_first,
              unsigned expert_end, unsigned world, unsigned rank, bool expert_tp, unsigned max_rows, unsigned top_k,
              std::string_view regime, std::ostream& decline_stream) {
        release();
        for (const std::string& line : plan.declines)
            static_cast<void>(profile::record_decline(
                hy::decline_of("routed-expert@" + overlay.summary().tag, profile::DeclineOrigin::load, regime, line),
                decline_stream));
        if (!overlay.on() || plan.replaced == 0U || first_layer >= layers) return;

        first_layer_ = first_layer;
        layers_ = layers;
        hidden_ = hidden;
        expert_width_ = expert_width;
        total_experts_ = total_experts;
        expert_first_ = expert_first;
        expert_end_ = expert_end;
        expert_tp_ = expert_tp;
        inter_ = expert_tp ? (expert_width / world) : expert_width;
        bank_experts_ = expert_tp ? total_experts : (expert_end > expert_first ? expert_end - expert_first : 0U);
        max_rows_ = max_rows;
        top_k_ = top_k;

        const auto g325 = hrl::routed_geometry<core::rot_lut325::Shape>(
            hidden, expert_width, total_experts, expert_first, expert_end, world, rank, expert_tp);
        const auto g275 = hrl::routed_geometry<core::rot_lut275::Shape>(
            hidden, expert_width, total_experts, expert_first, expert_end, world, rank, expert_tp);
        const auto g225 = hrl::routed_geometry<core::rot_lut225::Shape>(
            hidden, expert_width, total_experts, expert_first, expert_end, world, rank, expert_tp);

        std::uint64_t max_stage = 0U;
        unsigned active = 0U;
        for (unsigned l = first_layer; l < layers; ++l) {
            if (!plan.replaces(l)) continue;
            const auto lw = plan.layer_widths(l);
            const auto rb = hrl::routed_layer_bytes(lw, hidden, expert_width, total_experts, expert_first, expert_end,
                                                    world, rank, expert_tp);
            if (!rb.valid())
                throw std::invalid_argument("ds41 routed rot-lut: rank bank geometry is not a valid pair bank shape");
            max_stage = std::max(max_stage, rb.max_bank());
            ++active;
        }
        if (active == 0U) return;

        banks_.resize(layers);
        std::vector<std::uint8_t> stage(static_cast<std::size_t>(max_stage));
        for (unsigned l = first_layer; l < layers; ++l) {
            if (!plan.replaces(l)) continue;
            const auto lw = plan.layer_widths(l);
            const auto rb = hrl::routed_layer_bytes(lw, hidden, expert_width, total_experts, expert_first, expert_end,
                                                    world, rank, expert_tp);
            const auto& sites = plan.layers.at(l);
            void* raw_bank = nullptr;
            hip_check_prefixed("ds41 routed rot-lut: ", hipMalloc(&raw_bank, static_cast<std::size_t>(rb.total())),
                               "layer bank allocation");
            auto* bank = static_cast<std::uint8_t*>(raw_bank);
            LayerBank lb;
            lb.storage.reset(bank, [](std::uint8_t* p) { (void)hipFree(p); });
            lb.gate = bank;
            lb.up = bank + rb.gate;
            lb.down = bank + rb.gate + rb.up;
            lb.widths = lw;
            lb.bytes = rb;
            banks_[l] = lb;  // owned immediately so an error below frees it via ~State()

            const std::array<std::uint64_t, 3> offsets{0U, rb.gate, rb.gate + rb.up};
            const std::array<std::uint64_t, 3> mat_bytes{rb.gate, rb.up, rb.down};
            for (unsigned mat = 0U; mat < hrl::kRoutedMatrices; ++mat) {
                const unsigned bits = mat != 2U ? lw.gate_up : lw.down;
                const std::uint64_t one = mat_bytes[mat] / bank_experts_;
                for (unsigned e = expert_first; e < expert_end; ++e) {
                    const hy::AdmittedSite& site = *sites[std::size_t{e} * hrl::kRoutedMatrices + mat];
                    const std::size_t local_e = static_cast<std::size_t>(e - expert_first);
                    const std::span<std::uint8_t> out(stage.data() + local_e * one, static_cast<std::size_t>(one));
                    if (bits == hy::kRoutedBits) {
                        rl::PackTiles tiles;
                        if (const auto status = overlay.bind_tiles(site, tiles); !status)
                            throw std::runtime_error("ds41 routed rot-lut325 bind: " + status.detail);
                        hrl::slice_routed_matrix(tiles.view(), g325, mat, out);
                    } else if (bits == hy::kRouted275Bits) {
                        rl::PackTiles275 tiles;
                        if (const auto status = overlay.bind_tiles(site, tiles); !status)
                            throw std::runtime_error("ds41 routed rot-lut275 bind: " + status.detail);
                        hrl::slice_routed_matrix(tiles.view(), g275, mat, out);
                    } else {
                        rl::PackTiles225 tiles;
                        if (const auto status = overlay.bind_tiles(site, tiles); !status)
                            throw std::runtime_error("ds41 routed rot-lut225 bind: " + status.detail);
                        hrl::slice_routed_matrix(tiles.view(), g225, mat, out);
                    }
                }
                hip_check_prefixed("ds41 routed rot-lut: ",
                                   hipMemcpy(bank + offsets[mat], stage.data(), static_cast<std::size_t>(mat_bytes[mat]),
                                             hipMemcpyHostToDevice),
                                   "layer bank upload");
            }
            bank_bytes_ += rb.total();
            ++loaded_layers_;
        }

        allocate_workspace();
        identity_suffix_ = hrl::routed_identity_suffix(plan, first_layer, layers, overlay.content_hex(), expert_tp);
    }

    [[nodiscard]] bool active() const noexcept { return loaded_layers_ != 0U; }
    [[nodiscard]] unsigned loaded_layers() const noexcept { return loaded_layers_; }
    [[nodiscard]] bool replaces(unsigned layer) const noexcept { return layer < banks_.size() && banks_[layer].on(); }
    [[nodiscard]] hy::LayerPairWidths layer_widths(unsigned layer) const noexcept {
        return replaces(layer) ? banks_[layer].widths : hy::LayerPairWidths{};
    }
    [[nodiscard]] std::uint64_t bank_bytes() const noexcept { return bank_bytes_; }
    [[nodiscard]] std::uint64_t workspace_bytes() const noexcept { return ws_bytes_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return bank_bytes_ + ws_bytes_; }
    [[nodiscard]] std::uint64_t layer_expert_bytes(unsigned layer) const noexcept {
        return replaces(layer) && bank_experts_ != 0U ? banks_[layer].bytes.total() / bank_experts_ : 0U;
    }
    [[nodiscard]] const std::string& identity_suffix() const noexcept { return identity_suffix_; }

    // Evaluates layer's routed experts into slot-indexed `raw_out` ([rows * top_k, hidden]) matching the contract
    // read by ds41::enqueue_half_sum / Op::combine.
    void enqueue(unsigned layer, const float* x, const std::uint32_t* ids, float* raw_out, unsigned rows,
                 float swiglu_limit, hipStream_t stream, const BuildRoutesView* built = nullptr) const {
        if (!rows || rows > max_rows_ || !replaces(layer))
            throw std::invalid_argument("ds41 routed rot-lut: invalid layer or row count");
        const std::size_t n = std::size_t{rows} * hidden_;
        hip_check_prefixed("ds41 routed rot-lut: ",
            hip_rot_lut325::stage_a8({rows, hidden_, {x, n}, {x_codes_, n}, {x_steps_, n / core::rot_lut_pair::kGroup}}, stream),
            "input stage_a8");
        enqueue_staged(layer, x_codes_, x_steps_, ids, raw_out, rows, swiglu_limit, stream, built);
    }

    // Borrow signed FWHT A8g64 rows through the gate/up launch on this stream.
    void enqueue_staged(unsigned layer, const std::int8_t* codes, const float* steps, const std::uint32_t* ids,
                        float* raw_out, unsigned rows, float swiglu_limit, hipStream_t stream,
                        const BuildRoutesView* built = nullptr) const {
        if (!replaces(layer) || !codes || !steps || !rows || rows > max_rows_)
            throw std::invalid_argument("ds41 routed rot-lut: invalid staged input");
        const LayerBank& lb = banks_[layer];
        const unsigned P = rows * top_k_;
        const std::size_t x_n = std::size_t{rows} * hidden_;
        const std::size_t a_n = std::size_t{P} * inter_;
        const std::size_t y_n = std::size_t{P} * hidden_;

        // Raw slots are scratch until down. The activation stage consumes every
        // live gate/up value on this stream before down overwrites its slot.
        float* act = act_ ? act_ : raw_out;
        const bool direct_all = (rows == 1U && expert_first_ == 0U && expert_end_ == total_experts_);
        if (direct_all) {
            const core::rot_lut325::PairList wide_pairs{nullptr, ids, nullptr, nullptr, P, P, false};
            launch_gate_up(lb, codes, steps, act, rows, x_n, a_n, wide_pairs, 1U, swiglu_limit, stream);
            hip_check_prefixed(
                "ds41 routed rot-lut: ",
                hip_rot_lut325::stage_a8({P, inter_, {act, a_n}, {a_codes_, a_n}, {a_steps_, a_n / core::rot_lut_pair::kGroup}},
                                         stream),
                "activation stage_a8");
            const core::rot_lut325::PairList down_pairs{nullptr, ids, nullptr, nullptr, P, P, true};
            launch_down(lb, P, a_n, y_n, raw_out, down_pairs, 1U, stream);
            return;
        }

        const bool use_wmma = rows >= kWmmaRowThreshold;
        const unsigned tile_rows = use_wmma ? hip_rot_lut325::wmma_tile_rows() : 0U;
        const unsigned chunk = use_wmma ? core::rot_lut325::kWmmaChunk : (rows == 1U ? 1U : 4U);
        const unsigned max_groups =
            use_wmma ? std::min(P, bank_experts_ + P / tile_rows) : std::min(P, bank_experts_);
        core::rot_lut325::CompactPairsLaunch compact{
            ids, P, top_k_, expert_first_, expert_end_, tile_rows,
            plan_count_, plan_experts_, plan_begins_, plan_rows_, plan_slots_, nullptr, tile_rows == 64U ? plan_count_ + 1U : nullptr};
        if (built && bind_rot_lut_routes(compact, *built)) {
            if (tile_rows)
                hip_check_prefixed("ds41 routed rot-lut: ",
                    hip_rot_lut325::tile_pairs(compact, built->counts, built->experts, built->begins, stream), "tile_pairs");
        } else
            hip_check_prefixed("ds41 routed rot-lut: ", hip_rot_lut325::compact_pairs(compact, stream), "compact_pairs");

        const core::rot_lut325::PairList wide_pairs{
            compact.count, compact.experts, compact.begins, compact.rows, max_groups, P, false, nullptr, total_experts_, compact.short_groups};
        launch_gate_up(lb, codes, steps, act, rows, x_n, a_n, wide_pairs, chunk, swiglu_limit, stream);
        hip_check_prefixed(
            "ds41 routed rot-lut: ",
            hip_rot_lut325::stage_a8({P, inter_, {act, a_n}, {a_codes_, a_n}, {a_steps_, a_n / core::rot_lut_pair::kGroup},
                                      compact.begins, compact.count},
                                     stream),
            "activation stage_a8");
        const core::rot_lut325::PairList down_pairs{
            compact.count, compact.experts, compact.begins, nullptr, max_groups, P, true, compact.slots, total_experts_, compact.short_groups};
        launch_down(lb, P, a_n, y_n, raw_out, down_pairs, chunk, stream);
    }

private:
    template <class T>
    T* alloc_ws(std::size_t count) {
        ws_blocks_.reserve(ws_blocks_.size() + 1U);
        void* p = nullptr;
        const std::size_t bytes = count * sizeof(T);
        hip_check_prefixed("ds41 routed rot-lut: ", hipMalloc(&p, std::max<std::size_t>(bytes, 16U)), "workspace allocation");
        ws_blocks_.push_back(p);
        ws_bytes_ += bytes;
        return static_cast<T*>(p);
    }

    void allocate_workspace() {
        const std::size_t pairs = std::size_t{max_rows_} * top_k_;
        const std::size_t groups_cap = hrl::routed_max_plan_groups(max_rows_, top_k_, bank_experts_);
        x_codes_ = alloc_ws<std::int8_t>(std::size_t{max_rows_} * hidden_);
        x_steps_ = alloc_ws<float>(std::size_t{max_rows_} * (hidden_ / core::rot_lut_pair::kGroup));
        if (inter_ > hidden_) act_ = alloc_ws<float>(pairs * inter_);
        a_codes_ = alloc_ws<std::int8_t>(pairs * inter_);
        a_steps_ = alloc_ws<float>(pairs * (inter_ / core::rot_lut_pair::kGroup));
        plan_count_ = alloc_ws<std::uint32_t>(2U + bank_experts_);  // all count, short count and indices
        plan_experts_ = alloc_ws<std::uint32_t>(groups_cap);
        plan_begins_ = alloc_ws<std::uint32_t>(groups_cap + 1U);
        plan_rows_ = alloc_ws<std::uint32_t>(pairs);
        plan_slots_ = alloc_ws<std::uint32_t>(pairs);
    }

    void launch_gate_up(const LayerBank& lb, const std::int8_t* codes, const float* steps,
                        float* act, unsigned rows, std::size_t x_n, std::size_t a_n,
                        const core::rot_lut325::PairList& pairs, unsigned chunk, float limit, hipStream_t stream) const {
        if (lb.widths.gate_up == hy::kRoutedBits) {
            const core::rot_lut325::Shape s{inter_, hidden_, bank_experts_};
            const core::rot_lut325::WalkA8Launch w{
                s, {{lb.gate, static_cast<std::size_t>(lb.bytes.gate)}, {lb.up, static_cast<std::size_t>(lb.bytes.up)}},
                rows, {codes, x_n}, {steps, x_n / core::rot_lut_pair::kGroup}, {act, a_n}, pairs, chunk};
            hip_check_prefixed("ds41 routed rot-lut325: ", hip_rot_lut325::swiglu_clamped_a8(w, limit, stream),
                               "gate/up walk");
        } else if (lb.widths.gate_up == hy::kRouted275Bits) {
            const core::rot_lut275::Shape s{inter_, hidden_, bank_experts_};
            const core::rot_lut275::WalkA8Launch w{
                s, {{lb.gate, static_cast<std::size_t>(lb.bytes.gate)}, {lb.up, static_cast<std::size_t>(lb.bytes.up)}},
                rows, {codes, x_n}, {steps, x_n / core::rot_lut_pair::kGroup}, {act, a_n}, pairs, chunk};
            hip_check_prefixed("ds41 routed rot-lut275: ", hip_rot_lut275::swiglu_clamped_a8(w, limit, stream),
                               "gate/up walk");
        } else {
            const core::rot_lut225::Shape s{inter_, hidden_, bank_experts_};
            const core::rot_lut225::WalkA8Launch w{
                s, {{lb.gate, static_cast<std::size_t>(lb.bytes.gate)}, {lb.up, static_cast<std::size_t>(lb.bytes.up)}},
                rows, {codes, x_n}, {steps, x_n / core::rot_lut_pair::kGroup}, {act, a_n}, pairs, chunk};
            hip_check_prefixed("ds41 routed rot-lut225: ", hip_rot_lut225::swiglu_clamped_a8(w, limit, stream),
                               "gate/up walk");
        }
    }

    void launch_down(const LayerBank& lb, unsigned pairs_n, std::size_t a_n, std::size_t y_n, float* out,
                     const core::rot_lut325::PairList& pairs, unsigned chunk, hipStream_t stream) const {
        if (lb.widths.down == hy::kRoutedBits) {
            const core::rot_lut325::Shape s{hidden_, inter_, bank_experts_};
            const core::rot_lut325::WalkA8Launch w{
                s, {{lb.down, static_cast<std::size_t>(lb.bytes.down)}, {}}, pairs_n,
                {a_codes_, a_n}, {a_steps_, a_n / core::rot_lut_pair::kGroup}, {out, y_n}, pairs, chunk};
            hip_check_prefixed("ds41 routed rot-lut325: ", hip_rot_lut325::project_a8(w, stream), "down walk");
        } else if (lb.widths.down == hy::kRouted275Bits) {
            const core::rot_lut275::Shape s{hidden_, inter_, bank_experts_};
            const core::rot_lut275::WalkA8Launch w{
                s, {{lb.down, static_cast<std::size_t>(lb.bytes.down)}, {}}, pairs_n,
                {a_codes_, a_n}, {a_steps_, a_n / core::rot_lut_pair::kGroup}, {out, y_n}, pairs, chunk};
            hip_check_prefixed("ds41 routed rot-lut275: ", hip_rot_lut275::project_a8(w, stream), "down walk");
        } else {
            const core::rot_lut225::Shape s{hidden_, inter_, bank_experts_};
            const core::rot_lut225::WalkA8Launch w{
                s, {{lb.down, static_cast<std::size_t>(lb.bytes.down)}, {}}, pairs_n,
                {a_codes_, a_n}, {a_steps_, a_n / core::rot_lut_pair::kGroup}, {out, y_n}, pairs, chunk};
            hip_check_prefixed("ds41 routed rot-lut225: ", hip_rot_lut225::project_a8(w, stream), "down walk");
        }
    }

    void copy_geometry(const State& o) noexcept {
        first_layer_ = o.first_layer_;
        layers_ = o.layers_;
        hidden_ = o.hidden_;
        expert_width_ = o.expert_width_;
        total_experts_ = o.total_experts_;
        expert_first_ = o.expert_first_;
        expert_end_ = o.expert_end_;
        inter_ = o.inter_;
        bank_experts_ = o.bank_experts_;
        max_rows_ = o.max_rows_;
        top_k_ = o.top_k_;
        expert_tp_ = o.expert_tp_;
    }

    void move_from(State&& o) noexcept {
        banks_ = std::move(o.banks_);
        ws_blocks_ = std::move(o.ws_blocks_);
        x_codes_ = std::exchange(o.x_codes_, nullptr);
        x_steps_ = std::exchange(o.x_steps_, nullptr);
        act_ = std::exchange(o.act_, nullptr);
        a_codes_ = std::exchange(o.a_codes_, nullptr);
        a_steps_ = std::exchange(o.a_steps_, nullptr);
        plan_count_ = std::exchange(o.plan_count_, nullptr);
        plan_experts_ = std::exchange(o.plan_experts_, nullptr);
        plan_begins_ = std::exchange(o.plan_begins_, nullptr);
        plan_rows_ = std::exchange(o.plan_rows_, nullptr);
        plan_slots_ = std::exchange(o.plan_slots_, nullptr);
        copy_geometry(o);
        bank_bytes_ = std::exchange(o.bank_bytes_, 0U);
        ws_bytes_ = std::exchange(o.ws_bytes_, 0U);
        loaded_layers_ = std::exchange(o.loaded_layers_, 0U);
        identity_suffix_ = std::move(o.identity_suffix_);
    }

    std::vector<LayerBank> banks_;
    std::vector<void*> ws_blocks_;
    std::int8_t *x_codes_ = nullptr, *a_codes_ = nullptr;
    float *x_steps_ = nullptr, *act_ = nullptr, *a_steps_ = nullptr;
    std::uint32_t *plan_count_ = nullptr, *plan_experts_ = nullptr, *plan_begins_ = nullptr;
    std::uint32_t *plan_rows_ = nullptr, *plan_slots_ = nullptr;
    unsigned first_layer_ = 0U, layers_ = 0U, hidden_ = 0U, expert_width_ = 0U;
    unsigned total_experts_ = 0U, expert_first_ = 0U, expert_end_ = 0U, inter_ = 0U, bank_experts_ = 0U;
    unsigned max_rows_ = 0U, top_k_ = 0U;
    bool expert_tp_ = false;
    std::uint64_t bank_bytes_ = 0U, ws_bytes_ = 0U;
    unsigned loaded_layers_ = 0U;
    std::string identity_suffix_;
};

}  // namespace strix::ds41::hip_routed_rot_lut
