// Compiled home of the rot-lut pack binding (strix/hip_rot_lut_binding.hpp): the registry the shared families consult,
// the per-stream workspace, the A8 input stage that reads a caller's rows in place, the routed-bank evaluation and the
// upload of a binding plan. The matrix evaluations themselves are the launches of src/hip_rot_lut_launcher.hip; the
// operand kernels a bound family needs around them are core/lowprec_hip/rot_lut_bound_kernels.hpp.
#include "core/lowprec_hip/rot_lut_bound_kernels.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_rot_lut_binding.hpp"
#include "strix/profile/decline.hpp"
#include "strix/q6p_registry.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace strix::hip_rot_lut {
namespace {

namespace fmt = weight::rot_lut;
namespace kb = core::rot_lut_bound;
using core::iu4r_a8::ActivationWords;

static_assert(kMaxBoundRows == kb::kMaxBoundRows && kTableWords == kb::kBoundTableWords);

struct Registry {
    std::mutex mutex;
    std::unordered_map<const void*, std::shared_ptr<const BoundMatrix>> matrices;
    std::atomic<std::uint64_t> generation{1U};
    // Called with mutex held; exhaustion is latched so no old graph can become current again.
    void changed() noexcept {
        const auto old = generation.load(std::memory_order_relaxed);
        generation.store(old == 0U || old == UINT64_MAX ? 0U : old + 1U, std::memory_order_release);
    }
};
Registry& registry() {
    static Registry r;
    return r;
}

// One block of device scratch. A stream keeps its current block; a block that became too small is retired, not
// freed, because a kernel queued on the stream (or captured in a graph) may still read it.
struct Arena {
    void* base = nullptr;
    std::size_t bytes = 0;
};
struct Workspaces {
    std::mutex mutex;
    std::unordered_map<hipStream_t, Arena> current;
    std::vector<void*> retired;
};
Workspaces& workspaces() {
    static Workspaces w;
    return w;
}
std::size_t workspace_sum(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error("rot-lut workspace size overflow");
    return a + b;
}
std::size_t workspace_bytes(std::size_t n) {
    if (n > (std::numeric_limits<std::size_t>::max() - 15U) / 4U)
        throw std::overflow_error("rot-lut workspace size overflow");
    return (n * 4U + 15U) & ~std::size_t{15};
}

bool single_row_bound(const void* original, std::uint32_t width, std::uint32_t outputs) noexcept {
    return find_bound(original, outputs, width) != nullptr;
}

bool matrix_admitted(const BoundMatrix& m) noexcept {
    return (m.view.bits == 4U || m.view.bits == 6U) && m.view.rows != 0U && fmt::admits(m.view.columns) &&
           m.view.tiles != nullptr && m.view.row_scale != nullptr && m.tables != nullptr && m.experts != 0U &&
           m.expert_rows != 0U && m.view.rows == m.experts * m.expert_rows;
}

// STRIX_ROT_LUT_VALU_AHEAD: on (default) enables 2-tile load-ahead in the per-token lane schedule (routed_valu,
// routed_glu_valu, rows_valu); off restores the original tile-at-a-time schedule (same bits, A/B ablation).
bool valu_ahead_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_ROT_LUT_VALU_AHEAD", true);
    return on;
}

template <unsigned Ahead>
hipError_t launch_routed_ahead(const BoundMatrix& bank, const std::uint32_t* routes, unsigned slots, const std::uint32_t* codes,
                               unsigned code_stride, const float* scales, unsigned scale_stride, float* out, std::size_t out_stride,
                               hipStream_t stream) {
    const kb::RoutedArgs args{bank.view.tiles, bank.view.row_scale, bank.tables, routes,
                          reinterpret_cast<const ActivationWords*>(codes), scales, out, out_stride,
                          bank.expert_rows, bank.experts, bank.view.columns, code_stride, scale_stride};
    const dim3 grid(bank.expert_rows, slots);
    if (bank.view.bits == 4U) STRIX_HIP_LAUNCH_GGL(Wave32, (kb::routed_valu<4U, Ahead>), grid, dim3(32U), 0U, stream, args);
    else STRIX_HIP_LAUNCH_GGL(Wave32, (kb::routed_valu<6U, Ahead>), grid, dim3(32U), 0U, stream, args);
    return hipGetLastError();
}
hipError_t launch_routed(const BoundMatrix& bank, const std::uint32_t* routes, unsigned slots, const std::uint32_t* codes,
                         unsigned code_stride, const float* scales, unsigned scale_stride, float* out, std::size_t out_stride,
                         hipStream_t stream) {
    return valu_ahead_enabled() && (reinterpret_cast<std::uintptr_t>(bank.view.tiles) & 3U) == 0U
        ? launch_routed_ahead<kb::kValuAhead>(bank, routes, slots, codes, code_stride, scales, scale_stride, out, out_stride, stream)
        : launch_routed_ahead<1U>(bank, routes, slots, codes, code_stride, scales, scale_stride, out, out_stride, stream);
}

// The level table of a pack entry as launch words.
template <unsigned Bits>
void table_words(const weight::rot_lut::PackMatrix& matrix, std::uint32_t* words) {
    fmt::Header<Bits> header;
    if (const char* why = fmt::Header<Bits>::read(matrix.header, header); *why != '\0')
        throw std::invalid_argument("rot-lut binding: " + matrix.tensor + ": " + why);
    const auto table = fmt::device_table(header);
    std::memset(words, 0, kTableWords * sizeof(std::uint32_t));
    std::memcpy(words, &table, sizeof(table));
}

}  // namespace

namespace {
// The registered matrix of exactly this shape, whatever the dispatch scope (the callers below decide the scope).
std::shared_ptr<const BoundMatrix> lookup_bound(const void* original, std::uint32_t rows, std::uint32_t columns,
                                                std::uint32_t experts) noexcept {
    auto& r = registry();
    const std::lock_guard lock(r.mutex);
    const auto it = r.matrices.find(original);
    if (it == r.matrices.end()) return nullptr;
    const auto& m = *it->second;
    return m.experts == experts && m.expert_rows == rows && m.view.columns == columns ? it->second : nullptr;
}
// Suspension depth the innermost PromptWalkScope of this thread declared for its rows (-1: none).
thread_local int prompt_walk_depth = -1;
}  // namespace

std::shared_ptr<const BoundMatrix> find_bound(const void* original, std::uint32_t rows, std::uint32_t columns,
                                              std::uint32_t experts) noexcept {
    if (bound_count() == 0U || q6p::iu4::suspended() || q6p::iu4::tap_active()) return nullptr;
    return lookup_bound(original, rows, columns, experts);
}

PromptWalkScope::PromptWalkScope() noexcept : previous_(prompt_walk_depth) { prompt_walk_depth = q6p::iu4::suspend_depth; }
PromptWalkScope::~PromptWalkScope() { prompt_walk_depth = previous_; }
moe_rot_lut_prompt::Scope prompt_scope() noexcept {
    return {q6p::iu4::suspend_depth, prompt_walk_depth, q6p::iu4::tap_active()};
}
std::shared_ptr<const BoundMatrix> find_bound_prompt(const void* original, std::uint32_t rows, std::uint32_t columns,
                                                     std::uint32_t experts) noexcept {
    if (bound_count() == 0U || !moe_rot_lut_prompt::lookup_open(prompt_scope())) return nullptr;
    return lookup_bound(original, rows, columns, experts);
}

bool registered(const void* original) noexcept {
    if (bound_count() == 0U || !original) return false;
    auto& r = registry();
    const std::lock_guard lock(r.mutex);
    return r.matrices.contains(original);
}

void record_site_decline(std::string_view site, std::string_view reason) {
    // The process decline log keeps one row per distinct (site, reason) (strix-decline/v1).
    profile::record_decline({std::string(kLever), "bound", "incumbent weights", profile::DeclineOrigin::backend, "",
                             "site=" + std::string(site) + " " + std::string(reason)},
                            std::cerr);
}

Workspace workspace(hipStream_t stream, std::size_t code_words, std::size_t scale_count, std::size_t out_floats) {
    const auto code_bytes = workspace_bytes(code_words), scale_bytes = workspace_bytes(scale_count);
    const auto need = workspace_sum(workspace_sum(code_bytes, scale_bytes), workspace_bytes(out_floats));
    if (need == 0U) return {};
    auto& w = workspaces();
    const std::lock_guard lock(w.mutex);
    auto& arena = w.current[stream];
    if (arena.bytes < need) {
        // Only growth needs a HIP query: ordinary warm launches retain the incumbent host path.
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        hip_check(hipStreamIsCapturing(stream, &capture), "rot-lut workspace capture query");
        if (capture != hipStreamCaptureStatusNone)
            throw std::invalid_argument("rot-lut workspace must be reserved before graph capture");
        void* fresh = nullptr;
        hip_check(hipMalloc(&fresh, need), "rot-lut binding workspace allocation");
        if (arena.base) w.retired.push_back(arena.base);
        arena = {fresh, need};
    }
    auto* base = static_cast<std::uint8_t*>(arena.base);
    return {reinterpret_cast<std::uint32_t*>(base), reinterpret_cast<float*>(base + code_bytes),
            reinterpret_cast<float*>(base + code_bytes + scale_bytes)};
}

std::uint64_t binding_generation() noexcept {
    return registry().generation.load(std::memory_order_acquire);
}

std::uint64_t prepare_graph_workspace(hipStream_t stream, unsigned rows, unsigned routed_slots,
    std::uint64_t byte_budget) {
    if (rows == 0U || rows > kMaxBoundRows || routed_slots == 0U || routed_slots > kMaxRoutedSlots)
        throw std::invalid_argument("rot-lut graph workspace shape exceeds bound launch limits");
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    hip_check(hipStreamIsCapturing(stream, &capture), "rot-lut graph workspace preparation query");
    if (capture != hipStreamCaptureStatusNone)
        throw std::invalid_argument("rot-lut graph workspace preparation requires an uncaptured stream");
    std::size_t codes = 0U, scales = 0U, outputs = 0U;
    std::array<std::size_t, kMaxBoundSegments> largest{};
    {
        auto& r = registry();
        const std::lock_guard lock(r.mutex);
        for (const auto& entry : r.matrices) {
            const auto& m = *entry.second;
            const auto inputs = std::size_t{rows} * (m.experts > 1U ? routed_slots : 1U);
            codes = std::max(codes, a8_code_words(inputs, m.view.columns));
            scales = std::max(scales, a8_scales(inputs, m.view.columns));
            outputs = std::max(outputs, inputs * m.expert_rows);
            if (m.experts == 1U) {
                // A dense site can combine several matrices. Sum the largest admitted segments,
                // independent of registration order, to bound its contiguous staging output.
                std::size_t value = m.expert_rows;
                for (auto& slot : largest) if (value > slot) std::swap(value, slot);
            }
        }
    }
    std::size_t dense_outputs = 0U;
    for (const auto value : largest) dense_outputs = workspace_sum(dense_outputs, value);
    if (dense_outputs > std::numeric_limits<std::size_t>::max() / rows)
        throw std::overflow_error("rot-lut graph workspace output overflow");
    outputs = std::max(outputs, dense_outputs * rows);
    const auto need = workspace_sum(workspace_sum(workspace_bytes(codes), workspace_bytes(scales)), workspace_bytes(outputs));
    if (need == 0U) return 0U;
    if (need > byte_budget) throw std::invalid_argument("rot-lut graph workspace exceeds admission");
    const auto reserved = workspace(stream, codes, scales, outputs);
    hipDeviceptr_t allocation{};
    std::size_t bytes = 0U;
    hip_check(hipMemGetAddressRange(&allocation, &bytes, reinterpret_cast<hipDeviceptr_t>(reserved.codes)),
        "rot-lut graph workspace extent");
    if (bytes > byte_budget) throw std::invalid_argument("rot-lut graph native workspace exceeds admission");
    return bytes;
}

hipError_t stage_rows(const RowPointers& input, bool bf16, unsigned rows, unsigned width, std::uint32_t* codes, float* scales,
                      hipStream_t stream) {
    if (rows == 0U || rows > kMaxBoundRows || !fmt::admits(width) || !codes || !scales) return hipErrorInvalidValue;
    for (unsigned r = 0; r < rows; ++r)
        if (!input.row[r]) return hipErrorInvalidValue;
    kb::StageRowsArgs args{};
    for (unsigned r = 0; r < rows; ++r) args.row[r] = input.row[r];
    args.codes = reinterpret_cast<ActivationWords*>(codes);
    args.scales = scales;
    args.width = width;
    const dim3 grid(width / fmt::kTile, rows);
    if (bf16) STRIX_HIP_LAUNCH_GGL(Wave32, kb::stage_rows<std::uint16_t>, grid, dim3(32U), 0U, stream, args);
    else STRIX_HIP_LAUNCH_GGL(Wave32, kb::stage_rows<float>, grid, dim3(32U), 0U, stream, args);
    return hipGetLastError();
}

hipError_t integer_rows(const MatrixView& matrix, const std::uint32_t* codes, const float* scales, unsigned inputs, float* out,
                        hipStream_t stream) {
    if (inputs <= kMaxRowsValu || tensor_schedules_refusal().empty()) return integer(matrix, codes, scales, inputs, out, stream);
    // No tensor schedule on this device: the lane schedule in groups of four rows (the same bits).
    const std::size_t code_words = a8_code_words(1U, matrix.columns), scale_count = a8_scales(1U, matrix.columns);
    for (unsigned first = 0; first < inputs; first += kMaxRowsValu) {
        const unsigned n = inputs - first < kMaxRowsValu ? inputs - first : kMaxRowsValu;
        if (const auto e = rows_valu(matrix, codes + first * code_words, scales + first * scale_count, n,
                                     out + static_cast<std::size_t>(first) * matrix.rows, stream); e != hipSuccess)
            return e;
    }
    return hipSuccess;
}

hipError_t project_rows(const BoundMatrix& matrix, const RowPointers& input, bool bf16, const OutPointers& output, unsigned rows,
                        hipStream_t stream) {
    if (!matrix_admitted(matrix) || matrix.experts != 1U || rows == 0U || rows > kMaxBoundRows) return hipErrorInvalidValue;
    const auto& view = matrix.view;
    bool consecutive = true;
    for (unsigned r = 0; r < rows; ++r) {
        if (!output.row[r]) return hipErrorInvalidValue;
        consecutive = consecutive && output.row[r] == output.row[0] + static_cast<std::size_t>(r) * view.rows;
    }
    const auto ws = workspace(stream, a8_code_words(rows, view.columns), a8_scales(rows, view.columns),
                              consecutive ? 0U : static_cast<std::size_t>(rows) * view.rows);
    if (const auto e = stage_rows(input, bf16, rows, view.columns, ws.codes, ws.scales, stream); e != hipSuccess) return e;
    if (const auto e = integer_rows(view, ws.codes, ws.scales, rows, consecutive ? output.row[0] : ws.out, stream); e != hipSuccess)
        return e;
    if (!consecutive) {
        kb::ScatterRowsArgs scatter{};
        for (unsigned r = 0; r < rows; ++r) scatter.row[r] = output.row[r];
        STRIX_HIP_LAUNCH_GGL(Wave32, kb::scatter_rows<256U>, dim3((view.rows + 255U) / 256U, rows), dim3(256U), 0U, stream,
                             static_cast<const float*>(ws.out), scatter, view.rows);
        if (const auto e = hipGetLastError(); e != hipSuccess) return e;
    }
    return hipSuccess;
}

hipError_t routed_gate_up(const BoundMatrix& gate, const BoundMatrix& up, const void* hidden, bool bf16,
                          const std::uint32_t* routes, unsigned slots, float* slot_base, std::size_t slot_stride,
                          hipStream_t stream) {
    if (!matrix_admitted(gate) || !matrix_admitted(up) || !hidden || !routes || !slot_base || slots == 0U ||
        slots > kMaxRoutedSlots || gate.view.columns != up.view.columns || gate.expert_rows != up.expert_rows ||
        gate.experts != up.experts || slot_stride < 2U * std::size_t{gate.expert_rows})
        return hipErrorInvalidValue;
    const unsigned width = gate.view.columns;
    const auto ws = workspace(stream, a8_code_words(1U, width), a8_scales(1U, width), 0U);
    RowPointers input{};
    input.row[0] = hidden;
    if (const auto e = stage_rows(input, bf16, 1U, width, ws.codes, ws.scales, stream); e != hipSuccess) return e;
    if (const auto e = launch_routed(gate, routes, slots, ws.codes, 0U, ws.scales, 0U, slot_base, slot_stride, stream);
        e != hipSuccess)
        return e;
    return launch_routed(up, routes, slots, ws.codes, 0U, ws.scales, 0U, slot_base + gate.expert_rows, slot_stride, stream);
}

hipError_t routed_gate_up_activation(const BoundMatrix& gate, const BoundMatrix& up, const void* hidden, bool bf16,
                                     const std::uint32_t* routes, unsigned slots, float* slot_base, std::size_t slot_stride,
                                     const std::uint32_t* status, hipStream_t stream) {
    if (!matrix_admitted(gate) || !matrix_admitted(up) || !hidden || !routes || !slot_base || slots == 0U ||
        slots > kMaxRoutedSlots || gate.view.columns != up.view.columns || gate.expert_rows != up.expert_rows ||
        gate.experts != up.experts || gate.view.bits != up.view.bits || slot_stride < 2U * std::size_t{gate.expert_rows})
        return hipErrorInvalidValue;
    const unsigned width = gate.view.columns;
    const auto ws = workspace(stream, a8_code_words(1U, width), a8_scales(1U, width), 0U);
    RowPointers input{};
    input.row[0] = hidden;
    if (const auto e = stage_rows(input, bf16, 1U, width, ws.codes, ws.scales, stream); e != hipSuccess) return e;
    const kb::RoutedGluArgs args{gate.view.tiles, gate.view.row_scale, gate.tables, up.view.tiles, up.view.row_scale, up.tables,
                                 routes, reinterpret_cast<const ActivationWords*>(ws.codes), ws.scales, status, slot_base,
                                 slot_stride, gate.expert_rows, gate.experts, width};
    const dim3 grid(gate.expert_rows, slots);
    if (valu_ahead_enabled() && (reinterpret_cast<std::uintptr_t>(gate.view.tiles) & 3U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(up.view.tiles) & 3U) == 0U) {
        if (gate.view.bits == 4U) STRIX_HIP_LAUNCH_GGL(Wave32, (kb::routed_glu_valu<4U, kb::kValuAhead>), grid, dim3(32U), 0U, stream, args);
        else STRIX_HIP_LAUNCH_GGL(Wave32, (kb::routed_glu_valu<6U, kb::kValuAhead>), grid, dim3(32U), 0U, stream, args);
    } else {
        if (gate.view.bits == 4U) STRIX_HIP_LAUNCH_GGL(Wave32, (kb::routed_glu_valu<4U, 1U>), grid, dim3(32U), 0U, stream, args);
        else STRIX_HIP_LAUNCH_GGL(Wave32, (kb::routed_glu_valu<6U, 1U>), grid, dim3(32U), 0U, stream, args);
    }
    return hipGetLastError();
}

hipError_t routed_down(const BoundMatrix& down, const float* slot_base, std::size_t slot_stride, const std::uint32_t* routes,
                       const float* route_weights, unsigned slots, float* accumulation, hipStream_t stream) {
    if (!matrix_admitted(down) || !slot_base || !routes || !route_weights || !accumulation || slots == 0U ||
        slots > kMaxRoutedSlots || slots > kMaxBoundRows)
        return hipErrorInvalidValue;
    const unsigned width = down.view.columns, outputs = down.expert_rows;
    const auto code_words = static_cast<unsigned>(a8_code_words(1U, width)), scale_count = static_cast<unsigned>(a8_scales(1U, width));
    const auto ws = workspace(stream, std::size_t{slots} * code_words, std::size_t{slots} * scale_count,
                              std::size_t{slots} * outputs);
    RowPointers input{};
    for (unsigned s = 0; s < slots; ++s) input.row[s] = slot_base + s * slot_stride;
    if (const auto e = stage_rows(input, false, slots, width, ws.codes, ws.scales, stream); e != hipSuccess) return e;
    // code_stride counts ActivationWords (two 32-bit words each).
    if (const auto e = launch_routed(down, routes, slots, ws.codes, code_words / 2U, ws.scales, scale_count, ws.out, outputs, stream);
        e != hipSuccess)
        return e;
    STRIX_HIP_LAUNCH_GGL(Wave32, kb::routed_accumulate<256U>, dim3((outputs + 255U) / 256U), dim3(256U), 0U, stream,
                         static_cast<const float*>(ws.out), route_weights, slots, outputs, accumulation);
    return hipGetLastError();
}

std::shared_ptr<const Residency> Residency::load(std::span<const BindTarget> targets, std::string tag) {
    std::vector<const void*> originals;
    originals.reserve(targets.size());
    for (const auto& target : targets) {
        if (!target.original || target.experts.empty())
            throw std::invalid_argument("rot-lut binding: a target needs its tensor address and its pack matrices");
        originals.push_back(target.original);
    }
    auto owner = upload(targets, std::move(tag));
    owner->bind(originals);
    return owner;
}

std::shared_ptr<Residency> Residency::upload(std::span<const BindTarget> targets, std::string tag) {
    auto owner = std::make_shared<Residency>();
    owner->tag_ = std::move(tag);
    for (const auto& target : targets) owner->append(target);
    return owner;
}

std::shared_ptr<Residency> Residency::upload(std::size_t count, const std::function<BindTarget(std::size_t)>& target,
                                             const std::function<void(std::size_t)>& done, std::string tag) {
    if (!target) throw std::invalid_argument("rot-lut binding: an upload needs its targets");
    auto owner = std::make_shared<Residency>();
    owner->tag_ = std::move(tag);
    for (std::size_t i = 0; i < count; ++i) {
        {
            const BindTarget next = target(i);
            owner->append(next);  // hipMemcpy from host memory returns when the bytes are on the device
        }
        if (done) done(i);
    }
    return owner;
}

void Residency::append(const BindTarget& target) {
    if (target.experts.empty()) throw std::invalid_argument("rot-lut binding: a target needs its pack matrices");
    const auto& first = target.experts.front();
    const auto experts = static_cast<std::uint32_t>(target.experts.size());
    if ((first.bits != 4U && first.bits != 6U) || first.rows == 0U || !fmt::admits(first.columns) ||
        first.rows > 0xffffffffU / experts)
        throw std::invalid_argument("rot-lut binding: " + first.tensor + " is outside the launch contract");
    const std::size_t scale_bytes = std::size_t{first.rows} * 4U, tile_bytes = std::size_t{first.rows} * first.row_bytes();
    for (const auto& m : target.experts)
        if (m.bits != first.bits || m.rows != first.rows || m.columns != first.columns ||
            m.row_scales.size() != scale_bytes || m.tiles.size() != tile_bytes)
            throw std::invalid_argument("rot-lut binding: " + m.tensor + " differs from the first expert of its bank");
    // One allocation: the row scales of every expert, then the tiles of every expert (both planes 4-byte aligned),
    // then the level tables.
    const std::size_t tables_at = experts * (scale_bytes + tile_bytes);
    const std::size_t bytes = tables_at + std::size_t{experts} * kTableWords * sizeof(std::uint32_t);
    std::vector<std::uint32_t> tables(std::size_t{experts} * kTableWords);
    void* device = nullptr;
    hip_check(hipMalloc(&device, bytes), "rot-lut binding matrix allocation");
    copies_.push_back({nullptr, device, bytes});  // owned from here on; registered by bind
    bytes_ += bytes;
    auto* base = static_cast<std::uint8_t*>(device);
    for (std::uint32_t e = 0; e < experts; ++e) {
        const auto& m = target.experts[e];
        if (m.bits == 4U) table_words<4U>(m, tables.data() + std::size_t{e} * kTableWords);
        else table_words<6U>(m, tables.data() + std::size_t{e} * kTableWords);
        hip_check(hipMemcpy(base + e * scale_bytes, m.row_scales.data(), scale_bytes, hipMemcpyHostToDevice),
                  "rot-lut binding row-scale upload");
        hip_check(hipMemcpy(base + experts * scale_bytes + e * tile_bytes, m.tiles.data(), tile_bytes, hipMemcpyHostToDevice),
                  "rot-lut binding tile upload");
    }
    hip_check(hipMemcpy(base + tables_at, tables.data(), tables.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice),
              "rot-lut binding table upload");
    auto bound = std::make_shared<BoundMatrix>();
    bound->view.bits = first.bits;
    bound->view.rows = experts * first.rows;
    bound->view.columns = first.columns;
    bound->view.row_scale = reinterpret_cast<const float*>(base);
    bound->view.tiles = base + experts * scale_bytes;
    for (unsigned i = 0; i < kTableWords; ++i) bound->view.table[i] = tables[i];
    bound->experts = experts;
    bound->expert_rows = first.rows;
    bound->tables = reinterpret_cast<const std::uint32_t*>(base + tables_at);
    bound->site = target.site;
    uploaded_.push_back(std::move(bound));
}

void Residency::bind(std::span<const void* const> originals) {
    if (originals.size() != copies_.size() || uploaded_.size() != copies_.size())
        throw std::invalid_argument("rot-lut binding: one tensor address per uploaded matrix");
    for (std::size_t i = 0; i < copies_.size(); ++i)
        if (!originals[i] || copies_[i].original || !uploaded_[i])
            throw std::invalid_argument("rot-lut binding: a matrix needs its tensor address and is bound once");
    auto& r = registry();
    for (std::size_t i = 0; i < copies_.size(); ++i) {
        {
            const std::lock_guard lock(r.mutex);
            if (!r.matrices.emplace(originals[i], uploaded_[i]).second)
                throw std::invalid_argument("rot-lut binding: matrix " + std::to_string(i) +
                                            " replaces a tensor that is already bound");
            r.changed();
        }
        uploaded_[i].reset();
        copies_[i].original = originals[i];
        if (detail::bound_matrices.fetch_add(1U, std::memory_order_relaxed) == 0U) q6p::set_single_row_binding(&single_row_bound);
    }
}

std::string Residency::launch_counts_json() {
    return "\"head\":" + std::to_string(head_launches.load(std::memory_order_relaxed)) + ",\"routed\":" +
           std::to_string(routed_launches.load(std::memory_order_relaxed)) + ",\"rows\":" +
           std::to_string(rows_launches.load(std::memory_order_relaxed)) + ",\"prompt\":" +
           std::to_string(prompt_launches.load(std::memory_order_relaxed));
}

Residency::~Residency() {
    if (copies_.empty()) return;
    std::fprintf(stderr, "rot-lut pack %s dispatch: head=%llu routed=%llu rows=%llu prompt=%llu\n", tag_.c_str(),
                 static_cast<unsigned long long>(head_launches.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(routed_launches.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(rows_launches.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(prompt_launches.load(std::memory_order_relaxed)));
    {
        auto& r = registry();
        const std::lock_guard lock(r.mutex);
        for (const auto& c : copies_) {
            if (!c.original) continue;
            if (r.matrices.erase(c.original) != 0U) {
                r.changed();
                if (detail::bound_matrices.fetch_sub(1U, std::memory_order_relaxed) == 1U)
                    q6p::set_single_row_binding(nullptr);
            }
        }
    }
    // Queued kernels may still read the copies and the workspaces.
    (void)hipDeviceSynchronize();
    for (const auto& c : copies_) (void)hipFree(c.device);
    if (bound_count() == 0U) {
        auto& w = workspaces();
        const std::lock_guard lock(w.mutex);
        for (auto& [stream, arena] : w.current) (void)hipFree(arena.base);
        for (void* block : w.retired) (void)hipFree(block);
        w.current.clear();
        w.retired.clear();
    }
}

}  // namespace strix::hip_rot_lut
