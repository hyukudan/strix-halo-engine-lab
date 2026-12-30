#include "device.hpp"
#include "a8_linear.hpp"
#include "low_bit_hip.hpp"
#include "gemma4/kernels/a8_ops.hpp"
#include "validation.hpp"
#include "gemma4/kernels/rows_linear.hpp"
#include "gemma4/kernels/capture_guard.hpp"
#include "gemma4/exl3/device.hpp"
#include "pair.hpp"
#include "strix/prefill_row_liveness.hpp"
#include "strix/device/runtime.hpp"
#include "strix/device/transfer_arena.hpp"
#include <optional>
#include "strix/env_flags.hpp"
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <string_view>
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cstring>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include "strix/levers.hpp"

namespace strix::gemma4::gpu {
struct FlashPrefillPack {
    struct Layer {
        Buffer buffer;              // FP16 K [capacity][width] then V^T [width][capacity] (prefill::attention_flash)
        attn::DerivedPrefix prefix; // only committed rows are reusable by later transactions
        std::uint32_t capacity = 0; // the stream's admitted context rounded up to 16
    };
    std::vector<Layer> layer; // by producer layer (global producers only are used)
};
} // namespace strix::gemma4::gpu
namespace strix::gemma4::prefill {
namespace {
// STRIX_G4_PREFILL_QUEUE_IO (default on, read per pass): every per-pass upload, clear and download of the
// many-row prefill runs on its own non-blocking queue (uploads staged in pinned memory), and scratch that grows
// with the context grows by doubling, so a pass issues no null-stream work, synchronous copy or frequent
// reallocation beside another thread's decode pass. Off: the previous synchronous buffer calls.
bool queue_io_enabled() {
    const auto* p = ::strix::levers::raw("STRIX_G4_PREFILL_QUEUE_IO");
    return !p || std::string_view(p) != "0";
}
bool pack_reuse_enabled() {
    static const bool enabled = [] { const auto* p = ::strix::levers::raw("STRIX_G4_PREFILL_PACK_REUSE"); return !p || std::string_view(p) != "0"; }();
    return enabled;
}
bool qkv_share_enabled() {
    static const bool enabled = [] { const auto* p = ::strix::levers::raw("STRIX_G4_PREFILL_QKV_SHARE"); return !p || std::string_view(p) != "0"; }();
    return enabled;
}
using gpu::Buffer;
void checked(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
void launched() { checked(hipGetLastError()); }
// FUSE_EPILOGUE: the producer flags its own stored values (gpu::check_finite's
// rule); a null failure keeps the unfused kernel followed by check_finite.
__device__ inline void flag(float x, unsigned* failure) {
    if (failure && (bit_cast<std::uint32_t>(x) & 0x7f800000U) == 0x7f800000U) atomicOr(failure, 1U);
}
__global__ void gather(LinearView table, const unsigned* tokens, unsigned rows, float scale, float* out, unsigned* failure) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < std::size_t(rows) * table.inputs) {
        const float value = embedding_value(gpu::coefficient(table, tokens[i / table.inputs], unsigned(i % table.inputs)), scale);
        out[i] = value;
        flag(value, failure);
    }
}
__global__ void scale_ple(float* x, unsigned count) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] = x[i] * model_ple_scale;
}
__global__ void combine_ple(float* x, LinearView table, const unsigned* tokens, unsigned count, unsigned* failure) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float v = embedding_value(gpu::coefficient(table, tokens[i / table.inputs], unsigned(i % table.inputs)), ple_embedding_scale);
        const float value = (x[i] + v) * ple_combine_scale;
        x[i] = value;
        flag(value, failure);
    }
}
__global__ void rotate(float* x, const std::uint64_t* positions, const float* table, unsigned rows, unsigned heads_count,
                        unsigned dim, bool global, unsigned* failure) {
    const unsigned active = min(dim / 2U, global ? 64U : 128U);
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(rows) * heads_count * active) return;
    const auto rh = i / active, pair = i % active;
    const auto index = rh * dim + pair, t = std::size_t(positions[rh / heads_count]) * (global ? 512U : 256U) + pair * 2;
    const float a = x[index], b = x[index + dim / 2], cs = table[t], sn = table[t + 1];
    const float first = a * cs - b * sn, second = b * cs + a * sn;
    x[index] = first;
    x[index + dim / 2] = second;
    flag(first, failure); flag(second, failure);
}
__global__ void ple_product(float* g, const float* ple, unsigned count, unsigned width, unsigned layers_count, unsigned layer,
                            unsigned* failure) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float value = gelu_tanh(g[i]) * ple[(i / width * layers_count + layer) * width + i % width];
        g[i] = value;
        flag(value, failure);
    }
}
} // namespace
struct DevicePrefill::Impl {
    HostWeights w;
    std::vector<Buffer> storage;
    std::map<const std::uint8_t*, LinearView> uploaded;
    std::map<const std::uint8_t*, std::unique_ptr<PreparedLinear>> prepared;
    std::map<const std::uint8_t*, std::unique_ptr<A8Prepared>> a8_prepared;
    Buffer a8_scratch;
    LowBitWeights low_bit_weights;
    LowBitWeights::Scratch low_bit_scratch, side_low_bit_scratch;
    LowBit low_bit = LowBit::off;
    bool packed_ple = false;
    bool low_bit_engaged = false;
    Buffer sliding, global, residual, x, q, k, v, att, out, gate, up, ple, logits, taps;
    Buffer tokens, positions, reads, writes, scores, maxima, partials, failure, halves, maximum, attention_halves, global_halves, pair_halves, last_row;
    Buffer canonical_scores, canonical_denominators, canonical_packed, exl3_scratch, flash_workspace;
    gpu::ResidentTables tables;
    unsigned stride = 0;
    bool keep_last_row = true; // a pass without logits keeps its last row for last_logits()
    bool last_row_dropped = true; // LAST_KV: the last pass ended at the caches, no final-norm row for last_logits()
    // QUEUE_IO: pinned staging for one pass's uploads (reused once the pass has synchronized).
    void* staging = nullptr;
    std::size_t staging_bytes = 0;
    bool queue_io = false;
    template<class T>
    void put(Buffer& dst, std::span<T> rows) {
        if (rows.size_bytes() > dst.size()) throw std::logic_error("prefill staging bounds");
        if (!queue_io) dst.upload(rows.data(), rows.size_bytes());
        else checked(hipMemcpyAsync(dst.data(), rows.data(), rows.size_bytes(), hipMemcpyHostToDevice, queue));
    }
    void clear(Buffer& dst) {
        if (!queue_io) { dst.zero(); return; }
        if (dst.size()) checked(hipMemsetAsync(dst.data(), 0, dst.size(), queue));
    }
    void get(void* dst, const Buffer& src, std::size_t bytes, std::size_t offset = 0) {
        if (!queue_io) { src.download(dst, bytes, offset); return; }
        if (offset > src.size() || bytes > src.size() - offset) throw std::logic_error("prefill download bounds");
        if (!bytes) return;
        checked(hipMemcpyAsync(dst, src.as<std::uint8_t>() + offset, bytes, hipMemcpyDeviceToHost, queue));
        checked(hipStreamSynchronize(queue));
    }
    // Growth-only resize; with QUEUE_IO it at least doubles so reallocations stay rare.
    void grow(Buffer& buffer, std::size_t bytes) {
        if (bytes <= buffer.size()) return;
        buffer.resize(queue_io ? std::max(bytes, 2 * buffer.size()) : bytes);
    }
    std::vector<Range> ranges;
    // (slot, source): a pre-converted dot reports its producer's input maximum.
    std::vector<std::pair<unsigned, unsigned>> range_aliases;
    std::map<std::string, float> range_maxima;
    Stats stats;
    bool profile = false, fuse_ffn = false;
    hipEvent_t start = nullptr, stop = nullptr, converted = nullptr;
    hipStream_t queue = nullptr;
    // PINNED_TAPS: pinned host rows and the copy queue that fills them.
    hipStream_t copy_queue = nullptr;
    hipEvent_t tapped = nullptr, copied = nullptr;
    std::optional<::strix::device::native::StreamEvent> taps_ready;
    float* pinned_taps = nullptr;
    float* pinned_hidden = nullptr;
    std::size_t pinned_taps_floats = 0, pinned_hidden_floats = 0;
    // SIDE_STREAM: second queue with its own linear scratch; work moves there by
    // swapping queue and scratch, so every helper keeps its single-queue code.
    hipStream_t side_queue = nullptr;
    hipEvent_t forked = nullptr, joined = nullptr, ple_done = nullptr;
    Buffer side_halves, side_exl3, side_a8;
    // Every EXL3 scratch a chunk may need, sized before the side queue copies its size.
    void reserve_exl3(unsigned rows) {
        std::size_t need = 0;
        for (const auto& y : w.layer) {
            for (const auto& m : {y.q, y.k, y.v, y.o, y.gate, y.up, y.down, y.ple_gate, y.ple_projection})
                if (m.data && m.format == WeightFormat::exl3_mul1) need = std::max({need, exl3::device_scratch_bytes, exl3::rows_scratch_bytes(m, rows)});
            if (y.gate.format == WeightFormat::exl3_mul1 && y.up.format == WeightFormat::exl3_mul1 && y.down.format == WeightFormat::exl3_mul1)
                need = std::max(need, exl3::ffn_rows_scratch_bytes(y.gate, y.up, y.down, rows));
        }
        if (exl3_scratch.size() < need) exl3_scratch.resize(need);
    }
    void side_ready() {
        if (!side_queue) {
            checked(hipStreamCreateWithFlags(&side_queue, hipStreamNonBlocking));
            for (auto* e : {&forked, &joined, &ple_done}) checked(hipEventCreateWithFlags(e, hipEventDisableTiming));
        }
        if (side_halves.size() < halves.size()) side_halves.resize(halves.size());
        if (side_exl3.size() < exl3_scratch.size()) side_exl3.resize(exl3_scratch.size());
        if (side_a8.size() < a8_scratch.size()) side_a8.resize(a8_scratch.size());
        low_bit_weights.reserve(side_low_bit_scratch, rows_capacity);
    }
    // body runs on the side queue after the queue's last fork() mark; done marks its end.
    void fork() { checked(hipEventRecord(forked, queue)); }
    template <class F> void on_side(hipEvent_t done, F body) {
        checked(hipStreamWaitEvent(side_queue, forked, 0));
        const auto swap = [&] {
            std::swap(queue, side_queue); std::swap(halves, side_halves);
            std::swap(exl3_scratch, side_exl3); std::swap(a8_scratch, side_a8);
            std::swap(low_bit_scratch, side_low_bit_scratch);
        };
        swap();
        try { body(); } catch (...) { swap(); throw; }
        swap();
        checked(hipEventRecord(done, side_queue));
    }
    bool split_panels = false;  // a hilo policy: conversion scratch holds high and low panels
    unsigned rows_capacity = 0; // rows every row-sized buffer holds (max_chunk_rows on WMMA linears, else chunk_rows)
    void size_rows(unsigned rows) {
        const auto& c = w.config;
        const std::size_t hbytes = rows * std::size_t(c.hidden) * sizeof(float), abytes = rows * std::size_t(c.heads) * 512 * sizeof(float);
        for (auto* p : {&residual, &x, &out}) p->resize(hbytes);
        if (stats.linears == Linears::a8) a8_scratch.resize(a8_scratch_bytes(rows, 10752));
        for (auto* p : {&q, &att}) p->resize(abytes);
        for (auto* p : {&k, &v}) p->resize(rows * std::size_t(c.kv_heads) * 512 * sizeof(float));
        gate.resize(rows * std::size_t(std::max(c.inter, c.ple_dim)) * sizeof(float)); up.resize(gate.size());
        ple.resize(rows * std::size_t(c.layers) * c.ple_dim * sizeof(float));
        tokens.resize(rows * sizeof(unsigned)); positions.resize(rows * sizeof(std::uint64_t));
        if (reads.size() < rows * sizeof(gpu::KvRead)) reads.resize(rows * sizeof(gpu::KvRead));
        if (writes.size() < rows * sizeof(gpu::KvWrite)) writes.resize(rows * sizeof(gpu::KvWrite));
        // hilo linears keep high then low panels in the same scratch.
        const std::size_t panels = split_panels ? 2 : 1;
        halves.resize(panels * rows * std::size_t((std::max({c.hidden, c.inter, c.heads * 512, c.ple_dim}) + 15U) / 16U) * 16 * sizeof(std::uint16_t));
        if (fuse_ffn) pair_halves.resize(panels * rows * std::size_t((c.hidden + 15U) / 16U) * 16 * sizeof(std::uint16_t));
        low_bit_weights.reserve(low_bit_scratch, rows);
        rows_capacity = rows;
    }
    ~Impl() {
        if (side_queue) (void)hipStreamSynchronize(side_queue);
        for (auto* e : {forked, joined, ple_done}) if (e) (void)hipEventDestroy(e);
        if (side_queue) (void)hipStreamDestroy(side_queue);
        if (copy_queue) (void)hipStreamSynchronize(copy_queue);
        if (queue) (void)hipStreamSynchronize(queue);
        if (pinned_taps) (void)hipHostFree(pinned_taps);
        if (pinned_hidden) (void)hipHostFree(pinned_hidden);
        if (staging) (void)hipHostFree(staging);
        if (tapped) (void)hipEventDestroy(tapped);
        if (copied) (void)hipEventDestroy(copied);
        if (copy_queue) (void)hipStreamDestroy(copy_queue);
        if (queue) (void)hipStreamDestroy(queue);
        if (start) (void)hipEventDestroy(start);
        if (stop) (void)hipEventDestroy(stop);
        if (converted) (void)hipEventDestroy(converted);
    }
    template <class F> void timing(double& total, F body) {
        if (!profile) { body(); return; }
        checked(hipEventRecord(start, queue)); body(); checked(hipEventRecord(stop, queue));
        checked(hipEventSynchronize(stop));
        float ms = 0.0F; checked(hipEventElapsedTime(&ms, start, stop)); total += ms;
    }
    LinearView upload(LinearView view, Residency residency) {
        if (!view.data || residency == Residency::device) return view;
        if (const auto it = uploaded.find(view.data); it != uploaded.end()) {
            const auto& d = it->second;
            if (d.inputs != view.inputs || d.outputs != view.outputs || d.format != view.format || d.row_bytes != view.row_bytes)
                throw std::invalid_argument("ambiguous prefill tensor alias");
            return d;
        }
        validate_finite(view);
        storage.emplace_back(weight_storage_bytes(view));
        storage.back().upload(view.data, storage.back().size());
        const auto* original = view.data;
        view.data = storage.back().as<std::uint8_t>();
        uploaded.emplace(original, view);
        return view;
    }
    static float* host_rows(float*& rows, std::size_t& have, std::size_t floats) {
        if (have < floats) {
            if (rows) { checked(hipHostFree(rows)); rows = nullptr; have = 0; }
            void* p = nullptr;
            checked(hipHostMalloc(&p, floats * sizeof(float), hipHostMallocDefault));
            rows = static_cast<float*>(p); have = floats;
        }
        return rows;
    }
    void copy_ready() {
        if (!copy_queue) {
            checked(hipStreamCreateWithFlags(&copy_queue, hipStreamNonBlocking));
            checked(hipEventCreateWithFlags(&tapped, hipEventDisableTiming));
            checked(hipEventCreateWithFlags(&copied, hipEventDisableTiming));
        }
    }
    // Copy queue: taps rows [0, rows) into pinned memory once the queue has written them.
    void drain_taps(unsigned rows, unsigned width) {
        checked(hipEventRecord(tapped, queue)); checked(hipStreamWaitEvent(copy_queue, tapped, 0));
        checked(hipMemcpyAsync(pinned_taps, taps.data(), std::size_t(rows) * width * sizeof(float), hipMemcpyDeviceToHost, copy_queue));
        checked(hipEventRecord(copied, copy_queue));
    }
    void finite(const Buffer& b, std::size_t count) { gpu::check_finite(b.as<float>(), count, failure.as<unsigned>(), queue); }
    // Fused gate/up/product/convert: leaves the down input panels in halves
    // and the three range maxima at the indices separate dots would use.
    LinearPolicy policy;
    std::map<std::string, LinearPrecision> precisions;
    LinearPrecision precision_of(const std::string& op) {
        if (policy.empty()) return LinearPrecision::fp16;
        auto it = precisions.find(op);
        if (it == precisions.end()) it = precisions.emplace(op, policy.lookup(op)).first;
        return it->second;
    }
    bool fused(const std::string& name, LinearView wg, LinearView wu, LinearView down, unsigned rows) {
        if (!fuse_ffn || stats.direct < 3 || down.format == WeightFormat::exl3_mul1) return false;
        for (const auto matrix : {wg, wu, down})
            if (low_bit_weights.uses(matrix, rows)) return false;
        // A corrected down still fuses: the pair kernel emits its low panel.
        const auto pg = precision_of(name + "gate");
        if (pg == LinearPrecision::exact || precision_of(name + "up") != pg ||
            precision_of(name + "down") == LinearPrecision::exact) return false;
        const auto g = prepared.find(wg.data), u = prepared.find(wu.data), d = prepared.find(down.data);
        return g != prepared.end() && u != prepared.end() && d != prepared.end() && gelu_pair_supported(*g->second, *u->second);
    }
    void gelu_pair(const std::string& name, LinearView wg, LinearView wu, unsigned rows) {
        const auto index = unsigned(ranges.size());
        ranges.push_back({name + "gate", 0.0F}); ranges.push_back({name + "up", 0.0F});
        timing(stats.linear_ms, [&] {
            prefill::gelu_pair(*prepared.at(wg.data), *prepared.at(wu.data), x.as<float>(), rows, pair_halves.data(), halves.data(),
                               failure.as<unsigned>(), maximum.as<unsigned>() + index, queue,
                               precision_of(name + "down") != LinearPrecision::fp16, precision_of(name + "gate") != LinearPrecision::fp16,
                               precision_of(name + "gate") == LinearPrecision::hilo_k128);
        });
    }
    // EXL3 FFN on prepared panels (g4-exl3-wmma-pf-v1): down's input panels in halves.
    bool exl3_pair(const std::string& name, LinearView wg, LinearView wu, LinearView wd, unsigned rows) {
        if (!fuse_ffn || wg.format != WeightFormat::exl3_mul1) return false;
        for (const char* op : {"gate", "up", "down"})
            if (precision_of(name + op) != LinearPrecision::fp16) return false;
        const auto g = prepared.find(wg.data), u = prepared.find(wu.data);
        if (g == prepared.end() || u == prepared.end() || !prepared.contains(wd.data) ||
            !exl3_gelu_pair_supported(*g->second, *u->second, wd)) return false;
        const auto index = unsigned(ranges.size());
        ranges.push_back({name + "gate", 0.0F}); ranges.push_back({name + "up", 0.0F});
        record(name + "gate_up", [&] {
            prefill::exl3_gelu_pair(*g->second, *u->second, wd, x.as<float>(), rows, pair_halves.data(), gate.as<float>(),
                                    up.as<float>(), halves.data(), failure.as<unsigned>(), maximum.as<unsigned>() + index, queue);
        }, 4.0 * rows * wg.inputs * wg.outputs, true);
        return true;
    }
    // g4-v1 rows linear, or the EXL3 pack's own identity: many-row core for
    // chunks, its eight-row decode linear otherwise (same bytes either way).
    // g4-a8-v1: up to eight rows take the decode target's a8 kernels, longer chunks the IU8 WMMA form
    // (same bytes; panels prepared on first use).
    // quantized: the queue's scratch already holds this input's codes (the previous a8 dot on this queue
    // read the same rows and width).
    void a8_dot(LinearView matrix, const float* input, unsigned rows, float* output, bool quantized = false) {
        if (rows <= 8) {
            const std::size_t need = std::size_t(rows) * (matrix.inputs + std::size_t(matrix.inputs / a8::group_width) * sizeof(a8::Meta));
            if (a8_scratch.size() < need) throw std::logic_error("g4-a8-v1 scratch not sized");
            const gpu::A8Rows a8_rows{a8_scratch.as<std::int8_t>(), reinterpret_cast<a8::Meta*>(a8_scratch.as<std::int8_t>() + std::size_t(rows) * matrix.inputs),
                                matrix.inputs};
            if (!quantized) gpu::a8_quantize(input, rows, matrix.inputs, a8_rows, queue);
            if (!gpu::a8_linear(matrix, a8_rows, rows, output, {}, queue, failure.as<unsigned>())) throw std::logic_error("g4-a8-v1 decode linear refused");
            return;
        }
        auto it = a8_prepared.find(matrix.data);
        if (it == a8_prepared.end()) it = prepare_a8(matrix);
        if (a8_scratch.size() < a8_scratch_bytes(rows, matrix.inputs)) throw std::logic_error("g4-a8-v1 scratch not sized");
        a8_linear(*it->second, input, rows, output, a8_scratch.data(), failure.as<unsigned>(), queue, !quantized);
    }
    // FFN down under g4-a8-v1: the GELU product and its quantization in one launch, then the a8 linear.
    void a8_down(const std::string& name, LinearView down, unsigned rows) {
        ranges.push_back({name, 0.0F});
        const auto before = stats.linear_ms;
        auto it = a8_prepared.find(down.data);
        if (it == a8_prepared.end()) it = prepare_a8(down);
        timing(stats.linear_ms, [&] {
            a8_product_linear(*it->second, gate.as<float>(), up.as<float>(), rows, out.as<float>(), a8_scratch.data(), failure.as<unsigned>(), queue);
        });
        if (profile) {
            auto& p = stats.kernels[name]; ++p.calls; p.ms += stats.linear_ms - before; p.matrix_ms += stats.linear_ms - before;
            p.flops += 2.0 * rows * down.inputs * down.outputs;
        }
    }
    // The second of two consecutive a8 dots over the same input reuses its codes.
    bool a8_same(LinearView first, LinearView second, unsigned rows) const {
        return stats.linears == Linears::a8 && a8::quantized(first.format) && a8::quantized(second.format) &&
            first.inputs == second.inputs && !low_bit_weights.uses(first, rows) && !low_bit_weights.uses(second, rows);
    }
    std::map<const std::uint8_t*, std::unique_ptr<A8Prepared>>::iterator prepare_a8(LinearView matrix) {
        auto p = std::make_unique<A8Prepared>(matrix, queue);
        stats.prepared_bytes += p->panels().size() + p->scales().size();
        return a8_prepared.emplace(matrix.data, std::move(p)).first;
    }
    void exact_linear(LinearView matrix, const float* input, unsigned rows, float* output) {
        if (matrix.format != WeightFormat::exl3_mul1) {
            gpu::linear_rows(matrix, input, rows, output, queue, failure.as<unsigned>());
            return;
        }
        const auto bytes = std::max(exl3::device_scratch_bytes, exl3::rows_scratch_bytes(matrix, rows));
        if (exl3_scratch.size() < bytes) exl3_scratch.resize(bytes);
        if (exl3::device_linear_rows(matrix, input, rows, output, exl3_scratch.data(), exl3_scratch.size(), failure.as<unsigned>(), queue))
            return;
        for (unsigned r = 0; r < rows; r += 8)
            exl3::device_linear(matrix, input + std::size_t(r) * matrix.inputs, std::min(8U, rows - r),
                                output + std::size_t(r) * matrix.outputs, exl3_scratch.data(), failure.as<unsigned>(), true, queue);
    }
    // EXL3 many-row FFN (gate, up, fused middle stage, down) into out; false,
    // enqueueing nothing, when the pack, identity or switches select the separate linears.
    bool exl3_ffn(const std::string& name, LinearView wg, LinearView wu, LinearView wd, unsigned rows) {
        if (wg.format != WeightFormat::exl3_mul1 || wu.format != WeightFormat::exl3_mul1 || wd.format != WeightFormat::exl3_mul1)
            return false;
        const auto bytes = exl3::ffn_rows_scratch_bytes(wg, wu, wd, rows);
        if (!bytes) return false;
        if (exl3_scratch.size() < bytes) exl3_scratch.resize(bytes);
        bool done = false;
        record(name + "ffn", [&] {
            done = exl3::device_ffn_rows(wg, wu, wd, x.as<float>(), rows, gate.as<float>(), up.as<float>(), out.as<float>(),
                                         exl3_scratch.data(), exl3_scratch.size(), failure.as<unsigned>(), queue);
        }, 2.0 * rows * (2.0 * wg.inputs * wg.outputs + double(wd.inputs) * wd.outputs), true);
        if (done) { ranges.push_back({name + "gate", 0.0F}); ranges.push_back({name + "up", 0.0F}); ranges.push_back({name + "down", 0.0F}); }
        return done;
    }
    // Profiled stage outside dot(): its own kernel record (linear time when linear).
    template <class F> void record(const std::string& name, F body, double flops = 0.0, bool linear = false) {
        double elapsed = 0.0;
        timing(elapsed, body);
        (linear ? stats.linear_ms : stats.other_ms) += elapsed;
        if (profile) { auto& p = stats.kernels[name]; ++p.calls; p.ms += elapsed; p.matrix_ms += linear ? elapsed : 0.0; p.flops += flops; }
    }
    void prepare(LinearView matrix, bool is_ple = false) {
        if (is_ple && packed_ple && packed_f16_supported(matrix)) {
            ++stats.packed_ple_matrices;
            return;
        }
        if (stats.prepared && matrix.data && !prepared.contains(matrix.data)) {
            auto panels = std::make_unique<PreparedLinear>(matrix, queue);
            const auto bytes = panels->panels().size();
            prepared.emplace(matrix.data, std::move(panels));
            stats.prepared_bytes += bytes;
        }
    }
    void dot(const std::string& name, LinearView matrix, const float* input, float* output, unsigned rows,
             bool preconverted = false, bool pack_ple = false) {
        const auto index = unsigned(ranges.size());
        ranges.push_back({name, 0.0F});
        const auto before = stats.linear_ms;
        if (name != "head" && low_bit_weights.uses(matrix, rows)) {
            if (preconverted) throw std::logic_error("Gemma4 low-bit projection received pre-converted input");
            timing(stats.linear_ms, [&] {
                low_bit_weights.project(matrix, input, output, rows, low_bit_scratch, queue, failure.as<unsigned>());
            });
            if (profile) {
                auto& p = stats.kernels[name];
                ++p.calls; p.ms += stats.linear_ms - before; p.matrix_ms += stats.linear_ms - before;
                p.flops += 2.0 * rows * matrix.inputs * matrix.outputs;
            }
            low_bit_engaged = true;
            return;
        }
        if (stats.linears == Linears::a8 && a8::quantized(matrix.format)) {
            timing(stats.linear_ms, [&] { a8_dot(matrix, input, rows, output, preconverted); });
            if (profile) {
                auto& p = stats.kernels[name]; ++p.calls; p.ms += stats.linear_ms - before; p.matrix_ms += stats.linear_ms - before;
                p.flops += 2.0 * rows * matrix.inputs * matrix.outputs;
                p.bytes += double(rows) * (matrix.inputs + matrix.outputs) * sizeof(float) + double(matrix.inputs) * matrix.outputs;
            }
            return;
        }
        const auto precision = stats.linears != Linears::wmma ? LinearPrecision::exact : precision_of(name);
        if (precision == LinearPrecision::exact) {
            if (preconverted) throw std::logic_error("exact linear cannot read pre-converted panels");
            timing(stats.linear_ms, [&] { exact_linear(matrix, input, rows, output); });
            if (profile) {
                auto& p = stats.kernels[name]; ++p.calls; p.ms += stats.linear_ms - before; p.matrix_ms += stats.linear_ms - before;
                p.flops += 2.0 * rows * matrix.inputs * matrix.outputs;
                p.bytes += double(rows) * (matrix.inputs + matrix.outputs) * sizeof(float) + double(matrix.row_bytes) * matrix.outputs;
            }
            return;
        }
        const bool packed = pack_ple && packed_ple && packed_f16_supported(matrix);
        const bool use_panels = !packed && (rows > 8 || stats.direct >= 3);
        if (name == "head" && use_panels) prepare(matrix);
        timing(stats.linear_ms, [&] {
            const auto it = prepared.find(matrix.data);
            prefill::linear(matrix, input, rows, output, halves.data(), failure.as<unsigned>(), maximum.as<unsigned>() + index, queue,
                            true, use_panels && it != prepared.end() ? it->second.get() : nullptr,
                            converted, preconverted, precision, packed);
        });
        if (profile) {
            auto& p = stats.kernels[name]; ++p.calls; p.ms += stats.linear_ms - before;
            float ms = 0.0F;
            checked(hipEventElapsedTime(&ms, start, converted)); p.conversion_ms += ms;
            checked(hipEventElapsedTime(&ms, converted, stop)); p.matrix_ms += ms;
            p.flops += 2.0 * rows * matrix.inputs * matrix.outputs;
            // Algorithmic minimum traffic, not a hardware bandwidth counter.
            p.bytes += double(rows) * (matrix.inputs + matrix.outputs) * sizeof(float) +
                       (!packed && stats.prepared && (rows > 8 || stats.direct >= 3) ?
                        2.0 * matrix.inputs * matrix.outputs : double(matrix.row_bytes) * matrix.outputs);
        }
    }
    // q, k and v read the same normalized input: k and v may reuse the panels
    // q's conversion left in halves (same FP16 operands, same bytes) when all
    // three run panel GEMMs of one precision on non-EXL3 packs.
    bool share_qkv_panels(const std::string& name, LinearView wq, LinearView wk, LinearView wv, unsigned rows) {
        if (stats.linears != Linears::wmma || stats.direct < 3 || !qkv_share_enabled()) return false;
        const auto mode = precision_of(name + "q");
        if (mode == LinearPrecision::exact || precision_of(name + "k") != mode || precision_of(name + "v") != mode) return false;
        for (const auto& m : {wq, wk, wv})
            if (m.format == WeightFormat::exl3_mul1 || m.inputs != wq.inputs || !prepared.contains(m.data) ||
                low_bit_weights.uses(m, rows)) return false;
        return true;
    }
    void norm(const Buffer& input, LinearView weight, Buffer& output, unsigned vectors, unsigned width) {
        gpu::norm(input.as<float>(), weight, output.as<float>(), vectors, width, queue, failure.as<unsigned>());
    }
    // FUSE_EPILOGUE for this chunk: the flag of a fused producer, else null (separate check).
    bool fuse = false;
    [[nodiscard]] unsigned* fused_flag() const { return fuse ? failure.as<unsigned>() : nullptr; }
    void head(Buffer& b, LinearView norm, unsigned rows, unsigned count, unsigned dim, bool is_global) {
        // The norm flags every value; the fused rotation flags the pairs it rewrites.
        gpu::norm(b.as<float>(), norm, b.as<float>(), rows * count, dim, queue, failure.as<unsigned>());
        const auto total = rows * count * std::min(dim / 2, is_global ? 64U : 128U);
        hipLaunchKernelGGL(rotate, dim3((total + 255U) / 256U), dim3(256), 0, queue, b.as<float>(), positions.as<std::uint64_t>(),
                           is_global ? tables.global : tables.sliding, rows, count, dim, is_global, fused_flag());
        launched();
        if (!fuse) finite(b, std::size_t(rows) * count * dim);
    }
    // residual += norm(branch) [* scalar], finite-checked; with next, x = norm(residual, next)
    // in the same launch when fused. Returns whether x now holds that next norm.
    bool add(const Buffer& branch, LinearView norm, unsigned rows, LinearView scalar = {}, LinearView next = {}) {
        if (fuse && norm.data &&
            gpu::norm_residual_rows(branch.as<float>(), norm, residual.as<float>(), rows, w.config.hidden, scalar,
                                    next.data ? x.as<float>() : nullptr, next, failure.as<unsigned>(), queue))
            return next.data != nullptr;
        this->norm(branch, norm, x, rows, w.config.hidden);
        gpu::residual(residual.as<float>(), x.as<float>(), rows * w.config.hidden, scalar, queue);
        finite(residual, std::size_t(rows) * w.config.hidden);
        return false;
    }
};
DevicePrefill::DevicePrefill(HostWeights weights, RopeTables t, Residency residency, bool profile, AttentionMode attention,
                             Linears linears, LowBit low_bit, bool packed_ple)
    : DevicePrefill(std::move(weights), std::move(t), residency, profile, attention, linears, low_bit, packed_ple, {}) {}

DevicePrefill::DevicePrefill(const gpu::DeviceTarget& target, AttentionMode attention, Linears linears, LowBit low_bit,
                             bool packed_ple)
    : DevicePrefill(target.borrow_device_weights(), {}, Residency::device, false, attention, linears, low_bit,
                    packed_ple, target.borrow_device_tables()) {}

DevicePrefill::DevicePrefill(HostWeights weights, RopeTables t, Residency residency, bool profile, AttentionMode attention,
                             Linears linears, LowBit low_bit, bool packed_ple, gpu::ResidentTables borrowed)
    : impl_(std::make_unique<Impl>()) {
    detail::validate_weights(weights);
    gpu::require_device();
    if (std::fegetround() != FE_TONEAREST) throw std::invalid_argument("prefill requires RNE");
    if (!borrowed.positions) detail::validate_tables(t);
    auto& b = *impl_;
    b.profile = profile;
    b.stats.attention = attention;
    b.stats.attention_packed = attention == AttentionMode::flash || (attention == AttentionMode::wmma && attention_pack_enabled());
    b.stats.canonical_kernel = attention == AttentionMode::canonical && canonical_kernel_enabled();
    b.stats.linears = linears;
    b.low_bit = low_bit;
    b.stats.tiled = linears == Linears::wmma && tiled_enabled();
    b.packed_ple = packed_ple;
    if (packed_ple && (!b.stats.tiled || low_bit != LowBit::off))
        throw std::invalid_argument("packed PLE requires tiled v1 FP16 with low-bit overrides off");
    b.stats.prepared = prepared_enabled() && b.stats.tiled;
    b.stats.direct = b.stats.prepared ? direct_mode() : 0;
    if (profile) { checked(hipEventCreate(&b.start)); checked(hipEventCreate(&b.stop)); checked(hipEventCreate(&b.converted)); }
    b.w = weights;
    b.w.embedding = b.upload(weights.embedding, residency); b.w.ple_table = b.upload(weights.ple_table, residency);
    b.w.head = b.upload(weights.head, residency);
    b.w.ple_model = b.upload(weights.ple_model, residency); b.w.ple_model_norm = b.upload(weights.ple_model_norm, residency);
    b.w.final_norm = b.upload(weights.final_norm, residency);
    for (auto& y : b.w.layer)
        for (auto* view : {&y.input_norm, &y.post_attention_norm, &y.pre_ffn_norm, &y.post_ffn_norm, &y.post_ple_norm,
                          &y.q, &y.k, &y.v, &y.o, &y.q_norm, &y.k_norm, &y.gate, &y.up, &y.down, &y.ple_gate, &y.ple_projection, &y.scalar})
            *view = b.upload(*view, residency);
    if (borrowed.positions) {
        b.tables = borrowed;
    } else {
        b.sliding.resize(t.sliding.size_bytes()); b.sliding.upload(t.sliding.data(), b.sliding.size());
        b.global.resize(t.global.size_bytes()); b.global.upload(t.global.data(), b.global.size());
        b.tables = {b.sliding.as<float>(), b.global.as<float>(), t.positions};
    }
    checked(hipStreamCreateWithFlags(&b.queue, hipStreamNonBlocking));
    b.low_bit_weights.prepare(low_bit, b.w, b.queue);
    b.stats.low_bit_matrices = b.low_bit_weights.count();
    b.stats.prepared_bytes += b.low_bit_weights.bytes();
    const auto head = b.w.head.data ? b.w.head : b.w.embedding;
    // The engine reads the head from decode. Preserve startup coefficient
    // validation, but do not retain its extra prefill panels until requested.
    if (borrowed.positions && b.stats.prepared) PreparedLinear::validate(head, b.queue);
    else b.prepare(head);
    b.prepare(b.w.ple_model, true);
    for (const auto& y : b.w.layer) {
        for (auto matrix : {y.q, y.k, y.v, y.o, y.gate, y.up, y.down}) b.prepare(matrix);
        b.prepare(y.ple_gate, true); b.prepare(y.ple_projection, true);
    }
    if (packed_ple && b.stats.packed_ple_matrices == 0U)
        throw std::invalid_argument("packed PLE found no supported Q4_K or Q6_K PLE matrices");
    if (linears == Linears::a8)
        for (const auto& y : b.w.layer)
            for (auto matrix : {y.q, y.k, y.v, y.o, y.gate, y.up, y.down, y.ple_gate, y.ple_projection})
                if (a8_prefill_supported(matrix) && !b.a8_prepared.contains(matrix.data)) b.prepare_a8(matrix);
    const auto& c = b.w.config;
    // Rows of one pass: WMMA linears admit max_chunk_rows (CHUNK1024, chosen by the engine backend), every other route
    // the identity chunk. Attention scratch stays per chunk_rows piece.
    const unsigned capacity = linears == Linears::wmma ? max_chunk_rows : chunk_rows;
    // Every layer's descriptors of a full pass: the per-pass upload never reallocates.
    b.reads.resize(std::size_t(c.layers) * capacity * sizeof(gpu::KvRead));
    b.writes.resize(std::size_t(c.layers) * capacity * sizeof(gpu::KvWrite));
    b.fuse_ffn = linears == Linears::wmma && fused_ffn_enabled();
    b.size_rows(capacity);
    b.failure.resize(sizeof(unsigned)); b.maximum.resize((2 + 11 * c.layers) * sizeof(unsigned));
    b.staging_bytes = b.tokens.size() + b.positions.size() + b.reads.size() + b.writes.size() +
                      b.failure.size() + b.maximum.size() + 5U * ::strix::device::TransferArena::alignment;
    checked(hipHostMalloc(&b.staging, b.staging_bytes, hipHostMallocDefault));
    // Engine-visible selector until the profile row lands: the LinearPolicy
    // spec of the WMMA linears (e.g. 'ple_model=fp16;.*=hilo').
    if (const auto* p = ::strix::levers::raw("STRIX_G4_PREFILL_LINEAR_POLICY"); p && *p && linears == Linears::wmma)
        set_linear_policy(LinearPolicy::parse(p));
}
DevicePrefill::~DevicePrefill() = default;
const std::vector<Range>& DevicePrefill::ranges() const { return impl_->ranges; }
const Stats& DevicePrefill::stats() const { return impl_->stats; }
const HostWeights& DevicePrefill::borrow_device_weights() const { return impl_->w; }
void DevicePrefill::set_profile(bool enabled) {
    auto& b = *impl_;
    if (enabled && !b.start) { checked(hipEventCreate(&b.start)); checked(hipEventCreate(&b.stop)); checked(hipEventCreate(&b.converted)); }
    b.profile = enabled;
}
void DevicePrefill::use_canonical_kernel(bool enabled) {
    impl_->stats.canonical_kernel = impl_->stats.attention == AttentionMode::canonical && enabled;
}
void DevicePrefill::keep_last_row(bool keep) { impl_->keep_last_row = keep; }
ChunkResult DevicePrefill::forward(KvTxn& transaction, std::span<const unsigned> input, bool all_logits, bool logits, HiddenDemand hidden,
                                   spec::TapRequest taps, bool views) {
    const PrefillSegment one{&transaction, input};
    return std::move(pass({&one, 1}, all_logits, logits, hidden, taps, views).front());
}
std::vector<ChunkResult> DevicePrefill::forward_batch(std::span<const PrefillSegment> segments, HiddenDemand hidden, spec::TapRequest taps, bool views) {
    return pass(segments, false, false, hidden, taps, views);
}
std::vector<ChunkResult> DevicePrefill::pass(std::span<const PrefillSegment> segments, bool all_logits, bool logits, HiddenDemand demand,
                                             spec::TapRequest taps, bool views) {
    using Clock = std::chrono::steady_clock;
    const auto entered = Clock::now();
    auto launched_at = entered, synced_at = entered;
    auto& b = *impl_; const auto& w = b.w; const auto& c = w.config;
    // Segment s owns rows [first, first + rows) of the pass; its attention uses its own stride.
    struct Part { gpu::DeviceStream::Impl::Txn* tx; unsigned first, rows, stride; };
    std::vector<Part> parts;
    unsigned n = 0;
    if (segments.empty() || ((all_logits || logits) && segments.size() != 1)) throw std::invalid_argument("prefill pass segments");
    for (const auto& s : segments) {
        auto* tx = dynamic_cast<gpu::DeviceStream::Impl::Txn*>(s.transaction);
        const auto rows = unsigned(s.tokens.size());
        if (!tx || tx->published || tx->failed || tx->evaluated || tx->rows || tx->stream->poisoned || !gpu::same_config(tx->stream->config, c))
            throw std::invalid_argument("invalid prefill transaction");
        if (tx->start < tx->stream->complete_at && !pair_stage.pipe)
            throw std::invalid_argument("incomplete pipeline KV cannot serve a local prefill");
        if (!rows || s.tokens.size() > b.rows_capacity || tx->start > tx->stream->admitted || s.tokens.size() > tx->stream->admitted - tx->start ||
            tx->start > b.tables.positions || s.tokens.size() > b.tables.positions - tx->start)
            throw std::invalid_argument("prefill row or position bounds");
        for (const auto t : s.tokens) if (t >= c.vocab) throw std::invalid_argument("prefill token out of range");
        for (const auto& p : parts) if (p.tx->stream == tx->stream) throw std::invalid_argument("prefill pass repeats a stream");
        parts.push_back({tx, n, rows, unsigned(((tx->start + rows + 63U) / 64U) * 64U)});
        n += rows;
    }
    if (n > b.rows_capacity) throw std::invalid_argument("prefill row or position bounds");
    // Hidden rows exported: every row (all_rows), or each segment's last row alone (last_committed: one per segment).
    // Only a single-segment last_committed pass narrows (the plan keeps the pass's last row, not each segment's).
    const bool hidden = demand != HiddenDemand::none, hidden_every = demand == HiddenDemand::all_rows,
               hidden_last = demand == HiddenDemand::last_committed;
    const auto hidden_floats = std::size_t(hidden_every ? n : unsigned(parts.size())) * c.hidden;
    // Announced before any device work: no graph capture starts on another thread until this pass returns.
    const gpu::PrefillInFlight in_flight;
    // KV_QUEUE: the commit publishes this pass's rows on the queue that wrote them.
    for (const auto& p : parts) if (p.tx->stream->writer_queue) p.tx->stream->queue = b.queue;
    b.low_bit_engaged = false;
    ChunkResult result; result.rows = n; result.vocab = c.vocab; result.tap_width = 5 * c.hidden;
    if (n > chunk_rows) result.levers |= lever_chunk_1024;
    // PAIR (prefill/pair.hpp): stage A runs layers [0, cut) and ships the seam; stage B receives it and runs
    // [cut, layers). Off (no pipe): every layer, no seam work.
    // WINDOW_RING (STRIX_G4_PF_WINDOW_RING, opt-in): runs a single resident layer [single_layer, single_layer + 1)
    // with LAST_KV disabled; non-final layers skip final norm/head.
    auto& ps = pair_stage;
    auto& wr = window_ring_seam;
    const bool ring_layer = wr.active;
    const bool stage_a = ps.pipe && ps.rank == 0, stage_b = ps.pipe && ps.rank == 1;
    if (ring_layer && (stage_a || stage_b || parts.size() != 1 || wr.single_layer >= c.layers))
        throw std::invalid_argument("window_ring single-layer pass requires one stream, no pair_stage, single_layer < layers");
    if ((stage_a || stage_b) && (parts.size() != 1 || all_logits || (stage_a && logits) || ps.cut == 0 || ps.cut >= c.layers))
        throw std::invalid_argument("pair prefill runs one stream per pass, stage A without logits, 0 < cut < layers");
    if (!stage_a && !stage_b)
        for (const auto& p : parts)
            if (p.tx->start < p.tx->stream->complete_at) throw std::invalid_argument("incomplete pipeline KV");
    const unsigned first_layer = ring_layer ? wr.single_layer : (stage_b ? ps.cut : 0);
    const unsigned end_layer = ring_layer ? (wr.single_layer + 1U) : (stage_a ? ps.cut : c.layers);
    const bool skip_finalize = stage_a || (ring_layer && end_layer < c.layers);
    static const bool pair_breakdown = [] { const auto* v = ::strix::levers::raw("STRIX_G4_PAIR_BREAKDOWN"); return v && std::string_view(v) == "1"; }();
    if ((stage_a || stage_b) && pair_breakdown && !impl_->profile) set_profile(true);
    const double waited_before = ps.wait_ms;
    // A resident consumer can use the target allocation only after the finite
    // check. PINNED_TAPS=0 or DEVICE_FINITE=0 retains the host handoff.
    const bool pinned = views && lever_enabled(lever_pinned_taps);
    const bool device_finite = lever_enabled(lever_device_finite);
    const bool resident = !stage_a && pinned && device_finite && taps == spec::TapRequest::resident;
    const bool want_taps = stage_a ? ps.taps : taps != spec::TapRequest::none || (!pinned && (!stage_b || ps.taps));
    const bool copy_taps = pinned && want_taps && !stage_a && !resident;
    unsigned last_tap = 0;
    for (const auto t : tap_layers) last_tap = std::max(last_tap, unsigned(t));
    bool taps_issued = false, taps_checked = false;
    // LAST_KV (shared row-liveness rule, strix/prefill_row_liveness.hpp): every row runs up to the last layer that owns
    // K/V (or the deepest consumed tap); above it only the pass's last row runs, and only when it is read (logits now,
    // or kept for last_logits()). The last owner itself writes its K/V for every row and runs the rest of the layer for
    // the read row alone. Kept rows run the same kernels on the same inputs: the many-row linears and canonical
    // attention give a row the same bytes whatever rows share the call (README); the packed / flash attention routes
    // and the WMMA / a8 linears are not declared row-invariant, so with them a read last row keeps the full stack. Off: STRIX_G4_PREFILL_LAST_KV=0.
    // DRAFT_TAIL: a last row read only as the drafter's hidden (last_committed, no logits, not kept) is a tolerant
    // reader: the one-row tail runs on any linears and the canonical / flash attention (the flash tail is given the
    // row's own position below). Ids and K/V are unchanged; only the drafter's input row is computed in a one-row call.
    // Off: STRIX_G4_PREFILL_DRAFT_TAIL=0 (a drafter-read row keeps the full stack, as before).
    // PAIR: stage A ships every row through the seam (pair.hpp): not narrowed. Stage B applies the same plan as one
    // node over its layers [cut, layers): the rows and kernels each layer runs are those of the single-node pass.
    namespace lv = strix::prefill_liveness;
    static const bool draft_tail = strix::env_flag_default_on("STRIX_G4_PREFILL_DRAFT_TAIL");
    const auto liveness = !stage_a && !ring_layer && lever_enabled(lever_last_kv)
        ? lv::plan(c.layers, [&](unsigned l) { return c.layer[l].producer == l; },
                   {.taps = want_taps ? std::span<const std::uint32_t>(tap_layers) : std::span<const std::uint32_t>{},
                    .every_row = all_logits || hidden_every || (hidden_last && parts.size() > 1),
                    .head_row = logits || b.keep_last_row || hidden_last,
                    .tail_row_invariant = b.stats.attention == AttentionMode::canonical && b.stats.linears == Linears::exact &&
                                           b.low_bit == LowBit::off,
                    .head_row_tolerant = draft_tail && hidden_last && !logits && !b.keep_last_row &&
                                         b.stats.attention != AttentionMode::wmma})
        : lv::Plan{c.layers, c.layers, false, false};
    if (liveness.narrows()) result.levers |= lever_last_kv;
    // Rows the layers run: n, then 1 (the pass's last row, moved to row 0) once the plan narrows.
    unsigned live = n, read_base = 0;
    Part tail_part{};
    std::span<const Part> live_parts(parts);
    // b.x row holding segment s's last row after the final norm: row live - 1 for one segment (row 0 once narrowed),
    // the segment's own last row otherwise (a multi-segment pass keeps every row).
    const auto hidden_row = [&](std::size_t s) {
        return parts.size() == 1 ? std::size_t(live - 1) : std::size_t(parts[s].first) + parts[s].rows - 1;
    };
    try {
        b.queue_io = queue_io_enabled();
        for (const auto& p : parts) {
            auto* tx = p.tx;
            tx->rows = p.rows;
            for (unsigned l = 0; l < c.layers; ++l) {
                const auto bytes = std::size_t(p.rows) * tx->stream->cache[l].width * sizeof(float);
                if (bytes > tx->overlay[l].k.size()) { tx->overlay[l].k.resize(bytes); tx->overlay[l].v.resize(bytes); }
            }
        }
        b.ranges.clear(); b.range_aliases.clear(); b.clear(b.maximum); b.clear(b.failure);
        if (want_taps) {
            b.grow(b.taps, std::size_t(b.rows_capacity) * result.tap_width * sizeof(float));
            // An absent layer or a column computed after the seam must not
            // expose stale data. Full overwrites need no clear.
            if (last_tap >= end_layer)
                checked(hipMemsetAsync(b.taps.data(), 0, std::size_t(n) * result.tap_width * sizeof(float), b.queue));
        }
        if (resident && !b.taps_ready) b.taps_ready.emplace();
        if (copy_taps) {
            b.copy_ready();
            Impl::host_rows(b.pinned_taps, b.pinned_taps_floats, std::size_t(b.rows_capacity) * result.tap_width);
        }
        if (pinned && hidden) Impl::host_rows(b.pinned_hidden, b.pinned_hidden_floats, std::size_t(b.rows_capacity) * c.hidden);
        // Construct the pass's immutable host inputs in the reusable pinned
        // allocation. All five ranges retire at this pass's existing fence.
        ::strix::device::TransferArena staging(b.staging, b.staging_bytes);
        auto input = staging.take<unsigned>(n);
        for (std::size_t i = 0; i < parts.size(); ++i)
            std::copy(segments[i].tokens.begin(), segments[i].tokens.end(), input.data() + parts[i].first);
        b.put(b.tokens, input);
        auto positions = staging.take<std::uint64_t>(n);
        for (const auto& p : parts) for (unsigned r = 0; r < p.rows; ++r) positions[p.first + r] = p.tx->start + r;
        b.put(b.positions, positions);
        // Buffer capacity covers the widest segment; each segment's kernels take its own stride.
        unsigned stride = 0;
        for (const auto& p : parts) stride = std::max(stride, p.stride);
        if (stride > b.stride) {
            // Strides are absolute even for sliding attention. Only the
            // canonical fallback consumes scores, maxima and partial sums.
            const auto capacity = b.queue_io ? std::min(max_positions, std::max(stride, 2U * b.stride)) : stride;
            if (b.stats.attention == AttentionMode::canonical) {
                const auto capacity_chunks = capacity / 64;
                b.scores.resize(8ULL * c.heads * capacity * sizeof(float));
                b.maxima.resize(8ULL * c.heads * (capacity_chunks + 1ULL) * sizeof(float));
                b.partials.resize(8ULL * c.heads * capacity_chunks * 513 * sizeof(float));
            } else if (b.stats.attention == AttentionMode::flash) {
                // Global flash packs belong to their KV streams. Sliding
                // flash needs only K and transposed V at the widest sliding layer.
                unsigned width = 0;
                for (const auto& layer : c.layer)
                    if (layer.attention == AttentionKind::sliding)
                        width = std::max(width, c.kv_heads * layer.head_dim);
                if (width) b.attention_halves.resize(flash_packed_bytes(capacity, width));
            } else if (b.stats.attention_packed) {
                b.attention_halves.resize(attention_packed_bytes(capacity, c.kv_heads * 512));
                b.global_halves.resize(attention_packed_bytes(capacity, c.kv_heads * 512));
            }
            b.stride = capacity;
        }
        if (b.stats.canonical_kernel) {
            // Global layers span every key from 0: the widest canonical score span.
            const auto bytes = std::size_t(n) * c.heads * stride * sizeof(float);
            b.grow(b.canonical_scores, bytes);
            if (b.canonical_denominators.size() < chunk_rows * std::size_t(c.heads) * sizeof(float))
                b.canonical_denominators.resize(chunk_rows * std::size_t(c.heads) * sizeof(float));
            const auto packed = canonical_packed_floats(chunk_rows, c.heads, 512, stride) * sizeof(float);
            if (canonical_pack_enabled()) b.grow(b.canonical_packed, packed);
        }
        b.fuse = lever_enabled(lever_fuse_epilogue);
        if (b.fuse) result.levers |= lever_fuse_epilogue;
        // ROWS_TILE_V2 engages where the g4-v1 many-row linears run.
        if (b.stats.linears == Linears::exact && gpu::rows_linear_enabled() && lever_enabled(lever_rows_tile_v2))
            result.levers |= lever_rows_tile_v2;
        if (b.stats.linears == Linears::exact && gpu::rows_linear_enabled() && lever_enabled(lever_decode24)) {
            result.levers |= lever_decode24;
            if (lever_enabled(lever_shared_q6)) result.levers |= lever_shared_q6;
        }
        const bool prepare = !ring_layer || wr.prepare_inputs;
        if (prepare) {
            hipLaunchKernelGGL(gather, dim3((n * c.hidden + 255U) / 256U), dim3(256), 0, b.queue, w.embedding,
                               b.tokens.as<unsigned>(), n, embedding_scale, b.residual.as<float>(), b.fused_flag());
            launched(); launched_at = Clock::now();
            if (!b.fuse) b.finite(b.residual, std::size_t(n) * c.hidden);
        } else {
            launched_at = Clock::now();
        }
        // SIDE_STREAM: independent work of the same bytes on a second queue. The
        // chunk's PLE projection reads the embedded rows until layer 0 first
        // writes the residual; producer layers' K/V run beside q and its head.
        // The PLE projection queues behind layer 0's K/V, so attention does not
        // wait for it.
        // Stage B overwrites the embedded rows with the seam right after its PLE projection: one queue.
        const bool side = prepare && !b.profile && !stage_b && !ring_layer && lever_enabled(lever_side_stream);
        if (side) { b.reserve_exl3(n); b.side_ready(); result.levers |= lever_side_stream; }
        const auto pn = n * c.layers * c.ple_dim;
        const auto ple_prepared_rows = [&] {
            b.dot("ple_model", w.ple_model, b.residual.as<float>(), b.ple.as<float>(), n, false, true);
            hipLaunchKernelGGL(scale_ple, dim3((pn + 255U) / 256U), dim3(256), 0, b.queue, b.ple.as<float>(), pn);
            launched();
            gpu::norm(b.ple.as<float>(), w.ple_model_norm, b.ple.as<float>(), n * c.layers, c.ple_dim, b.queue, b.failure.as<unsigned>());
            hipLaunchKernelGGL(combine_ple, dim3((pn + 255U) / 256U), dim3(256), 0, b.queue, b.ple.as<float>(), w.ple_table, b.tokens.as<unsigned>(), pn,
                               b.fused_flag());
            launched();
            if (!b.fuse) b.finite(b.ple, pn);
        };
        bool ple_pending = side, ple_queued = !side;
        if (prepare && !side) ple_prepared_rows();
        // Descriptors are immutable for the chunk: upload every layer's reads
        // and the producers' writes once instead of draining the queue before a
        // synchronous upload in each layer. The canonical kernel also reads the
        // host copy.
        auto all_reads = staging.take<gpu::KvRead>(std::size_t(c.layers) * n);
        {
            auto& reads = all_reads;
            auto writes = staging.take<gpu::KvWrite>(std::size_t(c.layers) * n);
            for (unsigned l = 0; l < c.layers; ++l)
                for (const auto& p : parts)
                    for (unsigned r = 0; r < p.rows; ++r) {
                        reads[std::size_t(l) * n + p.first + r] = p.tx->read(c.layer[l].producer, p.tx->start + r);
                        writes[std::size_t(l) * n + p.first + r] = {p.tx->overlay[l].k.as<float>(), p.tx->overlay[l].v.as<float>(), r};
                    }
            b.put(b.reads, reads);
            b.put(b.writes, writes);
        }
        // Sliding and global layers pack into separate buffers, so a layer that
        // reads its producer's KV (layers >= 24) reuses that producer's pack.
        unsigned packed_producer[2] = {~0U, ~0U};
        bool x_ready = ring_layer ? wr.x_ready : false; // FUSE_EPILOGUE: x already holds this layer's input norm
        // The seam's pieces in order: residual, x, taps (only when stage B's requests read them: a drafter is
        // attached; otherwise stage B's tap rows are never consumed), then K and V of each producer layer below the
        // cut from pair_kv_first_row on (prefill/pair.hpp).
        const bool seam_taps = ps.taps;
        if (stage_b && taps != spec::TapRequest::none && !seam_taps) throw std::logic_error("pair prefill: stage B reads taps the seam does not carry");
        const auto seam_bytes = [&] { return pair_seam_bytes(c, ps.cut, n, parts.front().tx->start, ps.pipeline_rows, seam_taps); };
        const auto seam = [&](strix::pair::PipeFrame& frame, bool save) {
            std::size_t offset = 0;
            const auto piece = [&](void* device, std::size_t bytes, bool wanted = true) {
                if (wanted) frame.staging->copy(save, offset, device, bytes);
                offset += bytes;
            };
            const auto rows_bytes = std::size_t(n) * c.hidden * sizeof(float);
            piece(b.residual.data(), rows_bytes); piece(b.x.data(), rows_bytes);
            if (seam_taps) piece(b.taps.data(), 5 * rows_bytes, save || want_taps);
            auto* tx = parts.front().tx;
            for (unsigned l = 0; l < ps.cut; ++l) if (c.layer[l].producer == l) {
                const auto row_bytes = std::size_t(tx->stream->cache[l].width) * sizeof(float);
                const auto first = pair_kv_first_row(c, ps.cut, l, tx->start, n, ps.pipeline_rows);
                if (!save) tx->coverage.omit(l, first, ps.pipeline_rows);
                const auto at = [&](auto& buffer) { return static_cast<void*>(static_cast<char*>(static_cast<void*>(buffer.data())) + first * row_bytes); };
                piece(at(tx->overlay[l].k), (n - first) * row_bytes); piece(at(tx->overlay[l].v), (n - first) * row_bytes);
            }
            return offset;
        };
        const auto chunk_hash = [&] {
            std::uint64_t hash = 14695981039346656037ULL;
            for (const auto t : input) { hash ^= t; hash *= 1099511628211ULL; }
            return hash;
        };
        if (stage_b) {
            ps.queue = b.queue;
            const auto waited = Clock::now();
            auto& frame = ps.pipe->acquire(ps.sequence);
            ps.wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - waited).count();
            const auto& h = frame.header;
            if (h[PairWord::frontier] != ps.pipeline_rows || h[PairWord::start] != parts.front().tx->start || h[PairWord::rows] != n || h[PairWord::tokens] != chunk_hash() ||
                h[PairWord::bytes] != seam_bytes())
                throw std::runtime_error("pair prefill seam chunk does not match this stage's chunk (position, rows, tokens)");
            (void)seam(frame, false);
            x_ready = h[PairWord::x_ready] != 0;
        }
        // LAST_KV: the pass's last row (row n - 1 of the last segment) moves to row 0 of the buffers the remaining work
        // reads (residual, the layer input x, q when already projected, its PLE rows, its position); its K/V reads stay at n - 1.
        const auto narrow = [&](std::size_t q_width) {
            // The PLE rows are moved: their stage must have finished on this queue.
            if (ple_pending) { checked(hipStreamWaitEvent(b.queue, b.ple_done, 0)); ple_pending = false; }
            if (n > 1) {
                const auto row = std::size_t(n - 1);
                const auto move = [&](auto& buffer, std::size_t width) {
                    checked(hipMemcpyAsync(buffer.template as<float>(), buffer.template as<float>() + row * width, width * sizeof(float),
                                           hipMemcpyDeviceToDevice, b.queue));
                };
                move(b.residual, c.hidden); move(b.x, c.hidden); move(b.ple, std::size_t(c.layers) * c.ple_dim);
                if (q_width) move(b.q, q_width);
                // The q rotation of the remaining layers reads the row's position.
                checked(hipMemcpyAsync(b.positions.as<std::uint64_t>(), b.positions.as<std::uint64_t>() + row, sizeof(std::uint64_t),
                                       hipMemcpyDeviceToDevice, b.queue));
            }
            live = 1; read_base = n - 1;
            tail_part = {parts.back().tx, 0, 1, parts.back().stride};
            live_parts = {&tail_part, 1};
        };
        for (unsigned l = first_layer; l < end_layer; ++l) {
            if (liveness.cut() && l == liveness.full_layers && live == n) {
                if (!liveness.tail) break; // nothing reads a row past the caches below
                narrow(0);
            }
            const auto& y = w.layer[l]; const auto& a = c.layer[l]; const auto d = a.head_dim;
            auto* layer_reads = b.reads.as<gpu::KvRead>() + std::size_t(l) * n;
            const bool global = a.attention == AttentionKind::global;
            const auto name = "layer." + std::to_string(l) + ".";
            if (!x_ready) b.norm(b.residual, y.input_norm, b.x, live, c.hidden);
            x_ready = false;
            // Without the side queue, k and v read q's converted panels.
            const bool share = !side && a.producer == l && b.share_qkv_panels(name, y.q, y.k, y.v, live);
            const auto q_slot = unsigned(b.ranges.size());
            const auto kv = [&] {
                if (share) { b.range_aliases.push_back({q_slot + 1, q_slot}); b.range_aliases.push_back({q_slot + 2, q_slot}); }
                b.dot(name + "k", y.k, b.x.as<float>(), b.k.as<float>(), live, share); b.dot(name + "v", y.v, b.x.as<float>(), b.v.as<float>(), live, share || b.a8_same(y.k, y.v, live));
                b.head(b.k, y.k_norm, live, c.kv_heads, d, global);
                gpu::norm(b.v.as<float>(), {}, b.v.as<float>(), live * c.kv_heads, d, b.queue, b.failure.as<unsigned>());
                gpu::store_overlay(b.k.as<float>(), b.v.as<float>(), b.writes.as<gpu::KvWrite>() + std::size_t(l) * n, live, c.kv_heads * d, b.queue);
            };
            // The side queue forks after the input norm; ranges keep the order q, k, v.
            if (side && a.producer == l) b.fork();
            b.dot(name + "q", y.q, b.x.as<float>(), b.q.as<float>(), live); b.head(b.q, y.q_norm, live, c.heads, d, global);
            if (a.producer == l) {
                if (side) {
                    b.on_side(b.joined, kv); checked(hipStreamWaitEvent(b.queue, b.joined, 0));
                    if (!ple_queued) { b.on_side(b.ple_done, ple_prepared_rows); ple_queued = true; }
                }
                else kv();
            }
            // LAST_KV at the last owner: its K/V rows are written for every row; the rest of the layer is read only
            // through the last row (or not at all).
            if (liveness.cache_only_last && l + 1 == liveness.full_layers && live == n) {
                if (!liveness.tail) break;
                narrow(std::size_t(c.heads) * d);
            }
            b.timing(b.stats.attention_ms, [&] {
            // One attention call per segment piece: a piece never spans a multiple of chunk_rows, so a longer pass
            // (CHUNK1024) gives every call the rows, KV reads, end position and stride of the chunk_rows pass (as
            // forward() alone, same bytes). The narrowed tail row keeps its segment's call.
            const bool narrowed = live_parts.data() == &tail_part;
            std::size_t calls = 0;
            for (const auto& seg : live_parts) calls += narrowed ? 1U : attention_piece_count(seg.tx->start, seg.rows);
            const bool many = parts.size() > 1 || calls > live_parts.size();
            const auto attend = [&](const Part& p, std::uint64_t start) {
            const auto rows = p.rows;
            auto* q = b.q.as<float>() + std::size_t(p.first) * c.heads * d;
            auto* att = b.att.as<float>() + std::size_t(p.first) * c.heads * d;
            const auto* reads = layer_reads + read_base + p.first;
            if (b.stats.attention == AttentionMode::flash && global) {
                // The first reader converts any gap from authoritative KV plus the
                // overlay. On a pipeline cut this can be an alias of a remote producer.
                auto& stream = *p.tx->stream;
                if (!stream.flash_pack) {
                    auto created = std::make_shared<gpu::FlashPrefillPack>();
                    created->layer.resize(c.layers);
                    stream.flash_pack = std::move(created);
                }
                auto& fp = stream.flash_pack->layer[a.producer];
                const auto width = c.kv_heads * d, capacity = (stream.admitted + 15U) / 16U * 16U;
                if (fp.capacity != capacity) {
                    fp.prefix.invalidate();
                    fp.buffer.resize(flash_packed_bytes(capacity, width));
                    fp.capacity = capacity;
                }
                auto& updates = p.tx->flash_updates;
                if (updates.empty()) updates.resize(c.layers);
                const auto from = updates[a.producer].extend(fp.prefix, p.tx->start, start + rows);
                const bool pack = from < start + rows;
                b.grow(b.flash_workspace, flash_workspace_bytes(chunk_rows, c.heads, 512));
                prefill::attention_flash(q, reads, rows, c.heads, d, att, b.failure.as<unsigned>(), b.queue, fp.buffer.data(),
                                         capacity, unsigned(start + rows - from / 16U * 16U), pack, from,
                                         unsigned(start + rows), b.flash_workspace.data(), b.flash_workspace.size());
            } else if (b.stats.attention == AttentionMode::flash) {
                // Sliding layers: the window's keys, repacked per pass into the shared buffer (cheap).
                auto& owner = packed_producer[0];
                const bool pack = owner != a.producer || !pack_reuse_enabled() || many;
                owner = a.producer;
                prefill::attention_flash(q, reads, rows, c.heads, d, att, b.failure.as<unsigned>(), b.queue,
                                         b.attention_halves.data(), p.stride, std::min(p.stride, c.window + rows - 1), pack);
            } else if (b.stats.attention == AttentionMode::wmma) {
                // Packs are reused across layers only within a one-segment pass: segments share the pack buffers.
                auto& owner = packed_producer[global ? 1 : 0];
                const bool pack = !b.stats.attention_packed || owner != a.producer || !pack_reuse_enabled() || many;
                owner = a.producer;
                prefill::attention(q, reads, rows, c.heads, d, att, b.failure.as<unsigned>(), b.queue,
                                    b.stats.attention_packed ? (global ? b.global_halves : b.attention_halves).data() : nullptr,
                                    p.stride, global ? p.stride : std::min(p.stride, c.window + rows - 1), pack);
            } else if (!b.stats.canonical_kernel ||
                       !canonical_attention(q, std::span<const gpu::KvRead>(all_reads).subspan(std::size_t(l) * n + read_base + p.first, rows), c.heads, d, att, b.failure.as<unsigned>(), b.queue,
                                            {b.canonical_scores.as<float>(), b.canonical_scores.size() / sizeof(float),
                                             b.canonical_denominators.as<float>(), b.canonical_packed.as<float>(),
                                             b.canonical_packed.size() / sizeof(float)})) {
            for (unsigned r = 0; r < rows; r += 8) {
                const auto count = std::min(8U, rows - r);
                gpu::attention(q + std::size_t(r) * c.heads * d, reads + r, count, c.heads, d,
                               p.stride, b.scores.as<float>(), b.maxima.as<float>(), b.partials.as<float>(),
                               att + std::size_t(r) * c.heads * d, b.failure.as<unsigned>(), b.queue);
            }
            }
            };
            for (const auto& seg : live_parts) {
                // The narrowed tail is the pass's last row: its own position (the flash route packs and attends up to it;
                // the canonical / row-loop routes read positions from the descriptors and ignore `start`).
                if (narrowed) { attend(seg, seg.tx->start + seg.tx->rows - 1U); continue; }
                for_each_attention_piece(seg.tx->start, seg.rows, [&](const AttentionPiece& piece) {
                    attend(Part{seg.tx, seg.first + piece.offset, piece.rows, unsigned((piece.start + piece.rows + 63U) / 64U * 64U)},
                           piece.start);
                });
            }
            });
            b.dot(name + "o", y.o, b.att.as<float>(), b.out.as<float>(), live);
            if (!ple_queued) { b.fork(); b.on_side(b.ple_done, ple_prepared_rows); ple_queued = true; }
            if (ple_pending) { checked(hipStreamWaitEvent(b.queue, b.ple_done, 0)); ple_pending = false; }
            if (!b.add(b.out, y.post_attention_norm, live, {}, y.pre_ffn_norm)) b.norm(b.residual, y.pre_ffn_norm, b.x, live, c.hidden);
            if (b.stats.linears == Linears::exact && b.exl3_ffn(name, y.gate, y.up, y.down, live)) {
                // EXL3 many-row FFN, down included.
            } else if (b.stats.linears != Linears::wmma) {
                // The decode target's gate_up: gelu_tanh(gate) * up stored per element.
                bool down_done = false;
                if (y.gate.format == WeightFormat::exl3_mul1 || y.up.format == WeightFormat::exl3_mul1 || b.stats.linears == Linears::a8 ||
                    b.low_bit_weights.uses(y.gate, live) || b.low_bit_weights.uses(y.up, live)) {
                    // Split gate and up so each projection can use its own weight format.
                    b.dot(name + "gate", y.gate, b.x.as<float>(), b.gate.as<float>(), live);
                    b.dot(name + "up", y.up, b.x.as<float>(), b.up.as<float>(), live, b.a8_same(y.gate, y.up, live));
                    if (b.stats.linears == Linears::a8 && live > 8 && a8_prefill_supported(y.down) && !b.low_bit_weights.uses(y.down, live)) {
                        b.a8_down(name + "down", y.down, live);
                        down_done = true;
                    } else
                        b.record(name + "gelu_product", [&] { gpu::gelu_product(b.gate.as<float>(), b.up.as<float>(), live * c.inter, b.queue); });
                } else {
                    b.ranges.push_back({name + "gate", 0.0F}); b.ranges.push_back({name + "up", 0.0F});
                    b.record(name + "gate_up", [&] {
                        gpu::gate_up_rows(y.gate, y.up, b.x.as<float>(), live, b.gate.as<float>(), b.queue, b.failure.as<unsigned>(),
                                          gpu::rows_linear_enabled(), -1, b.up.as<float>(), -1, b.fuse);
                    }, 4.0 * live * y.gate.inputs * y.gate.outputs, true);
                }
                if (!down_done) b.dot(name + "down", y.down, b.gate.as<float>(), b.out.as<float>(), live);
            } else if (b.exl3_pair(name, y.gate, y.up, y.down, live)) {
                b.dot(name + "down", y.down, b.gate.as<float>(), b.out.as<float>(), live, true);
            } else if (b.fused(name, y.gate, y.up, y.down, live)) {
                b.gelu_pair(name, y.gate, y.up, live);
                b.dot(name + "down", y.down, b.gate.as<float>(), b.out.as<float>(), live, true);
            } else {
                b.dot(name + "gate", y.gate, b.x.as<float>(), b.gate.as<float>(), live); b.dot(name + "up", y.up, b.x.as<float>(), b.up.as<float>(), live);
                if (b.fuse) gpu::gelu_product_finite(b.gate.as<float>(), b.up.as<float>(), live * c.inter, b.failure.as<unsigned>(), b.queue);
                else { gpu::gelu_product(b.gate.as<float>(), b.up.as<float>(), live * c.inter, b.queue); b.finite(b.gate, std::size_t(live) * c.inter); }
                b.dot(name + "down", y.down, b.gate.as<float>(), b.out.as<float>(), live);
            }
            b.add(b.out, y.post_ffn_norm, live);
            b.dot(name + "ple_gate", y.ple_gate, b.residual.as<float>(), b.gate.as<float>(), live, false, true);
            hipLaunchKernelGGL(ple_product, dim3((live * c.ple_dim + 255U) / 256U), dim3(256), 0, b.queue, b.gate.as<float>(),
                               b.ple.as<float>(), live * c.ple_dim, c.ple_dim, c.layers, l, b.fused_flag());
            launched();
            if (!b.fuse) b.finite(b.gate, std::size_t(live) * c.ple_dim);
            b.dot(name + "ple_projection", y.ple_projection, b.gate.as<float>(), b.out.as<float>(), live, false, true);
            x_ready = b.add(b.out, y.post_ple_norm, live, y.scalar, l + 1 < c.layers ? w.layer[l + 1].input_norm : w.final_norm);
            if (want_taps) for (unsigned t = 0; t < 5; ++t) if (tap_layers[t] == l)
                checked(hipMemcpy2DAsync(b.taps.as<float>() + t * c.hidden, 5ULL * c.hidden * sizeof(float), b.residual.data(),
                                        std::size_t(c.hidden) * sizeof(float), std::size_t(c.hidden) * sizeof(float), live, hipMemcpyDeviceToDevice, b.queue));
            if (want_taps && device_finite && l == last_tap) {
                b.finite(b.taps, std::size_t(live) * result.tap_width);
                taps_checked = true;
                if (resident) b.taps_ready->record(b.queue);
            }
            if (copy_taps && l == last_tap) { b.drain_taps(live, result.tap_width); taps_issued = true; }
        }
        if (want_taps && device_finite && !taps_checked && !stage_a) {
            b.finite(b.taps, std::size_t(n) * result.tap_width);
            taps_checked = true;
            if (resident) b.taps_ready->record(b.queue);
        }
        if (copy_taps && !taps_issued) { b.drain_taps(n, result.tap_width); taps_issued = true; }
        if (stage_a) {
            // This stage never computes the later owners. Its private stream
            // cannot be used as a full-state checkpoint.
            for (unsigned l = ps.cut; l < c.layers; ++l)
                if (c.layer[l].producer == l) parts.front().tx->coverage.omit(l, n, UINT64_MAX);
            // Snapshot the seam on this queue (the next chunk may reuse every buffer after seal), then hand
            // the frame to the pipe's wire thread; this stage's next chunk overlaps stage B's work on this one.
            ps.queue = b.queue;
            const auto sealing = Clock::now();
            auto& frame = ps.pipe->acquire(ps.sequence);
            if (!frame.staging) throw std::logic_error("pair prefill stage A requires device staging");
            frame.header = {};
            auto& h = frame.header;
            h[PairWord::magic] = pair_seam_magic; h[1] = ps.sequence; h[PairWord::start] = parts.front().tx->start;
            h[PairWord::rows] = n; h[PairWord::cut] = ps.cut; h[PairWord::identity] = ps.identity;
            h[PairWord::tokens] = chunk_hash(); h[PairWord::x_ready] = x_ready ? 1U : 0U;
            h[PairWord::frontier] = ps.pipeline_rows; h[PairWord::bytes] = seam_bytes(); h[41] = ps.pipe->count();
            frame.resize(std::size_t(h[PairWord::bytes]));
            if (seam(frame, true) != h[PairWord::bytes]) throw std::logic_error("pair prefill seam layout");
            frame.staging->seal(std::size_t(h[PairWord::bytes]));
            ps.pipe->release(ps.sequence);
            ps.seal_ms += std::chrono::duration<double, std::milli>(Clock::now() - sealing).count();
        }
        if (ring_layer) wr.x_ready = x_ready;
        const bool ended = liveness.ends_at_state();
        b.last_row_dropped = ended || !b.keep_last_row || skip_finalize || logits || all_logits;
        if (!x_ready && !skip_finalize && !ended) b.norm(b.residual, w.final_norm, b.x, live, c.hidden);
        // Last-row-only head uses the same WMMA tile and K order. Qualification
        // can request every row without changing any already computed state.
        const unsigned head_rows = all_logits ? n : 1;
        const bool head = !skip_finalize && (logits || all_logits);
        if (head) {
            b.grow(b.logits, std::size_t(head_rows) * c.vocab * sizeof(float));
            b.dot("head", w.head.data ? w.head : w.embedding, b.x.as<float>() + (all_logits ? 0 : std::size_t(live - 1) * c.hidden), b.logits.as<float>(), head_rows);
            gpu::cap_logits(b.logits.as<float>(), head_rows * c.vocab, b.queue); b.finite(b.logits, std::size_t(head_rows) * c.vocab);
        } else if (!b.last_row_dropped) {
            b.grow(b.last_row, std::size_t(c.hidden) * sizeof(float));
            checked(hipMemcpyAsync(b.last_row.data(), b.x.as<float>() + std::size_t(live - 1) * c.hidden, std::size_t(c.hidden) * sizeof(float),
                                   hipMemcpyDeviceToDevice, b.queue));
        }
        // last_committed: row live - 1 of each segment's end (live = 1 once narrowed: the pass's last row is row 0).
        if (pinned && hidden_every)
            checked(hipMemcpyAsync(b.pinned_hidden, b.x.data(), hidden_floats * sizeof(float), hipMemcpyDeviceToHost, b.queue));
        else if (pinned && hidden_last)
            for (std::size_t s = 0; s < parts.size(); ++s)
                checked(hipMemcpyAsync(b.pinned_hidden + s * c.hidden, b.x.as<float>() + hidden_row(s) * c.hidden,
                                       std::size_t(c.hidden) * sizeof(float), hipMemcpyDeviceToHost, b.queue));
        if (b.ranges.size() > b.maximum.size() / sizeof(unsigned)) throw std::logic_error("prefill range capacity");
        auto report = staging.take<unsigned>(1U + b.ranges.size());
        auto maxima = report.subspan(1);
        if (b.queue_io) {
            checked(hipMemcpyAsync(report.data(), b.failure.data(), sizeof(unsigned), hipMemcpyDeviceToHost, b.queue));
            if (!maxima.empty()) checked(hipMemcpyAsync(maxima.data(), b.maximum.data(), maxima.size_bytes(),
                                                        hipMemcpyDeviceToHost, b.queue));
        }
        gpu::synchronize(b.queue);
        if (taps_issued) checked(hipEventSynchronize(b.copied));
        // Stage B consumed the seam frame (its copies finished above): the slot may take the next chunk.
        if (stage_b) ps.pipe->release(ps.sequence);
        if (stage_a || stage_b) {
            ++ps.sequence;
            ps.chunk_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - entered).count() - (ps.wait_ms - waited_before));
            ps.linear_ms = b.stats.linear_ms; ps.attention_ms = b.stats.attention_ms; ps.other_ms = b.stats.other_ms;
        }
        synced_at = Clock::now();
        if (!b.queue_io) {
            b.get(report.data(), b.failure, sizeof(unsigned));
            b.get(maxima.data(), b.maximum, maxima.size_bytes());
        }
        const auto failure = report.front();
        for (const auto& [slot, source] : b.range_aliases) maxima[slot] = maxima[source];
        std::string overflow;
        for (std::size_t i = 0; i < maxima.size(); ++i) {
            const float observed = bit_cast<float>(maxima[i]);
            auto& high = b.range_maxima[b.ranges[i].tensor];
            high = !std::isfinite(observed) ? observed : std::max(high, observed);
            b.ranges[i].input_maximum = high;
            if (overflow.empty() && (!std::isfinite(observed) || observed >= 65520.0F))
                overflow = "; first overflowing input " + b.ranges[i].tensor + " abs_max=" + std::to_string(observed);
        }
        if (failure) throw std::runtime_error("prefill failed: nonfinite arithmetic, FP16 overflow or missing KV (mask " + std::to_string(failure) + ")" + overflow);
        if (all_logits) {
            result.all_logits.resize(std::size_t(n) * c.vocab);
            b.get(result.all_logits.data(), b.logits, result.all_logits.size() * sizeof(float));
            result.last_logits.assign(result.all_logits.end() - c.vocab, result.all_logits.end());
        } else if (head) {
            result.last_logits.resize(c.vocab);
            b.get(result.last_logits.data(), b.logits, c.vocab * sizeof(float));
        }
        if (resident) {
            result.device_taps = {b.taps.as<float>(), n, result.tap_width, b.taps_ready->get(), b.queue};
        } else if (pinned) {
            if (copy_taps) result.pinned_taps = {b.pinned_taps, std::size_t(n) * result.tap_width};
        } else if (want_taps && !stage_a) {
            result.taps.resize(std::size_t(n) * result.tap_width);
            b.get(result.taps.data(), b.taps, result.taps.size() * sizeof(float));
        }
        if (pinned && (!resident || hidden)) result.levers |= lever_pinned_taps;
        if (taps_checked) result.levers |= lever_device_finite;
        if (hidden && pinned) result.pinned_hidden = {b.pinned_hidden, hidden_floats};
        else if (hidden_every) { result.hidden.resize(hidden_floats); b.get(result.hidden.data(), b.x, result.hidden.size() * sizeof(float)); }
        else if (hidden_last) {
            result.hidden.resize(hidden_floats);
            for (std::size_t s = 0; s < parts.size(); ++s)
                b.get(result.hidden.data() + s * c.hidden, b.x, std::size_t(c.hidden) * sizeof(float), hidden_row(s) * c.hidden * sizeof(float));
        }
        for (const auto& p : parts) p.tx->evaluated = true;
        const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        result.host_ms = ms(launched_at - entered) + ms(Clock::now() - synced_at);
    } catch (...) {
        b.last_row_dropped = true;
        (void)hipStreamSynchronize(b.queue);
        if (b.copy_queue) (void)hipStreamSynchronize(b.copy_queue);
        if (b.side_queue) (void)hipStreamSynchronize(b.side_queue);
        for (const auto& p : parts) p.tx->failed = true;
        throw;
    }
    if (b.low_bit_engaged) result.levers |= b.low_bit == LowBit::q8_a8 ? lever_q8_a8 : lever_iu4a4;
    if (parts.size() == 1) return {std::move(result)};
    // Each segment gets its own rows of the pass (taps, hidden; views stay views). Host time is the pass's.
    std::vector<ChunkResult> out(parts.size());
    for (std::size_t s = 0; s < parts.size(); ++s) {
        const auto& p = parts[s];
        auto& r = out[s];
        r.rows = p.rows; r.vocab = result.vocab; r.tap_width = result.tap_width; r.levers = result.levers; r.host_ms = result.host_ms;
        const auto t0 = std::size_t(p.first) * result.tap_width, tn = std::size_t(p.rows) * result.tap_width;
        const auto h0 = (hidden_last ? s : std::size_t(p.first)) * c.hidden, hn = (hidden_last ? 1U : std::size_t(p.rows)) * c.hidden;
        if (result.device_taps) r.device_taps = result.device_taps.slice(p.first, p.rows);
        if (!result.pinned_taps.empty()) r.pinned_taps = result.pinned_taps.subspan(t0, tn);
        if (!result.taps.empty()) r.taps.assign(result.taps.begin() + std::ptrdiff_t(t0), result.taps.begin() + std::ptrdiff_t(t0 + tn));
        if (!result.pinned_hidden.empty()) r.pinned_hidden = result.pinned_hidden.subspan(h0, hn);
        if (!result.hidden.empty()) r.hidden.assign(result.hidden.begin() + std::ptrdiff_t(h0), result.hidden.begin() + std::ptrdiff_t(h0 + hn));
    }
    return out;
}
namespace {
bool defer_head_enabled() {
    static const bool enabled = [] { const auto* p = ::strix::levers::raw("STRIX_G4_PREFILL_DEFER_HEAD"); return !p || std::string_view(p) != "0"; }();
    return enabled;
}
} // namespace
LinearPolicy LinearPolicy::parse(const std::string& spec) {
    LinearPolicy out;
    std::stringstream in(spec); std::string item;
    while (std::getline(in, item, ';')) {
        if (item.empty()) continue;
        const auto eq = item.rfind('=');
        Rule rule{item.substr(0, eq), LinearPrecision::hilo_k128};
        if (eq != std::string::npos) {
            const auto mode = item.substr(eq + 1);
            if (mode == "fp16") rule.mode = LinearPrecision::fp16;
            else if (mode == "exact") rule.mode = LinearPrecision::exact;
            else if (mode == "hilo") rule.mode = LinearPrecision::hilo;
            else if (mode == "hilo_k128") rule.mode = LinearPrecision::hilo_k128;
            else throw std::invalid_argument("unknown linear precision: " + mode);
        }
        (void)std::regex(rule.pattern); // validate
        out.rules.push_back(rule);
    }
    return out;
}
LinearPrecision LinearPolicy::lookup(const std::string& op) const {
    for (const auto& r : rules) if (std::regex_match(op, std::regex(r.pattern))) return r.mode;
    return LinearPrecision::fp16;
}
void DevicePrefill::set_linear_policy(const LinearPolicy& policy) {
    auto& b = *impl_;
    if (b.packed_ple && !policy.empty())
        throw std::invalid_argument("packed PLE requires the v1 FP16 linear policy");
    bool split = false;
    for (const auto& r : policy.rules) split |= r.mode == LinearPrecision::hilo || r.mode == LinearPrecision::hilo_k128;
    if (split && !b.stats.prepared) throw std::invalid_argument("hilo linear precision needs prepared WMMA panels");
    // High and low activation panels share the conversion scratch.
    if (split != b.split_panels) { b.split_panels = split; b.size_rows(b.rows_capacity); }
    b.policy = policy; b.precisions.clear();
    std::string text;
    for (const auto& r : policy.rules) {
        static const char* names[] = {"fp16", "exact", "hilo", "hilo_k128"};
        text += (text.empty() ? "" : ";") + r.pattern + "=" + names[unsigned(r.mode)];
    }
    b.stats.linear_policy = text;
}
std::vector<float> DevicePrefill::last_logits() {
    auto& b = *impl_; const auto& w = b.w; const auto& c = w.config;
    if (b.last_row_dropped) throw std::logic_error("prefill pass kept no last row (keep_last_row(false))");
    // Same head instruction sequence on the saved final-norm row; its range is
    // recorded after the deferring chunk's ranges, whose maxima slots are free.
    // Re-reading a deferred head reuses its range slot, even after a failed attempt.
    if (!b.ranges.empty() && b.ranges.back().tensor == "head") b.ranges.pop_back();
    const auto index = b.ranges.size();
    if (index >= b.maximum.size() / sizeof(unsigned)) throw std::logic_error("prefill head range capacity");
    b.queue_io = queue_io_enabled();
    b.clear(b.failure);
    if (b.logits.size() < std::size_t(c.vocab) * sizeof(float)) b.logits.resize(std::size_t(c.vocab) * sizeof(float));
    b.dot("head", w.head.data ? w.head : w.embedding, b.last_row.as<float>(), b.logits.as<float>(), 1);
    gpu::cap_logits(b.logits.as<float>(), c.vocab, b.queue); b.finite(b.logits, c.vocab);
    gpu::synchronize(b.queue);
    unsigned failure = 0, maximum = 0;
    b.get(&failure, b.failure, sizeof(failure)); b.get(&maximum, b.maximum, sizeof(maximum), index * sizeof(unsigned));
    const float observed = bit_cast<float>(maximum);
    auto& high = b.range_maxima[b.ranges[index].tensor];
    high = !std::isfinite(observed) ? observed : std::max(high, observed);
    b.ranges[index].input_maximum = high;
    if (failure) throw std::runtime_error("prefill head failed: nonfinite arithmetic or FP16 overflow (mask " + std::to_string(failure) + ")");
    std::vector<float> out(c.vocab); b.get(out.data(), b.logits, out.size() * sizeof(float));
    return out;
}
Result DevicePrefill::run(gpu::DeviceStream& stream, std::span<const unsigned> tokens, DraftContext* context) {
    Prompt prompt(*this, stream, context); prompt.append(tokens); return prompt.finish();
}
Prompt::Prompt(DevicePrefill& prefill, gpu::DeviceStream& stream, DraftContext* context)
    : prefill_(prefill), stream_(stream), context_(context) { result_.frontier = stream.frontier(); }
void Prompt::flush(bool final) {
    if (pending_.empty()) return;
    if (stream_.frontier() != result_.frontier) throw std::logic_error("prefill stream changed while buffering");
    auto tx = stream_.begin();
    const auto start = tx->frontier();
    auto out = prefill_.forward(*tx, pending_, false, final || !defer_head_enabled());
    // All values have passed the failure fence before any live cache is touched.
    tx->commit(pending_.size());
    Result chunk; chunk.frontier = stream_.frontier(); chunk.tail_taps = std::move(out.taps);
    for (unsigned r = 0; r < pending_.size(); ++r) chunk.tail_positions.push_back(start + r);
    if (context_) append_tail(*context_, chunk, out.tap_width / 5);
    result_.last_logits = std::move(out.last_logits);
    result_.tail_taps.insert(result_.tail_taps.end(), chunk.tail_taps.begin(), chunk.tail_taps.end());
    result_.tail_positions.insert(result_.tail_positions.end(), chunk.tail_positions.begin(), chunk.tail_positions.end());
    const auto excess = result_.tail_positions.size() > 1024 ? result_.tail_positions.size() - 1024 : 0;
    result_.tail_positions.erase(result_.tail_positions.begin(), result_.tail_positions.begin() + std::ptrdiff_t(excess));
    result_.tail_taps.erase(result_.tail_taps.begin(), result_.tail_taps.begin() + std::ptrdiff_t(excess * out.tap_width));
    result_.frontier = stream_.frontier(); pending_.clear();
}
void Prompt::append(std::span<const unsigned> tokens) {
    if (finished_ || failed_) throw std::logic_error("prefill prompt is closed");
    try {
        if (stream_.frontier() != result_.frontier) throw std::logic_error("prefill stream changed while buffering");
        (void)plan(stream_.frontier(), pending_.size() + tokens.size());
        while (!tokens.empty()) {
            const auto capacity = chunk_rows - unsigned(stream_.frontier() % chunk_rows);
            const auto count = std::min<std::size_t>(tokens.size(), capacity - pending_.size());
            pending_.insert(pending_.end(), tokens.begin(), tokens.begin() + std::ptrdiff_t(count)); tokens = tokens.subspan(count);
            if (pending_.size() == capacity) flush(false);
        }
    } catch (...) { failed_ = true; throw; }
}
Result Prompt::finish() {
    if (finished_ || failed_) throw std::logic_error("prefill prompt is closed");
    try {
        if (stream_.frontier() != result_.frontier) throw std::logic_error("prefill stream changed while buffering");
        flush(true);
        // A prompt ending exactly on a chunk boundary deferred its head.
        if (result_.last_logits.empty() && !result_.tail_positions.empty()) result_.last_logits = prefill_.last_logits();
        finished_ = true; return std::move(result_);
    }
    catch (...) { failed_ = true; throw; }
}
} // namespace strix::gemma4::prefill
