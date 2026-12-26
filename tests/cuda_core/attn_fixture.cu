#include "cuda/core/attn_decode.cuh"

#include "core/row_transforms.hpp"
#include "strix/cuda_core/attention.hpp"
#include "strix/cuda_core/attention_row_walk.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace {
namespace attn = strix::cuda::core::attn;
namespace incumbent = strix::cuda_core;
namespace transform = strix::core::row_transforms;

void check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "k4c %s: %s\n", operation, cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
}

template <typename T>
class Device {
public:
    explicit Device(std::size_t count) : count_(count) {
        if (count != 0) check(cudaMalloc(&ptr_, count * sizeof(T)), "cudaMalloc");
    }
    explicit Device(const std::vector<T>& data) : Device(data.size()) {
        check(cudaMemcpy(ptr_, data.data(), count_ * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    ~Device() { if (ptr_) (void)cudaFree(ptr_); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] T* data() const { return ptr_; }
    void poison() const { check(cudaMemset(ptr_, 0xff, count_ * sizeof(T)), "poison output"); }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> data(count_);
        check(cudaMemcpy(data.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return data;
    }

private:
    std::size_t count_;
    T* ptr_ = nullptr;
};

class Values {
public:
    explicit Values(unsigned seed) : state_(seed) {}
    float next(float scale) {
        state_ = state_ * 1664525U + 1013904223U;
        return static_cast<float>(static_cast<int>(state_ >> 16) - 32768) * (scale / 32768.0F);
    }
    template <typename T>
    std::vector<T> make(std::size_t count, float scale) {
        std::vector<T> result(count);
        for (auto& v : result) v = T(next(scale));
        return result;
    }

private:
    std::uint32_t state_;
};

void compare(const char* name, unsigned context, const std::vector<float>& want,
             const std::vector<float>& got) {
    for (std::size_t i = 0; i < want.size(); ++i) {
        const auto expected = std::bit_cast<std::uint32_t>(want[i]);
        const auto actual = std::bit_cast<std::uint32_t>(got[i]);
        if (std::isfinite(want[i]) && actual == expected) continue;
        std::fprintf(stderr, "k4c %s-%u FAIL element %zu: %08x vs %08x\n", name, context, i, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

void compare(const char* name, unsigned context, const Device<float>& reference,
             const Device<float>& candidate) {
    compare(name, context, reference.download(), candidate.download());
}

template <typename T>
void compare_bytes(const char* name, const std::vector<T>& want, const Device<T>& candidate) {
    const auto got = candidate.download();
    if (std::memcmp(want.data(), got.data(), want.size() * sizeof(T)) == 0) return;
    std::fprintf(stderr, "k4c %s FAIL (byte mismatch)\n", name);
    std::exit(EXIT_FAILURE);
}

attn::DecodePlan plan_for(const attn::DecodeSpec& spec) {
    const auto plan = attn::make_decode_plan(spec, attn::kNativeSplitHeadDim);
    if (!plan) {
        std::fputs("k4c fixture plan rejected\n", stderr);
        std::exit(EXIT_FAILURE);
    }
    return *plan;
}

void dense(unsigned context) {
    attn::DecodeSpec spec{256, 24, 4, 1, context + 1U, context + 1U};
    spec.gate = attn::OutputGate::sigmoid_interleaved;
    spec.scale = 0.0625F;
    const auto plan = plan_for(spec);
    const auto n = std::size_t{spec.heads} * spec.head_dim;
    const auto cache = std::size_t{spec.cache_slots} * spec.kv_heads * spec.head_dim;
    Values values(context);
    Device<float> qg(values.make<float>(2 * n, 2.75F));
    Device<__nv_bfloat16> k(values.make<__nv_bfloat16>(cache, 2.0F));
    Device<__nv_bfloat16> v(values.make<__nv_bfloat16>(cache, 0.75F));
    Device<std::uint32_t> position(std::vector<std::uint32_t>{context - 1U});
    const incumbent::AttentionDims dims{spec.heads, spec.kv_heads, spec.head_dim, spec.scale, spec.cache_slots};
    const incumbent::GroupedView view{1, spec.heads, spec.head_dim, spec.heads * spec.head_dim * 2U, spec.head_dim * 2U};
    Device<float> ref(n), got(n), ref_scratch(incumbent::attention_scratch_floats(dims, 1)), scratch(plan.scratch_floats);
    ref.poison();
    got.poison();
    check(incumbent::attention_decode(dims, qg.data(), view, qg.data() + spec.head_dim, view, k.data(), v.data(),
                                      position.data(), 1, ref.data(), ref_scratch.data(), nullptr), "dense incumbent");
    attn::DecodeInput input{qg.data(), k.data(), v.data()};
    input.device_position = position.data();
    check(attn::decode(plan, input, got.data(), scratch.data(), plan.scratch_floats, nullptr), "dense family");
    compare("qwen27b", context, ref, got);
    input.device_position = nullptr;
    input.first_position = context - 1U;
    check(attn::decode(plan, input, got.data(), scratch.data(), plan.scratch_floats, nullptr), "dense host position");
    compare("qwen27b", context, ref, got);
    Device<std::uint32_t> outside(std::vector<std::uint32_t>{spec.max_context});
    input.device_position = outside.data();
    check(attn::decode(plan, input, got.data(), scratch.data(), plan.scratch_floats, nullptr), "dense invalid replay");
    compare("qwen27b invalid replay leaves output", context, ref, got);
    spec.max_context = context;
    const auto fallback = plan_for(spec);
    input.device_position = position.data();
    got.poison();
    check(attn::decode(fallback, input, got.data(), scratch.data(), plan.scratch_floats, nullptr), "dense distinct extents");
    compare("qwen27b fallback", context, ref, got);
    std::printf("k4c qwen27b-%u PASS\n", context);
}

void prepared(const char* name, unsigned context, unsigned heads, unsigned kv_heads,
              unsigned window, unsigned rows, incumbent::FlashPipe pipe) {
    const unsigned slots = window == 0 ? context : window;
    const unsigned first = context - rows;
    attn::DecodeSpec spec{128, heads, kv_heads, rows, context, slots, window, 1024, 0.08838834764831844F,
        attn::DecodeOrder::online_bf16, window ? attn::KvLayout::ring : attn::KvLayout::slot_major,
        attn::OutputGate::none, true};
    const auto n = std::size_t{rows} * heads * spec.head_dim;
    const auto cache = std::size_t{slots} * kv_heads * spec.head_dim;
    Values values(context + heads);
    const auto q_values = values.make<float>(n, 2.75F);
    Device<float> q(q_values), g(values.make<float>(n, 4.0F));
    Device<float> rel(values.make<float>(std::size_t{rows} * heads * spec.relative_extent, 1.25F));
    Device<float> sinks(values.make<float>(std::size_t{rows} * heads, 3.0F));
    Device<__nv_bfloat16> k(values.make<__nv_bfloat16>(cache, 1.75F));
    Device<__nv_bfloat16> v(values.make<__nv_bfloat16>(cache, 0.75F));
    Device<std::uint32_t> position(std::vector<std::uint32_t>{first});
    const auto* device_position = rows == 1 ? position.data() : nullptr;
    const incumbent::AttentionDims dims{heads, kv_heads, spec.head_dim, spec.scale, slots};
    const incumbent::PreparedBf16Flash logits{rel.data(), sinks.data(), spec.relative_extent, window, window != 0};
    Device<float> ref(n), gated(n), got(n);
    ref.poison();
    got.poison();
    check(incumbent::attention_prefill_prepared_bf16(dims, logits, q.data(), k.data(), v.data(), first,
        rows, ref.data(), nullptr, pipe, device_position), "prepared incumbent");
    attn::DecodeInput input{q.data(), k.data(), v.data(), rel.data(), sinks.data(),
        g.data(), first, device_position};
    check(attn::decode(plan_for(spec), input, got.data(), nullptr, 0, nullptr), "prepared family");
    compare(name, context, ref, got);
    const auto other_pipe = pipe == incumbent::FlashPipe::pad2 ? incumbent::FlashPipe::swz3 : incumbent::FlashPipe::pad2;
    check(incumbent::attention_prefill_prepared_bf16(dims, logits, q.data(), k.data(), v.data(), first,
        rows, got.data(), nullptr, other_pipe, device_position), "prepared alternate pipe");
    compare(name, context, ref, got);

    gated.poison();
    got.poison();
    check(transform::elements(n, transform::Bf16SigmoidProduct{ref.data(), g.data(), gated.data()}, nullptr),
          "prepared incumbent gate");
    spec.gate = attn::OutputGate::sigmoid_bf16;
    check(attn::decode(plan_for(spec), input, got.data(), nullptr, 0, nullptr), "prepared gated family");
    compare(name, context, gated, got);
    std::vector<float> unaligned{0.0F};
    unaligned.insert(unaligned.end(), q_values.begin(), q_values.end());
    Device<float> strided_q(unaligned);
    input.q = strided_q.data() + 1;
    got.poison();
    check(attn::decode(plan_for(spec), input, got.data(), nullptr, 0, nullptr), "prepared unaligned fallback");
    compare(name, context, gated, got);
    std::printf("k4c %s-%u PASS\n", name, context);
}

void mapped_split(unsigned group, bool tree) {
    constexpr unsigned rows = 4, dim = 256, context = 272;
    const attn::DecodeSpec spec{dim, group, 1, rows, context, context, 0, 0, 0.0625F,
        attn::DecodeOrder::global_max, attn::KvLayout::head_major, attn::OutputGate::sigmoid_strided};
    const auto plan = plan_for(spec);
    const incumbent::AttentionDims dims{group, 1, dim, spec.scale, context};
    const std::size_t plane = context * dim, slot_stride = plane + 16;
    const std::vector<std::uint32_t> positions{255, 256, 255, 256}, slots{0, 0, 1, 1};
    const std::vector<std::uint32_t> index = tree ? std::vector<std::uint32_t>{255, 258, 255, 259} : positions;
    Device<std::uint32_t> pos(positions), slot(slots), self(index);
    const incumbent::RowMap map{pos.data(), slot.data(), slot_stride, tree ? self.data() : nullptr};
    Values values(group + 11U);
    const auto packed = group * dim, gate_stride = 2U * dim, gate_row = group * gate_stride + 16U;
    const incumbent::GroupedView qv{rows, group, dim}, gv{rows, group, dim, gate_row, gate_stride};
    Device<float> q(values.make<float>(rows * packed, 2.0F)), gate(values.make<float>(rows * gate_row, 2.0F));
    const auto key = values.make<float>(rows * dim, 1.0F), value = values.make<float>(rows * dim, 1.0F);
    Device<float> kd(key), vd(value);
    auto want_k = values.make<__nv_bfloat16>(2 * slot_stride, 1.5F);
    auto want_v = values.make<__nv_bfloat16>(2 * slot_stride, 0.75F);
    Device<__nv_bfloat16> k(want_k), v(want_v);
    check(incumbent::kv_store(dims, kd.data(), vd.data(), k.data(), v.data(), nullptr, rows, nullptr, map), "mapped append");
    for (unsigned r = 0; r < rows; ++r) {
        const auto dst = slots[r] * slot_stride + index[r] * dim;
        for (unsigned d = 0; d < dim; ++d) {
            want_k[dst + d] = __nv_bfloat16(key[r * dim + d]);
            want_v[dst + d] = __nv_bfloat16(value[r * dim + d]);
        }
    }
    compare_bytes("mapped append K", want_k, k);
    compare_bytes("mapped append V", want_v, v);

    Device<float> got(rows * packed), scratch(plan.scratch_floats);
    attn::DecodeInput input{q.data(), k.data(), v.data()};
    input.gate = gate.data();
    input.q_view = qv;
    input.gate_view = gv;
    input.row_map = map;
    got.poison();
    incumbent::set_decode_row_share(incumbent::DecodeRowShare::all);
    check(attn::decode(plan, input, got.data(), scratch.data(), plan.scratch_floats, nullptr), "mapped split plan");
    incumbent::set_decode_row_share(incumbent::DecodeRowShare::off);
    std::vector<float> want;
    for (unsigned r = 0; r < rows; ++r) {
        // Put the row's own K/V at its logical position in an independent single-cache view.
        const auto start = static_cast<std::ptrdiff_t>(slots[r] * slot_stride);
        const auto end = start + static_cast<std::ptrdiff_t>(plane);
        auto single_k = std::vector<__nv_bfloat16>(want_k.begin() + start, want_k.begin() + end);
        auto single_v = std::vector<__nv_bfloat16>(want_v.begin() + start, want_v.begin() + end);
        if (index[r] != positions[r]) {
            std::copy_n(single_k.data() + index[r] * dim, dim, single_k.data() + positions[r] * dim);
            std::copy_n(single_v.data() + index[r] * dim, dim, single_v.data() + positions[r] * dim);
        }
        Device<__nv_bfloat16> rk(single_k), rv(single_v);
        Device<float> row(packed);
        row.poison();
        check(incumbent::attention_decode(dims, q.data() + r * packed, qv, gate.data() + r * gate_row, gv,
            rk.data(), rv.data(), pos.data() + r, 1, row.data(), scratch.data(), nullptr), "mapped split reference");
        const auto copy = row.download();
        want.insert(want.end(), copy.begin(), copy.end());
    }
    compare("mapped split", group, want, got.download());
    std::printf("k4c production-split-g%u-%s PASS\n", group, tree ? "tree" : "slot");
}

void kv_placement() {
    constexpr unsigned slots = 8, kv_heads = 2, dim = 128, row_size = kv_heads * dim;
    const incumbent::AttentionDims dims{4, kv_heads, dim, 0.0625F, slots};
    Values values(27);
    const auto hk = values.make<float>(3 * row_size, 2.0F), hv = values.make<float>(3 * row_size, 1.0F);
    Device<float> kd(hk), vd(hv);
    std::vector<__nv_bfloat16> want_k(slots * row_size, __nv_bfloat16(-4.0F)), want_v = want_k;
    Device<__nv_bfloat16> k(want_k), v(want_v);
    Device<std::uint32_t> positions(std::vector<std::uint32_t>(3, 0));
    check(incumbent::iota_u32(positions.data(), 3, 7, 2, nullptr), "position iota");
    compare_bytes("iota", std::vector<std::uint32_t>{7, 9, 11}, positions);
    std::puts("k4c production-iota PASS");
    const auto out_size = 2U * dims.heads * dim;
    Device<float> q(values.make<float>(out_size, 2.0F)), out(out_size);
    Device<unsigned> failure(std::vector<unsigned>{0});
    const incumbent::PreparedBf16Flash prepared{nullptr, nullptr, 0, 4, true};
    check(incumbent::append_attention_prepared_bf16(dims, prepared, q.data(), kd.data(), vd.data(), k.data(),
        v.data(), 7, 2, out.data(), nullptr, incumbent::FlashPipe::pad2, failure.data()), "prepared host append");
    compare_bytes("prepared finite validation", std::vector<unsigned>{0}, failure);
    check(incumbent::kv_store_prepared_bf16(dims, kd.data() + 2 * row_size, vd.data() + 2 * row_size,
        k.data(), v.data(), 0, 1, true, nullptr, positions.data() + 1), "prepared step append");
    for (unsigned r = 0; r < 3; ++r) {
        const auto start = ((7U + r) % slots) * row_size;
        for (unsigned i = 0; i < row_size; ++i) {
            want_k[start + i] = __nv_bfloat16(hk[r * row_size + i]);
            want_v[start + i] = __nv_bfloat16(hv[r * row_size + i]);
        }
    }
    compare_bytes("prepared append K", want_k, k);
    compare_bytes("prepared append V", want_v, v);
    std::puts("k4c production-kv-prepared PASS");

    std::array<std::vector<__nv_bfloat16>, 4> planes;
    for (auto& plane : planes) plane = values.make<__nv_bfloat16>(slots * row_size, 1.0F);
    Device<__nv_bfloat16> k0(planes[0]), v0(planes[1]), k1(planes[2]), v1(planes[3]);
    const incumbent::KvLayerCaches caches{{k0.data(), k1.data()}, {v0.data(), v1.data()}};
    check(incumbent::kv_move_row(dims, caches, 2, 6, 2, nullptr), "kv move");
    for (auto& plane : planes) {
        for (unsigned h = 0; h < kv_heads; ++h) {
            auto* head = plane.data() + h * slots * dim;
            std::copy_n(head + 6 * dim, dim, head + 2 * dim);
        }
    }
    compare_bytes("move K0", planes[0], k0);
    compare_bytes("move V0", planes[1], v0);
    compare_bytes("move K1", planes[2], k1);
    compare_bytes("move V1", planes[3], v1);
    std::puts("k4c production-kv-move PASS");
}

void flash_and_shadow() {
    constexpr unsigned rows = 3, dim = 256, heads = 4, context = 2051, first = context - rows;
    const incumbent::AttentionDims dims{heads, 1, dim, 0.0625F, context};
    const incumbent::GroupedView qv{rows, heads, dim}, gv{rows, heads, dim, heads * 2U * dim, 2U * dim};
    const std::size_t output_size = rows * heads * dim;
    Values values(81);
    Device<float> q(values.make<float>(output_size, 1.0F)), gate(values.make<float>(2 * output_size, 2.0F));
    Device<__nv_bfloat16> k(values.make<__nv_bfloat16>(context * dim, 1.0F));
    Device<__nv_bfloat16> v(values.make<__nv_bfloat16>(context * dim, 0.5F));
    Device<float> ref(output_size), got(output_size);
    ref.poison();
    got.poison();
    check(incumbent::attention_prefill_flash(dims, q.data(), qv, gate.data(), gv, k.data(), v.data(), first, rows,
        ref.data(), nullptr), "pad2 prefill");
    check(incumbent::attention_prefill_flash(dims, q.data(), qv, gate.data(), gv, k.data(), v.data(), first, rows,
        got.data(), nullptr, incumbent::FlashPipe::swz3), "swz3 prefill");
    compare("production-flash", context, ref, got);
    std::puts("k4c production-flash-bf16 PASS");

    const auto capacity = incumbent::attn8_capacity(dims);
    const std::vector<std::uint8_t> bzero(capacity * dim);
    const std::vector<float> fzero(capacity);
    Device<std::uint8_t> k8(bzero), v8(bzero), rk8(bzero), rv8(bzero);
    Device<float> ks(fzero), vs(fzero), rks(fzero), rvs(fzero);
    const incumbent::KvShadowE4m3 shadow{k8.data(), ks.data(), v8.data(), vs.data()};
    const incumbent::KvShadowE4m3 reference{rk8.data(), rks.data(), rv8.data(), rvs.data()};
    check(incumbent::kv_shadow_e4m3(dims, k.data(), v.data(), reference, 0, context, nullptr), "full shadow oracle");
    check(incumbent::kv_shadow_e4m3(dims, k.data(), v.data(), shadow, 0, first, nullptr), "shadow prefix");
    Device<std::uint32_t> pos(std::vector<std::uint32_t>{first, first + 1, first + 2});
    const incumbent::RowMap map{pos.data()};
    const attn::DecodeSpec spec{dim, heads, 1, rows, context, context, 0, 0, dims.scale,
        attn::DecodeOrder::online_e4m3, attn::KvLayout::head_major, attn::OutputGate::sigmoid_strided};
    const auto plan = plan_for(spec);
    Device<float> scratch(plan.scratch_floats);
    attn::DecodeInput input{q.data(), k.data(), v.data()};
    input.gate = gate.data();
    input.q_view = qv;
    input.gate_view = gv;
    input.row_map = map;
    input.shadow = &shadow;
    got.poison();
    check(attn::decode(plan, input, got.data(), scratch.data(), plan.scratch_floats, nullptr), "FAST8 mapped decode");
    compare_bytes("shadow K", rk8.download(), k8);
    compare_bytes("shadow V", rv8.download(), v8);
    compare_bytes("shadow K scale", rks.download(), ks);
    compare_bytes("shadow V scale", rvs.download(), vs);
    std::puts("k4c production-shadow-e4m3 PASS");

    ref.poison();
    const auto row_size = heads * dim;
    for (unsigned r = 0; r < rows; ++r) {
        check(incumbent::attention_decode8(dims, q.data() + r * row_size, qv, gate.data() + r * 2U * row_size,
            gv, reference, pos.data() + r, 1, ref.data() + r * row_size, scratch.data(), nullptr), "FAST8 serial decode");
    }
    compare("FAST8 decode", context, ref, got);
    std::puts("k4c production-decode-e4m3 PASS");

    ref.poison();
    got.poison();
    check(incumbent::attention_prefill_flash8(dims, q.data(), qv, gate.data(), gv, reference, first, rows,
        ref.data(), nullptr), "FAST8 prefill bulk shadow");
    check(incumbent::attention_prefill_flash8(dims, q.data(), qv, gate.data(), gv, shadow, first, rows,
        got.data(), nullptr), "FAST8 prefill mapped shadow");
    compare("FAST8 prefill", context, ref, got);
    std::puts("k4c production-flash-e4m3 PASS");
}
void prepared_prefill_schedule(unsigned context, unsigned rows, unsigned window) {
    constexpr unsigned heads = 24, kv_heads = 8, dim = 128;
    const auto slots = window ? window + rows : context;
    const auto cells = std::size_t{slots} * kv_heads * dim;
    const auto elements = std::size_t{rows} * heads * dim;
    Values values(239U);
    Device<__nv_bfloat16> k(values.make<__nv_bfloat16>(cells, 1.75F));
    Device<__nv_bfloat16> v(values.make<__nv_bfloat16>(cells, 0.75F));
    Device<float> q(values.make<float>(elements, 2.75F)), out(elements);
    Device<float> sink(values.make<float>(std::size_t{rows} * heads, 3.0F));
    const incumbent::AttentionDims dims{heads, kv_heads, dim, 0.08838834764831844F, slots};
    const incumbent::PreparedBf16Flash policy{nullptr, sink.data(), 0U, window, window != 0U};
    const auto enqueue = [&] {
        check(incumbent::attention_prefill_prepared_bf16(dims, policy, q.data(), k.data(), v.data(),
                    context - rows, rows, out.data(), nullptr, incumbent::FlashPipe::swz3), "prepared prefill schedule");
    };
    out.poison();
    enqueue();
    cudaEvent_t begin{}, end{};
    check(cudaEventCreate(&begin), "create start");
    check(cudaEventCreate(&end), "create end");
    check(cudaEventRecord(begin), "record start");
    constexpr unsigned repeats = 10;
    for (unsigned i = 0; i < repeats; ++i) enqueue();
    check(cudaEventRecord(end), "record end");
    check(cudaEventSynchronize(end), "wait for end");
    float ms = 0.0F;
    check(cudaEventElapsedTime(&ms, begin, end), "elapsed time");
    check(cudaEventDestroy(begin), "destroy start");
    check(cudaEventDestroy(end), "destroy end");
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto value : out.download()) {
        if (!std::isfinite(value)) std::exit(EXIT_FAILURE);
        hash = (hash ^ std::bit_cast<std::uint32_t>(value)) * 1099511628211ULL;
    }
    std::printf("schedule context=%u rows=%u window=%u digest=%016llx milliseconds=%.6f\n",
                context, rows, window, static_cast<unsigned long long>(hash), ms / repeats);
}
void prepared_block_key_split() {
    constexpr unsigned rows = 8U, window = 2048U, heads = 32U, kv_heads = 8U, dim = 128U;
    constexpr unsigned slots = window + rows, cells = slots * kv_heads * dim, elements = rows * heads * dim;
    const incumbent::AttentionDims dims{heads, kv_heads, dim, 0.08838834764831844F, slots};
    Values values(17U);
    Device<__nv_bfloat16> k(values.make<__nv_bfloat16>(cells, 0.25F));
    Device<__nv_bfloat16> v(values.make<__nv_bfloat16>(cells, 0.5F));
    Device<float> q(values.make<float>(elements, 0.25F)), reference(elements), split(elements), replay(elements);
    Device<float> workspace(incumbent::prepared_bf16_block_split_workspace_floats(dims, rows, window));
    const auto floats = incumbent::prepared_bf16_block_split_workspace_floats(dims, rows, window);
    Device<std::uint32_t> position(1U);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create draft block stream");
    for (const bool row_window : {false, true}) {
        const incumbent::PreparedBf16Flash policy{nullptr, nullptr, 0U, window, true, true, row_window};
        const auto enqueue_split = [&](unsigned anchor, const std::uint32_t* indirect, float* output) {
            check(incumbent::attention_prefill_prepared_bf16_split_block(dims, policy,
                q.data(), k.data(), v.data(), anchor, rows, output, {workspace.data(), floats}, stream, indirect),
                "enqueue block split");
        };
        const auto enqueue_reference = [&](unsigned anchor) {
            check(incumbent::attention_prefill_prepared_bf16(dims, policy,
                q.data(), k.data(), v.data(), anchor, rows, reference.data(), stream), "enqueue unsplit block");
        };
        cudaGraph_t graph{};
        cudaGraphExec_t executable{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "record draft block");
        enqueue_split(0U, position.data(), replay.data());
        check(cudaStreamEndCapture(stream, &graph), "end draft block recording");
        check(cudaGraphInstantiate(&executable, graph, 0U), "instantiate draft block");
        check(cudaGraphDestroy(graph), "drop draft block recording");
        float largest_gap = 0.0F;
        for (const unsigned anchor : {1U, 2047U, 2051U, 2173U, 128035U}) {
            enqueue_reference(anchor);
            enqueue_split(anchor, nullptr, split.data());
            check(cudaMemcpyAsync(position.data(), &anchor, sizeof(anchor), cudaMemcpyHostToDevice, stream),
                  "stage block position");
            check(cudaGraphLaunch(executable, stream), "replay draft block");
            check(cudaStreamSynchronize(stream), "wait for draft block");
            compare("block split replay", anchor, split, replay);
            if (anchor == 1U) compare("single segment fallback", anchor, reference, split);
            const auto a = reference.download(), b = split.download();
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) std::exit(EXIT_FAILURE);
                largest_gap = std::max(largest_gap, std::abs(a[i] - b[i]));
            }
        }
        if (largest_gap > 0.002F) {
            std::fprintf(stderr, "draft-block-split row_window=%u max_abs=%.7f FAIL\n",
                         static_cast<unsigned>(row_window), static_cast<double>(largest_gap));
            std::exit(EXIT_FAILURE);
        }
        cudaEvent_t start{}, end{};
        check(cudaEventCreate(&start), "create block split start");
        check(cudaEventCreate(&end), "create block split end");
        constexpr unsigned repeats = 30U, anchor = 128035U;
        const auto time_us = [&](const auto& enqueue) {
            check(cudaEventRecord(start, stream), "start block split timing");
            for (unsigned i = 0U; i < repeats; ++i) enqueue();
            check(cudaEventRecord(end, stream), "end block split timing");
            check(cudaEventSynchronize(end), "wait for block split timing");
            float milliseconds = 0.0F;
            check(cudaEventElapsedTime(&milliseconds, start, end), "read block split time");
            return static_cast<double>(milliseconds) * 1000.0 / repeats;
        };
        const auto single_us = time_us([&] { enqueue_reference(anchor); });
        const auto split_us = time_us([&] { enqueue_split(anchor, nullptr, split.data()); });
        std::printf("draft-block-split row_window=%u max_abs=%.7f single_us=%.3f split_us=%.3f PASS\n",
                    static_cast<unsigned>(row_window), static_cast<double>(largest_gap), single_us, split_us);
        check(cudaEventDestroy(start), "drop block split start");
        check(cudaEventDestroy(end), "drop block split end");
        check(cudaGraphExecDestroy(executable), "drop draft block executable");
    }
    check(cudaStreamDestroy(stream), "drop draft block stream");
}

void fused_flash_parity_and_bench(bool bench_only) {
    struct Shape {
        const char* name;
        unsigned dim, heads, kv_heads, rows, context, window;
        attn::KvLayout layout;
        attn::OutputGate gate;
    };
    const Shape parity_shapes[] = {
        {"d64-g8-slot-513", 64, 8, 1, 2, 513, 0, attn::KvLayout::slot_major, attn::OutputGate::none},
        {"d96-g4-head-257", 96, 8, 2, 1, 257, 0, attn::KvLayout::head_major, attn::OutputGate::sigmoid_interleaved},
        {"d128-g6-ring-1025", 128, 12, 2, 3, 1025, 256, attn::KvLayout::ring, attn::OutputGate::sigmoid_interleaved},
        {"d192-g2-slot-300", 192, 4, 2, 2, 300, 0, attn::KvLayout::slot_major, attn::OutputGate::none},
        {"d256-g6-head-4096", 256, 24, 4, 1, 4096, 0, attn::KvLayout::head_major, attn::OutputGate::sigmoid_interleaved},
        {"d256-g8-slot-16384", 256, 32, 4, 4, 16384, 0, attn::KvLayout::slot_major, attn::OutputGate::none},
        {"d512-g4-slot-1024", 512, 8, 2, 2, 1024, 0, attn::KvLayout::slot_major, attn::OutputGate::none},
        {"d37-g5-ring-600", 37, 10, 2, 2, 600, 180, attn::KvLayout::ring, attn::OutputGate::none},
    };
    if (!bench_only) {
        for (const auto& s : parity_shapes) {
            const unsigned slots = s.layout == attn::KvLayout::ring ? (s.window + s.rows) : (s.context + 1U);
            const unsigned first = s.context - s.rows;
            attn::DecodeSpec spec{s.dim, s.heads, s.kv_heads, s.rows, s.context, slots, s.window, 0,
                                  1.0F / std::sqrt(static_cast<float>(s.dim)),
                                  attn::DecodeOrder::global_max, s.layout, s.gate, false};
            const auto plan = plan_for(spec);
            const bool interleaved = s.gate == attn::OutputGate::sigmoid_interleaved;
            const std::size_t q_elems = std::size_t{s.rows} * s.heads * s.dim * (interleaved ? 2U : 1U);
            const std::size_t out_elems = std::size_t{s.rows} * s.heads * s.dim;
            const std::size_t kv_elems = std::size_t{slots} * s.kv_heads * s.dim;
            Values rng(s.context + s.dim * 13U + s.heads);
            const auto h_q = rng.make<float>(q_elems, 1.5F);
            const auto h_g = rng.make<float>(out_elems, 2.0F);
            const auto h_k = rng.make<__nv_bfloat16>(kv_elems, 1.25F);
            const auto h_v = rng.make<__nv_bfloat16>(kv_elems, 0.75F);
            Device<float> d_q(h_q), d_g(h_g), d_out(out_elems), d_scratch(plan.scratch_floats);
            Device<__nv_bfloat16> d_k(h_k), d_v(h_v);
            Device<std::uint32_t> d_pos(std::vector<std::uint32_t>{first});
            d_out.poison();
            attn::DecodeInput in{d_q.data(), d_k.data(), d_v.data()};
            in.gate = s.gate == attn::OutputGate::sigmoid_bf16 ? d_g.data() : nullptr;
            in.first_position = first;
            in.device_position = d_pos.data();
            check(attn::decode(plan, in, d_out.data(), d_scratch.data(), plan.scratch_floats, nullptr), s.name);
            check(cudaDeviceSynchronize(), s.name);
            const auto got = d_out.download();

            // Verify against CPU FP64 ground truth.
            const unsigned group = s.heads / s.kv_heads;
            double max_abs = 0.0;
            for (unsigned r = 0; r < s.rows; ++r) {
                const unsigned pos = first + r;
                const unsigned lo = (s.window != 0U && pos + 1U > s.window) ? (pos + 1U - s.window) : 0U;
                for (unsigned h = 0; h < s.heads; ++h) {
                    const unsigned kvh = h / group;
                    const std::size_t q_off = (std::size_t{r} * s.heads + h) * s.dim * (interleaved ? 2U : 1U);
                    std::vector<double> scores(pos + 1U - lo);
                    double mx = -1e300;
                    for (unsigned p = lo; p <= pos; ++p) {
                        const unsigned slot = s.layout == attn::KvLayout::ring ? (p % slots) : p;
                        const std::size_t k_off = s.layout == attn::KvLayout::head_major
                            ? (std::size_t{kvh} * slots + slot) * s.dim
                            : (std::size_t{slot} * s.kv_heads + kvh) * s.dim;
                        double dot = 0.0;
                        for (unsigned d = 0; d < s.dim; ++d)
                            dot += static_cast<double>(h_q[q_off + d]) * static_cast<double>(__bfloat162float(h_k[k_off + d]));
                        const double sc = dot * static_cast<double>(spec.scale);
                        scores[p - lo] = sc;
                        mx = std::max(mx, sc);
                    }
                    double denom = 0.0;
                    for (double& sc : scores) { sc = std::exp(sc - mx); denom += sc; }
                    for (unsigned d = 0; d < s.dim; ++d) {
                        double acc = 0.0;
                        for (unsigned p = lo; p <= pos; ++p) {
                            const unsigned slot = s.layout == attn::KvLayout::ring ? (p % slots) : p;
                            const std::size_t v_off = s.layout == attn::KvLayout::head_major
                                ? (std::size_t{kvh} * slots + slot) * s.dim
                                : (std::size_t{slot} * s.kv_heads + kvh) * s.dim;
                            acc += scores[p - lo] * static_cast<double>(__bfloat162float(h_v[v_off + d]));
                        }
                        double ref = acc / denom;
                        const std::size_t out_off = (std::size_t{r} * s.heads + h) * s.dim + d;
                        if (s.gate == attn::OutputGate::sigmoid_interleaved) {
                            const double gv = static_cast<double>(h_q[q_off + s.dim + d]);
                            ref *= 1.0 / (1.0 + std::exp(-gv));
                        } else if (s.gate == attn::OutputGate::sigmoid_bf16) {
                            const double gv = static_cast<double>(__bfloat162float(__float2bfloat16_rn(h_g[out_off])));
                            ref *= 1.0 / (1.0 + std::exp(-gv));
                        }
                        const float actual = got[out_off];
                        if (!std::isfinite(actual)) {
                            std::fprintf(stderr, "fused-parity %s FAIL non-finite at %zu\n", s.name, out_off);
                            std::exit(EXIT_FAILURE);
                        }
                        max_abs = std::max(max_abs, std::abs(static_cast<double>(actual) - ref));
                    }
                }
            }
            if (max_abs > 5e-4) {
                std::fprintf(stderr, "fused-parity %s FAIL max_abs=%.7g\n", s.name, max_abs);
                std::exit(EXIT_FAILURE);
            }
            // Verify invalid device_position leaves output untouched.
            Device<std::uint32_t> bad_pos(std::vector<std::uint32_t>{spec.max_context});
            in.device_position = bad_pos.data();
            check(attn::decode(plan, in, d_out.data(), d_scratch.data(), plan.scratch_floats, nullptr), "invalid replay");
            compare(s.name, s.context, got, d_out.download());
            std::printf("fused-parity %s max_abs=%.3e PASS\n", s.name, max_abs);
        }
        return;
    }

    const Shape bench_shapes[] = {
        {"d128-h32-kv4-r1-c16384", 128, 32, 4, 1, 16384, 0, attn::KvLayout::slot_major, attn::OutputGate::none},
        {"d128-h32-kv4-r4-c32768", 128, 32, 4, 4, 32768, 0, attn::KvLayout::slot_major, attn::OutputGate::none},
        {"d256-h24-kv4-r1-c16384", 256, 24, 4, 1, 16384, 0, attn::KvLayout::slot_major, attn::OutputGate::none},
        {"d256-h24-kv4-r1-c65536", 256, 24, 4, 1, 65536, 0, attn::KvLayout::slot_major, attn::OutputGate::none},
        {"d256-h32-kv4-r8-c32768", 256, 32, 4, 8, 32768, 0, attn::KvLayout::slot_major, attn::OutputGate::none},
        {"d512-h16-kv2-r1-c16384", 512, 16, 2, 1, 16384, 0, attn::KvLayout::slot_major, attn::OutputGate::none},
    };
    cudaEvent_t ev0{}, ev1{};
    check(cudaEventCreate(&ev0), "ev0");
    check(cudaEventCreate(&ev1), "ev1");
    for (const auto& s : bench_shapes) {
        const unsigned slots = s.context + 1U;
        const unsigned first = s.context - s.rows;
        attn::DecodeSpec spec{s.dim, s.heads, s.kv_heads, s.rows, s.context, slots, 0, 0,
                              1.0F / std::sqrt(static_cast<float>(s.dim)),
                              attn::DecodeOrder::global_max, s.layout, s.gate, false};
        const auto plan = plan_for(spec);
        const std::size_t out_elems = std::size_t{s.rows} * s.heads * s.dim;
        const std::size_t kv_elems = std::size_t{slots} * s.kv_heads * s.dim;
        Values rng(s.context + s.dim);
        Device<float> d_q(rng.make<float>(out_elems, 1.5F)), d_out(out_elems), d_scratch(plan.scratch_floats);
        Device<__nv_bfloat16> d_k(rng.make<__nv_bfloat16>(kv_elems, 1.25F)), d_v(rng.make<__nv_bfloat16>(kv_elems, 0.75F));
        attn::DecodeInput in{d_q.data(), d_k.data(), d_v.data()};
        in.first_position = first;
        for (int i = 0; i < 5; ++i)
            check(attn::decode(plan, in, d_out.data(), d_scratch.data(), plan.scratch_floats, nullptr), s.name);
        check(cudaDeviceSynchronize(), "warmup");
        constexpr int reps = 30;
        check(cudaEventRecord(ev0), "record start");
        for (int i = 0; i < reps; ++i)
            check(attn::decode(plan, in, d_out.data(), d_scratch.data(), plan.scratch_floats, nullptr), s.name);
        check(cudaEventRecord(ev1), "record end");
        check(cudaEventSynchronize(ev1), "sync end");
        float ms = 0.0F;
        check(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        const double us = static_cast<double>(ms) * 1000.0 / reps;
        const double kv_bytes = 2.0 * static_cast<double>(s.context) * s.kv_heads * s.dim * 2.0 * s.rows;
        const double gbps = (kv_bytes / 1e9) / (us / 1e6);
        std::printf("attn_decode_bench %-24s time_us=%8.2f eff_kv_GBs=%7.1f\n", s.name, us, gbps);
    }
    check(cudaEventDestroy(ev0), "destroy ev0");
    check(cudaEventDestroy(ev1), "destroy ev1");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--fused-flash-parity") {
        fused_flash_parity_and_bench(false);
        return EXIT_SUCCESS;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--fused-flash-bench") {
        fused_flash_parity_and_bench(true);
        return EXIT_SUCCESS;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--prepared-block-split") {
        prepared_block_key_split();
        return EXIT_SUCCESS;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--prepared-prefill") {
        for (const unsigned context : {513U, 4096U, 32768U})
            for (const unsigned rows : {129U, 257U})
                for (const unsigned window : {0U, 512U})
                    prepared_prefill_schedule(context, rows, window);
        return EXIT_SUCCESS;
    }
    for (unsigned context : {1U, 17U, 4096U, 8191U}) {
        prepared("inkling2-window", context, 24, 8, 1024, 1, incumbent::FlashPipe::pad2);
        prepared("prepared-full", context, 12, 3, 0, context < 3U ? context : 3U, incumbent::FlashPipe::swz3);
        dense(context);
    }
    for (unsigned group : {3U, 6U, 8U}) {
        mapped_split(group, false);
        mapped_split(group, true);
    }
    kv_placement();
    flash_and_shadow();
}
