#include <strix/models/nemochonk/flash_w2_pair_runtime.hpp>

namespace flash = strix::nemochonk::flash_w2_pair_sparse;
using W2 = flash::Binding;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Flash W2 runtime contract");
}

static void routed_contract(bool enabled) {
    using strix::moe::w2_pair_detail::admit_routed;
    static_assert(flash::H == 7168 && W2::blocks == 224);
    alignas(4) std::uint8_t planes[8]{};
    const unsigned ids[]{6, 7, 8, 9};
    const float weights[]{1.f, 0.25f, -0.5f, 1.f};
    const strix::moe::W2PairShard shard{7, 2, weights, 3.f};
    const W2::LayerView view{planes, planes + 4, shard.count};
    check(flash::admit_shard(view, 7, flash::top_k) == enabled);
    check(!flash::admit_shard(view, flash::E - 1, flash::top_k));
    check(!flash::admit_shard(view, 7, 0));
    check(admit_routed(planes, planes + 4, flash::H, flash::D, ids, 4));
    check(admit_routed(planes, planes + 4, 4096, 768, ids, 4));
    check(!admit_routed(planes, planes + 4, 7200, flash::D, ids, 4));
    check(!admit_routed(planes + 1, planes + 4, flash::H, flash::D, ids, 4));
    check(!admit_routed(planes, planes + 4, flash::H, flash::D, nullptr, 4));
    const float dots[]{8.f, 12.f};
    const float expected[]{0.f, 6.f, -18.f, 0.f};
    float total = 0.f;
    for (unsigned slot = 0; slot < 4; ++slot) {
        unsigned index = ids[slot];
        const bool local = shard.local(index, index);
        check(local == (slot == 1 || slot == 2));
        if (local) check(index == slot - 1);
        const float value = local ? shard.project(slot, dots[index]) : 0.f;
        check(value == expected[slot]);
        total += value;
    }
    check(total == -12.f);
    check(strix::moe::W2PairShard{0, 1}.project(0, 8.f) == 8.f);
}

static void batch_contract(unsigned rows) {
    using strix::moe::w2_pair_slots;
    constexpr unsigned k = flash::top_k;
    static_assert(w2_pair_slots(2, k) == 2 * k && w2_pair_slots(1, k) == k);
    static_assert(!w2_pair_slots(0, k) && !w2_pair_slots(5, k) && !w2_pair_slots(4, 16384) && !w2_pair_slots(2, 32768));
    check(w2_pair_slots(rows, k) == rows * k);
    float weights[4 * k]{};
    unsigned ids[4 * k]{};
    for (unsigned i = 0; i < rows * k; ++i) {
        weights[i] = float(i + 1) / 16.f;
        ids[i] = 6 + (i + i / k) % 4;
    }
    const strix::moe::W2PairShard batch{7, 2, weights, 3.f};
    for (unsigned i = 0; i < w2_pair_slots(rows, k); ++i) {
        const unsigned base = (i / k) * k;
        const strix::moe::W2PairShard single{7, 2, weights + base, 3.f};
        unsigned local = 0;
        const float dot = float(i + 5);
        const float actual = batch.local(ids[i], local) ? batch.project(i, dot * float(local + 1)) : 0.f;
        const unsigned id = ids[base + i % k];
        const float expected = id == 7 || id == 8 ? single.project(i % k, dot * float(id - 6)) : 0.f;
        check(actual == expected);
    }
}

int main(int argc, char**) {
    for (unsigned rows = 1; rows <= 4; ++rows) batch_contract(rows);
    routed_contract(argc == 1);
    flash::Runtime runtime;
    std::vector<std::uint8_t> src(W2::expert_bytes);
    for (std::size_t i = 0; i < src.size(); ++i)
        src[i] = std::uint8_t((i * 73 + i / 37) % 255);
    check(!runtime.view(1, 0).codes);
    constexpr auto stride = 2 * W2::expert_bytes;
    check(!runtime.prepare_shard(7, 1, stride - 1, src.data()));
    check(!runtime.prepare_shard(flash::E - 1, 2, stride, src.data()));
    if (argc > 1) check(!runtime.prepare_shard(7, 1, stride, src.data()));
    const bool ready = runtime.prepare(7, src);
    if (argc > 1) {
        check(!ready && !runtime.view(1, 7).codes);
        return 0;
    }
    check(ready);
    check(!runtime.view(0, 7).codes && !runtime.view(5, 7).codes && !runtime.view(1, 8).codes);
    const auto p = runtime.view(1, 7);
    check(p.experts == 1 && p.codes && p.exponents == p.codes + W2::code_bytes);
    for (unsigned r = 0; r < flash::D; ++r) {
        for (std::size_t b = 0; b < W2::blocks; ++b) {
            const auto idx = r * W2::blocks + b;
            check(p.exponents[b * flash::D + r] == src[W2::code_bytes + idx]);
            for (unsigned k = 0; k < 32; ++k) {
                const auto raw = src[idx * 16 + k / 2];
                const auto packed = p.codes[(b * 16 + k % 16) * flash::D + r];
                check(((raw >> (4 * (k % 2))) & 15) == ((packed >> (4 * (k / 16))) & 15));
            }
        }
    }
    std::vector<std::uint8_t> resident(2 * stride, 255);
    std::copy(src.begin(), src.end(), resident.begin() + W2::expert_bytes);
    std::fill(resident.begin() + stride + W2::expert_bytes, resident.end(), 42);
    check(runtime.prepare_shard(7, 2, stride, resident.data()));
    const auto shard = runtime.view(1, 7);
    check(shard.experts == 2 && !runtime.view(5, 7).codes && !runtime.view(1, 8).codes);
    check(runtime.view(2, 7).codes == shard.codes && runtime.view(2, 7).exponents == shard.exponents);
    check(runtime.view(3, 7).codes == shard.codes && runtime.view(4, 7).codes == shard.codes);
    check(shard.exponents == shard.codes + 2 * W2::code_bytes);
    check(shard.codes[0] == (src[0] % 16 + (src[8] % 16) * 16));
    check(shard.exponents[0] == src[W2::code_bytes]);
    check(shard.expert(1).codes[0] == 0xaa && shard.expert(1).exponents[0] == 42);
    resident.back() = 255;
    check(!runtime.prepare_shard(7, 2, stride, resident.data()) && !runtime.view(1, 7).codes);
    check(!runtime.prepare(7, {}) && !runtime.view(1, 7).codes);
    check(!runtime.prepare(flash::E, src));
    check(runtime.prepare(0, src));
    runtime.free();
    runtime.free();
    check(!runtime.view(1, 0).codes);
    src.back() = 255;
    check(!runtime.prepare(0, src) && !runtime.view(1, 0).codes);
}
