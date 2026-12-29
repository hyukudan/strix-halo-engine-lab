#pragma once

#include <cstddef>
#include <limits>
#include <string_view>

namespace strix::core::lm_head {

enum class Quant { bf16, f16, f32, q8_0, iu4_g64_soa };
enum class Backend { hip, cuda };

struct Key {
    std::size_t vocab, hidden;
    Quant quant;
    Backend backend;
};

// Empty refusal means geometry is eligible. The loader still checks the actual
// span, owner, device, arithmetic, transforms and greedy policy before dispatch.
struct Eligibility {
    std::string_view refusal;
    constexpr explicit operator bool() const noexcept { return refusal.empty(); }
};

struct Plan {
    Key key;
    // Tight output.weight storage, without allocator padding. For IU4 the
    // primary plane contains only codes. Scales follow ALL code rows.
    std::size_t base_alignment = 0;
    std::size_t row_stride_bytes = 0;
    std::size_t primary_bytes = 0;
    std::size_t scale_stride_bytes = 0;
    std::size_t scale_bytes = 0;
    std::size_t weight_bytes = 0;

    // Dense means a full reference scan of the indicated storage format.
    Eligibility dense{"invalid layout"};
    Eligibility q8{"requires Q8_0"};
    Eligibility iu4{"requires IU4_G64_SOA"};
    Eligibility rot{"requires IU4_G64_SOA"};
    Eligibility rot_pair{"requires IU4_G64_SOA"};

    // One target row for ROT, two packed partial outputs for internal MTP
    // K=1. The launches reuse one workspace on the same stream.
    constexpr Eligibility rotation(std::size_t k) const noexcept {
        if (k == 0) return rot;
        if (k == 1) return rot_pair;
        return {"ROT supports only K=0 or internal MTP K=1"};
    }
};

[[nodiscard]] constexpr Plan plan(Key key) noexcept {
    const auto [vocab, hidden, quant, backend] = key;
    const auto reject = [key](std::string_view why) {
        Plan p{key};
        p.dense = p.q8 = p.iu4 = p.rot = p.rot_pair = Eligibility{why};
        return p;
    };
    if (!vocab || !hidden) return reject("vocab and hidden must be positive");
    if (backend != Backend::hip && backend != Backend::cuda) return reject("unknown backend");

    std::size_t group = 1, bytes = 2, scale = 0;
    switch (quant) {
    case Quant::bf16:
    case Quant::f16: break;
    case Quant::f32: bytes = 4; break;
    case Quant::q8_0: group = 32; bytes = 34; break; // inline half scale
    case Quant::iu4_g64_soa: group = 64; bytes = 32; scale = 2; break;
    default: return reject("unknown head quantization");
    }
    if (hidden % group)
        return reject(group == 32 ? "Q8_0 requires hidden divisible by 32"
                                  : "IU4_G64_SOA requires hidden divisible by 64");

    // Bound the combined span before forming either plane or their sum.
    const auto groups = hidden / group;
    if (groups > (std::numeric_limits<std::size_t>::max)() / (bytes + scale) / vocab)
        return reject("head weight byte count overflows size_t");
    if (vocab > (std::numeric_limits<unsigned>::max)() ||
        hidden > (std::numeric_limits<unsigned>::max)())
        return reject("head dimensions exceed unsigned launch arguments");

    Plan p{key};
    p.base_alignment = quant == Quant::f32 ? 4 : 2;
    p.row_stride_bytes = groups * bytes;
    p.primary_bytes = vocab * p.row_stride_bytes;
    p.scale_stride_bytes = groups * scale;
    p.scale_bytes = vocab * p.scale_stride_bytes;
    p.weight_bytes = p.primary_bytes + p.scale_bytes;
    p.dense = {};

    if (quant == Quant::q8_0) {
        // screened_head_plan::head_shape_supported. The screen needs a
        // 16-byte aligned base, even for a non-16-byte packed row stride.
        if (hidden > 8192) p.q8 = {"Q8 screen requires hidden <= 8192"};
        else if (vocab >= (1U << 30)) p.q8 = {"Q8 screen requires vocab < 2^30"};
        else {
            p.q8 = {};
            p.base_alignment = 16;
        }
    } else if (quant == Quant::iu4_g64_soa) {
        if (vocab != 262144 || (hidden != 3072 && hidden != 5632))
            p.iu4 = {"IU4 screen requires 262144 x 3072 or 262144 x 5632"};
        else
            p.iu4 = {};

        // Statistical only. Runtime must also require TURBO, wave32 gfx1151,
        // concurrency one and no external drafter.
        if (vocab != 262144 || hidden != 3072)
            p.rot = {"ROT requires exactly 262144 x 3072"};
        else if (backend != Backend::hip)
            p.rot = {"ROT requires HIP"};
        else
            p.rot = {};
        p.rot_pair = p.rot;
    }
    return p;
}

} // namespace strix::core::lm_head
