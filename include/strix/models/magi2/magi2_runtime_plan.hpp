#pragma once

#include "strix/exec/expert_tier_cache.hpp"
#include "strix/lowprec/nvfp4_high_even_view.hpp"
#include "strix/models/magi2/magi2_geometry.hpp"

#include <cstddef>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace strix::magi2 {

struct ProjectionShape {
    Bytes rows{}, columns{};

    Bytes code_bytes() const {
        if (!rows || !columns || rows % 128 || columns % 128 ||
            rows > UINT64_MAX / (columns / 2))
            throw std::invalid_argument("invalid MAGI-2 projection shape");
        return rows * (columns / 2);
    }

    // One dense projection or one expert slice. Storage remains caller-owned.
    lowprec::Nvfp4HighEvenView bind(std::span<const std::uint8_t> codes,
                                   std::span<const std::uint8_t> scales,
                                   std::span<const float> secondary) const {
        lowprec::Nvfp4HighEvenView view{1, rows, columns, codes, scales, secondary};
        if (!view.valid_layout()) throw std::invalid_argument("invalid MAGI-2 projection storage");
        return view;
    }
};

struct ExpertViews {
    lowprec::Nvfp4HighEvenView gate, down;
};

struct LayerDescriptor {
    Bytes first_key;
    ProjectionShape gate, down;

    exec::ExpertTierCache::Key key(Bytes expert) const {
        if (expert >= experts_per_layer) throw std::out_of_range("MAGI-2 expert");
        return first_key + expert;
    }

    // Secondary tables are resident, indexed by global cache key.
    ExpertViews bind(Bytes expert, std::span<const std::byte> slot,
                     std::span<const float> gate_secondary,
                     std::span<const float> down_secondary) const {
        const auto id = key(expert);
        if (slot.size() != slot_bytes || gate_secondary.size() != expert_instances ||
            down_secondary.size() != expert_instances)
            throw std::invalid_argument("invalid MAGI-2 expert storage");
        const auto part = [&](std::size_t i) {
            return std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(slot.data()) + slot_offsets[i], span_bytes[i]);
        };
        return {gate.bind(part(0), part(1), gate_secondary.subspan(id, 1)),
                down.bind(part(2), part(3), down_secondary.subspan(id, 1))};
    }
};

struct RuntimeBudget {
    Bytes free_vram, free_ram, workspace, host_reserve, pinned_limit;
};

using DenseShapes = std::array<ProjectionShape, dense_projections>;

class RuntimePlan {
public:
    // The loader supplies logical [out, in] dimensions. Byte counts alone
    // cannot distinguish transposes. Budget one distinct read per expert in a saturated sweep.
    RuntimePlan(RuntimeBudget budget, Bytes top_k, ProjectionShape gate,
                ProjectionShape down, const DenseShapes& dense)
        : device_(device_slots(budget.free_vram, budget.workspace)),
          host_(host_budget(budget.free_ram, budget.host_reserve, budget.pinned_limit)),
          top_k_(top_k), dense_(dense) {
        if (!device_ || (device_ < expert_instances && !host_.ring_slots))
            throw std::invalid_argument("insufficient MAGI-2 device or staging capacity");
        if (!top_k || top_k > experts_per_head)
            throw std::invalid_argument("invalid MAGI-2 routing width");
        if (gate.code_bytes() != span_bytes[0] || down.code_bytes() != span_bytes[2])
            throw std::invalid_argument("invalid MAGI-2 expert shape");
        for (Bytes i = 0; i < moe_layers; ++i)
            layers_[i] = {i * experts_per_layer, gate, down};

        Bytes remaining = fixed_bytes - resident_scales;
        for (const auto& shape : dense_) {
            const Bytes codes = shape.code_bytes();
            for (const Bytes size : {codes, codes / 8, Bytes{sizeof(float)}}) {
                if (size > remaining) throw std::invalid_argument("MAGI-2 dense storage exceeds budget");
                remaining -= size;
            }
        }
    }

    const auto& layers() const { return layers_; }
    const auto& dense() const { return dense_; }
    Bytes device_capacity() const { return device_; }
    HostBudget host() const { return host_; }

    exec::ExpertTierCache make_cache(exec::ExpertTierCache::Tier tier) const {
        using Cache = exec::ExpertTierCache;
        return Cache(tier, tier == Cache::Tier::device ? device_ : host_.cache_slots);
    }

    // Pinned staging is transient. Disjoint RAM and device contents maximize
    // coverage. This bounds expected hits only for independent uniform routes.
    Bytes coverage() const {
        return (std::min)(expert_instances, device_ + host_.cache_slots);
    }
    Bytes routes_per_token() const { return moe_layers * router_heads * top_k_; }
    Bytes requests() const { return expert_instances; }
    Bytes ssd_bytes(Bytes misses) const {
        if (misses > requests()) throw std::out_of_range("MAGI-2 step misses");
        return misses * slot_bytes;
    }

    // Logical payload excludes alignment/read amplification. Keep ratios exact.
    std::string summary_json(Bytes misses) const {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << R"({"moe_layers":)" << moe_layers
            << R"(,"dense_projections":)" << dense_projections
            << R"(,"fixed_bytes":)" << fixed_bytes
            << R"(,"slot_bytes":)" << slot_bytes
            << R"(,"device_slots":)" << device_
            << R"(,"ring_slots":)" << host_.ring_slots
            << R"(,"ram_slots":)" << host_.cache_slots
            << R"(,"top_k":)" << top_k_
            << R"(,"requests_per_step":)" << requests()
            << R"(,"ssd_misses":)" << misses
            << R"(,"ssd_bytes_per_step":)" << ssd_bytes(misses)
            << R"(,"cold_ssd_bytes_per_step":)" << ssd_bytes(requests())
            << R"(,"uniform_hit_ceiling":{"numerator":)" << coverage()
            << R"(,"denominator":)" << expert_instances
            << R"(},"uniform_min_expected_ssd_bytes_per_step":{"numerator":)"
            << ssd_bytes(requests()) * (expert_instances - coverage())
            << R"(,"denominator":)" << expert_instances << "}}";
        return out.str();
    }

private:
    static_assert(slot_bytes <= UINT64_MAX / expert_instances / expert_instances);
    Bytes device_;
    HostBudget host_;
    Bytes top_k_;
    DenseShapes dense_;
    std::array<LayerDescriptor, moe_layers> layers_{};
};

} // namespace strix::magi2
