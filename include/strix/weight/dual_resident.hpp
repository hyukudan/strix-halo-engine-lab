#pragma once

#include "strix/exec/program.hpp"
#include "strix/weight/cache.hpp"

namespace strix::weight {

// An explicit, per-tensor opt-in after model and arithmetic admission.
// Both views identify the same logical checkpoint tensor, even if they
// originate in different packs. Preserve the standard borrowed Id lifetime.
struct ResidentSpec {
    const WeightMapEntry& tensor;
    const Plan& plan;
    Digest256 checkpoint;
    std::string_view kernel_abi;
};

struct DualResidentPolicy {
    bool enabled{};
    std::uint64_t prefill_min_rows{};
    std::uint64_t reserve_bytes{};  // leave free for KV, arenas and other commitments
    std::string fidelity_tag;       // explicit experiment or qualification identity
    Digest256 fidelity_receipt{};   // zero means the paired model gate has not run
};

struct ResidentSidecar {
    std::string name;
    Scalar scalar;
    Shape shape;
    const void* data;
    std::uint64_t bytes;
};

struct ResidentImage {
    ImageKey key{};
    KernelId kernel{};
    Exactness exactness{};
    Digest256 implementation{}, qualification{};
    const void* data{};
    std::uint64_t bytes{};
    std::vector<ResidentSidecar> sidecars;
};

struct DualResidentReceipt {
    DualResidentPolicy policy;
    Digest256 checkpoint{};
    TensorId tensor{};
    Role role{};
    std::uint64_t free_bytes{}, cache_budget_bytes{}, image_bytes{}, workspace_bytes{};
    ResidentImage decode, prefill;
};

// Pins both images on one device and stream. Copies of the receipt describe
// borrowed memory: the binding must outlive enqueue, the stream must outlive
// the binding. Destruction records both last uses through ImageLease.
class DualResident {
public:
    // OFF releases the pin without touching either source. Failed binds
    // publish no partial pair. Reusable cache entries follow normal eviction.
    [[nodiscard]] Status bind(const DualResidentPolicy&, const ResidentSpec& decode,
                              const ResidentSpec& prefill, const Hardware&, ExecutionContext&, ImageCache&);
    [[nodiscard]] const DualResidentReceipt* receipt() const noexcept {
        return leases_.empty() ? nullptr : &receipt_;
    }

    // Only prefill at or above the threshold selects the second image.
    // Returns nullptr for OFF, invalid widths, other phases or a different
    // execution context. The caller still enforces the selected kernel's
    // shape contract, including any required row tiling.
    [[nodiscard]] const ResidentImage* select(exec::Phase, std::uint64_t rows,
                                              const ExecutionContext&) const noexcept;

private:
    DualResidentReceipt receipt_;
    ExecutionContext context_;
    std::vector<ImageLease> leases_;
};

}  // namespace strix::weight
