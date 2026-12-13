#include "cpu/weight/packed_a8.hpp"

#include "core/a8_environment.hpp"
#include "cpu/core/routed_expert_kernels.hpp"
#include "strix/weight/formats/ggml_exact.hpp"
#include "strix/weight/registry.hpp"

#include <algorithm>
#include <cmath>

namespace strix::weight::cpu {
namespace {
namespace rows = ::strix::cpu::expert;
using u32 = std::uint32_t;
using u8 = std::uint8_t;

struct Form {
    KernelId kernel;
    FormatId storage;
    ArithmeticId arithmetic;
    u32 elements, bytes;
};
constexpr Form forms[]{
    {q4k_a8_kernel, {"gguf.q4_k", 1}, {"cpu-q4k-a8-pair4", 1}, 256, rows::detail::kGateBlockBytes[0]},
    {q5k_a8_kernel, {"gguf.q5_k", 1}, {"cpu-q5k-a8-pair4", 1}, 256, rows::detail::kGateBlockBytes[1]},
    {q51_a8_kernel, {"gguf.q5_1", 1}, {"cpu-q51-a8-tree4", 1}, 32, rows::detail::kDownBlockBytes[0]},
};

const Form* find_form(FormatId storage) noexcept {
    for (const auto& f : forms) if (f.storage == storage) return &f;
    return nullptr;
}

Status geometry(const Form& f, const WeightView& weight, std::uint64_t n, std::uint64_t k) {
    if (!(weight.storage == f.storage))
        return {Error::unsupported_arithmetic, "packed A8 dense storage differs from the requested dot"};
    if (weight.shape.rank != 2 || weight.shape.dims[0] != n || weight.shape.dims[1] != k ||
        !n || n > UINT32_MAX || !k || k > UINT32_MAX || k % f.elements || k % 128)
        return {Error::unsupported_shape, "packed A8 requires whole blocks and groups of four A8 scales"};
    if (!weight.sidecars.empty() || weight.has_byte_strides)
        return {Error::malformed, "packed A8 requires compact rows without sidecars"};
    return validate_weight(weight);
}

template<unsigned Index>
Status eligible(const WeightView& weight, const Workload& work, const Hardware& hardware) {
    if (hardware.backend != Backend::cpu) return {Error::unsupported_backend, "packed A8 requires the CPU backend"};
    if (!work.m || work.m > UINT32_MAX || work.experts > 1 || work.active_experts > 1)
        return {Error::unsupported_shape, "packed A8 registration requires dense rows"};
    return geometry(forms[Index], weight, work.n, work.k);
}

Status validate_inputs(const PackedA8Arguments& args, u32 width, u32 outputs, bool& extreme) {
    if (!args.rows || args.pitch < width || args.pitch % 32 || args.out_stride < outputs)
        return {Error::unsupported_shape, "invalid packed A8 activation or output pitch"};
    const auto codes = std::uint64_t{args.rows - 1} * args.pitch + width;
    const auto written = std::uint64_t{args.rows - 1} * args.out_stride + outputs;
    if (args.codes.size() < codes || args.deltas.size() < codes / 32 || args.sums.size() < codes / 32 ||
        args.output.size() < written)
        return {Error::unsupported_shape, "short packed A8 activation or output buffer"};
    if (!core::a8g32::binary32_rne() || !core::a8g32::gradual_underflow())
        return {Error::unsupported_arithmetic, "packed A8 requires nearest-even binary32 with gradual underflow"};
    for (std::size_t r = 0; r < args.rows; ++r) {
        const auto first = r * (args.pitch / 32);
        for (auto g = first; g < first + width / 32; ++g) {
            const float delta = args.deltas[g];
            if (!std::isfinite(delta) || delta <= 0) return {Error::malformed, "invalid packed A8 delta"};
            // Finite half, six-bit factors and signed dots give |term| < 2^40
            // before delta. At most 2^27 groups fit a 32-bit K. Only extreme
            // deltas need a dry run to rule out overflow before any store.
            extreme |= delta > 0x1p60F;
            std::int32_t sum = 0;
            for (unsigned j = 0; j < 32; ++j) {
                const auto code = args.codes[32 * g + j];
                if (code == -128) return {Error::malformed, "packed A8 requires symmetric 127 codes"};
                sum += code;
            }
            if (sum != args.sums[g]) return {Error::malformed, "packed A8 sum differs from codes"};
        }
    }
    return {Error::ok, {}};
}

// A binary16 scale times a 6-bit factor has at most 17 significant bits.
// The largest factored dot, 63*31*127*32, is below 2^23. Both first
// products are exact in FP32, so the existing expert rows implement the
// integer-factor contract. The pair order and four-lane fold are identical.
template<bool CheckOnly>
bool project(const Form& f, const PackedA8Arguments& args, u32 width, u32 outputs) {
    constexpr auto tile = rows::detail::kMaxAssign;
    const auto* kernel = rows::detail::select_kernels();
    const auto stride = std::size_t{width / f.elements} * f.bytes;
    for (std::size_t r = 0; r < args.rows; r += tile) {
        const auto count = static_cast<u32>(std::min<std::size_t>(tile, args.rows - r));
        rows::RowA8 inputs[tile];
        const rows::RowA8* pointers[tile];
        const std::int8_t* codes[tile];
        const float* deltas[tile];
        const std::int32_t* sums[tile];
        for (u32 a = 0; a < count; ++a) {
            const auto offset = (r + a) * args.pitch;
            codes[a] = args.codes.data() + offset;
            deltas[a] = args.deltas.data() + offset / 32;
            sums[a] = args.sums.data() + offset / 32;
            inputs[a] = {codes[a], deltas[a], sums[a]};
            pointers[a] = &inputs[a];
        }
        const auto* weights = args.binding->data();
        for (u32 o = 0; o < outputs; ++o, weights += stride) {
            float out[tile];
            if (f.kernel == q51_a8_kernel)
                kernel->down[0](weights, width / 32, codes, deltas, sums, count, out);
            else
                kernel->gate[f.kernel == q5k_a8_kernel](weights, width / 256, pointers, count, out);
            for (u32 a = 0; a < count; ++a) {
                if constexpr (CheckOnly) {
                    if (!std::isfinite(out[a])) return false;
                } else {
                    args.output[(r + a) * args.out_stride + o] = out[a];
                }
            }
        }
    }
    return true;
}
}  // namespace

Status PackedA8Binding::prepare(const WeightView& weight, PackedA8Binding& result) {
    const auto* f = find_form(weight.storage);
    if (!f) return {Error::unsupported_arithmetic, "no packed A8 dense form for this storage"};
    const auto n = weight.shape.dims[0], k = weight.shape.dims[1];
    if (auto s = geometry(*f, weight, n, k); !s) return s;
    const auto& slice = weight.payload;
    if (slice.range.bytes > SIZE_MAX) return {Error::memory_budget, "packed A8 image size overflow"};
    PackedA8Binding next;
    try {
        auto status = slice.source->map(slice.range, next.image_);
        if (status.code == Error::unsupported_arithmetic) {
            auto bytes = std::make_shared<std::vector<Byte>>(static_cast<std::size_t>(slice.range.bytes));
            if (auto s = read_slice(slice, *bytes); !s) return s;
            next.image_ = {bytes, *bytes};
        } else if (!status) return status;
    } catch (const std::bad_alloc&) {
        return {Error::memory_budget, "packed A8 host image allocation"};
    }
    if (!next.image_.owner || !next.data() || next.image_.bytes.size() != slice.range.bytes)
        return {Error::malformed, "invalid packed A8 source mapping"};
    for (std::size_t i = 0; i < next.image_.bytes.size(); i += f->bytes) {
        const auto* block = next.data() + i;
        if ((ggml_exact::load16(block) & 0x7c00U) == 0x7c00U ||
            (ggml_exact::load16(block + 2) & 0x7c00U) == 0x7c00U)
            return {Error::malformed, "nonfinite packed A8 scale or offset"};
    }
    next.tensor_ = weight.tensor;
    next.kernel_ = f->kernel;
    next.outputs_ = n;
    next.width_ = k;
    next.source_ = slice;
    result = std::move(next);
    return {Error::ok, {}};
}

Status PackedA8Binding::validate(const WeightView& weight) const {
    const auto* f = find_form(weight.storage);
    if (!f || !image_.owner || kernel_ != f->kernel || tensor_ != weight.tensor ||
        source_.source != weight.payload.source || source_.range.offset != weight.payload.range.offset ||
        source_.range.bytes != weight.payload.range.bytes)
        return {Error::stale_source, "packed A8 binding belongs to a different source"};
    return geometry(*f, weight, outputs_, width_);
}

namespace detail {
Candidate packed_a8_candidate(KernelId kernel) noexcept {
    constexpr decltype(Candidate::validate) checks[]{eligible<0>, eligible<1>, eligible<2>};
    for (unsigned i = 0; i < std::size(forms); ++i) {
        const auto& f = forms[i];
        if (f.kernel == kernel)
            return {kernel, f.storage, f.arithmetic, {"cpu.raw-a8", 1}, Backend::cpu, Strategy::native,
                    Exactness::operand_exact, 0, {}, {}, checks[i]};
    }
    return {};
}

Status dispatch_packed_a8(const Plan& plan, const WeightView& weight, const KernelArguments& args, void* output) {
    const auto* f = find_form(weight.storage);
    const auto& selected = plan.selected;
    if (!f || selected.kernel != f->kernel || !(selected.arithmetic == f->arithmetic) ||
        selected.strategy != Strategy::native || selected.exactness != Exactness::operand_exact ||
        !(selected.image == ImageId{"cpu.raw-a8", 1}))
        return {Error::unsupported_arithmetic, "packed A8 requires its raw operand identity"};
    using Traits = ArgumentTraits<PackedA8Arguments>;
    if (args.schema != Traits::schema || args.abi_revision != Traits::abi_revision ||
        args.bytes != sizeof(PackedA8Arguments) || !args.data)
        return {Error::malformed, "packed A8 typed launch schema/ABI"};
    const auto& launch = *static_cast<const PackedA8Arguments*>(args.data);
    if (!launch.binding || output != launch.output.data()) return {Error::malformed, "packed A8 binding or output"};
    if (auto s = launch.binding->validate(weight); !s) return s;
    const auto outputs = static_cast<u32>(weight.shape.dims[0]), width = static_cast<u32>(weight.shape.dims[1]);
    bool extreme = false;
    if (auto s = validate_inputs(launch, width, outputs, extreme); !s) return s;
    if (extreme && !project<true>(*f, launch, width, outputs))
        return {Error::malformed, "packed A8 projection overflow"};
    project<false>(*f, launch, width, outputs);
    return {Error::ok, {}};
}
}  // namespace detail
}  // namespace strix::weight::cpu
