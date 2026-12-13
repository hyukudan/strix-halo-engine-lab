#include "cpu/weight/packed_a8.hpp"
#include "cpu/weight/rot_lut.hpp"
#include "core/iu4r.hpp"
#include "cpu/weight/source.hpp"
#include "strix/moe_a8_down_contract.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using namespace strix::weight;
namespace oracle = strix::moe_q4k_a8;
using u32 = std::uint32_t;

void check(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}

void check(const Status& status) {
    if (!status) throw std::runtime_error(status.detail);
}

void test(const Candidate& candidate, u32 width, u32 rows, std::mt19937& rng) {
    constexpr u32 n = 7, out_stride = n + 3;
    const auto pitch = width + 32;
    const auto* fmt = find_format(builtin_registry(), candidate.storage);
    check(fmt != nullptr, "missing storage descriptor");
    WeightMapEntry tensor{};
    auto& w = tensor.weight;
    w.tensor = 23;
    w.storage = candidate.storage;
    w.shape = {{n, width, 0, 0}, 2};
    check(fmt->geometry(w.parameters, w.geometry));
    const auto stride = width / w.geometry.block_elements * w.geometry.block_bytes;
    const auto size = std::size_t{n} * stride;
    std::vector<Byte> bytes(size + 1);
    auto raw = std::span(bytes).subspan(1);
    for (auto& b : raw) b = static_cast<Byte>(rng() & 255U);
    for (std::size_t i = 0; i < size; i += w.geometry.block_bytes) {
        for (const auto offset : {0U, 2U}) {
            const auto v = (rng() & 0x8000U) | (rng() % 0x7c00U);
            raw[i + offset] = static_cast<Byte>(v & 255U);
            raw[i + offset + 1] = static_cast<Byte>(v >> 8);
        }
    }
    // Maximum unsigned codes and factors, known nonzero contribution for overflow.
    std::fill_n(raw.begin(), w.geometry.block_bytes, Byte{255});
    raw[0] = raw[2] = raw[3] = Byte{0};
    raw[1] = Byte{0x3c};
    w.payload = {memory_source(bytes), {1, size}};
    auto& binding = tensor.binding;
    binding.tensor = w.tensor;
    binding.logical_shape = w.shape;
    binding.role = Role::dense_up;
    binding.expert_axis = UINT32_MAX;
    binding.admitted_formats.push_back(w.storage);
    ResolveRequest request{};
    request.tensor = &tensor;
    request.hardware.backend = Backend::cpu;
    request.hardware.free_bytes = UINT64_MAX;
    request.hardware.cache_budget_bytes = UINT64_MAX;
    request.workload = {rows, n, width, 1, 1, {}, 1, false, false};
    request.incumbent = candidate.kernel;
    request.required_arithmetic = candidate.arithmetic;
    Plan plan{};
    request.maximum_permission = Exactness::legacy_bitwise;
    check(!resolve(builtin_registry(), request, cpu::candidates(), {}, plan), "operand test escaped into model policy");
    request.maximum_permission = Exactness::operand_exact;
    check(resolve(builtin_registry(), request, cpu::candidates(), {}, plan));
    check(plan.selected.kernel == candidate.kernel, "wrong CPU candidate");
    cpu::PackedA8Binding packed;
    check(cpu::PackedA8Binding::prepare(w, packed));
    check(std::memcmp(raw.data(), packed.data(), raw.size()) == 0, "preparation changed bytes");

    const auto elements = std::size_t{rows} * pitch;
    std::vector<std::int8_t> codes(elements, -128);
    std::vector<float> deltas(elements / 32, -1.0F);
    std::vector<std::int32_t> sums(elements / 32);
    std::vector<float> out(std::size_t{rows} * out_stride, -79.0F), ref(out);
    for (u32 r = 0; r < rows; ++r) {
        oracle::QuantizedRow q;
        for (u32 g = 0; g < width / 32; ++g) {
            const auto at = (std::size_t{r} * pitch) / 32 + g;
            for (u32 j = 0; j < 32; ++j) {
                const auto x = r == 0 ? 127 : r == 1 ? -127 : static_cast<int>(rng() % 255U) - 127;
                codes[32 * at + j] = static_cast<std::int8_t>(x);
                sums[at] += x;
                q.codes.push_back(static_cast<std::int8_t>(x));
            }
            deltas[at] = g == 1 ? std::numeric_limits<float>::denorm_min() :
                                 static_cast<float>(rng() % 2001U + 1) / 8192.0F;
            q.deltas.push_back(deltas[at]);
            q.sums.push_back(sums[at]);
        }
        for (u32 o = 0; o < n; ++o) {
            const auto row = raw.subspan(std::size_t{o} * stride, stride);
            ref[std::size_t{r} * out_stride + o] =
                candidate.kernel == cpu::q4k_a8_kernel ? oracle::evaluate_row(row, q) :
                candidate.kernel == cpu::q5k_a8_kernel ? oracle::evaluate_q5k_row(row, q) :
                                                         oracle::evaluate_down_row(row, q, 7);
        }
    }
    cpu::PackedA8Arguments args{&packed, codes, deltas, sums, out, rows, pitch, out_stride};
    auto context = cpu::execution_context();
    auto envelope = arguments(args);
    const auto launch = [&] { return enqueue(plan, w, envelope, out.data(), nullptr, 0, context); };
    check(launch());
    check(std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) == 0, "dense result or padding mismatch");

    std::fill(out.begin(), out.end(), -79.0F);
    const auto before = out;
    ++envelope.abi_revision;
    check(launch().code == Error::malformed, "accepted wrong ABI");
    --envelope.abi_revision;
    ++plan.selected.arithmetic.revision;
    check(launch().code == Error::unsupported_arithmetic, "accepted wrong arithmetic");
    --plan.selected.arithmetic.revision;
    ++w.tensor;
    check(launch().code == Error::stale_source, "accepted stale binding");
    --w.tensor;
    args.output = std::span(out).first(out.size() - 4);
    check(launch().code == Error::unsupported_shape, "accepted short output");
    args.output = out;
    args.codes = std::span(codes).first(codes.size() - 33);
    check(launch().code == Error::unsupported_shape, "accepted short input");
    args.codes = codes;
    codes[0] = -128;
    check(launch().code == Error::malformed, "accepted invalid signed activation");
    codes[0] = 127;
    ++sums[0];
    check(launch().code == Error::malformed, "accepted invalid group sum");
    --sums[0];
    deltas[0] = 0.0F;
    check(launch().code == Error::malformed, "accepted zero delta");
    deltas[0] = std::numeric_limits<float>::max();
    check(launch().code == Error::malformed, "accepted overflowing result");
    raw[1] = Byte{0x7c};
    w.payload.source = memory_source(bytes);
    check(cpu::PackedA8Binding::prepare(w, packed).code == Error::malformed, "accepted infinite scale");
    check(launch().code == Error::stale_source, "failed prepare replaced live binding");
    check(out == before, "failed launch modified the output");
}

template <unsigned Bits>
void test_rot_lut(u32 width, u32 rows, std::mt19937& rng) {
    namespace rl = strix::weight::rot_lut;
    namespace backend = strix::cpu;
    constexpr u32 n = 7;
    rl::Header<Bits> header;
    for (unsigned i = 0; i < header.table.size(); ++i)
        header.table[i] = static_cast<std::int8_t>(3 * i + 1);
    header.table.back() = 127;
    rl::Image<Bits> image(header, n, width);
    for (auto& byte : image.tiles) byte = static_cast<std::uint8_t>(rng());
    for (u32 j = 0; j < n; ++j) image.row_scale[j] = static_cast<float>(j + 1) * 0.0031F;
    const auto encoded = rl::encode_entry(image);
    rl::PackMatrix w;
    w.bits = Bits;
    w.rows = n;
    w.columns = width;
    w.header = encoded.header;
    w.row_scales = std::span(encoded.payload).first(n * 4);
    w.tiles = std::span(encoded.payload).subspan(n * 4);
    for (u32 j = 0; j < n; ++j) check(w.row_scale(j) == image.row_scale[j], "rot-lut row scale");

    std::vector<float> x(rows * width);
    for (auto& f : x) f = static_cast<float>(static_cast<int>(rng() % 501) - 250) / 137.0F;
    if (rows > 1) std::fill_n(x.data(), width, 0.0F);
    rl::ActivationPack pack;
    backend::prepare_rot_lut(x, width, pack);
    const auto* previous = pack.codes.data();
    backend::prepare_rot_lut(x, width, pack);
    check(previous == pack.codes.data(), "rotation did not reuse storage");
    strix::core::iu4r::rotate_rows(x.data(), rows, width);
    const auto ref = rl::pack_activations(x.data(), rows, width);
    check(pack.codes == ref.codes && !std::memcmp(pack.scales.data(), ref.scales.data(), ref.scales.size() * sizeof(float)),
          "rot-lut input image");
    std::vector<float> expected(rows * n);
    for (u32 m = 0; m < rows; ++m)
        for (u32 j = 0; j < n; ++j) expected[m * n + j] = rl::reference_dot_lanes(image, j, ref, m);

    auto narrow = backend::caps();
    narrow.avx512f = narrow.dotprod = false;
    for (const auto mask : {backend::Caps{}, narrow, backend::caps()}) {
        const auto fn = backend::rot_lut_kernel(mask);
        std::vector<float> guarded(expected.size() + 2, 0x1.2p16F);
        auto dst = std::span(guarded).subspan(1, expected.size());
        fn(w, pack, dst);
        check(std::memcmp(dst.data(), expected.data(), dst.size_bytes()) == 0, "rot-lut projection");
        check(guarded.front() == 0x1.2p16F && guarded.back() == 0x1.2p16F, "rot-lut stray store");
        const auto before = guarded;
        auto invalid = [&](auto& matrix, auto& input, std::span<float> output) {
            try { fn(matrix, input, output); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        check(invalid(w, pack, dst.first(dst.size() - 1)), "short rot-lut output");
        auto bad = w;
        bad.tiles = bad.tiles.subspan(1);
        check(invalid(bad, pack, dst), "short rot-lut payload");
        bad = w;
        bad.header[0] = 0;
        check(invalid(bad, pack, dst), "invalid rot-lut header");
        const auto scale = pack.scales.back();
        pack.scales.pop_back();
        check(invalid(w, pack, dst), "short rot-lut scales");
        pack.scales.push_back(scale);
        check(guarded == before, "invalid rot-lut call modified output");
    }
}
}  // namespace

int main() {
    try {
        std::mt19937 rng(9571);
        unsigned count = 0;
        for (const auto& candidate : cpu::candidates()) {
            if (candidate.kernel != cpu::q4k_a8_kernel && candidate.kernel != cpu::q5k_a8_kernel &&
                candidate.kernel != cpu::q51_a8_kernel) continue;
            const bool down = candidate.kernel == cpu::q51_a8_kernel;
            for (const auto k : {down ? 128U : 256U, down ? 640U : 2560U})
                for (const auto m : {1U, 2U, 3U, 4U, 15U, 16U, 17U, 33U}) {
                    test(candidate, k, m, rng);
                    ++count;
                }
        }
        check(count == 48, "missing registered packed A8 cases");
        for (const auto k : {256U, 768U, 2560U})
            for (const auto m : {1U, 3U, 4U, 5U, 16U, 64U}) {
                test_rot_lut<4>(k, m, rng);
                test_rot_lut<6>(k, m, rng);
            }
        std::printf("PASS %u dense packed A8 and 36 rot-lut cases\n", count);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
