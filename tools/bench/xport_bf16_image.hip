// No-model pack / widen / in-place round fixture. Compile standalone with hipcc, no model assets.
#include "xport/pair_exchange_adapter_hip.hpp"
#include <array>
#include <bit>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(std::size_t n) { check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Buffer() { (void)hipFree(p); }
};
void run(std::size_t n) {
    using namespace strix::xport;
    const std::array<float, 8> values{0.0F, -0.0F, 1.00390625F, 1.01171875F, -2.01F, 1e-30F, 1000.5F, -1.00390625F};
    std::vector<float> input(n), expected(n), actual(n + 8, -999.0F);
    for (std::size_t i = 0; i < n; ++i) input[i] = values[i % values.size()];
    std::vector<std::byte> packed(n * 2);
    if (!pack_exchange(ExchangeFormat::bf16, input, packed)) throw std::runtime_error("host pack");
    widen_exchange(ExchangeFormat::bf16, packed, expected);
    Buffer<float> x(n), y(n + 8);
    Buffer<std::byte> wire(n * 2);
    hip::PackedInvalidCounter invalid(true);
    check(hipMemcpy(x.p, input.data(), n * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(y.p, actual.data(), actual.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hip::enqueue_pack(ExchangeFormat::bf16, nullptr, {wire.p, x.p, n, invalid.device(), {}}));
    check(hip::enqueue_widen<ExchangeFormat::bf16>(nullptr, wire.p, y.p + 4, n));
    check(hipDeviceSynchronize());
    check(hipMemcpy(actual.data(), y.p, actual.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (*invalid.host()) throw std::runtime_error("unexpected invalid count");
    for (std::size_t i = 0; i < n; ++i)
        if (std::bit_cast<unsigned>(actual[i + 4]) != std::bit_cast<unsigned>(expected[i])) throw std::runtime_error("widen bits");
    for (std::size_t i = 0; i < 4; ++i)
        if (actual[i] != -999.0F || actual[n + 4 + i] != -999.0F) throw std::runtime_error("stray store");
    // In-place local round of the interior [4, n + 4) of a guarded buffer: widen(pack(x)) bit for bit, guards intact.
    std::vector<float> rounded(n + 8, -999.0F);
    for (std::size_t i = 0; i < n; ++i) rounded[i + 4] = input[i];
    check(hipMemcpy(y.p, rounded.data(), rounded.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hip::enqueue_round<ExchangeFormat::bf16>(nullptr, y.p + 4, n, invalid.device()));
    check(hipDeviceSynchronize());
    check(hipMemcpy(rounded.data(), y.p, rounded.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (*invalid.host()) throw std::runtime_error("unexpected round invalid count");
    for (std::size_t i = 0; i < n; ++i)
        if (std::bit_cast<unsigned>(rounded[i + 4]) != std::bit_cast<unsigned>(expected[i])) throw std::runtime_error("round bits");
    for (std::size_t i = 0; i < 4; ++i)
        if (rounded[i] != -999.0F || rounded[n + 4 + i] != -999.0F) throw std::runtime_error("round stray store");
    std::printf("BF16 image elements=%zu bytes=%zu PASS (pack/widen/round bits and guards)\n", n, n * 2);
}
// A finite overflow in the local term is counted like the pack counts it.
void overflow() {
    using namespace strix::xport;
    Buffer<float> x(4);
    const std::array<float, 4> big{3.4e38F, 1.0F, 2.0F, 3.0F};
    check(hipMemcpy(x.p, big.data(), sizeof(big), hipMemcpyHostToDevice));
    hip::PackedInvalidCounter invalid(true);
    check(hip::enqueue_round<ExchangeFormat::bf16>(nullptr, x.p, 4, invalid.device()));
    check(hipDeviceSynchronize());
    if (*invalid.host() == 0U) throw std::runtime_error("round overflow not counted");
    std::printf("BF16 round overflow counted PASS\n");
}
}
int main() try {
    for (std::size_t n : {std::size_t{4}, std::size_t{260}, std::size_t{4096}, std::size_t{2048} * 4096}) run(n);
    overflow();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "BF16 image FAIL: %s\n", e.what());
    return 1;
}
