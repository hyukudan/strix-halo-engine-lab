#include "strix/cuda/ds41_native_rows.cuh"
#include "strix/cuda/ds41_core.hpp"
#include "strix/cuda/ds41_attention.hpp"

#include "strix/core/chunked_dot.hpp"
#include <bit>
#include <cstring>

namespace d = strix::ds41;
namespace c = d::cuda;

void projection_rows() {
    namespace a = c::attn;
    constexpr unsigned rows = 128, width = 512, n = 8;
    std::vector<std::uint16_t> half(rows * width);
    for (unsigned i = 0; i < half.size(); ++i)
        half[i] = std::uint16_t((i % 2 ? 0x8000 : 0) | (0x2800 + 8 * (i % 217)));
    auto image = strix::weight::bf16_band::pack_half(half, rows, width);
    if (image.bytes.empty()) throw std::runtime_error("half admission");
    c::DeviceBuffer<std::uint16_t> raw;
    c::DeviceBuffer<std::uint8_t> band, kv(n * 288), idx(n * 68);
    c::DeviceBuffer<float> x, y(n * rows), norm;
    c::DeviceBuffer<std::uint64_t> pos;
    raw.upload(half);
    band.upload(image.bytes);
    half.back() |= 1U;
    if (!strix::weight::bf16_band::pack_half(half, rows, width).bytes.empty())
        throw std::runtime_error("inexact half admitted");
    std::vector<float> input(n * width);
    for (unsigned i = 0; i < input.size(); ++i) input[i] = float(int(i % 37) - 18) * 0.003F;
    x.upload(input);
    norm.upload(std::vector<float>(width, 1));
    pos.upload(std::vector<std::uint64_t>{0, 1, 2, 3, 4, 5, 6, 7});
    a::RopeFrequencies rope;
    a::CompressView cv{};
    cv.rows = n;
    cv.ratio = 1;
    cv.norm = cv.knorm = norm.get();
    cv.kv = x.get();
    cv.pos = pos.get();
    cv.rope = rope.table(a::RopeKind::compressed);
    cv.kv_cache = kv.get();
    cv.idx_cache = idx.get();
    a::F16RowsView v{};
    v.job_count = 1;
    v.rows = n;
    v.jobs[0] = {raw.get(), width, rows, x.get(), width, y.get(), rows};
    cv.wk = raw.get();
    a::enqueue_f16_rows(v, nullptr);
    a::enqueue_compress(cv, nullptr);
    const auto ref = y.download();
    const auto keys = idx.download();
    y.zero();
    idx.zero();
    cv.wk = v.jobs[0].weight = nullptr;
    cv.wk_band = v.jobs[0].band = band.get();
    a::enqueue_f16_rows(v, nullptr);
    a::enqueue_compress(cv, nullptr);
    if (idx.download() != keys || std::memcmp(ref.data(), y.download().data(), ref.size() * sizeof(float)))
        throw std::runtime_error("banded projection mismatch");
}

void checkpoint_rows(const char* path) {
    d::SafetensorsCheckpoint cp(path);
    for (auto name : {"head.weight", "layers.0.ffn.gate.weight", "aligner.w2.weight",
                      "layers.0.attn.wq_a.weight", "layers.0.attn.wq_b.weight", "layers.0.attn.wkv.weight",
                      "layers.0.attn.wo_a.weight", "layers.0.attn.wo_b.weight", "layers.0.ffn.shared_experts.w1.weight",
                      "layers.0.ffn.shared_experts.w2.weight", "layers.0.ffn.shared_experts.w3.weight", "layers.1.engram.wkv.weight"}) {
        const auto* t = cp.find(name);
        if (!t || t->shape.size() != 2) throw std::runtime_error(name);
        const auto rows = unsigned(t->shape[0]), width = unsigned(t->shape[1]);
        c::DeviceBuffer<float> out(rows);
        std::vector<float> expected(rows);
        if (t->dtype == "BF16") {
            std::vector<std::uint16_t> bits(t->bytes / 2);
            cp.read(*t, reinterpret_cast<std::uint8_t*>(bits.data()));
            c::NativeBand band(bits, rows, width);
            std::vector<float> x(width);
            for (unsigned i = 0; i < width; ++i) x[i] = (int(i % 37) - 18) * 0.001F;
            c::DeviceBuffer<float> input;
            input.upload(x);
            band.enqueue(input.get(), out.get(), nullptr);
            for (unsigned r = 0; r < rows; ++r)
                expected[r] = strix::core::lane_dot_of(
                    [&](std::size_t i) { return std::bit_cast<float>(unsigned(bits[std::size_t(r) * width + i]) << 16); },
                    [&](std::size_t i) { return x[i]; }, width);
        } else {
            const auto t8 = d::read_fp8_tensor(cp, std::string(name).substr(0, std::string(name).size() - 7), rows, width);
            c::NativePalette palette(t8);
            if (palette.view().raw) throw std::runtime_error("expected compressed native matrix");
            std::vector<std::int8_t> x(width);
            std::vector<float> scales(width / 32);
            for (unsigned i = 0; i < width; ++i) x[i] = std::int8_t(int(i % 255) - 127);
            for (unsigned i = 0; i < scales.size(); ++i) scales[i] = 0.0007F * (i + 1);
            c::DeviceBuffer<std::int8_t> dx;
            c::DeviceBuffer<float> ds;
            dx.upload(x);
            ds.upload(scales);
            palette.enqueue(dx.get(), ds.get(), out.get(), nullptr);
            for (unsigned r = 0; r < rows; ++r)
                expected[r] = d::product_fp8(t8.bytes.data() + r * width,
                    t8.bytes.data() + rows * width + (r / 32) * (width / 32), x.data(), scales.data(), width);
        }
        if (std::memcmp(expected.data(), out.download().data(), rows * 4)) throw std::runtime_error(name);
    }
}

int main(int argc, char** argv) {
    (void)c::select_device(0);
    projection_rows();
    if (argc == 2) checkpoint_rows(argv[1]);
    constexpr unsigned rows = 64, width = 2048;
    d::Fp8Tensor t{rows, width, std::vector<std::uint8_t>(d::fp8_tensor_bytes(rows, width), 124)};
    std::vector<std::int8_t> x(width);
    std::vector<float> scales(width / 32);
    for (unsigned i = 0; i < width; ++i) x[i] = std::int8_t(i % 255 - 127);
    for (unsigned i = 0; i < scales.size(); ++i) scales[i] = 0.0007F * (i + 1);
    c::DeviceBuffer<std::int8_t> dx;
    c::DeviceBuffer<float> ds, out(rows);
    dx.upload(x);
    ds.upload(scales);
    for (unsigned mode : {0U, 1U}) {
        for (unsigned i = 0; i < rows * width; ++i)
            t.bytes[i] = std::uint8_t((i & 135) | ((mode || i % 251 == 0 ? i % 15 : i % 7) << 3));
        c::NativePalette image(t);
        if (bool(image.view().raw) != bool(mode)) return 1;
        image.enqueue(dx.get(), ds.get(), out.get(), nullptr);
        const auto got = out.download();
        for (unsigned r = 0; r < rows; ++r) {
            const auto ref = d::product_fp8(t.bytes.data() + r * width,
                t.bytes.data() + rows * width + (r / 32) * (width / 32), x.data(), scales.data(), width);
            if (std::memcmp(&ref, &got[r], 4)) return 2;
        }
    }

    std::vector<std::uint16_t> bits(rows * width);
    std::vector<float> raw(bits.size()), input(width);
    for (unsigned i = 0; i < bits.size(); ++i) {
        bits[i] = std::uint16_t((i % 257 == 0 ? 80 : 118 + i % 10) * 128 + i % 128 + (i & 32768));
        raw[i] = std::bit_cast<float>(unsigned(bits[i]) << 16);
        input[i % width] = float(x[i % width]) * 0.001F;
    }
    const auto im = strix::weight::bf16_band::pack_matrix(bits, rows, width);
    c::DeviceBuffer<std::uint8_t> band;
    c::DeviceBuffer<float> weights, in, bias(rows), top(6);
    c::DeviceBuffer<unsigned> ids(6);
    band.upload(im.bytes);
    weights.upload(raw);
    in.upload(input);
    bias.zero();
    c::RouterView v;
    v.x = in.get();
    v.rows = 1;
    v.weight = {weights.get(), rows, width};
    v.bias = bias.get();
    v.scores = out.get();
    v.ids = ids.get();
    v.weights = top.get();
    c::enqueue_router(v, nullptr);
    const auto scores = out.download(), ref = top.download();
    const auto routes = ids.download();
    v.weight.data = nullptr;
    v.band = band.get();
    v.pitch = im.plan.pitch;
    c::enqueue_router(v, nullptr);
    if (routes != ids.download() || std::memcmp(scores.data(), out.download().data(), rows * 4) ||
        std::memcmp(ref.data(), top.download().data(), 24)) return 3;
}
