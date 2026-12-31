// nvcc -std=c++20 -O3 --fmad=false -arch=sm_120a -Xptxas=-v -Iinclude -Isrc/cuda/core tests/magi2_cuda_block.cu
#include "strix/models/magi2/magi2_cuda_block.cuh"
#include <cstdio>
#include <vector>

using namespace strix::magi2;
using namespace strix::magi2::cuda_block;
using core::checked;
constexpr unsigned rows = 19, n = rows * 2, h = 512, m = 2048, experts = 3;

void require(bool ok) {
    if (!ok)
        throw std::runtime_error("MAGI-2 block mismatch");
}
struct Pool {
    std::vector<void *> allocations;
    template <class T> T *get(size_t count, const T *data = nullptr) {
        T *p;
        checked(cudaMalloc(&p, count * sizeof(T)));
        allocations.push_back(p);
        if (data)
            checked(cudaMemcpy(p, data, count * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~Pool() {
        for (auto p : allocations)
            cudaFree(p);
    }
};

struct Fixture : DeviceState::Binding {
    Head head{};
    unsigned calls = 0;
    void enqueue(Bytes, dit::Op, DeviceState &, cudaStream_t) override {}
    Head bind_head(Bytes, Bytes i, DeviceState &, cudaStream_t) override {
        require(i == calls++ % uma::heads);
        return head;
    }
};

struct Adapter {
    DeviceState state;
    cudaStream_t queue;
    cudaStream_t stream() const { return queue; }
    DeviceState embed(const dit::Evaluation&) { return state; }
    dit::Latents denoise_device(const dit::Evaluation&, DeviceState &d) {
        dit::Latents result;
        result.video.resize(d.elements);
        std::span<float> out(result.video);
        checked(cudaMemcpy(out.data(), d.hidden, out.size_bytes(), cudaMemcpyDeviceToHost));
        return result;
    }
};

int main() {
    core::admit_bf16();
    Pool pool;
    cudaStream_t stream;
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::vector<unsigned char> raw(experts * slot_bytes + 1);
    // One nonzero pair per output. Skip slot 1. Unequal high/low
    // nibbles exercise both orientations and both clamp directions.
    for (unsigned e : {0u, 2u}) {
        auto p = raw.data() + 1 + e * slot_bytes;
        std::fill_n(p + slot_offsets[1], span_bytes[1], 0x38);
        std::fill_n(p + slot_offsets[3], span_bytes[3], 0x38);
        for (unsigned i = 0; i < m; ++i) {
            p[i * h / 2] = e ? 0xA4 : 0x24;
            p[(i + m) * h / 2] = e ? 0xC2 : 0x42;
        }
        for (unsigned i = 0; i < h; ++i)
            p[slot_offsets[2] + i * m / 2] = 0x21;
    }
    std::vector<float> x(rows * h), weights(n);
    std::vector<unsigned> ids(n);
    for (unsigned r = 0; r < rows; ++r) {
        x[r * h] = float(int(r) - 9);
        x[r * h + 1] = 1;
        ids[2 * r] = r % 2 ? 2 : 0;
        ids[2 * r + 1] = 2 - ids[2 * r];
        weights[2 * r] = .25f;
        weights[2 * r + 1] = .75f;
    }
    float2 scales[experts] = {{1, 1}, {1, 1}, {1, 2}};
    auto landing = pool.get<unsigned char>(raw.size() + 32);
    auto source = pool.get<unsigned char>(raw.size(), raw.data());
    auto secondary = pool.get<float2>(experts, scales);
    auto input = pool.get<float>(x.size(), x.data());
    auto output = pool.get<float>(x.size());
    auto projection = pool.get<float>(rows * 2 * m);
    auto status = pool.get<unsigned>(1);
    Fixture f;
    f.head.groups = {rows,
                     2,
                     experts,
                     pool.get<unsigned>(n, ids.data()),
                     pool.get<float>(n, weights.data()),
                     pool.get<unsigned>(experts),
                     pool.get<unsigned>(experts + 1),
                     pool.get<unsigned>(n)};
    f.head.scratch = {n, pool.get<float>(n * 2 * m), pool.get<float>(n * m), pool.get<float>(n * h)};
    f.head.split = input;
    f.head.merged_input = output;
    core::Arena arena{landing + 1, raw.size() + 31};
    const unsigned char *slots = nullptr;
    for (unsigned e = 0; e < experts; ++e) {
        std::array<const void *, 4> planes{};
        for (unsigned i = 0; i < 4; ++i)
            planes[i] = source + 1 + e * slot_bytes + slot_offsets[i];
        auto landed = stage_slot(arena, planes, stream);
        if (!e) slots = landed;
        require(landed == slots + e * slot_bytes);
    }
    require(uintptr_t(slots) % 16 == 0);
    f.head.bank = {slots, secondary};
    core::dense<h>({slots, slots + slot_offsets[1], 1}, rows, 2 * m, input, projection, stream);
    DeviceState d{output, x.size(), status, f};
    Adapter adapter{d, stream};
    auto got = dit::evaluate({dit::Mode::t2i, x, {}, {}, 1.f, {}}, adapter).video;
    require(f.calls == moe_layers * uma::heads);
    std::vector<float> dense_out(rows * 2 * m);
    unsigned error;
    checked(cudaMemcpy(&error, status, sizeof(error), cudaMemcpyDeviceToHost));
    require(!error);
    checked(cudaMemcpy(dense_out.data(), projection, dense_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (unsigned r = 0; r < rows; ++r) {
        float t = x[r * h], expected = 0;
        for (unsigned j = 0; j < 2; ++j) {
            unsigned a = 2 * r + j;
            float v = ids[a] ? -t : t;
            float gate = std::min(v + 2, 7.f), up = std::clamp(2 * v + 1, -7.f, 7.f);
            float act = gate * (1.f / (1.f + std::exp(-1.702f * gate))) * (up + 1);
            expected += weights[a] * float(__nv_bfloat16(act)) * 1.5f * (ids[a] ? 2.f : 1.f);
        }
        for (unsigned i = 0; i < h; ++i)
            require(got[r * h + i] == expected);
        for (unsigned i = 0; i < 2 * m; ++i)
            require(dense_out[r * 2 * m + i] == (i < m ? t + 2 : 2 * t + 1));
    }
    checked(cudaMemsetAsync(output, 255, sizeof(float), stream));
    core::check_finite<<<core::blocks(x.size()), 256, 0, stream>>>(output, x.size(), status);
    checked(cudaStreamSynchronize(stream));
    checked(cudaMemcpy(&error, status, sizeof(error), cudaMemcpyDeviceToHost));
    require(error == 1);
    ids[0] = experts;
    f.head.groups.ids = pool.get<unsigned>(n, ids.data());
    checked(cudaMemsetAsync(status, 0, sizeof(unsigned), stream));
    run_block(dit::first_moe, d, stream);
    checked(cudaStreamSynchronize(stream));
    checked(cudaMemcpy(&error, status, sizeof(error), cudaMemcpyDeviceToHost));
    require(error == 2);
    checked(cudaStreamDestroy(stream));
    std::puts("PASS dense, grouped BF16, CPU reference, finite flag");
}
