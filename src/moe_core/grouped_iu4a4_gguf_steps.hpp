#pragma once
// Resident step table of a streamed rot layer (grouped_iu4a4_csr.hpp, stream_image) built from stored GGUF expert banks, for
// a model whose recipe has no calibrated smoothing fold (the loader of the Qwen images does the same with its folds in
// hip_moe_w4a4_images.cpp). Host, setup only: each expert's rows are dequantised by the format's reference arithmetic
// (strix::ggml_dequant) and rotated, and only the steps of build_matrix under the policy's weight rule are computed
// (build_steps: no codes; the pass encodes them from the stored experts at these steps, bitwise the resident build). The
// device form of the same table is grouped_iu4a4_csr::hip::enqueue_stream_gguf_steps (no host copy of the experts).
#include "moe_core/grouped_iu4a4_csr.hpp"
#include "strix/ggml_dequant.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace strix::moe_core::grouped_iu4a4_csr {

// Fetches the bytes of expert e of matrix m (0 gate, 1 up, 2 down) in the stored layout (rows of one output, row_bytes
// each) into dst; may be called from several threads.
template <class Fetch>
[[nodiscard]] inline std::vector<float> step_table_from_gguf(const Fetch& fetch, std::uint32_t gate_up_type, std::uint32_t down_type,
                                                             unsigned experts, unsigned hidden, unsigned inter, bool down,
                                                             rot::WeightRule rule) {
    std::vector<float> steps(step_table_floats(experts, hidden, inter, down));
    const std::size_t gu_steps = grouped_iu4_g64::rot_step_count(hidden, 2U * inter);
    const std::size_t dn_steps = grouped_iu4_g64::rot_step_count(inter, hidden);
    const std::size_t gu_row = ggml_dequant::row_bytes(gate_up_type, hidden), dn_row = ggml_dequant::row_bytes(down_type, inter);
    std::atomic<unsigned> next{0};
    std::exception_ptr failure;
    std::mutex failure_mutex;
    const auto loop = [&] {
        try {
            std::vector<std::byte> raw;
            std::vector<float> w[3];
            const auto dequant = [&](unsigned m, unsigned e, unsigned k, unsigned n, std::size_t row_bytes, std::uint32_t type) {
                raw.resize(std::size_t{n} * row_bytes);
                fetch(m, e, std::span<std::byte>(raw.data(), raw.size()));
                w[m].resize(std::size_t{k} * n);
                for (unsigned c = 0; c < n; ++c)
                    ggml_dequant::dequantize_row(type, std::span<const std::byte>(raw.data() + std::size_t{c} * row_bytes, row_bytes),
                                                 std::span<float>(w[m].data() + std::size_t{c} * k, k));
            };
            for (unsigned e = next.fetch_add(1U); e < experts; e = next.fetch_add(1U)) {
                dequant(0U, e, hidden, inter, gu_row, gate_up_type);
                dequant(1U, e, hidden, inter, gu_row, gate_up_type);
                build_steps([&](unsigned r, float* out) {
                    const float* from = (r < inter ? w[0].data() : w[1].data()) + std::size_t{r < inter ? r : r - inter} * hidden;
                    std::copy_n(from, hidden, out);
                }, hidden, 2U * inter, inter, rule, steps.data() + std::size_t{e} * gu_steps);
                if (!down) continue;
                dequant(2U, e, inter, hidden, dn_row, down_type);
                build_steps([&](unsigned r, float* out) { std::copy_n(w[2].data() + std::size_t{r} * inter, inter, out); }, inter, hidden,
                            0U, rule, steps.data() + std::size_t{experts} * gu_steps + std::size_t{e} * dn_steps);
            }
        } catch (...) {
            const std::lock_guard lock(failure_mutex);
            if (!failure) failure = std::current_exception();
            next.store(experts);
        }
    };
    const unsigned threads = std::clamp(std::thread::hardware_concurrency(), 1U, 32U);
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(loop);
    loop();
    for (auto& t : pool) t.join();
    if (failure) std::rethrow_exception(failure);
    return steps;
}

}  // namespace strix::moe_core::grouped_iu4a4_csr
