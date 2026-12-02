#pragma once

#include "core/lowprec_resident_projection.hpp"

#include "core/resident_greedy.hpp"
#include "serve/resident_head.hpp"
#include "strix/logit_rows.hpp"
#if defined(__HIPCC__)
#include "core/fma_bf16_rows.hpp"
#include "core/hip_screened_head.hpp"
#else
#include "cuda/core/dense/bf16_rows.hpp"
#include "cuda/core/head_screened.cuh"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strix::test {

inline void tensor_projection_fixture(lowprec::TensorWeight format, device::native::Stream stream,
                                      bool activation8 = false,
                                      lowprec::TensorSchedule schedule = lowprec::TensorSchedule::incumbent,
                                      unsigned k = 1152U, bool candidate = false, bool local_split = false) {
    namespace lp = lowprec;
    namespace rp = lp::resident_projection;
    namespace gpu = device::native;
    constexpr unsigned n = 71U, pitch = 76U;
    const unsigned m = activation8 ? lp::kTensorW8A8MaxRows + 1U : 65U;
    constexpr float canary = -999.0F, cap = 4.0F;
    const auto weight_for_row = [](unsigned col) {
        return static_cast<float>(static_cast<int>(col % 3U) - 1) *
            static_cast<float>(1U << ((col / 3U) % 3U)) * 0.5F;
    };
    const bool tiled_candidate = lp::tensor_hip_tiled_w6(schedule);
    const bool varied = schedule == lp::TensorSchedule::w6_attention_output || tiled_candidate;
    const auto group_weight = [](unsigned j) {
        return static_cast<float>(static_cast<int>(j % 7U) - 3) * ((j / 32U) % 2U == 0U ? 0.5F : 1.0F);
    };
    float varied_dot = 0.0F;
    if (varied)
        for (unsigned j = 0U; j < k; ++j) varied_dot += group_weight(j) * static_cast<float>(1U + j % 4U);
    const auto weight_for_cell = [&](unsigned col, unsigned j) {
        const auto w = weight_for_row(col);
        if (varied) return w * group_weight(j);
        if (format != lp::TensorWeight::e4m3_row || activation8) return w;
        // E4M3 values 448, -224, 28 and -2^-9 with a power-of-two row scale.
        constexpr std::array values{448.0F, -224.0F, 28.0F, -0.001953125F};
        return (w / 512.0F) * values[j % values.size()];
    };
    std::vector<weight::Byte> source(std::size_t{n} * k * 2U);
    for (unsigned col = 0U; col < n; ++col) {
        for (unsigned j = 0U; j < k; ++j) {
            const auto bits = weight::scalar_float::bf16_encode(weight_for_cell(col, j));
            const auto offset = (std::size_t{col} * k + j) * 2U;
            source[offset] = static_cast<weight::Byte>(bits & 0xffU);
            source[offset + 1U] = static_cast<weight::Byte>(bits >> 8U);
        }
    }
    const weight::Slice slice{weight::memory_source(source), {0U, source.size()}};
    auto device = rp::Device::current();
    if (!lp::tensor_projection_capability(format, device.caps, k)) return;
    // On CUDA this makes nine output tiles enough for the CTA-local reducer.
    // W6 output has a fixed split; for FP8 the planner gives nine tiles four-way K.
    if (local_split) device.units = 8U;
    auto image = rp::Image::load(format, device, slice, n, k, stream, activation8, schedule, std::nullopt, candidate);
    const auto a8 = lp::tensor_w8a8_activation(format, device.caps, k);
    const bool native = candidate && a8 == lp::TensorActivation::e4m3_row;
    const bool automatic_fp8 = lp::tensor_cuda_fp8_attention(format, schedule, device.caps, k);
    if (image->activation(16U) != (native ? a8 : lp::TensorActivation::bf16) ||
        image->activation(17U) != (native || automatic_fp8 || activation8 ? a8 : lp::TensorActivation::bf16))
        throw std::runtime_error("tensor projection selected the wrong activation format");
    if (schedule == lp::TensorSchedule::w6_attention_output) {
        const auto small_splits = k % 128U == 0U ? 4U : 1U;
        if (image->splits(16U) != small_splits || image->splits(17U) != (candidate ? small_splits : 1U))
            throw std::runtime_error("packed output fixture bound the wrong live split-K plan");
    } else if (tiled_candidate) {
        const auto splits = schedule == lp::TensorSchedule::w6_draft_split_k4 && k % 128U == 0U ? 4U : 1U;
        if (image->matrix().storage != lp::w6::kTiledStorage || image->splits(1U) != splits ||
            image->splits(64U) != splits)
            throw std::runtime_error("tiled W6 fixture bound the wrong layout or split-K plan");
    } else if (k >= 1024U && device.units > 3U && image->splits() <= 1U) {
        throw std::runtime_error("tensor projection fixture did not bind split-K");
    }
    rp::WorkspaceShape shape;
    const unsigned max_projection_rows = candidate || automatic_fp8 ? std::min(m, lp::kTensorProjectionMaxRows) : m;
    image->include_workspace(shape, max_projection_rows);
    const rp::Image* other_image = image.get();
#if defined(__HIPCC__)
    std::unique_ptr<rp::Image> narrow_image;
    const bool tiled = image->matrix().storage == lp::w6::kTiledStorage;
    if (tiled_candidate) {
        constexpr unsigned narrow_outputs = 11U;
        weight::Slice narrow_source;
        if (!weight::subslice(slice, {0U, std::size_t{narrow_outputs} * k * 2U}, narrow_source))
            throw std::runtime_error("could not slice the tiled W6 panel tail fixture");
        narrow_image = rp::Image::load(format, device, narrow_source, narrow_outputs, k, stream, false, schedule);
        other_image = narrow_image.get();
    }
    const std::array<const rp::Image*, 2U> images{image.get(), other_image};
    rp::Image::include_group_workspace(shape, max_projection_rows, images);
#endif
    if (automatic_fp8 && !native) {
        const auto narrow_plan = lp::row_weight_plan(16U, n, k, image->splits());
        if (shape.activations != std::size_t{16U} * k || shape.a8_scales != lp::kTensorProjectionMaxRows ||
            shape.partials != narrow_plan.scratch_bytes / sizeof(float))
            throw std::runtime_error("FP8 attention wide workspace should reserve only narrow partials");
    }
    rp::Workspace work(shape);
    std::vector<float> input(std::size_t{m} * k), output(std::size_t{m} * pitch);
    std::vector<float> raw_output(output.size());
    for (unsigned row = 0U; row < m; ++row) {
        const unsigned amplitude = candidate && activation8 ? 1U << (row % 4U) : row % 13U;
        const float base = static_cast<float>(amplitude) / 2048.0F;
        for (unsigned j = 0U; j < k; ++j)
            input[std::size_t{row} * k + j] = varied ? base * static_cast<float>(1U + j % 4U) :
                activation8 && j % 4U == 1U ? -base * 0.25F : base;
    }
    const gpu::Buffer<float> x(input.size()), y(output.size());
    gpu::copy(x.data(), input.data(), input.size() * sizeof(float), gpu::host_to_device, stream);
    gpu::synchronize(stream);
    for (const unsigned rows : {1U, 9U, 16U, 17U, 32U, 33U, 64U, 65U,
                                lp::kTensorW8A8MaxRows, lp::kTensorW8A8MaxRows + 1U}) {
        if (rows > m) continue;
        for (const auto epilogue : {lp::TensorEpilogue::raw, lp::TensorEpilogue::bf16, lp::TensorEpilogue::bf16_softcap}) {
            std::ranges::fill(output, canary);
            gpu::copy(y.data(), output.data(), output.size() * sizeof(float), gpu::host_to_device, stream);
            gpu::check(image->project(x.data(), rows, y.data(), pitch, epilogue, work, stream, cap),
                       "run tensor projection fixture");
            gpu::copy(output.data(), y.data(), output.size() * sizeof(float), gpu::device_to_host, stream);
            gpu::synchronize(stream);
            for (unsigned row = 0U; row < m; ++row) {
                for (unsigned col = 0U; col < pitch; ++col) {
                    const auto cell = std::size_t{row} * pitch + col;
                    const auto value = output[cell];
                    if (row >= rows || col >= n) {
                        if (value != canary) throw std::runtime_error("tensor projection wrote outside live scores");
                        continue;
                    }
                    if (epilogue != lp::TensorEpilogue::raw) {
                        // The raw pass checks the analytic dot. FP32 rounding of the scales can move
                        // the dot across a BF16 midpoint, so round the actual FP32 result here.
                        namespace scalar = weight::scalar_float;
                        const float rounded = scalar::bf16_round(raw_output[cell]);
                        if (epilogue == lp::TensorEpilogue::bf16) {
                            if (scalar::f2u(value) != scalar::f2u(rounded))
                                throw std::runtime_error("incorrect tensor projection BF16 rounding");
                        } else if (!(std::fabs(value - cap * std::tanh(rounded / cap)) < 1e-5F)) {
                            throw std::runtime_error("incorrect tensor projection softcap");
                        }
                        continue;
                    }
                    const float base = input[std::size_t{row} * k];
                    // RN-even maps -0.25 * 127 to -32. In E4M3, -112 is exact.
                    const float quarter = image->activation(rows) == lp::TensorActivation::int8_row
                        ? -32.0F / 127.0F : -0.25F;
                    const float weight = weight_for_row(col);
                    const float weight_sum = weight_for_cell(col, 0U) + weight_for_cell(col, 1U) +
                                             weight_for_cell(col, 2U) + weight_for_cell(col, 3U);
                    const float expected = activation8 ? base * static_cast<float>(k / 4U) * weight * (3.0F + quarter)
                                         : varied      ? base * varied_dot * weight
                                                       : base * static_cast<float>(k / 4U) * weight_sum;
                    if (!(std::fabs(value - expected) < 1e-5F))
                        throw std::runtime_error("incorrect tensor projection FP32 dot");
                    raw_output[cell] = value;
                }
            }
        }
    }
    if (!candidate && !automatic_fp8 && !tiled_candidate) return;
    // Exercise the arithmetic order with cancellation and values that do not
    // lie on the BF16 or E4M3 grids. Reuse the same workspace across widths.
    std::uint32_t seed = 0xffc2472cU;
    for (auto& value : input) {
        seed = seed * 1664525U + 1013904223U;
        value = static_cast<float>(static_cast<int>(seed >> 14U) - 131072) / 131072.0F;
    }
    gpu::copy(x.data(), input.data(), input.size() * sizeof(float), gpu::host_to_device, stream);
    const bool width_banded = automatic_fp8 && !native;
    const auto reference_index = [width_banded](unsigned rows) {
        return width_banded && rows <= lp::kTensorW8A16MaxRows ? 1U : 0U;
    };
    std::array<std::vector<float>, 2U> references;
    for (const auto rows : {64U, 16U, 1U, 32U, 8U, 32U, 64U, 1U}) {
        gpu::check(image->project(x.data(), rows, y.data(), pitch, lp::TensorEpilogue::raw, work, stream),
                   "run attention projection width replay");
        gpu::copy(output.data(), y.data(), std::size_t{rows} * pitch * sizeof(float), gpu::device_to_host, stream);
        gpu::synchronize(stream);
        auto& reference_rows = references[reference_index(rows)];
        if (reference_rows.empty()) {
            reference_rows = output;
            continue;
        }
        for (unsigned row = 0U; row < rows; ++row) {
            const auto offset = static_cast<std::ptrdiff_t>(row) * pitch;
            const auto reference = reference_rows.begin() + offset;
            if (!std::equal(reference, reference + n, output.begin() + offset, [](float a, float b) {
                return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
            })) throw std::runtime_error("attention projection replay changed bits with M");
        }
    }

    constexpr unsigned batch_rows = 8U;
#if defined(__HIPCC__)
    const unsigned group_rows = tiled ? lp::kTensorProjectionMaxRows : batch_rows;
#else
    constexpr unsigned group_rows = batch_rows;
#endif
    const unsigned other_outputs = other_image->outputs();
    const gpu::Buffer<float> other(std::size_t{group_rows} * other_outputs);
    const auto matrix = image->matrix();
    const std::array<core::ResidentRowProjection, 2U> projections{{
        {matrix, n, y.data()}, {other_image->matrix(), other_outputs, other.data()}}};
    const auto forward = [&] {
        gpu::check(rp::dispatch<2U>(x.data(), k, batch_rows, projections,
            [&](const weight::ResidentMatrixView& view) {
                return view.bytes.data() == matrix.bytes.data() ? image.get() : other_image;
            }, work, stream,
            [](std::span<const core::Bf16RowProjection>) { return core::row_transforms::invalid; }),
            "run grouped attention projection");
    };
    forward();
    gpu::BasicStepGraph<> graph;
    for (unsigned replay = 0U; replay < 2U; ++replay)
        if (!graph.try_launch_resident(stream, batch_rows, forward))
            throw std::runtime_error("could not capture grouped attention projections");
    std::vector<float> second(std::size_t{group_rows} * other_outputs);
    const auto check_group = [&](unsigned rows) {
        gpu::copy(output.data(), y.data(), std::size_t{rows} * n * sizeof(float), gpu::device_to_host, stream);
        gpu::copy(second.data(), other.data(), std::size_t{rows} * other_outputs * sizeof(float),
                  gpu::device_to_host, stream);
        gpu::synchronize(stream);
        const auto same_bits = [](float a, float b) {
            return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
        };
        for (unsigned row = 0U; row < rows; ++row) {
            const auto reference = references[reference_index(rows)].begin() + static_cast<std::ptrdiff_t>(row) * pitch;
            if (!std::equal(reference, reference + n, output.begin() + static_cast<std::ptrdiff_t>(row) * n, same_bits) ||
                !std::equal(reference, reference + other_outputs,
                            second.begin() + static_cast<std::ptrdiff_t>(row) * other_outputs, same_bits))
                throw std::runtime_error("grouped projection changed bits from independent replay");
        }
    };
    check_group(batch_rows);
#if defined(__HIPCC__)
    if (tiled) {
        for (const unsigned rows : {17U, 32U, 33U, 64U}) {
            const auto status = rp::Image::project_group(x.data(), 0U, rows, images, projections,
                lp::TensorEpilogue::raw, work, stream, rows);
            if (!status) throw std::runtime_error("tiled W6 wide group declined");
            gpu::check(*status, "run tiled W6 wide group");
            check_group(rows);
        }
    }
#endif
}

inline void projection_bench(std::string_view order, device::native::Stream stream, bool row_w8 = false) {
    namespace lp = lowprec;
    namespace rp = lp::resident_projection;
    namespace gpu = device::native;
    const bool smoke = order == "smoke";
    if (!smoke && order != "ab" && order != "ba")
        throw std::invalid_argument("--projection-bench expects smoke|ab|ba");

    struct Projection {
        unsigned inputs, outputs;
        lp::TensorWeight format;
        std::string_view name;
    };
    constexpr Projection projections[]{
        {2304U, 3072U, lp::TensorWeight::e4m3_row, "e4m3"},
        {3072U, 2304U, lp::TensorWeight::e4m3_row, "e4m3"},
        {3072U, 2304U, lp::TensorWeight::w6_group32, "w6"},
    };
    const auto device_caps = rp::Device::current();
    const unsigned banks = smoke ? 1U : 20U;
    const unsigned max_rows = smoke ? 1U : 64U;
    for (const auto& [inputs, outputs, format, name] : projections) {
        if (row_w8 && format != lp::TensorWeight::e4m3_row) continue;
        const auto cells = std::size_t{inputs} * outputs;
        const gpu::Buffer<std::uint16_t> bf16(cells * banks);
        const gpu::Buffer<float> x(std::size_t{max_rows} * inputs), y(std::size_t{max_rows} * outputs);
        std::vector<std::uint16_t> weights(cells);
        std::vector<float> activation(x.span().size());
        std::uint32_t seed = 0xffc2472cU;
        const auto value = [&] {
            seed = seed * 1664525U + 1013904223U;
            return static_cast<float>(static_cast<int>(seed >> 24U) - 128) / 128.0F;
        };
        for (auto& sample : activation) sample = value();
        gpu::copy(x.data(), activation.data(), activation.size() * sizeof(float), gpu::host_to_device, stream);

        rp::WorkspaceShape shape;
        std::vector<std::unique_ptr<rp::Image>> packed;
        const auto schedule = format == lp::TensorWeight::w6_group32 ? lp::TensorSchedule::w6_attention_output
                                                                    : lp::TensorSchedule::attention;
        for (unsigned bank = 0; bank < banks; ++bank) {
            for (auto& sample : weights) sample = weight::scalar_float::bf16_encode(value());
            const auto bytes = std::as_bytes(std::span<const std::uint16_t>(weights));
            gpu::copy(bf16.data() + bank * cells, weights.data(), bytes.size(), gpu::host_to_device, stream);
            const weight::Slice source{weight::memory_source(bytes), {0U, bytes.size()}};
            packed.push_back(rp::Image::load(format, device_caps, source, outputs, inputs, stream,
                                            false, schedule, std::nullopt, !row_w8));
            packed.back()->include_workspace(shape, max_rows);
            gpu::synchronize(stream);
        }
        rp::Workspace workspace(shape);
        for (const unsigned rows : {1U, 8U, 16U, 17U, 32U, 64U}) {
            if (rows > max_rows) break;
            if (!row_w8 && (rows == 16U || rows == 17U)) continue;
            for (const bool candidate : {order == "ba", order != "ba"}) {
                const auto enqueue = [&](unsigned bank) {
                    if (candidate) {
                        gpu::check(packed[bank]->project(x.data(), rows, y.data(), outputs, lp::TensorEpilogue::raw,
                                                         workspace, stream), "project packed weights");
                        return;
                    }
                    const core::Bf16RowProjection projection{bf16.data() + bank * cells, outputs, y.data()};
#if defined(__HIPCC__)
                    gpu::check(core::fma_rows::enqueue_bf16_rows(x.data(), inputs, rows, {&projection, 1U}, outputs,
                                                                stream), "project BF16 weights");
#else
                    gpu::check(cuda_core::enqueue_bf16_dense_rows(x.data(), inputs, rows, {&projection, 1U}, stream,
                        cuda_core::DenseArith::mma3, nullptr, nullptr, core::Bf16Operand::fp32, nullptr,
                        serve::ResidentDenseRows::packed), "project BF16 weights");
#endif
                };
                const auto sweep = [&] {
                    for (unsigned bank = 0; bank < banks; ++bank) enqueue(bank);
                    gpu::synchronize(stream);
                };
                gpu::clear(y.data(), y.span().size_bytes(), stream);
                sweep();
                if (smoke) {
                    std::vector<float> result(outputs);
                    gpu::copy(result.data(), y.data(), result.size() * sizeof(float), gpu::device_to_host, stream);
                    gpu::synchronize(stream);
                    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }) ||
                        std::none_of(result.begin(), result.end(), [](float v) { return v != 0.0F; }))
                        throw std::runtime_error("projection bench did not produce finite nonzero output");
                    continue;
                }
                const auto start = std::chrono::steady_clock::now();
                sweep();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                                  static_cast<double>(banks);
                std::printf("PROJECTION_BENCH format=%.*s k=%u n=%u rows=%u arm=%s us=%.2f\n", static_cast<int>(name.size()),
                            name.data(), inputs, outputs, rows, candidate ? "packed" : "bf16", us);
            }
        }
    }
    std::printf("PROJECTION_BENCH %s PASS\n", smoke ? "SMOKE" : order == "ab" ? "AB" : "BA");
}

inline void packed_head_fixture(lowprec::TensorWeight format, device::native::Stream stream, bool bench,
                                bool activation8 = false) {
    namespace lp = lowprec;
    namespace rp = lp::resident_projection;
    namespace gpu = device::native;
    namespace plan = core::screened_head_plan;
#if defined(__HIPCC__)
    using Screen = core::hip_screened_head::ResidentScreen;
#else
    using Screen = cuda::core::head_screened::ResidentScreen;
#endif
    constexpr unsigned max_lanes = 64U;
    constexpr float cap = 30.0F;
    const unsigned vocabulary = bench ? 200058U : plan::kCapacity + 1U;
    const unsigned width = bench ? 2304U : 256U;
    const auto pitch = static_cast<unsigned>(head::logit_row_pitch(vocabulary));
    const auto image = [&] {
        std::vector<std::uint16_t> source(std::size_t{vocabulary} * width);
        for (unsigned row = 0U; row < vocabulary; ++row) {
            auto* weights = source.data() + std::size_t{row} * width;
            if (row == 3U || row == 7U || row == 17U) {
                weights[width - 1U] = weight::scalar_float::bf16_encode(row == 17U ? -1.0F : 1.0F);
            } else if (bench) {
                for (unsigned k = 0U; k < width - 1U; ++k) {
                    const auto h = (row * 1597334677U) ^ (k * 3812015801U);
                    const int code = static_cast<int>((h ^ (h >> 16U)) % 15U) - 7;
                    weights[k] = weight::scalar_float::bf16_encode(static_cast<float>(code) / 4096.0F);
                }
            }
        }
        const auto bytes = std::as_bytes(std::span<const std::uint16_t>(source));
        const weight::Slice slice{weight::memory_source(bytes), {0U, bytes.size()}};
        return rp::Image::load(format, rp::Device::current(), slice, vocabulary, width, stream, activation8,
            format == lp::TensorWeight::w6_group32 ? lp::TensorSchedule::w6_decode : lp::TensorSchedule::incumbent);
    }();
    const Screen screen(serve::packed_candidate_rows(image->matrix(), format), vocabulary, width, cap, stream, max_lanes);
    if (!screen.usable()) throw std::runtime_error("packed head fixture did not build its screen");

    std::vector<float> input(std::size_t{max_lanes} * width);
    for (unsigned lane = 0U; lane < max_lanes; ++lane) {
        auto* row = input.data() + std::size_t{lane} * width;
        if (bench) {
            for (unsigned k = 0U; k < width - 1U; ++k)
                row[k] = (k % (lane + 2U) == 0U ? 1.0F : -1.0F) / 32.0F;
        }
        // In the small fixture lane 2 sends every row to the compactor,
        // overflowing its list and exercising full packed replay.
        row[width - 1U] = !bench && lane == 2U ? 0.0F : (lane % 2U == 0U ? 1.0F : -1.0F);
    }
    const gpu::Buffer<float> x(input.size()), y(std::size_t{max_lanes} * pitch);
    gpu::copy(x.data(), input.data(), input.size() * sizeof(float), gpu::host_to_device, stream);
    rp::WorkspaceShape shape;
    image->include_workspace(shape, max_lanes);
    rp::Workspace workspace(shape);
    core::ResidentGreedy full(max_lanes, vocabulary), screened(max_lanes, vocabulary);

    constexpr std::array fixture_widths{1U, 8U, 32U, max_lanes};
#if defined(__HIPCC__)
    std::array<unsigned, max_lanes> bench_widths;
    std::span<const unsigned> widths = fixture_widths;
    if (bench) {
        std::iota(bench_widths.begin(), bench_widths.end(), 1U);
        widths = bench_widths;
    }
    unsigned screen_win_prefix = 0U;
#else
    const auto& widths = fixture_widths;
#endif
    for (const unsigned lanes : widths) {
        const auto project = [&] {
            gpu::check(image->project(x.data(), lanes, y.data(), pitch, lp::TensorEpilogue::bf16_softcap,
                workspace, stream, cap), "run full packed head");
            full.enqueue_rows(y.span(), lanes, pitch, stream);
        };
        const auto shortlist = [&] {
#if defined(__HIPCC__)
            screened.enqueue_produced_rows(lanes, [&](HipGreedyRowsReply* replies) {
                return screen.enqueue_lanes(x.data(), lanes, width, replies, stream, true);
            });
#else
            screened.enqueue_produced_rows(lanes, [&](std::uint32_t* tokens) {
                return screen.enqueue(x.data(), cuda::core::head_argmax::EmitIndexOrNone{tokens}, stream, lanes, width);
            }, stream);
#endif
        };
        project();
        shortlist();
        gpu::synchronize(stream);
        for (unsigned lane = 0U; lane < lanes; ++lane) {
            const unsigned expected = !bench && lane == 2U ? 0U : (lane % 2U == 0U ? 3U : 17U);
            if (full.token(lane) != expected || screened.token(lane) != expected)
                throw std::runtime_error("packed head fixture disagrees on the selected row");
        }
        if (!bench) continue;
        const auto elapsed_us = [&](const auto& operation) {
#if defined(__HIPCC__)
            constexpr unsigned samples = 6U;
#else
            constexpr unsigned samples = 12U;
#endif
            const auto start = std::chrono::steady_clock::now();
            for (unsigned i = 0U; i < samples; ++i) operation();
            gpu::synchronize(stream);
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / samples;
        };
        const double a = elapsed_us(project);
        const double b = elapsed_us(shortlist);
        const double b2 = elapsed_us(shortlist);
        const double a2 = elapsed_us(project);
#if defined(__HIPCC__)
        if (lanes == screen_win_prefix + 1U && b < a && b2 < a2) ++screen_win_prefix;
#endif
        const auto name = image->matrix().storage.name;
        std::printf("packed-head %.*s lanes=%u full/screened/screened/full %.1f/%.1f/%.1f/%.1f us\n",
            static_cast<int>(name.size()), name.data(), lanes, a, b, b2, a2);
    }
#if defined(__HIPCC__)
    if (bench) std::printf("packed-head screen_win_prefix=%u max_lanes=%u\n", screen_win_prefix, max_lanes);
#endif
    std::puts("PACKED_HEAD PASS");
}

} // namespace strix::test
