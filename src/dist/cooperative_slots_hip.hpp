#pragma once

#include "moe_core/cooperative_ep_plan_hip.hpp"
#include "moe_core/grouped_dispatch.hpp"
#include "strix/device/runtime.hpp"
#include "strix/device/profiles.hpp"
#include "strix/device/topology.hpp"
#include "strix/hip/arch.hpp"
#include "strix/hip_check.hpp"

#include <atomic>

namespace strix::dist::coop {
namespace ep = moe_core::cooperative_ep;
namespace gd = moe_core::grouped_dispatch;
namespace dg = moe_core::device_grouped;

template<class T> using SlotBuffer = device::native::Buffer<T>;

// Project a device-resident subset of tiles. The transport owns the
// subsequent combine and selects the incumbent or resident schedule.
template<class Config>
struct SlotProjection {
    static constexpr unsigned k = Config::top_k, width = Config::hidden, experts = Config::experts;
    static constexpr unsigned assignments = max_rows * k;
    static_assert(width % 2U == 0 && max_rows <= gd::HipBackend::rows_per_tile);
    static_assert(std::is_same_v<typename Config::Combine, gd::Bf16Combine>);
    struct Part : Config {
        struct Combine {
            static hipError_t launch(const moe_core::grouped_rows::CombineArgs&, hipStream_t) { return hipSuccess; }
        };
    };
    using Bank = std::function<std::span<const gd::ExpertWeights>(unsigned)>;
    using Pretile = std::function<gd::SparsePretile(unsigned)>;

    static constexpr auto need = gd::workspace_requirement<Part>(max_rows);

    struct Work {
        SlotBuffer<std::uint16_t> image{need.bf16}, activation{need.activation};
        SlotBuffer<float> down{need.fp32}, scales{assignments};
        SlotBuffer<unsigned> rows{assignments}, order{assignments},
            ids{assignments}, begins{assignments}, count{1}, local{1}, failure{1};
        SlotBuffer<gd::TileRows> gate_tiles{assignments}, down_tiles{assignments};

        dg::Args args(unsigned n, const gd::ExpertWeights* bank, unsigned* error) {
            return {nullptr, nullptr, nullptr, n, k, experts, max_rows, bank,
                    {nullptr, nullptr, ids.data(), begins.data(), rows.data(), nullptr},
                    {scales.data(), order.data(), gate_tiles.data(), down_tiles.data(), count.data(), error, n * k},
                    {image.data(), down.data(), width, Config::intermediate}};
        }
        template<bool ResidentSchedule = false>
        void project(unsigned layer, const dg::Args& a, gd::SparsePretile pretile, hipStream_t stream) {
            const unsigned n = a.rows * k;
            gd::Workspace workspace{image.span(), down.span(), activation.span()};
            workspace.sparse_pretile = pretile;
            gd::DevicePlan plan{layer, a.rows, rows.span().first(n), order.span().first(n), scales.span().first(n),
                gate_tiles.span().first(n), down_tiles.span().first(n), count.data(), a.out.failure};
            namespace gm = moe_core::grouped_microscaled;
            const auto format = Config::format(layer);
            const bool wide = format == weight::microscaled::MatrixFormat::nvfp4 && pretile.format == format &&
                pretile.wide && pretile.gate_up && pretile.down && gm::register_wmma::sparse_device() &&
                !gd::wide_wmma_refusal<Part, gd::HipBackend>(a.rows, format, workspace);
            if constexpr (ResidentSchedule) {
                if (gm::register_wmma::sparse_device() &&
                    (format != weight::microscaled::MatrixFormat::nvfp4 || pretile.wide))
                    plan.schedule = gd::bind_pretile_schedule<Part>(gm::Schedule::sparse_decode, a.rows,
                        format, workspace, {}, false, false);
            } else if (wide) plan.schedule = gm::Schedule::pretile_m32;
            gd::detail::Visit visit{};
            // Inputs have already been encoded by the planner. The deferred
            // combine never reads the ordinary input/output spans.
            if (!gd::detail::preflight_visit<Part, gd::HipBackend>(plan, down.span(), down.span(), workspace, visit))
                throw std::invalid_argument("invalid cooperative grouped plan");
            visit.token_image_ready = true;
            if (format == weight::microscaled::MatrixFormat::nvfp4 &&
                (plan.schedule == gm::Schedule::short_wmma || gm::pretile_descriptor_rows(plan.schedule))) {
                if (pretile.format != format) throw std::invalid_argument("wrong cooperative pretile format");
                visit.gate_up.descriptor_experts = visit.down.descriptor_experts = ids.data();
                visit.gate_up.nvfp4_pretile = pretile.gate_up;
                visit.down.nvfp4_pretile = pretile.down;
            }
            hip_check(gd::detail::enqueue_visit<Part, gd::HipBackend>(plan, down.span(), down.span(),
                                                                       workspace, visit, stream));
        }
    };
};

template<class Config>
class CooperativeSlots final : public SlotHook {
    static constexpr unsigned k = Config::top_k, width = Config::hidden, experts = Config::experts;
    static constexpr unsigned assignments = max_rows * k;
    static constexpr unsigned token_bytes = width * 2U;
    static constexpr unsigned record_bytes = sizeof(ep::Assignment);
    using Work = typename SlotProjection<Config>::Work;
    using Bank = typename SlotProjection<Config>::Bank;
    using Pretile = typename SlotProjection<Config>::Pretile;
    SlotBuffer<gd::ExpertWeights> matrices_{Config::layers * experts};
    std::array<gd::SparsePretile, Config::layers> images_{};
    Work local_, helper_;
    SlotBuffer<float> partial_;
    WireMode mode_;
    unsigned extra_;
    WidthAdmission policy_;
    HipAsyncChannel channel_; // join progress before destroying replay storage

    void respond(Frame frame, const void* input, ProducerStage tx, hipStream_t stream) {
        const auto n = frame.rows, slots = frame.slots;
        const unsigned reply = reply_bytes_for(mode_, n, slots, width);
        if (frame.tag >= Config::layers || n > max_rows || slots > n * k || frame.mode != static_cast<unsigned>(mode_) ||
            frame.bytes != n * token_bytes + slots * record_bytes || frame.reply_bytes != reply)
            throw std::runtime_error("invalid cooperative expert frame");
        auto a = helper_.args(n, matrices_.data() + frame.tag * experts, helper_.failure.data());
        ep::install_window<<<1, 256, 0, stream>>>(a, static_cast<const std::uint16_t*>(input), slots, tx);
        hip_check(hipGetLastError());
        if (slots) helper_.project(frame.tag, a, images_[frame.tag], stream);
        if (slots && mode_ == WireMode::fast_int8_g256_reduce) {
            const unsigned elements = n * width;
            ep::reduce_partial_fp32_window<<<std::max(1U, (elements + 255U) / 256U), 256, 0, stream>>>(
                a, slots, partial_.data());
            hip_check(hipGetLastError());
            hip_check(xport::int8_g256_wire::enqueue_pack(
                partial_.data(), static_cast<std::uint32_t*>(tx.data), elements, stream));
            ep::publish_stage_window<<<1, 1, 0, stream>>>(tx);
            hip_check(hipGetLastError());
            return;
        }
        const unsigned elements = mode_ == WireMode::exact_slots ? slots * width : n * width;
        ep::return_window<<<std::max(1U, (elements + 255U) / 256U), 256, 0, stream>>>(a, slots, mode_, tx);
        hip_check(hipGetLastError());
    }
    HipAsyncChannel::Responder responder(bool replay) {
        return [this, replay](Frame frame, const void* input, ProducerStage tx, hipStream_t stream) {
            if (replay) replayed.fetch_add(1U, std::memory_order_relaxed);
            respond(frame, input, tx, stream);
        };
    }

public:
    // A conservative read-time prediction using the smallest native bank.
    // Measured per-width compute receipts can replace these estimates.
    static WidthAdmission calibrate(OpenedTransport& link, const device::Topology& topology, hipStream_t stream,
                                    std::uint64_t extra_slot_bytes = 0) {
        WidthAdmission result;
        result.link = measure_roundtrip(link, topology.local_rank, stream);
        double rate = topology.local().memory_gbytes_ps;
        if (!(rate > 0)) {
            int ordinal{};
            hipDeviceProp_t properties{};
            hip_check(hipGetDevice(&ordinal));
            hip_check(hipGetDeviceProperties(&properties, ordinal));
            const auto arch = hip::arch::base_name(properties.gcnArchName);
            const auto units = properties.multiProcessorCount > 0
                ? hip::arch::compute_units_from(arch, static_cast<unsigned>(properties.multiProcessorCount))
                : 0U;
            rate = device::describe_hip_profile(arch, units, properties.integrated != 0).memory_gbytes_ps;
        }
        double peer_rate{};
        link.host->exchange(std::as_bytes(std::span(&rate, 1)), std::as_writable_bytes(std::span(&peer_rate, 1)));
        if (topology.local_rank) std::swap(rate, peer_rate);
        if (!(rate > 0 && peer_rate > 0)) return result;
        namespace ms = weight::microscaled;
        constexpr auto bytes = []<ms::MatrixFormat Format>() {
            using Operand = ms::PackedOperand<Format>;
            return 2U * Config::intermediate * Operand::row_bytes(width) +
                   width * Operand::row_bytes(Config::intermediate);
        };
        std::uint64_t smallest = UINT64_MAX;
        for (unsigned layer = 0; layer < Config::layers; ++layer)
            smallest = std::min(smallest, Config::format(layer) == ms::MatrixFormat::nvfp4
                ? bytes.template operator()<ms::MatrixFormat::nvfp4>()
                : bytes.template operator()<ms::MatrixFormat::mxfp8>());
        result.predict(k, experts, {smallest, extra_slot_bytes}, rate, peer_rate);
        return result;
    }

    CooperativeSlots(OpenedTransport& link, unsigned rank, Bank bank, WidthAdmission policy,
                     WireMode mode = WireMode::exact_slots, SlotBalance balance = {}, Pretile pretile = {})
        : partial_(mode == WireMode::fast_int8_g256_reduce ? max_rows * width : 0U),
          mode_(mode), extra_(balance.extra()), policy_(policy),
          channel_(link, rank, std::max(max_rows * token_bytes + assignments * record_bytes, assignments * width * 4U)) {
        if (mode != WireMode::exact_slots && mode != WireMode::fast_bf16_reduce &&
            mode != WireMode::fast_int8_g256_reduce)
            throw std::invalid_argument("unknown cooperative wire mode");
        using Projection = typename Config::Projection;
        for (unsigned layer = 0; layer < Config::layers; ++layer) {
            auto weights = bank(layer);
            if (weights.size() != experts) throw std::invalid_argument("invalid cooperative bank size");
            for (const auto& w : weights) {
                constexpr unsigned inner = Config::intermediate;
                if (!gd::fits_tile<Config, gd::HipBackend>(layer, Projection::gate_up,
                        {w.gate_up, local_.image.data(), local_.down.data(), width, 2U * inner, 1U}) ||
                    !gd::fits_tile<Config, gd::HipBackend>(layer, Projection::down,
                        {w.down, local_.image.data(), local_.down.data(), inner, width, 1U}))
                    throw std::invalid_argument("incompatible cooperative bank");
            }
            if (pretile) images_[layer] = pretile(layer);
            hip_check(hipMemcpy(matrices_.data() + layer * experts, weights.data(), weights.size_bytes(),
                                hipMemcpyHostToDevice), "bind cooperative resident bank");
        }
        if (!rank) channel_.start(responder(true));
    }
    std::uint64_t visits = 0;
    std::atomic<std::uint64_t> replayed{0};
    [[nodiscard]] std::uint64_t split_visits() const noexcept {
        const auto local = replayed.load(std::memory_order_acquire);
        return visits > local ? visits - local : 0U;
    }
    void check() const { channel_.check(); }
    [[nodiscard]] bool admits_rows(unsigned rows) const override {
        if (!rows || rows > max_rows || !channel_.connected()) return false;
        const unsigned peer = rows * (k - local_experts(k, extra_));
        return policy_.admits_rows(rows, rows * token_bytes + peer * record_bytes,
                                   reply_bytes_for(mode_, rows, peer, width));
    }
    bool dispatch(unsigned layer, unsigned rows, const float* input, const unsigned* ids, const float* weights,
                  const unsigned* status, unsigned* failure, float* output, void* queue) override {
        if (!admits_rows(rows)) return false;
        if (layer >= Config::layers || !input || !ids || !weights || !status || !failure || !output)
            throw std::invalid_argument("invalid cooperative expert visit");
        const auto stream = static_cast<hipStream_t>(queue);
        auto a = local_.args(rows, matrices_.data() + layer * experts, failure);
        a.ids = ids;
        a.weights = weights;
        a.route_status = status;
        const auto job = channel_.reserve();
        ep::partition_window_experts_kernel<max_rows, k, experts><<<1, 256, 0, stream>>>(
            a, input, layer, extra_, mode_, local_.local.data(), job);
        hip_check(hipGetLastError());
        local_.project(layer, a, images_[layer], stream);
        channel_.acquire(job, stream);
        const moe_core::grouped_rows::CombineArgs combine{local_.down.data(), width, local_.order.data(),
            local_.scales.data(), rows, k, width, output, width, failure};
        ep::join_window<<<dim3((width + 255U) / 256U, rows), 256, 0, stream>>>(
            combine, local_.local.data(), failure, job.rx, mode_);
        hip_check(hipGetLastError());
        ++visits;
        return true;
    }
    void serve(hipStream_t stream) { channel_.serve(stream, responder(false)); }
    void stop() { channel_.stop(); channel_.check(); }
};

} // namespace strix::dist::coop
