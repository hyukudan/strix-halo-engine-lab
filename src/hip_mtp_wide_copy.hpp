#pragma once

#include "strix/hip_check.hpp"
#include "strix/core/hip_greedy_output.hpp"
#include "strix/hip_known_prefix_window.hpp"
#include "strix/hip_launch_context.hpp"
#include "strix/spec/mtp/hip_mtp_greedy_runtime.hpp"
#include "strix/spec/mtp/hip_mtp_target_hidden.hpp"
#include "strix/spec/mtp/hip_mtp_window_verifier.hpp"
#include "spec/wide_copy_cycle.hpp"

namespace strix::decode_cli {

struct HipWideCopyBackend {
    using Owner = HipKnownPrefixWindow;
    using Target = HipMtpTargetHidden;
    using GreedyRuntime = HipMtpGreedyRuntime;
    using Ticket = HipMtpTargetHiddenTicket;
    using Result = HipMtpGreedyCycleResult;
    using DeviceView = MtpDeviceView;
    using GreedyReply = HipGreedyRowsReply;

    static constexpr auto greedy_rows_max = hip_greedy_rows_max;
    static constexpr auto greedy_rows_scratch_bytes = hip_greedy_rows_scratch_bytes;
    static constexpr auto enqueue_greedy_rows = enqueue_hip_greedy_rows;
    static constexpr auto execution_stream = hip_execution_stream;

    static std::byte* allocate_device(std::size_t bytes, const char* description) {
        std::byte* ptr = nullptr;
        hip_check(hipMalloc(reinterpret_cast<void**>(&ptr), bytes), description);
        return ptr;
    }
    static GreedyReply* allocate_replies(std::uint32_t rows) {
        GreedyReply* ptr = nullptr;
        hip_check(hipHostMalloc(reinterpret_cast<void**>(&ptr), sizeof(GreedyReply) * rows,
                                hipHostMallocMapped | hipHostMallocCoherent), "MTP wide greedy replies");
        return ptr;
    }
    static void free_device(std::byte* ptr) noexcept { (void)hipFree(ptr); }
    static void free_replies(GreedyReply* ptr) noexcept { (void)hipHostFree(ptr); }
    static void synchronize_device(const char* description) { hip_check(hipDeviceSynchronize(), description); }
    static void synchronize_stream(void* stream, const char* description) {
        hip_check(hipStreamSynchronize(static_cast<hipStream_t>(stream)), description);
    }
    static void download(void* dst, const void* src, std::size_t bytes, const char* description) {
        hip_check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), description);
    }
    static void copy_device(void* dst, const void* src, std::size_t bytes, void* stream, const char* description) {
        hip_check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, static_cast<hipStream_t>(stream)), description);
    }
};

using MtpWideCopyCycle = spec::MtpWideCopyCycle<HipWideCopyBackend>;

}  // namespace strix::decode_cli
