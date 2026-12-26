#pragma once

#include "strix/linux_direct_gpu_stream_uapi.h"
#include <chrono>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <span>
#include <stdexcept>

// Additive single-ioctl batched step extension (userspace-side definition kept outside
// linux_direct_gpu_stream_uapi.h so the pinned kernel UAPI header stays byte-for-byte
// identical until the driver tree adds SGU_CAP_BATCH_STEP / SGU_IOC_STEP).
#ifndef SGU_CAP_BATCH_STEP
#define SGU_CAP_BATCH_STEP 512U
#define SGU_STEP_MAX_OPS 8U
#define SGU_STEP_OP_RETIRE 1U
#define SGU_STEP_OP_PREPARE_SLOT 2U
#define SGU_STEP_OP_SUBMIT 3U

struct sgu_step_op {
    __u32 op;
    __u32 direction;
    __u32 slot;
    __u32 terminal_bytes;
    __aligned_u64 handle;
    __aligned_u64 sequence;
    __aligned_u64 pool_offset;
    __aligned_u64 payload_bytes;
    __aligned_u64 flags;
    __u32 result;
    __u32 queued_frames;
    __aligned_u64 reserved;
};

struct sgu_step {
    struct sgu_fence fence;
    __u32 count;
    __u32 completed;
    __u32 flags;
    __u32 reserved;
    struct sgu_step_op ops[SGU_STEP_MAX_OPS];
};
#define SGU_IOC_STEP _IOWR(0xb7, 0x52, struct sgu_step)
#endif

namespace strix::transport {

struct GpuQueueSyscall { int result = -1; int error = 0; };
struct GpuQueueIo {
    std::shared_ptr<void> lifetime;
    std::function<GpuQueueSyscall(unsigned long, void*)> ioctl_call;
    std::function<void()> require_current;
    // Optional until GROUP_RESET is used. Never accept an unowned numeric FD.
    std::function<int()> native_descriptor{};
    // Optional: the same ioctl on the privately owned FD without the per-call
    // fstat/fcntl identity checks (the route preflight still runs). Required by
    // GpuQueueExpected::lean, which uses it between session transitions only.
    std::function<GpuQueueSyscall(unsigned long, void*)> ioctl_owned{};
};
// Opens one nonblocking, close-on-exec character-device FD. The preflight must
// verify the deliberately provisioned gpu_direct route/module before opening.
// No probing of an unknown stock/copied-mode stream, reset or mode switching.
[[nodiscard]] GpuQueueIo open_linux_gpu_queue(const std::string& path,
    std::function<void()> require_provisioned_route);

// Who builds and checks the last (terminal) frame of every operation. Fixed for
// the queue's lifetime: the kernel refuses to re-prepare a slot with other flags.
//  application: legacy profile. The GPU producer writes its own terminal record
//    (1..4096 bytes) into the DMA-BUF terminal slot and the consumer checks it.
//  kernel_header: SGU_PREPARE_TERMINAL_HEADER (driver patch 0016). TX sends a
//    kernel-built 64-byte sgu_terminal_header; RX lands it in kernel memory and
//    validates epoch, sequence, payload size, frame count and slot before EVENT
//    reports completion. Requires SGU_CAP_TERMINAL_HEADER on this kernel, the
//    same mode on the peer (agreed in the session HELLO) and matching sequences.
enum class GpuQueueTerminal : std::uint32_t { application = 0, kernel_header = 1 };
struct GpuQueueExpected {
    std::array<std::uint8_t, 16> local{}, peer{};
    std::uint32_t ring_frames = 0, depth = 0;
    GpuQueueTerminal terminal = GpuQueueTerminal::application;
    // Lean hot path: FD and pool identity are validated on session transitions
    // (open, QUERY/QUEUE, IMPORT, ARM, STATS, STOP, RELEASE, RECOVER, group
    // reset), not around every PREPARE/SUBMIT/EVENT/RETIRE; EVENT is skipped
    // while no submitted operation is incomplete. Operation identity, fences and
    // every EVENT field are checked exactly as before. Between transitions the
    // FD and pool identity are still re-verified: at most `identity_interval`
    // after the last check (on the next hot operation), and before any hot
    // ioctl error other than EAGAIN/EINTR is reported, so a replaced descriptor
    // is named as such rather than as a driver failure.
    bool lean = false;
    std::chrono::milliseconds identity_interval{100};
};
// EVENT reported SGU_FRAME_ERROR_TERMINAL: the peer's kernel-built terminal did
// not match this operation (epoch, sequence, size, frame count or slot), or a
// payload frame landed in the terminal slot. The queue is failed; only STOP,
// RELEASE or RECOVER with a strictly newer epoch are allowed afterwards.
struct GpuQueueTerminalMismatch final : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct GpuQueuePool {
    sgu_buffer tx{}, rx{};
    std::shared_ptr<void> lifetime;
    std::function<void()> require_current;
    // Must cover EVERY GPU stream using either exported allocation. A controller
    // STOP is not a GPU completion witness. False/exception retains all owners.
    std::function<bool()> gpu_quiescent;
};
struct GpuQueueOperation {
    std::uint64_t epoch = 0, import_generation = 0, handle = 0, sequence = 0;
    std::uint64_t payload_bytes = 0, pool_offset = 0;
    std::uint32_t direction = 0, slot = 0, terminal_bytes = 0;
    bool operator==(const GpuQueueOperation&) const = default;
};
struct GpuQueueCompletion {
    GpuQueueOperation operation;
    std::uint64_t controller_monotonic_ns = 0;
};

// Reusable experimental engine-side adapter for the project-owned QUEUE ABI.
// Serialized caller; 2..8 concurrent operations PER direction. It does not
// implement the old C1 RX_REPOST semantics or grant production qualification.
// GPU and authenticated peer-credit checks are intentionally separate from
// EVENT. A boolean supplied by an untrusted receipt is not a native proof.
struct GpuQueueResetResult {
    bool success = false;
    bool may_have_reset = false; // ioctl attempted: a lost reply is ambiguous
    int error = 0;
};
// Ordered batch of per-link slot transitions for single-ioctl SGU_IOC_STEP execution
// (with automatic fallback to individual RETIRE / PREPARE_SLOT / SUBMIT ioctls when
// the kernel driver does not advertise SGU_CAP_BATCH_STEP or batching is disabled).
struct GpuQueueStepItem {
    enum class Kind : std::uint8_t { retire = 0, prepare_and_submit = 1 };
    Kind kind = Kind::retire;
    GpuQueueOperation retire_op{};
    std::uint32_t direction = 0, slot = 0, terminal_bytes = 0;
    std::uint64_t sequence = 0, payload_bytes = 0;
    bool gpu_produced = false;
};
struct GpuQueueStepBatch {
    std::array<GpuQueueStepItem, SGU_STEP_MAX_OPS> items{};
    std::uint32_t count = 0;
    std::uint32_t ioctl_ops = 0;

    void push_retire(const GpuQueueOperation& op) {
        if (count >= SGU_STEP_MAX_OPS || ioctl_ops + 1U > SGU_STEP_MAX_OPS)
            throw std::invalid_argument("GPU queue step batch exceeds SGU_STEP_MAX_OPS");
        GpuQueueStepItem item{};
        item.kind = GpuQueueStepItem::Kind::retire;
        item.retire_op = op;
        items[count++] = item;
        ioctl_ops += 1U;
    }
    void push_prepare_submit(std::uint32_t direction, std::uint32_t slot, std::uint64_t sequence,
                             std::uint64_t payload_bytes, std::uint32_t terminal_bytes,
                             bool produced = false) {
        if (count >= SGU_STEP_MAX_OPS || ioctl_ops + 2U > SGU_STEP_MAX_OPS)
            throw std::invalid_argument("GPU queue step batch exceeds SGU_STEP_MAX_OPS");
        GpuQueueStepItem item{};
        item.kind = GpuQueueStepItem::Kind::prepare_and_submit;
        item.direction = direction;
        item.slot = slot;
        item.sequence = sequence;
        item.payload_bytes = payload_bytes;
        item.terminal_bytes = terminal_bytes;
        item.gpu_produced = produced;
        items[count++] = item;
        ioctl_ops += 2U;
    }
};
struct GpuQueueStepResult {
    std::array<GpuQueueOperation, SGU_STEP_MAX_OPS> operations{};
    std::uint32_t prepared_count = 0;
    bool used_batch_ioctl = false;
};
class LinuxGpuQueue final {
public:
    LinuxGpuQueue(GpuQueueIo, GpuQueueExpected);
    ~LinuxGpuQueue();
    LinuxGpuQueue(const LinuxGpuQueue&) = delete;
    LinuxGpuQueue& operator=(const LinuxGpuQueue&) = delete;
    [[nodiscard]] const sgu_query& observation() const noexcept;
    [[nodiscard]] const sgu_fence& binding() const noexcept;
    [[nodiscard]] std::uint32_t depth() const noexcept;
    [[nodiscard]] std::uint64_t slot_capacity() const noexcept;
    [[nodiscard]] std::uint64_t terminal_offset(std::uint32_t slot) const;
    [[nodiscard]] GpuQueueTerminal terminal() const noexcept;
    // terminal_bytes every PREPARE must use: SGU_TERMINAL_HEADER_BYTES in
    // kernel_header mode, 0 (caller-chosen 1..4096) in application mode.
    [[nodiscard]] std::uint32_t required_terminal_bytes() const noexcept;
    // True when SGU_IOC_QUEUE advertised SGU_CAP_BATCH_STEP (1-ioctl SGU_IOC_STEP).
    [[nodiscard]] bool batch_step_supported() const noexcept;
    void import_pool(GpuQueuePool, std::uint64_t epoch, std::uint64_t pool_identity);
    void arm();
    [[nodiscard]] GpuQueueOperation prepare(std::uint32_t direction, std::uint32_t slot,
        std::uint64_t sequence, std::uint64_t payload_bytes, std::uint32_t terminal_bytes);
    // False means bounded caller may retry this SAME operation after progress.
    // Only EAGAIN is retryable. EINTR on a mutating ioctl is ambiguous and fails.
    void gpu_produced(const GpuQueueOperation&);
    [[nodiscard]] bool submit(const GpuQueueOperation&);
    // Executes an ordered batch of RETIRE and PREPARE_SLOT+SUBMIT items. Uses one
    // SGU_IOC_STEP ioctl when allow_batch_ioctl && batch_step_supported() && ioctl_ops >= 2,
    // otherwise executes the exact equivalent individual ioctl sequence. On EAGAIN
    // during any SUBMIT, commits any completed prefix, invokes on_eagain(), and retries
    // the remaining suffix.
    [[nodiscard]] GpuQueueStepResult execute_step(const GpuQueueStepBatch& batch,
        const std::function<void()>& on_eagain, bool allow_batch_ioctl = true);
    [[nodiscard]] std::optional<GpuQueueCompletion> poll();
    // Call after actual GPU producer/consumer work or authenticated peer credit.
    // Direction and exact epoch/import/handle/geometry are checked independently.
    void gpu_consumed(const GpuQueueOperation&);
    // Direct's TX slot is reusable once the local controller has read it.
    // This does not acknowledge remote delivery, GPU consumption or commit.
    void tx_dma_complete(const GpuQueueOperation&);
    // Sessions with peer credit call this only after authenticating the credit.
    void peer_consumed(const GpuQueueOperation&);
    void retire(const GpuQueueOperation&);
    [[nodiscard]] sgu_stats stats();
    void invalidate() noexcept;
    [[nodiscard]] bool failed() const noexcept;
    [[nodiscard]] bool stop() noexcept;
    [[nodiscard]] bool release() noexcept;
    // Caller coordinates peers externally. RECOVER never resets unrelated NHI
    // users. New IMPORT must use an epoch strictly greater than the old epoch.
    [[nodiscard]] bool recover() noexcept;
    // All callers/peers must stop at a shared completed-window boundary. Every
    // member has to be stopped, retired and independently GPU-quiescent. This
    // executes ONE local controller reset, never a distributed rollback. All
    // attempted members become failed until RECOVER + strictly newer IMPORT.
    // NETWORK explicitly allows the local domain's USB4NET down/up outage;
    // the caller must use a control channel independent of that controller.
    [[nodiscard]] static GpuQueueResetResult reset_controller_group(
        std::span<LinuxGpuQueue* const> members, bool include_network = false) noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace strix::transport
