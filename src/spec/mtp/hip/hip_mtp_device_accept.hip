#include <hip/hip_runtime.h>

#include "strix/spec/mtp/hip_mtp_device_accept.hpp"
#include "hip_mtp_window_graph.hpp"
#include "strix/cohort_step_plan.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_check.hpp"
#include "strix/core/hip_greedy_output.hpp"
#include "strix/host_phase_timing.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace strix {
namespace {

constexpr std::size_t max_stops = 16U;

struct AcceptArgs {
    std::uint64_t position, epoch;
    const std::uint32_t* resident_drafts;
    std::uint32_t drafts[hip_greedy_rows_max];
    std::uint32_t stops[max_stops];
    std::uint32_t pending, draft_count, stop_count, rows, budget;
};

struct AcceptRows {
    const AcceptArgs& args;
    const HipGreedyRowsReply* target;

    struct Pair { std::uint32_t first, second; };

    __host__ __device__ Pair operator()(std::size_t row) const {
        // The bonus row has a target reply and no corresponding draft word.
        const auto* drafts = args.resident_drafts ? args.resident_drafts : args.drafts;
        return {row < args.draft_count ? drafts[row] : 0U,target[row].token};
    }
};

__device__ __forceinline__ spec::MtpContinuationPacket accept_lane(
    const AcceptArgs& args, const HipGreedyRowsReply* replies,
    const GdnRowSpanControl* gdn) {
    return spec::plan_device_window_packet(args.position, args.epoch, args.pending, args.draft_count,
        args.rows, args.budget, gdn ? *gdn : GdnRowSpanControl{}, AcceptRows{args, replies},
        spec::DeviceWindowStops{args.stops, args.stop_count});
}

__global__ void mtp_accept_greedy_window(const AcceptArgs* args, const HipGreedyRowsReply* replies,
    const GdnRowSpanControl* gdn, spec::MtpContinuationPacket* result) {
    *result = accept_lane(*args, replies, gdn);
}

struct CohortAcceptLane {
    AcceptArgs args;
    const HipGreedyRowsReply* replies;
    const GdnRowSpanControl* gdn;
};

__global__ void mtp_accept_greedy_cohort(const CohortAcceptLane* lanes, std::uint32_t count,
    spec::DeviceWindowAcceptPlan* results) {
    const auto lane = threadIdx.x + blockIdx.x * blockDim.x;
    if (lane >= count) return;
    const auto& input = lanes[lane];
    results[lane] = accept_lane(input.args, input.replies, input.gdn).plan;
}

} // namespace

struct HipMtpDeviceAccept::Impl {
    hipStream_t transfer = nullptr;
    hipEvent_t produced = nullptr, transferred = nullptr;
    spec::MtpContinuationPacket* device = nullptr;
    spec::MtpContinuationPacket* host = nullptr;
    AcceptArgs* host_args = nullptr;
    const AcceptArgs* device_args = nullptr;
    bool queued = false, joined = false;

    ~Impl() {
        if (joined && queued) (void)hipEventSynchronize(transferred);
        if (transfer) (void)hipStreamSynchronize(transfer);
        if (transferred) (void)hipEventDestroy(transferred);
        if (produced) (void)hipEventDestroy(produced);
        if (transfer) (void)hipStreamDestroy(transfer);
        if (host_args) (void)hipHostFree(host_args);
        if (host) (void)hipHostFree(host);
        if (device) (void)hipFree(device);
    }
};

bool hip_mtp_device_accept_enabled() {
    static const bool enabled = envcfg::flag("STRIX_MTP_DEVICE_ACCEPT",
        spec::mtp_deferred_default_on(spec::MtpRotaryInput::yarn()), EnvFlagMatch::exact);
    return enabled;
}

bool hip_mtp_cohort_accept_enabled() {
    static const bool enabled = envcfg::flag("STRIX_MTP_COHORT_ACCEPT", false, EnvFlagMatch::exact);
    return enabled;
}

struct HipMtpCohortAccept::Impl {
    CohortAcceptLane* mapped = nullptr;
    const CohortAcceptLane* device_lanes = nullptr;
    spec::DeviceWindowAcceptPlan* device_results = nullptr;
    spec::DeviceWindowAcceptPlan* host_results = nullptr;
    hipStream_t stream = nullptr;
    std::uint32_t count = 0, staged = 0, previous_width = 0;
    bool submitted = false;
    HipMtpWindowGraph graph;

    ~Impl() {
        if (host_results) (void)hipHostFree(host_results);
        if (device_results) (void)hipFree(device_results);
        if (mapped) (void)hipHostFree(mapped);
    }

    void submit() {
        static const bool replay = envcfg::flag("STRIX_MTP_COHORT_ACCEPT_GRAPH", false, EnvFlagMatch::exact);
        static const bool trace = envcfg::flag("STRIX_COHORT_TRACE_STEPS", false, EnvFlagMatch::exact);
        const auto work = [&] {
            constexpr std::uint32_t block = 64U;
            hipLaunchKernelGGL(mtp_accept_greedy_cohort, dim3((count + block - 1U) / block),
                dim3(block), 0, stream, device_lanes, count, device_results);
            hip_check(hipGetLastError(), "MTP cohort acceptance kernel");
            hip_check(hipMemcpyAsync(host_results, device_results, count * sizeof(*device_results),
                hipMemcpyDeviceToHost, stream), "MTP cohort acceptance readback");
        };
        // The graph takes no per-lane scalar inputs. Each invocation refreshes
        // the mapped descriptor array before launching the fixed two-node slice.
        spec::MtpWindowGraphKey key{};
        key.rows = count;
        key.bindings = {reinterpret_cast<std::uintptr_t>(device_lanes),
            reinterpret_cast<std::uintptr_t>(device_results), reinterpret_cast<std::uintptr_t>(host_results),
            reinterpret_cast<std::uintptr_t>(stream)};
        const spec::MtpWindowFrontier frontier{};
        const auto action = replay && previous_width == count ? graph.action(key, frontier)
            : spec::MtpWindowGraphAction::eager;
        previous_width = count;
        submitted = true; // also fence partial submission on failure
        const char* mode = "eager";
        if (action == spec::MtpWindowGraphAction::replay) {
            graph.launch(stream);
            mode = "replay";
        } else if (action == spec::MtpWindowGraphAction::capture && graph.record(key, frontier, stream, work)) {
            graph.launch(stream);
            mode = "capture";
        } else {
            work();
            if (action == spec::MtpWindowGraphAction::capture) mode = "capture-decline";
        }
        if (trace) std::fprintf(stderr, "mtp cohort accept: lanes=%u slice=%s\n", count, mode);
    }
};

bool HipMtpCohortAccept::fits(std::size_t lanes) noexcept {
    return lanes >= 2U && lanes <= kCohortOperatorMaxRows;
}

HipMtpCohortAccept::HipMtpCohortAccept() : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    void* mapped = nullptr;
    hip_check(hipHostMalloc(&mapped, kCohortOperatorMaxRows * sizeof(*p.mapped),
        hipHostMallocMapped | hipHostMallocCoherent), "MTP cohort acceptance descriptors");
    p.mapped = static_cast<CohortAcceptLane*>(mapped);
    void* device_lanes = nullptr;
    hip_check(hipHostGetDevicePointer(&device_lanes, p.mapped, 0), "MTP cohort acceptance descriptor view");
    p.device_lanes = static_cast<const CohortAcceptLane*>(device_lanes);
    const auto bytes = kCohortOperatorMaxRows * sizeof(*p.device_results);
    void* device_results = nullptr;
    hip_check(hipMalloc(&device_results, bytes), "MTP cohort acceptance device plans");
    p.device_results = static_cast<spec::DeviceWindowAcceptPlan*>(device_results);
    void* host_results = nullptr;
    hip_check(hipHostMalloc(&host_results, bytes, hipHostMallocDefault), "MTP cohort acceptance host plans");
    p.host_results = static_cast<spec::DeviceWindowAcceptPlan*>(host_results);
}

HipMtpCohortAccept::~HipMtpCohortAccept() { cancel(); }

void HipMtpCohortAccept::begin(std::size_t lanes, void* stream) {
    auto& p = *impl_;
    if (p.stream || !stream || !fits(lanes))
        throw std::invalid_argument("MTP cohort acceptance needs a fresh bounded pass");
    p.stream = static_cast<hipStream_t>(stream);
    p.count = static_cast<std::uint32_t>(lanes);
}

void HipMtpCohortAccept::enqueue_lane(std::size_t index, const HipGreedyRowsReply* replies, const GdnRowSpanControl* gdn,
    void* stream, std::uint64_t position, std::uint32_t pending, std::span<const std::uint32_t> drafts,
    std::uint32_t rows, std::uint32_t budget, std::span<const std::uint32_t> stops) {
    auto& p = *impl_;
    if (!p.stream || p.stream != stream || index != p.staged || p.staged >= p.count ||
        !replies || rows == 0U || rows > hip_greedy_rows_max ||
        budget == 0U || !HipMtpDeviceAccept::fits(drafts.size(), stops.size()))
        throw std::invalid_argument("MTP cohort acceptance lane is outside its verification pass");
    void* device_replies = nullptr;
    hip_check(hipHostGetDevicePointer(&device_replies, const_cast<HipGreedyRowsReply*>(replies), 0),
        "MTP cohort acceptance mapped greedy replies");
    auto& lane = p.mapped[p.staged];
    lane = {};
    lane.replies = static_cast<const HipGreedyRowsReply*>(device_replies);
    lane.gdn = gdn;
    lane.args.position = position;
    lane.args.pending = pending;
    lane.args.rows = rows;
    lane.args.budget = budget;
    lane.args.draft_count = static_cast<std::uint32_t>(drafts.size());
    lane.args.stop_count = static_cast<std::uint32_t>(stops.size());
    std::copy(drafts.begin(), drafts.end(), lane.args.drafts);
    std::copy(stops.begin(), stops.end(), lane.args.stops);
    if (++p.staged == p.count) p.submit();
}

std::span<const spec::DeviceWindowAcceptPlan> HipMtpCohortAccept::completed() const {
    const auto& p = *impl_;
    if (!p.submitted) throw std::logic_error("MTP cohort acceptance did not submit every lane");
    return {p.host_results, p.count};
}

HipMtpDeviceSeed HipMtpCohortAccept::seed(std::size_t lane, std::uint32_t keep) {
    const auto plans = completed();
    if (lane >= plans.size()) throw std::invalid_argument("MTP cohort acceptance seed is outside its pass");
    const auto& plan = plans[lane];
    if (!spec::can_use_device_window_seed(plan, keep)) return {};
    HipMtpDeviceSeed result;
    result.input = {shared_from_this(), &impl_->device_results[lane].next_input};
    result.position = plan.next_position;
    result.token = plan.next_input;
    return result;
}

void HipMtpCohortAccept::release() noexcept {
    auto& p = *impl_;
    p.stream = nullptr;
    p.count = p.staged = 0U;
    p.submitted = false;
}

void HipMtpCohortAccept::cancel() noexcept {
    if (impl_->submitted) (void)hipStreamSynchronize(impl_->stream);
    release();
}

HipMtpDeviceAccept::HipMtpDeviceAccept() : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    hip_check(hipStreamCreateWithFlags(&p.transfer, hipStreamNonBlocking), "MTP acceptance transfer stream");
    hip_check(hipEventCreateWithFlags(&p.produced, hipEventDisableTiming), "MTP acceptance producer event");
    hip_check(hipEventCreateWithFlags(&p.transferred, hipEventDisableTiming), "MTP acceptance transfer event");
    void* device = nullptr;
    hip_check(hipMalloc(&device, sizeof(*p.device)), "MTP acceptance device plan");
    p.device = static_cast<spec::MtpContinuationPacket*>(device);
    void* host = nullptr;
    hip_check(hipHostMalloc(&host, sizeof(*p.host), hipHostMallocDefault), "MTP acceptance pinned plan");
    p.host = static_cast<spec::MtpContinuationPacket*>(host);
    void* args = nullptr;
    hip_check(hipHostMalloc(&args, sizeof(AcceptArgs), hipHostMallocMapped | hipHostMallocCoherent),
        "MTP acceptance mapped inputs");
    p.host_args = static_cast<AcceptArgs*>(args);
    void* device_args = nullptr;
    hip_check(hipHostGetDevicePointer(&device_args, args, 0), "MTP acceptance input view");
    p.device_args = static_cast<const AcceptArgs*>(device_args);
}

HipMtpDeviceAccept::~HipMtpDeviceAccept() = default;

bool HipMtpDeviceAccept::fits(std::size_t drafts, std::size_t stops) noexcept {
    return drafts < hip_greedy_rows_max && stops <= max_stops;
}

void HipMtpDeviceAccept::enqueue(const HipGreedyRowsReply* replies, const GdnRowSpanControl* gdn,
    void* stream, std::uint64_t position, std::uint32_t pending, std::span<const std::uint32_t> drafts,
    std::uint32_t rows, std::uint32_t budget, std::span<const std::uint32_t> stops, std::uint64_t epoch) {
    enqueue_impl(replies,gdn,stream,position,pending,drafts,nullptr,static_cast<std::uint32_t>(drafts.size()),
        rows,budget,stops,epoch);
}
void HipMtpDeviceAccept::enqueue_resident(const HipGreedyRowsReply* replies,const GdnRowSpanControl* gdn,
    void* stream,std::uint64_t position,std::uint32_t pending,const std::uint32_t* drafts,std::uint32_t count,
    std::uint32_t rows,std::uint32_t budget,std::span<const std::uint32_t> stops, std::uint64_t epoch) {
    if(!drafts) throw std::invalid_argument("MTP resident acceptance needs device proposals");
    enqueue_impl(replies,gdn,stream,position,pending,{},drafts,count,rows,budget,stops,epoch);
}
void HipMtpDeviceAccept::enqueue_impl(const HipGreedyRowsReply* replies,const GdnRowSpanControl* gdn,
    void* stream,std::uint64_t position,std::uint32_t pending,std::span<const std::uint32_t> drafts,
    const std::uint32_t* resident,std::uint32_t count,std::uint32_t rows,std::uint32_t budget,
    std::span<const std::uint32_t> stops, std::uint64_t epoch) {
    auto& p = *impl_;
    if (p.queued || !replies || !stream || rows == 0U || rows > hip_greedy_rows_max ||
        budget == 0U || !fits(count, stops.size()) || (!resident && count!=drafts.size()))
        throw std::invalid_argument("MTP device acceptance requires a fresh bounded greedy window");
    auto& args = *p.host_args;
    args = {};
    args.position = position;
    args.epoch = epoch;
    args.pending = pending;
    args.rows = rows;
    args.budget = budget;
    args.resident_drafts = resident;
    args.draft_count = count;
    args.stop_count = static_cast<std::uint32_t>(stops.size());
    std::copy(drafts.begin(), drafts.end(), args.drafts);
    std::copy(stops.begin(), stops.end(), args.stops);
    void* device_replies = nullptr;
    hip_check(hipHostGetDevicePointer(&device_replies, const_cast<HipGreedyRowsReply*>(replies), 0),
        "MTP acceptance mapped greedy replies");
    const auto work = static_cast<hipStream_t>(stream);
    try {
        hipLaunchKernelGGL(mtp_accept_greedy_window, dim3(1), dim3(1), 0, work, p.device_args,
            static_cast<const HipGreedyRowsReply*>(device_replies), gdn, p.device);
        hip_check(hipGetLastError(), "MTP acceptance kernel");
        p.joined = resident && !epoch;
        const auto readback = p.joined ? work : p.transfer;
        if (!p.joined) {
            hip_check(hipEventRecord(p.produced, work), "record MTP acceptance production");
            hip_check(hipStreamWaitEvent(readback, p.produced, 0), "wait for MTP acceptance production");
        }
        hip_check(hipMemcpyAsync(p.host, p.device, sizeof(*p.host), hipMemcpyDeviceToHost, readback),
            "transfer MTP acceptance plan");
        hip_check(hipEventRecord(p.transferred, readback), "record MTP acceptance transfer");
        p.queued = true;
        if (epoch) host_phase_mark("7a MTP epoch D2H submitted");
    } catch (...) {
        // A submission failure before the producer event was recorded can
        // still leave the kernel reading args and the verifier's buffers.
        (void)hipStreamSynchronize(work);
        (void)hipStreamSynchronize(p.transfer);
        throw;
    }
}

bool HipMtpDeviceAccept::ready_for_reuse() {
    auto& p = *impl_;
    if (!p.queued) return true;
    const auto status = hipEventQuery(p.transferred);
    if (status == hipErrorNotReady) return false;
    hip_check(status, "retire unreferenced MTP continuation packet");
    p.queued = false;
    return true;
}

void HipMtpDeviceAccept::wait_for_packet(void* stream, void* target_event) const {
    const auto event = target_event ? static_cast<hipEvent_t>(target_event) : impl_->produced;
    hip_check(hipStreamWaitEvent(static_cast<hipStream_t>(stream), event, 0),
        "wait for MTP continuation packet");
}

const spec::DeviceWindowAcceptPlan& HipMtpDeviceAccept::collect() { return collect_packet().plan; }

const spec::MtpContinuationPacket& HipMtpDeviceAccept::collect_packet() {
    auto& p = *impl_;
    if (!p.queued) throw std::logic_error("MTP device acceptance has no pending plan");
    if (!p.joined) hip_check(hipEventSynchronize(p.transferred), "complete MTP acceptance transfer");
    p.queued = false;
    return *p.host;
}

HipMtpDeviceSeed HipMtpDeviceAccept::seed(std::uint32_t keep) {
    const auto& p = *impl_;
    if (p.queued || !spec::can_use_device_window_seed(p.host->plan, keep)) return {};
    HipMtpDeviceSeed out;
    out.input = {shared_from_this(), &p.device->plan.next_input};
    out.position = p.host->plan.next_position;
    out.token = p.host->plan.next_input;
    return out;
}

HipMtpDeviceSeed HipMtpDeviceAccept::continuation(spec::MtpContinuationPacket expected,
    std::uint32_t keep, bool check_bank) {
    if (!impl_->queued || !expected.epoch) throw std::logic_error("MTP continuation requires pending epoch feedback");
    HipMtpDeviceSeed out;
    out.feedback = shared_from_this();
    out.expected = expected;
    out.check_bank = check_bank;
    if (spec::can_use_device_window_seed(expected.plan, keep)) {
        out.packet = {out.feedback, impl_->device};
        out.position = expected.plan.next_position;
        out.token = expected.plan.next_input;
    }
    return out;
}

void HipMtpDeviceSeed::collect_feedback() const {
    if (!feedback) return;
    if (!spec::mtp_continuation_agrees(feedback->collect_packet(), expected, check_bank))
        throw std::logic_error("MTP epoch feedback disagrees with the committed frontier");
    host_phase_mark("8 MTP epoch D2H collected");
}

} // namespace strix
