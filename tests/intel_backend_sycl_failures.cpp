// Exercises the actual backend.cpp SYCL branch with a host fault-injection double.
#include "intel/core/backend.hpp"
#include "intel/core/reference.hpp"
#include "strix/device/gate.hpp"
#include <sycl/sycl.hpp>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#ifdef _MSC_VER
#include <crtdbg.h>
#endif

namespace {
using namespace strix::intel;
namespace inject = sycl::test;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

struct Owner {
    Queue queue;
    Owner() { require(open_queue(0, &queue, nullptr) == Status::ok, "open test queue"); }
    ~Owner() { close_queue(queue); }
};

void async_failures() {
    {
        Owner owner;
        require(synchronize(owner.queue) == Status::ok, "healthy wait");
        inject::async_wait = true;
        require(synchronize(owner.queue) == Status::device_error, "async error translated");
        require(inject::missing_handler == 0, "explicit async handler installed");
        require(synchronize(owner.queue) == Status::device_error, "async failure stays sticky");
        inject::async_destroy = true;
    }
    require(inject::live == 0 && inject::delivered == 2 && inject::missing_handler == 0, "handler survives teardown");
}

void sync_failures() {
    Owner owner;
    void* p = &owner;
    require(allocate({}, MemoryKind::shared, 1, &p) == Status::invalid && p == nullptr, "invalid queue clears output");
    const MemoryKind kinds[]{MemoryKind::device, MemoryKind::shared, MemoryKind::host};
    const inject::Fault faults[]{inject::Fault::device_alloc, inject::Fault::shared_alloc, inject::Fault::host_alloc};
    for (std::size_t i = 0; i < 3; ++i) {
        inject::fault = faults[i];
        p = &owner;
        require(allocate(owner.queue, kinds[i], 1, &p) == Status::device_error && p == nullptr, "allocation throw clears output");
    }
    inject::fault = inject::Fault::none;
    inject::null_alloc = true;
    require(allocate(owner.queue, MemoryKind::device, 1, &p) == Status::device_error && p == nullptr, "null allocation");
    inject::null_alloc = false;
    require(allocate(owner.queue, MemoryKind::device, 1, &p) == Status::ok && p, "successful allocation");
    inject::fault = inject::Fault::release;
    require(release(owner.queue, p) == Status::device_error, "release throw translated");
    inject::fault = inject::Fault::copy;
    require(copy(owner.queue, p, p, 1) == Status::device_error, "copy throw translated");
    inject::fault = inject::Fault::wait;
    require(synchronize(owner.queue) == Status::device_error, "wait throw translated");
    std::uint8_t weights[136]{};
    std::int8_t codes[128]{};
    float deltas[4]{}, out = 0;
    dense::Q8A8View v{weights, codes, deltas, &out, 136, 0, 128, 1, 1, 128, 1, 0};
    inject::fault = inject::Fault::submit;
    require(enqueue_dense_q8a8(owner.queue, v) == Status::device_error, "submission throw translated");
    inject::fault = inject::Fault::none;
    require(copy(owner.queue, p, p, 1) == Status::ok && enqueue_dense_q8a8(owner.queue, v) == Status::ok &&
            synchronize(owner.queue) == Status::ok && release(owner.queue, p) == Status::ok, "healthy wrappers");
}

void open_failures() {
    Queue queue;
    Capabilities caps;
    caps.arch = "unchanged";
    caps.compute_units = 123;
    caps.global_bytes = 456;
    for (const auto fault : {inject::Fault::construct, inject::Fault::info}) {
        inject::fault = fault;
        require(open_queue(0, &queue, &caps) == Status::device_error, "open failure status");
        require(!queue.impl && inject::live == 0, "failed open retains no ownership");
        require(caps.arch == "unchanged" && caps.compute_units == 123 && caps.global_bytes == 456, "caps published atomically");
    }
    inject::fault = inject::Fault::none;
    require(open_queue(0, &queue, &caps) == Status::ok && inject::live == 1, "retry succeeds");
    void* original = queue.impl;
    require(open_queue(0, &queue, &caps) == Status::invalid && queue.impl == original && inject::live == 1, "reopen rejected");
    close_queue(queue);
    require(!queue.impl && inject::live == 0, "owner closes");
    close_queue(queue);
}

void missing_reference_device() {
    inject::have_device = false;
    const auto check = [](auto open) {
        bool declined = false;
        try { open(); }
        catch (const std::runtime_error& error) {
            declined = std::string_view(error.what()).find("no intel device is visible") != std::string_view::npos;
        }
        require(declined && inject::live == 0, "missing Level Zero device must refuse without owning a queue");
    };
    check([] { (void)open_reference(); });
    check([] { (void)open_routed_reference(LinearPolicy::xmx_fp16_f32_v1); });
}

void selected_reference_device() {
    using Facts = inject::DeviceInfo;
    const Facts main;
    const Facts second{"0000:04:00.0", 2};
    const Facts integrated{"0000:00:02.0", 3, 0x8086U, 0x64a0U};
    const Facts foreign{"0000:03:00.0", 1, 0x1234U};
    const Facts other_backend{"0000:03:00.0", 1, 0x8086U, 0xe200U, false};
    const auto select = [](std::vector<Facts> list, unsigned char uuid) {
        inject::devices = std::move(list);
        const auto count = inject::enumerations;
        const auto queues = inject::queues.size();
        const auto reference = open_reference();
        require(reference && inject::enumerations == count + 1 && inject::queues.size() == queues + 1,
                "selected device must come from one snapshot");
        require(inject::queues.back()->selected.uuid == uuid, "wrong physical device");
    };
    select({other_backend, foreign, integrated, second, main}, 1);
    select({main, second}, 1);
    select({Facts{"", 1}}, 1); // UUID only
    select({Facts{"0000:03:00.0", 0}}, 0); // PCI only

    inject::devices = {main, second};
    {
        auto options = reference_options({{}, "alternate", {}});
        options.gather_image_limit = 0;
        auto dense = open_reference(options);
        require(inject::queues.back()->selected.uuid == 2, "explicit selection overrides environment");
        std::array<std::uint8_t, 128 * 34> table{};
        std::array<float, 32> output{};
        bool refused = false;
        try { dense->gather({table.data(), 128, 32, 34}, 0, output); }
        catch (const std::length_error&) { refused = true; }
        require(refused && !inject::queues.back()->allocations, "declared budget must bound the reference");
        auto routed = open_routed_reference(LinearPolicy::reference, options);
        require(routed && inject::queues.back()->selected.uuid == 2, "routed reference uses the same device gate");
    }

    const auto deny = [](std::vector<Facts> list, std::string_view expected, ReferenceOptions options = {}) {
        inject::devices = std::move(list);
        const auto queues = inject::queues.size();
        bool refused = false;
        try { (void)open_reference(options); }
        catch (const std::runtime_error& error) {
            refused = std::string_view(error.what()).find(expected) != std::string_view::npos;
        }
        require(refused && !inject::live && inject::queues.size() == queues, "invalid binding must fail before queue creation");
    };
    deny({second}, "not visible");
    deny({main, main}, "ambiguous identity");
    deny({Facts{"0000:07:00.0", 1}}, "ambiguous identity");
    deny({Facts{"0000:03:00.0", 7}}, "ambiguous identity");
    deny({Facts{"", 0}}, "not visible");
    deny({Facts{"0000:03:00.0", 1, 0x8086U, 0x64a0U}}, "arch");
    deny({Facts{"0000:03:00.0", 1, 0x8086U, 0xe200U, true, false}}, "device USM");
    deny({Facts{"0000:05:00.0", 5}}, "excluded", reference_options({{}, "blocked", {}}));
    deny({other_backend, foreign}, "no intel device is visible");
    Queue raw;
    require(open_queue(0, &raw, nullptr) == Status::unsupported && !raw.impl, "foreign vendor in raw queue");
}

void failed_completion() {
    inject::execute = true;
    for (const bool unknown : {false, true}) {
        ReferenceOptions options;
        options.stats = std::make_shared<ReferenceStats>();
        auto reference = open_reference(options);
        const auto work = inject::queues.back();
        std::array<std::uint8_t, 34> packed{};
        std::array<float, 32> output{};
        if (unknown) inject::fault = inject::Fault::wait;
        else inject::async_wait = true;
        bool failed = false;
        try { reference->gather({packed.data(), 1, 32, 34}, 0, output); }
        catch (const std::runtime_error& error) {
            const std::string_view message(error.what());
            failed = message.starts_with("Intel reference completion: device_error") &&
                     message.find(unknown ? "wait threw" : "asynchronous error") != std::string_view::npos &&
                     message.find("injected SYCL failure") != std::string_view::npos;
        }
        reference.reset();
        inject::fault = inject::Fault::none;
        require(failed && work->waits == 2 && work->copies == 1 && work->kernels == 0, "cold upload failure");
        if (unknown) {
            require(work->pending.size() == 1 && work->completed == 0, "wait failed before progress");
            require(work->releases + 1 == work->allocations && options.stats->quarantined_bytes == packed.size(),
                    "only the pending cold image must be quarantined");
            require(options.stats->failed_waits == 2 && options.stats->async_errors == 0, "thrown wait accounting");
        } else {
            require(work->pending.empty() && work->completed == 1, "async failure after progress");
            require(work->releases == work->allocations, "completed allocations must retire");
            require(options.stats->failed_waits == 0 && options.stats->async_errors == 1, "async error accounting");
        }
    }
}
} // namespace

void wfmt_intel_queue_test();
void intel_reference_submission_test();
void intel_reference_drain_test();
void intel_reference_scratch_test();
void intel_hy4_schedule_test();
void intel_gemma4_schedule_test();
int main(int argc, char** argv) {
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
    try {
        const auto fixture = std::filesystem::path(__FILE__).parent_path() / "intel_sycl_stub" / "devices.toml";
        strix::device::set_process_environment("STRIX_DEVICES", fixture.string());
        strix::device::set_process_environment("STRIX_DEVICE", "main");
        strix::device::set_process_environment("STRIX_DEVICE_PROFILE", "");
        const std::string_view name = argc == 2 ? argv[1] : "";
        if (name == "async") async_failures();
        else if (name == "sync") sync_failures();
        else if (name == "open") open_failures();
        else if (name == "reference") missing_reference_device();
        else if (name == "selection") selected_reference_device();
        else if (name == "completion") failed_completion();
        else if (name == "submission") intel_reference_submission_test();
        else if (name == "drain") intel_reference_drain_test();
        else if (name == "scratch") intel_reference_scratch_test();
#if defined(STRIX_INTEL_TEST_HY4)
        else if (name == "hy4") intel_hy4_schedule_test();
#endif
#if defined(STRIX_INTEL_TEST_GEMMA4)
        else if (name == "gemma4") intel_gemma4_schedule_test();
#endif
        else if (name == "queues") wfmt_intel_queue_test();
        else throw std::runtime_error("unknown SYCL boundary test");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "SYCL boundary host test: %s\n", e.what());
        return 1;
    }
    return 0;
}
