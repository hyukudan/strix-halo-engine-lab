#pragma once

#include "core/gpu_port.hpp"
#include "strix/metal/batch.hpp"

#include <array>
#include <memory>
#include <vector>

namespace strix::metal::detail {

using core::gpu_port::RmsNormParameters;

enum class Kernel : std::size_t { rms, columns, wave32, gather, linear, rope, count };
struct Limits {
    std::size_t simd_width, max_threads;
};

struct MatrixParameters {
    std::uint32_t width, rows, index_or_count;
    MatrixFormat format;
    std::uint64_t row_bytes;
};
struct RopeParameters {
    std::uint32_t width, heads, pairs;
};
static_assert(sizeof(MatrixParameters) == 24 && offsetof(MatrixParameters, width) == 0 &&
              offsetof(MatrixParameters, rows) == 4 && offsetof(MatrixParameters, index_or_count) == 8 &&
              offsetof(MatrixParameters, format) == 12 && offsetof(MatrixParameters, row_bytes) == 16);
static_assert(sizeof(RopeParameters) == 12 && offsetof(RopeParameters, width) == 0 &&
              offsetof(RopeParameters, heads) == 4 && offsetof(RopeParameters, pairs) == 8);

// One underlying resource. Every lease gets a fresh session handle, so reusing
// storage never makes a released BufferSlice valid again.
struct Storage {
    Storage() = default;
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    virtual ~Storage() { if (account) *account -= bytes; }
    std::byte* data = nullptr;
    const void* identity = nullptr;
    std::size_t bytes = 0;
    std::shared_ptr<std::size_t> account;
};

struct View {
    std::shared_ptr<Storage> storage;
    std::size_t offset = 0, bytes = 0;
};

struct Dispatch {
    Kernel kernel;
    std::array<View, 3> buffers;
    std::variant<RmsNormParameters, MatrixParameters, RopeParameters> parameters;
    std::size_t groups_x = 1, groups_y = 1, threads = 1;
};

// One serialized Metal queue. No driver object may retain a borrowed span
// after submit returns or throws. Resource and command completion are coupled.
struct Driver {
    virtual ~Driver() = default;
    virtual std::size_t allocated_bytes() const { return info.allocated_bytes; }
    virtual std::shared_ptr<Storage> allocate(std::size_t bytes) = 0;
    virtual Limits limits(Kernel) = 0;
    virtual void submit(std::span<const Dispatch>) = 0;
    DeviceInfo info;
};

std::size_t select_device(std::span<const DeviceInfo>, const Options&);
void validate_bindings(const Dispatch&);

class Runtime final : public core::gpu_port::ReferenceBackend {
public:
    Runtime(std::unique_ptr<Driver>, const Options&);
    std::string_view backend_name() const noexcept override { return "metal"; }
    session::MemoryBudget memory_budget() const override;

private:
    struct Buffer final : MappedBuffer {
        std::shared_ptr<Storage> storage;
    };
    std::unique_ptr<Driver> driver_;
    Options options_;
    std::size_t budget_;
    std::shared_ptr<std::size_t> reserved_ = std::make_shared<std::size_t>(0);
    // The span adapter needs at most input, output and scale simultaneously.
    std::array<std::shared_ptr<Storage>, 3> pool_{};
    std::shared_ptr<Storage> unit_scale_;
    std::vector<Dispatch> dispatches_;

    std::shared_ptr<Storage> allocate_storage(std::size_t);
    std::shared_ptr<session::detail::BufferState> allocate_buffer(std::size_t, std::size_t) override;
    static View view(const BoundBuffer&);
    void check_rms_norm(const RmsNormParameters&, std::size_t) const override;
    void launch_rms_norm(const RmsNormParameters&, const BoundBuffer&, const BoundBuffer&, const BoundBuffer&) override;
    Dispatch rms(const RmsNormParameters&, RmsMode, View, View, View);
    Dispatch bind(const RmsNorm&);
    Dispatch bind(const Gather&);
    Dispatch bind(const Linear&);
    Dispatch bind(const Rope&);
    void execute_plan(session::ExecutionPlan&) override;
};

} // namespace strix::metal::detail
