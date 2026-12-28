#pragma once

#include "strix/session/kv_virtual_config.hpp"
#include "strix/tier/extent_io.hpp"

#include <functional>

namespace strix::serve {

// Single session, between retired passes. The optional synchronous publisher
// mirrors hot slots into caller-owned device memory. Recreate after I/O errors.
class KvVirtualRuntime {
public:
    using Id = std::uint32_t;
    using Publish = std::function<void(Id, std::span<const std::byte>)>;
    struct Stats {
        std::uint64_t l1{}, l2{}, l3{}, published_bytes{};
        tier::ExtentStats disk{};
    };
    // A nonzero config.host_slots caps this session within the resolved budget.
    static std::unique_ptr<KvVirtualRuntime> bind(session::KvVirtualOptions,
                                                  session::KvVirtualConfig, Publish = {});
    ~KvVirtualRuntime();
    void append_provisional(std::span<const std::byte>);
    void truncate(std::uint64_t end);
    void commit(std::uint64_t end);
    void flush();
    void evict_all();
    // Borrowed until next mutation. Duplicate winners retain their positions.
    std::span<const Id> gather(std::span<const Id>);
    std::span<const std::byte> resident(Id slot) const;
    Stats stats() const;
private:
    struct Impl;
    explicit KvVirtualRuntime(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> p_;
};

} // namespace strix::serve
