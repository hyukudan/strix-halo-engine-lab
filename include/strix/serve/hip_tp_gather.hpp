#pragma once

#include "strix/dist/link_cost.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/pair/gather_fn.hpp"
#include "strix/pair/gather_link.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace strix::serve {

// Host binding for the HIP pair gather. The owners need no HIP types.
class HipTpGather {
public:
    HipTpGather(dist::OpenedTransport, std::uint32_t rank, std::size_t capacity, void* stream, bool channel_requested);
    ~HipTpGather();
    [[nodiscard]] pair::GatherFn callback() noexcept;
    [[nodiscard]] dist::Transport& host_transport();
    [[nodiscard]] dist::LinkCost measure_link(std::uint64_t step_bytes = 0U);
    [[nodiscard]] pair::GatherRoute route() const noexcept;
    [[nodiscard]] std::string_view route_name() const noexcept;
    [[nodiscard]] std::string route_label() const;
    [[nodiscard]] double agree_max(double value);
    void finish();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::serve
