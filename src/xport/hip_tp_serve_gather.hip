#include "strix/serve/hip_tp_gather.hpp"

#include "tp_gather_hip.hpp"

#include <utility>

namespace strix::serve {

struct HipTpGather::Impl : xport::tp_gather::HipPairGather {
    using HipPairGather::HipPairGather;
};

HipTpGather::HipTpGather(dist::OpenedTransport opened, std::uint32_t rank, std::size_t capacity, void* stream,
                         bool channel_requested)
    : impl_(std::make_unique<Impl>(std::move(opened), rank, capacity, static_cast<hipStream_t>(stream),
                                   channel_requested)) {}

HipTpGather::~HipTpGather() = default;

pair::GatherFn HipTpGather::callback() noexcept {
    return {&impl_->link(), &Impl::Link::fn, &Impl::Link::hint};
}

dist::Transport& HipTpGather::host_transport() { return impl_->host_transport(); }
dist::LinkCost HipTpGather::measure_link(std::uint64_t step_bytes) { return impl_->measure_link(step_bytes); }
pair::GatherRoute HipTpGather::route() const noexcept { return impl_->link().route(); }
std::string_view HipTpGather::route_name() const noexcept { return pair::gather_route_name(impl_->link().route()); }
std::string HipTpGather::route_label() const { return impl_->link().route_label(); }
double HipTpGather::agree_max(double value) { return impl_->agree_max(value); }
void HipTpGather::finish() { impl_->finish(); }

}  // namespace strix::serve
