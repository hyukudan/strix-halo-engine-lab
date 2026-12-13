#pragma once

#include "serve/resident_forward_programs.hpp"

namespace strix::serve {

template <class Model>
ResidentForwardPrograms<Model>::ResidentForwardPrograms(Model& model, device::native::Stream stream, bool step_graphs)
    : model_(model), stream_(stream), step_graphs_(step_graphs) {
    if (decode_advance_enabled()) cohort_graphs_.use_external_upload();
}

template <class Model>
void ResidentForwardPrograms<Model>::reset_step_graph() noexcept {
    reset_decode_graphs();
    window_graphs_.reset();
}

template <class Model>
void ResidentForwardPrograms<Model>::reset_decode_graphs() noexcept {
    invalidate_pair();
    graph_.reset();
    cohort_graphs_.reset();
    if (wide_cohort_graphs_) wide_cohort_graphs_->reset();
    if (mixed_graphs_) mixed_graphs_->reset();
}

template <class Model>
void ResidentForwardPrograms<Model>::invalidate_width_graphs() noexcept {
    invalidate_cohort_width_graphs();
    invalidate_window_graphs();
}

template <class Model>
void ResidentForwardPrograms<Model>::invalidate_cohort_width_graphs() noexcept {
    cohort_graphs_.invalidate();
    if (wide_cohort_graphs_) wide_cohort_graphs_->invalidate();
    if (mixed_graphs_) mixed_graphs_->invalidate();
}

template <class Model>
bool ResidentForwardPrograms<Model>::abandon_capture() noexcept {
    graph_.invalidate();
    invalidate_window_graphs();
    // try_launch closes even a failed capture before it returns or throws.
    return false;
}

template <class Model>
void ResidentForwardPrograms<Model>::with_decode_overlap(serve::DecodeOverlap& overlap, const serve::DecodeOverlap::Forward& forward) {
    if (decode_readback_.reserve(model_.status_capacity() + 1U)) overlap.bind(decode_overlap_, forward);
    else forward();
}

template <class Model>
void ResidentForwardPrograms<Model>::finish() { finish_after(DeviceDecodeReadback::NoMainWork{}); }

}  // namespace strix::serve
