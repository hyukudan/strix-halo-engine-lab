#pragma once
#include "strix/models/muse_glimmer/checkpoint.hpp"
#include "strix/device/runtime.hpp"
#include "core/weight_slice_loader.hpp"
#if defined(__HIPCC__)
#include "core/hip_weight_uploader.hpp"
#else
#include "cuda/core/weight_uploader.hpp"
#endif

namespace strix::models::muse_glimmer {
class Resident {
    using Layout = weight::ResidentSlicePlan;
    static bool row_parallel(const std::string& name) {
        return name.find(".o_proj.")!=name.npos || name.find(".down_proj.")!=name.npos;
    }
    static bool partitioned(const std::string& name) {
        if (name.starts_with("model.language_model.layers.")) return name.find("_proj.")!=name.npos;
        if (name.starts_with("layers.")) return name.find("_proj.")!=name.npos;
        return name.starts_with("fc.");
    }
    static Layout layout(const Checkpoint& checkpoint, const weight::TensorLookup& lookup, bool tp) {
        std::vector<Layout::NamedTensor> names;
        std::vector<weight::RawTensor> tensors;
        tensors.reserve(checkpoint.specs.size());
        for (const auto& spec : checkpoint.specs) {
            auto& t = tensors.emplace_back(*lookup.find(spec.name));
            // Reserve only this rank's bytes. Source selection for noncontiguous
            // rows happens after admission, using the original lookup below.
            if (tp && partitioned(spec.name)) {
                if (spec.extents.size()!=2 || spec.wire_dtype=="F8_E4M3")
                    throw std::invalid_argument("TP2 requires fractional Q4");
                const unsigned axis = row_parallel(spec.name) ? 1 : 0;
                if (t.extents[axis]%2) throw std::invalid_argument("uneven TP2 slice");
                t.extents[axis] /= 2;
                t.shape.dims[axis] /= 2;
                t.payload.range.bytes /= 2;
            }
            names.push_back({spec.name,&t});
        }
        return Layout::make(std::move(names),256);
    }
    static void copy_half(std::uint8_t* dst, const std::uint8_t* src, std::size_t width, unsigned rows, unsigned rank) {
#if defined(__HIPCC__)
        device::native::check(hipMemcpy2D(dst,width,src+rank*width,width*2,width,rows,hipMemcpyDeviceToDevice),"TP2 partition");
#else
        device::native::check(cudaMemcpy2D(dst,width,src+rank*width,width*2,width,rows,cudaMemcpyDeviceToDevice),"TP2 partition");
#endif
    }
    device::native::Buffer<std::uint8_t> storage_;
    std::map<std::string,std::span<const std::uint8_t>,std::less<>> views_;

    Resident(const Checkpoint& checkpoint, const weight::TensorLookup& lookup, const Layout& plan, std::optional<unsigned> rank)
        : storage_(plan.bytes()) {
        // Packed bytes have no BF16 matrix conversion or row pitch. Resolve each
        // source by handle and offset, since different shards reuse offsets.
        using Key = std::pair<const weight::Source*,std::uint64_t>;
        std::map<Key,std::span<const std::uint8_t>> ranges;
        for (const auto& range : plan.ranges())
            ranges.emplace(Key{range.source.source.get(),range.source.range.offset},
                           storage_.span().subspan(range.destination_offset,range.bytes));
        std::size_t scratch_bytes = 0;
        for (const auto& spec : checkpoint.specs) {
            const auto& slice = lookup.find(spec.name)->payload;
            if (rank && row_parallel(spec.name)) scratch_bytes = std::max(scratch_bytes,std::size_t(slice.range.bytes));
            views_.emplace(spec.name,ranges.at({slice.source.get(),slice.range.offset}));
        }
#if defined(__HIPCC__)
        core::HipWeightUploader uploader;
#else
        cuda::core::WeightUploader uploader;
#endif
        device::native::Buffer<std::uint8_t> scratch(scratch_bytes);
        core::WeightSliceLoader loader(uploader,{});
        if (!rank) {
            loader.load_resident(plan,storage_.span());
            return;
        }
        if (*rank>1) throw std::invalid_argument("invalid rank");
        for (const auto& spec : checkpoint.specs) {
            const auto& name = spec.name;
            auto slice = lookup.find(name)->payload;
            const auto view = tensor(name);
            auto dst = storage_.span().subspan(static_cast<std::size_t>(view.data()-storage_.data()),view.size());
            if (partitioned(name) && row_parallel(name)) {
                loader.load(slice,scratch.span().first(slice.range.bytes));
                loader.ready();
                const auto rows = static_cast<unsigned>(spec.extents.at(0));
                copy_half(dst.data(),scratch.data(),dst.size()/rows,rows,*rank);
            } else {
                if (partitioned(name)) {
                    slice.range.bytes /= 2;
                    slice.range.offset += *rank*slice.range.bytes;
                }
                loader.load(slice,dst);
            }
        }
        loader.ready();
    }
    Resident(const Checkpoint& checkpoint, const weight::TensorLookup& lookup, std::optional<unsigned> rank)
        : Resident(checkpoint,lookup,layout(checkpoint,lookup,rank.has_value()),rank) {}
public:
    explicit Resident(const Checkpoint& checkpoint, std::optional<unsigned> rank = {})
        : Resident(checkpoint,checkpoint.open(),rank) {}
    std::span<const std::uint8_t> tensor(const std::string& name) const { return views_.at(name); }
    // Place the two contiguous K partitions back-to-back. Every byte is
    // copied once per pass, including the FP16 scale and offset bits.
    void split_columns(const std::string& name, unsigned rows) {
        const auto view = tensor(name);
        if (!rows || view.size()%(2*rows)) throw std::invalid_argument("invalid TP2 matrix");
        auto* data = storage_.data()+(view.data()-storage_.data());
        const auto width = view.size()/(2*rows);
        device::native::Buffer<std::uint8_t> temp(view.size());
        for (unsigned rank=0; rank<2; ++rank) {
            copy_half(temp.data()+rank*rows*width,data,width,rows,rank);
        }
#if defined(__HIPCC__)
        device::native::check(hipMemcpy(data,temp.data(),view.size(),hipMemcpyDeviceToDevice),"TP2 placement");
#else
        device::native::check(cudaMemcpy(data,temp.data(),view.size(),cudaMemcpyDeviceToDevice),"TP2 placement");
#endif
    }
    std::size_t bytes() const { return storage_.span().size(); }
};
} // namespace strix::models::muse_glimmer
