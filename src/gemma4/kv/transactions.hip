#include <hip/hip_runtime.h>
#include "storage.hpp"
#include "attn_core/kv_publication_device.hpp"
#include "gemma4/kernels/internal.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/live_kv.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/env_flags.hpp"
#include <algorithm>
#include <cstdlib>
#include <string>
#include <string_view>
#include "strix/levers.hpp"

namespace strix::gemma4::gpu {
namespace {
void fork_checked(hipError_t e) {
    if (e != hipSuccess)
        throw std::runtime_error(std::string("gemma4 stream fork: ") + hipGetErrorString(e));
}
void stream_checked(hipError_t e) {
    if (e != hipSuccess)
        throw std::runtime_error(std::string("gemma4 device KV stream: ") + hipGetErrorString(e));
}
} // namespace
namespace detail {
void launch_publication(const Publication* descriptors, unsigned producers, std::uint64_t start, unsigned rows,
                        PublishOrder order, void* queue) {
    if (!rows || !producers)
        return;
    const auto stream = static_cast<hipStream_t>(queue);
    if (order == PublishOrder::grid)
        hipLaunchKernelGGL(attn_core::kv_publication::publish_grid_kernel, dim3(rows, producers), dim3(128), 0, stream, descriptors, start, rows);
    else
        hipLaunchKernelGGL(attn_core::kv_publication::publish_batch_kernel, dim3(producers), dim3(128), 0, stream, descriptors, start, rows);
    launch_checked();
}
PublishOrder publish_order() {
    // Opt-in (=1) enables the grid after end-to-end qualification; keep the historical ordered publish by default.
    // The byte-equivalent per-(row,producer) implementation remains available for explicit measurement.
    static const PublishOrder order =
        envcfg::flag("STRIX_G4_KV_PUBLISH_GRID", false, EnvFlagMatch::exact) ? PublishOrder::grid : PublishOrder::ordered;
    return order;
}
} // namespace detail
DeviceStream::Impl::~Impl() {
    if (pinned_publication)
        (void)hipHostFree(pinned_publication);
}
void store_overlay(const float* k, const float* v, const KvWrite* dst, unsigned rows, unsigned width, Queue q) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(attn_core::kv_publication::store_overlay_kernel<KvWrite>), dim3(rows), dim3(128), 0, static_cast<hipStream_t>(q), k, v, dst, width);
    launch_checked();
}
DeviceStream::Impl::Txn::Txn(std::shared_ptr<Impl> s)
    : stream(std::move(s)), start(stream->frontier), overlay(std::move(stream->spare_overlay)) {
    overlay.resize(stream->cache.size());
}
DeviceStream::Impl::Txn::~Txn() {
    if (stream->pooled && stream->spare_overlay.empty())
        stream->spare_overlay = std::move(overlay);
    if (!published)
        stream->busy = false;
}
void DeviceStream::Impl::Txn::reserve_rows(std::size_t count) {
    if (rows || reserved || published || failed || !count || count > stream->admitted - start)
        throw std::runtime_error("invalid device overlay reservation");
    // Allocate before the first pass. Appending must never reallocate live overlay bytes.
    for (std::size_t l = 0; l < overlay.size(); ++l) {
        const auto bytes = count * stream->cache[l].width * sizeof(float);
        if (bytes > overlay[l].k.size()) overlay[l].k.resize(bytes);
        if (bytes > overlay[l].v.size()) overlay[l].v.resize(bytes);
    }
    reserved = count;
}
void DeviceStream::Impl::Txn::commit(std::size_t count) {
    if (published || failed || !evaluated || count > rows || stream->poisoned || stream->frontier != start)
        throw std::runtime_error("invalid/stale device KV commit");
    try {
        // A producer with an omitted prefix uses the existing offset-capable
        // ordered writer. Fully populated producers keep their selected schedule.
        const auto publish_one = [&](std::size_t l, attn::PartialKvCommit::Range range) {
            auto& c = stream->cache[l];
            if (!c.width || !range.rows) return;
            const auto offset = std::size_t(range.first) * c.width;
            hipLaunchKernelGGL(attn_core::kv_publication::publish_ordered_kernel, dim3(1), dim3(128), 0,
                               static_cast<hipStream_t>(stream->queue), c.k.as<float>(), c.v.as<float>(),
                               c.tags.as<std::uint64_t>(), overlay[l].k.as<float>() + offset,
                               overlay[l].v.as<float>() + offset, start + range.first, range.rows, c.slots, c.width, c.global);
            launch_checked();
        };
        if (count && stream->publish_batch) {
            std::vector<detail::Publication> descriptors(stream->cache.size());
            for (std::size_t l = 0; l < stream->cache.size(); ++l) {
                auto& c = stream->cache[l];
                const auto range = coverage.range(l, unsigned(count));
                if (range.first) { publish_one(l, range); continue; }
                descriptors[l] = {c.k.as<float>(), c.v.as<float>(), c.tags.as<std::uint64_t>(),
                                  overlay[l].k.as<float>(), overlay[l].v.as<float>(), c.slots, c.width, c.global};
            }
            const auto bytes = descriptors.size() * sizeof(detail::Publication);
            if (stream->queue && stream->pinned_publication) {
                // Pinned staging: the copy is ordered on the stream's queue before the kernel that reads it.
                std::copy(descriptors.begin(), descriptors.end(), static_cast<detail::Publication*>(stream->pinned_publication));
                stream_checked(hipMemcpyAsync(stream->publication.data(), stream->pinned_publication, bytes,
                                              hipMemcpyHostToDevice, static_cast<hipStream_t>(stream->queue)));
            } else
                stream->publication.upload(descriptors.data(), bytes);
            detail::launch_publication(stream->publication.as<detail::Publication>(), unsigned(descriptors.size()),
                                       start, unsigned(count), detail::publish_order(), stream->queue);
        } else if (count)
            for (std::size_t l = 0; l < stream->cache.size(); ++l)
                publish_one(l, coverage.range(l, unsigned(count)));
        synchronize(stream->queue);
    } catch (...) {
        // Hardware failure can leave partial writes; never offer that stream for continued execution.
        // Drain any queued descriptor readers before pinned staging/overlays
        // can be recycled. The stream remains quarantined even if draining succeeds.
        (void)hipStreamSynchronize(static_cast<hipStream_t>(stream->queue));
        stream->poisoned = true;
        failed = true;
        throw;
    }
    stream->frontier += count;
    if (count) stream->complete_at = std::max(stream->complete_at, coverage.complete_at());
    for (auto& update : flash_updates) update.publish(stream->frontier);
    published = true;
    stream->busy = false;
}
KvRead DeviceStream::Impl::Txn::read(unsigned producer, std::uint64_t position) const {
    const auto& c = stream->cache.at(producer);
    return {c.k.as<float>(),
            c.v.as<float>(),
            c.tags.as<std::uint64_t>(),
            overlay[producer].k.as<float>(),
            overlay[producer].v.as<float>(),
            start,
            position,
            c.width,
            c.slots,
            unsigned(rows),
            stream->config.window,
            c.global};
}
DeviceStream::DeviceStream(const ModelConfig& config, unsigned admitted) : impl_(std::make_shared<Impl>()) {
    (void)cache_bytes(config, admitted);
    require_device();
    impl_->config = config;
    impl_->admitted = admitted;
    static const bool pooled = [] {
        const auto* p = ::strix::levers::raw("STRIX_G4_KV_POOL");
        return !p || std::string_view(p) != "0";
    }();
    impl_->pooled = pooled;
    static const bool publish_batch = [] {
        const auto* p = ::strix::levers::raw("STRIX_G4_KV_PUBLISH");
        return !p || std::string_view(p) != "0";
    }();
    impl_->publish_batch = publish_batch;
    if (publish_batch)
        impl_->publication.resize(std::size_t(config.layers) * sizeof(detail::Publication));
    // Read per stream (cheap, once per request), so an in-process A/B can switch it between requests.
    const bool own_queue = [] {
        const auto* p = ::strix::levers::raw("STRIX_G4_KV_QUEUE");
        return !p || std::string_view(p) != "0";
    }();
    impl_->writer_queue = own_queue;
    if (own_queue) {
        if (publish_batch)
            stream_checked(hipHostMalloc(&impl_->pinned_publication, impl_->publication.size(), hipHostMallocDefault));
    }
    impl_->cache.resize(config.layers);
    for (unsigned l = 0; l < config.layers; ++l)
        if (config.layer[l].producer == l) {
            auto& c = impl_->cache[l];
            c.width = config.kv_heads * config.layer[l].head_dim;
            c.global = config.layer[l].attention == AttentionKind::global;
            c.slots = c.global ? admitted : config.window;
            c.k.resize(std::size_t(c.slots) * c.width * sizeof(float));
            c.v.resize(c.k.size());
            c.tags.resize(std::size_t(c.slots) * sizeof(std::uint64_t));
        }
    // A fresh stream has no writer yet. Initialize all producer tags on one
    // queue and retire the batch before a different executor may take over.
    const auto queue = own_queue ? hipStreamPerThread : nullptr;
    try {
        for (auto& owner : impl_->cache)
            if (owner.tags.size()) stream_checked(hipMemsetAsync(owner.tags.data(), 0xff, owner.tags.size(), queue));
        stream_checked(hipStreamSynchronize(queue));
    } catch (...) {
        (void)hipStreamSynchronize(queue);
        throw;
    }
}
DeviceStream::~DeviceStream() = default;
// Bound once, right after the stream is created or forked (its mirror is empty then).
void DeviceStream::bind_decode_attention(std::int32_t form) {
    if (form < -1 || form > 2)
        throw std::invalid_argument("decode attention form");
    impl_->decode_attention = form;
}
std::int32_t DeviceStream::decode_attention() const { return impl_->decode_attention; }
std::optional<memory::Payload> DeviceStream::memory_payload() const {
    const auto& s=*impl_;
    if(impl_.use_count()!=1 || s.busy || s.poisoned || s.frontier < s.complete_at || s.fp16_mirror || s.flash_pack ||
       s.cache.size()!=s.config.layers || s.frontier>s.admitted) return {};
    try {
        auto n=memory::stream_payload(sizeof(DeviceStream)+sizeof(Impl),s.config.layer.capacity(),sizeof(LayerConfig),
            s.cache.capacity(),sizeof(detail::Cache),s.spare_overlay.capacity(),sizeof(detail::Overlay),
            s.publication.size(),bool(s.pinned_publication));
        for(const auto& c:s.cache) {
            for(const auto* b:{&c.k,&c.v,&c.tags}) if(b->size() && !b->data()) return {};
            memory::stream_arrays(n,c.k.size(),c.v.size(),c.tags.size());
        }
        for(const auto& o:s.spare_overlay) {
            memory::stream_arrays(n,o.k.size(),o.v.size(),0);
        }
        (void)n.total();return n;
    } catch(const std::overflow_error&) {return {};}
}
std::optional<memory::Work> DeviceStream::allocation_bound(const ModelConfig& c,std::uint32_t admitted) {
    return memory::exact_stream_bound(c,admitted,{sizeof(DeviceStream)+sizeof(Impl),sizeof(Impl::Txn),
        sizeof(LayerConfig),sizeof(detail::Cache),sizeof(detail::Overlay),sizeof(detail::Publication)});
}
std::unique_ptr<KvTxn> DeviceStream::begin() {
    if (impl_->busy || impl_->poisoned)
        throw std::runtime_error("device stream busy or failed");
    auto tx = std::make_unique<Impl::Txn>(impl_);
    impl_->busy = true;
    return tx;
}
std::uint64_t DeviceStream::frontier() const {
    return impl_->frontier;
}
KvView DeviceStream::kv_view(std::uint32_t layer, const KvTxn* transaction) const {
    const auto& c = impl_->cache.at(layer);
    if (!c.width || impl_->poisoned || impl_->frontier < impl_->complete_at)
        throw std::runtime_error("layer has no device KV");
    KvView v{c.k.as<float>(), c.v.as<float>(), c.tags.as<std::uint64_t>(), c.width, c.slots, c.global};
    v.frontier = impl_->frontier;
    if (transaction) {
        const auto* tx = dynamic_cast<const Impl::Txn*>(transaction);
        if (!tx || tx->stream != impl_ || tx->published || tx->failed)
            throw std::invalid_argument("transaction does not belong to this stream");
        const auto r = tx->read(layer, tx->start);
        v.overlay_k = r.overlay_k; v.overlay_v = r.overlay_v; v.frontier = r.frontier; v.candidate_rows = r.candidate_rows;
    }
    return v;
}
bool compact_checkpoint_enabled() {
    static const bool on = envcfg::flag("STRIX_G4_KV_COMPACT_CHECKPOINT", false, EnvFlagMatch::exact);
    return on;
}
std::unique_ptr<DeviceStream> DeviceStream::fork(std::uint32_t admitted) const {
    if (impl_->busy || impl_->poisoned || admitted < impl_->frontier)
        throw std::runtime_error("device stream cannot be forked");
    if (impl_->frontier < impl_->complete_at) return nullptr;
    auto out = std::make_unique<DeviceStream>(impl_->config, admitted);
    if (!impl_->frontier && compact_checkpoint_enabled()) return out;
    // A quiescent commit completed on its producer queue. Order all copies on
    // that queue, including null-stream publication when KV_QUEUE is off.
    const auto q = static_cast<hipStream_t>(impl_->queue);
    const auto copy = [&](void* dst, const void* src, std::size_t bytes) {
        if (bytes) fork_checked(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, q));
    };
    try {
        for (std::size_t l = 0; l < impl_->cache.size(); ++l) {
            const auto& from = impl_->cache[l];
            auto& to = out->impl_->cache[l];
            if (!from.width) continue;
            namespace cr = strix::attn::cache_rows;
            const cr::Rows layout{from.width, from.global ? 0U : from.slots};
            const auto spans = compact_checkpoint_enabled()
                ? cr::checkpoint_spans(layout, impl_->frontier, impl_->config.window)
                : cr::slot_spans(layout, 0U, from.global ? impl_->frontier : from.slots);
            for (unsigned i = 0; i < spans.count; ++i) {
                const auto [slot, rows] = spans.span[i];
                const auto offset = std::size_t(slot) * from.width;
                const auto bytes = std::size_t(rows) * from.width * sizeof(float);
                copy(to.k.as<float>() + offset, from.k.as<float>() + offset, bytes);
                copy(to.v.as<float>() + offset, from.v.as<float>() + offset, bytes);
                copy(to.tags.as<std::uint64_t>() + slot, from.tags.as<std::uint64_t>() + slot,
                     std::size_t(rows) * sizeof(std::uint64_t));
            }
        }
        fork_checked(hipStreamSynchronize(q));
    } catch (...) {
        // Enqueued reads must finish before destination destruction or source
        // release/reuse, even when a later copy failed to enqueue.
        if (hipStreamSynchronize(q) != hipSuccess) impl_->poisoned = true;
        throw;
    }
    // A completed snapshot borrows no producer queue. The next executor binds
    // its own writer queue; the immutable copy may outlive the source executor.
    out->impl_->frontier = impl_->frontier;
    return out;
}
std::string DeviceStream::digest() const {
    if (impl_->busy || impl_->poisoned)
        throw std::runtime_error("busy/failed device stream has no canonical state");
    if (impl_->frontier < impl_->complete_at) return {}; // no canonical digest before handoff
    // STRIX_G4_DIGEST_BATCH (default on, read per call): one copy per cache array; =0 restores the reads of three
    // values per position. Both hash the same bytes in the same order.
    const auto* batch_switch = ::strix::levers::raw("STRIX_G4_DIGEST_BATCH");
    const bool batched = !batch_switch || std::string_view(batch_switch) != "0";
    strix::Sha256Fast h;
    h.update({reinterpret_cast<const std::byte*>(&impl_->frontier), sizeof(impl_->frontier)});
    if (!impl_->frontier) return strix::model_content_identity_hex(h.finalize());
    std::vector<std::uint64_t> tags;
    std::vector<float> ks, vs;
    for (const auto& c : impl_->cache)
        if (c.width) {
            const auto first =
                c.global || impl_->frontier < impl_->config.window ? 0 : impl_->frontier - impl_->config.window;
            if (!batched) {
                std::vector<float> k(c.width), v(c.width);
                for (auto p = first; p < impl_->frontier; ++p) {
                    const auto slot = c.global ? p : p % c.slots;
                    std::uint64_t tag = UINT64_MAX;
                    c.tags.download(&tag, sizeof(tag), std::size_t(slot) * sizeof(tag));
                    if (tag != p)
                        throw std::runtime_error("committed device KV tag missing");
                    c.k.download(k.data(), k.size() * sizeof(float), std::size_t(slot) * k.size() * sizeof(float));
                    c.v.download(v.data(), v.size() * sizeof(float), std::size_t(slot) * v.size() * sizeof(float));
                    h.update({reinterpret_cast<const std::byte*>(&tag), sizeof(tag)});
                    h.update({reinterpret_cast<const std::byte*>(k.data()), k.size() * sizeof(float)});
                    h.update({reinterpret_cast<const std::byte*>(v.data()), v.size() * sizeof(float)});
                }
                continue;
            }
            // Use one physical prefix per owner, retaining the staging capacity
            // across layers. Logical order and tag checks match the scalar path.
            const attn::LiveKvRows live{{c.width, c.global ? 0U : c.slots}, impl_->frontier};
            const auto used = static_cast<std::size_t>(live.slots());
            const auto q = static_cast<hipStream_t>(impl_->queue);
            const auto elements = used * c.width;
            if (tags.size() < used) tags.resize(used);
            if (ks.size() < elements) {
                ks.resize(elements);
                vs.resize(elements);
            }
            try {
                stream_checked(hipMemcpyAsync(tags.data(), c.tags.data(), used * sizeof(std::uint64_t), hipMemcpyDeviceToHost, q));
                stream_checked(hipMemcpyAsync(ks.data(), c.k.data(), elements * sizeof(float), hipMemcpyDeviceToHost, q));
                stream_checked(hipMemcpyAsync(vs.data(), c.v.data(), elements * sizeof(float), hipMemcpyDeviceToHost, q));
                stream_checked(hipStreamSynchronize(q));
            } catch (...) {
                if (hipStreamSynchronize(q) != hipSuccess) impl_->poisoned = true;
                throw;
            }
            live.hash(h, std::span(tags).first(used), std::span(ks).first(elements), std::span(vs).first(elements));
        }
    return strix::model_content_identity_hex(h.finalize());
}
std::size_t DeviceStream::range_bytes(std::uint32_t layer, std::uint64_t row_begin, std::uint64_t row_end) const {
    if (impl_->poisoned)
        throw std::runtime_error("failed device stream cannot report KV range bytes");
    if (layer >= impl_->cache.size())
        throw std::out_of_range("KV layer index out of range");
    const auto& c = impl_->cache[layer];
    if (!c.width || row_end <= row_begin) return 0;
    if (row_end > impl_->admitted)
        throw std::out_of_range("KV row range exceeds admitted context");
    namespace cr = strix::attn::cache_rows;
    const auto spans = cr::slot_spans({c.width, c.global ? 0U : c.slots}, row_begin, row_end);
    std::uint64_t rows = 0;
    for (unsigned i = 0; i < spans.count; ++i) rows += spans.span[i].rows;
    return static_cast<std::size_t>(rows) * (2ULL * c.width * sizeof(float) + sizeof(std::uint64_t));
}
void DeviceStream::export_rows(std::uint32_t layer, std::uint64_t row_begin, std::uint64_t row_end,
                               std::span<std::byte> out, Queue queue) const {
    if (impl_->poisoned)
        throw std::runtime_error("failed device stream cannot export KV rows");
    if (layer >= impl_->cache.size())
        throw std::out_of_range("KV layer index out of range");
    const auto& c = impl_->cache[layer];
    if (!c.width || row_end <= row_begin) {
        if (!out.empty()) throw std::invalid_argument("expected empty buffer for non-producer or empty KV export");
        return;
    }
    const auto need = range_bytes(layer, row_begin, row_end);
    if (out.size() != need)
        throw std::invalid_argument("KV export buffer size mismatch");
    namespace cr = strix::attn::cache_rows;
    const auto spans = cr::slot_spans({c.width, c.global ? 0U : c.slots}, row_begin, row_end);
    const auto q = static_cast<hipStream_t>(queue ? queue : impl_->queue);
    std::size_t offset = 0;
    try {
        for (unsigned i = 0; i < spans.count; ++i) {
            const auto [slot, rows] = spans.span[i];
            const auto kv_off = std::size_t(slot) * c.width;
            const auto kv_bytes = std::size_t(rows) * c.width * sizeof(float);
            const auto tag_bytes = std::size_t(rows) * sizeof(std::uint64_t);
            stream_checked(hipMemcpyAsync(out.data() + offset, c.k.as<float>() + kv_off, kv_bytes,
                                          hipMemcpyDeviceToHost, q));
            offset += kv_bytes;
            stream_checked(hipMemcpyAsync(out.data() + offset, c.v.as<float>() + kv_off, kv_bytes,
                                          hipMemcpyDeviceToHost, q));
            offset += kv_bytes;
            stream_checked(hipMemcpyAsync(out.data() + offset, c.tags.as<std::uint64_t>() + slot, tag_bytes,
                                          hipMemcpyDeviceToHost, q));
            offset += tag_bytes;
        }
        stream_checked(hipStreamSynchronize(q));
    } catch (...) {
        if (hipStreamSynchronize(q) != hipSuccess) impl_->poisoned = true;
        throw;
    }
}
void DeviceStream::import_rows(std::uint32_t layer, std::uint64_t row_begin, std::uint64_t row_end,
                               std::span<const std::byte> in, Queue queue) {
    if (impl_->poisoned)
        throw std::runtime_error("failed device stream cannot import KV rows");
    if (layer >= impl_->cache.size())
        throw std::out_of_range("KV layer index out of range");
    auto& c = impl_->cache[layer];
    if (!c.width || row_end <= row_begin) {
        if (!in.empty()) throw std::invalid_argument("expected empty buffer for non-producer or empty KV import");
        return;
    }
    const auto need = range_bytes(layer, row_begin, row_end);
    if (in.size() != need)
        throw std::invalid_argument("KV import buffer size mismatch");
    namespace cr = strix::attn::cache_rows;
    const auto spans = cr::slot_spans({c.width, c.global ? 0U : c.slots}, row_begin, row_end);
    const auto q = static_cast<hipStream_t>(queue ? queue : impl_->queue);
    std::size_t offset = 0;
    try {
        for (unsigned i = 0; i < spans.count; ++i) {
            const auto [slot, rows] = spans.span[i];
            const auto kv_off = std::size_t(slot) * c.width;
            const auto kv_bytes = std::size_t(rows) * c.width * sizeof(float);
            const auto tag_bytes = std::size_t(rows) * sizeof(std::uint64_t);
            stream_checked(hipMemcpyAsync(c.k.as<float>() + kv_off, in.data() + offset, kv_bytes,
                                          hipMemcpyHostToDevice, q));
            offset += kv_bytes;
            stream_checked(hipMemcpyAsync(c.v.as<float>() + kv_off, in.data() + offset, kv_bytes,
                                          hipMemcpyHostToDevice, q));
            offset += kv_bytes;
            stream_checked(hipMemcpyAsync(c.tags.as<std::uint64_t>() + slot, in.data() + offset, tag_bytes,
                                          hipMemcpyHostToDevice, q));
            offset += tag_bytes;
        }
        stream_checked(hipStreamSynchronize(q));
    } catch (...) {
        if (hipStreamSynchronize(q) != hipSuccess) impl_->poisoned = true;
        throw;
    }
}
void DeviceStream::advance_frontier(std::uint64_t row_end) {
    if (impl_->poisoned)
        throw std::runtime_error("failed device stream cannot advance frontier");
    if (row_end > impl_->admitted)
        throw std::out_of_range("KV frontier exceeds admitted context");
    if (row_end > impl_->frontier) impl_->frontier = row_end;
}
} // namespace strix::gemma4::gpu
