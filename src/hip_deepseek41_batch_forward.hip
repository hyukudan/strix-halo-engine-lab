#include "strix/tier/draft_admission.hpp"
#include "deepseek41/serve/batch_forward_impl.hpp"
#include "strix/ds41_a8_readers.hpp"
#include "strix/ds41_pipeline_export.hpp"
#include "strix/env_flags.hpp"
#include "strix/levers.hpp"
#include "strix/profile/decline.hpp"

#include <iostream>

// The step mirrors DeviceForward::step_window op by op (same kernels, same views, same declared orders); what
// differs is where each row's state lives: per request (slot) instead of one sequence. See the header.
namespace strix::deepseek41 {
#ifdef STRIX_HAVE_TIERSTREAM_HIP
spec::ExpertWindow BatchForward::native_price() const {
    return impl_->native ? impl_->native->price() : spec::ExpertWindow{};
}
#endif
namespace {

// One definition of each row constant: the host plan (strix/deepseek41_batch_rows.hpp) names the launch parts of the
// shared kernel sites and the widest step; the sites own the numbers.
static_assert(batch_rows::site_part_rows == ds41::site_part_rows && batch_rows::router_part_rows == ds41::product_max_rows);
static_assert(batch_rows::physical_rows == ds41::route_entry_max_rows && batch_rows::qualified_rows == ds41::build_routes_base_rows);
static_assert(BatchForward::extended_max_rows == batch_rows::physical_rows);

// The pair control frame carries sampled rows as one 64-bit wire mask (serve::sampling_row_wire_mask64, low 32 bits in
// pflags, high 32 bits in reserved_prefill[0]). A step wider than the mask has no bit for its rows past it.
template <class Row>
[[nodiscard]] constexpr std::uint64_t wire_row_bit(Row row) {
    static_assert(std::is_unsigned_v<Row>);
    return batch_rows::wire_row_bit(static_cast<std::uint32_t>(row));
}

// STRIX_DS41_OB_SPLIT=K: the tensor-parallel o_b half in K column chunks, each one's exchange overlapping the next one's
// product (every output's product and add unchanged, so the same bits). 1 / unset: one product, one exchange.
std::uint32_t ob_split(std::uint32_t hidden) {
    static const std::uint32_t k = [] {
        const char* v = ::strix::levers::raw("STRIX_DS41_OB_SPLIT");
        return v && *v ? static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10)) : 1U;
    }();
    if (k <= 1U) return 1U;
    if (k > 8U || hidden % k != 0U || (hidden / k) % 32U != 0U) throw std::invalid_argument("STRIX_DS41_OB_SPLIT: 2, 4, 5 or 8");
    return k;
}
// STRIX_DS41_LATE_HC_LAYERS=all (default since P17.5) | none | <comma-separated layers>: see late_mix in the forward.
bool late_hc_layer(std::uint32_t layer) {
    static const std::vector<bool> on = [] {
        constexpr const char* key = "STRIX_DS41_LATE_HC_LAYERS";
        return strix::ds41::exact_layer_switch(key, ::strix::envcfg::lookup_unrecorded(key));
    }();
    return layer < on.size() && on[layer];
}

// Reads `n` 16-byte words and keeps nothing (the cache lines stay in the MALL for the kernels that follow).
__global__ void touch_kernel(const uint4* __restrict__ p, std::uint64_t n, std::uint32_t* __restrict__ never) {
    std::uint32_t acc = 0;
    for (std::uint64_t i = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; i < n; i += std::uint64_t{gridDim.x} * blockDim.x) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9U && n == 0U) never[0] = acc;  // never true: keeps the loads
}

// Up to 16 spans read by one launch (ds41::touch_batch()): span k is the 16-byte words [end[k - 1], end[k]) of the
// concatenation, each read once as by touch_kernel; a thread's index only grows, so its span index only moves forward.
struct TouchSpans {
    const uint4* p[16];
    std::uint64_t end[16];
    std::uint32_t count;
};
__global__ void touch_spans_kernel(TouchSpans s, std::uint32_t* __restrict__ never) {
    std::uint32_t acc = 0, k = 0;
    const std::uint64_t total = s.count ? s.end[s.count - 1U] : 0U;
    for (std::uint64_t i = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; i < total; i += std::uint64_t{gridDim.x} * blockDim.x) {
        while (i >= s.end[k]) ++k;
        const uint4 v = s.p[k][i - (k ? s.end[k - 1U] : 0U)];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9U && total == 0U) never[0] = acc;  // never true: keeps the loads
}

std::uint64_t row_bytes(ds41::WeightFormat f, std::uint32_t width) {
    return std::uint64_t{width} / ds41::block_elements(f) * ds41::block_bytes(f);
}

}  // namespace

std::string BatchForward::trellis_identity() const { return impl_->trellis_announced; }
std::uint64_t BatchForward::trellis_bytes() const noexcept { return impl_->trellis_device; }
std::uint64_t BatchForward::trellis_library_bytes() const noexcept { return impl_->trellis_library; }
std::span<const std::uint8_t> BatchForward::base_output_device(std::size_t required, bool split_head,
                                                               std::uint32_t* first, std::uint32_t* count) const {
    const auto& m = *impl_;
    constexpr auto name = "output.weight";
    const bool transformed = m.overlay || !m.hybrid_head.empty() || !m.trellis_head.empty() ||
                             m.uniform.contains(name) || m.cb4.contains(name);
    const auto it = m.weights.find(name);
    if (it == m.weights.end()) return {};
    const auto vocab = m.model.config.vocab_size;
    if (vocab == 0U || required % vocab != 0U) return {};
    const std::uint64_t expected = m.options.world == 2U
        ? static_cast<std::uint64_t>(required / vocab) * m.head_slice.count
        : static_cast<std::uint64_t>(required);
    if (!::strix::tier::borrow_base_rows(m.options.world, transformed, it->second.n, expected, split_head)) return {};
    if (first) *first = m.head_slice.first;
    if (count) *count = m.head_slice.count;
    return {it->second.p, it->second.n};
}
const std::uint16_t* BatchForward::token_embd_device() const noexcept {
    if (impl_->overlay && impl_->overlay->find("token_embd.weight")) return nullptr;
    const auto it = impl_->weights.find("token_embd.weight");
    return it == impl_->weights.end() ? nullptr : reinterpret_cast<const std::uint16_t*>(it->second.p);
}

std::string BatchForward::hybrid_head_identity() const {
    return impl_->hybrid.effective_head_identity(
               strix::weight::hybrid_rot_lut::process_request().on(),
               impl_->hybrid_head.empty() ? strix::hip_rot_lut::HybridDevice::HeadWindow{} : impl_->hybrid_head.front().second) +
#ifdef STRIX_HAVE_TIERSTREAM_HIP
           (impl_->native ? ";" + impl_->native->identity() : std::string{}) +
#endif
           impl_->routed_rot_lut.identity_suffix() + impl_->hybrid_linear_identity +
           (impl_->shared_mode == 2 ? ";ds41-shared-k2-v1" : "") +
           (impl_->k2.active() ? ";" + impl_->k2.identity() : std::string{}) + impl_->dense_u6_suffix;
}
std::uint64_t BatchForward::hybrid_bytes() const noexcept {
    return impl_->hybrid.device_bytes() + impl_->hybrid_head_rows_bytes + impl_->hybrid_scratch.n * sizeof(float) +
           impl_->routed_rot_lut.device_bytes() + impl_->k2.device_bytes() + impl_->k2.workspace_bytes();
}

std::string BatchForward::overlay_description() const {
    if (!impl_->overlay) return {};
    const auto packed = impl_->cb4.size() + impl_->uniform.size();
    return impl_->overlay->describe() + (packed ? ", packed sites " + std::to_string(packed) : std::string{});
}

BatchForward::~BatchForward() {
    if (impl_) {
        impl_->decode_wire.reset();  // drains the channel and retires its consumers before the stream goes
        impl_->decode_channel.reset();
        impl_->trellis_oa.reset();
        impl_->trellis.reset();
    }
    if (impl_ && impl_->stream != nullptr) {
        (void)hipStreamSynchronize(impl_->stream);
        (void)hipStreamDestroy(impl_->stream);
    }
    if (impl_ && impl_->prefetch_stream != nullptr) {
        (void)hipStreamSynchronize(impl_->prefetch_stream);
        (void)hipStreamDestroy(impl_->prefetch_stream);
        (void)hipEventDestroy(impl_->prefetch_ready);
    }
    if (impl_ && impl_->shared_stream != nullptr) {  // the trellis context (if any) released its workspace above
        (void)hipStreamSynchronize(impl_->shared_stream);
        (void)hipStreamDestroy(impl_->shared_stream);
        (void)hipEventDestroy(impl_->shared_fork);
        (void)hipEventDestroy(impl_->shared_join);
    }
}

const TargetModel& BatchForward::model() const noexcept { return impl_->model; }

std::pair<std::uint64_t, std::uint64_t> BatchForward::device_memory() const {
    std::size_t free = 0, total = 0;
    check(hipMemGetInfo(&free, &total), "memory info");
    return {free, total};
}

void BatchForward::exchange_host(std::span<const std::byte> out, std::span<std::byte> in) {
    auto& m = *impl_;
    if (out.size() != in.size() || out.size() > control_bytes) throw std::invalid_argument("deepseek41 batch forward: control messages are equal and <= 64 KiB");
    if (!m.distributed()) {
        // world 1 (the serve's --transport single): this rank is the whole group, so the peer's message is its own.
        // Every serve agreement (votes, minimums, digests) then agrees with itself; nothing leaves the process. The
        // stream is drained first as on the pair path (the caller's buffers may be read by queued work).
        if (m.options.world != 1U) throw std::logic_error("deepseek41 batch forward: exchange_host needs world 1 or 2");
        check(hipStreamSynchronize(m.stream), "control");
        if (!out.empty() && out.data() != in.data()) std::memmove(in.data(), out.data(), out.size());
        return;
    }
    const dist::Tag tag{static_cast<std::uint32_t>(dist::TagKind::control), 0xC0U, 0U};
    // Host-routed sizes (every control message on the default route table): the communicator's host path moves the
    // same message (trailer, sequence, CRC) with no device copy; the peer may use either path. The caller's buffers may
    // be written or read by work queued on the model stream, so the stream is drained first, as the device round trip
    // below ends drained. STRIX_DS41_HOST_EXCHANGE=0: the device round trip (four copies) for every size.
    static const bool host_control = strix::envcfg::flag("STRIX_DS41_HOST_EXCHANGE", true);
    if (host_control && m.options.communicator->host_routed(out.size())) {
        check(hipStreamSynchronize(m.stream), "control");
        m.options.communicator->exchange_host(out, in, tag);
        m.options.communicator->transport().note_peer_response();
        return;
    }
    check(hipMemcpyAsync(m.control.p, out.data(), out.size(), hipMemcpyHostToDevice, m.stream), "control upload");
    m.options.communicator->exchange(m.stream, m.control.p, m.control.p + control_bytes, out.size(), tag);
    check(hipMemcpyAsync(in.data(), m.control.p + control_bytes, in.size(), hipMemcpyDeviceToHost, m.stream), "control download");
    check(hipStreamSynchronize(m.stream), "control");
    m.options.communicator->transport().note_peer_response();
}
void BatchForward::quiesce() {
    auto& m = *impl_;
    if (!m.distributed() || !m.options.communicator) return;
    m.options.communicator->quiesce(m.stream);
    check(hipStreamSynchronize(m.stream), "quiesce");
}
std::uint64_t BatchForward::fixed_bytes_per_step() const noexcept { return impl_->fixed_bytes; }
std::uint64_t BatchForward::expert_bytes() const noexcept { return impl_->expert_bytes; }
std::uint64_t BatchForward::state_bytes_per_slot() const noexcept { return impl_->state_bytes; }
std::uint64_t BatchForward::workspace_bytes() const noexcept { return impl_->workspace; }
std::uint64_t BatchForward::weight_bytes() const noexcept {
    std::uint64_t n = 0;
    for (const auto& [name, d] : impl_->weights) n += d.n;
    return n;
}

bool BatchForward::expert_tp() const noexcept { return impl_->expert_tp; }

weight::BorrowedShards BatchForward::file_form_weights() const {
    const auto& m = *impl_;
    weight::BorrowedShards out;
    for (const auto& [name, d] : m.weights) {
        if (m.f8.contains(name) || m.router_bf16.contains(name) || m.cb4.contains(name) || m.uniform.contains(name)) continue;
        const auto layout = ds41::expert_tp::shard_layout(name, m.options.world, m.options.rank, m.expert_tp,
                                                         m.expert_tp && ds41::expert_tp::packed_from_env());
        out.emplace(name, weight::BorrowedShard{d.p, d.bytes(), layout});
    }
    return out;
}

std::uint32_t BatchForward::position(std::uint32_t slot) const { return impl_->slots.at(slot).position; }
void* BatchForward::stream() const noexcept { return impl_->stream; }
std::array<const float*, 3> BatchForward::captured_streams() const {
    if (!impl_->options.capture_main_hidden) throw std::logic_error("deepseek41 batch forward: capture_main_hidden is off");
    return {impl_->capture[0].p, impl_->capture[1].p, impl_->capture[2].p};
}
std::uint32_t BatchForward::row_limit() const noexcept { return impl_->row_capacity; }
std::uint32_t BatchForward::capacity(std::uint32_t slot) const { return impl_->slots.at(slot).capacity; }
std::uint64_t BatchForward::pool_bytes() const noexcept {
    std::uint64_t n = 0;
    for (const auto& d : impl_->kv_arena) n += d.n;
    for (const auto& d : impl_->idx_arena) n += d.n;
    return n;
}
std::uint64_t BatchForward::pool_free_bytes() const {
    return batch_pool_free_bytes(impl_->pool_free, impl_->roles, impl_->state_uses,
                                 ds41::attn::kKvEntryBytes + ds41::attn::kIdxEntryBytes);
}
std::uint64_t BatchForward::pool_free_positions() const {
    std::uint64_t best = 0;
    for (const auto& [begin, len] : impl_->pool_free) best = std::max(best, len);
    return best >= 16U ? (best - 8U) / 8U * 8U : 0U;
}

void BatchForward::release(std::uint32_t slot) {
    auto& m = *impl_;
    auto& s = m.slots.at(slot);
    if (m.options.pool_positions == 0U || s.pool_units == 0U) return;
    check(hipStreamSynchronize(m.stream), "release");  // no queued work still reads the range
    auto it = m.pool_free.emplace(s.pool_begin, s.pool_units).first;
    if (it != m.pool_free.begin()) {  // merge with the free range before
        const auto prev = std::prev(it);
        if (prev->first + prev->second == it->first) {
            prev->second += it->second;
            m.pool_free.erase(it);
            it = prev;
        }
    }
    const auto next = std::next(it);
    if (next != m.pool_free.end() && it->first + it->second == next->first) {
        it->second += next->second;
        m.pool_free.erase(next);
    }
    for (auto& L : s.layers) {
        L.kv = L.idx = nullptr;
        L.kv_bytes = L.idx_bytes = 0;
    }
    s.pool_begin = s.pool_units = 0;
    s.capacity = 0;
    s.position = 0;
}

bool BatchForward::reserve(std::uint32_t slot, std::uint32_t positions) {
    auto& m = *impl_;
    namespace attn = ds41::attn;
    auto& s = m.slots.at(slot);
    if (positions > m.options.max_positions) return false;
    if (m.options.pool_positions == 0U) {
        reset(slot);
        return true;
    }
    const std::uint64_t units = (std::uint64_t{positions} + 7U) / 8U * 8U + 8U;
    release(slot);
    const auto it = std::find_if(m.pool_free.begin(), m.pool_free.end(), [&](const auto& f) { return f.second >= units; });
    if (it == m.pool_free.end()) return false;
    const std::uint64_t begin = it->first, left = it->second - units;
    m.pool_free.erase(it);
    if (left != 0U) m.pool_free[begin + units] = left;
    s.pool_begin = begin;
    s.pool_units = units;
    s.capacity = positions;
    for (std::uint32_t l = 0; l < m.options.layers; ++l) {
        if (!m.state_uses[l].kv || !m.roles[l].owns_kv) continue;
        auto& L = s.layers[l];
        const std::uint64_t ratio = m.roles[l].ratio, first = begin / ratio, entries = units / ratio;
        L.kv = m.kv_arena[l].p + first * attn::kKvEntryBytes;
        L.idx = m.idx_arena[l].p + first * attn::kIdxEntryBytes;
        L.kv_bytes = entries * attn::kKvEntryBytes;
        L.idx_bytes = entries * attn::kIdxEntryBytes;
    }
    reset(slot);
    return true;
}

void BatchForward::reset(std::uint32_t slot) {
    auto& m = *impl_;
    m.zero_slot(m.slots.at(slot));
    check(hipStreamSynchronize(m.stream), "reset");
}

void BatchForward::copy_slot(std::uint32_t from, std::uint32_t to) {
    auto& m = *impl_;
    auto& a = m.slots.at(from);
    auto& b = m.slots.at(to);
    if (from == to) return;
    if (a.position > b.capacity) throw std::out_of_range("deepseek41 batch forward: copy_slot: the target slot has no room for the context");
    for (std::size_t l = 0; l < a.layers.size(); ++l) {
        auto& A = a.layers[l];
        auto& B = b.layers[l];
        const auto copy = [&](const auto& src, auto& dst) {
            if (src.p != nullptr) check(hipMemcpyAsync(dst.p, src.p, src.bytes(), hipMemcpyDeviceToDevice, m.stream), "copy slot");
        };
        copy(A.ring, B.ring);
        if (A.kv != nullptr && B.kv != nullptr) {  // the used entries (the rest of B's range is rewritten before a read)
            const std::size_t entries = a.position / m.roles[l].ratio;
            check(hipMemcpyAsync(B.kv, A.kv, entries * ds41::attn::kKvEntryBytes, hipMemcpyDeviceToDevice, m.stream), "copy slot");
            check(hipMemcpyAsync(B.idx, A.idx, entries * ds41::attn::kIdxEntryBytes, hipMemcpyDeviceToDevice, m.stream), "copy slot");
        }
        for (int k = 0; k < 2; ++k) {
            copy(A.carry[k], B.carry[k]);
            copy(A.carry_valid[k], B.carry_valid[k]);
        }
        B.carry_cur = A.carry_cur;
    }
    *b.hasher = *a.hasher;
    b.position = a.position;
    check(hipStreamSynchronize(m.stream), "copy slot");
}

void BatchForward::import_state(std::uint32_t slot, const AttentionState& s) {
    auto& m = *impl_;
    namespace attn = ds41::attn;
    auto& S = m.slots.at(slot);
    const auto fail = [](const std::string& what) { throw std::invalid_argument("deepseek41 batch forward: import_state: " + what); };
    if (s.layers.size() != m.options.layers) fail("layer count differs");
    if (s.tokens.size() != s.position || s.position == 0U) fail("token history length != position, or an empty state");
    if (s.position >= S.capacity) fail("the slot has no room (reserve it first)");
    for (std::uint32_t l = 0; l < m.options.layers; ++l) {
        const auto& r = m.roles[l];
        const auto& u = m.state_uses[l];
        auto& L = S.layers[l];
        const auto& T = s.layers[l];
        if (!u.ring && !u.kv && !u.compressor) continue;
        if (T.owns_kv != r.owns_kv || (r.owns_kv && T.ratio != r.ratio)) fail("layer " + std::to_string(l) + " differs");
        if (u.ring) {
            if (T.ring.size() != L.ring.bytes()) fail("layer " + std::to_string(l) + " differs");
            check(hipMemcpyAsync(L.ring.p, T.ring.data(), T.ring.size(), hipMemcpyHostToDevice, m.stream), "import ring");
        }
        if (u.kv) {
            const std::size_t entries = s.position / r.ratio;
            if (T.kv.size() != entries * attn::kKvEntryBytes || T.idx_keys.size() != entries * attn::kIdxEntryBytes) fail("caches of layer " + std::to_string(l));
            check(hipMemsetAsync(L.kv, 0, L.kv_bytes, m.stream), "import kv");
            check(hipMemsetAsync(L.idx, 0, L.idx_bytes, m.stream), "import idx");
            check(hipMemcpyAsync(L.kv, T.kv.data(), T.kv.size(), hipMemcpyHostToDevice, m.stream), "import kv");
            check(hipMemcpyAsync(L.idx, T.idx_keys.data(), T.idx_keys.size(), hipMemcpyHostToDevice, m.stream), "import idx");
        }
        if (u.compressor) {
            for (int k = 0; k < 2; ++k) {
                check(hipMemsetAsync(L.carry[k].p, 0, L.carry[k].bytes(), m.stream), "import carry");
                check(hipMemsetAsync(L.carry_valid[k].p, 0, L.carry_valid[k].bytes(), m.stream), "import carry");
            }
            L.carry_cur = 0;
            if (r.ratio == 2U && T.carry_valid) {
                if (T.carry.size() * 4U != L.carry[0].bytes()) fail("carry of layer " + std::to_string(l));
                check(hipMemcpyAsync(L.carry[0].p, T.carry.data(), L.carry[0].bytes(), hipMemcpyHostToDevice, m.stream), "import carry");
                check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(L.carry_valid[0].p), 1, 1, m.stream), "import carry");
            }
        }
    }
    S.hasher->reset();
    for (const auto t : s.tokens) S.hasher->advance(t);
    S.position = s.position;
    check(hipStreamSynchronize(m.stream), "import state");
}

AttentionState BatchForward::export_state(std::uint32_t slot, std::uint32_t kv_from) const {
    const auto& m = *impl_;
    namespace attn = ds41::attn;
    const auto& S = m.slots.at(slot);
    if (kv_from > S.position) throw std::invalid_argument("deepseek41 batch forward: export_state: kv_from beyond the position");
    AttentionState s;
    s.position = S.position;
    s.layers.resize(m.options.layers);
    std::vector<std::uint32_t> valid(m.options.layers, 0U);
    for (std::uint32_t l = 0; l < m.options.layers; ++l) {
        const auto& r = m.roles[l];
        const auto& u = m.state_uses[l];
        const auto& L = S.layers[l];
        auto& T = s.layers[l];
        T.owns_kv = r.owns_kv;
        T.owns_index = r.owns_index;
        T.ratio = r.ratio;
        T.topk_known = false;
        if (u.ring) {
            T.ring.resize(L.ring.bytes());
            check(hipMemcpyAsync(T.ring.data(), L.ring.p, L.ring.bytes(), hipMemcpyDeviceToHost, m.stream), "export ring");
        }
        if (u.kv) {
            if (kv_from % r.ratio != 0U) throw std::invalid_argument("deepseek41 batch forward: export_state: kv_from not a multiple of a ratio");
            const std::size_t first = kv_from / r.ratio, entries = S.position / r.ratio - first;
            T.kv.resize(entries * attn::kKvEntryBytes);
            T.idx_keys.resize(entries * attn::kIdxEntryBytes);
            if (entries != 0U) {
                check(hipMemcpyAsync(T.kv.data(), L.kv + first * attn::kKvEntryBytes, T.kv.size(), hipMemcpyDeviceToHost, m.stream), "export kv");
                check(hipMemcpyAsync(T.idx_keys.data(), L.idx + first * attn::kIdxEntryBytes, T.idx_keys.size(), hipMemcpyDeviceToHost, m.stream), "export idx");
            }
        }
        if (u.compressor && r.ratio == 2U) {
            T.carry.resize(L.carry[L.carry_cur].n);
            check(hipMemcpyAsync(T.carry.data(), L.carry[L.carry_cur].p, L.carry[L.carry_cur].bytes(), hipMemcpyDeviceToHost, m.stream), "export carry");
            check(hipMemcpyAsync(&valid[l], L.carry_valid[L.carry_cur].p, 4U, hipMemcpyDeviceToHost, m.stream), "export carry");
        }
    }
    check(hipStreamSynchronize(m.stream), "export state");
    for (std::uint32_t l = 0; l < m.options.layers; ++l)
        if (m.state_uses[l].compressor && m.roles[l].ratio == 2U) s.layers[l].carry_valid = valid[l] != 0U;
    return s;
}

const std::vector<std::uint32_t>& BatchForward::step(std::span<const BatchRow> rows) {
    if (impl_->options.first_layer != 0U)
        throw std::logic_error("deepseek41 batch forward: a pipeline TAIL only runs step_boundary");
    return run_step(rows, 0U, {}, 0U, nullptr);
}

const std::vector<std::uint32_t>& BatchForward::step(std::span<const BatchRow> rows, std::uint64_t sampled_rows,
                                                    std::span<TokenSampler* const> samplers) {
    if (impl_->options.first_layer != 0U)
        throw std::logic_error("deepseek41 batch forward: a pipeline TAIL only runs step_boundary");
    return run_step(rows, 0U, {}, 0U, nullptr, sampled_rows, samplers);
}

std::vector<ds41::pipe::Boundary> BatchForward::step_front(std::span<const BatchRow> rows, std::uint32_t cut) {
    if (impl_->options.first_layer != 0U)
        throw std::logic_error("deepseek41 batch forward: a pipeline TAIL cannot run step_front");
    if (cut == 0U || cut >= impl_->options.layers) throw std::invalid_argument("deepseek41 batch forward: a FRONT step stops at a layer in [1, layers)");
    std::vector<ds41::pipe::Boundary> out;
    (void)run_step(rows, 0U, {}, cut, &out);
    return out;
}

const std::vector<std::uint32_t>& BatchForward::step_boundary(std::span<const BatchRow> rows, std::uint32_t first_layer,
                                                              std::span<const ds41::pipe::Boundary> boundaries) {
    if (first_layer == 0U || first_layer >= impl_->options.layers)
        throw std::invalid_argument("deepseek41 batch forward: a pipeline TAIL step starts at a layer in [1, layers)");
    if (impl_->options.first_layer != 0U && first_layer != impl_->options.first_layer)
        throw std::invalid_argument("deepseek41 batch forward: step_boundary cut differs from the loaded first_layer");
    if (boundaries.empty()) throw std::invalid_argument("deepseek41 batch forward: a pipeline TAIL step needs the boundaries of its segments");
    return run_step(rows, first_layer, boundaries, 0U, nullptr);
}

const std::vector<std::uint32_t>& BatchForward::run_step(std::span<const BatchRow> rows, std::uint32_t first_layer,
                                                         std::span<const ds41::pipe::Boundary> boundaries, std::uint32_t front_cut,
                                                         std::vector<ds41::pipe::Boundary>* front_out, std::uint64_t sampled_rows,
                                                         std::span<TokenSampler* const> samplers) {
    auto& m = *impl_;
    const auto& c = m.model.config;
    namespace attn = ds41::attn;
    const auto R = static_cast<std::uint32_t>(rows.size());
    if (R == 0U || R > m.row_capacity) throw std::invalid_argument("deepseek41 batch forward: rows exceed the configured step limit");
    // Doorbells on a private stream while this step is in flight (strix/device/dispatch_keepalive.hpp).
    const auto keepalive = m.keepalive ? std::optional<::strix::device::HipDispatchKeepalive::Scope>(m.keepalive->scope()) : std::nullopt;
    const auto all_rows = batch_rows::wire_all_rows(R);
    if (sampled_rows != 0U && (!m.options.sampling || (sampled_rows & ~all_rows) != 0U || first_layer != 0U || front_cut != 0U))
        throw std::invalid_argument("deepseek41 batch forward: invalid sampled row mask");
    // A forward with sampling keeps its limit within sampled_mask_rows (64, refused at load otherwise), so this holds
    // for every step a planner makes; a direct caller's mask is checked before any device work.
    if (!batch_rows::sampled_rows_admitted(sampled_rows, R))
        throw std::invalid_argument("deepseek41 batch forward: more sampled rows than one step carries");
    std::array<std::uint32_t, extended_max_rows> sample_indices{};
    std::size_t sample_count = 0;
    // segments: the runs of equal slots; a slot may hold one run only, at consecutive positions from its position
    struct Segment {
        std::uint32_t slot, first, count, position;
    };
    std::vector<Segment> segments;
    for (std::uint32_t r = 0; r < R; ++r) {
        if (m.options.sampling) m.sampling_inputs.at(r) = rows[r].token;
        if (rows[r].slot >= m.slots.size()) throw std::invalid_argument("deepseek41 batch forward: no such slot");
        if (rows[r].token >= c.vocab_size) throw std::invalid_argument("deepseek41 batch forward: token outside the vocabulary");
        if ((sampled_rows & wire_row_bit(r)) != 0U) {
            const auto slot = rows[r].slot;
            if (m.options.rank == 0U && (slot >= samplers.size() || samplers[slot] == nullptr))
                throw std::invalid_argument("deepseek41 batch forward: sampled row has no request sampler");
            if (slot < 64U && ((score_slots_ >> slot) & 1U) != 0U)
                throw std::invalid_argument("deepseek41 batch forward: sampled rows do not support greedy scores");
            sample_indices[sample_count++] = r;
        }
        if (!segments.empty() && segments.back().slot == rows[r].slot) {
            ++segments.back().count;
            continue;
        }
        for (const auto& s : segments)
            if (s.slot == rows[r].slot) throw std::invalid_argument("deepseek41 batch forward: the rows of a slot must be consecutive");
        segments.push_back({rows[r].slot, r, 1U, m.slots[rows[r].slot].position});
    }
    for (const auto& s : segments)
        if (s.count > max_rows) throw std::invalid_argument("deepseek41 batch forward: one request's segment has at most 8 rows");
    for (const auto& s : segments)
        if (s.position + s.count > m.slots[s.slot].capacity) throw std::out_of_range("deepseek41 batch forward: a request's context is full");
    // pipeline TAIL (step_boundary): one boundary per segment, at its position, with its rows' tokens and the cut's sections
    const bool tail = first_layer != 0U;
    // Resolve before either segment or whole-pass capture. Both graph keys include the effective schedule.
    const bool dual_half_sum = R == 1U && !m.distributed() && !tail && !front_cut && !m.shexp_tp &&
        m.shared_mode == 0 && ::strix::envcfg::flag("STRIX_DS41_HALF_SUM_DUAL", false, EnvFlagMatch::exact);
    ds41::pipe::BoundaryPlan cut;
    if (tail) {
        if (boundaries.size() != segments.size())
            throw std::invalid_argument("deepseek41 batch forward: " + std::to_string(boundaries.size()) + " boundaries for " +
                                        std::to_string(segments.size()) + " segments");
        cut = ds41::pipe::plan_boundary(m.model.layers, first_layer);
        const auto geo = ds41::pipe::boundary_geometry(c);
        for (std::size_t i = 0; i < segments.size(); ++i) {
            const auto& g = segments[i];
            const auto& b = boundaries[i];
            if (b.position != g.position || b.rows != g.count || b.tokens.size() != g.count)
                throw std::invalid_argument("deepseek41 batch forward: the boundary of slot " + std::to_string(g.slot) + " is at position " +
                                            std::to_string(b.position) + " x " + std::to_string(b.rows) + ", its segment at " +
                                            std::to_string(g.position) + " x " + std::to_string(g.count));
            for (std::uint32_t k = 0; k < g.count; ++k)
                if (b.tokens[k] != rows[g.first + k].token)
                    throw std::invalid_argument("deepseek41 batch forward: a boundary's tokens differ from its segment's rows");
            ds41::pipe::validate_boundary(b, cut, geo);
        }
    }
    const std::uint32_t H = c.hidden_size, hc = c.hc_mult, K = c.num_experts_per_tok, I = c.moe_intermediate_size;
    const std::uint32_t V = c.vocab_size, W = m.row_capacity;
    hipStream_t st = m.stream;
    // STRIX_DS41_DECODE_XPORT=channel: the transport is leased to the Channel for this step (plain TP steps only: the
    // pipeline FRONT / TAIL halves keep the communicator). Logit gathers use the same bounded Channel byte exchanges.
    // A communicator still holding a
    // staged view (none between steps today) declines the step, counted in decode_xport_declined.
    bool channel_step = m.decode_xport && !tail && front_cut == 0U;
    if (channel_step) {
        try {
            m.options.communicator->release_transport(st);
        } catch (const std::logic_error&) {
            channel_step = false;
            ++m.decode_xport_declined;
        }
    }
    ds41::check_decode_xport_step(m.decode_xport, channel_step, m.options.slice_logits || m.options.gather_logits);
    if (channel_step && !m.decode_channel) {
        prefill_xport::Exchange::Options opt;
        opt.rank = m.options.rank;
        opt.stream = st;
        opt.capacity = m.decode_channel_capacity;  // slot follows W (configured max_rows), not live R; floor 1 MiB
        opt.depth = 4;                         // two layers of o_b + half-sum exchanges in flight
        opt.zero_copy = true;                  // zero-copy slots on a transport that offers them (RDMA)
        opt.eager_bytes = m.decode_eager ? opt.capacity : 0U;  // xport-decode-eager: latency-bound frames, same bits
        // Resolve only small-spin (not full from_env()) so Traits::kSmallProgress and STRIX_XPORT_SMALL_SPIN apply
        // without altering other decode channel options.
        opt.small_spin = xport::SmallProgressPolicy::resolve(envcfg::lookup_unrecorded("STRIX_XPORT_SMALL_SPIN"),
                                                             prefill_xport::Traits::kSmallProgress)
                             .on(opt.eager_bytes);
        if (m.run_ahead) {
            const auto frames = [&](std::size_t bytes) { return bytes / opt.capacity + (bytes % opt.capacity != 0U); };
            const auto hidden = std::size_t{W} * H * sizeof(float);
            const auto head = std::size_t{W} * V * sizeof(float);
            // Count submitted wire jobs, including chunks, independently of the device payload rings.
            opt.run_ahead_jobs = 1U;  // the deferred CRC seal
            for (const auto& instruction : m.plan.steps) {
                switch (instruction.op) {
                case Op::engram:
                    opt.run_ahead_jobs += frames(std::size_t{W} * m.model.engram.rows_per_token() * 264U) +
                                          frames(hidden * (hc + 1U));
                    break;
                case Op::o_b: opt.run_ahead_jobs += frames(hidden) + ob_split(H); break;
                case Op::shared_expert: opt.run_ahead_jobs += frames(std::size_t{W} * I * sizeof(float)) + 1U; break;
                case Op::combine: opt.run_ahead_jobs += frames(hidden) + m.half_sum_chunks - 1U; break;
                case Op::head: opt.run_ahead_jobs += W + frames(head); break;
                case Op::argmax: opt.run_ahead_jobs += 2U + frames(head); break;
                default: break;
                }
            }
        }
        m.decode_channel = std::make_unique<prefill_xport::Exchange>(m.options.communicator->transport(), opt);
        m.decode_wire = std::make_unique<prefill_xport::Communicator>(m.options.communicator, m.decode_channel.get(), m.decode_runtime);
    }
    prefill_xport::Communicator legacy_wire(m.options.communicator, nullptr, m.decode_runtime);
    auto& wire = channel_step ? *m.decode_wire : legacy_wire;
    if (channel_step) ++m.decode_xport_steps;
    const auto t_step = std::chrono::steady_clock::now();
    if (!m.trace && ds41::StepTrace::env_level() != 0) {
        m.trace = std::make_unique<ds41::StepTrace>(ds41::StepTrace::env_level(), m.options.rank);
        m.trace_events.events.resize(m.plan.steps.size() + 1U);
        for (auto& event : m.trace_events.events) check(hipEventCreate(&event), "batch trace event");
    }
    auto* tr = m.trace.get();
    using exec::GraphRoute;
    const auto caller = exec::current_graph_route();
    const auto route = m.options.cohort_graphs ? (R > max_rows ? GraphRoute::cohort_wide : GraphRoute::cohort)
                     : caller == GraphRoute::untracked ? GraphRoute::plain : caller;
    const exec::GraphRouteScope target_route(route);
    const bool run_ahead_step = channel_step && m.run_ahead && !tr && !m.options.layer_timing && sampled_rows == 0U;
    const bool want_logits = sampled_rows != 0U || score_slots_ != 0U ||
                             m.options.gather_logits || m.options.slice_logits;
    const bool use_screened_head = m.screened_head && m.screened_head->usable() && !m.distributed() &&
                                   !want_logits && R <= m.screened_head->max_lanes();
    if (m.screened_head && !use_screened_head)
        profile::record_decline({"ds41-screened-lm-head", "screened", "dense",
            profile::DeclineOrigin::request, "",
            want_logits ? "sampling, scores or logits requested" : "screened head unavailable for this width"},
            std::cerr);
    auto* const logit_reply = run_ahead_step ? m.run_ahead_logits.p : m.logits_host.data();
    if (tr) tr->begin(R);
    const auto comm_at_start = m.distributed() ? m.options.communicator->stats() : dist::CommunicatorStats{};
    stats_ = BatchStepStats{};
    stats_.rows = R;
    stats_.segments = static_cast<std::uint32_t>(segments.size());

    // ---- per-row inputs: token, position, RoPE rows, Engram rows (each row from its own request's history) ----
    std::vector<std::uint32_t> row_pos(R);
    for (const auto& s : segments)
        for (std::uint32_t k = 0; k < s.count; ++k) row_pos[s.first + k] = s.position + k;
    for (std::uint32_t r = 0; r < R; ++r) {
        m.token_pinned.p[r] = rows[r].token;
        m.pos_pinned.p[r] = row_pos[r];
        m.pos64_pinned.p[r] = row_pos[r];
        m.rope_pinned.p[r] = attn::rope_row(attn::RopeKind::window, row_pos[r]);
        m.rope_pinned.p[W + r] = attn::rope_row(attn::RopeKind::compressed, row_pos[r]);
        m.rope_pinned.p[2U * W + r] = attn::rope_row(attn::RopeKind::compressed, row_pos[r] / 2U * 2U);
    }
    m.flush_engram_speculative();
    bool speculative_pass = false;
    for (const auto& g : segments) {
        if (g.count > 1U) {
            speculative_pass = true;
            break;
        }
    }
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (m.native) {
        if (!m.last_segments.empty()) {
            std::uint64_t accepted_mask = 0ULL;
            for (const auto& g : m.last_segments) {
                for (std::uint32_t k = 0; k < g.count && g.first + k < 64U; ++k)
                    accepted_mask |= std::uint64_t{1} << (g.first + k);
            }
            m.native->commit_deferred_admit_mask(accepted_mask);
        }
        m.native->hint_window({m.token_pinned.p, R});
    }
    std::unique_lock<std::mutex> pass_lock;
    if (m.native && m.options.allow_graphs && !tail && !front_cut && !tr && !m.options.layer_timing && !run_ahead_step)
        pass_lock = m.native->prepare_pass(R, speculative_pass);
    const bool native_pass = pass_lock.owns_lock();
    const auto& segment = segments.front();
    // The prediction ABI requires an exact promise before the export.
    // Gate L+1 shadow advice on L+1's own retired miss history (not L's), so
    // a warm layer L never suppresses lookahead for a cold layer L+1.
    std::array<unsigned, 40> probe{};
    bool cold_pass = false;
    if (native_pass && !m.distributed() && segments.size() == 1 && !m.shexp_tp) {
        for (unsigned l = 0; l + 1U < probe.size(); ++l) {
            const auto misses = m.native->last_misses(l + 1U);
            if (misses < 2 || m.model.layers[l + 1].engram) continue;
            probe[l] = misses >= 4 && segment.position >= 16 && m.trellis_attn.empty() && m.hybrid_scratch.p == nullptr ? 2U : 1U;
            cold_pass = true;
        }
    }
    // Bound the score grids by a fixed bucket. The kernels still read
    // exact positions and the selection regime must not change in a bucket.
    const auto last_row = segment.position + R;
    const auto pass_grid = std::min(m.options.max_positions, (last_row + 255U) & ~255U);
    const bool whole_graph = !cold_pass && native_pass && !m.distributed() && segments.size() == 1 && !sampled_rows &&
        !score_slots_ && !m.options.slice_logits && segment.position >= 8U &&
        last_row != 2 * attn::kTopK + 1U && pass_grid <= attn::kCandBlocks * attn::kCandBlockSize &&
        attn::hip::index_direct();
#else
    constexpr unsigned pass_grid = 0;
    constexpr bool whole_graph = false;
#endif
    const auto upload_rows = [&] {
        check(hipMemcpyAsync(m.token.p, m.token_pinned.p, R * 4U, hipMemcpyHostToDevice, st), "tokens");
        check(hipMemcpyAsync(m.pos.p, m.pos_pinned.p, R * 4U, hipMemcpyHostToDevice, st), "positions");
        check(hipMemcpyAsync(m.pos64.p, m.pos64_pinned.p, R * 8U, hipMemcpyHostToDevice, st), "positions");
        check(hipMemcpyAsync(m.rope_rows.p, m.rope_pinned.p, 3U * W * sizeof(attn::RopeRow), hipMemcpyHostToDevice, st), "rope rows");
    };
    if (!whole_graph) upload_rows();
    const attn::RopeRow* rope_window = m.rope_rows.p;
    const attn::RopeRow* rope_compressed = m.rope_rows.p + W;
    const attn::RopeRow* rope_group = m.rope_rows.p + 2U * W;
    const auto& e = m.model.engram;
    const std::uint32_t cols = e.rows_per_token(), engram_layers = static_cast<std::uint32_t>(e.layer_ids.size());
    std::uint32_t engram_in_range = 0;  // Engram layers of the range (a prefix of layer_ids)
    const std::uint32_t layer_end = front_cut != 0U ? front_cut : m.options.layers;  // a FRONT step stops before layer front_cut
    while (engram_in_range < engram_layers && e.layer_ids[engram_in_range] < layer_end) ++engram_in_range;
    std::uint32_t engram_first = 0;  // a TAIL step reads layer_ids [engram_first, engram_in_range) only
    while (engram_first < engram_in_range && e.layer_ids[engram_first] < first_layer) ++engram_first;
    const bool has_reader = m.has_engram_reader();
    const bool engram_async = !whole_graph && m.engram_async && has_reader && engram_in_range > engram_first;
    const bool engram_peer_rows = engram_async && m.engram_from_lead;
    const bool rows_from_lead = engram_peer_rows && m.options.rank != 0U;
    const bool local_lookup = !rows_from_lead && engram_in_range > engram_first;
    if (local_lookup && has_reader) (void)m.ensure_engram_reader();
    const bool speculative_engram = speculative_pass && front_cut == 0U;
    const auto per_token = std::size_t{engram_layers} * cols;
    std::vector<std::uint64_t> engram_rows(local_lookup ? R * per_token : 0U);
    for (std::uint32_t r = 0; r < R; ++r) {
        auto& hasher = *m.slots[rows[r].slot].hasher;
        if (local_lookup) hasher.push(rows[r].token, std::span(engram_rows).subspan(r * per_token, per_token));
        else hasher.advance(rows[r].token);
    }
    // STRIX_DS41_ENGRAM_ASYNC (DeviceForward::step_window): layer li's rows in [row][column] order, read straight into
    // its pinned staging on a reusable persistent worker thread (engram::StepWorker); Op::engram of the layer waits for
    // them and uploads them. The previous step ended synchronised.
    // engram_spec_guard is declared before engram_io: on unwinding, engram_io joins the worker first, then any staged
    // speculative misses from the failed step are discarded.
    std::vector<std::vector<ds41::EngramRowRequest>> layer_requests(engram_async && local_lookup ? engram_in_range : 0U);
    double engram_read_seconds = 0.0;
    struct EngramSpecGuard {
        ds41::EngramRowReader* reader = nullptr;
        bool armed = false;
        ~EngramSpecGuard() {
            if (armed && reader != nullptr) reader->discard_speculative();
        }
    } engram_spec_guard;
    engram::StepWorker::Active engram_io;
    if (engram_async && local_lookup) {
        for (std::uint32_t li = engram_first; li < engram_in_range; ++li) {
            layer_requests[li].reserve(std::size_t{R} * cols);
            for (std::uint32_t r = 0; r < R; ++r)
                for (std::uint32_t k = 0; k < cols; ++k)
                    layer_requests[li].push_back({li, engram_rows[(std::size_t{r} * engram_layers + li) * cols + k]});
        }
        if (speculative_engram) {
            engram_spec_guard.reader = m.engram_reader.get();
            engram_spec_guard.armed = true;
        }
        m.run_ahead_engram->publish(0U);
        engram_io = m.engram_worker.start([&](engram::StepWorker&) {
            const auto t0 = std::chrono::steady_clock::now();
            std::uint32_t li = engram_first;
            try {
                for (; li < engram_in_range; ++li) {
                    std::uint8_t* out = m.erows_pinned.p + std::size_t{li} * R * cols * 264U;
                    if (speculative_engram)
                        m.engram_reader->read_speculative(layer_requests[li], {out, layer_requests[li].size() * 264U}, cols, 0U);
                    else
                        m.engram_reader->read(layer_requests[li], {out, layer_requests[li].size() * 264U});
                    m.run_ahead_engram->publish(std::uint64_t{li} + 1U);
                }
            } catch (...) {
                if (m.options.communicator) {
                    try {
                        m.options.communicator->transport().abort_pair(
                            {m.options.rank, pair::FailureReason::worker}, "deepseek41: Engram read failed");
                    } catch (...) {}
                }
                const auto stride = std::size_t{R} * cols * 264U;
                std::fill_n(m.erows_pinned.p + std::size_t{li} * stride,
                            std::size_t{engram_in_range - li} * stride, std::uint8_t{0});
                m.run_ahead_engram->publish(engram_in_range);
                throw;
            }
            engram_read_seconds = seconds_since(t0);
        }, engram_first);
    }
    if (engram_in_range > engram_first && !engram_async) {
        const std::uint32_t engram_count = engram_in_range - engram_first;
        if (m.engram_reader) {  // every Engram layer of the range, every row, in one batch from the NVMe (O_DIRECT)
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<ds41::EngramRowRequest> requests;
            requests.reserve(std::size_t{R} * engram_count * cols);
            for (std::uint32_t r = 0; r < R; ++r)
                for (std::uint32_t li = engram_first; li < engram_in_range; ++li)
                    for (std::uint32_t k = 0; k < cols; ++k) requests.push_back({li, engram_rows[(std::size_t{r} * engram_layers + li) * cols + k]});
            m.engram_bytes.resize(requests.size() * 264U);
            if (speculative_engram) {
                engram_spec_guard.reader = m.engram_reader.get();
                engram_spec_guard.armed = true;
                m.engram_reader->read_speculative(requests, m.engram_bytes, std::size_t{engram_count} * cols, 0U);
            } else {
                m.engram_reader->read(requests, m.engram_bytes);
            }
            stats_.engram_seconds = seconds_since(t0);
        }
        for (std::uint32_t li = engram_first; li < engram_in_range; ++li)  // [layer][row][column]
            for (std::uint32_t r = 0; r < R; ++r) {
                std::uint8_t* out = m.erows_pinned.p + ((std::size_t{li} * R + r) * cols) * 264U;
                if (m.engram_reader) {
                    std::copy_n(m.engram_bytes.data() + (std::size_t{r} * engram_count + (li - engram_first)) * cols * 264U, std::size_t{cols} * 264U,
                                out);
                } else {
                    const auto table = m.host_tensor("blk." + std::to_string(e.layer_ids[li]) + ".engram_embd.weight");
                    for (std::uint32_t k = 0; k < cols; ++k)
                        std::copy_n(table.data() + engram_rows[(std::size_t{r} * engram_layers + li) * cols + k] * 264U, 264, out + std::size_t{k} * 264U);
                }
            }
        const std::size_t skip = std::size_t{engram_first} * R * cols * 264U;  // layers before the range: never read
        if (!whole_graph) check(hipMemcpyAsync(m.erows.p + skip, m.erows_pinned.p + skip, std::size_t{engram_count} * R * cols * 264U, hipMemcpyHostToDevice, st),
              "engram rows");
    }

    // pipeline TAIL: the boundary of every segment (rows [g.first, g.first + g.count) of the step): the stream after layer
    // first_layer - 1 and its FFN mix into the step's rows, the KV entries the FRONT completed into the slot's own caches
    // of the source layers, the top-k rows into the scratch of their index sources and the candidate rows into the
    // segment's part of the candidate pool (as the source layer's selection leaves them in a whole step)
    std::vector<std::vector<std::uint32_t>> boundary_topk;  // host staging, alive until the step's synchronisation
    std::vector<std::vector<std::uint32_t>> boundary_cand;  // the same for the candidate rows (the wire bytes as bit rows)
    if (tail) {
        namespace pipe = ds41::pipe;
        const std::size_t row_floats = std::size_t{hc} * H;
        for (std::size_t i = 0; i < segments.size(); ++i) {
            const auto& g = segments[i];
            const auto& b = boundaries[i];
            check(hipMemcpyAsync(m.streams[m.cur].p + std::size_t{g.first} * row_floats, b.stream_data(), std::size_t{g.count} * row_floats * 4U,
                                 hipMemcpyHostToDevice, st),
                  "boundary stream");
            const auto* mix = b.find(pipe::SectionKind::mix_ffn, first_layer - 1U);
            static_assert(sizeof(ds41::HcMix) == (2U * ds41::hc_copies + ds41::hc_copies * ds41::hc_copies) * 4U, "HcMix is pre, post, comb");
            check(hipMemcpyAsync(m.mix_ffn.p + g.first, mix->bytes.data(), mix->bytes.size(), hipMemcpyHostToDevice, st), "boundary mix");
            for (const auto& src : cut.kv_sources) {
                const auto* k = b.find(pipe::SectionKind::kv_entries, src.layer);
                const auto& L = m.slots[g.slot].layers[src.layer];
                const std::size_t n = k->count;
                if ((std::size_t{k->first} + n) * attn::kKvEntryBytes > L.kv_bytes || (std::size_t{k->first} + n) * attn::kIdxEntryBytes > L.idx_bytes)
                    throw std::out_of_range("deepseek41 batch forward: boundary KV entries past the slot's caches");
                if (n == 0U) continue;
                check(hipMemcpyAsync(L.kv + std::size_t{k->first} * attn::kKvEntryBytes, k->bytes.data(), n * attn::kKvEntryBytes,
                                     hipMemcpyHostToDevice, st),
                      "boundary kv");
                check(hipMemcpyAsync(L.idx + std::size_t{k->first} * attn::kIdxEntryBytes, k->bytes.data() + n * attn::kKvEntryBytes,
                                     n * attn::kIdxEntryBytes, hipMemcpyHostToDevice, st),
                      "boundary index keys");
            }
            for (const auto& src : cut.topk_sources) {
                const auto* k = b.find(pipe::SectionKind::topk, src.layer);
                auto& host = boundary_topk.emplace_back(std::size_t{g.count} * (1U + attn::kTopK), 0U);  // [counts][ids count x top-k]
                std::size_t at = 0;
                const auto word = [&] {
                    std::uint32_t v;
                    std::memcpy(&v, k->bytes.data() + at, 4);
                    at += 4U;
                    return v;
                };
                for (std::uint32_t r = 0; r < g.count; ++r) {
                    const auto n = host[r] = word();
                    for (std::uint32_t j = 0; j < n; ++j) host[g.count + std::size_t{r} * attn::kTopK + j] = word();
                }
                auto& X = m.scratch[src.layer];
                check(hipMemcpyAsync(X.idx_count.p + g.first, host.data(), std::size_t{g.count} * 4U, hipMemcpyHostToDevice, st), "boundary top-k");
                check(hipMemcpyAsync(X.idx.p + std::size_t{g.first} * attn::kTopK, host.data() + g.count, std::size_t{g.count} * attn::kTopK * 4U,
                                     hipMemcpyHostToDevice, st),
                      "boundary top-k");
            }
            if (cut.candidate_source >= 0) {
                const auto* k = b.find(pipe::SectionKind::candidates, static_cast<std::uint32_t>(cut.candidate_source));
                // the wire carries one byte per block (k->first per row); the pool holds the same membership as bit rows
                namespace bits = ::strix::attn::candidate_bits;
                const std::size_t row_words = static_cast<std::size_t>(bits::words(k->first));
                if (row_words > m.cand_words) throw std::out_of_range("deepseek41 batch forward: boundary candidates past the segment's pool");
                if (!k->bytes.empty()) {
                    auto& host = boundary_cand.emplace_back(std::size_t{g.count} * row_words, 0U);
                    bits::pack_rows(k->bytes.data(), g.count, k->first, host.data());
                    check(hipMemcpyAsync(m.candidates.p + std::size_t{g.first} * m.cand_words, host.data(), host.size() * sizeof(bits::Word),
                                         hipMemcpyHostToDevice, st),
                          "boundary candidates");
                }
            }
        }
        m.identity_pre = false;  // layer first_layer - 1's FFN ran: its pre collapses layer first_layer's attention input
    }

    if (m.options.layer_timing) stats_.layer_seconds.assign(m.options.layers, 0.0);
    stats_.union_experts.assign(m.options.layers, 0U);
    stats_.max_rows_per_expert.assign(m.options.layers, 0U);
    auto t_layer = std::chrono::steady_clock::now();
    std::int32_t timed_layer = -1;
    const auto stream_now = [&] { return m.streams[m.cur].p; };
    const bool tp = m.distributed() && m.options.tp_attention;
    const std::uint32_t heads_local = tp ? c.num_attention_heads / 2U : c.num_attention_heads;
    const std::size_t D = attn::kHeadDim;
    constexpr unsigned kDense6LaneRows = strix::hip_rot_lut::kMaxRowsValu;
    static_assert(kDense6LaneRows == ds41::hybrid_rot_lut::batch_dense6_lane_rows);
    const bool dense6_active =
        !m.hybrid_linear_identity.empty() && ds41::hybrid_rot_lut::batch_dense6_admits_rows(R, m.hybrid_dense6_max_rows);
    const auto linear6 = [&](const std::string& name, const float* input, float* output) {
        const auto* site = m.hybrid.matrix(name);
        if (!site || !m.hybrid.launch(site->device.view(), site->role, weight::hybrid_rot_lut::Pass::decode,
                                     input, R, output, st, kDense6LaneRows))
            throw std::logic_error("deepseek41: missing admitted rot-lut6 projection " + name);
    };
    // The shared expert on queue qs: st, or m.shared_stream under STRIX_DS41_SHARED_OVERLAP (see Op::shared_expert).
    // It reads x (and the A8 of x) and writes only its own scratch (hybrid_scratch, tr_gate/tr_up/tr_act or
    // sh_act_*) and m.shared; none of them is read or written by the router or the routed experts.
    const auto enqueue_shared_on = [&](const auto& s, hipStream_t qs) {
        if (dense6_active && m.hybrid_scratch.p) {
            if (const auto* gate_site = m.hybrid.matrix(s.weights[0])) {
                const auto* up_site = m.hybrid.matrix(s.weights[1]);
                const auto* down_site = m.hybrid.matrix(s.weights[2]);
                if (!up_site || !down_site)
                    throw std::logic_error("deepseek41: incomplete admitted rot-lut6 shared expert " + s.weights[0]);
                float* gate = m.hybrid_scratch.p;
                float* up = gate + std::size_t{R} * I;
                const strix::hip_rot_lut::IntegerTarget targets[2] = {
                    {&gate_site->device.view(), gate},
                    {&up_site->device.view(), up},
                };
                if (!m.hybrid.launch_integer_group(gate_site->role, weight::hybrid_rot_lut::Pass::decode, m.x.p, R, H, 2U,
                                                   [&](std::size_t i) { return targets[i]; }, qs, kDense6LaneRows) ||
                    !m.hybrid.launch_swiglu_integer(down_site->device.view(), down_site->role,
                                                    weight::hybrid_rot_lut::Pass::decode, gate, up, R,
                                                    static_cast<float>(c.swiglu_limit), m.shared.p, qs, kDense6LaneRows))
                    throw std::logic_error("deepseek41: failed admitted rot-lut6 shared expert " + s.weights[0]);
                return;
            }
        }
        if (const auto* gate = m.trellis_site(s.weights[0])) {  // trellis (ds41-trellis-k5-v1:shexp): F32 x, no A8
            if (const auto it = m.trellis_shared_halves.find(s.layer); it != m.trellis_shared_halves.end()) {
                if (ds41::trellis_shared_grouped_enabled() && I == 2304U) {
                    // STRIX_DS41_SHARED_GROUPED: two SwiGLU pair launches write tr_act directly (same products and bits)
                    ds41::enqueue_trellis_shared_swiglu(it->second.data(), m.x.p, m.tr_act.p, R,
                                                        static_cast<float>(c.swiglu_limit), qs);
                } else {
                    for (std::size_t k = 0; k < 4U; ++k)
                        ds41::enqueue_trellis_linear(*it->second[k], m.x.p,
                            (k < 2U ? m.tr_gate.p : m.tr_up.p) + (k % 2U) * 1152U, R, H, I, false, qs);
                    ds41::enqueue_swiglu_f32(m.tr_gate.p, m.tr_up.p, R, I, static_cast<float>(c.swiglu_limit), m.tr_act.p, qs);
                }
            } else {
                ds41::enqueue_trellis_linear(*gate, m.x.p, m.tr_gate.p, R, H, I, false, qs);
                ds41::enqueue_trellis_linear(*m.trellis_site(s.weights[1]), m.x.p, m.tr_up.p, R, H, I, false, qs);
                ds41::enqueue_swiglu_f32(m.tr_gate.p, m.tr_up.p, R, I, static_cast<float>(c.swiglu_limit), m.tr_act.p, qs);
            }
            ds41::enqueue_trellis_shared_down(*m.trellis_site(s.weights[2]), m.tr_act.p, I, m.shared.p, H, R, qs);
            return;
        }
        const auto& sr = m.shared_routes.at(R);
        const auto gu_fmt = m.fmt_of(s.weights[0]), down_fmt = m.fmt_of(s.weights[2]);
        const auto gate_row = row_bytes(gu_fmt, H), down_row = row_bytes(down_fmt, I);
        ds41::GateUpView gu;
        m.set_table(gu, s.weights[0]);
        const auto window = ds41::shared_weight_window(I, gate_row, down_row, m.shared_mode == 2, m.options.rank);
        gu.gate = m.dev(s.weights[0]) + window.gate_up_offset;
        gu.up = m.dev(s.weights[1]) + window.gate_up_offset;
        gu.expert_stride_bytes = gate_row * I;
        gu.row_bytes = gate_row;
        gu.hidden = H;
        gu.inter = window.inter;
        gu.routes = {sr.experts.p, sr.begins.p, sr.rows.p, sr.slots.p, sr.count, sr.max_rows};
        gu.codes = m.codes.p;
        gu.deltas = m.deltas.p;
        gu.limit = static_cast<float>(c.swiglu_limit);
        gu.act_codes = m.sh_act_codes.p;
        gu.act_deltas = m.sh_act_deltas.p;
        gu.act_sums = m.sh_act_sums.p;
        ds41::enqueue_gate_up(gu_fmt, gu, qs);
        ds41::RoutesProductView dv;
        m.set_table(dv, s.weights[2]);
        dv.weights = m.dev(s.weights[2]) + window.down_offset;
        dv.expert_stride_bytes = down_row * H;
        dv.row_bytes = down_row;
        dv.width = window.inter;
        dv.outputs = H;
        dv.routes = {sr.experts.p, sr.begins.p, sr.slots.p, sr.slots.p, sr.count, sr.max_rows};
        dv.codes = m.sh_act_codes.p;
        dv.deltas = m.sh_act_deltas.p;
        dv.out = m.shared.p;
        ds41::enqueue_routes_product(down_fmt, dv, qs);
    };
    const auto enqueue_shared = [&](const auto& s) { enqueue_shared_on(s, st); };
    // STRIX_DS41_SHARED_OVERLAP=1 (exact, default off; admitted at load, see Impl::shared_stream): the shared expert on
    // its own queue, forked from st after the A8 of x and joined back into st after the routed experts (before the
    // combine or any other step reads m.shared). Every kernel keeps its inputs, outputs and arithmetic: same bits.
    const bool overlap_shared = m.shared_stream != nullptr && !m.shexp_tp && m.shared_mode == 0;
    bool shared_forked = false;  // the shared expert of the current layer is on m.shared_stream, not yet joined
    const auto join_shared = [&] {
        if (!shared_forked) return;
        check(hipEventRecord(m.shared_join, m.shared_stream), "shared overlap join");
        check(hipStreamWaitEvent(st, m.shared_join, 0), "shared overlap join wait");
        shared_forked = false;
    };
    const Step* deferred_shared = nullptr;
    // STRIX_DS41_HC_SITE=1 / STRIX_DS41_QA_KV=1: as DeviceForward (one enqueue_hc_site per hyper-connection boundary,
    // q_a and kv in one launch over one A8 of the attention input), same bits. HC_SITE is off with layer timing.
    static const bool hc_site_flag = strix::envcfg::flag("STRIX_DS41_HC_SITE", true);
    // QA_KV is OFF in BatchForward: with it every request generated one repeated token in P12 (57328), while the
    // in-batch gate compared two wrong runs. Only STRIX_DS41_BATCH_QA_KV=1 enables it,
    // for investigating the fix; DeviceForward also keeps QA_KV off after P15 timing.
    // The Q8 pair already excludes trellis KV sites below; that guard alone does not close the P12 finding.
    static const bool qa_kv_flag = strix::envcfg::flag("STRIX_DS41_BATCH_QA_KV", false);
    const bool fuse_hc = hc_site_flag && !m.options.layer_timing;
    const bool fuse_qa_kv = qa_kv_flag;
    // STRIX_DS41_ATTN_A8 (default on; =0 or STRIX_DS41_BASELINE=1 off): the attention combine writes o_a's input A8
    // and o_a's product kernel o_b's, same bits.
    static const bool attn_a8 = strix::envcfg::flag("STRIX_DS41_ATTN_A8", true);
    // STRIX_DS41_BATCH_SEGMENTS (default on since P17.2, =0 off): the stateful attention kernels of every request segment
    // in one launch per kernel (enqueue_*_segments), each segment's blocks unchanged, same bits. The segment views below
    // hold one view per request of the configured step limit (8, or 16 with STRIX_DS41_BATCH_ROWS16=1); the device side
    // flushes a launch every attn::hip::kMaxSegments views, so 16 requests are two launches per kernel instead of 16.
    static const bool batch_segments = strix::ds41::batch_segments_default();
    // sub_low/sub_high (both or neither): the sublayer input is the canonical rank sum (sub + sub_low) + sub_high, read in
    // place by the expansion (HcSiteView::sub_low); the three buffers stay unwritten until the expansion is enqueued.
    struct PendingPost {
        bool on = false;
        const float* sub = nullptr;
        const float* sub_low = nullptr;
        const float* sub_high = nullptr;
        const float* residual = nullptr;
        const ds41::HcMix* mixes = nullptr;
    };
    PendingPost post;  // an expansion not yet enqueued; stream_now() is already its output
    // The FFN combine's canonical sum y = (shared + rank0 low) + rank1 high, not stored when this layer's hc_post(ffn)
    // is the next step: it hands the three terms to its expansion (fused: the next site's), read where y was read; same
    // expression, order and bits, one launch and the y write/read less. Any other step first stores y (settle_sum).
    struct PendingSum { std::int64_t layer = -1; const float* shared = nullptr; const float* low = nullptr; const float* high = nullptr; };
    PendingSum pending_sum;
    const auto settle_sum = [&] {
        if (pending_sum.layer >= 0)
            ds41::enqueue_canonical_sum(pending_sum.shared, pending_sum.low, pending_sum.high, std::size_t{R} * H, m.y.p, st);
        pending_sum = PendingSum{};
    };
    // capture_main_hidden (as DeviceForward): the input of layers [layers - 3, layers) once the expansion is stored
    const std::uint32_t capture_first = m.options.layers >= 3U ? m.options.layers - 3U : 0U;
    std::int64_t capture_at = -1;  // the layer whose input is captured once the pending expansion is stored
    const auto stored_post = [&] {
        post.on = false;
        if (capture_at >= 0) {
            check(hipMemcpyAsync(m.capture[static_cast<std::size_t>(capture_at) - capture_first].p, stream_now(), std::size_t{R} * hc * H * 4U,
                                 hipMemcpyDeviceToDevice, st),
                  "capture");
            capture_at = -1;
        }
    };
    const Step* site_mix = nullptr;
    // STRIX_DS41_LATE_HC_LAYERS (P17.5, default all; none = off; measured R1 -0.2, R6 -0.35, batch N=2..8 -0.6..-1.5 ms): on those layers, with HC_SITE and tensor-parallel attention, the attention site
    // skips its mixes (the collapse that feeds q_a uses the previous FFN site's mixes; these are first read by
    // hc_post(attn)), and they are enqueued as a mix-only site over the same stored stream right after the o_b exchange
    // starts, so they run during it. hc_post(attn) is the latest point. Same kernels and partitions, so the same bits.
    const Step* late_mix = nullptr;
    const auto enqueue_late_mix = [&] {
        if (!late_mix) return;
        ds41::HcSiteView v;
        v.rows = R;
        v.hidden = H;
        v.stream = stream_now();
        v.fn = m.devh(late_mix->weights[0]);
        v.base = m.devf(late_mix->weights[1]);
        v.scale = m.devf(late_mix->weights[2]);
        v.iters = c.hc_sinkhorn_iters;
        v.hc_eps = static_cast<float>(c.hc_eps);
        v.mix_norm_eps = 1e-20F;
        v.mixes_out = m.mix_attn.p;
        v.partial = m.mix_partial.p;
        v.counters = m.hc_counters.p;
        ds41::enqueue_hc_site(v, st);
        late_mix = nullptr;
    };
    // Residual boundary fusions; each flag is independent (QNORM_A8 off by default, ROUTES on by default).
    static const bool qnorm_a8 = strix::envcfg::flag("STRIX_DS41_R1FUSE_QNORM_A8", false);
    const bool router_routes = ds41::r1fuse_routes();  // STRIX_DS41_R1FUSE_ROUTES: default on, =0 off
    bool q_a8 = false, routes_ready = false;
    std::uint32_t* layer_counts = m.built.counts.p;  // this layer's pair of the per-step counts
    const auto route_view = [&](std::uint32_t layer) {
        ds41::BuildRoutesView bv;
        bv.ids = m.ids.p;
        bv.rows = R;
        bv.top_k = K;
        bv.split = m.expert_tp ? c.n_routed_experts : m.plan.expert_split;  // expert TP: every slot in the rank's fold
        bv.first = m.expert_first;
        // Rebase only the expert union. The combine still needs global order and slots.
#ifdef STRIX_HAVE_TIERSTREAM_HIP
        if (m.native) bv.base = bv.first;
#endif
        if (m.reuse_rot_lut_routes && m.routed_rot_lut.replaces(layer)) bv.base = bv.first;
        bv.end = m.expert_end;
        bv.experts = m.built.experts.p;
        bv.begins = m.built.begins.p;
        bv.rows_out = m.built.rows.p;
        bv.slots = m.built.slots.p;
        bv.order = m.built.order.p;
        bv.low_counts = m.built.low_counts.p;
        bv.counts = layer_counts;
        return bv;
    };
    bool x_a8 = false;  // codes/deltas/sums hold the A8 of the current x
    // A8 operands are written only for a reader that takes them (strix/ds41_a8_readers.hpp): a site this process runs
    // from the trellis pack (trellis_site / trellis_attn hold exactly those, after the pack's class selection and
    // preparation) reads the F32 rows. Same F32 outputs, same bits.
    const auto a8_routes = [&](std::uint32_t l, const std::string& prefix) {
        ds41::A8SiteRoutes r;
        r.q_a_trellis = (dense6_active && m.hybrid.matrix(prefix + "attn_q_a.weight") != nullptr) ||
                        m.trellis_site(prefix + "attn_q_a.weight") != nullptr;
        r.kv_trellis = (dense6_active && m.hybrid.matrix(prefix + "attn_kv.weight") != nullptr) ||
                       m.trellis_site(prefix + "attn_kv.weight") != nullptr;
        r.o_a_trellis = !m.trellis_attn.empty() && !m.trellis_attn[l].o_a.empty();
        r.o_b_trellis = !m.trellis_attn.empty() && !m.trellis_attn[l].o_b.empty();
        return r;
    };
    const auto ffn_needs_a8 = [&](std::uint32_t layer_id, const std::string& prefix) {
        return !dense6_active || !m.routed_rot_lut.replaces(layer_id) ||
               !m.hybrid.matrix(prefix + "ffn_gate_shexp.weight");
    };
    bool kv_done = false;
    const auto flush_post = [&] {
        if (!post.on) return;
        ds41::enqueue_hc_expand(post.sub, post.residual, post.mixes, R, H, stream_now(), st, post.sub_low, post.sub_high);
        stored_post();
    };
    const auto enqueue_site = [&](const Step* mix, ds41::HcMix* mixes_out, const ds41::HcMix* collapse_mixes, const float* norm_weight,
                                  float* out, std::int8_t* codes, float* deltas, std::int32_t* sums,
                                  bool retire_post = true) {
        ds41::HcSiteView v;
        v.rows = R;
        v.hidden = H;
        if (post.on) {
            v.sub = post.sub;
            v.sub_low = post.sub_low;
            v.sub_high = post.sub_high;
            v.residual = post.residual;
            v.expand_mixes = post.mixes;
        }
        v.stream = stream_now();
        if (mix) {
            v.fn = m.devh(mix->weights[0]);
            v.base = m.devf(mix->weights[1]);
            v.scale = m.devf(mix->weights[2]);
            v.iters = c.hc_sinkhorn_iters;
            v.hc_eps = static_cast<float>(c.hc_eps);
            v.mix_norm_eps = 1e-20F;
            v.mixes_out = mixes_out;
            v.partial = m.mix_partial.p;
            v.counters = m.hc_counters.p;
        }
        v.collapse_mixes = collapse_mixes;
        v.norm_weight = norm_weight;
        v.norm_eps = 1e-20F;
        v.out = out;
        v.out_stride = H;
        v.codes = codes;
        v.deltas = deltas;
        v.sums = sums;
        v.a8_stride = H;
        const bool stored = post.on;
        ds41::enqueue_hc_site(v, st);
        if (stored && retire_post) stored_post();
    };
    // the weights of the steps after `from` (whole tensors in step order, the last one cut), up to prefetch_bytes;
    // the routed experts (which rows are unknown) and the embedding tables are skipped
    static const bool past_experts = strix::envcfg::flag("STRIX_DS41_PREFETCH_PAST_EXPERTS", false);
    const auto prefetch_after = [&](const Step& from) {
        if (whole_graph || m.prefetch_bytes == 0U) return;
        std::uint64_t left = m.prefetch_bytes;
        if (m.prefetch_row_bytes) left = std::min<std::uint64_t>(left, m.prefetch_row_bytes * R);
        hipStream_t ps = st;
        if (m.prefetch_stream != nullptr) {
            check(hipEventRecord(m.prefetch_ready, st), "prefetch event");
            check(hipStreamWaitEvent(m.prefetch_stream, m.prefetch_ready, 0), "prefetch wait");
            ps = m.prefetch_stream;
        }
        TouchSpans spans{};
        const bool batched = ds41::touch_batch();
        const auto flush = [&] {
            if (spans.count) touch_spans_kernel<<<320, 256, 0, ps>>>(spans, m.never.p);
            spans.count = 0;
        };
        const auto touch = [&](const uint4* p, std::uint64_t n) {
            if (!batched) {
                touch_kernel<<<320, 256, 0, ps>>>(p, n, m.never.p);
                return;
            }
            spans.p[spans.count] = p;
            spans.end[spans.count] = (spans.count ? spans.end[spans.count - 1U] : 0U) + n;
            if (++spans.count == 16U) flush();
        };
        for (auto i = static_cast<std::size_t>(&from - m.plan.steps.data()) + 1U; i < m.plan.steps.size() && left; ++i)
            for (const auto& w : m.plan.steps[i].weights) {
                if (!left) break;
                // Stop at the routed experts: their ~100+ MB stream evicts from the MALL whatever was read ahead past them;
                // and skip the shared expert when it runs later, inside the half-sum exchange (after the routed experts).
                // N8 with both read ahead in the o_b window: +3.3 % (p6). STRIX_DS41_PREFETCH_PAST_EXPERTS=1: the old scope.
                if (w.ends_with("_exps.weight") && !past_experts) { left = 0; break; }
                if (w.ends_with("_exps.weight") || w.find("engram_embd") != std::string::npos || w == "token_embd.weight") continue;
                if (m.shared_mode == 1 && !past_experts && w.find("_shexp.") != std::string::npos) continue;
                if (dense6_active) {
                    if (const auto* hs = m.hybrid.matrix(w)) {
                        const std::uint64_t size = std::min<std::uint64_t>(hs->device.device_bytes(), left);
                        if (size / 16U) touch(reinterpret_cast<const uint4*>(hs->device.view().row_scale), size / 16U);
                        left -= size;
                        continue;
                    }
                }
                // trellis sites (their own pack, this process's prepared slices): the library allocation of each, when the
                // linked strix-trellis exposes it (strix_weights_device_span)
                {
                    const auto& si = m.plan.steps[i];
                    std::vector<const ds41::TrellisSite*> sites;
                    if (!m.trellis_attn.empty() && si.layer >= 0 && w == si.weights[0]) {
                        const auto& ta = m.trellis_attn[static_cast<std::size_t>(si.layer)];
                        if (si.op == Op::q_b) sites = ta.q_b;
                        else if (si.op == Op::o_a) sites = ta.o_a;
                        else if (si.op == Op::o_b) sites = ta.o_b;
                    }
                    if (sites.empty())
                        if (const auto* t = m.trellis_site(w)) sites.push_back(t);
                    if (!sites.empty()) {
                        for (const auto* t : sites) {
                            const void* data = nullptr;
                            std::uint64_t n = 0;
                            if (!left || !ds41::trellis_site_span(*t, &data, &n)) break;
                            const std::uint64_t size = std::min<std::uint64_t>(n, left);
                            if (size / 16U) touch(static_cast<const uint4*>(data), size / 16U);
                            left -= size;
                        }
                        continue;
                    }
                }
                // TP: this rank's rows of q_b and wo_a (the upper or lower half); wo_b is read by K-halves of every row
                if (tp && w.ends_with("attn_output_b.weight")) continue;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
                if (m.native && w.ends_with("_exps.weight")) continue;
#endif
                if (m.prefetch_stream != nullptr && !m.weights.contains(w)) continue;
                const auto& d = m.weights.at(w);
                // A contiguous prefetch of down would also fetch the peer's K blocks.
                if (m.shared_mode == 2 && w.ends_with("ffn_down_shexp.weight")) continue;
                const bool half = (tp && (w.ends_with("attn_q_b.weight") || w.ends_with("attn_output_a.weight"))) ||
                                  (m.shared_mode == 2 && w.ends_with("_shexp.weight"));
                const std::uint8_t* base = d.p + (half ? d.n / 2U * m.options.rank : 0U);
                const std::uint64_t size = std::min<std::uint64_t>(half ? d.n / 2U : d.n, left);
                if (size / 16U) touch(reinterpret_cast<const uint4*>(base), size / 16U);
                left -= size;
            }
        flush();
        check(hipGetLastError(), "prefetch");
    };

    std::size_t trace_op = 0;
    if (tr) {
        check(hipEventRecord(m.trace_events.events[0], st), "batch trace begin");
        tr->first_event(st);
    }
    std::size_t first_step = 0;  // a TAIL starts at the first step of layer first_layer (after the embedding and the layers before)
    if (tail)
        while (first_step < m.plan.steps.size() && (m.plan.steps[first_step].layer < 0 || static_cast<std::uint32_t>(m.plan.steps[first_step].layer) < first_layer))
            ++first_step;
    const auto enqueue_op = [&](std::size_t step_index) {
        const auto& s = m.plan.steps[step_index];
        // A forked shared expert overlaps the router and the routed experts only; any other step joins it first.
        if (s.op != Op::routed_experts && s.op != Op::router) join_shared();
        if (pending_sum.layer >= 0 && !(s.op == Op::hc_post && s.site == "ffn" && s.layer == pending_sum.layer)) settle_sum();
        if (front_cut != 0U && step_index != 0U && (s.layer < 0 || static_cast<std::uint32_t>(s.layer) >= front_cut)) return false;
        const double trace_comm = tr ? m.comm_seconds() : 0.0;
        const auto layer = static_cast<std::uint32_t>(std::max(s.layer, 0));
        layer_counts = m.built.counts.p + 2U * std::min(layer, m.options.layers - 1U);
        const std::string p = "blk." + std::to_string(layer) + ".";
        if (m.options.layer_timing && s.layer >= 0 && s.layer != timed_layer) {
            timed_layer = s.layer;
            t_layer = std::chrono::steady_clock::now();
        }
        switch (s.op) {
        case Op::embed:
            ds41::enqueue_embedding(m.devh("token_embd.weight"), m.token.p, R, H, stream_now(), st);
            m.identity_pre = true;
            break;
        case Op::engram: {
            flush_post();  // the injection updates the expanded stream
            const std::size_t li = static_cast<std::size_t>(std::find(e.layer_ids.begin(), e.layer_ids.end(), layer) - e.layer_ids.begin());
            if (engram_async) {  // this layer's rows only: the later Engram layers' reads overlap the layers before them
                const auto t_rows = std::chrono::steady_clock::now();
                const std::size_t at = li * R * cols * 264U, row_bytes_all = std::size_t{R} * cols * 264U;
                const dist::Tag rows_tag{static_cast<std::uint32_t>(dist::TagKind::engram_rows), layer, 0U};
                if (rows_from_lead) {
                    wire.exchange(st, m.half_other.p, m.erows.p + at, row_bytes_all, rows_tag);
                } else {
                    m.run_ahead_engram->wait_on_stream(st, li + 1U);
                    check(hipMemcpyAsync(m.erows.p + at, m.erows_pinned.p + at, row_bytes_all, hipMemcpyHostToDevice, st), "engram rows");
                    if (engram_peer_rows) wire.exchange(st, m.erows.p + at, m.half_other.p, row_bytes_all, rows_tag);
                }
                stats_.engram_wait_seconds += seconds_since(t_rows);
            }
            ds41::enqueue_engram_rows_bf16(m.erows.p + li * R * cols * 264U, R * cols, m.emb.p, st);
            ds41::F16RowsView v;
            if (m.f8.contains(p + "engram_kv.weight")) v.weight_f8 = m.dev(p + "engram_kv.weight");
            else v.weight = m.devh(p + "engram_kv.weight");
            v.width = cols * 256U;
            v.first = 0;
            v.count = H * (hc + 1U);
            v.x = m.emb.p;
            v.rows = R;
            v.x_stride = v.width;
            v.out_stride = v.count;
            v.out = m.ekv.p;
            // ds41::engram_tp(): this rank's half of the output rows (the same per-row arithmetic), the peer's by exchange
            if (const std::uint32_t n = v.count, half = n / 2U;
                m.distributed() && ds41::engram_tp(R) && v.weight_f8 && R <= 8U && n % 2U == 0U) {
                v.first = m.options.rank * half;
                v.count = half;
                v.out = m.ekv.p + v.first;
                v.out_stride = n;
                // STRIX_DS41_ENGRAM_READY (default on, =0 off): the halves through the ready views, in chunks of token rows that
                // fit one view. Each chunk's product runs while the chunk before it is on the wire; no device copies or events.
                // Same per-row products, plain copies: the same bits.
                static const bool engram_views = strix::ds41::engram_ready_default();
                const std::uint32_t chunk = engram_views ? wire.staged_ready_chunk_rows(R, std::size_t{half} * 4U) : 0U;
                bool exchanged = false;
                if (chunk != 0U) {
                    const std::uint32_t other = (1U - m.options.rank) * half;
                    const auto product = [&](std::uint32_t r0, std::uint32_t rn) {
                        ds41::F16RowsView part = v;
                        part.x = v.x + std::size_t{r0} * v.x_stride;
                        part.out = v.out + std::size_t{r0} * n;
                        part.rows = rn;
                        ds41::enqueue_f16_rows(part, st);
                    };
                    product(0U, chunk);
                    exchanged = true;
                    for (std::uint32_t r0 = 0, ci = 0; r0 < R; r0 += chunk, ++ci) {
                        const std::uint32_t rn = std::min(chunk, R - r0);
                        const std::size_t bytes = std::size_t{rn} * half * 4U;
                        const auto stage = wire.prepare_staged_ready(st, bytes);
                        if (!stage.data) {  // retain the full-payload fallback even after a completed chunk
                            exchanged = false;
                            if (r0 + rn < R) product(r0 + rn, R - r0 - rn);
                            break;
                        }
                        ready_detail::gather_publish(m.ekv.p + std::size_t{r0} * n, rn, n, half, v.first, stage, st);
                        xport::ds41_exchange_raw_slots_staged<true>(
                            wire, st, stage.data, bytes,
                            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), 0x10000U | static_cast<std::uint32_t>(layer), ci},
                            [&] {
                                if (r0 + chunk < R) product(r0 + chunk, std::min(chunk, R - r0 - chunk));
                            },
                            [&](const auto& peer_view) { ready_detail::scatter(peer_view, m.ekv.p + std::size_t{r0} * n, rn, n, half, other, st); });
                    }
                } else {
                    ds41::enqueue_f16_step_rows(v, st);
                }
                if (exchanged) {
                    ds41::enqueue_engram_inject(stream_now(), m.ekv.p, m.devf(p + "engram_q_norm.weight"), m.devf(p + "engram_k_norm.weight"), R, H,
                                                1e-20F, st);
                    break;
                }
                const std::uint32_t total = R * half, blocks = (total + 255U) / 256U;
                // Engram output-row TP: this rank's rows [first, first + half) of every token row packed for the
                // exchange, the peer's half placed back (shared pack / place copies, the same bits).
                core::tp_join::tp_pack_kernel<<<blocks, 256, 0, st>>>(m.ekv.p, m.ekv_tx.p, core::tp_join::Columns{R, half, v.first, n});
                check(hipGetLastError(), "engram_pack");
                xport::ds41_exchange_raw_slots(
                    wire, st, m.ekv_tx.p, m.ekv_rx.p, std::size_t{total} * 4U,
                    dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), 0x10000U | static_cast<std::uint32_t>(layer), 0U}, [] {});
                core::tp_join::tp_place_kernel<<<blocks, 256, 0, st>>>(m.ekv_rx.p, m.ekv.p,
                                                                        core::tp_join::Columns{R, half, (1U - m.options.rank) * half, n});
                check(hipGetLastError(), "engram_scatter");
            } else {
                ds41::enqueue_f16_step_rows(v, st);
            }
            ds41::enqueue_engram_inject(stream_now(), m.ekv.p, m.devf(p + "engram_q_norm.weight"), m.devf(p + "engram_k_norm.weight"), R, H,
                                        1e-20F, st);
            break;
        }
        case Op::hc_mix: {
            if (fuse_hc) {  // part of the site's enqueue_hc_site at its RMSNorm
                site_mix = &s;
                break;
            }
            ds41::HcMixView v;
            v.stream = stream_now();
            v.fn = m.devh(s.weights[0]);
            v.base = m.devf(s.weights[1]);
            v.scale = m.devf(s.weights[2]);
            v.rows = R;
            v.hidden = H;
            v.iters = c.hc_sinkhorn_iters;
            v.hc_eps = static_cast<float>(c.hc_eps);
            v.norm_eps = 1e-20F;
            v.out = s.site == "attn" ? m.mix_attn.p : m.mix_ffn.p;
            v.partial = m.mix_partial.p;
            ds41::enqueue_hc_mixes(v, st);
            break;
        }
        case Op::hc_pre: {
            if (fuse_hc) break;  // part of the site's enqueue_hc_site at its RMSNorm
            const ds41::HcMix* mixes = s.site == "attn" ? (m.identity_pre ? nullptr : m.mix_ffn.p) : m.mix_attn.p;
            ds41::enqueue_hc_collapse(stream_now(), mixes, R, H, m.x.p, st);
            break;
        }
        case Op::rms_norm: {
            if (fuse_hc && (s.site == "attn" || s.site == "ffn")) {
                const bool at = s.site == "attn";
                const ds41::HcMix* collapse = at ? (m.identity_pre ? nullptr : m.mix_ffn.p) : m.mix_attn.p;
                // not with STRIX_DS41_BATCH_PREFETCH: its touch kernel already fills the o_b exchange window (P17.5 G6: +0.6..1.2 ms)
                const bool late = at && site_mix && m.distributed() && m.options.tp_attention && (m.prefetch_bytes == 0U || m.prefetch_stream != nullptr) && late_hc_layer(layer);
                const bool site_a8 = at ? ds41::a8_edges(a8_routes(layer, p)).attn_input : ffn_needs_a8(layer, p);
                enqueue_site(late ? nullptr : site_mix, at ? m.mix_attn.p : m.mix_ffn.p, collapse, m.devf(s.weights[0]), m.x.p,
                             site_a8 ? m.codes.p : nullptr, site_a8 ? m.deltas.p : nullptr, site_a8 ? m.sums.p : nullptr);
                if (late) late_mix = site_mix;
                site_mix = nullptr;
                x_a8 = site_a8;
                break;
            }
            float* v = s.site == "q" ? m.qr.p : s.site == "kv" ? m.kv.p : m.x.p;
            const std::uint32_t n = s.site == "q" ? c.q_lora_rank : s.site == "kv" ? c.head_dim : H;
            if (s.site == "q" && qnorm_a8 && (m.trellis_attn.empty() || m.trellis_attn[layer].q_b.empty())) {
                ds41::NormView nv;
                nv.x = v; nv.x_stride = n; nv.weight = m.devf(s.weights[0]); nv.rows = R; nv.n = n;
                nv.out = v; nv.out_stride = n; nv.codes = m.site_codes.p; nv.deltas = m.site_deltas.p;
                nv.sums = m.site_sums.p; nv.a8_stride = n;
                ds41::enqueue_norm(nv, st);  // same in-place norm, also emits the next projection's A8
                q_a8 = true;
            } else ds41::enqueue_rms_norm(v, m.devf(s.weights[0]), R, n, n, 1e-20F, v, st);
            break;
        }
        case Op::q_a: case Op::q_b: case Op::kv: case Op::o_a: case Op::o_b: {
            if (s.op == Op::kv && kv_done) {  // enqueued with q_a
                kv_done = false;
                break;
            }
            if (s.op == Op::q_a || s.op == Op::kv) {
                if (dense6_active) {
                    if (const auto* site = m.hybrid.matrix(s.weights[0])) {
                        if (s.op == Op::q_a) {
                            if (const auto* kv_site = m.hybrid.matrix(p + "attn_kv.weight")) {
                                const strix::hip_rot_lut::IntegerTarget targets[2] = {
                                    {&site->device.view(), m.qr.p},
                                    {&kv_site->device.view(), m.kv.p},
                                };
                                if (!m.hybrid.launch_integer_group(site->role, weight::hybrid_rot_lut::Pass::decode, m.x.p, R, H,
                                                                   2U, [&](std::size_t i) { return targets[i]; }, st,
                                                                   kDense6LaneRows))
                                    throw std::logic_error("deepseek41: failed admitted rot-lut6 q_a/kv group");
                                kv_done = true;
                                break;
                            }
                        }
                        linear6(s.weights[0], m.x.p, s.op == Op::q_a ? m.qr.p : m.kv.p);
                        break;
                    }
                }
                if (const auto* site = m.trellis_site(s.weights[0])) {
                    const auto* kv_site = m.trellis_site(p + "attn_kv.weight");
                    if (s.op == Op::q_a && kv_site && ds41::trellis_qakv_pair_enabled()) {
                        ds41::enqueue_trellis_qakv(*site, *kv_site, m.x.p, m.qr.p, m.kv.p, R, st);
                        kv_done = true;
                    } else {
                        ds41::enqueue_trellis_linear(*site, m.x.p, s.op == Op::q_a ? m.qr.p : m.kv.p,
                            R, H, site->rows, false, st);
                    }
                    break;
                }
            }
            if (!m.trellis_attn.empty() && (s.op == Op::q_b || s.op == Op::o_a || s.op == Op::o_b)) {
                // ds41-trellis-k5-v1 q_b / o_a / o_b (as DeviceForward): F32 inputs, no A8
                const auto& ta = m.trellis_attn[layer];
                const std::uint32_t q_rows = c.num_attention_heads / 2U * c.head_dim;
                const std::uint32_t o_width = c.num_attention_heads * c.head_dim / c.o_groups, o_half = c.o_groups * c.o_lora_rank / 2U;
                if (s.op == Op::q_b && !ta.q_b.empty()) {
                    const std::size_t n = ta.q_b.size() * q_rows;
                    for (std::size_t k = 0; k < ta.q_b.size(); ++k)
                        ds41::enqueue_trellis_linear(*ta.q_b[k], m.qr.p, m.q.p + k * q_rows, R, c.q_lora_rank, n, false, st);
                    break;
                }
                if (s.op == Op::o_a && !ta.o_a.empty()) {
                    const std::size_t in_width = ta.o_a.size() * o_width, out_width = ta.o_a.size() * c.o_lora_rank;
                    if (m.trellis_oa)  // the same library calls per row, one stage + one scatter (ds41_trellis_group.hpp)
                        m.trellis_oa->enqueue(ta.o_a, m.o.p, in_width, m.o_low.p, out_width, R, st);
                    else
                        for (std::size_t g = 0; g < ta.o_a.size(); ++g)
                            ds41::enqueue_trellis_linear(*ta.o_a[g], m.o.p + g * o_width, m.o_low.p + g * c.o_lora_rank, R, in_width, out_width, false,
                                                         st);
                    break;
                }
                if (s.op == Op::o_b && !ta.o_b.empty()) {
                    if (tp && wire.active() && std::size_t{R} * H * 4U <= wire.capacity()) {
                        // STRIX_DS41_DECODE_XPORT=channel: one Channel kernel copies the half into the TX slot and publishes it;
                        // the host goes on enqueuing (late mix, next layer) and the add waits for the RX flag on the GPU.
                        // Same add (a + b, rank 0's half first) as the ready view below: same bits.
                        const std::uint32_t n = R * H;
                        ds41::enqueue_trellis_linear(*ta.o_b[0], m.o_low.p, m.half_own.p, R, o_half, H, false, st);
                        if (m.decode_pair_join.packed()) {
                            auto& ch = *m.decode_channel;
                            const auto plan = m.decode_pair_join.plan(ch, R, H);
                            m.decode_pair_join.send(ch, plan, m.half_own.p,
                                prefill_xport::Runtime::tag(dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, 0U}), false);
                            enqueue_late_mix();
                            if (m.prefetch_bytes) prefetch_after(s);
                            m.decode_pair_join.join(ch, plan, m.y.p, nullptr);
                            ch.note_released(ch.sent());
                            break;
                        }
                        wire.start_staged_copy(st, m.half_own.p, std::size_t{n} * 4U,
                                               dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, 0U});
                        enqueue_late_mix();
                        if (m.prefetch_bytes) prefetch_after(s);
                        const auto* other = static_cast<const float*>(wire.finish_staged(st));
                        core::tp_join::tp_join_kernel<<<(n + 255U) / 256U, 256, 0, st>>>(
                            m.options.rank == 0U ? m.half_own.p : other,
                            m.options.rank == 0U ? other : m.half_own.p, m.y.p, core::tp_join::Sum{n});
                        check(hipGetLastError(), "add_halves");
                        wire.release_staged(st);
                        break;
                    }
                    if (tp && ready_detail::trellis_ob())
                        if (const auto stage = wire.prepare_staged_ready(st, std::size_t{R} * H * 4U); stage.data) {
                            // STRIX_DS41_TRELLIS_OB_READY (default, =0 off): the device half copied into the TX view by one kernel that publishes
                            // it, the add straight from the RX view (no SDMA copies or events); same products, same add
                            const std::uint32_t n = R * H;
                            ds41::enqueue_trellis_linear(*ta.o_b[0], m.o_low.p, m.half_own.p, R, o_half, H, false, st);
                            ready_detail::copy_publish(m.half_own.p, stage, n, st);
                            xport::ds41_exchange_raw_slots_staged<true>(
                                wire, st, stage.data, std::size_t{R} * H * 4U,
                                dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, 0U},
                                [&] {
                                    enqueue_late_mix();
                                    if (m.prefetch_bytes) prefetch_after(s);
                                },
                                [&](const auto& batch_peer_view) {
                                    const auto* other = static_cast<const float*>(batch_peer_view.data);
                                    ready_detail::add(m.options.rank == 0U ? m.half_own.p : other, m.options.rank == 0U ? other : m.half_own.p, m.y.p, n,
                                                      batch_peer_view, st);
                                });
                            break;
                        }
                    if (tp) {
                        // the late hc mix runs while the halves are exchanged, as on the Q8 path (same products, same add order);
                        // no send staging: it may be host memory, which the trellis plans do not take as output
                        const auto tag = dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, 0U};
                        ds41::enqueue_trellis_linear(*ta.o_b[0], m.o_low.p, m.half_own.p, R, o_half, H, false, st);
                        xport::ds41_exchange_raw_slots(
                            wire, st, m.half_own.p, m.half_other.p, std::size_t{R} * H * 4U,
                            tag, [&] {
                                enqueue_late_mix();
                                prefetch_after(s);
                            });
                        const float* h0 = m.options.rank == 0U ? m.half_own.p : m.half_other.p;
                        const float* h1 = m.options.rank == 0U ? m.half_other.p : m.half_own.p;
                        const std::uint32_t n = R * H;
                        core::tp_join::tp_join_kernel<<<(n + 255U) / 256U, 256, 0, st>>>(h0, h1, m.y.p, core::tp_join::Sum{n});
                        check(hipGetLastError(), "add_halves");
                    } else {
                        for (std::size_t k = 0; k < 2U; ++k)
                            ds41::enqueue_trellis_linear(*ta.o_b[k], m.o_low.p + k * o_half, m.y.p, R, 2U * o_half, H, k == 1U, st);
                    }
                    break;
                }
            }
            const float* in = nullptr;
            ds41::Q8A8View v;
            m.site_weight(v, s.weights[0]);
            v.first = 0;
            v.rows = R;
            std::uint32_t in_width = 0;
            const std::uint32_t tp_groups = c.o_groups / 2U;
            if (s.op == Op::q_a) { in = m.x.p; in_width = H; v.width = H; v.count = c.q_lora_rank; v.out = m.qr.p; }
            if (s.op == Op::q_b) {
                in = m.qr.p;
                in_width = c.q_lora_rank;
                v.width = c.q_lora_rank;
                v.count = heads_local * c.head_dim;
                v.first = tp ? m.options.rank * heads_local * c.head_dim : 0U;
                v.out = m.q.p;
            }
            if (s.op == Op::kv) { in = m.x.p; in_width = H; v.width = H; v.count = c.head_dim; v.out = m.kv.p; }
            if (s.op == Op::o_a) {
                in = m.o.p;
                in_width = heads_local * c.head_dim;
                v.width = c.num_attention_heads * c.head_dim / c.o_groups;
                v.count = (tp ? tp_groups : c.o_groups) * c.o_lora_rank;
                v.first = tp ? m.options.rank * tp_groups * c.o_lora_rank : 0U;
                v.per_group = c.o_lora_rank;
                v.out = m.o_low.p;
            }
            if (s.op == Op::o_b) {  // the declared K-halves h0 + h1 (DeviceForward)
                const std::uint32_t full = c.o_groups * c.o_lora_rank, half = full / 2U;
                in = m.o_low.p;
                in_width = tp ? half : full;
                // o_low's A8 for this Q8 o_b: from o_a's epilogue, else quantized here (THIS layer's o_a on the trellis
                // pack, or the combine's A8 off)
                if (ds41::o_b_quantizes(a8_routes(layer, p), attn_a8))
                    ds41::enqueue_quantize_a8(in, in_width, R, m.site_codes.p, m.site_deltas.p, m.site_sums.p, st);
                v.width = half;
                v.row_width = full;
                v.count = H;
                v.per_group = H;
                v.x_stride = in_width;
                v.out_stride = H;
                if (tp) {
                    v.k_offset = m.options.rank * half;
                    v.codes = m.site_codes.p;
                    v.deltas = m.site_deltas.p;
                    if (const std::uint32_t ob_k = ob_split(H); ob_k > 1U) {
                        if (m.decode_pair_join.packed())
                            throw std::invalid_argument("packed STRIX_DS41_DECODE_WIRE does not support STRIX_DS41_OB_SPLIT > 1");
                        const std::uint32_t ob_c = H / ob_k;
                        const std::size_t ob_chunk = std::size_t{R} * ob_c;
                        const auto product = [&](std::uint32_t k) {
                            auto w = v;
                            w.first = k * ob_c;
                            w.count = ob_c;
                            w.per_group = ob_c;  // one input group (the check needs per_group == count with row_width)
                            w.out_stride = ob_c;
                            w.out = m.half_own.p + k * ob_chunk;
                            ds41::enqueue_q8_0_a8(w, st);
                        };
                        const auto add = [&](std::uint32_t k) {
                            const float* own = m.half_own.p + k * ob_chunk;
                            const float* other = m.half_other.p + k * ob_chunk;
                            const auto n = static_cast<std::uint32_t>(ob_chunk);
                            core::tp_join::tp_join_kernel<<<(n + 255U) / 256U, 256, 0, st>>>(
                                m.options.rank == 0U ? own : other, m.options.rank == 0U ? other : own, m.y.p, core::tp_join::SumColumns{R, ob_c, k * ob_c, H});
                            check(hipGetLastError(), "add_halves_cols");
                        };
                        product(0U);
                        for (std::uint32_t k = 0; k < ob_k; ++k) {
                            xport::ds41_exchange_raw_slots(
                                wire, st, m.half_own.p + k * ob_chunk, m.half_other.p + k * ob_chunk, ob_chunk * 4U,
                                dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, 0U}, [&] {
                                    if (k == 0U) enqueue_late_mix();
                                if (k == 0U && m.prefetch_bytes) prefetch_after(s);
                                    if (k + 1U < ob_k) product(k + 1U);
                                    if (k > 0U) add(k - 1U);
                                });
                        }
                        add(ob_k - 1U);
                        break;
                    }
                    if (const auto stage = wire.prepare_staged_ready(st, std::size_t{R} * H * 4U); stage.data) {
                        auto* own = static_cast<float*>(stage.data);
                        v.out = own;
                        ready_detail::product(v, stage, st);
                        xport::ds41_exchange_raw_slots_staged<true>(
                            wire, st, stage.data, std::size_t{R} * H * 4U,
                            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, 0U},
                            [&] {
                                enqueue_late_mix();
                                if (m.prefetch_bytes) prefetch_after(s);
                            },
                            [&](const auto& batch_peer_view) {
                                const auto* other = static_cast<const float*>(batch_peer_view.data);
                                const std::uint32_t n = R * H;
                                ready_detail::add(m.options.rank == 0U ? own : other, m.options.rank == 0U ? other : own,
                                                  m.y.p, n, batch_peer_view, st);
                            });
                        break;
                    }
                    if (m.decode_pair_join.packed() && wire.active() && std::size_t{R} * H * 4U <= wire.capacity()) {
                        v.out = m.half_own.p;
                        ds41::enqueue_q8_0_a8(v, st);
                        auto& ch = *m.decode_channel;
                        const auto plan = m.decode_pair_join.plan(ch, R, H);
                        m.decode_pair_join.send(ch, plan, m.half_own.p,
                            prefill_xport::Runtime::tag(dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, 0U}), false);
                        enqueue_late_mix();
                        if (m.prefetch_bytes) prefetch_after(s);
                        m.decode_pair_join.join(ch, plan, m.y.p, nullptr);
                        ch.note_released(ch.sent());
                        break;
                    }
                    if (auto* staged = static_cast<float*>(wire.send_staging(std::size_t{R} * H * 4U))) {
                        v.out = staged;
                        ds41::enqueue_q8_0_a8(v, st);
                        xport::ds41_exchange_raw_slots_staged<false>(
                            wire, st, staged, std::size_t{R} * H * 4U,
                            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, 0U},
                            [&] {
                                enqueue_late_mix();
                                if (m.prefetch_bytes) prefetch_after(s);
                            },
                            [&](const void* batch_peer_data) {
                                const auto* peer = static_cast<const float*>(batch_peer_data);
                                const std::uint32_t n = R * H;
                                core::tp_join::tp_join_kernel<<<(n + 255U) / 256U, 256, 0, st>>>(
                                    m.options.rank == 0U ? staged : peer, m.options.rank == 0U ? peer : staged, m.y.p, core::tp_join::Sum{n});
                                check(hipGetLastError(), "add_halves");
                            });
                        break;
                    }
                    v.out = m.half_own.p;
                    ds41::enqueue_q8_0_a8(v, st);
                    if (m.prefetch_bytes) {
                        xport::ds41_exchange_raw_slots(
                            wire, st, m.half_own.p, m.half_other.p, std::size_t{R} * H * 4U,
                            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, 0U}, [&] {
                                enqueue_late_mix();
                                prefetch_after(s);
                            });
                    } else {
                        xport::ds41_exchange_raw_slots(
                            wire, st, m.half_own.p, m.half_other.p, std::size_t{R} * H * 4U,
                            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::raw_slots), layer, 0U}, [&] {
                                enqueue_late_mix();
                            });
                    }
                    const float* h0 = m.options.rank == 0U ? m.half_own.p : m.half_other.p;
                    const float* h1 = m.options.rank == 0U ? m.half_other.p : m.half_own.p;
                    const std::uint32_t n = R * H;
                    core::tp_join::tp_join_kernel<<<(n + 255U) / 256U, 256, 0, st>>>(h0, h1, m.y.p, core::tp_join::Sum{n});
                    check(hipGetLastError(), "add_halves");
                } else {
                    for (std::uint32_t part = 0; part < 2U; ++part) {
                        v.k_offset = part * half;
                        v.codes = m.site_codes.p + part * half;
                        v.deltas = m.site_deltas.p + part * half / 32U;
                        v.accumulate = part == 1U;
                        v.out = m.y.p;
                        ds41::enqueue_q8_0_a8(v, st);
                    }
                }
                break;
            }
            if (v.per_group == 0U) v.per_group = v.count;
            v.x_stride = in_width;
            v.out_stride = v.count;
            if (s.op == Op::q_a || s.op == Op::kv) {
                // the attention input's A8 in codes / deltas: from the hc site, or quantized once here for q_a and kv
                if (!x_a8 && fuse_qa_kv) {
                    ds41::enqueue_quantize_a8(in, in_width, R, m.codes.p, m.deltas.p, m.sums.p, st);
                    x_a8 = true;
                }
                if (x_a8) {
                    v.codes = m.codes.p;
                    v.deltas = m.deltas.p;
                    if (fuse_qa_kv && s.op == Op::q_a && !m.trellis_site(p + "attn_kv.weight")) {
                        ds41::Q8A8View kv;
                        m.site_weight(kv, p + "attn_kv.weight");  // packed rows (STRIX_DS41_BATCH_PACKED) as q_a's own view
                        kv.first = 0;
                        kv.rows = R;
                        kv.width = H;
                        kv.count = c.head_dim;
                        kv.per_group = kv.count;
                        kv.codes = m.codes.p;
                        kv.deltas = m.deltas.p;
                        kv.x_stride = H;
                        kv.out_stride = kv.count;
                        kv.out = m.kv.p;
                        ds41::enqueue_q8_0_a8_pair(v, kv, st);
                        kv_done = true;
                    } else {
                        ds41::enqueue_q8_0_a8(v, st);
                    }
                    break;
                }
            }
            if (attn_a8 && s.op == Op::o_a) {  // its input's A8 from the attention combine; its output's A8 for o_b
                v.codes = m.o_codes.p;
                v.deltas = m.o_deltas.p;
                if (ds41::a8_edges(a8_routes(layer, p)).o_low) {  // a trellis o_b reads the F32 o_low
                    v.a8_codes = m.site_codes.p;
                    v.a8_deltas = m.site_deltas.p;
                    v.a8_sums = m.site_sums.p;
                }
                ds41::enqueue_q8_0_a8(v, st);
                break;
            }
            if (s.op != Op::q_b || !q_a8)
                ds41::enqueue_quantize_a8(in, in_width, R, m.site_codes.p, m.site_deltas.p, m.site_sums.p, st);
            q_a8 = false;
            v.codes = m.site_codes.p;
            v.deltas = m.site_deltas.p;
            ds41::enqueue_q8_0_a8(v, st);
            break;
        }
        // ---- attention: the projections over every row, the stateful kernels per request segment ----
        // (STRIX_DS41_BATCH_SEGMENTS=1: every segment's call of a kernel in one launch, the same blocks and bits)
        case Op::window_write: {
            if (attn::hip::attention_window_fold()) break;   // STRIX_DS41_ATTN_WINDOW_FOLD: the attention kernel inserts the rows
            const auto& r = m.roles[layer];
            std::array<attn::hip::WindowView, extended_max_rows> views{};
            std::size_t nv = 0;
            for (const auto& g : segments) {
                attn::hip::WindowView v{};
                v.kv = m.kv.p + g.first * D;
                v.norm = m.devf(s.weights[0]);
                v.rope = (r.rope == attn::RopeKind::window ? rope_window : rope_compressed) + g.first;
                v.pos = m.pos64.p + g.first;
                v.rows = g.count;
                v.capacity = AttentionHost::ring_capacity;
                v.ring = m.slots[g.slot].layers[layer].ring.p;
                if (batch_segments) views[nv++] = v;
                else attn::hip::enqueue_window_write(v, st);
            }
            if (nv != 0U) attn::hip::enqueue_window_write_segments(std::span(views.data(), nv), st);
            break;
        }
        case Op::compress: {
            const auto& r = m.roles[layer];
            const auto f16_proj = [&](const std::string& w, float* out) {  // compressor projection on x
                ds41::F16RowsView v;
                v.weight = m.devh(w);
                v.width = H;
                v.first = 0;
                v.count = attn::kHeadDim;
                v.x = m.x.p;
                v.rows = R;
                v.x_stride = H;
                v.out_stride = attn::kHeadDim;
                v.out = out;
                return v;
            };
            // decode-step rows: a step above sixteen rows in parts of sixteen, each a narrower step's launch
            if (r.ratio == 2U)  // one launch with STRIX_DS41_F16_PAIR=1
                ds41::enqueue_f16_step_rows_pair(f16_proj(p + "attn_compressor_kv.weight", m.ckv[layer].p),
                                                 f16_proj(p + "attn_compressor_gate.weight", m.cscore[layer].p), st);
            else ds41::enqueue_f16_step_rows(f16_proj(p + "attn_compressor_kv.weight", m.ckv[layer].p), st);
            std::array<attn::hip::CompressView, extended_max_rows> views{};
            std::size_t nv = 0;
            for (const auto& g : segments) {
                auto& L = m.slots[g.slot].layers[layer];
                attn::hip::CompressView v{};
                v.ratio = r.ratio;
                v.rows = g.count;
                v.kv = m.ckv[layer].p + g.first * D;
                v.score = m.cscore[layer].p + g.first * D;
                v.norm = m.devf(p + "attn_compressor_norm.weight");
                v.wk = m.devh(p + "indexer.attn_k.weight");
                v.knorm = m.devf(p + "indexer.k_norm.weight");
                v.rope = (r.ratio == 2U ? rope_group : rope_compressed) + g.first;
                v.pos = m.pos64.p + g.first;
                v.state_in = L.carry[L.carry_cur].p;
                v.state_valid_in = L.carry_valid[L.carry_cur].p;
                v.state_out = L.carry[1 - L.carry_cur].p;
                v.state_valid_out = L.carry_valid[1 - L.carry_cur].p;
                v.kv_cache = L.kv;
                v.idx_cache = L.idx;
                if (batch_segments) views[nv++] = v;
                else attn::hip::enqueue_compress(v, st);
                L.carry_cur = 1 - L.carry_cur;
            }
            if (nv != 0U) attn::hip::enqueue_compress_segments(std::span(views.data(), nv), st);
            break;
        }
        case Op::index: {
            const auto& r = m.roles[layer];
            auto& X = m.scratch[layer];
            const std::uint32_t ratio = m.roles[static_cast<std::size_t>(r.kv_source)].ratio;
            // STRIX_DS41_IDX_DIRECT: a segment whose every row selects all its positions (count <= top-k) needs no scores
            const bool direct = attn::hip::index_direct();
            const auto direct_segment = [&](const auto& g) { return direct && (g.position + g.count) / ratio <= attn::kTopK; };
            bool any = false;
            for (const auto& g : segments) any = any || ((g.position + g.count) / ratio != 0U && !direct_segment(g));
            if (any) {  // the indexer's projections over every row (a row with nothing compressed or selected directly ignores them)
                ds41::F16RowsView qv;
                qv.weight = m.devh(p + "indexer.attn_q_b.weight");
                qv.width = c.q_lora_rank;
                qv.first = 0;
                qv.count = attn::kIdxHeads * attn::kIdxDim;
                qv.x = m.qr.p;
                qv.rows = R;
                qv.x_stride = c.q_lora_rank;
                qv.out_stride = qv.count;
                qv.out = m.iq.p;
                ds41::F16RowsView wv;
                wv.weight = m.devh(p + "indexer.proj.weight");
                wv.width = H;
                wv.first = 0;
                wv.count = attn::kIdxHeads;
                wv.x = m.x.p;
                wv.rows = R;
                wv.x_stride = H;
                wv.out_stride = attn::kIdxHeads;
                wv.out = m.iw.p;
                ds41::enqueue_f16_step_rows_pair(qv, wv, st);  // one launch with STRIX_DS41_F16_PAIR=1 (F16 q_b)
            }
            std::array<attn::hip::IndexView, extended_max_rows> ivs{};
            std::array<attn::hip::SelectView, extended_max_rows> svs{}, dvs{};
            std::size_t nv = 0, nd = 0;
            for (const auto& g : segments) {
                const std::uint32_t count = (whole_graph ? pass_grid : g.position + g.count) / ratio;  // of the segment's last row
                if (count == 0U) {
                    check(hipMemsetAsync(X.idx_count.p + g.first, 0, g.count * 4U, st), "empty top-k");
                    continue;
                }
                if ((g.position + 1U) / ratio == 0U)
                    throw std::logic_error("deepseek41 batch forward: a multi-row segment must not start before the request's first compressed entry");
                attn::hip::IndexView iv{};
                iv.rows = g.count;
                iv.ratio = ratio;
                iv.max_count = count;
                iv.q = m.iq.p + std::size_t{g.first} * attn::kIdxHeads * attn::kIdxDim;
                iv.w = m.iw.p + std::size_t{g.first} * attn::kIdxHeads;
                iv.rope = (r.rope == attn::RopeKind::window ? rope_window : rope_compressed) + g.first;
                iv.pos = m.pos64.p + g.first;
                iv.idx_cache = m.slots[g.slot].layers[static_cast<std::size_t>(r.kv_source)].idx;
                iv.scores = m.index_scores.p + std::size_t{g.first} * m.max_count;
                iv.qprep = m.index_qprep.p + std::size_t{g.first} * attn::hip::kIdxPrepBytes;
                attn::hip::SelectView sv{};
                sv.rows = g.count;
                sv.ratio = ratio;
                sv.max_count = count;
                sv.topk = attn::kTopK;
                sv.cand_blocks = attn::kCandBlocks;
                sv.block_size = attn::kCandBlockSize;
                sv.pool = r.candidate_source ? attn::Pool::candidate_source : r.candidate_user ? attn::Pool::candidate_user : attn::Pool::plain;
                sv.pos = m.pos64.p + g.first;
                sv.scores = iv.scores;
                sv.candidates = m.candidates.p + std::size_t{g.first} * m.cand_words;
                sv.keys = m.select_keys.p + std::size_t{g.first} * m.max_count;
                sv.idx = X.idx.p + std::size_t{g.first} * attn::kTopK;
                sv.idx_count = X.idx_count.p + g.first;
                if (direct_segment(g)) {
                    if (batch_segments) dvs[nd++] = sv;
                    else attn::hip::enqueue_select_direct(sv, st);
                    continue;
                }
                if (sv.pool == attn::Pool::candidate_user && count > attn::kCandBlocks * attn::kCandBlockSize && attn::hip::index_candidate_filter()) {
                    iv.candidates = sv.candidates;
                    iv.block_size = sv.block_size;
                    sv.compact = true;
                }
                if (batch_segments) {
                    ivs[nv] = iv;
                    svs[nv++] = sv;
                } else {
                    attn::hip::enqueue_index_scores(iv, st);
                    attn::hip::enqueue_select(sv, st);
                }
            }
            if (nd != 0U) attn::hip::enqueue_select_direct_segments(std::span(dvs.data(), nd), st);
            if (nv != 0U) {
                attn::hip::enqueue_index_scores_segments(std::span(ivs.data(), nv), st);
                attn::hip::enqueue_select_segments(std::span(svs.data(), nv), st);
            }
            break;
        }
        case Op::attention: {
            const auto& r = m.roles[layer];
            std::array<attn::hip::AttentionView, extended_max_rows> views{};
            std::size_t nv = 0;
            for (const auto& g : segments) {
                const auto& S = m.slots[g.slot];
                attn::hip::AttentionView v{};
                v.rows = g.count;
                v.capacity = AttentionHost::ring_capacity;
                v.topk = attn::kTopK;
                v.q = m.q.p + std::size_t{g.first} * heads_local * D;
                v.sink = m.devf(s.weights[0]) + (tp ? m.options.rank * heads_local : 0U);
                v.rope = (r.rope == attn::RopeKind::window ? rope_window : rope_compressed) + g.first;
                v.pos = m.pos64.p + g.first;
                v.ring = S.layers[layer].ring.p;
                if (!whole_graph && attn::hip::attention_live_chunks()) {   // the segment's last row: window + selection bound
                    const std::uint64_t last = std::uint64_t{g.position} + g.count;
                    const std::uint64_t win = last < attn::kWindow ? last : attn::kWindow;
                    std::uint64_t sel = 0;
                    if (r.ratio != 0U) {
                        sel = last / m.roles[static_cast<std::size_t>(r.kv_source)].ratio;
                        if (sel > attn::kTopK) sel = attn::kTopK;
                    }
                    v.max_visible = static_cast<std::uint32_t>(win + sel);
                }
                if (attn::hip::attention_window_fold()) {   // the window insert of this segment's rows (window_write's inputs)
                    v.kv = m.kv.p + std::size_t{g.first} * D;
                    v.kv_norm = m.devf(p + "attn_kv_a_norm.weight");
                    v.ring_out = S.layers[layer].ring.p;
                }
                if (r.ratio != 0U) {
                    v.kv_cache = S.layers[static_cast<std::size_t>(r.kv_source)].kv;
                    v.idx = m.scratch[static_cast<std::size_t>(r.index_source)].idx.p + std::size_t{g.first} * attn::kTopK;
                    v.idx_count = m.scratch[static_cast<std::size_t>(r.index_source)].idx_count.p + g.first;
                }
                v.partial = m.attn_partial.p + std::size_t{g.first} * attn::kHeads * attn::kMaxChunks * (2U + D);
                v.o = m.o.p + std::size_t{g.first} * heads_local * D;
                v.tickets = m.attn_tickets.p + std::size_t{g.first} * attn::hip::kAttnGroupCount;
                v.heads = heads_local;
                if (attn_a8 && ds41::a8_edges(a8_routes(layer, p)).attn_output) {  // a trellis o_a reads the F32 o
                    v.codes = m.o_codes.p + std::size_t{g.first} * heads_local * D;
                    v.deltas = m.o_deltas.p + std::size_t{g.first} * heads_local * D / 32U;
                    v.sums = m.o_sums.p + std::size_t{g.first} * heads_local * D / 32U;
                }
                if (batch_segments) views[nv++] = v;
                else attn::hip::enqueue_attention(v, st);
            }
            if (nv != 0U) attn::hip::enqueue_attention_segments(std::span(views.data(), nv), st);
            break;
        }
        case Op::hc_post: {
            if (s.site == "attn") enqueue_late_mix();  // if the o_b path did not
            const int next = 1 - m.cur;
            x_a8 = false;
            // this layer's FFN combine left its canonical terms (the loop head stored y for any other step)
            const bool terms = pending_sum.layer >= 0;
            const float* sub = terms ? pending_sum.shared : m.y.p;
            const float* sub_low = terms ? pending_sum.low : nullptr;
            const float* sub_high = terms ? pending_sum.high : nullptr;
            pending_sum = PendingSum{};
            if (fuse_hc) {  // stored by the next site (or before the Engram injection, or by the head)
                post.on = true;
                post.sub = sub;
                post.sub_low = sub_low;
                post.sub_high = sub_high;
                post.residual = stream_now();
                post.mixes = s.site == "attn" ? m.mix_attn.p : m.mix_ffn.p;
                m.cur = next;
                if (s.site == "ffn") {
                    m.identity_pre = false;
                    if (m.options.capture_main_hidden && layer + 1U >= capture_first && layer + 1U < m.options.layers) capture_at = layer + 1U;
                }
                break;
            }
            ds41::enqueue_hc_expand(sub, stream_now(), s.site == "attn" ? m.mix_attn.p : m.mix_ffn.p, R, H, m.streams[next].p, st,
                                    sub_low, sub_high);
            m.cur = next;
            if (s.site == "ffn") {
                m.identity_pre = false;
                if (m.options.capture_main_hidden && layer + 1U >= capture_first && layer + 1U < m.options.layers)
                    check(hipMemcpyAsync(m.capture[layer + 1U - capture_first].p, m.streams[next].p, std::size_t{R} * hc * H * 4U,
                                         hipMemcpyDeviceToDevice, st),
                          "capture");  // the input of layer + 1
                if (m.options.layer_timing) {
                    check(hipStreamSynchronize(st), "layer end");
                    stats_.layer_seconds[layer] = seconds_since(t_layer);
                }
            }
            break;
        }
        case Op::router: {
            ds41::RouterView v;
            v.x = m.x.p;
            if (m.router_bf16.contains(s.weights[0])) v.weight_bf16 = m.devh(s.weights[0]);
            else v.weight = m.devf(s.weights[0]);
            v.bias = m.devf(s.weights[1]);
            v.bias_image = m.devf(s.weights[2]);
            v.image_rows = m.image_row.p;
            v.rows = R;
            v.hidden = H;
            v.experts = c.n_routed_experts;
            v.top_k = K;
            v.route_scale = static_cast<float>(c.routed_scaling_factor);
            v.scores = m.scores.p;
            v.ids = m.ids.p;
            v.weights = m.route_w.p;
            v.tickets = m.router_tickets.p;  // STRIX_DS41_ROUTER_FAST=1: the selection in the scores launch
            routes_ready = router_routes && ds41::enqueue_router_routes(v, route_view(layer), st);
            if (!routes_ready) ds41::enqueue_router(v, st);
#ifdef STRIX_HAVE_TIERSTREAM_HIP
            if (native_pass) {
                const auto routes = route_view(layer);
                if (!routes_ready) ds41::enqueue_build_routes(routes, st);
                routes_ready = true;
                m.native->export_routes(layer, routes, st, probe[layer] != 0);
            }
#endif
            break;
        }
        case Op::shared_expert: {
            if (!x_a8 && ffn_needs_a8(layer, p))
                ds41::enqueue_quantize_a8(m.x.p, H, R, m.codes.p, m.deltas.p, m.sums.p, st);
            if (m.shexp_tp) {  // ds41-trellis-k5-v1:shexp-tp (as DeviceForward): partials now, added in the combine
                const auto& slices = m.trellis_shexp_tp.at(layer);
                for (std::size_t k = 0; k < slices.size(); ++k)
                    ds41::enqueue_shexp_tp_partial(slices[k], m.x.p, R, static_cast<float>(c.swiglu_limit), m.tr_gate.p, m.tr_up.p,
                                                   m.tr_act.p, k == 0U ? m.shared.p : m.tr_p1.p, st);
                break;
            }
            if (m.shared_mode == 1) {  // enqueued between the start and the finish of the half-sum exchange
                deferred_shared = &s;
                break;
            }
            if (overlap_shared) {  // fork after the A8 of x above (the routed experts read it too); joined by join_shared
                check(hipEventRecord(m.shared_fork, st), "shared overlap fork");
                check(hipStreamWaitEvent(m.shared_stream, m.shared_fork, 0), "shared overlap fork wait");
                enqueue_shared_on(s, m.shared_stream);
                shared_forked = true;
                break;
            }
            enqueue_shared(s);
            break;
        }
        case Op::routed_experts: {
            // routes of this rank's experts [expert_first, expert_end) from the router's ids: the union of every row's
            // selection, each expert once, its rows in row order
            const auto bv = route_view(layer);
            if (!routes_ready) ds41::enqueue_build_routes(bv, st);
            if (m.k2.replaces(layer)) {  // trellis routed bank: the raw slots the combine reads
                m.k2.enqueue(layer, m.x.p, m.ids.p, m.raw.p, R, static_cast<float>(c.swiglu_limit), st);
                break;
            }
            if (m.routed_rot_lut.replaces(layer)) {
                m.routed_rot_lut.enqueue(layer, m.x.p, m.ids.p, m.raw.p, R, static_cast<float>(c.swiglu_limit), st,
                                         m.reuse_rot_lut_routes ? &bv : nullptr);
                break;
            }
            const ds41::RoutesView gate_routes{m.built.experts.p, m.built.begins.p, m.built.rows.p, m.built.slots.p, R * K, R, layer_counts};
            const ds41::RoutesView down_routes{m.built.experts.p, m.built.begins.p, m.built.slots.p, m.built.slots.p, R * K, R, layer_counts};
            // expert TP: this rank's 1152 intermediate rows of every expert and its 5-block down rows (ds41_expert_tp.hpp)
            const std::uint32_t EI = m.expert_tp ? ds41::expert_tp::half : I;
            const auto gate_row = row_bytes(ds41::WeightFormat::iq2_xxs, H);
            const std::uint64_t down_row = m.expert_tp ? ds41::expert_tp::device_down_row_bytes() : row_bytes(ds41::WeightFormat::q2_k, I);
            const std::uint64_t gate_stride = gate_row * EI, down_stride = down_row * H;
            ds41::GateUpView gu;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
            if (m.native) {
                gu.hidden = H;
                gu.inter = EI;
                gu.routes = gate_routes;
                gu.codes = m.codes.p;
                gu.deltas = m.deltas.p;
                gu.limit = static_cast<float>(c.swiglu_limit);
                gu.act_codes = m.act_codes.p;
                gu.act_deltas = m.act_deltas.p;
                gu.act_sums = m.act_sums.p;
                ds41::RoutesProductView down;
                down.width = EI;
                down.outputs = H;
                down.routes = down_routes;
                down.codes = m.act_codes.p;
                down.deltas = m.act_deltas.p;
                down.out = m.raw.p;
                if (native_pass && probe[layer]) {
                    m.native->decode(layer, m.ids.p, R, gu, down, st, true, true);
                    join_shared();
                    const auto level = m.native->live_probe(layer, probe[layer], st);
                    if (level) m.shadow_probe(layer + 1, segment.slot, R, segment.position, stream_now(), level == 2, st);
                    m.native->predict(layer, m.shadow.ids.p, level ? m.shadow.weights.p : nullptr, R * K, st);
                    m.native->decode(layer, m.ids.p, R, gu, down, st, true, false, true);
                } else m.native->decode(layer, m.ids.p, R, gu, down, st, native_pass);
                break;
            }
#endif
            gu.gate = m.dev(s.weights[0]) - gate_stride * m.expert_first;
            gu.up = m.dev(s.weights[1]) - gate_stride * m.expert_first;
            gu.expert_stride_bytes = gate_stride;
            gu.row_bytes = gate_row;
            gu.hidden = H;
            gu.inter = EI;
            gu.routes = gate_routes;
            gu.codes = m.codes.p;
            gu.deltas = m.deltas.p;
            gu.limit = static_cast<float>(c.swiglu_limit);
            gu.act_codes = m.act_codes.p;
            gu.act_deltas = m.act_deltas.p;
            gu.act_sums = m.act_sums.p;
            ds41::enqueue_gate_up(ds41::WeightFormat::iq2_xxs, gu, st);
            ds41::RoutesProductView dv;
            dv.weights = m.dev(s.weights[2]) - down_stride * m.expert_first;
            dv.expert_stride_bytes = down_stride;
            dv.row_bytes = down_row;
            dv.width = EI;
            dv.outputs = H;
            dv.routes = down_routes;
            dv.codes = m.act_codes.p;
            dv.deltas = m.act_deltas.p;
            dv.out = m.raw.p;
            if (m.expert_tp)  // this rank's K-half parts (packed half-block rows unless STRIX_DS41_EXPERT_TP_LAYOUT=dup)
                ds41::enqueue_routes_product_groups(ds41::WeightFormat::q2_k, dv, st, ds41::expert_tp::packed_from_env());
            else ds41::enqueue_routes_product(ds41::WeightFormat::q2_k, dv, st);
            break;
        }
        case Op::combine: {
            const bool partial_shared = m.shexp_tp || m.shared_mode == 2;
            // The half sum, plus the shared expert's partial when one joins it (addend rows as out's): one fused
            // launch under STRIX_DS41_HALF_SUM_ADD=1, else the half sum then the in-place add (same fp32 bits).
            const auto half_sum_plus = [&](const ds41::HalfSumView& hv, const float* addend) {
                if (addend && m.half_sum_add) return ds41::enqueue_half_sum_add(hv, addend, st);
                ds41::enqueue_half_sum(hv, st);
                if (addend) ds41::enqueue_add_inplace_f32(hv.out, addend, std::size_t{hv.rows} * hv.hidden, st);
            };
            if (m.distributed()) {
                ds41::HalfSumView v;
                v.raw = m.raw.p;
                v.weights = m.route_w.p;
                v.order = m.built.order.p;
                v.low_counts = m.built.low_counts.p;
                v.rows = R;
                v.top_k = K;
                v.hidden = H;
                v.half = m.expert_tp ? 0U : m.options.rank;  // expert TP: the fold of all the row's slots (low_counts = top_k)
                // STRIX_DS41_MOE_READY=1: the half sum straight into the coherent TX view, the combine straight from RX
                // (lean releases, no copies or events); same sums, same order. Above the view limit: as below.
                if (wire.active() && std::size_t{R} * H * 4U <= wire.capacity()) {
                    if (m.decode_pair_join.packed()) {
                        v.out = m.half_own.p;
                        half_sum_plus(v, partial_shared ? m.shared.p : nullptr);
                        auto& ch = *m.decode_channel;
                        const auto plan = m.decode_pair_join.plan(ch, R, H);
                        m.decode_pair_join.send(ch, plan, m.half_own.p,
                            prefill_xport::Runtime::tag(dist::Tag{static_cast<std::uint32_t>(dist::TagKind::half_sum), layer, 0U}), false);
                        if (!partial_shared) {
                            if (deferred_shared) {
                                enqueue_shared(*deferred_shared);
                                deferred_shared = nullptr;
                            } else if (m.prefetch_bytes) {
                                prefetch_after(s);
                            }
                        }
                        m.decode_pair_join.join(ch, plan, m.y.p, partial_shared ? nullptr : m.shared.p);
                        ch.note_released(ch.sent());
                        break;
                    }
                    // STRIX_DS41_DECODE_XPORT=channel: the half sum straight into the Channel TX slot (published after it),
                    // the combine from the RX slot behind a GPU wait; no host wait. Same sums, same order:
                    //   replicated: (s + low) + high; partial: (S0 + P0) + (S1 + P1) with 0 extra wire bytes (P1-1).
                    const std::size_t bytes = std::size_t{R} * H * 4U;
                    if (const std::uint32_t chunks = std::min(m.half_sum_chunks, R); chunks > 1U) {
                        // STRIX_DS41_HALF_SUM_CHUNKS: chunk k's rows [r0, r0 + rn) summed into its own TX slot and posted
                        // before chunk k + 1 is summed; the shared expert (or the read-ahead) after the last post, as for
                        // one message; then each chunk's combine behind its own RX wait, in posting order.
                        using Staged = xport::Ds41RawSlotsStagedExchange<std::remove_reference_t<decltype(wire)>, hipStream_t, dist::Tag>;
                        const std::uint32_t rows_per = (R + chunks - 1U) / chunks;
                        std::array<std::optional<Staged>, Impl::max_half_sum_chunks> posted;
                        std::array<float*, Impl::max_half_sum_chunks> chunk_own{};
                        std::uint32_t parts = 0;
                        for (std::uint32_t r0 = 0; r0 < R; r0 += rows_per, ++parts) {
                            const std::uint32_t rn = std::min(rows_per, R - r0);
                            const std::size_t part_bytes = std::size_t{rn} * H * 4U;
                            auto* own = static_cast<float*>(wire.send_staging(part_bytes));
                            ds41::HalfSumView part = v;
                            part.order = v.order + std::size_t{r0} * K;
                            part.low_counts = v.low_counts + r0;
                            part.rows = rn;
                            part.out = own;
                            half_sum_plus(part, partial_shared ? m.shared.p + std::size_t{r0} * H : nullptr);
                            chunk_own[parts] = own;
                            posted[parts].emplace(wire, st, own, part_bytes,
                                                  dist::Tag{static_cast<std::uint32_t>(dist::TagKind::half_sum), layer, parts});
                        }
                        if (!partial_shared) {
                            if (deferred_shared) {
                                enqueue_shared(*deferred_shared);
                                deferred_shared = nullptr;
                            } else if (m.prefetch_bytes) {
                                prefetch_after(s);
                            }
                        }
                        for (std::uint32_t k = 0, r0 = 0; k < parts; ++k, r0 += rows_per) {
                            const std::size_t at = std::size_t{r0} * H, n = std::size_t{std::min(rows_per, R - r0)} * H;
                            const auto* peer = static_cast<const float*>(posted[k]->finish(st));
                            const float* low = m.options.rank == 0U ? chunk_own[k] : peer;
                            const float* high = m.options.rank == 0U ? peer : chunk_own[k];
                            if (partial_shared) ds41::enqueue_add_f32(low, high, n, m.y.p + at, st);
                            else ds41::enqueue_canonical_sum(m.shared.p + at, low, high, n, m.y.p + at, st);
                            posted[k]->release(st);
                        }
                        break;
                    }
                    auto* own = static_cast<float*>(wire.send_staging(bytes));
                    v.out = own;
                    half_sum_plus(v, partial_shared ? m.shared.p : nullptr);
                    xport::ds41_exchange_raw_slots_staged<false>(wire, st, own, bytes,
                        dist::Tag{static_cast<std::uint32_t>(dist::TagKind::half_sum), layer, 0U}, [&] {
                            if (partial_shared) return;
                            if (deferred_shared) {
                                enqueue_shared(*deferred_shared);
                                deferred_shared = nullptr;
                            } else if (m.prefetch_bytes) {
                                prefetch_after(s);
                            }
                        }, [&](const void* peer_view) {
                            const auto* peer = static_cast<const float*>(peer_view);
                            const float* low = m.options.rank == 0U ? own : peer;
                            const float* high = m.options.rank == 0U ? peer : own;
                            if (partial_shared)
                                ds41::enqueue_add_f32(low, high, std::size_t{R} * H, m.y.p, st);
                            else
                                ds41::enqueue_canonical_sum(m.shared.p, low, high, std::size_t{R} * H, m.y.p, st);
                        });
                    break;
                }
                if (!partial_shared && ready_detail::moe())
                    if (const auto stage = wire.prepare_staged_ready(st, std::size_t{R} * H * 4U); stage.data) {
                        auto* own = static_cast<float*>(stage.data);
                        v.out = own;
                        ds41::enqueue_half_sum_ready(v, stage, st);
                        xport::ds41_exchange_half_sum_ready(wire, st, own, std::size_t{R} * H * 4U,
                            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::half_sum), layer, 0U}, [&] {
                                if (deferred_shared) {
                                    enqueue_shared(*deferred_shared);
                                    deferred_shared = nullptr;
                                } else if (m.prefetch_bytes) {
                                    prefetch_after(s);
                                }
                            }, [&](const auto& half_peer_view) {
                                const auto* half_peer_data = static_cast<const float*>(half_peer_view.data);
                                ds41::enqueue_canonical_sum_ready(m.shared.p, m.options.rank == 0U ? own : half_peer_data,
                                    m.options.rank == 0U ? half_peer_data : own, std::size_t{R} * H, m.y.p, half_peer_view, st);
                            });
                        break;
                    }
                v.out = m.half_own.p;
                half_sum_plus(v, partial_shared ? m.shared.p : nullptr);
                if (partial_shared) {  // S_r + P_r travels, y = (S0 + P0) + (S1 + P1)
                    xport::ds41_exchange_half_sum(wire, st, m.half_own.p, m.half_other.p,
                        std::size_t{R} * H * 4U, dist::Tag{static_cast<std::uint32_t>(dist::TagKind::half_sum), layer, 0U}, [] {});
                    const float* low = m.options.rank == 0U ? m.half_own.p : m.half_other.p;
                    const float* high = m.options.rank == 0U ? m.half_other.p : m.half_own.p;
                    ds41::enqueue_add_f32(low, high, std::size_t{R} * H, m.y.p, st);
                    break;
                }
                xport::ds41_exchange_half_sum(wire, st, m.half_own.p, m.half_other.p,
                    std::size_t{R} * H * 4U, dist::Tag{static_cast<std::uint32_t>(dist::TagKind::half_sum), layer, 0U}, [&] {
                        if (deferred_shared) {
                            enqueue_shared(*deferred_shared);
                            deferred_shared = nullptr;
                            // no read-ahead here: the shared expert already fills the half-sum transfer (ds41/batch-perf 8f869e3)
                        } else if (m.prefetch_bytes) {
                            prefetch_after(s);
                        }
                    });
                const float* low = m.options.rank == 0U ? m.half_own.p : m.half_other.p;
                const float* high = m.options.rank == 0U ? m.half_other.p : m.half_own.p;
                // the received half is in m.half_other on st (a model buffer, no transport lease); next written by the
                // next layer's exchanges, after its Engram flush or attention site has stored this expansion
                pending_sum = PendingSum{static_cast<std::int64_t>(layer), m.shared.p, low, high};
                break;
            }
            ds41::HalfSumView v{m.raw.p, m.route_w.p, m.built.order.p, m.built.low_counts.p, R, K, H, 0U, m.low.p};
            if (dual_half_sum) {
                ds41::enqueue_half_sum_dual(v, m.high.p, st);
            } else {
                for (std::uint32_t half = 0; half < 2U; ++half) {
                    v.half = half;
                    v.out = half == 0U ? m.low.p : m.high.p;
                    // shexp-tp, both ranks here: each half takes its rank's partial (S0 + P0, S1 + P1)
                    if (m.shexp_tp && m.half_sum_add) ds41::enqueue_half_sum_add(v, half == 0U ? m.shared.p : m.tr_p1.p, st);
                    else ds41::enqueue_half_sum(v, st);
                }
            }
            if (m.shexp_tp) {  // shexp-tp, both ranks here: y = (S0 + P0) + (S1 + P1)
                if (!m.half_sum_add) {
                    ds41::enqueue_add_inplace_f32(m.low.p, m.shared.p, std::size_t{R} * H, st);
                    ds41::enqueue_add_inplace_f32(m.high.p, m.tr_p1.p, std::size_t{R} * H, st);
                }
                ds41::enqueue_add_f32(m.low.p, m.high.p, std::size_t{R} * H, m.y.p, st);
                break;
            }
            pending_sum = PendingSum{static_cast<std::int64_t>(layer), m.shared.p, m.low.p, m.high.p};
            break;
        }
        case Op::head: {
            const bool hybrid_head = !m.hybrid_head.empty();
            // Final norm A8 only for the incumbent Q8_0 x A8 head; screened (Q8_0 x FP32), overlay, and trellis heads read F32 rows.
            const bool head_a8 = !use_screened_head && ds41::head_reads_a8(hybrid_head, !m.trellis_head.empty());
            m.head_rows_valid = !use_screened_head && ds41::head_rows_form(hybrid_head, !m.trellis_head.empty() && m.headout, R);
            // gate runs (gather) and world-1 kept logits read [row][vocab]: rows projected to head_rows go to logits too
            const auto head_rows_to_logits = [&] {
                if (!m.head_rows_valid || !(m.options.gather_logits || (m.options.slice_logits && !m.distributed()))) return;
                for (std::size_t k = 0; k < m.head_row_slices(); ++k) {
                    const auto& sl = m.head_row_slice(k);
                    const auto [rp, rs] = m.logits_rows(sl.first, V);
                    check(hipMemcpy2DAsync(m.logits.p + sl.first, std::size_t{V} * 4U, rp, rs * 4U, std::size_t{sl.count} * 4U, R,
                                           hipMemcpyDeviceToDevice, st),
                          "head rows");
                }
            };
            const Impl::HeadBinding key{stream_now(), post.on ? post.residual : nullptr, post.on ? post.sub : nullptr,
                post.on ? post.sub_low : nullptr, post.on ? post.sub_high : nullptr, post.on ? post.mixes : nullptr,
                R, fuse_hc, use_screened_head};
            const auto enqueue_head = [&] {
                if (fuse_hc) {
                    enqueue_site(nullptr, nullptr, m.identity_pre ? nullptr : m.mix_ffn.p, m.devf("output_norm.weight"), m.h.p,
                                 head_a8 ? m.site_codes.p : nullptr, head_a8 ? m.site_deltas.p : nullptr,
                                 head_a8 ? m.site_sums.p : nullptr, false);
                } else {
                    ds41::enqueue_hc_collapse(stream_now(), m.identity_pre ? nullptr : m.mix_ffn.p, R, H, m.h.p, st);
                    ds41::enqueue_rms_norm(m.h.p, m.devf("output_norm.weight"), R, H, H, 1e-20F, m.h.p, st);
                    if (head_a8)
                        ds41::enqueue_quantize_a8(m.h.p, H, R, m.site_codes.p, m.site_deltas.p, m.site_sums.p, st);
                }
                if (use_screened_head) {
                    check(m.screened_head->enqueue_lanes(m.h.p, R, H, m.screened_reply_dev, st, R > 1U),
                          "screened head");
                } else if (hybrid_head) {  // the overlay's head, as DeviceForward: integer evaluation of the final-normed FP32 rows
                    const auto target = [&](std::size_t k) {
                        const auto& [sl, slice_head] = m.hybrid_head[k];
                        float* y = m.head_rows_valid ? m.head_rows.p + ds41::head_rows_offset(k, W, sl.count)
                                                     : m.logits.p + sl.first;
                        return ::strix::hip_rot_lut::IntegerTarget{&slice_head.view, y};
                    };
                    if (!m.hybrid.launch_head_rows(m.hybrid_head.front().second, m.h.p, R, m.hybrid_head.size(), target, st))
                        throw std::logic_error("deepseek41 batch forward: the bound hybrid head declined a target pass");
                    head_rows_to_logits();
                } else if (!m.trellis_head.empty() && m.headout) {  // same rows and bits, no staging (R1 in place, R > 1 to head_rows)
                    for (std::size_t k = 0; k < m.trellis_head.size(); ++k) {
                        const auto& [sl, site] = m.trellis_head[k];
                        float* y = m.head_rows_valid ? m.head_rows.p + k * W * sl.count : m.logits.p + sl.first;
                        ds41::enqueue_trellis_linear_rows(*site, m.h.p, y, R, H, m.head_rows_valid ? sl.count : V, W, 5U, st);
                    }
                    head_rows_to_logits();
                } else if (!m.trellis_head.empty()) {  // trellis head (ds41-trellis-k5-v1:head): logits[row][slice] from F32 h
                    for (const auto& [sl, site] : m.trellis_head) ds41::enqueue_trellis_linear(*site, m.h.p, m.logits.p + sl.first, R, H, V, false, st);
                } else {
                    ds41::Q8A8View v;
                    m.site_weight(v, "output.weight");  // this rank's vocabulary slice
                    v.width = H;
                    v.first = 0;
                    v.count = m.head_slice.count;
                    v.per_group = m.head_slice.count;
                    v.codes = m.site_codes.p;
                    v.deltas = m.site_deltas.p;
                    v.rows = R;
                    v.x_stride = H;
                    v.out_stride = V;
                    v.out = m.logits.p + m.head_slice.first;
                    ds41::enqueue_q8_0_a8(v, st);
                }
            };
            // Integer head windows reuse resident scratch in stream order. The copies
            // to full logits, when needed, use the same fixed slices and pitches.
            auto* programs = !whole_graph && m.options.allow_graphs && m.head_graphs.cache_stats().recaptures < Impl::graph_capacity &&
                (!hybrid_head || m.segment_graphs) && ::strix::serve::capture_eligible({
                .profiling = m.options.layer_timing, .tracing = static_cast<bool>(tr), .layer_dump = capture_at >= 0})
                ? m.head_graphs.programs(key) : nullptr;
            // Keep the after-submit continuation even on the eager plan-building hit.
            const bool warm_head = programs && !m.trellis_head.empty() && !programs->metadata.warmed;
            m.head_graphs.run(warm_head ? nullptr : programs, 0U, st, enqueue_head);
            if (warm_head) programs->metadata.warmed = true;
            if (fuse_hc && post.on) stored_post();
            if (m.options.gather_logits) {  // gate runs: every row's slices exchanged so both ranks hold every logit
                const auto other = ds41::vocab_slice(c.vocab_size, 2U, 1U - m.options.rank);
                for (std::uint32_t r = 0; r < R; ++r)
                    wire.exchange(st, m.logits.p + std::size_t{r} * V + m.head_slice.first,
                                                     m.logits.p + std::size_t{r} * V + other.first, std::size_t{other.count} * 4U,
                                                     dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), r, 0U});
                check(hipMemcpyAsync(logit_reply, m.logits.p, std::size_t{R} * V * 4U, hipMemcpyDeviceToHost, st), "logits");
            } else if (m.options.slice_logits) {
                const auto [rp, rs] =
                    m.distributed() ? m.logits_rows(m.head_slice.first, V) : std::pair<const float*, std::size_t>{m.logits.p, V};
                check(hipMemcpy2DAsync(logit_reply, std::size_t{m.head_slice.count} * 4U, rp, rs * 4U,
                                       std::size_t{m.head_slice.count} * 4U, R, hipMemcpyDeviceToHost, st),
                      "logits");
            }
            break;
        }
        case Op::argmax: {
            if (use_screened_head) break;
            if (sampled_rows != 0U) {
                const auto indices = std::span(sample_indices).first(sample_count);
                if (m.head_rows_valid) {  // HEADOUT and the hybrid head write contiguous slices, not the full-row head buffer.
                    for (std::size_t k = 0; k < m.head_row_slices(); ++k) {
                        const auto& sl = m.head_row_slice(k);
                        const auto [lp, ls] = m.logits_rows(sl.first, V);
                        for (const auto row : indices)
                            check(hipMemcpyAsync(m.logits.p + std::size_t{row} * V + sl.first, lp + std::size_t{row} * ls,
                                                 std::size_t{sl.count} * sizeof(float), hipMemcpyDeviceToDevice, st), "sample HEADOUT logits");
                    }
                }
                if (!m.options.gather_logits) m.gather_sampled_logits(wire, indices);
                if (sample_count == R) break;
                if (m.distributed())
                    check(hipMemsetAsync(m.cand_own.p, 0, std::size_t{R} * sizeof(ds41::ArgmaxCandidate), st), "sample candidate holes");
            }
            // One unchanged launch per slice on greedy-only steps. Mixed steps launch only the contiguous greedy runs.
            const auto for_greedy = [&](auto fn) {
                if (sampled_rows == 0U) {
                    fn(0U, R);
                    return;
                }
                for (std::uint32_t row = 0; row < R;) {
                    const auto first = row;
                    while (row < R && (sampled_rows & wire_row_bit(row)) == 0U) ++row;
                    if (row != first) fn(first, row - first);
                    else ++row;
                }
            };
            const auto argmax = [&](const float* lp, std::size_t ls, ds41::VocabSlice slice, ds41::ArgmaxCandidate* out) {
                for_greedy([&](std::uint32_t first, std::uint32_t count) {
                    ds41::enqueue_argmax(lp + std::size_t{first} * ls, count, slice.count, static_cast<std::uint32_t>(ls),
                                         slice.first, m.partial.p, out + first, st);
                });
            };
            const auto combine = [&](const ds41::ArgmaxCandidate* first, const ds41::ArgmaxCandidate* second) {
                for_greedy([&](std::uint32_t row, std::uint32_t count) {
                    ds41::enqueue_combine_argmax(first + row, second + row, count, m.best.p + row, st);
                });
            };
            if (m.distributed()) {
                const auto& sl = m.head_slice;
                const auto [lp, ls] = m.logits_rows(sl.first, V);
                argmax(lp, ls, sl, m.cand_own.p);
                wire.exchange(st, m.cand_own.p, m.cand_other.p, std::size_t{R} * sizeof(ds41::ArgmaxCandidate),
                                                 dist::Tag{static_cast<std::uint32_t>(dist::TagKind::argmax), 0U, 0U});
                const auto* first = m.options.rank == 0U ? m.cand_own.p : m.cand_other.p;
                const auto* second = m.options.rank == 0U ? m.cand_other.p : m.cand_own.p;
                combine(first, second);
                if (score_slots_ != 0U) {  // this rank's slice partials, swapped with the peer's in one exchange
                    enqueue_hip_logprob_partials({lp, R, sl.count, static_cast<std::uint32_t>(ls), sl.first, kLogprobPartialTop, nullptr,
                                                  m.score_own.p}, st);
                    wire.exchange(st, m.score_own.p, m.score_other.p, std::size_t{R} * sizeof(LogprobPartial),
                                  dist::Tag{static_cast<std::uint32_t>(dist::TagKind::argmax), 1U, 0U});
                    const auto* s0 = m.options.rank == 0U ? m.score_own.p : m.score_other.p;
                    const auto* s1 = m.options.rank == 0U ? m.score_other.p : m.score_own.p;
                    check(hipMemcpyAsync(m.score_pinned.p, s0, std::size_t{R} * sizeof(LogprobPartial), hipMemcpyDeviceToHost, st), "scores");
                    check(hipMemcpyAsync(m.score_pinned.p + R, s1, std::size_t{R} * sizeof(LogprobPartial), hipMemcpyDeviceToHost, st), "scores");
                }
            } else {
                const auto r0 = ds41::vocab_slice(c.vocab_size, 2U, 0U), r1 = ds41::vocab_slice(c.vocab_size, 2U, 1U);
                const auto [l0, s0] = m.logits_rows(r0.first, V);
                const auto [l1, s1] = m.logits_rows(r1.first, V);
                argmax(l0, s0, r0, m.cand0.p);
                argmax(l1, s1, r1, m.cand1.p);
                combine(m.cand0.p, m.cand1.p);
                if (score_slots_ != 0U) {  // world 1: both slices here, the same two partials per row as a pair
                    enqueue_hip_logprob_partials({l0, R, r0.count, static_cast<std::uint32_t>(s0), r0.first, kLogprobPartialTop, nullptr,
                                                  m.score_own.p}, st);
                    enqueue_hip_logprob_partials({l1, R, r1.count, static_cast<std::uint32_t>(s1), r1.first, kLogprobPartialTop, nullptr,
                                                  m.score_other.p}, st);
                    check(hipMemcpyAsync(m.score_pinned.p, m.score_own.p, std::size_t{R} * sizeof(LogprobPartial), hipMemcpyDeviceToHost, st), "scores");
                    check(hipMemcpyAsync(m.score_pinned.p + R, m.score_other.p, std::size_t{R} * sizeof(LogprobPartial), hipMemcpyDeviceToHost, st), "scores");
                }
            }
            check(hipMemcpyAsync(m.best_pinned.p, m.best.p, std::size_t{R} * sizeof(ds41::ArgmaxCandidate), hipMemcpyDeviceToHost, st), "tokens");
            break;
        }
        }
        if (s.op == Op::routed_experts) join_shared();  // inside the step: a captured FFN segment or span joins its fork
        if (tr) {
            ++trace_op;
            check(hipEventRecord(m.trace_events.events[trace_op], st), "batch trace op");
            tr->op(to_string(s.op), s.layer, s.site, m.comm_seconds() - trace_comm, static_cast<int>(trace_op));
        }
        return true;
    };
    auto enqueue_plan = [&] {
        const auto& steps = m.plan.steps;
        const bool capture =
#ifdef STRIX_HAVE_TIERSTREAM_HIP
            (!m.native || native_pass) &&
#endif
            m.segment_graphs && m.segment_graphs->cache_stats().recaptures < Impl::graph_capacity &&
            !front_cut && !tail && ::strix::serve::capture_eligible({
            .profiling = m.options.layer_timing, .tracing = tr != nullptr});
        // Consecutive stages often share the binding. Keep only the most
        // recent lookup for this step, never across another LRU touch.
        Impl::SegmentGraphs::Programs* recent = nullptr;
        bool recent_ready = false;
        const auto segment_programs = [&](bool ready) {
            if (!recent || ready != recent_ready) {
                recent = m.segment_graphs->programs({R, ready, dual_half_sum});
                recent_ready = ready;
            }
            return recent;
        };
        const auto report_refusal = [&](std::size_t stage) {
            const auto& refusal = m.segment_graphs->capture_refusal();
            if (refusal.count == 1U && !m.segment_refusal_reported) {
                m.segment_refusal_reported = true;
                std::fprintf(stderr, "deepseek41 batch graphs: stage %zu declined (%s %s), running eagerly\n",
                             stage, refusal.cause, refusal.detail.c_str());
            }
        };
        if (capture && m.graph_spans) {
            // STRIX_DS41_BATCH_GRAPH_SPANS: every maximal run of at least two device-only steps is one graph (stage = its
            // first step). Their launches read fixed buffers, the weights and the step's device inputs (tokens, positions,
            // rope rows), never a host value of the step. What breaks a span: the Engram rows (host reads and their
            // exchange), the per-segment attention kernels (slot caches, segment positions and carry flips on the host),
            // the tensor-parallel o_b and the MoE half-sum exchanges, the head and argmax (their own graphs and replies).
            // One rank has no exchanges, so a layer is two spans: up to window_write, and from o_a to the next layer's.
            const auto span_step = [&](const Step& s) {
                switch (s.op) {
                case Op::embed: case Op::hc_mix: case Op::hc_pre: case Op::rms_norm: case Op::hc_post:
                case Op::q_a: case Op::q_b: case Op::kv: case Op::o_a:
                case Op::router: case Op::shared_expert: case Op::routed_experts:
                    return true;
                case Op::o_b: return !tp;
                case Op::combine: return !m.distributed();
                default: return false;
                }
            };
            // The host bookkeeping the steps read and write (Impl::SpanHostState). A replay runs no host code: it
            // starts only from the recorded entry state and leaves the recorded exit state.
            const auto host_state = [&] {
                Impl::SpanHostState h;
                h.cur = m.cur;
                h.identity_pre = m.identity_pre;
                h.x_a8 = x_a8;
                h.q_a8 = q_a8;
                h.kv_done = kv_done;
                h.routes_ready = routes_ready;
                h.post_on = post.on;
                h.post_sub = post.sub;
                h.post_sub_low = post.sub_low;
                h.post_sub_high = post.sub_high;
                h.post_residual = post.residual;
                h.post_mixes = post.mixes;
                h.site_mix = site_mix;
                h.late_mix = late_mix;
                h.deferred_shared = deferred_shared;
                h.shared_forked = shared_forked;
                h.pending_layer = pending_sum.layer;
                h.pending_shared = pending_sum.shared;
                h.pending_low = pending_sum.low;
                h.pending_high = pending_sum.high;
                h.capture_at = capture_at;
                h.layer_counts = layer_counts;
                return h;
            };
            const auto set_host_state = [&](const Impl::SpanHostState& h) {
                m.cur = h.cur;
                m.identity_pre = h.identity_pre;
                x_a8 = h.x_a8;
                q_a8 = h.q_a8;
                kv_done = h.kv_done;
                routes_ready = h.routes_ready;
                post.on = h.post_on;
                post.sub = h.post_sub;
                post.sub_low = h.post_sub_low;
                post.sub_high = h.post_sub_high;
                post.residual = h.post_residual;
                post.mixes = static_cast<const ds41::HcMix*>(h.post_mixes);
                site_mix = static_cast<const Step*>(h.site_mix);
                late_mix = static_cast<const Step*>(h.late_mix);
                deferred_shared = static_cast<const Step*>(h.deferred_shared);
                shared_forked = h.shared_forked;
                pending_sum = PendingSum{h.pending_layer, h.pending_shared, h.pending_low, h.pending_high};
                capture_at = h.capture_at;
                layer_counts = h.layer_counts;
            };
            const auto eager = [&](std::size_t first, std::size_t end) {
                for (auto j = first; j < end; ++j) (void)enqueue_op(j);  // capture excludes FRONT steps: never false
            };
            const auto run_span = [&](std::size_t first, std::size_t end) {
                auto* programs = segment_programs(false);
                if (!programs) return eager(first, end);
                auto& spans = programs->metadata.spans;
                if (spans.size() < steps.size()) spans.resize(steps.size());
                auto& rec = spans[first];
                const auto entry = host_state();
                if (rec.recorded && (rec.end != end || !(rec.entry == entry))) {
                    if (m.span_entry_mismatches++ == 0U)
                        std::fprintf(stderr, "deepseek41 batch graphs: the span at step %zu entered from another host state; "
                                     "such spans run eagerly\n", first);
                    return eager(first, end);
                }
                // Trellis plans bind site, buffers and row count. The first real submission
                // warms every plan in this span outside capture, including grouped o_a.
                // Keep the entry guard active between warm-up and recording as well.
                if (m.trellis && !rec.recorded) {
                    eager(first, end);
                    rec = Impl::SpanRecord{true, end, entry, host_state()};
                    return;
                }
                bool ran = false;
                m.segment_graphs->run(programs, first, st, [&] {
                    set_host_state(entry);  // a declined recording runs the span again, eagerly, from the same state
                    ran = true;
                    eager(first, end);
                });
                report_refusal(first);
                if (ran) rec = Impl::SpanRecord{true, end, entry, host_state()};
                else set_host_state(rec.exit);
            };
            const unsigned captures_before = m.segment_graphs->instantiations();
            for (std::size_t i = first_step; i < steps.size(); ++i) {
                std::size_t end = i;
                while (end < steps.size() && span_step(steps[end])) ++end;
                if (end - i < 2U) {
                    if (!enqueue_op(i)) break;
                    continue;
                }
                run_span(i, end);
                i = end - 1U;
            }
            if (const unsigned captures = m.segment_graphs->instantiations(); captures != captures_before)
                ::strix::serve::DecodeGraphStats("deepseek41", m.options.rank).capture("batch-spans", R, captures_before, captures);
            join_shared();  // a plan cut between a fork and its routed experts
            settle_sum();
            return;
        }
        for (std::size_t i = first_step; i < steps.size(); ++i) {
            // Q8 projections consume fixed workspace rows. Position-dependent
            // state starts at window_write. Keep the optional paired path eager.
            if (capture && steps[i].op == Op::q_a && !fuse_qa_kv && !kv_done && !q_a8 &&
                pending_sum.layer < 0 && capture_at < 0 && i + 3U < steps.size() &&
                steps[i + 1].op == Op::rms_norm && steps[i + 1].site == "q" &&
                steps[i + 2].op == Op::q_b && steps[i + 3].op == Op::kv &&
                !m.trellis_site(steps[i].weights[0]) && !m.trellis_site(steps[i + 3].weights[0]) &&
                m.trellis_attn.empty()) {
                auto* programs = segment_programs(x_a8);
                const auto stage = m.options.layers + static_cast<unsigned>(steps[i].layer);
                m.segment_graphs->run(programs, stage, st, [&] {
                    // A failed paired recording may have set kv_done before reaching Op::kv.
                    kv_done = false;
                    q_a8 = false;
                    for (auto j = i; j <= i + 3U; ++j) (void)enqueue_op(j);
                });
                report_refusal(stage);
                i += 3U;
                continue;
            }
            // All shared modes now have a contiguous device-only FFN segment.
            if (capture && pending_sum.layer < 0 && capture_at < 0 && steps[i].op == Op::router) {
                const auto layer = steps[i].layer;
                const auto last = i + 2U;
                if (layer >= 0 && last < steps.size() && steps[last].op == Op::routed_experts &&
                    steps[last].layer == layer && steps[i + 1].op == Op::shared_expert &&
                    steps[i + 1].layer == layer) {
                    auto* programs = segment_programs(x_a8);
                    const auto stage = static_cast<std::size_t>(layer);
                    // Fixed segments bypass run_span. A trellis shared expert can also
                    // build plans on the overlap stream during this first submission.
                    auto* candidate = programs;
                    if (programs && m.trellis) {
                        auto& warmed = programs->metadata.ffn_warmed;
                        if (warmed.size() <= stage) warmed.resize(stage + 1U);
                        if (!warmed[stage]) candidate = nullptr;
                    }
                    m.segment_graphs->run(candidate, stage, st, [&] {
                        for (auto j = i; j <= last; ++j) (void)enqueue_op(j);
                    });
                    if (programs && !candidate) programs->metadata.ffn_warmed[stage] = 1U;
                    report_refusal(stage);
                    // Replay skips the host assignment in Op::shared_expert.
                    if (m.shared_mode == 1 && !m.shexp_tp) deferred_shared = &steps[i + 1];
                    i = last;
                    continue;
                }
            }
            if (!enqueue_op(i)) break;
        }
        join_shared();  // a plan cut between a fork and its routed experts (FRONT steps)
        settle_sum();  // a plan that ends at a combine: y stored, as before
    };
    // The union counts of every layer retire with the other pinned step replies.
    auto enqueue_counts = [&] {
        check(hipMemcpyAsync(m.counts_pinned.p, m.built.counts.p, std::size_t{8U} * m.options.layers,
                             hipMemcpyDeviceToHost, st), "union counts");
    };
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (native_pass) {
        const auto pass = [&] {
            if (whole_graph) {
                upload_rows();
                if (engram_in_range)
                    check(hipMemcpyAsync(m.erows.p, m.erows_pinned.p, std::size_t{engram_in_range} * R * cols * 264U,
                                         hipMemcpyHostToDevice, st), "pass engram rows");
            }
            m.native->enqueue_begin(st);
            enqueue_plan();
            enqueue_counts();
            m.native->enqueue_end(st);
        };
        bool launched = false;
        Impl::PassRecord* warming = nullptr;
        if (whole_graph) {
            auto& layers = m.slots[segment.slot].layers;
            const auto snapshot = [&] {
                PassState state{m.cur, m.identity_pre, m.head_rows_valid};
                for (unsigned l = 0; l < state.carry.size(); ++l) state.carry[l] = layers[l].carry_cur;
                return state;
            };
            const auto apply = [&](const PassState& state) {
                m.cur = state.cur;
                m.identity_pre = state.identity;
                m.head_rows_valid = state.head_rows;
                for (unsigned l = 0; l < state.carry.size(); ++l) layers[l].carry_cur = state.carry[l];
            };
            const auto entry = snapshot();
            auto* program = m.warm_pass.programs({R, segment.slot, pass_grid, m.slots[segment.slot].pool_begin, entry, dual_half_sum});
            // Whole-pass capture bypasses the segment and head caches.
            if (program && (!m.trellis || program->metadata.warmed)) {
                launched = m.warm_pass.try_launch(*program, 0, st, [&] {
                    pass();
                    program->metadata.exit = snapshot();
                }, [&] {
                    // Capture itself never opens a token.
                    m.native->begin_pass();
                    return true;
                });
                apply(launched ? program->metadata.exit : entry);
                if (!launched) {
                    post = {};
                    pending_sum = {};
                    deferred_shared = site_mix = late_mix = nullptr;
                    capture_at = -1;
                    shared_forked = x_a8 = q_a8 = kv_done = routes_ready = false;
                }
            } else if (program) {
                warming = &program->metadata;
            }
        }
        if (!launched) {
            m.native->begin_pass();
            pass();
            if (warming) warming->warmed = true;
        }
        m.native->retire_pass(R, launched);
        pass_lock.unlock();
    } else
#endif
    if (run_ahead_step) {
        const exec::BorrowedRouteCounters attribution;
        auto submit_plan = [&] { attribution.run(enqueue_plan); };
        m.run_ahead->submit_and_retire(submit_plan, enqueue_counts);
    } else enqueue_plan();
    if (tr) tr->last_event(st);
    if (front_cut != 0U) {  // a FRONT step: the cut after layer front_cut - 1 of every segment, as a TAIL step_boundary reads it
        namespace pipe = ds41::pipe;
        flush_post();  // the last layer's expansion is still pending with the fused hc sites
        const auto fcut = pipe::plan_boundary(m.model.layers, front_cut);
        const auto geo = pipe::boundary_geometry(c);
        const std::size_t row_floats = std::size_t{hc} * H;
        check(hipStreamSynchronize(st), "front step");
        if (engram_async) {
            engram_io.finish();
            stats_.engram_seconds = engram_read_seconds;
        }
        front_out->clear();
        // Every piece of every segment's cut into ONE reusable pinned buffer, one copy each, and one wait for all of
        // them below (a wait per piece cost 2 to 7 round trips to the device per segment).
        std::vector<pipe::ExportLayout> layouts;
        std::vector<std::size_t> base;
        std::size_t packed = 0;
        for (const auto& g : segments) {
            layouts.push_back(pipe::export_layout(fcut, geo, g.position, g.count));
            base.push_back(packed);
            packed += static_cast<std::size_t>(layouts.back().bytes);
        }
        if (packed > m.front_pinned.n) m.front_pinned = Pinned<std::uint8_t>(std::max<std::size_t>(packed, std::size_t{1} << 20U));  // the stream is drained
        if (geo.mix_floats() * 4U != sizeof(ds41::HcMix) || geo.kv_entry_bytes != attn::kKvEntryBytes || geo.idx_entry_bytes != attn::kIdxEntryBytes ||
            geo.topk != attn::kTopK)
            throw std::logic_error("deepseek41 batch forward: the boundary geometry is not the device state's");
        for (std::size_t i = 0; i < segments.size(); ++i) {
            const auto& g = segments[i];
            for (const auto& piece : layouts[i].pieces) {
                if (piece.bytes == 0U) continue;
                const void* src = nullptr;
                switch (piece.kind) {
                case pipe::ExportKind::stream: src = m.streams[m.cur].p + std::size_t{g.first} * row_floats; break;
                case pipe::ExportKind::mix: src = m.mix_ffn.p + g.first; break;
                case pipe::ExportKind::kv: src = m.slots[g.slot].layers[piece.layer].kv + std::size_t{piece.first} * attn::kKvEntryBytes; break;
                case pipe::ExportKind::idx_keys: src = m.slots[g.slot].layers[piece.layer].idx + std::size_t{piece.first} * attn::kIdxEntryBytes; break;
                case pipe::ExportKind::topk_counts: src = m.scratch[piece.layer].idx_count.p + g.first; break;
                case pipe::ExportKind::topk_ids: src = m.scratch[piece.layer].idx.p + std::size_t{g.first} * attn::kTopK; break;
                case pipe::ExportKind::candidates: src = m.candidates.p + std::size_t{g.first} * m.cand_words; break;
                }
                check(hipMemcpyAsync(m.front_pinned.p + base[i] + piece.offset, src, static_cast<std::size_t>(piece.bytes), hipMemcpyDeviceToHost, st),
                      "front boundary");
            }
        }
        check(hipStreamSynchronize(st), "front boundary");
        for (std::size_t i = 0; i < segments.size(); ++i) {
            const auto& g = segments[i];
            std::vector<std::uint32_t> tokens;
            for (std::uint32_t k = 0; k < g.count; ++k) tokens.push_back(rows[g.first + k].token);
            front_out->push_back(pipe::unpack_export(layouts[i], fcut, geo, tokens, {m.front_pinned.p + base[i], static_cast<std::size_t>(layouts[i].bytes)}));
        }
        // the slots' positions and Engram histories stay where they were: the TAIL half of the step (step_boundary) moves them
        for (const auto& g : segments) m.slots[g.slot].hasher->truncate(g.position);
        m.front_segments.clear();
        for (const auto& g : segments) m.front_segments.push_back({g.slot, g.first, g.count, g.position});
        m.last_step_screened = false;
        tokens_.clear();
        stats_.seconds = seconds_since(t_step);
        return tokens_;
    }
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (!native_pass)
#endif
    if (!run_ahead_step) enqueue_counts();
    check(hipStreamSynchronize(st), "step");
    if (engram_async) {
        engram_io.finish();
        stats_.engram_seconds = engram_read_seconds;
    }
    if (channel_step) m.decode_wire->drain_and_account(
        [&](std::uint64_t exchanges, std::uint64_t bytes, double producer_wait, double wire_seconds, double check_seconds) {
            m.options.communicator->account_borrowed_transport(exchanges, bytes, producer_wait, wire_seconds, check_seconds);
        });
    if (channel_step && m.decode_pair_join.packed() &&
        batch_forward_detail::decode_wire_needs_peer_settle(m.decode_pair_join.format())) {
        batch_forward_detail::settle_decode_wire_pair(
            m.decode_pair_join.format(), m.decode_xport_steps,
            [&] { m.decode_pair_join.settle(m.decode_xport_steps); },
            [&](std::uint32_t local_invalid) {
                std::uint32_t peer_invalid = 0U;
                m.options.communicator->exchange_host(
                    {reinterpret_cast<const std::byte*>(&local_invalid), sizeof(local_invalid)},
                    {reinterpret_cast<std::byte*>(&peer_invalid), sizeof(peer_invalid)},
                    dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control),
                              batch_forward_detail::kDecodeWireInvalidTagLayer, m.decode_xport_steps});
                return peer_invalid;
            });
    }
    if (run_ahead_step) {
        if (m.options.gather_logits || m.options.slice_logits)
            std::copy_n(logit_reply, std::size_t{R} * (m.options.gather_logits ? V : m.head_slice.count), m.logits_host.data());
        if (!m.run_ahead_reported) {
            std::fprintf(stderr, "deepseek41 hip run-ahead active rank=%u\n", m.options.rank);
            m.run_ahead_reported = true;
        }
    }
    if (sampled_rows != 0U) {
        std::array<std::uint32_t, extended_max_rows> decided;
        decided.fill(V);
        auto sampled = std::span(decided).first(sample_count);
        std::exception_ptr error;
        if (m.options.rank == 0U) {
            try {
                // Every request's sampled rows in one device call (one kernel sequence per transform, one wait);
                // a request whose policy takes the host path decides alone.
                std::array<DeviceSampleRow, extended_max_rows> request_rows{};
                std::array<DeviceSampleGroup, extended_max_rows> device_groups{};
                std::array<std::size_t, extended_max_rows> device_next{};
                std::size_t used = 0, groups = 0;
                for (const auto& g : segments) {
                    const auto first = used;
                    for (std::uint32_t offset = 0; offset < g.count; ++offset) {
                        const auto row = g.first + offset;
                        if ((sampled_rows & wire_row_bit(row)) == 0U) continue;
                        const auto address = reinterpret_cast<std::uintptr_t>(m.logits.p + std::size_t{row} * V);
                        request_rows[used++] = {{ {}, address, std::uint64_t{V} * sizeof(float), 0U},
                                                serve::sampled_position(g.position, offset)};
                    }
                    if (used == first) continue;
                    const auto request = std::span(request_rows).subspan(first, used - first);
                    m.patch_sample_rows(*samplers[g.slot], request);
                    if (device_token_sampling_enabled(samplers[g.slot]->policy())) {
                        device_next[groups] = first;
                        device_groups[groups++] = {samplers[g.slot], request};
                    } else {
                        m.decide_sampled_logits(*samplers[g.slot], request, sampled.subspan(first, request.size()));
                    }
                }
                if (groups != 0U) {
                    const auto decisions = m.device_sampler->decide(std::span(device_groups).first(groups), m.stream);
                    std::size_t at = 0;
                    for (std::size_t k = 0; k < groups; ++k)
                        for (std::size_t r = 0; r < device_groups[k].rows.size(); ++r) sampled[device_next[k] + r] = decisions[at++].token;
                }
            } catch (...) {
                error = std::current_exception();
                decided.fill(V);
            }
        }
        m.publish_sampled_tokens(sampled, 3U);
        if (error) std::rethrow_exception(error);
        serve::apply_sampled_tokens(sampled_rows, sampled, [&](std::size_t row, std::uint32_t token) {
            if (token >= V) throw std::runtime_error("deepseek41 batch forward: rank 0 could not sample a decode row");
            m.best_pinned.p[row] = {0.0F, token, 1U};
        });
    }
    // Engine and server read the same communicator totals. Channel progress
    // time overlaps device execution and must not be added to step wall time.
    if (m.options.slice_logits || m.options.gather_logits)
        std::fprintf(stderr, "ds41 decode qualification: rank=%u route=%s channel_steps=%llu declined=%llu\n",
                     m.options.rank, ds41::decode_xport_name(channel_step),
                     static_cast<unsigned long long>(m.decode_xport_steps),
                     static_cast<unsigned long long>(m.decode_xport_declined));
    m.last_step_screened = use_screened_head;
    tokens_.resize(R);
    if (use_screened_head) {
        const auto* replies = m.screened_reply_host.get();
        for (std::uint32_t r = 0; r < R; ++r) {
            if (replies[r].status != 0U) throw std::runtime_error("deepseek41 batch forward: non-finite logits");
            tokens_[r] = replies[r].token;
        }
    } else {
        for (std::uint32_t r = 0; r < R; ++r) {
            if (m.best_pinned.p[r].finite == 0U) throw std::runtime_error("deepseek41 batch forward: non-finite logits");
            tokens_[r] = m.best_pinned.p[r].index;
        }
    }
    if (channel_step && m.decode_pair_join.packed() &&
        !batch_forward_detail::decode_wire_needs_peer_settle(m.decode_pair_join.format()))
        m.decode_pair_join.settle(m.decode_xport_steps);
    scored_.assign(score_slots_ != 0U ? R : 0U, 0U);
    scores_.resize(scored_.size());
    for (std::uint32_t r = 0; r < scored_.size(); ++r) {  // the scored slots' rows: FP64 merge of the two slices
        if (rows[r].slot >= 64U || ((score_slots_ >> rows[r].slot) & 1U) == 0U) continue;
        const LogprobPartial parts[2] = {m.score_pinned.p[r], m.score_pinned.p[R + r]};
        auto& sc = scores_[r];
        sc = combine_logprob_partials(parts, kLogprobPartialTop);
        // the emitted token is the greedy one, i.e. the merged top 1 (value descending, lowest ID first): a difference
        // is a scoring or a selection bug, never a token to emit
        if (sc.top.empty() || sc.top.front().id != tokens_[r])
            throw std::logic_error("deepseek41 batch forward: scored top differs from the greedy token");
        sc.has_target = true;
        sc.target_logprob = sc.top.front().logprob;
        sc.target_rank = 1U;
        scored_[r] = 1U;
    }
    m.last_segments.clear();
    for (const auto& g : segments) {
        m.slots[g.slot].position += g.count;
        m.last_segments.push_back({g.slot, g.first, g.count, g.position});
    }
    if (engram_spec_guard.armed) {
        engram_spec_guard.armed = false;
        m.engram_spec_rows = R;
    }
    m.last_first_layer = first_layer;
    if (tail && m.front_segments.size() == m.last_segments.size() &&
        std::equal(m.front_segments.begin(), m.front_segments.end(), m.last_segments.begin(),
                   [](const auto& a, const auto& b) { return a.slot == b.slot && a.first == b.first && a.count == b.count && a.position == b.position; }))
        m.last_first_layer = 0;  // step_front ran the same rows in this process just before: the stash of every layer is this step's
    m.front_segments.clear();
    for (std::uint32_t l = first_layer; l < m.options.layers; ++l) {
        stats_.union_experts[l] = m.counts_pinned.p[2U * l];
        stats_.max_rows_per_expert[l] = m.counts_pinned.p[2U * l + 1U];
        stats_.expert_bytes += std::uint64_t{stats_.union_experts[l]} * m.expert_bytes;
    }
    if (m.distributed()) {
        const auto& comm = m.options.communicator->stats();
        stats_.exchange_seconds = comm.seconds - comm_at_start.seconds;
        stats_.exchanges = comm.exchanges - comm_at_start.exchanges;
        stats_.exchange_bytes = comm.bytes_sent - comm_at_start.bytes_sent;
    }
    stats_.seconds = seconds_since(t_step);
    if (tr) tr->finish(m.trace_events.events, stats_.seconds);
    return tokens_;
}

}  // namespace strix::deepseek41
