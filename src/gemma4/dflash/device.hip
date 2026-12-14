#include <hip/hip_runtime.h>
#include "device.hpp"
#include "gemma4/model/model.hpp"
#include "../../spec/dflash/dflash_f32_resident.hpp"
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include "strix/levers.hpp"

// Gemma / Nemotron adapter of the shared declared-FP32 block drafter (spec/dflash_f32_resident.hpp): the g4-dflash-v1.1
// policy (plan, declared exp / SiLU / tanh, GQA group, attention scale) and the target's strict g4-v1 primitives.
namespace strix::gemma4::dflash {
namespace {
using gpu::Buffer;
void require(bool ok, const char* text) {
    if (!ok) throw std::runtime_error(std::string("device dflash: ") + text);
}

struct Policy {
    using Plan = attn::tagged_block::Plan<window, block, attention_chunk>;
    static constexpr unsigned kGroup = 4U;
    static constexpr float kScale = attention_scale;
    static constexpr std::uint64_t kPositionLimit = position_limit;
    __device__ static float exp(float x) { return declared_exp(x); }
    __device__ static float silu(float gate) { return declared_silu(gate); }
    __device__ static float tanh(float x) { return declared_tanh(x); }
};

// The target's g4-v1 primitives (dense rows, norms, head norm + table RoPE, residual, embedding boundary, argmax).
struct Ops {
    using Matrix = LinearView;
    using Candidate = gpu::Candidate;
    gpu::Queue queue = nullptr;
    void bind_stream(hipStream_t stream) { queue = stream; }
    LinearView embedding;
    const float* rope = nullptr;
    bool shared = true;
    Buffer format_scratch, candidates, winner_rows;
    void linear(const LinearView& w, const float* in, unsigned rows, float* out, unsigned* failure) {
        gpu::linear(w, in, rows, out, shared, queue, failure, format_scratch.data());
    }
    void norm(const float* in, const LinearView& w, float* out, unsigned rows, unsigned width) {
        gpu::norm(in, w, out, rows, width, queue);
    }
    void rotate(float* values, const LinearView& w, unsigned rows, unsigned heads, unsigned dim, const std::uint64_t* positions) {
        gpu::normalize_and_rotate_heads(values, w, rows, heads, dim, positions, rope, false, queue);
    }
    void residual(float* x, const float* branch, std::size_t count) {
        gpu::residual(x, branch, static_cast<std::uint32_t>(count), {}, queue);
    }
    void finite(const float* values, std::size_t count, unsigned* failure) { gpu::check_finite(values, count, failure, queue); }
    void embed(const std::uint32_t* tokens, unsigned rows, float* out) {
        gpu::embedding(embedding, tokens, rows, out, embedding_scale, queue);
    }
    void argmax(const float* logits, unsigned rows, unsigned width) {
        gpu::argmax(logits, rows, width, candidates.as<gpu::Candidate>(), winner_rows.as<gpu::Candidate>(), queue);
    }
    const Candidate* winner_data() const { return winner_rows.as<Candidate>(); }
};
using Resident = spec::dflash::F32Resident<Policy, Ops>;
static_assert(Resident::kDrafts == max_drafts, "draft rows");

spec::dflash::Config config_of(const Shape& s, std::uint32_t vocab) {
    spec::dflash::Config c;
    c.hidden = s.hidden; c.heads = s.heads; c.kv_heads = s.kv_heads; c.head_dim = s.head_dim;
    c.intermediate = s.inter; c.layers = s.layers; c.block = block; c.window = window; c.mask_token = mask_id;
    c.vocab = vocab; c.target_layers.assign(tap_layers.begin(), tap_layers.end());
    return c;
}
}

struct DraftModel::Impl {
    Shape s;
    LinearView embedding;
    spec::dflash::F32Model<LinearView> model;
    std::vector<Buffer> weights;
    Buffer rope;
    LinearView upload(const void* data, unsigned outputs, unsigned inputs, WeightFormat format, std::size_t stride) {
        weights.emplace_back(std::size_t(outputs) * stride);
        weights.back().upload(data, weights.back().size());
        return {weights.back().as<std::uint8_t>(), outputs, inputs, stride, format};
    }
    LinearView upload(const Bf16Matrix& m) { return upload(m.bits.data(), m.outputs, m.width, WeightFormat::bf16, m.width * 2ULL); }
    LinearView upload(const std::vector<float>& w) { return upload(w.data(), 1, unsigned(w.size()), WeightFormat::f32, w.size() * 4); }
};

struct DeviceDrafter::Impl {
    std::shared_ptr<const DraftModel> model;
    Shape s;
    std::uint32_t embedding_rows = 0;
    std::unique_ptr<Resident> resident;
    mutable DeviceTimings times;
};

DraftModel::DraftModel(const Weights& w, RopeView table, LinearView embedding, LinearView head)
    : impl_(std::make_unique<Impl>()) {
    gpu::require_device(); w.validate(); table.validate();
    require(table.head_dim == w.shape.head_dim, "rotary shape");
    require(embedding.data && head.data && embedding.inputs == w.shape.hidden && head.inputs == w.shape.hidden &&
        embedding.outputs > mask_id && head.outputs > 0 && head.outputs <= gemma4::vocab &&
        embedding.row_bytes >= packed_row_bytes(embedding.format, embedding.inputs) &&
        (head.format == WeightFormat::exl3_mul1 ? exl3::geometry(head) : head.row_bytes >= packed_row_bytes(head.format, head.inputs)), "target asset geometry");
    auto& d = *impl_; d.s = w.shape; d.embedding = embedding;
    auto& m = d.model;
    m.config = config_of(w.shape, embedding.outputs);
    m.head = head; m.head_outputs = head.outputs; m.logit_scale = w.logit_scale; m.logit_cap = w.logit_cap;
    m.table_positions = table.positions;
    m.fc = d.upload(w.fc); m.context_norm = d.upload(w.context_norm); m.final_norm = d.upload(w.final_norm);
    for (const auto& l : w.layer)
        m.layers.push_back({d.upload(l.q), d.upload(l.k), d.upload(l.v), d.upload(l.o), d.upload(l.gate), d.upload(l.up),
            d.upload(l.down), d.upload(l.input_norm), d.upload(l.ffn_norm), d.upload(l.q_norm), d.upload(l.k_norm)});
    // Lossless layout adapter v1: B sliding stride=128 interleaved pairs; only
    // head_dim/2 pairs execute. Padding is immutable (1,0), never runtime trig.
    std::vector<float> packed(std::size_t(table.positions) * 256, 0.0F);
    for (unsigned p = 0; p < table.positions; ++p)
        for (unsigned i = 0; i < 128; ++i) {
            packed[std::size_t(p) * 256 + 2 * i] = i < table.head_dim / 2 ? table.cosine[std::size_t(p) * (table.head_dim / 2) + i] : 1.0F;
            if (i < table.head_dim / 2) packed[std::size_t(p) * 256 + 2 * i + 1] = table.sine[std::size_t(p) * (table.head_dim / 2) + i];
        }
    d.rope.resize(packed.size() * 4); d.rope.upload(packed.data(), d.rope.size());
}
DraftModel::~DraftModel() = default;
const Shape& DraftModel::shape() const { return impl_->s; }
std::size_t DraftModel::resident_bytes() const {
    std::size_t bytes = impl_->rope.size();
    for (const auto& w : impl_->weights) bytes += w.size();
    return bytes;
}
DeviceDrafter::DeviceDrafter(const Weights& w, RopeView table, LinearView embedding, LinearView head, bool shared)
    : DeviceDrafter(std::make_shared<DraftModel>(w, table, embedding, head), shared) {}
DeviceDrafter::DeviceDrafter(std::shared_ptr<const DraftModel> model, bool shared)
    : impl_(std::make_unique<Impl>()) {
    require(bool(model), "missing immutable draft model");
    auto& d = *impl_; d.model = std::move(model);
    const auto& m = *d.model->impl_;
    d.s = m.s; d.embedding_rows = m.embedding.outputs;
    const auto* off = ::strix::levers::raw("STRIX_G4_SHARED_WEIGHTS");
    Ops ops;
    ops.embedding = m.embedding; ops.rope = m.rope.as<float>();
    ops.shared = shared && (!off || std::string_view(off) != "0");
    ops.format_scratch.resize(block * std::size_t(d.s.hidden) * sizeof(std::uint16_t));
    ops.candidates.resize(max_drafts * ((m.model.head_outputs + 255ULL) / 256) * sizeof(gpu::Candidate));
    ops.winner_rows.resize(max_drafts * sizeof(gpu::Candidate));
    d.resident = std::make_unique<Resident>(m.model, std::move(ops));
}
DeviceDrafter::~DeviceDrafter() = default;
const Shape& DeviceDrafter::shape() const { return impl_->s; }
std::uint64_t DeviceDrafter::frontier() const { return impl_->resident->frontier(); }
const DeviceTimings& DeviceDrafter::timings() const {
    const auto& t = static_cast<const Resident&>(*impl_->resident).timings();
    impl_->times = {t.block_ms, t.head_ms, t.append_ms, t.verify_ms, t.commit_ms};
    return impl_->times;
}
const DraftModel& DeviceDrafter::model() const { return *impl_->model; }
bool DeviceDrafter::reusable() const noexcept { return impl_->resident->reusable(); }
void DeviceDrafter::reset() { impl_->resident->reset(); }
void DeviceDrafter::stage_append(std::span<const float> taps, std::span<const std::uint64_t> positions) {
    impl_->resident->stage_append(taps, positions);
}
void DeviceDrafter::stage_device(const spec::PromptGroup& group) { impl_->resident->stage_device(group); }
void DeviceDrafter::publish_append() { impl_->resident->publish_append(); }
void DeviceDrafter::discard_append() noexcept { impl_->resident->discard_append(); }
void DeviceDrafter::append(std::span<const float> taps, std::span<const std::uint64_t> positions) {
    impl_->resident->append(taps, positions);
}
std::vector<float> DeviceDrafter::forward(std::span<const float> embedded, std::uint64_t position) {
    return impl_->resident->forward(embedded, position);
}
std::array<std::uint32_t, max_drafts> DeviceDrafter::select(std::span<const float> normalized) {
    return impl_->resident->select(normalized);
}
std::vector<float> DeviceDrafter::selected_logits() const { return impl_->resident->selected_logits(); }
std::array<std::uint32_t, max_drafts> DeviceDrafter::draft(std::uint32_t anchor, std::uint64_t position) {
    require(anchor < impl_->embedding_rows, "anchor token");
    return impl_->resident->draft(anchor, position);
}
std::vector<float> DeviceDrafter::context_key(std::uint32_t layer, std::uint64_t position) const {
    return impl_->resident->context_key(layer, position);
}
std::vector<float> DeviceDrafter::context_value(std::uint32_t layer, std::uint64_t position) const {
    return impl_->resident->context_value(layer, position);
}
} // namespace strix::gemma4::dflash
