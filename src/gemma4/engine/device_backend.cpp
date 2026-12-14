#include "strix/env_flags.hpp"
#include "strix/serve/prefill_group.hpp"
#include "runtime.hpp"
#include "pair.hpp"
#include "gemma4/kernels/device.hpp"
#include "gemma4/dflash/device.hpp"
#include "gemma4/prefill/device.hpp"
#include "gemma4/exl3/device.hpp"
#include "gemma4/kernels/a8.hpp"
#include "gemma4/kernels/attention_fast_decode.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <mutex>

namespace strix::gemma4::engine {
namespace {
bool enabled(const char* name) {
    const auto* value = strix::envcfg::lookup_unrecorded(name);
    return !value || std::string(value) != "0";
}
class DeviceState final : public StreamState {
public:
    DeviceState(const ModelConfig& config, std::uint32_t admitted, bool accounted,
                std::shared_ptr<const DecodeAttentionBands> bands = {})
        : owned_(std::make_unique<gpu::DeviceStream>(config,admitted)), state_(*owned_), accounted_(accounted),
          admitted_(admitted), bands_(std::move(bands)) {}
    DeviceState(std::unique_ptr<gpu::DeviceStream> stream, bool accounted, std::uint32_t admitted,
                std::shared_ptr<const DecodeAttentionBands> bands = {})
        : owned_(std::move(stream)), state_(*owned_), accounted_(accounted), admitted_(admitted), bands_(std::move(bands)) {}
    std::unique_ptr<StreamState> fork(std::uint32_t admitted) const override {
        auto copy = state_.fork(admitted);
        if (!copy) return nullptr;
        return std::make_unique<DeviceState>(std::move(copy),accounted_,admitted,bands_);
    }
    void bind_request(std::uint32_t prompt_tokens, std::uint32_t lanes) override {
        if (bands_ && *bands_) state_.bind_decode_attention((*bands_)(prompt_tokens,admitted_,lanes));
    }
    std::string decode_attention() const override {
        if (!bands_ || !*bands_) return gpu::fast_decode_attention_name(gpu::fast_decode_attention_format());
        if (state_.decode_attention() < 0) return {};
        const auto form = state_.decode_attention();
        return gpu::fast_decode_attention_name(form == 2 ? gpu::MirrorFormat::kv8 : form == 1 ? gpu::MirrorFormat::f16
                                                                                              : gpu::MirrorFormat::none);
    }
    std::unique_ptr<KvTxn> begin() override { return state_.begin(); }
    std::uint64_t frontier() const override { return state_.frontier(); }
    std::string digest() const override { return state_.digest(); }
    std::optional<std::uint64_t> retained_bytes() const override {
        const auto p=native_payload();return p?std::optional<std::uint64_t>(p->total()):std::nullopt;
    }
    // The physical payload whether or not native accounting is active: the cohort route's prefix retention.
    std::optional<std::uint64_t> payload_bytes() const override {
        auto p=state_.memory_payload();if(!p)return std::nullopt;
        memory::add(p->host,sizeof(DeviceState));return p->total();
    }
    std::optional<memory::Payload> native_payload() const override {
        // Legacy default callers retain their historical estimate-only receipt
        // bytes. Complete accounting is used only by explicit native activation.
        if(!accounted_)return {};
        auto p=state_.memory_payload();if(!p)return {};
        memory::add(p->host,sizeof(DeviceState));return p;
    }
    bool kv_view(std::uint32_t layer, const KvTxn* transaction, KvView& out) const override {
        // "No KV on this layer"/poisoned = unavailable; a foreign transaction (std::invalid_argument) propagates.
        try { out = state_.kv_view(layer,transaction); return true; } catch (const std::runtime_error&) { return false; }
    }
private:
    std::unique_ptr<gpu::DeviceStream> owned_;
    gpu::DeviceStream& state_;
    bool accounted_ = false;
    std::uint32_t admitted_ = 0;
    std::shared_ptr<const DecodeAttentionBands> bands_;
};
class DeviceBackend final : public Backend {
public:
    DeviceBackend(const ModelManifest& model, RopeTables tables, bool inspect, NativeInputContinuation continuation,
                  DecodeAttentionBands bands, prefill::LowBit low_bit, bool packed_ple,
                  std::shared_ptr<const weight::rot_lut::family::Binding> rot_lut)
        : bands_(bands ? std::make_shared<const DecodeAttentionBands>(std::move(bands)) : nullptr),
          config_(model.config), host_embedding_(bind_host_weights(model).embedding), host_head_(bind_host_weights(model).head), metadata_(strix::serve::Json::object()) {
        metadata_.set("backend","gfx1151-device"); metadata_.set("identity",model.identity);
        metadata_.set("model_hash",model.model_hash); metadata_.set("rope_hash",tables.hash);
        metadata_.set("cache_dtype",model.cache_dtype);
        auto switches = strix::serve::Json::object();
        for (const auto* name : {"STRIX_G4_SHARED_WEIGHTS","STRIX_G4_FUSION","STRIX_G4_GRAPHS",
                "STRIX_G4_NORM_GROUP","STRIX_G4_CHUNK_DECODE","STRIX_G4_NORM_SEARCH",
                "STRIX_G4_KV_POOL","STRIX_G4_OUTPUT_TILE","STRIX_G4_KV_PUBLISH",
                "STRIX_G4_LINEAR_FINITE","STRIX_G4_NORM_PREFETCH","STRIX_G4_NORM_FINITE",
                "STRIX_G4_EXL3_OUTPUT_TILE","STRIX_G4_EXL3_COLUMN_CACHE",
                "STRIX_G4_PREFILL_EXACT_MANYROW","STRIX_G4_ATTN_KV_SHARED","STRIX_G4_EXL3_FFN_FUSE",
                "STRIX_G4_EXL3_COOP_SADDR","STRIX_G4_EXL3_INPUT_PRELOAD","STRIX_G4_EXL3_HASH16"}) switches.set(name,enabled(name));
        const auto* tiling = strix::envcfg::lookup_unrecorded("STRIX_G4_OUTPUT_TILE");
        switches.set("STRIX_G4_OUTPUT_TILE",enabled("STRIX_G4_CHUNK_DECODE") && tiling && std::string(tiling) == "1");
        switches.set("STRIX_G4_HOST_PARALLEL","not used by device target or device drafter");
        const auto* depth = strix::envcfg::lookup_unrecorded("STRIX_G4_EXL3_COOP_DEPTH");
        switches.set("STRIX_G4_EXL3_COOP_DEPTH",std::string(depth && *depth ? depth : "auto"));
        switches.set("STRIX_G4_KV_COMPACT_CHECKPOINT",gpu::compact_checkpoint_enabled());
        metadata_.set("off_switches",switches);
        // Prompt prefill: exact or a8 many-row chunks match their decode linears;
        // EXL3 packs keep their identity's core order.
        // STRIX_G4_PREFILL_EXACT_MANYROW=0 keeps the passes.
        const bool rot_lut_on = rot_lut && rot_lut->enabled();
        if (rot_lut_on && (low_bit != prefill::LowBit::off || packed_ple || continuation != NativeInputContinuation::off))
            throw std::invalid_argument("Gemma4 rot-lut requires decode-frame prefill and continuation off");
        if (rot_lut_on) {
            metadata_.set("rot_lut",rot_lut->receipt("gemma4"));
            metadata_.set("rot_lut_qualification","pending-device-and-model-gates");
        }
        const bool many_row = !rot_lut_on && enabled("STRIX_G4_PREFILL_EXACT_MANYROW");
        const bool low_bit_requested = low_bit != prefill::LowBit::off;
        if (low_bit_requested && !many_row)
            throw std::invalid_argument("Gemma4 low-bit prefill requires many-row prefill");
        if (low_bit_requested) {
            metadata_.set("prefill_low_bit",std::string(prefill::low_bit_identity(low_bit)));
            if (inspect) metadata_.set("prefill_low_bit_admission","pending-device");
        }
        // EXL3 packs: STRIX_G4_EXL3_PREFILL=wmma selects the pack's qualified held-out
        // prefill identity g4-exl3-wmma-pf-v1 (FP16 panels decoded once, WMMA
        // GEMMs, canonical attention); bit-changing against the exact route.
        const auto* exl3_route = strix::envcfg::lookup_unrecorded("STRIX_G4_EXL3_PREFILL");
        if (exl3_route && *exl3_route && std::string(exl3_route) != "exact" && std::string(exl3_route) != "wmma")
            throw std::invalid_argument("STRIX_G4_EXL3_PREFILL must be exact or wmma");
        const bool exl3_wmma = many_row && exl3_route && std::string(exl3_route) == "wmma" &&
                               bind_host_weights(model).layer.front().gate.format == WeightFormat::exl3_mul1;
        // Non-EXL3 packs: STRIX_G4_PREFILL_IDENTITY=v1|v2 runs a WMMA prefill identity with canonical
        // attention: g4-wmma-pf-v1 (FP16 operands) or g4-wmma-pf-v2 (the declared hilo policy); "fast"
        // (the fast profile's value) runs v1 on Q4_K_M packs, the pack its qualification covers, and
        // prefill-exact on others; exact (or unset) keeps prefill-exact. A8 requires g4-a8-v1 decode.
        const auto* selected = strix::envcfg::lookup_unrecorded("STRIX_G4_IDENTITY");
        const std::string decode_identity{selected && *selected ? selected : arithmetic_id};
        // A FAST decode attention (STRIX_G4_DECODE_ATTN) changes decode rows: no prefill route equals them then
        // (the a8 route still runs; prefill_matches_decode is false).
        // Per-request bands: some requests run g4-dattn-f2, so the decode attention is not "exact" for the process.
        const std::string decode_attention{bands_ && gpu::fast_decode_attention_format() == gpu::MirrorFormat::none ?
            std::string("per-request") : std::string(gpu::fast_decode_attention_name(gpu::fast_decode_attention_format()))};
        const auto* identity = strix::envcfg::lookup_unrecorded("STRIX_G4_PREFILL_IDENTITY");
        const auto choice = profile::prefill_route_for_decode(profile::prefill_route(identity ? identity : "",model.gguf_file_type,
            bind_host_weights(model).layer.front().gate.format == WeightFormat::exl3_mul1),decode_identity);
        if (!choice.notice.empty()) std::cerr << choice.notice << '\n';
        const auto route = choice.route;
        const bool a8_route = many_row && route == "a8";
        const bool wmma_route = many_row && !exl3_wmma && (route == "v1" || route == "v2");
        const bool v2 = wmma_route && route == "v2";
        if (packed_ple && (!wmma_route || v2 || pair_enabled()))
            throw std::invalid_argument("Gemma4 packed PLE requires single-device v1 WMMA prefill");
        // WMMA prefill routes only: STRIX_G4_PREFILL_ATTN=canonical|wmma|flash picks the prompt attention (the fast
        // profile exports flash: g4-flash-attn-v1, the shared dense flash core). Exact, a8 and EXL3 routes keep canonical attention
        // whatever the switch says, so the default and quality profiles stay byte-identical.
        const auto* attention_switch = strix::envcfg::lookup_unrecorded("STRIX_G4_PREFILL_ATTN");
        const auto attention = wmma_route ? prefill::resolve_attention(attention_switch ? attention_switch : "")
                                          : prefill::AttentionMode::canonical;
        defer_prefill_draft_hidden_ = wmma_route && !v2 && attention == prefill::AttentionMode::flash &&
            !pair_enabled() && prefill::lever_enabled(prefill::lever_last_kv) &&
            strix::env_flag_default_on("STRIX_G4_PREFILL_DEFER_DRAFT_HIDDEN");
        metadata_.set("prefill_defer_draft_hidden",defer_prefill_draft_hidden_);
        if (wmma_route) metadata_.set("prefill_attention",prefill::attention_name(attention));
        metadata_.set("prefill_route",exl3_wmma ? exl3::prefill_identity : v2 ? prefill::v2_identity : wmma_route ? prefill::identity
                                       : a8_route ? "a8-many-row" : many_row ? "many-row" : "rows8");
        metadata_.set("decode_attention",decode_attention);
        metadata_.set("prefill_identity",prefill::split_identity(packed_ple ? profile::packed_ple_identity :
                                          exl3_wmma ? exl3::prefill_identity : v2 ? prefill::v2_identity : wmma_route ? prefill::identity
                                          : a8_route ? "prefill-a8" : "prefill-exact", attention,
                                           attention == prefill::AttentionMode::flash && prefill::absolute_segments_enabled()));
        if (packed_ple && inspect) metadata_.set("prefill_packed_ple_admission","pending-device");
        if (a8_route) std::cerr << "gemma4 prefill route a8-many-row (g4-a8-v1 linears, 512-row chunks)\n";
        // Exact and a8 linears match their decode identity; WMMA routes never do.
        const auto linears = exl3_wmma || wmma_route ? prefill::Linears::wmma : a8_route ? prefill::Linears::a8 : prefill::Linears::exact;
        // Admission uses the resolved numerical route, not an asserted user label.
        // Exclude changed-weight/core-order packs and every nonmatching prompt route.
        const bool exl3_pack = bind_host_weights(model).layer.front().gate.format == WeightFormat::exl3_mul1;
        const bool eligible = continuation == NativeInputContinuation::off ||
            (model.identity == arithmetic_id && decode_identity == arithmetic_id &&
            decode_attention == "exact" && linears == prefill::Linears::exact && !exl3_pack && !low_bit_requested &&
            std::none_of(model.tensors.begin(),model.tensors.end(),[](const auto& tensor) {
                return tensor.view.format == WeightFormat::exl3_mul1;
            }) && model.cache_dtype == "F32");
        if (continuation != NativeInputContinuation::off &&
            (continuation != NativeInputContinuation::exact_g4_v1 || !eligible))
            throw std::invalid_argument("native input continuation requires g4-v1, exact attention/linears, FP32 KV and non-EXL3 weights");
        // Read-only inspection must never initialize HIP or upload weights.
        if (!inspect) {
            gpu::DeviceOptions options; options.identity = selected && *selected ? selected : arithmetic_id;
            options.decode_attention_bands = bool(bands_);
            options.rot_lut = rot_lut;
            target_ = std::make_unique<gpu::DeviceTarget>(bind_host_weights(model),tables,options);
            if (a8_route && !target_->stats().a8)
                throw std::logic_error("a8 prefill requires g4-a8-v1 decode");
            if (many_row) {
                prefill_ = std::make_unique<prefill::DevicePrefill>(*target_, attention, linears, low_bit, packed_ple);
                if (low_bit_requested) metadata_.set("prefill_low_bit_matrices",std::uint64_t(prefill_->stats().low_bit_matrices));
                if (packed_ple) {
                    metadata_.set("prefill_packed_ple_matrices",std::uint64_t(prefill_->stats().packed_ple_matrices));
                    metadata_.set("prefill_prepared_bytes",std::uint64_t(prefill_->stats().prepared_bytes));
                }
                // The decode tail evaluates the prompt's last rows (prefill_rows never asks for a head): a pass's rows
                // stop at the last K/V-owning or tapped layer (LAST_KV, off: STRIX_G4_PREFILL_LAST_KV=0).
                prefill_->keep_last_row(false);
            }
            // v1: no policy (every WMMA linear on FP16 operands), also over a STRIX_G4_PREFILL_LINEAR_POLICY.
            if (wmma_route) prefill_->set_linear_policy(v2 ? prefill::LinearPolicy::parse(prefill::v2_policy) : prefill::LinearPolicy{});
        }
        // Report the identity the device resolved (STRIX_G4_IDENTITY may select g4-a8-v1), not the static model one.
        if (target_) metadata_.set("identity",target_->stats().identity);
        else metadata_.set("identity",decode_identity);
        prefill_matches_decode_ = !rot_lut_on && !low_bit_requested && decode_attention == "exact" &&
                                  ((linears == prefill::Linears::exact && decode_identity != a8::arithmetic_id) ||
                                   (linears == prefill::Linears::a8 && decode_identity == a8::arithmetic_id));
        if (prefill_ && prefill_->stats().linears != linears)
            throw std::logic_error("prefill linears differ from the declared prefill_matches_decode");
        metadata_.set("prefill_matches_decode",prefill_matches_decode_);
        // Batched passes have byte records on three routes only: prefill-exact on non-EXL3 packs, g4-wmma-pf-v1 and
        // g4-wmma-pf-v2. Every other route (a8, EXL3 wmma or exact core order, any later identity) keeps one call per stream.
        prefill_batch_ = prefill_ && !exl3_pack && !exl3_wmma && !low_bit_requested &&
                         (wmma_route ? route == "v1" || route == "v2" : linears == prefill::Linears::exact);
        // Experimental grouping for the canonical a8 and EXL3 exact-core paths. A group keeps each
        // segment on its own attention geometry and every grouped linear on its many-row form.
        const bool groups = strix::serve::prefill_group_auto_requested();
        const bool wide_candidate = (a8_route && !exl3_pack) || (exl3_pack && linears == prefill::Linears::exact);
        wide_prefill_batch_ = prefill_ && wide_candidate && !low_bit_requested && groups;
        if (groups && !inspect && !prefill_batch_supported())
            strix::serve::report_prefill_group_opt_in_refusal(!prefill_ ? "no-many-row-prefill" :
                low_bit_requested ? "row-dependent-lowbit-prefill" : "unqualified-prefill-arithmetic",
                strix::profile::DeclineOrigin::backend);
        // Verify the executor's actual resolved arithmetic before exposing support.
        input_continuation_ = continuation == NativeInputContinuation::exact_g4_v1 && target_ &&
            target_->stats().identity == arithmetic_id && !target_->stats().a8 && prefill_matches_decode_;
        // Preserve default identity/receipt bytes. Only explicit library callers get this record.
        if (continuation != NativeInputContinuation::off) {
            auto policy = strix::serve::Json::object();
            policy.set("requested","exact-g4-v1"); policy.set("effective",input_continuation_);
            policy.set("reason",inspect ? "inspection-only; executor not created" : "exact route; eager rollback copies");
            metadata_.set("native_input_continuation",policy);
        }
        metadata_.set("prefill_batch",prefill_batch_supported());
        if (prefill_ && !prefill_batch_supported()) std::cerr << "gemma4 prefill batching off on this route (one call per stream)\n";
    }
    bool input_continuation_supported() const override { return input_continuation_; }
    std::optional<memory::Payload> native_buffer_payload() const override {
        if(!input_continuation_ || !target_ || prefill_)return {};
        const auto p=target_->cache_work_bound();if(!p)return {};
        auto n=p->active;
        for(const auto* b:{&head_input_,&head_output_,&head_failure_,&head_scratch_})memory::add(n.device,b->size());
        return n;
    }
    std::optional<std::uint64_t> native_turn_work_bound() const override {
        // Input activation is necessary, never sufficient. Do not alter resolved
        // settings to fit this profile: many-row prefill remains explicit OFF.
        if(!input_continuation_ || !target_ || prefill_) return {};
        const auto target=target_->cache_work_bound();
        const auto stream=gpu::DeviceStream::allocation_bound(config_,config_.max_positions);
        // A FAST decode attention gives each stream a shadow of its global rows (0 bytes when it is off).
        // (With per-request bands every stream may hold the kv8 shadow of the largest context.)
        const auto shadow=memory::shadow_stream_bytes(config_,config_.max_positions,
            gpu::fast_decode_attention_format() == gpu::MirrorFormat::none && bands_ ? gpu::MirrorFormat::kv8 :
            gpu::fast_decode_attention_format());
        if(!target || !stream || !shadow) return {};
        try {
            auto n=target->additional.total();
            // Restore installation may allocate the NEW request's full admitted
            // capacity, larger than the stored prefix. Old active slot and a
            // failed-install replacement can coexist. Never size these from F.
            memory::add(n,stream->additional.total(),2);
            memory::add(n,*shadow,2);
            memory::add(n,sizeof(DeviceState),2);
            // Canonical digest stages one complete producer at a time; the
            // full stream device payload safely covers its K/V/tag vectors.
            memory::add(n,stream->additional.device,2);
            // A restored NEW request can be much longer than the cached prefix.
            // Its by-value request, reserved generated IDs and shared consumed/
            // publication history can coexist with the old slot metadata. Four
            // vectors at <=2x full-context capacity are separate from KV bytes.
            memory::add(n,config_.max_positions,8*sizeof(std::uint32_t));
            memory::add(n,sizeof(Request),2);
            return n;
        } catch(const std::overflow_error&) {return {};}
    }
    bool prefill_batch_supported() const override { return prefill_batch_ || wide_prefill_batch_; }
    std::uint32_t prefill_batch_class(std::size_t rows, HiddenDemand hidden) const override {
        if (wide_prefill_batch_) {
            // A lone last-committed read may narrow the draft tail and use the one-row linears.
            // Keep the identical hidden bytes by leaving such a chunk on its own pass.
            return rows > 8U && hidden == HiddenDemand::none ? 1U : 0U;
        }
        return Backend::prefill_batch_class(rows, hidden);
    }
    // STRIX_G4_PREFILL_CHUNK (64..512, a multiple of 64; default 512): prompt rows per prefill chunk. Linears are
    // row-independent and canonical attention reads committed keys exactly as the overlay, so chunk ends do not
    // change bytes (checked by state/logits digests); shorter chunks fill the two-node pipeline sooner.
    // CHUNK1024 (lever, opt-in; STRIX_G4_PREFILL_CHUNK1024=1): WMMA linears take max_chunk_rows (1024) per pass:
    // the many small under-filled GEMM grids (narrow/direct tiles) and the per-pass dispatches halve, while attention
    // runs in chunk_rows pieces aligned to absolute positions with the 512-row calls' arguments (target.hip), so the
    // committed bytes equal the 512-row chunks. Exact / a8 / EXL3 linears keep 512 (the exact route measured slower at
    // 1024); an explicit STRIX_G4_PREFILL_CHUNK and the two-node pair route (pipeline fill) keep their chunk.
    std::size_t prefill_chunk_rows() const override {
        static const std::size_t rows = [] {
            const char* v = strix::envcfg::lookup_unrecorded("STRIX_G4_PREFILL_CHUNK");
            if (!v || !*v) return std::size_t(0);
            char* end = nullptr; const auto n = std::strtoul(v,&end,10);
            if (*end || n < 64 || n > prefill::chunk_rows || n % 64) throw std::invalid_argument("STRIX_G4_PREFILL_CHUNK must be 64..512, a multiple of 64");
            return std::size_t(n);
        }();
        if (!prefill_) return 0;
        if (rows) return rows;
        if (prefill_->stats().linears == prefill::Linears::wmma && !pair_enabled() && prefill::lever_enabled(prefill::lever_chunk_1024))
            return prefill::max_chunk_rows;
        return prefill::chunk_rows;
    }
    // With the exact decode attention: exact many-row prefill matches non-a8 decode; a8 prefill matches g4-a8-v1 decode.
    // EXL3 keeps its own core order; WMMA prefill never matches decode rows.
    bool prefill_matches_decode() const override { return prefill_matches_decode_; }
    bool defer_prefill_draft_hidden() const override { return defer_prefill_draft_hidden_; }
    PrefillRows prefill_rows(KvTxn& transaction, std::span<const std::uint32_t> tokens, HiddenDemand hidden, spec::TapRequest taps) override {
        if (!prefill_) throw std::logic_error("many-row prefill is off");
        auto chunk = prefill_->forward(transaction,tokens,false,false,hidden,taps,true);
        PrefillRows out;
        out.taps = std::move(chunk.taps); out.hidden = std::move(chunk.hidden); out.tap_width = chunk.tap_width;
        out.device_taps = chunk.device_taps;
        out.tap_view = chunk.pinned_taps; out.hidden_view = chunk.pinned_hidden; out.levers = chunk.levers; out.host_ms = chunk.host_ms;
        return out;
    }
    std::vector<PrefillRows> prefill_rows_batch(std::span<const PrefillItem> items, HiddenDemand hidden, spec::TapRequest taps) override {
        if (!prefill_) throw std::logic_error("many-row prefill is off");
        std::vector<prefill::PrefillSegment> segments;
        for (const auto& item : items) segments.push_back({item.transaction,item.tokens});
        auto chunks = prefill_->forward_batch(segments,hidden,taps,true);
        std::vector<PrefillRows> out(chunks.size());
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            auto& chunk = chunks[i]; auto& o = out[i];
            o.taps = std::move(chunk.taps); o.hidden = std::move(chunk.hidden); o.tap_width = chunk.tap_width;
            o.device_taps = chunk.device_taps;
            o.tap_view = chunk.pinned_taps; o.hidden_view = chunk.pinned_hidden; o.levers = chunk.levers; o.host_ms = chunk.host_ms;
        }
        return out;
    }
    bool head_logits(std::span<const float> hidden, std::vector<float>& logits) override {
        if (target_ && target_->stats().identity.find("+rot-lut:") != std::string::npos) {
            target_->head_logits(hidden,logits);
            return true;
        }
        if (!target_ || hidden.size() != config_.hidden) return false;
        const auto head = target_->resident_head();
        // The decode target's head on one row: the same linear and softcap bytes.
        if (head_input_.size() < hidden.size_bytes()) head_input_.resize(hidden.size_bytes());
        if (head_output_.size() < std::size_t(config_.vocab) * sizeof(float)) head_output_.resize(std::size_t(config_.vocab) * sizeof(float));
        if (!head_failure_.size()) head_failure_.resize(sizeof(std::uint32_t));
        head_input_.upload(hidden.data(),hidden.size_bytes());
        head_failure_.zero();
        if (head.format == WeightFormat::exl3_mul1) {
            if (head_scratch_.size() < exl3::device_scratch_bytes) head_scratch_.resize(exl3::device_scratch_bytes);
            exl3::device_linear(head,head_input_.as<float>(),1,head_output_.as<float>(),head_scratch_.data(),
                head_failure_.as<std::uint32_t>());
        } else
            gpu::linear(head,head_input_.as<float>(),1,head_output_.as<float>(),true,nullptr,head_failure_.as<std::uint32_t>());
        gpu::cap_logits(head_output_.as<float>(),config_.vocab);
        gpu::synchronize();
        std::uint32_t failure = 0;
        head_failure_.download(&failure,sizeof(failure));
        if (failure) throw std::runtime_error("nonfinite head logits");
        logits.resize(config_.vocab);
        head_output_.download(logits.data(),logits.size() * sizeof(float));
        return true;
    }
    std::uint64_t prefix_payload_floor(std::uint32_t rows) const override {
        return kv::array_bytes(config_, rows);
    }
    std::unique_ptr<StreamState> create_stream() override { return create_stream(config_.max_positions); }
    std::unique_ptr<StreamState> create_stream(std::uint32_t admitted) override {
        if (!target_) throw std::logic_error("inspection backend cannot execute");
        return std::make_unique<DeviceState>(config_,admitted,input_continuation_,bands_);
    }
    ForwardResult forward_rows(std::span<const RowPlan> rows) override {
        if (!target_) throw std::logic_error("inspection backend cannot execute");
        return target_->forward_rows(rows);
    }
    LinearView resident_embedding(LinearView source) const override {
        if (!target_ || source.data != host_embedding_.data || source.inputs != host_embedding_.inputs ||
            source.outputs != host_embedding_.outputs || source.row_bytes != host_embedding_.row_bytes ||
            source.format != host_embedding_.format) return {};
        return target_->resident_embedding();
    }
    const ModelConfig& config() const override { return config_; }
    LinearView resident_head(LinearView source) const override {
        if (!host_head_.data) return resident_embedding(source);
        if (!target_ || source.data != host_head_.data || source.inputs != host_head_.inputs ||
            source.outputs != host_head_.outputs || source.row_bytes != host_head_.row_bytes || source.format != host_head_.format) return {};
        return target_->resident_head();
    }
    strix::serve::Json identity() const override {
        auto result = strix::serve::Json(metadata_.as_object());
        if (target_) result.set("resident_weight_bytes",std::uint64_t(target_->stats().resident_weight_bytes));
        return result;
    }
private:
    std::shared_ptr<const DecodeAttentionBands> bands_;
    ModelConfig config_;
    LinearView host_embedding_;
    LinearView host_head_;
    strix::serve::Json metadata_;
    std::unique_ptr<gpu::DeviceTarget> target_;
    std::unique_ptr<prefill::DevicePrefill> prefill_;
    bool prefill_matches_decode_ = false, prefill_batch_ = false, wide_prefill_batch_ = false, input_continuation_ = false;
    bool defer_prefill_draft_hidden_ = false;
    gpu::Buffer head_input_, head_output_, head_failure_, head_scratch_;
};
struct DraftAssets {
    const dflash::Weights& weights;
    dflash::RopeView rope;
    gpu::Buffer storage;
    LinearView embedding;
    gpu::Buffer head_storage;
    LinearView head;
    std::shared_ptr<const dflash::DraftModel> model;
    std::vector<std::unique_ptr<dflash::DeviceDrafter>> spare;
    std::mutex mutex;
    bool shared_model = enabled("STRIX_G4_DRAFT_MODEL"), reuse = enabled("STRIX_G4_DRAFT_REUSE");
    bool resident = false, head_resident = false, tied_head = true;
    DraftAssets(const dflash::Weights& w, dflash::RopeView r, LinearView host, Backend* backend, LinearView host_head)
        : weights(w), rope(r), embedding(host), head(host_head.data ? host_head : host),
          tied_head(!host_head.data || host_head.data == host.data) {
        if (backend && enabled("STRIX_G4_DRAFT_HEAD_SHARE")) {
            const auto view = backend->resident_embedding(host);
            if (view.data) { embedding = view; resident = true; }
            const auto h = backend->resident_head(head);
            if (h.data) { head = h; head_resident = true; }
        }
    }
    void load() {
        if (!resident && !storage.size()) {
            storage.resize(std::size_t(embedding.outputs)*embedding.row_bytes);
            try { storage.upload(embedding.data,storage.size()); }
            catch (...) { storage.resize(0); throw; }
            embedding.data = storage.as<std::uint8_t>();
        }
        if (!head_resident) {
            if (tied_head) head = embedding;
            else if (!head_storage.size()) {
                head_storage.resize(weight_storage_bytes(head));
                try { head_storage.upload(head.data, head_storage.size()); }
                catch (...) { head_storage.resize(0); throw; }
                head.data = head_storage.as<std::uint8_t>();
            }
        }
        if (shared_model && !model)
            model = std::make_shared<dflash::DraftModel>(weights,rope,embedding,head);
    }
    std::unique_ptr<dflash::DeviceDrafter> acquire() {
        std::lock_guard lock(mutex);
        load();
        if (reuse && !spare.empty()) {
            auto result = std::move(spare.back()); spare.pop_back();
            result->reset();
            return result;
        }
        if (shared_model) return std::make_unique<dflash::DeviceDrafter>(model);
        return std::make_unique<dflash::DeviceDrafter>(weights,rope,embedding,head);
    }
    void release(std::unique_ptr<dflash::DeviceDrafter> session) noexcept {
        if (!reuse || !session->reusable()) return;
        try {
            std::lock_guard lock(mutex);
            if (spare.size() < 8) spare.push_back(std::move(session));
        } catch (...) {} // A cache allocation failure only drops the spare session.
    }
};
class DeviceDraft final : public DraftSession {
public:
    explicit DeviceDraft(std::shared_ptr<DraftAssets> assets)
        : assets_(std::move(assets)), drafter_(assets_->acquire()) {}
    ~DeviceDraft() override { assets_->release(std::move(drafter_)); }
    std::array<std::uint32_t,7> propose(std::uint32_t anchor, std::uint64_t position) override {
        return drafter_->draft(anchor,position);
    }
    void append(std::span<const float> taps, std::span<const std::uint64_t> positions) override {
        drafter_->append(taps,positions);
    }
    void stage(std::span<const float> taps, std::span<const std::uint64_t> positions) override {
        drafter_->stage_append(taps,positions);
    }
    [[nodiscard]] spec::TapRequest prompt_taps() const override { return spec::TapRequest::resident; }
    void stage_prompt(const spec::PromptGroup& group) override {
        if (group.device) drafter_->stage_device(group);
        else DraftSession::stage_prompt(group);
    }
    void publish() override { drafter_->publish_append(); }
    void discard() noexcept override { drafter_->discard_append(); }
private:
    std::shared_ptr<DraftAssets> assets_;
    std::unique_ptr<dflash::DeviceDrafter> drafter_;
};
}
std::unique_ptr<Backend> make_device_backend(const ModelManifest& model, RopeTables tables, bool inspect, NativeInputContinuation continuation,
    DecodeAttentionBands bands, prefill::LowBit low_bit, bool packed_ple,
    std::shared_ptr<const weight::rot_lut::family::Binding> rot_lut) {
    return std::make_unique<DeviceBackend>(model,tables,inspect,continuation,std::move(bands),low_bit,packed_ple,std::move(rot_lut));
}
DraftFactory device_drafts(const dflash::Weights& weights, dflash::RopeView rope, LinearView embedding,
    Backend* backend, bool prepare, LinearView head) {
    // Runtime prepares the shared model and one spare outside request timing.
    // Inspection/OFF performs no HIP work. All model bytes are validated/uploaded
    // once for this loaded model; subsequent leases clear only context rings.
    auto assets = std::make_shared<DraftAssets>(weights,rope,embedding,backend,head);
    if (prepare && assets->shared_model) {
        auto first = assets->acquire(); assets->release(std::move(first));
    }
    return [assets] { return std::make_unique<DeviceDraft>(assets); };
}
} // namespace strix::gemma4::engine
