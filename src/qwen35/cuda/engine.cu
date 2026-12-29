// Qwen3.8-27B dense family (`qwen35`) CUDA engine over the shared cuda_core. See include/strix/qwen35/cuda_engine.hpp.
// Home: specific (model layer composition); all arithmetic is in src/cuda_core (shared).
#include "engine_impl.cuh"

#include "strix/gguf_reader.hpp"
#include "strix/gguf_writer.hpp"
#include "strix/serve/startup_phases.hpp"
#include "../../cuda/core/synthetic_weight_fill.cuh"

#include <fstream>

namespace strix::qwen35 {
namespace {

using cuda_engine_detail::Fill;
using cuda_engine_detail::FillSpec;
using cuda_engine_detail::PackTensorSpec;

// Tensors that take the NVFP4 path: 2-D BF16 weights (every projection, the MTP eh_proj, optional lm_head), never the
// embedding table (row gather) nor norms / conv / state tensors.
bool fp4_eligible(const EngineOptions& o, const PackTensorSpec& t) {
    if (o.turbo_weights != TurboWeights::onfly || t.type != 30 || t.out <= 1) return false;
    if (t.name == "token_embd.weight") return false;
    if (t.name == "output.weight" && !o.turbo_lm_head) return false;
    if (t.name.size() < 7 || t.name.compare(t.name.size() - 7, 7, ".weight") != 0) return false;
    return cc::nvfp4_shape_ok(static_cast<std::uint32_t>(t.out), static_cast<std::uint32_t>(t.in));
}
void mark_fp4(const EngineOptions& o, std::vector<PackTensorSpec>& v) {
    for (auto& t : v) {
        if (!fp4_eligible(o, t)) continue;
        t.fp4 = true;
        t.src_bytes = t.bytes;
        t.bytes = cc::nvfp4_bytes(static_cast<std::uint32_t>(t.out), static_cast<std::uint32_t>(t.in));
    }
}

// Converted pack: per-tensor global scales of the NVFP4 tensors, in table order, in one F32 tensor.

std::uint64_t bytes_of(int type, std::uint64_t in, std::uint64_t out) {
    if (type == 30) return in * out * 2;
    if (type == 8) return out * (in / 32) * 34;
    return in * out * 4;
}

std::uint64_t fnv(const std::string& s) {
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char ch : s) h = (h ^ ch) * 1099511628211ull;
    return h;
}

void layout(WeightStore& W, const std::vector<PackTensorSpec>& specs, std::uint32_t layers) {
    std::uint64_t total = 0;
    for (const auto& t : specs) {
        W.spec[t.name] = t;
        W.off[t.name] = total;
        core::require_capacity(t.bytes, 255, std::numeric_limits<std::size_t>::max());
        const auto padded = (t.bytes + 255) & ~255ULL;
        core::require_capacity(total, padded, std::numeric_limits<std::size_t>::max());
        total += padded;
        const bool mtp = t.name.rfind("blk." + std::to_string(layers) + ".", 0) == 0;
        if (t.name != "token_embd.weight" && !mtp) W.trunk_bytes += t.bytes;
    }
    W.total = total;
    CK(cudaMalloc(W.owner.put(), total));
    W.base = static_cast<unsigned char*>(W.owner.get());
}

std::vector<PackTensorSpec> specs_from_gguf(const gguf::FileInfo& f, std::uint32_t layers, bool load_mtp) {
    std::vector<PackTensorSpec> v;
    for (const auto& t : f.tensors) {
        const std::string pre = "blk." + std::to_string(layers) + ".";
        if (t.name.rfind(pre, 0) == 0 && !load_mtp) continue;
        if (t.name.rfind("blk.", 0) == 0) {
            const std::uint32_t idx = static_cast<std::uint32_t>(std::stoul(t.name.substr(4)));
            if (idx > layers) continue;
        }
        PackTensorSpec s;
        s.name = t.name;
        s.type = static_cast<int>(t.ggml_type);
        s.in = t.dimensions.at(0);
        s.out = t.dimensions.size() > 1 ? t.dimensions[1] : 1;
        s.bytes = t.byte_size;
        s.file_off = t.absolute_offset;
        v.push_back(s);
    }
    return v;
}

// Tensor list of the qwen35 contract (design section 2) plus the fill rule of each tensor.
std::vector<std::pair<PackTensorSpec, FillSpec>> synth_specs(const Config& c, PackFormat pack, bool with_mtp) {
    std::vector<std::pair<PackTensorSpec, FillSpec>> v;
    const int wt = pack == PackFormat::bf16 ? 30 : 8;
    auto W = [&](const std::string& n, std::uint64_t in, std::uint64_t out, float gain) {
        PackTensorSpec s;
        s.name = n;
        s.type = wt;
        s.in = in;
        s.out = out;
        s.bytes = bytes_of(wt, in, out);
        v.push_back({s, FillSpec{Fill::weight, 0.0f, gain * std::sqrt(3.0f / static_cast<float>(in))}});
    };
    auto F = [&](const std::string& n, std::uint64_t cnt, std::uint64_t cols, float base, float amp) {
        PackTensorSpec s;
        s.name = n;
        s.type = 0;
        s.in = cols;
        s.out = cnt;
        s.bytes = cnt * cols * 4;
        v.push_back({s, FillSpec{Fill::affine, base, amp}});
    };
    const std::uint64_t H = c.hidden;
    auto attn_block = [&](const std::string& p) {
        W(p + "attn_q.weight", H, c.q_gate_width(), 1.0f);
        W(p + "attn_k.weight", H, c.kv_width(), 1.0f);
        W(p + "attn_v.weight", H, c.kv_width(), 1.0f);
        W(p + "attn_output.weight", c.heads * c.head_dim, H, 0.5f);
        F(p + "attn_q_norm.weight", 1, c.head_dim, 1.0f, 0.1f);
        F(p + "attn_k_norm.weight", 1, c.head_dim, 1.0f, 0.1f);
    };
    auto ffn_block = [&](const std::string& p) {
        W(p + "ffn_gate.weight", H, c.intermediate, 1.0f);
        W(p + "ffn_up.weight", H, c.intermediate, 1.0f);
        W(p + "ffn_down.weight", c.intermediate, H, 0.5f);
    };
    W("token_embd.weight", H, c.vocab, 1.0f / std::sqrt(3.0f / static_cast<float>(H)));
    F("output_norm.weight", 1, H, 1.0f, 0.1f);
    W("output.weight", H, c.vocab, 1.0f);
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        F(p + "attn_norm.weight", 1, H, 1.0f, 0.1f);
        F(p + "post_attention_norm.weight", 1, H, 1.0f, 0.1f);
        if (c.kind(l) == LayerKind::gated_delta_net) {
            W(p + "attn_qkv.weight", H, c.gdn_conv_channels(), 1.0f);
            W(p + "attn_gate.weight", H, c.gdn_v_width(), 1.0f);
            W(p + "ssm_beta.weight", H, c.gdn_value_heads, 1.0f);
            W(p + "ssm_alpha.weight", H, c.gdn_value_heads, 1.0f);
            F(p + "ssm_conv1d.weight", c.gdn_conv_channels(), c.gdn_conv_kernel, 0.0f, 0.5f);
            F(p + "ssm_a", 1, c.gdn_value_heads, -1.0f, 0.5f);
            F(p + "ssm_dt.bias", 1, c.gdn_value_heads, 0.0f, 0.5f);
            F(p + "ssm_norm.weight", 1, c.gdn_value_dim, 1.0f, 0.1f);
            W(p + "ssm_out.weight", c.gdn_v_width(), H, 0.5f);
        } else {
            attn_block(p);
        }
        ffn_block(p);
    }
    if (with_mtp && c.mtp_layers > 0) {
        const std::string p = "blk." + std::to_string(c.layers) + ".";
        F(p + "attn_norm.weight", 1, H, 1.0f, 0.1f);
        F(p + "post_attention_norm.weight", 1, H, 1.0f, 0.1f);
        F(p + "nextn.enorm.weight", 1, H, 1.0f, 0.1f);
        F(p + "nextn.hnorm.weight", 1, H, 1.0f, 0.1f);
        W(p + "nextn.eh_proj.weight", 2 * H, H, 1.0f);
        F(p + "nextn.shared_head_norm.weight", 1, H, 1.0f, 0.1f);
        attn_block(p);
        ffn_block(p);
    }
    return v;
}

}  // namespace

LayerW CudaEngine::Impl::resolve(std::uint32_t l, bool attn) {
    LayerW w;
    w.attn = attn;
    const auto prefill_weight = [&](const char* suffix, std::string_view role) {
        const auto name = nm(l, suffix);
        const auto dense = W.dense(name);
        constexpr auto width = weight::PrefillAllocation::Width::four;
        if (!allocation || l >= c.layers ||
            !(allocation->admits(name, width) || allocation->admits_class(l, role, width)) ||
            !cc::dense_big_fast4_supported() || !cc::dense_big_supported(dense) || dense.in % 128U != 0U)
            return dense;
        auto compact = dense;
        if (dense.format == cc::WeightFormat::bf16) {
            // The native projection stays resident for decode and short
            // prompt tails. This shadow is bound only by the wide GEMM.
            auto* data = alloc<std::uint8_t>(cc::nvfp4_bytes(dense.out, dense.in));
            CK(cc::nvfp4_quantize_bf16(dense.data, dense.out, dense.in, data, &compact.gscale, s));
            compact.data = data;
            compact.format = cc::WeightFormat::nvfp4;
            compact.nvfp4_splits = W.split_plan.splits(compact.out, compact.in);
        }
        if (compact.format == cc::WeightFormat::nvfp4)
            allocated_prefill.emplace(dense.data, compact);
        return dense;
    };
    w.attn_norm = W.f32(nm(l, "attn_norm.weight"));
    w.post_norm = W.f32(nm(l, "post_attention_norm.weight"));
    if (!attn) {
        w.qkv = prefill_weight("attn_qkv.weight", "gdn_in");
        w.gate = prefill_weight("attn_gate.weight", "gdn_in");
        w.beta = W.dense(nm(l, "ssm_beta.weight"));
        w.alpha = W.dense(nm(l, "ssm_alpha.weight"));
        w.out = prefill_weight("ssm_out.weight", "gdn_out");
        w.conv = W.f32(nm(l, "ssm_conv1d.weight"));
        w.ssm_a = W.f32(nm(l, "ssm_a"));
        w.dt = W.f32(nm(l, "ssm_dt.bias"));
        w.ssm_norm = W.f32(nm(l, "ssm_norm.weight"));
    } else {
        w.q = prefill_weight("attn_q.weight", "attention_in");
        w.k = prefill_weight("attn_k.weight", "attention_in");
        w.v = prefill_weight("attn_v.weight", "attention_in");
        w.o = prefill_weight("attn_output.weight", "attention_out");
        w.qn = W.f32(nm(l, "attn_q_norm.weight"));
        w.kn = W.f32(nm(l, "attn_k_norm.weight"));
    }
    w.ffn_gate = prefill_weight("ffn_gate.weight", "ffn");
    w.ffn_up = prefill_weight("ffn_up.weight", "ffn");
    w.ffn_down = prefill_weight("ffn_down.weight", "ffn");
    return w;
}

void CudaEngine::Impl::prepare_narrow_rows() {
    std::vector<NarrowWeight> weights;
    const auto add = [&](const cc::DenseWeight& w, Activation activation) {
        const auto job = narrow_weight(w, activation);
        if (job.activation != Activation::native) weights.push_back(job);
    };
    for (const LayerW& w : L) {
        if (w.attn) add(w.o, attn_output_activation);
        else add(w.out, recur_output_activation);
        add(w.ffn_down, ffn_down_activation);
    }
    if (weights.empty()) throw std::invalid_argument("--dense-activation on requires supported NVFP4 projections");
    cc::NarrowRows* plan = nullptr;
    const auto status = cc::narrow_rows_create(weights, cc::kMaxShortRows, s, &plan);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("--dense-activation on: cannot prepare resident operands: ") +
                                 cudaGetErrorString(status));
    narrow_rows.reset(plan);
}

void CudaEngine::Impl::init() {
    cc::set_programmatic_launch(opt.pdl);
    W.split_plan.profile = opt.nvfp4_split;
    CK(cc::nvfp4_device_key(&W.split_plan.device));
    gd = {c.gdn_key_heads, c.gdn_key_dim, c.gdn_value_heads, c.gdn_value_dim, c.gdn_conv_kernel};
    ad.heads = c.heads;
    ad.kv_heads = c.kv_heads;
    ad.head_dim = c.head_dim;
    ad.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(c.head_dim)));
    ad.max_positions = opt.max_positions;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    {   // NVFP4 split-K workspace: grow-only, must exist before graph capture. Bound = rows 32, all jobs of the largest layer.
        std::size_t need = 0, layer_sum = 0;
        for (const auto& [name, t] : W.spec) {
            if (!t.fp4) continue;
            const std::size_t ks = W.split_plan.splits(static_cast<std::uint32_t>(t.out), static_cast<std::uint32_t>(t.in));
            const std::size_t b = 2 * ks * cc::kNvfp4MaxRows * t.out * 4;
            layer_sum += b;
            need = std::max(need, b);
        }
        if (layer_sum) CK(cc::nvfp4_reserve_workspace(std::min<std::size_t>(layer_sum, std::max<std::size_t>(need * 4, 64u << 20)), s));
    }
    for (std::uint32_t l = 0; l < c.layers; ++l) L.push_back(resolve(l, c.kind(l) == LayerKind::full_attention));
    if (allocation)
        std::fprintf(stderr, "qwen35-cuda: prefill allocation %llu, %zu NVFP4 projections\n",
                     static_cast<unsigned long long>(allocation->identity()), allocated_prefill.size());
    head = W.has("output.weight") ? W.dense("output.weight") : W.dense("token_embd.weight");
    embd = W.dense("token_embd.weight");
    out_norm = W.f32("output_norm.weight");
    mtp_ok = opt.load_mtp && c.mtp_layers > 0 && W.has(nm(c.layers, "nextn.eh_proj.weight"));
    if (mtp_ok) {
        M = resolve(c.layers, true);
        m_enorm = W.f32(nm(c.layers, "nextn.enorm.weight"));
        m_hnorm = W.f32(nm(c.layers, "nextn.hnorm.weight"));
        m_shnorm = W.f32(nm(c.layers, "nextn.shared_head_norm.weight"));
        m_eh = W.dense(nm(c.layers, "nextn.eh_proj.weight"));
    }
    const std::uint32_t H = c.hidden;
    capture = allocate_capture(opt.capture_layer_index, c.layers, RM, opt.max_positions,
                               [&](std::uint32_t rows) { return alloc<float>(core::checked_product({rows, H})); });
    x = alloc<float>(RM * H);
    xn = alloc<float>(RM * H);
    z = alloc<float>(RM * gd.v_width());
    gout = alloc<float>(RM * gd.v_width());
    qg = alloc<float>(static_cast<std::size_t>(RM) * c.q_gate_width());
    q = alloc<float>(static_cast<std::size_t>(RM) * c.heads * c.head_dim);
    k = alloc<float>(RM * c.kv_width());
    v = alloc<float>(RM * c.kv_width());
    ao = alloc<float>(static_cast<std::size_t>(RM) * c.heads * c.head_dim);
    hid = alloc<float>(static_cast<std::size_t>(RM) * c.intermediate);
    logits = alloc<float>(static_cast<std::size_t>(RM) * c.vocab);
    if (int(opt.decode_attn8) + int(opt.decode_nvfp4) + int(opt.decode_int4) > 1)
        throw std::invalid_argument("decode_attn8, decode_nvfp4 and decode_int4 are three KV read forms: pick one");
    const bool q4 = opt.decode_nvfp4 || opt.decode_int4;
    scratch = alloc<float>(std::max({cc::attention_scratch_floats(ad, RM), cc::attention_decode8_scratch_floats(ad, RM),
                                     q4 ? cc::attention_decode_nvfp4_scratch_floats(ad, RM) : std::size_t{0}}));
    if (q4 && cc::kv_shadow_nvfp4_plane_bytes(ad, opt.decode_int4) == 0)
        throw std::invalid_argument("decode_nvfp4 / decode_int4: the 4-bit K/V shadow does not support this attention geometry");
    d_ids = alloc_span<std::uint32_t>(RM);
    d_pos = alloc<std::uint32_t>(1);
    d_tree = alloc_span<std::uint32_t>(si::kTreeWords, true);
    d_step = alloc<StepUpload>(1);
    CK(cudaMallocHost(h_step_uploads.put(), step_uploaded.size() * sizeof(StepUpload)));
    for (auto& event : step_uploaded) CK(cudaEventCreateWithFlags(event.put(), cudaEventDisableTiming));
    d_top = alloc<std::uint32_t>(RM);
    CK(cudaMallocHost(h_top_owner.put(), CudaEngine::kTopStages * RM * sizeof(std::uint32_t)));
    h_top = static_cast<std::uint32_t*>(h_top_owner.get());
    for (auto& event : top_ev) CK(cudaEventCreateWithFlags(event.put(), cudaEventDisableTiming));
    d_parity = alloc<std::uint32_t>(1, true);
    d_argws = alloc<unsigned char>(cc::kArgmaxWorkspaceBytes);
    if (mtp_ok) {
        mx = alloc<float>(RM * H);
        mxn = alloc<float>(RM * H);
        mcat = alloc<float>(2 * RM * H);
        mtmp = alloc<float>(RM * H);
        mlogits = alloc<float>(static_cast<std::size_t>(RM) * c.vocab);
        d_mids = alloc_span<std::uint32_t>(RM);
        d_mpos = alloc<std::uint32_t>(1);
        d_mstep = alloc<StepUpload>(1);
        d_mtop = alloc<std::uint32_t>(RM);
        d_rpos = alloc<std::uint32_t>(RM);
        d_rslot = alloc<std::uint32_t>(RM);
        d_rfeed = alloc<std::uint32_t>(CudaEngine::kMtpRoundFeed, true);
        d_rgather = alloc<float>(RM * H);
        d_mtop2 = alloc<std::uint32_t>(RM);
        d_mgap = alloc<float>(RM);
        d_feed = alloc<std::uint32_t>(3 * CudaEngine::kMtpFeedSlots, true);
        CK(cudaMallocHost(h_feed_owner.put(), CudaEngine::kMtpFeedSlots * sizeof(std::uint32_t)));
        h_feed = static_cast<std::uint32_t*>(h_feed_owner.get());
        CK(cudaEventCreateWithFlags(feed_ev.put(), cudaEventDisableTiming));
        const std::size_t n = static_cast<std::size_t>(c.kv_heads) * opt.max_positions * c.head_dim;
        mkc = alloc<__nv_bfloat16>(n, true);
        mvc = alloc<__nv_bfloat16>(n, true);
    }
    std::vector<float> ct, st;
    cc::rope_table_host(opt.max_positions, c.rotary_dim, c.rope_theta, ct, st);
    cos_t = alloc<float>(ct.size());
    sin_t = alloc<float>(st.size());
    CK(cudaMemcpy(cos_t, ct.data(), ct.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(sin_t, st.data(), st.size() * 4, cudaMemcpyHostToDevice));
    const std::size_t kvn = static_cast<std::size_t>(c.kv_heads) * opt.max_positions * c.head_dim;
    const std::size_t dside = static_cast<std::size_t>(gd.value_heads) * gd.key_dim * gd.value_dim;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        if (L[l].attn) {
            kc.push_back(alloc<__nv_bfloat16>(kvn, true));
            vc.push_back(alloc<__nv_bfloat16>(kvn, true));
            if (kv_layer_n < cc::kMaxKvMoveLayers) {
                kv_layers.k[kv_layer_n] = kc.back();
                kv_layers.v[kv_layer_n] = vc.back();
            }
            ++kv_layer_n;
            conv.push_back(nullptr);
            delta.push_back(nullptr);
            raw.push_back(nullptr);
            qkvc.push_back(nullptr);
            ar.push_back(nullptr);
            br.push_back(nullptr);
        } else {
            kc.push_back(nullptr);
            vc.push_back(nullptr);
            conv.push_back(alloc<float>(static_cast<std::size_t>(gd.conv_channels()) * 3, true));
            delta.push_back(alloc<float>(2 * dside, true));
            raw.push_back(alloc<float>(static_cast<std::size_t>(RM) * gd.conv_channels()));
            qkvc.push_back(alloc<float>(static_cast<std::size_t>(RM) * gd.conv_channels()));
            ar.push_back(alloc<float>(RM * gd.value_heads));
            br.push_back(alloc<float>(RM * gd.value_heads));
            commit_layers.push_back({{L[l].conv, L[l].ssm_a, L[l].dt, L[l].ssm_norm}, {conv[l], delta[l]},
                                     {raw[l], qkvc[l], ar[l], br[l]}});
        }
    }
    if (opt.dense_activation) prepare_narrow_rows();
    CK(cudaDeviceSynchronize());
}

// ================================================================ loading
CudaEngine::CudaEngine() : p_(new Impl) {}
CudaEngine::~CudaEngine() = default;

std::unique_ptr<CudaEngine> CudaEngine::from_gguf(const std::string& path, const EngineOptions& opt) {
    const serve::StartupStage model_load{"model_load"};
    std::unique_ptr<CudaEngine> e(new CudaEngine);
    auto& P = *e->p_;
    CK(cudaGetDevice(&P.device));
    if (opt.prefill_slots < 1 || opt.prefill_slots > 2) throw std::invalid_argument("prefill_slots expects 1..2");
    P.opt = opt;
    P.allocation = ::strix::qwen::prefill_lowbit::from_environment(opt.prefill_allocation);
    P.graphs_on = opt.use_graphs;
    if (!opt.max_positions) throw std::invalid_argument("max_positions must be positive");
    const auto info = gguf::read_file(path);
    P.opt.turbo_weights = resolve_file_weights(opt.turbo_weights, info);
    const bool converted = P.opt.turbo_weights == TurboWeights::converted;
    P.c = validate(info, opt.max_positions);
    validate_backend(P.c, opt.max_positions);
    const auto t0 = std::chrono::steady_clock::now();
    // A converted pack's scale table is indexed in file order, including
    // any MTP weights. Bind the scales before removing unrequested MTP tensors.
    auto specs = specs_from_gguf(info, P.c.layers, opt.load_mtp || converted);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    if (converted) {
        // converted pack: NVFP4 tile tensors (type kNvfp4TilePack) are mapped as they are; their gscales come from the table tensor.
        std::vector<float> gs;
        for (auto it = specs.begin(); it != specs.end(); ++it) {
            if (it->name != gguf::kNvfp4TilePackMarker) continue;
            if (it->type != 0 || it->out != 1 || it->bytes % sizeof(float) != 0)
                throw std::runtime_error("converted pack: invalid global-scale table");
            gs.resize(static_cast<std::size_t>(it->bytes / sizeof(float)));
            in.seekg(static_cast<std::streamoff>(it->file_off));
            in.read(reinterpret_cast<char*>(gs.data()), static_cast<std::streamsize>(gs.size() * 4));
            if (!in) throw std::runtime_error("short read of the pack gscale table");
            specs.erase(it);
            break;
        }
        std::size_t k = 0;
        for (auto& t : specs) {
            if (t.type != static_cast<int>(gguf::kNvfp4TilePack)) continue;
            if (k >= gs.size() || t.bytes != cc::nvfp4_bytes(static_cast<std::uint32_t>(t.out), static_cast<std::uint32_t>(t.in)))
                throw std::runtime_error("converted pack: bad NVFP4 tensor " + t.name);
            t.fp4 = true;
            t.gscale = gs[k++];
        }
        if (k != gs.size() || k == 0) throw std::runtime_error("converted pack: gscale table does not match its NVFP4 tensors");
        P.opt.turbo_lm_head = false;
        for (const auto& t : specs) if (t.name == "output.weight") P.opt.turbo_lm_head = t.fp4;  // identity follows the pack
        if (!opt.load_mtp) {
            const auto prefix = "blk." + std::to_string(P.c.layers) + ".";
            std::erase_if(specs, [&](const auto& t) { return t.name.starts_with(prefix); });
        }
    } else {
        mark_fp4(P.opt, specs);
    }
    if (std::any_of(specs.begin(), specs.end(), [](const auto& t) { return t.fp4; }) && !cc::nvfp4_supported())
        throw std::invalid_argument("qwen35: NVFP4 weights require a matching native CUDA image for the current device");
    layout(P.W, specs, P.c.layers);
    std::uint64_t tmp_bytes = 0;
    for (const auto& t : specs) if (t.fp4) tmp_bytes = std::max(tmp_bytes, t.src_bytes);
    cc::UniqueHandle<void*, cudaFree> tmp_owner;
    unsigned char* tmp = nullptr;  // BF16 staging for the on-the-fly conversion (largest eligible tensor)
    if (tmp_bytes) CK(cudaMalloc(tmp_owner.put(), tmp_bytes));
    tmp = static_cast<unsigned char*>(tmp_owner.get());
    constexpr std::size_t kChunk = 128u << 20;
    cc::UniqueHandle<void*, cudaFreeHost> pin_owner;
    CK(cudaMallocHost(pin_owner.put(), kChunk));
    auto* pin = static_cast<unsigned char*>(pin_owner.get());
    for (auto& [name, t] : P.W.spec) {
        in.seekg(static_cast<std::streamoff>(t.file_off));
        std::uint64_t done = 0;
        const bool convert = t.fp4 && t.src_bytes != 0;  // false for a converted pack: bytes go straight to their slot
        const std::uint64_t total = convert ? t.src_bytes : t.bytes;
        unsigned char* dst = convert ? tmp : P.W.base + P.W.off[name];
        while (done < total) {
            const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(kChunk, total - done));
            in.read(reinterpret_cast<char*>(pin), static_cast<std::streamsize>(n));
            if (!in) throw std::runtime_error("short read for " + name);
            CK(cudaMemcpy(dst + done, pin, n, cudaMemcpyHostToDevice));
            done += n;
        }
        if (convert) {
            CK(cc::nvfp4_quantize_bf16(tmp, static_cast<std::uint32_t>(t.out), static_cast<std::uint32_t>(t.in),
                                       P.W.base + P.W.off[name], &t.gscale, nullptr));
            CK(cudaDeviceSynchronize());
        }
    }
    pin_owner.reset();
    tmp_owner.reset();
    P.init();
    if (!opt.quiet)
        std::fprintf(stderr, "qwen35 engine: loaded %.2f GB in %.1f s, mtp %s\n", static_cast<double>(P.W.total) / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), P.mtp_ok ? "yes" : "no");
    return e;
}

// Writes the NVFP4 tensors the onfly route builds (same kernel, same bytes) as a converted pack: a GGUF with the source key/value
// section, every non-NVFP4 tensor copied unchanged (norms, embeddings, GDN state tensors, BF16 lm_head when requested), the NVFP4
// weights as type kNvfp4TilePack, and one F32 table of their global scales (table order = tensor order).
std::uint64_t save_converted_pack(const std::string& path, const std::string& out_path, const EngineOptions& opt_in) {
    EngineOptions opt = opt_in;
    opt.turbo_weights = TurboWeights::onfly;
    const auto info = gguf::read_file(path);
    const Config c = validate(info, opt.max_positions);
    validate_backend(c, opt.max_positions);
    auto specs = specs_from_gguf(info, c.layers, opt.load_mtp);
    mark_fp4(opt, specs);
    std::map<std::string, const gguf::TensorInfo*> src;
    for (const auto& t : info.tensors) src[t.name] = &t;
    std::vector<gguf::OutTensor> outs;
    std::uint64_t max_src = 0, max_dst = 0, n4 = 0;
    for (const auto& t : specs) {
        gguf::OutTensor o;
        o.name = t.name;
        o.dimensions = src.at(t.name)->dimensions;
        o.ggml_type = t.fp4 ? gguf::kNvfp4TilePack : static_cast<std::uint32_t>(t.type);
        o.bytes = t.bytes;
        if (t.fp4) { ++n4; max_src = std::max(max_src, t.src_bytes); max_dst = std::max(max_dst, t.bytes); }
        outs.push_back(std::move(o));
    }
    if (n4 == 0) throw std::runtime_error("save_converted_pack: no NVFP4-eligible tensor (the source must be the BF16 gguf)");
    if (!cc::nvfp4_supported())
        throw std::invalid_argument("save_converted_pack: NVFP4 conversion requires a matching native CUDA image");
    outs.push_back({gguf::kNvfp4TilePackMarker, {n4}, 0, n4 * 4, 0});
    gguf::PackWriter w(out_path, path, info, outs);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    constexpr std::size_t kChunk = 128u << 20;
    cc::UniqueHandle<void*, cudaFreeHost> pin_owner;
    CK(cudaMallocHost(pin_owner.put(), kChunk));
    auto* pin = static_cast<unsigned char*>(pin_owner.get());
    cc::UniqueHandle<void*, cudaFree> tmp_owner, dst_owner;
    CK(cudaMalloc(tmp_owner.put(), max_src));
    CK(cudaMalloc(dst_owner.put(), max_dst));
    std::vector<unsigned char> host_dst(static_cast<std::size_t>(max_dst));
    std::vector<float> gscales;
    for (const auto& t : specs) {
        in.seekg(static_cast<std::streamoff>(t.file_off));
        const std::uint64_t total = t.fp4 ? t.src_bytes : t.bytes;
        std::uint64_t done = 0;
        while (done < total) {
            const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(kChunk, total - done));
            in.read(reinterpret_cast<char*>(pin), static_cast<std::streamsize>(n));
            if (!in) throw std::runtime_error("short read for " + t.name);
            if (t.fp4) CK(cudaMemcpy(static_cast<unsigned char*>(tmp_owner.get()) + done, pin, n, cudaMemcpyHostToDevice));
            else w.append(pin, n);
            done += n;
        }
        if (t.fp4) {
            float gs = 1.0f;
            CK(cc::nvfp4_quantize_bf16(tmp_owner.get(), static_cast<std::uint32_t>(t.out), static_cast<std::uint32_t>(t.in), dst_owner.get(), &gs, nullptr));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(host_dst.data(), dst_owner.get(), static_cast<std::size_t>(t.bytes), cudaMemcpyDeviceToHost));
            w.append(host_dst.data(), t.bytes);
            gscales.push_back(gs);
        }
        w.finish_tensor();
    }
    w.append(gscales.data(), gscales.size() * 4);
    w.finish_tensor();
    return w.close();
}

std::unique_ptr<CudaEngine> CudaEngine::synthetic(const Config& cfg, PackFormat pack, const EngineOptions& opt, std::uint64_t seed) {
    std::unique_ptr<CudaEngine> e(new CudaEngine);
    auto& P = *e->p_;
    CK(cudaGetDevice(&P.device));
    if (opt.prefill_slots < 1 || opt.prefill_slots > 2) throw std::invalid_argument("prefill_slots expects 1..2");
    P.opt = opt;
    P.allocation = ::strix::qwen::prefill_lowbit::from_environment(opt.prefill_allocation);
    P.graphs_on = opt.use_graphs;
    P.c = cfg;
    validate_backend(P.c, opt.max_positions);
    const auto t0 = std::chrono::steady_clock::now();
    if (opt.turbo_weights == TurboWeights::onfly) pack = PackFormat::bf16;  // onfly source is BF16
    const auto sp = synth_specs(cfg, pack, opt.load_mtp);
    std::vector<PackTensorSpec> specs;
    for (const auto& [t, f] : sp) specs.push_back(t);
    mark_fp4(opt, specs);
    layout(P.W, specs, cfg.layers);
    std::uint64_t tmp_bytes = 0;
    for (const auto& t : specs) if (t.fp4) tmp_bytes = std::max(tmp_bytes, t.src_bytes);
    cc::UniqueHandle<void*, cudaFree> tmp_owner;
    unsigned char* tmp = nullptr;
    if (tmp_bytes) CK(cudaMalloc(tmp_owner.put(), tmp_bytes));
    tmp = static_cast<unsigned char*>(tmp_owner.get());
    for (const auto& [t0_, f] : sp) {
        auto& t = P.W.spec[t0_.name];
        unsigned char* dst = t.fp4 ? tmp : P.W.base + P.W.off[t.name];
        const std::uint64_t sd = seed ^ fnv(t.name);
        const std::uint64_t n = t.in * t.out;
        if (t.type == 0) {
            ::strix::cuda::core::synthetic_weights::fill_f32_kernel<<<static_cast<unsigned>(std::min<std::uint64_t>((n + 255) / 256, 4096)), 256>>>(reinterpret_cast<float*>(dst), n, sd, f.base, f.amp);
        } else if (t.type == 30) {
            ::strix::cuda::core::synthetic_weights::fill_bf16_kernel<<<4096, 256>>>(reinterpret_cast<std::uint16_t*>(dst), n, sd, f.base, f.amp);
        } else {
            ::strix::cuda::core::synthetic_weights::fill_q8_kernel<<<4096, 256>>>(dst, n / 32, sd, f.amp);
        }
        CK(cudaGetLastError());
        if (t.fp4) {
            CK(cc::nvfp4_quantize_bf16(tmp, static_cast<std::uint32_t>(t.out), static_cast<std::uint32_t>(t.in),
                                       P.W.base + P.W.off[t.name], &t.gscale, nullptr));
            CK(cudaDeviceSynchronize());
        }
    }
    CK(cudaDeviceSynchronize());
    tmp_owner.reset();
    P.init();
    if (!opt.quiet)
        std::fprintf(stderr, "qwen35 engine: synthetic %s %.2f GB generated in %.1f s, mtp %s\n", pack == PackFormat::bf16 ? "bf16" : "q8_0",
                     static_cast<double>(P.W.total) / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), P.mtp_ok ? "yes" : "no");
    return e;
}

void print_split_policy(const EngineOptions& o, std::FILE* f) {
    split_k::Device d{};
    const bool known = cc::nvfp4_device_key(&d) == cudaSuccess;
    if (!known) d = {};
    char key[64] = "";
    if (known) std::snprintf(key, sizeof key, "%u SMs cc %u.%u", d.units, d.arch / 10, d.arch % 10);
    std::string line = "  split-k: " + split_k::effective_text(o.nvfp4_split, d, key);
    if (o.nvfp4_split == split_k::Profile::fast)
        line += split_k::fast_applies(d) ? "; identity -skf1; --split-k exact = off"
                                         : "; identity -skf1 names the request: ids and caches must not cross devices";
    std::fprintf(f, "%s\n", line.c_str());
}

void print_effective_config(const EngineOptions& o, const char* arith, std::FILE* f) {
    static const char* names[] = {"fp32", "mma3", "mma2", "mma1"};
    arith = names[static_cast<unsigned>(o.dense_arithmetic)];
    const std::string id = engine_identity(o);
    std::fprintf(f, "effective-config:\n  identity: %s\n  prefix-cache-key: %s (never shared across identities)\n", id.c_str(), id.c_str());
    std::fprintf(f, "  dense-arith: %s\n  turbo-weights: %s\n  turbo-bits: %u\n  turbo-lm-head: %s\n  turbo-multi-launch: %s (bitwise neutral)\n",
                 arith ? arith : "mma3", o.turbo_weights == TurboWeights::off ? "off (exact pack)" : o.turbo_weights == TurboWeights::native ? "native" : o.turbo_weights == TurboWeights::converted ? "converted (NVFP4 pack)" : "onfly",
                 o.turbo_bits, o.turbo_weights >= TurboWeights::onfly ? (o.turbo_lm_head ? "nvfp4" : "bf16") : "n/a", o.multi_gemv ? "on" : "off");
    std::fprintf(f, "  prefill-arith: %s\n  prefill-big: %s\n  prefill-chunk: %u\n  prefill-slots: %u\n  prefill-admission: pending model/device; execution reports route/reason\n",
                 prefill_arith_name(o.prefill_arith), o.prefill_big ? "on" : "off", o.prefill_chunk, o.prefill_slots);
    std::fprintf(f, "  prefill-gdn: %s\n",
                 o.prefill_arith == PrefillArith::exact ? "serial (exact prefill keeps the decode windows)"
                 : o.prefill_gdn == PrefillGdn::chunk16 ? "chunk16 (FAST gdn-chunk16-f32-v1, identity -gdnc16)"
                 : o.prefill_gdn == PrefillGdn::chunk16tc
                     ? "chunk16tc (FAST gdn-chunk16-tf32-v2: chunk scan on TF32 tensor cores, every product in split TF32 (FP32-class), FP32 state in registers, identity -gdnc16t2)"
                     : "serial (decode recurrence, bitwise)");
    std::fprintf(f, "  prefill-hid: %s\n",
                 o.prefill_arith != PrefillArith::fast4 ? "n/a (FAST4 only)"
                 : o.prefill_hid == PrefillHid::bf16
                     ? "bf16 (FAST nvfp4-tile-h16-v1: glu epilogue stores BF16 H, down operand quantised from it, identity -h16)"
                     : "f32");
    std::fprintf(f, "  prefill-norm-fold: %s\n",
                 o.prefill_arith != PrefillArith::fast4 ? "n/a (FAST4 only)"
                 : o.prefill_norm_fold ? "on (hidden RMSNorm + chunked-GDN gated RMSNorm folded into the FAST4 quantiser, bitwise)"
                                       : "off (rmsnorm + quantise)");
    std::fprintf(f, "  prefill-tile-feed: %s\n",
                 o.prefill_arith != PrefillArith::fast4 ? "n/a (FAST4 only)"
                 : o.prefill_tile_feed == cuda::core::nvfp4::tile::Feed::bulk
                     ? "bulk (producer warpgroup, 1-D bulk copies + mbarrier ring, bitwise with lsu)"
                     : "lsu (per-thread cp.async + CTA barrier per stage, default)");
    std::fprintf(f, "  prefill-inflight: %u%s (bounded submission, scheduling only, bitwise)\n  prefill-ramp: %u%s\n", o.prefill_inflight,
                 o.prefill_inflight ? " chunks" : " = unbounded", o.prefill_ramp, o.prefill_ramp ? " rows first chunk, doubling to prefill-chunk" : " (off)");
    if (o.turbo_weights >= TurboWeights::onfly)
        std::fprintf(f, "  format: NVFP4 e2m1 + e4m3/16 + FP32 global; RTN; GEMV f16 mma, FP32 accumulate, activations RN f16, rows 1..32 bitwise row-invariant\n");
    if (o.turbo_weights != TurboWeights::off) print_split_policy(o, f);
    std::fprintf(f, "  prefill-flash-tail: %s (scheduling only, bitwise equal; split = partial last wave as fewer-warp jobs)\n",
                 o.flash_tail == cuda_core::FlashTail::split ? "split" : "off");
    if (o.prefill_wave_min_tokens == 0) std::fprintf(f, "  prefill-wave-steps: off (steps of prefill_chunk; --prefill-wave-min N turns it on)\n");
    else std::fprintf(f, "  prefill-wave-steps: prompts >= %u tokens step by wave-aligned rows <= prefill_chunk (scheduling only, bitwise)\n",
                      o.prefill_wave_min_tokens);
    std::fprintf(f, "  prefill-flash-pipe: %s (scheduling only, bitwise equal across pipes)\n  prefill-attn8: %s\n",
                 o.flash_pipe == cuda_core::FlashPipe::swz3 ? "swz3" : "pad2",
                 o.prefill_arith == PrefillArith::exact ? "n/a (exact prefill keeps attention_decode)"
                 : o.prefill_attn8 ? "on (e4m3 shadow KV + e4m3 flash, bit-changing, identity -a8)" : "off");
    if (o.qual_null_order) std::fprintf(f, "  gate null: output RMSNorm warp order 0,1,2,3,4,5,7,6 (v1)\n");
    if (o.dense_activation) {
        namespace narrow = model_data::qwen3_8_27b::profile::dense_activation;
        std::fprintf(f, "  dense activation: attention output %s, recurrent output %s, FFN down %s (NVFP4 trunk windows)\n",
                     narrow::attention_output.data(), narrow::recurrent_output.data(), narrow::ffn_down.data());
    }
    std::fprintf(f, "  decode-kv: %s\n",
                 o.decode_int4  ? "int4 (TURBO class ki4: split-K decode / verify over the Int4G16 K/V shadow of the BF16 cache, values of "
                                  "kv-shadow-i4g16-v1, first/last 256 keys from BF16, identity -ki4; slot batches and the MTP block keep BF16 attention)"
                 : o.decode_nvfp4 ? (o.nvfp4_rne ? "nvfp4-rne (FAST class kq4-rne: split-K decode / verify over the NVFP4 K/V shadow of the BF16 cache, values of "
                                  "kv-nvfp4-g16-row-e4m3-rne-v1, first/last 256 keys from BF16, identity -kq4-rne; slot batches and the MTP block keep BF16 attention)"
                                : "nvfp4 (FAST class kq4: split-K decode / verify over the NVFP4 K/V shadow of the BF16 cache, values of "
                                  "kv-nvfp4-g16-row-pow2-v1, first/last 256 keys from BF16, identity -kq4; slot batches and the MTP block keep BF16 attention)")
                                : "bf16 cache (no 4-bit shadow)");
    std::fprintf(f, "  decode-attn8: %s\n",
                 o.decode_attn8 ? "on (FAST class d8: decode/verify attention on e4m3 tensor cores over the e4m3 shadow, identity -d8; "
                                  "verify rows == serial rows inside the class; slot batches and the MTP block keep BF16 attention)"
                                : "off (BF16 attention_decode)");
    const char* oc = o.prefill_operand_cache == cuda_core::operand_cache::Mode::off ? "per-call weight expansion"
                     : o.prefill_operand_cache == cuda_core::operand_cache::Mode::on
                         ? "every expanded class (FAST8 e4m3, exact f16 / q8) resident, expanded once"
                         : o.prefill_arith == PrefillArith::fast8 ? "FAST8 e4m3 operands resident, expanded once"
                         : o.prefill_arith == PrefillArith::fast4 ? "FAST4 e2m1 tile operands resident, repacked once (byte permutation)"
                                                                  : "inactive (auto admits FAST8 e4m3 / FAST4 e2m1 tiles only; exact classes need on)";
    std::fprintf(f, "  prefill-operand-cache: %s: %s; budget free VRAM - max(4 GiB, 10 %% total)%s; bitwise neutral (same operand bytes, same kernel)\n",
                 cuda_core::operand_cache::mode_name(o.prefill_operand_cache), oc,
                 o.prefill_operand_cache_cap_mib ? ", capped by --prefill-operand-cache-cap-mib" : "");
}

}  // namespace strix::qwen35
