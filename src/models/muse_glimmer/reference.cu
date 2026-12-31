#include "strix/env_flags.hpp"
#if defined(__HIPCC__)
#include "strix/hip/legacy_intrinsics.hpp"
#include "core/iu4a4_dense.hpp"
#include "core/iu4a4_projections.hpp"
#include "strix/weight/formats/fractional_wmma.hpp"
#include "strix/dist/mapped_reduction_hip.hpp"
#include "strix/pair/int8_g256_wire.hpp"
#endif
#ifdef STRIX_PACKED_ROWS_SM120
#include "cuda/core/arch/sm120/four_prefill.cuh"
#include "cuda/core/arch/sm120/four_lt.cuh"
#include "cuda/core/arch/sm120/four_lt_fp8.cuh"
#include "cuda/core/arch/sm120/fractional_a8.cuh"
#include "cuda/core/arch/sm120/gqa_rows.cuh"
#include "cuda/core/arch/sm120/gqa_fa_wide.cuh"
#include "strix/exec/cuda_prompt_graph.hpp"
#include <cstdio>
#endif
#include "spec/dflash/packed_step.hpp"
#include "strix/exec/dense_step_device.hpp"
#include "strix/exec/gqa_step_device.hpp"
#if defined(__HIPCC__)
#include "attn_core/split_gate.hpp"
#endif
#include "reference.hpp"
#include "core/pointwise.hpp"
#include "spec/dflash/dflash_rows.hpp"
#include "strix/moe_prompt_pass_plan.hpp"
#include "strix/spec/window_rate.hpp"
#include "strix/spec/lookup/suffix_tail.hpp"
#include <charconv>
#include "strix/spec/verify/predictable_depth.hpp"
#include "strix/spec/verify/device_window_accept.hpp"
#include <deque>
#include <random>
#include "strix/models/muse_glimmer/tp.hpp"
#include "resident.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/weight/formats/fractional_q4.hpp"
#include "strix/weight/formats/packed_four_device.hpp"
#include "strix/session/embed_splice.hpp"

namespace strix::models::muse_glimmer {
namespace {
namespace gpu = device::native;
#if defined(__HIPCC__)
namespace a4 = strix::core::iu4a4_dense;
namespace ip = strix::core::iu4a4_projections;
#endif

__global__ void splice_bf16_rows_kernel(float* dst, unsigned width,
                                        const std::uint16_t* src, unsigned count,
                                        unsigned dst_row0) {
    const unsigned r = blockIdx.y;
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= count || c >= width) return;
    const std::uint32_t bits = static_cast<std::uint32_t>(src[static_cast<std::size_t>(r) * width + c]) << 16U;
    dst[static_cast<std::size_t>(dst_row0 + r) * width + c] = __uint_as_float(bits);
}
namespace fp = weight::scalar_float;
namespace df = spec::dflash;
using Vec = std::vector<float>;
using Tokens = std::vector<std::uint32_t>;
constexpr unsigned hidden = 6656, vocab = 202048, max_block = kMaxDraftBlock;
#if defined(STRIX_PACKED_ROWS_SM120) || defined(__HIPCC__)
constexpr unsigned prompt_tile = 1024;
#else
constexpr unsigned prompt_tile = 256;
#endif
constexpr unsigned scratch = moe_prompt_pass::reserved_rows(prompt_tile+max_block,prompt_tile);
constexpr auto root = "model.language_model.";

void transfer(void* dst, const void* src, std::size_t bytes, gpu::CopyKind kind) {
#if defined(__HIPCC__)
    gpu::check(hipMemcpy(dst,src,bytes,kind),"Muse copy");
#else
    gpu::check(cudaMemcpy(dst,src,bytes,kind),"Muse copy");
#endif
}

template<class T>
std::vector<T> read(const Resident& model, const std::string& name, std::size_t start = 0,
                    std::size_t count = 0) {
    const auto bytes = model.tensor(name);
    if (!count) count = bytes.size()/sizeof(T);
    if (start > bytes.size()/sizeof(T) || count > bytes.size()/sizeof(T)-start)
        throw std::invalid_argument("Muse row outside " + name);
    std::vector<T> out(count);
    transfer(out.data(),bytes.data()+start*sizeof(T),count*sizeof(T),gpu::device_to_host);
    return out;
}

Vec plain(const Resident& model, const std::string& name) {
    const auto bits = read<std::uint16_t>(model,name);
    Vec out;
    out.reserve(bits.size());
    for (auto v : bits) out.push_back(fp::u2f(std::uint32_t{v} << 16));
    return out;
}

// Reference bridge for the shared CPU DFlash implementation and single embedding rows.
// No writes to the resident wire image.
void unpack(const Resident& model, bool nv, const std::string& base, std::size_t first, std::span<float> out) {
    const auto codes = read<std::uint8_t>(model,base+(nv?".weight":".weight_packed"),first/2,out.size()/2);
    if (nv) {
        const auto scales = read<std::uint8_t>(model,base+".weight_scale",first/16,out.size()/16);
        const float global = read<float>(model,base+".weight_scale_2")[0];
        for (std::size_t i=0; i<out.size(); ++i)
            out[i] = fp::bf16_round(weight::nvfp4_weight(weight::nibble(codes[i/2],unsigned(i%2)),scales[i/16],global));
    } else {
        const auto scales = read<std::uint16_t>(model,base+".weight_scale",first/256,out.size()/256);
        const auto offsets = read<std::uint16_t>(model,base+".weight_offset",first/256,out.size()/256);
        using numeric::f16_bits::f16_bits_to_f32;
        for (std::size_t i=0; i<out.size(); ++i)
            out[i] = weight::fractional_q4(weight::nibble(codes[i/2],unsigned(i%2)),
                f16_bits_to_f32(offsets[i/256]),f16_bits_to_f32(scales[i/256]));
    }
}

class DraftWeights final : public df::Weights {
    std::map<std::string,Vec> data_;
public:
    DraftWeights(const Resident& model, const df::Config& config, bool nv) {
        for (const auto& [name,shape] : df::inventory(config)) {
            auto& out = data_[name];
            if (name == "fc.weight" || name.ends_with("_proj.weight")) {
                out.resize(shape.at(0)*shape.at(1));
                unpack(model,nv,name.substr(0,name.size()-7),0,out);
            } else out = plain(model,name);
        }
    }
    std::span<const float> tensor(const std::string& name) const override { return data_.at(name); }
};

void rms(std::span<float> row, float eps, std::span<const float> weights = {}, bool centered = false) {
    float sum = 0;
    for (float v : row) sum += v*v;
    const float inv = 1.F/std::sqrt(sum/static_cast<float>(row.size())+eps);
    for (std::size_t i=0; i<row.size(); ++i)
        row[i] = fp::bf16_round(row[i]*inv*(weights.empty()?1.F:weights[i]+float(centered)));
}

void activation(std::span<float> row, bool nv, float global) {
    if (!nv) {
        std::vector<std::int8_t> codes(row.size());
        const float scale = weight::dynamic_int8(row,codes);
        for (std::size_t i=0; i<row.size(); ++i) row[i] = scale*codes[i];
    } else if (global > 0) {
        for (std::size_t i=0; i<row.size(); i+=16) {
            auto group = row.subspan(i,16);
            float peak = 0;
            for (float x : group) peak = std::max(peak,std::abs(x));
            const float scale = global*fp::e4m3(fp::e4m3_encode(std::clamp(peak/(6*global),0x1p-9F,448.F)));
            for (float& x : group) x = fp::e2m1(fp::e2m1_encode_scaled(x,scale))*scale;
        }
    }
}

class Engine final : public serve::GenerationEngine, public df::Target, public BatchOps {
    // Mark probes in the row count so the ordinary wire layout is unchanged.
    // Older followers reject the oversized width instead of advancing KV.
    static constexpr unsigned probe_flag=1U<<31, plain_flag=1U<<30, selector_flag=1U<<29;
    static constexpr unsigned cohort_flag=1U<<28, cohort_prepare_flag=1U<<27,
                              cohort_prefill_flag=1U<<26, cohort_step_flag=1U<<25,
                              cohort_propose_flag=1U<<24, propose_flag=1U<<23;
    static constexpr unsigned all_flags = probe_flag | plain_flag | selector_flag |
                                          cohort_flag | cohort_prepare_flag |
                                          cohort_prefill_flag | cohort_step_flag |
                                          cohort_propose_flag | propose_flag;
    struct Command {
        unsigned start, rows, capacity;
        std::array<unsigned,scratch> tokens;
    };
    void send_cohort_rows(unsigned start, unsigned flags_and_n, unsigned capacity,
                          std::span<const unsigned> toks,
                          std::span<const strix::exec::dense_step::RowPos> rpos) {
        const unsigned n = static_cast<unsigned>(toks.size());
        if (n > scratch) throw std::invalid_argument("Muse cohort: TP2 rows exceed command buffer");
        Command command{start, flags_and_n, capacity, {}};
        std::copy_n(toks.data(), n, command.tokens.data());
        const bool inline_rpos = 4U * n <= scratch;
        if (inline_rpos) {
            for (unsigned i = 0; i < n; ++i) {
                command.tokens[n + 3U * i + 0U] = rpos[i].slot;
                command.tokens[n + 3U * i + 1U] = rpos[i].pos;
                command.tokens[n + 3U * i + 2U] = rpos[i].end;
            }
        }
        peer_->send(std::as_bytes(std::span(&command, 1)));
        if (!inline_rpos) peer_->send(std::as_bytes(rpos));
    }
    void recv_cohort_rpos(const Command& cmd, unsigned n,
                          std::vector<strix::exec::dense_step::RowPos>& rpos) {
        rpos.resize(n);
        if (4U * n <= scratch) {
            for (unsigned i = 0; i < n; ++i) {
                rpos[i] = strix::exec::dense_step::RowPos{
                    cmd.tokens[n + 3U * i + 0U],
                    cmd.tokens[n + 3U * i + 1U],
                    cmd.tokens[n + 3U * i + 2U]};
            }
        } else {
            peer_->receive(std::as_writable_bytes(std::span(rpos)));
        }
    }
    dist::Transport* peer_;
    unsigned rank_;
    std::unique_ptr<RowReduction> reduction_;
    Plan plan_;
    std::shared_ptr<Resident> owner_;
    Resident& model_;
    std::shared_ptr<const DraftWeights> shared_draft_;
    struct DraftView final : df::Weights {
        const DraftWeights& weights;
        explicit DraftView(const DraftWeights& w) : weights(w) {}
        std::span<const float> tensor(const std::string& name) const override { return weights.tensor(name); }
    };
    gpu::Buffer<float> input_{scratch*33280}, output_{max_block*vocab};
    std::unique_ptr<gpu::Buffer<std::uint16_t>> splice_buf_;
    std::size_t splice_cap_ = 0;
    gpu::StreamOwner stream_;
    bool poisoned_ = false;
    std::map<std::pair<std::string,unsigned>,gpu::BasicStepGraph<>> graphs_;
    std::uint64_t graph_launches_ = 0;
    std::uint64_t selector_launches_ = 0, prompt_launches_ = 0;
    std::unique_ptr<df::Drafter> draft_;
    std::array<ReferenceCache,52> cache_;
    Vec taps_;
    std::map<std::string,Vec> norms_;
    std::map<std::string,float> scales_;

    // A group shares its input activation and a single round trip. The
    // resident graph contains only kernels with slot-stable device addresses.
    std::vector<Vec> group(const std::vector<std::string>& names, Vec x, unsigned rows) {
        const auto width = static_cast<unsigned>(x.size()/rows);
        const bool nv = plan_.nvfp4;
        const auto input_scale = [&](const std::string& base) {
            return nv && base.find(".mlp.")!=base.npos ? scales_.at(base+".input_scale") : 0.F;
        };
        const float global = input_scale(names.front());
        if (input_scale(names.back())!=global) {
            std::vector<Vec> separate;
            for (const auto& name : names) separate.push_back(project(name,x,rows));
            return separate;
        }
        for (unsigned r=0; r<rows; ++r) activation(std::span<float>(x).subspan(r*width,width),nv,global);
        struct Matrix {
            const unsigned* codes;
            const void* scales;
            const __half* offsets;
            float outer;
            unsigned n, start;
        };
        std::vector<Matrix> matrices;
        unsigned total = 0;
        for (const auto& name : names) {
            const auto codes = model_.tensor(name+(nv?".weight":".weight_packed"));
            const auto scales = model_.tensor(name+".weight_scale");
            const auto offsets = nv ? std::span<const std::uint8_t>{} : model_.tensor(name+".weight_offset");
            const unsigned n = static_cast<unsigned>(codes.size()*2/width);
            matrices.push_back({reinterpret_cast<const unsigned*>(codes.data()),
                scales.data(),
                nv ? nullptr : reinterpret_cast<const __half*>(offsets.data()),
                nv ? scales_.at(name+".weight_scale_2") : 1.F,n,total});
            total += n*rows;
        }
        const auto stream = stream_.get();
        auto launch = [&] {
            for (const auto& m : matrices) {
                if (nv)
                    weight::packed_four_project<true><<<dim3(m.n/4,rows),128,0,stream>>>(
                        m.codes,m.scales,nullptr,m.outer,input_.data(),output_.data()+m.start,width);
                else
                    weight::packed_four_project<false><<<dim3(m.n/4,rows),128,0,stream>>>(
                        m.codes,m.scales,m.offsets,1,input_.data(),output_.data()+m.start,width);
            }
        };
        Vec host(total);
        gpu::StreamDrainOnError drain(stream,poisoned_);
        gpu::copy(input_.data(),x.data(),x.size()*sizeof(float),gpu::host_to_device,stream);
        if ((rows==1 || rows==block_) &&
            graphs_[{names.front(),rows}].try_launch_resident(stream,rows,launch,block_)) ++graph_launches_;
        else launch();
        gpu::copy(host.data(),output_.data(),host.size()*sizeof(float),gpu::device_to_host,stream);
        gpu::synchronize(stream);
        for (auto& f : host) f = fp::bf16_round(f);
        std::vector<Vec> result;
        for (const auto& m : matrices)
            result.emplace_back(host.begin()+m.start,host.begin()+m.start+m.n*rows);
        return result;
    }

    Vec project(const std::string& base, Vec x, unsigned rows) {
        const bool nv = plan_.nvfp4;
        const bool split = !nv && (base.ends_with(".o_proj") || base.ends_with(".down_proj"));
        const unsigned width = static_cast<unsigned>(x.size()/rows);
        const unsigned k = split && !peer_ ? width/2 : width;
        const auto packed = model_.tensor(base+(nv?".weight":".weight_packed"));
        const unsigned n = static_cast<unsigned>(packed.size()*2/k)/(split && !peer_ ? 2U : 1U);
        const auto scales = model_.tensor(base+".weight_scale");
        const auto offsets = nv ? std::span<const std::uint8_t>{} : model_.tensor(base+".weight_offset");
        const float a = nv && base.find(".mlp.") != std::string::npos ? scales_.at(base+".input_scale") : 0;
        // A8 is per full token. A local maximum would change the quantized
        // operands, even if the partial sums themselves were exact.
        if (split && peer_) {
            Vec maxima(rows), remote(rows);
            for (unsigned r=0; r<rows; ++r)
                for (float v : std::span<float>(x).subspan(r*k,k)) maxima[r] = std::max(maxima[r],std::abs(v));
            peer_->exchange(std::as_bytes(std::span(maxima)),std::as_writable_bytes(std::span(remote)));
            for (unsigned r=0; r<rows; ++r) {
                auto row = std::span<float>(x).subspan(r*k,k);
                Vec scratch(row.begin(),row.end());
                scratch.push_back(remote[r]);
                activation(scratch,false,0);
                std::copy_n(scratch.begin(),k,row.begin());
            }
        } else for (unsigned r=0; r<rows; ++r) activation(std::span<float>(x).subspan(r*width,width),nv,a);
        auto part = [&](unsigned rank) {
            Vec local(rows*k);
            for (unsigned r=0; r<rows; ++r)
                std::copy_n(x.data()+r*width+(width-k)*rank,k,local.data()+r*k);
            transfer(input_.data(),local.data(),local.size()*sizeof(float),gpu::host_to_device);
            const auto* codes = reinterpret_cast<const unsigned*>(packed.data()+rank*(packed.size()/2));
            if (nv) {
                const float global = scales_.at(base+".weight_scale_2");
                weight::packed_four_project<true><<<dim3(n/4,rows),128>>>(codes,scales.data(),nullptr,global,input_.data(),output_.data(),k);
            } else {
                const auto* offset = reinterpret_cast<const __half*>(offsets.data()+rank*(offsets.size()/2));
                const auto* scale = scales.data()+rank*(scales.size()/2);
                weight::packed_four_project<false><<<dim3(n/4,rows),128>>>(codes,scale,offset,1,input_.data(),output_.data(),k);
            }
            Vec out(n*rows);
            transfer(out.data(),output_.data(),out.size()*sizeof(float),gpu::device_to_host);
            return out;
        };
        Vec y = part(0);
        if (split && peer_) {
            for (unsigned r=0; r<rows; ++r) reduction_->sum(std::span<float,hidden>(y.data()+r*hidden,hidden));
        } else if (split) {
            const auto other = part(1);
            for (std::size_t i=0; i<y.size(); ++i) y[i] += other[i];
        }
        for (auto& v : y) v = fp::bf16_round(v);
        return y;
    }

    void normalize(Vec& x, const std::string& name, bool post = false, bool centered = true) {
        const auto& w = norms_.at(name+".weight");
        for (std::size_t i=0; i<x.size(); i+=hidden)
            rms(std::span<float>(x).subspan(i,hidden),post?1e-8F:1e-5F,w,centered);
    }

    void embed(std::uint32_t token, std::span<float> row) override {
        if (token >= vocab || row.size()!=hidden) throw std::invalid_argument("Muse token");
        unpack(model_,plan_.nvfp4,std::string(root)+"embed_tokens",token*hidden,row);
    }
    std::uint32_t vocab_out() const override { return vocab; }
    void head(std::span<const float> x, std::uint32_t rows, std::span<float> logits) override {
        if (!rows || rows>block_ || x.size()!=rows*hidden || logits.size()!=rows*vocab)
            throw std::invalid_argument("Muse head dimensions");
        const auto raw = project("lm_head",Vec(x.begin(),x.end()),rows);
        std::copy(raw.begin(),raw.end(),logits.begin());
    }

    struct Workspace {
        unsigned num_slots;
        unsigned max_rows;
        unsigned capacity;
        bool kv4_pack;
        std::size_t slot_kv_stride;
        std::size_t slot_kv_q4_stride;
        std::size_t slot_draft_stride;
        gpu::Buffer<unsigned> command, result, stops;
        gpu::Buffer<strix::exec::dense_step::RowPos> row_pos;
        gpu::Buffer<float> x, y, q, k, v, gate, up, taps;
        gpu::Buffer<float> filtered, delta, selector, unary;
        gpu::Buffer<unsigned> candidates, failure;
        gpu::Buffer<float> chunk_scores;
        gpu::Buffer<unsigned> chunk_ids;
        gpu::Buffer<float> edges;
        gpu::Buffer<float> batch_input, batch_output;
        // K-major fragment packing cannot alias the quantized input.
        gpu::Buffer<float> fragments;
        gpu::Buffer<__half> draft_cache;
        gpu::Buffer<__half> kv;
        gpu::Buffer<weight::FractionalKV> kv_q4;
#if defined(__HIPCC__)
        gpu::BasicStepGraph<> prompt_body_graph;
        dist::MappedReduction::Graph direct_plain, direct_single, direct_four, direct_verify, direct_speculative, direct_spec_four;
        dist::MappedReduction::Graph direct_selector;
        std::map<unsigned, dist::MappedReduction::Graph> direct_batch_step_graphs;
        std::map<std::pair<unsigned, unsigned>, dist::MappedReduction::Graph> direct_propose_batch_graphs;
#endif
        gpu::BasicStepGraph<> plain, single, verify, speculative, propose;
        gpu::BasicStepGraph<> verify_four, selector_graph, prompt_graph;
        std::map<unsigned, gpu::BasicStepGraph<>> batch_step_graphs;
        std::map<std::pair<unsigned, unsigned>, gpu::BasicStepGraph<>> propose_batch_graphs;
#ifdef STRIX_PACKED_ROWS_SM120
        exec::CudaPromptGraph library_prompt;
        std::map<std::pair<unsigned, unsigned>, exec::CudaPromptGraph> slot_prompt_graphs;
        gpu::Buffer<strix::cuda::core::sm120::PartialAttention> partial;
        std::size_t a8_max_rows = 0;
        gpu::Buffer<std::int8_t> a8_q8;
        gpu::Buffer<float> a8_scales;
        gpu::Buffer<int> a8_grp_sums;
        gpu::Buffer<unsigned> a8_row_max;
        // The combined graph writes draft IDs into the command buffer. Keep
        // it distinct from a target-only replay at the same width.
        std::array<gpu::BasicStepGraph<>,max_block> partial_verify, partial_speculative;
#endif
        static std::size_t fragment_floats(unsigned rows, unsigned slots, unsigned block_rows, bool wmma) {
            if (!wmma) return 0;
            std::size_t need = std::size_t{rows} * hidden * 5;
#if defined(__HIPCC__)
            need = std::max(need, std::size_t{32} * slots * block_rows * strix::attn_core::split_decode::gate_workspace);
#else
            (void)slots; (void)block_rows;
#endif
            return need;
        }
        explicit Workspace(unsigned length, bool draft, bool wmma, bool tensor=false, bool sharded_draft=false, unsigned slots=1, unsigned block_rows=16U, bool kv4_pack_in=false)
            : num_slots(slots),
              max_rows(std::max(scratch, slots*block_rows)),
              capacity(length),
              kv4_pack(kv4_pack_in),
              slot_kv_stride(kv4_pack_in ? 39ULL*(2048+scratch)*512ULL : (39ULL*(2048+scratch)+13ULL*length)*512ULL),
              slot_kv_q4_stride(kv4_pack_in ? 13ULL*length*16ULL : 0ULL),
              slot_draft_stride(draft ? 5ULL*(2048+scratch)*(sharded_draft?1024ULL:2048ULL) : 0ULL),
              command(max_rows+1), result(max_rows+1), stops(vocab+1),
              row_pos(slots>1 ? max_rows : 0),
              x(std::size_t{max_rows}*hidden), y(std::size_t{max_rows}*hidden),
              q(std::size_t{max_rows}*4096), k(std::size_t{max_rows}*1024),
              v(std::size_t{max_rows}*1024), gate(std::size_t{max_rows}*19968),
              up(std::size_t{max_rows}*19968), taps(std::size_t{max_rows}*hidden*5),
              filtered(std::size_t{max_rows}*hidden), delta(std::size_t{slots}*block_rows*1664),
              selector(std::size_t{slots}*block_rows*256), unary(std::size_t{slots}*block_rows*16),
              candidates(std::size_t{slots}*block_rows*16), failure(1),
              chunk_scores(std::size_t{slots}*block_rows*df::packed::chunks*16),
              chunk_ids(std::size_t{slots}*block_rows*df::packed::chunks*16),
              edges(std::size_t{block_rows-1}*16*16),
              batch_input(slots>1 && max_rows>scratch ? std::size_t{max_rows}*33280 : 0ULL),
              batch_output(slots>1 ? std::size_t{slots}*block_rows*vocab : 0ULL),
              fragments(fragment_floats(max_rows,slots,block_rows,wmma)),
              draft_cache(draft ? std::size_t{slots}*slot_draft_stride : 0ULL),
              kv(std::size_t{slots}*slot_kv_stride),
              kv_q4(std::size_t{slots}*slot_kv_q4_stride)
#ifdef STRIX_PACKED_ROWS_SM120
            , partial(tensor ? 32ULL*slots*block_rows*strix::cuda::core::sm120::kv_splits : 0ULL)
            , a8_max_rows(tensor ? std::max<std::size_t>(std::size_t{slots}*block_rows, 128ULL) : 0ULL)
            , a8_q8(a8_max_rows * 19968ULL)
            , a8_scales(a8_max_rows)
            , a8_grp_sums(a8_max_rows * (19968ULL/256ULL))
            , a8_row_max(a8_max_rows)
#endif
            { (void)tensor; }
    };
    std::shared_ptr<Resident> packed_draft_;
    df::Config draft_config_;
    std::map<std::string,float> draft_scales_;
    bool device_target_ = false, direct_ = false, adaptive_ = false, wide_ = false, tensor_ = false;
    bool causal_reuse_ = false, causal_adaptive_ = false;
    bool wmma_ = false, sharded_draft_ = false, kv4_pack_ = false;
    unsigned block_ = 16U;
#if defined(__HIPCC__)
    struct MlpImage {
        gpu::Buffer<std::uint8_t> codes;
        gpu::Buffer<float> steps;
        ip::Image image{};
        MlpImage(const ip::Layout& layout, const ip::Seal& seal)
            : codes(layout.weight_code_bytes()),
              steps(layout.weight_step_bytes()/sizeof(float)),
              image{codes.data(),steps.data(),layout,seal} {}
    };
    struct MlpDownChunk {
        unsigned col_off = 0U;
        unsigned cols = 0U;
        gpu::Buffer<std::uint8_t> codes;
        gpu::Buffer<float> steps;
        MlpDownChunk(unsigned off, unsigned n, unsigned ff)
            : col_off(off), cols(n),
              codes(a4::weight_code_bytes(ff,n)),
              steps(a4::weight_step_bytes(ff,n)/sizeof(float)) {}
    };
    struct MlpDownImage {
        std::vector<std::unique_ptr<MlpDownChunk>> chunks;
    };
    // Immutable fused gate+up and down_proj images in layer order. Engine copies share the load-time packs.
    std::vector<std::shared_ptr<MlpImage>> mlp_images_;
    std::vector<std::shared_ptr<MlpDownImage>> mlp_down_images_;

    void prepare_mlp_images() {
        const unsigned ff = peer_ ? 9984U : 19968U;
        static_assert(hidden % 256U == 0);
        const std::array<unsigned,2> outs{ff,ff};
        const ip::Layout layout = ip::make_layout(hidden,outs);
        if (!layout.admitted() || !a4::FractionalG256Source::shape_supported(hidden,layout.n))
            throw std::invalid_argument("unsupported IU4A4 MLP shape");
        const std::size_t expected_codes = a4::weight_code_bytes(hidden,ff);
        for (unsigned l=0; l<52; ++l) {
            ip::FractionalG256Segments src{};
            src.layout = layout;
            const std::array<const char*,2> roles{"gate_proj","up_proj"};
            for (unsigned s=0; s<2U; ++s) {
                const auto base = std::string(root)+"layers."+std::to_string(l)+".mlp."+roles[s];
                const auto codes = model_.tensor(base+".weight_packed");
                const auto scales = model_.tensor(base+".weight_scale");
                const auto offsets = model_.tensor(base+".weight_offset");
                if (codes.size()!=expected_codes || scales.size()!=codes.size()/64U ||
                    offsets.size()!=scales.size()) throw std::invalid_argument("invalid G256 layout for "+base);
                src.codes[s] = codes.data();
                src.scales[s] = reinterpret_cast<const std::uint16_t*>(scales.data());
                src.offsets[s] = reinterpret_cast<const std::uint16_t*>(offsets.data());
            }
            auto image = std::make_shared<MlpImage>(layout,ip::seal_of(src,ip::RoundPolicy::none));
            gpu::check(ip::enqueue_build_image(src,image->codes.data(),image->steps.data(),stream_.get()),
                       "MLP G256 requantisation");
            mlp_images_.push_back(std::move(image));
        }
        gpu::synchronize(stream_.get());
    }

    void prepare_mlp_down_images() {
        const unsigned ff = peer_ ? 9984U : 19968U;
        const unsigned parts = peer_ ? 1U : 2U;
        if (!a4::FractionalG256Source::shape_supported(ff,hidden,parts) || !a4::map2_supported(ff))
            throw std::invalid_argument("unsupported IU4A4 MLP down shape");
        std::vector<std::pair<unsigned,unsigned>> chunk_ranges;
        if (peer_ && direct_ && ar_chunks_>=2U && hidden==6656U) {
            const auto cc = build_col_chunks(128U,ar_chunks_,int8_wire_);
            chunk_ranges.reserve(cc.count);
            for (unsigned c=0; c<cc.count; ++c)
                chunk_ranges.emplace_back(cc.vec_off[c]*4U,(cc.vec_end[c]-cc.vec_off[c])*4U);
        } else {
            chunk_ranges.emplace_back(0U,hidden);
        }
        const std::size_t expected_codes = a4::weight_code_bytes(ff,hidden);
        for (unsigned l=0; l<52; ++l) {
            const auto base = std::string(root)+"layers."+std::to_string(l)+".mlp.down_proj";
            const auto codes = model_.tensor(base+".weight_packed");
            const auto scales = model_.tensor(base+".weight_scale");
            const auto offsets = model_.tensor(base+".weight_offset");
            if (codes.size()!=expected_codes || scales.size()!=codes.size()/64U ||
                offsets.size()!=scales.size()) throw std::invalid_argument("invalid G256 layout for "+base);
            auto image = std::make_shared<MlpDownImage>();
            image->chunks.reserve(chunk_ranges.size());
            for (const auto& [col_off,cols] : chunk_ranges) {
                const auto* c_codes = codes.data()+std::size_t{col_off}*(ff/2U);
                const auto* c_scales = reinterpret_cast<const std::uint16_t*>(scales.data())+std::size_t{col_off}*(ff/256U);
                const auto* c_offsets = reinterpret_cast<const std::uint16_t*>(offsets.data())+std::size_t{col_off}*(ff/256U);
                const a4::FractionalG256Source source{c_codes,c_scales,c_offsets,ff,a4::rot::WeightRule::amax,parts};
                auto chunk = std::make_unique<MlpDownChunk>(col_off,cols,ff);
                gpu::check(a4::enqueue_requantise_fractional_g256(source,cols,chunk->codes.data(),chunk->steps.data(),stream_.get()),
                           "MLP down G256 requantisation");
                image->chunks.push_back(std::move(chunk));
            }
            mlp_down_images_.push_back(std::move(image));
        }
        gpu::synchronize(stream_.get());
    }

    void project_mlp_pair(unsigned layer, unsigned rows, unsigned ff) {
        auto& w = *work_;
        // Gate/up replace the two fragment consumers. Down repacks after both reads.
        const std::size_t code_bytes = ip::workspace_code_bytes(rows,hidden);
        const std::size_t u_bytes = ip::workspace_u_bytes(rows,hidden);
        const std::size_t base_bytes = ip::workspace_base_bytes(rows);
        if (code_bytes+u_bytes+base_bytes > w.fragments.span().size()*sizeof(float))
            throw std::runtime_error("IU4A4 MLP gate/up activation exceeds fragment workspace");
        auto* codes = reinterpret_cast<std::uint8_t*>(w.fragments.data());
        auto* u = reinterpret_cast<std::uint32_t*>(codes + code_bytes);
        auto* base = reinterpret_cast<float*>(u + u_bytes/sizeof(*u));
        const ip::Workspace ws{codes,u,base,rows,hidden};
        const auto& img = mlp_images_[layer]->image;
        if (ff != img.layout.outputs(0)) throw std::logic_error("IU4A4 MLP gate/up width mismatch");
        float* const outs[2] = {w.gate.data(),w.up.data()};
        gpu::check(ip::enqueue_call(w.y.data(),nullptr,hidden,rows,img,outs,false,ws,stream_.get()),
                   "IU4A4 MLP gate/up");
    }

    unsigned down_first_wire_floats(unsigned count, pair::int8_g256_wire::WireFormat wire_fmt,
                                    const dist::ColChunks* col_chunks) const noexcept {
        const bool int8_wire = wire_fmt == pair::int8_g256_wire::WireFormat::int8_g256;
        const bool compact_wire = wire_fmt != pair::int8_g256_wire::WireFormat::fp32;
        if (compact_wire && mapped_ && mapped_->has_direct() && !mapped_->is_recording() &&
            col_chunks && col_chunks->count >= 2U) {
            const unsigned c0_n = (col_chunks->vec_end[0] - col_chunks->vec_off[0]) * 4U;
            return int8_wire ? dist::int8_g256_floats(count * c0_n) : (count * c0_n / 2U);
        }
        return static_cast<unsigned>(pair::int8_g256_wire::wire_floats(wire_fmt, std::size_t{count} * hidden));
    }

    void project_mlp_down(unsigned layer, unsigned rows, unsigned ff,
                          bool defer_sum, const dist::ColChunks* col_chunks,
                          unsigned next_exchange_hint, bool allow_wire_compress = true) {
        auto& w = *work_;
        const auto stream = stream_.get();
        const auto& down = *mlp_down_images_[layer];
        const std::size_t code_bytes = a4::act_code_bytes(rows,ff);
        const std::size_t u_bytes = a4::act_u_bytes(rows,ff);
        const std::size_t base_bytes = a4::act_base_bytes(rows);
        if (code_bytes+u_bytes+base_bytes > w.fragments.span().size()*sizeof(float))
            throw std::runtime_error("IU4A4 MLP down activation exceeds fragment workspace");
        auto* codes = reinterpret_cast<std::uint8_t*>(w.fragments.data());
        auto* u = reinterpret_cast<std::uint32_t*>(codes + code_bytes);
        auto* base = reinterpret_cast<float*>(u + u_bytes/sizeof(*u));
        const a4::Act act{codes,u,base,rows,ff};
        a4::enqueue_quantise_map2<ip::Bf16Swiglu>(w.gate.data(),w.up.data(),ff,act,stream);

        float* const dst = w.y.data();
        if (!peer_) {
            const auto& seg = *down.chunks[0];
            const a4::Weights weights{seg.codes.data(),seg.steps.data(),ff,hidden};
            a4::enqueue_gemm(weights,act,a4::OutCols{dst,hidden,hidden/16U},stream,ip::RoundBf16Store{});
            gpu::check(hipGetLastError(),"IU4A4 MLP down_proj");
            return;
        }

        const auto wire_fmt = select_wire(rows,hidden,allow_wire_compress);
        const bool int8_wire = wire_fmt == pair::int8_g256_wire::WireFormat::int8_g256;
        const bool compact_wire = wire_fmt != pair::int8_g256_wire::WireFormat::fp32;
        const unsigned wire_floats =
            static_cast<unsigned>(pair::int8_g256_wire::wire_floats(wire_fmt,std::size_t{rows}*hidden));
        const bool want_col_overlap = compact_wire && mapped_->has_direct() && !mapped_->is_recording() &&
            col_chunks && col_chunks->count >= 2U;
        const bool chunks_match = [&] {
            if (!want_col_overlap || col_chunks->count != down.chunks.size()) return false;
            for (unsigned c=0; c<col_chunks->count; ++c) {
                const unsigned c_off = col_chunks->vec_off[c]*4U;
                const unsigned c_n = (col_chunks->vec_end[c]-col_chunks->vec_off[c])*4U;
                if (down.chunks[c]->col_off != c_off || down.chunks[c]->cols != c_n) return false;
            }
            return true;
        }();
        if (want_col_overlap && !chunks_match)
            throw std::logic_error("IU4A4 MLP down chunk layout mismatch");
        const unsigned first_wire = down_first_wire_floats(rows,wire_fmt,want_col_overlap ? col_chunks : nullptr);
        const unsigned effective_next_hint = (local_peaks_ && next_exchange_hint) ? first_wire : next_exchange_hint;

        if (want_col_overlap) {
            const unsigned n_chunks = col_chunks->count;
            for (unsigned c=0; c<n_chunks; ++c) {
                const auto& seg = *down.chunks[c];
                const unsigned c_n = seg.cols;
                float* const c_dst = dst + std::size_t{rows}*seg.col_off;
                const unsigned c_wire_off = col_chunks->floats_off[c];
                const unsigned c_wire = int8_wire ? dist::int8_g256_floats(rows*c_n) : (rows*c_n/2U);
                unsigned c_next = effective_next_hint;
                if (c+1U < n_chunks) {
                    const unsigned next_n = down.chunks[c+1U]->cols;
                    c_next = int8_wire ? dist::int8_g256_floats(rows*next_n) : (rows*next_n/2U);
                }
                const a4::Weights weights{seg.codes.data(),seg.steps.data(),ff,c_n};
                a4::enqueue_gemm(weights,act,a4::OutCols{c_dst,c_n,c_n/16U},stream,a4::StagedRawStore{});
                if (int8_wire) {
                    dist::pack_int8_g256<<<col_chunks->chunk_grps[c],64,0,stream>>>(
                        c_dst,mapped_->local()+c_wire_off,col_chunks->chunk_grps[c]);
                } else {
                    dist::pack_bf16<<<(rows*c_n/2U)/256U,256,0,stream>>>(
                        c_dst,mapped_->local()+c_wire_off);
                }
                mapped_->record_chunk_ready(stream,c);
                mapped_->submit_chunk_async(c,c_wire_off,c_wire,c_next);
            }
            mapped_->wait_chunks(stream);
            gpu::check(hipGetLastError(),"IU4A4 MLP down_proj col_overlap");
            return;
        }

        float* const partial = compact_wire ? dst : mapped_->local();
        for (const auto& seg_ptr : down.chunks) {
            const auto& seg = *seg_ptr;
            const a4::Weights weights{seg.codes.data(),seg.steps.data(),ff,seg.cols};
            a4::enqueue_gemm(weights,act,a4::OutCols{partial+seg.col_off,hidden,seg.cols/16U},
                             stream,a4::StagedRawStore{});
        }
        gpu::check(hipGetLastError(),"IU4A4 MLP down_proj");

        const float* const remote = mapped_->remote();
        if (int8_wire) {
            const unsigned groups = (rows*hidden)/256U;
            dist::pack_int8_g256<<<groups,64,0,stream>>>(dst,mapped_->local(),groups);
            mapped_->submit(stream,wire_floats,effective_next_hint);
            if (!defer_sum)
                dist::sum_mapped_int8_g256<<<groups,64,0,stream>>>(mapped_->local(),remote,dst,groups);
        } else if (compact_wire) {
            dist::pack_bf16<<<(rows*hidden/2U)/256U,256,0,stream>>>(dst,mapped_->local());
            mapped_->submit(stream,rows*hidden/2U,effective_next_hint);
            if (!defer_sum)
                dist::sum_mapped_bf16<<<(rows*hidden/2U)/256U,256,0,stream>>>(mapped_->local(),remote,dst);
        } else {
            mapped_->submit(stream,rows*hidden,effective_next_hint);
            dist::sum_mapped<<<rows*hidden/256U,256,0,stream>>>(partial,remote,dst);
        }
    }

    unsigned prefill_tile_ = 256U;
    bool aligned_body_ = false;
    bool int8_wire_ = false;
    pair::int8_g256_wire::WireFormat decode_wire_ = pair::int8_g256_wire::WireFormat::fp32;
    bool local_peaks_ = false;
    unsigned ar_chunks_ = 3U;

    pair::int8_g256_wire::WireFormat select_wire(unsigned count, unsigned n, bool allow_prefill_wire = true) const noexcept {
        namespace wire = pair::int8_g256_wire;
        const std::size_t elems = std::size_t{count} * n;
        if (allow_prefill_wire && count > block_) {
            if (int8_wire_ && (elems % wire::kGroupElems) == 0U) return wire::WireFormat::int8_g256;
            if ((elems % 512U) == 0U) return wire::WireFormat::bf16;
            return wire::WireFormat::fp32;
        }
        return wire::resolve_aligned_wire(decode_wire_, elems);
    }

    bool fc_compact_bf16(unsigned count) const noexcept {
        return (count > block_ || decode_wire_ != pair::int8_g256_wire::WireFormat::fp32) &&
               (std::size_t{count} * (hidden / 2U)) % 512U == 0U;
    }

    unsigned max_wire_floats(unsigned count, bool allow_prefill_wire, bool include_fc) const noexcept {
        namespace wire = pair::int8_g256_wire;
        const std::size_t elems = std::size_t{count} * hidden;
        const auto fmt = select_wire(count, hidden, allow_prefill_wire);
        unsigned need = std::max(count, static_cast<unsigned>(wire::wire_floats(fmt, elems)));
        if (include_fc) {
            const unsigned fc_floats = fc_compact_bf16(count) ? (count * (hidden / 4U)) : (count * (hidden / 2U));
            need = std::max(need, fc_floats);
        }
        return std::min(count * hidden, (need + 15U) & ~15U);
    }
#endif
    WindowPrices prices_{};
#if defined(__HIPCC__)
    std::unique_ptr<dist::MappedReduction> mapped_;
#endif
#ifdef STRIX_PACKED_ROWS_SM120
    using PackedPlan=strix::cuda::core::nvfp4::sm120::FourLtRows;
    using FractionalPlan=strix::cuda::core::nvfp4::sm120::FractionalLtRows;
    using Fp8Int4Plan=strix::cuda::core::nvfp4::sm120::FourLtFp8Rows;
    std::unique_ptr<PackedPlan> lt_;
    std::unique_ptr<FractionalPlan> fractional_;
    std::unique_ptr<Fp8Int4Plan> fp8_int4_;
    bool int4_fp8_prefill_ = false;
    void prepare_prompt() {
        if (!device_target_ || !wide_ || !tensor_) return;
        gpu::check(strix::cuda::core::sm120::prepare_gqa_fa_wide(), "prepare gqa_fa_wide");
        const std::initializer_list<std::pair<unsigned,unsigned>> shapes{
            {4096,hidden},{256,hidden},{hidden,4096},{19968,hidden},{hidden,19968},{hidden,5*hidden},{1024,hidden}};
        if (!plan_.nvfp4) {
            int4_fp8_prefill_ = envcfg::flag("STRIX_INT4_FP8_PREFILL", false, EnvFlagMatch::exact);
            if (int4_fp8_prefill_) {
                fp8_int4_.reset(new Fp8Int4Plan(prompt_tile,shapes));
                for (const auto& [name,file]:plan_.tensors) {
                    if (!name.ends_with("_proj.weight_scale") || !name.starts_with(root)) continue;
                    const auto base = name.substr(0, name.size() - std::string_view(".weight_scale").size());
                    const bool is_o = base.ends_with(".o_proj");
                    const bool is_down = base.ends_with(".down_proj");
                    const unsigned k = is_o ? 4096U : is_down ? 19968U : hidden;
                    const unsigned parts = (is_o || is_down) ? 2U : 1U;
                    const auto sc_view = model_.tensor(name);
                    const unsigned n = static_cast<unsigned>(sc_view.size() / sizeof(__half)) * 256U / k;
                    fp8_int4_->prepare_weight_scales(
                        model_.tensor(base + ".weight_packed").data(),
                        reinterpret_cast<const __half*>(sc_view.data()),
                        reinterpret_cast<const __half*>(model_.tensor(base + ".weight_offset").data()),
                        n, k, parts, stream_.get());
                }
            } else {
                fractional_.reset(new FractionalPlan(prompt_tile,shapes));
            }
            return;
        }
        lt_.reset(new PackedPlan(prompt_tile,shapes));
        if (packed_draft_) {
            lt_->prepare_scales(packed_draft_->tensor("fc.weight_scale").data(),hidden,5*hidden,stream_.get());
            for (unsigned l=0;l<5;++l) {
                auto prefix="layers."+std::to_string(l)+".self_attn.";
                for (auto role:{"k_proj","v_proj"})
                    lt_->prepare_scales(packed_draft_->tensor(prefix+role+".weight_scale").data(),1024,hidden,stream_.get());
            }
        }
        for (const auto& [name,file]:plan_.tensors) {
            if (!name.ends_with("_proj.weight_scale") || !name.starts_with(root)) continue;
            const auto view=model_.tensor(name);
            unsigned k=name.ends_with(".o_proj.weight_scale") ? 4096 :
                       name.ends_with(".down_proj.weight_scale") ? 19968 : hidden;
            lt_->prepare_scales(view.data(),static_cast<unsigned>(view.size()*16/k),k,stream_.get());
        }
    }
#endif
    std::unique_ptr<Workspace> work_;

    struct DeviceSplice {
        struct Seg { unsigned run_row = 0, rows = 0; std::size_t src_elem = 0; };
        const std::uint16_t* device_rows = nullptr;
        std::vector<Seg> segs;
        bool empty() const noexcept { return segs.empty() || !device_rows; }
    };

    unsigned prompt_pass(unsigned left) const {
        if (!device_target_ || !wide_) return std::min(block_,left);
        const unsigned count = moe_prompt_pass::next_pass(left,prompt_tile_rows());
#if defined(__HIPCC__)
        // Opt in to a full WMMA body and a separate tail. A split can change
        // attention and wire arithmetic, and costs another pass over weights.
        if (aligned_body_ && count >= 128U) return count - count % 128U;
#endif
        return count;
    }

    using PromptCommand = std::array<unsigned,scratch+1>;
    Tokens resident_forward(std::span<const unsigned> ids, unsigned start, bool proposals=false,
                            PackedSelector* selector=nullptr, bool plain=false, bool calibrating=false,
                            bool selector_peer=false,
                            const DeviceSplice* chunk_splice=nullptr, PromptCommand* body=nullptr) {
        namespace op = strix::exec::dense_step;
        auto& w = *work_;
        const auto stream = stream_.get();
        const unsigned rows = static_cast<unsigned>(ids.size());
        const bool nv = plan_.nvfp4;
        PromptCommand local{};
        auto& cmd = body ? *body : local;
        cmd[0] = start;
        for (unsigned r=0; r<rows; ++r) {
            if (ids[r]>=vocab) throw std::invalid_argument("Muse token");
            cmd[r+1]=ids[r];
        }
        Tokens result(body || rank_ ? 0U : (rows>block_ ? 1U : rows)+unsigned(proposals));
        if (proposals) std::fill(cmd.begin()+2,cmd.end(),draft_config_.mask_token);
        gpu::StreamDrainOnError drain(stream,poisoned_);
        gpu::copy(w.command.data(),cmd.data(),sizeof(cmd),gpu::host_to_device,stream);
        auto ptr = [&](const std::string& name) { return model_.tensor(name).data(); };
        auto offsets = [&](const std::string& name) {
            return nv ? nullptr : reinterpret_cast<const __half*>(ptr(name+".weight_offset"));
        };
        auto outer = [&](const std::string& name) { return nv ? scales_.at(name+".weight_scale_2") : 1.F; };
        auto linear = [&](const std::string& name, float* src, float* dst, unsigned width,
                          unsigned n, bool split=false, bool assistant_matrix=false, unsigned count=0,
                          unsigned row_offset=0, bool reuse=false, const float* precomputed_peaks=nullptr,
                          bool defer_sum=false
#if defined(__HIPCC__)
                          , const dist::ColChunks* col_chunks=nullptr, unsigned next_exchange_hint=0,
                          bool pack_bf16_out=false
#endif
                          ) {
            if (!count) count=rows;
            auto& matrix=assistant_matrix?*packed_draft_:model_;
            auto& globals=assistant_matrix?draft_scales_:scales_;
            float global = !assistant_matrix && nv && name.find(".mlp.")!=name.npos ? scales_.at(name+".input_scale") : 0.F;
#ifdef STRIX_PACKED_ROWS_SM120
            // Non-MLP and assistant weights have no activation scale.
            // Use an explicit power-of-two unit for dynamic E4M3 blocks.
            if (tensor_ && nv && !global) global=0x1p-8F;
            if (global>0 && n%64==0 && width%64==0) {
                auto packed=reinterpret_cast<unsigned char*>(input_.data());
                auto blocks=packed+std::size_t{count}*width/2;
                if (!reuse) strix::cuda::core::nvfp4::sm120::pack_groups<<<(count*width/2+127)/128,128,0,stream>>>(
                    src,packed,blocks,count*width/2,global);
                if (lt_ && lt_->project(matrix.tensor(name+".weight").data(),
                    matrix.tensor(name+".weight_scale").data(),packed,blocks,dst,n,width,count,
                    global*globals.at(name+".weight_scale_2"),stream)) return;
                strix::cuda::core::nvfp4::sm120::project_four<true>(
                    reinterpret_cast<const unsigned*>(matrix.tensor(name+".weight").data()),
                    matrix.tensor(name+".weight_scale").data(),nullptr,packed,
                    reinterpret_cast<const unsigned*>(blocks),dst,n,width,count,1,
                    global*globals.at(name+".weight_scale_2"),stream);
                return;
            }
#endif
            const bool distributed=split && peer_;
            const float* remote=nullptr;
            const float* peak_local=precomputed_peaks;
            const float* peak_remote=nullptr;
            float* partial=dst;
#if defined(__HIPCC__)
            const unsigned parts=split && !peer_ ? 2 : 1;
            const auto wire_fmt=distributed ? select_wire(count, n, true) : pair::int8_g256_wire::WireFormat::fp32;
            const bool int8_wire=wire_fmt==pair::int8_g256_wire::WireFormat::int8_g256;
            const bool bf16_wire=wire_fmt==pair::int8_g256_wire::WireFormat::bf16;
            const bool compact_wire=wire_fmt!=pair::int8_g256_wire::WireFormat::fp32;
            const bool use_wmma=!nv && wmma_ && count>0 && n%64==0 && width%(256*parts)==0;
            const bool fuse_bf16_wire=distributed && use_wmma && bf16_wire;
            const unsigned wire_floats=static_cast<unsigned>(pair::int8_g256_wire::wire_floats(wire_fmt, std::size_t{count}*n));
            const bool fused_frag=use_wmma && !assistant_matrix && count>=16 &&
                ((count%16)==0 || reuse || (!split && precomputed_peaks));
            const bool use_col_overlap=distributed && !assistant_matrix && !nv && use_wmma && compact_wire &&
                mapped_->has_direct() && !mapped_->is_recording() && col_chunks && col_chunks->count>=2U;
            const unsigned first_wire = use_col_overlap
                ? (int8_wire ? dist::int8_g256_floats(count*(col_chunks->vec_end[0]-col_chunks->vec_off[0])*4U)
                             : (count*(col_chunks->vec_end[0]-col_chunks->vec_off[0])*2U))
                : wire_floats;
            const unsigned effective_next_hint = (local_peaks_ && !assistant_matrix && next_exchange_hint)
                ? first_wire : next_exchange_hint;
            if (distributed) {
                if (!assistant_matrix) {
                    const auto peaks = mapped_->prepare_row_peaks(
                        stream, src, width, count, precomputed_peaks, !local_peaks_, first_wire);
                    peak_local = peaks.local;
                    peak_remote = peaks.remote;
                }
                remote=mapped_->remote();
                if (!compact_wire) partial=mapped_->local();
            }
#else
            constexpr bool fused_frag=false;
            (void)peak_local;
#endif
#ifdef STRIX_PACKED_ROWS_SM120
            if (tensor_ && !nv && !peer_ && count <= w.a8_max_rows &&
                n % 64U == 0U && width % (split ? 512U : 256U) == 0U && width <= 19968U) {
                const auto* codes_u32 = reinterpret_cast<const unsigned*>(
                    matrix.tensor(name + ".weight_packed").data() + std::size_t{row_offset} * (width / 2));
                const auto* scale_h = reinterpret_cast<const __half*>(
                    matrix.tensor(name + ".weight_scale").data() + std::size_t{row_offset} * (width / 256) * sizeof(__half));
                const auto* offset_h = reinterpret_cast<const __half*>(
                    matrix.tensor(name + ".weight_offset").data() + std::size_t{row_offset} * (width / 256) * sizeof(__half));
                if (!reuse)
                    strix::cuda::core::nvfp4::sm120::quantize_a8_rows(
                        src, w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(), width, count, stream);
                strix::cuda::core::nvfp4::sm120::project_fractional_a8(
                    codes_u32, scale_h, offset_h,
                    w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(),
                    dst, n, width, count, split ? 2U : 1U, stream);
                return;
            }
            // Skip redundant FP32->INT8 op::quantize when FourLtFp8Rows quantizes directly to FP8 E4M3.
            if (tensor_ && !nv && !assistant_matrix && fp8_int4_ && count == prompt_tile &&
                n % 64U == 0U && width % (split ? 512U : 256U) == 0U) {
                const auto* codes_u32 = reinterpret_cast<const unsigned*>(
                    matrix.tensor(name + ".weight_packed").data() + std::size_t{row_offset} * (width / 2));
                const auto* scale_h = reinterpret_cast<const __half*>(
                    matrix.tensor(name + ".weight_scale").data() + std::size_t{row_offset} * (width / 256) * sizeof(__half));
                const auto* offset_h = reinterpret_cast<const __half*>(
                    matrix.tensor(name + ".weight_offset").data() + std::size_t{row_offset} * (width / 256) * sizeof(__half));
                if (fp8_int4_->project(codes_u32, scale_h, offset_h, src, dst,
                                      n, width, count, split ? 2U : 1U, stream, 1.0f, reuse))
                    return;
            }
#endif
            if (!assistant_matrix && (!nv || global>0) && !fused_frag) {
                unsigned group = nv ? 16 : width;
                if (!reuse) op::quantize<<<count*width/group,nv?16:256,0,stream>>>(src,input_.data(),group,global,nullptr,nullptr,peak_remote);
                src=input_.data();
            }
            const auto* codes_ptr = matrix.tensor(name+(nv?".weight":".weight_packed")).data();
            const auto* scale_ptr = matrix.tensor(name+".weight_scale").data();
            const auto* offset_ptr = nv ? nullptr : matrix.tensor(name+".weight_offset").data();
            if (row_offset && !nv) {
                codes_ptr += std::size_t{row_offset}*(width/2);
                scale_ptr += std::size_t{row_offset}*(width/256)*sizeof(__half);
                offset_ptr += std::size_t{row_offset}*(width/256)*sizeof(__half);
            }
            auto codes = reinterpret_cast<const uint4*>(codes_ptr);
            const void* scale = scale_ptr;
#ifdef STRIX_PACKED_ROWS_SM120
            if (tensor_ && !nv && n%64==0 && width%(split?512:256)==0) {
                if (fp8_int4_ && fp8_int4_->project(reinterpret_cast<const unsigned*>(codes),
                    reinterpret_cast<const __half*>(scale),
                    reinterpret_cast<const __half*>(offset_ptr),
                    src,dst,n,width,count,split?2U:1U,stream,1.0f,reuse)) return;
                if (fractional_ && fractional_->project(reinterpret_cast<const unsigned*>(codes),scale,
                    reinterpret_cast<const __half*>(offset_ptr),
                    src,dst,n,width,count,split?2:1,stream)) return;
                strix::cuda::core::nvfp4::sm120::project_four<false>(
                    reinterpret_cast<const unsigned*>(codes),scale,
                    reinterpret_cast<const __half*>(offset_ptr),
                    src,nullptr,dst,n,width,count,split?2:1,1.F,stream);
                return;
            }
#endif
            // Only the remainder needs the one-row form. Keep row order and
            // the reduction tree of each dot product independent of its tile.
            auto launch = [&]<bool Nv, int R>(unsigned begin,unsigned take) {
                weight::packed_four_tile<Nv,R><<<dim3(n/4,take/R),128,0,stream>>>(
                    codes,scale,Nv?nullptr:reinterpret_cast<const __half*>(offset_ptr),
                    Nv?globals.at(name+".weight_scale_2"):1.F,src+begin*width,partial+begin*n,width,split && !Nv && !peer_ ? 2 : 1,!distributed);
            };
            const unsigned full=count-count%4;
            if (nv) {
                if (full) launch.template operator()<true,4>(0,full);
                if (count>full) launch.template operator()<true,1>(full,count-full);
            } else {
#if defined(__HIPCC__)
                if (use_col_overlap) {
                    if (!reuse) {
                        if (fused_frag) {
                            weight::launch_quantized_fractional_fragments(
                                src,w.fragments.data(),input_.data(),
                                peak_local,peak_remote,width,count,stream);
                        } else {
                            weight::launch_fractional_fragments(src,w.fragments.data(),width,count,stream);
                        }
                    }
                    const unsigned n_chunks=col_chunks->count;
                    for (unsigned c=0; c<n_chunks; ++c) {
                        const unsigned c_col_off=col_chunks->vec_off[c]*4U;
                        const unsigned c_n=(col_chunks->vec_end[c]-col_chunks->vec_off[c])*4U;
                        const auto* c_codes=codes_ptr+std::size_t{c_col_off}*(width/2);
                        const auto* c_scale=scale_ptr+std::size_t{c_col_off}*(width/256)*sizeof(__half);
                        const auto* c_offset=offset_ptr+std::size_t{c_col_off}*(width/256)*sizeof(__half);
                        const unsigned c_wire_off=col_chunks->floats_off[c];
                        const unsigned c_wire=int8_wire ? dist::int8_g256_floats(count*c_n) : (count*c_n/2U);
                        unsigned c_next=effective_next_hint;
                        if (c+1U<n_chunks) {
                            const unsigned next_n=(col_chunks->vec_end[c+1U]-col_chunks->vec_off[c+1U])*4U;
                            c_next=int8_wire ? dist::int8_g256_floats(count*next_n) : (count*next_n/2U);
                        }
                        if (int8_wire) {
                            float* c_dst=dst+std::size_t{count}*c_col_off;
                            weight::launch_fractional_wmma(
                                reinterpret_cast<const unsigned*>(c_codes),
                                reinterpret_cast<const __half*>(c_scale),
                                reinterpret_cast<const __half*>(c_offset),
                                w.fragments.data(),c_dst,width,count,1,false,c_n,stream);
                            dist::pack_int8_g256<<<col_chunks->chunk_grps[c],64,0,stream>>>(
                                c_dst,mapped_->local()+c_wire_off,col_chunks->chunk_grps[c]);
                        } else {
                            weight::launch_fractional_wmma_packed_bf16(
                                reinterpret_cast<const unsigned*>(c_codes),
                                reinterpret_cast<const __half*>(c_scale),
                                reinterpret_cast<const __half*>(c_offset),
                                w.fragments.data(),mapped_->local()+c_wire_off,width,count,1,c_n,stream);
                        }
                        mapped_->record_chunk_ready(stream,c);
                        mapped_->submit_chunk_async(c,c_wire_off,c_wire,c_next);
                    }
                    mapped_->wait_chunks(stream);
                    return;
                }
                if (use_wmma) {
                    if (!reuse) {
                        if (fused_frag) {
                            weight::launch_quantized_fractional_fragments(
                                src,w.fragments.data(),input_.data(),
                                peak_local,peak_remote,width,count,stream);
                        } else {
                            weight::launch_fractional_fragments(src,w.fragments.data(),width,count,stream);
                        }
                    }
                    if (fuse_bf16_wire) {
                        weight::launch_fractional_wmma_packed_bf16(
                            reinterpret_cast<const unsigned*>(codes),reinterpret_cast<const __half*>(scale),
                            reinterpret_cast<const __half*>(offset_ptr),
                            w.fragments.data(),mapped_->local(),width,count,parts,n,stream);
                    } else if (pack_bf16_out) {
                        weight::launch_fractional_wmma_packed_bf16(
                            reinterpret_cast<const unsigned*>(codes),reinterpret_cast<const __half*>(scale),
                            reinterpret_cast<const __half*>(offset_ptr),
                            w.fragments.data(),partial,width,count,parts,n,stream);
                    } else {
                        weight::launch_fractional_wmma(
                            reinterpret_cast<const unsigned*>(codes),reinterpret_cast<const __half*>(scale),
                            reinterpret_cast<const __half*>(offset_ptr),
                            w.fragments.data(),partial,width,count,parts,!distributed,n,stream);
                    }
                } else
#endif
                {
                    if (full) launch.template operator()<false,4>(0,full);
                    if (count>full) launch.template operator()<false,1>(full,count-full);
                }
            }
#if defined(__HIPCC__)
            if (distributed) {
                if (int8_wire) {
                    const unsigned groups=(count*n)/256U;
                    dist::pack_int8_g256<<<groups,64,0,stream>>>(dst,mapped_->local(),groups);
                    mapped_->submit(stream,wire_floats,effective_next_hint);
                    if (!defer_sum)
                        dist::sum_mapped_int8_g256<<<groups,64,0,stream>>>(mapped_->local(),remote,dst,groups);
                } else if (compact_wire) {
                    if (!fuse_bf16_wire)
                        dist::pack_bf16<<<(count*n/2)/256,256,0,stream>>>(dst,mapped_->local());
                    mapped_->submit(stream,count*n/2,effective_next_hint);
                    if (!defer_sum)
                        dist::sum_mapped_bf16<<<(count*n/2)/256,256,0,stream>>>(mapped_->local(),remote,dst);
                } else {
                    mapped_->submit(stream,count*n,effective_next_hint);
                    dist::sum_mapped<<<count*n/256,256,0,stream>>>(partial,remote,dst);
                }
            }
#endif
        };
        float* x=w.x.data();
        float* y=w.y.data();
        auto norm = [&](const std::string& name, bool post=false, bool centered=true, float* peaks=nullptr) {
            auto weights=reinterpret_cast<const unsigned short*>(ptr(name+".weight"));
            op::norm<<<rows,256,0,stream>>>(post?y:x,post?x:y,weights,hidden,
                post?1e-8F:1e-5F,centered,post,1,peaks);
        };
        auto embed_device = [&](unsigned count, bool target) {
            auto embed_name=std::string(root)+"embed_tokens";
            op::embedding<<<dim3(hidden/256,count),256,0,stream>>>(w.command.data()+1,
                ptr(embed_name+(nv?".weight":".weight_packed")),ptr(embed_name+".weight_scale"),
                offsets(embed_name),outer(embed_name),x,hidden);
            if (target && chunk_splice && !chunk_splice->empty()) {
                for (const auto& seg : chunk_splice->segs) {
                    splice_bf16_rows_kernel<<<dim3((hidden+255)/256, seg.rows), 256, 0, stream>>>(
                        x, hidden, chunk_splice->device_rows + seg.src_elem, seg.rows, seg.run_row);
                }
            }
            if (target) op::norm<<<count,256,0,stream>>>(x,x,nullptr,hidden,1e-5F,false,false,1);
        };
        auto assistant_step = [&](bool context) {
            const unsigned count=context?rows:block_;
#if defined(__HIPCC__)
            const bool shard=sharded_draft_;
#else
            constexpr bool shard=false;
#endif
            const unsigned d_heads=shard?16U:32U, d_kv=shard?4U:8U, d_ff=shard?9984U:19968U;
            auto bits = [&](const std::string& key) {
                return reinterpret_cast<const unsigned short*>(packed_draft_->tensor(key).data());
            };
            auto project_draft = [&](const std::string& name, float* src, float* dst, unsigned width,
                                     unsigned n, bool split=false, bool reuse=false
#if defined(__HIPCC__)
                                     , bool pack_bf16_out=false
#endif
                                     ) {
                linear(name,src,dst,width,n,split,true,count,0,reuse,nullptr,false
#if defined(__HIPCC__)
                       ,nullptr,0,pack_bf16_out
#endif
                       );
            };
            auto dense = [&](const std::string& key, float* src, float* dst, unsigned n) {
                if (wmma_ && count%8==0)
                    df::packed::linear<8><<<dim3(n/4,count/8),128,0,stream>>>(bits(key),src,dst,hidden);
                else df::packed::linear<<<dim3(n/4,count),128,0,stream>>>(bits(key),src,dst,hidden);
            };
            auto normalize_draft = [&](const std::string& key, float* src, float* dst, unsigned heads=1) {
                op::norm<<<count*heads,heads==1?256:128,0,stream>>>(src,dst,bits(key+".weight"),
                    heads==1?hidden:128,draft_config_.eps,false,false,1);
            };
            if (context) {
#if defined(__HIPCC__)
                if (shard) {
                    const bool fc_bf16 = fc_compact_bf16(count);
                    if (fc_bf16) {
                        if (wmma_ && !nv) {
                            project_draft("fc",w.taps.data(),mapped_->local(),5*hidden,hidden/2,false,false,true);
                        } else {
                            project_draft("fc",w.taps.data(),y,5*hidden,hidden/2);
                            dist::pack_bf16<<<(count*(hidden/4))/256,256,0,stream>>>(y,mapped_->local());
                        }
                        mapped_->submit(stream,count*(hidden/4));
                        dist::concat_halves_bf16<<<(count*(hidden/4))/256,256,0,stream>>>(
                            mapped_->local(),mapped_->remote(),x,hidden/2,rank_);
                    } else {
                        project_draft("fc",w.taps.data(),mapped_->local(),5*hidden,hidden/2);
                        mapped_->submit(stream,count*(hidden/2));
                        dist::concat_halves<<<count*(hidden/2)/256,256,0,stream>>>(
                            mapped_->local(),mapped_->remote(),x,hidden/2,rank_);
                    }
                } else
#endif
                project_draft("fc",w.taps.data(),x,5*hidden,hidden);
                normalize_draft("hidden_norm",x,y);
            } else {
                embed_device(block_,false);
            }
            constexpr unsigned slots=2048+scratch;
            const bool reuse_draft = (wmma_ && !nv) ||
#ifdef STRIX_PACKED_ROWS_SM120
                (tensor_ && (nv || (!peer_ && count <= w.a8_max_rows)));
#else
                false;
#endif
            for (unsigned l=0; l<5; ++l) {
                auto prefix="layers."+std::to_string(l)+".";
                auto att=prefix+"self_attn.";
                auto conv = [&](const std::string& key, bool post) {
                    if (!post) dense(key+"kernel_projection.weight",y,w.delta.data(),1664);
                    df::packed::filter<<<block_*hidden/256,256,0,stream>>>(
                        {y,bits(key+"base_kernel"),w.delta.data(),w.filtered.data(),hidden,2,16,unsigned(post)},
                        post?x:nullptr);
                };
                float* src=y;
                if (!context) {
                    normalize_draft(prefix+"input_layernorm",x,y);
                    conv(prefix+"attention_conv.",false);
                    src=w.filtered.data();
                    project_draft(att+"q_proj",src,w.q.data(),hidden,d_heads*128);
                    normalize_draft(att+"q_norm",w.q.data(),w.q.data(),d_heads);
                }
                project_draft(att+"k_proj",src,w.k.data(),hidden,d_kv*128,false,!context && reuse_draft);
                project_draft(att+"v_proj",src,w.v.data(),hidden,d_kv*128,false,reuse_draft);
                normalize_draft(att+"k_norm",w.k.data(),w.k.data(),d_kv);
                auto cache=w.draft_cache.data()+std::size_t{l}*slots*(d_kv*256);
                unsigned heads=context?0:d_heads;
                op::store_heads<<<dim3(heads+d_kv,count),64,0,stream>>>(w.q.data(),w.k.data(),w.v.data(),
                    cache,w.command.data(),slots,heads,d_kv,draft_config_.rope_theta,false);
                if (context) continue;
#if defined(__HIPCC__)
                if (wmma_)
                    strix::attn_core::split_decode::split_gate(w.q.data(),nullptr,cache,w.command.data(),slots,2048,
                        d_heads,d_kv,block_,w.fragments.data(),stream,block_);
                else
#endif
#ifdef STRIX_PACKED_ROWS_SM120
                if (tensor_)
                    strix::cuda::core::sm120::split_attention(w.q.data(),nullptr,cache,w.command.data(),
                        slots,2048,d_heads,d_kv,block_,block_,w.partial.data(),stream);
                else
#endif
                op::causal_gate<<<dim3(d_heads,block_),32,0,stream>>>(w.q.data(),nullptr,cache,
                    w.command.data(),slots,2048,d_heads,d_kv,block_);
                project_draft(att+"o_proj",w.q.data(),y,d_heads*128,hidden,shard);
                conv(prefix+"attention_conv.",true);
                normalize_draft(prefix+"post_attention_layernorm",x,y);
                conv(prefix+"mlp_conv.",false);
                project_draft(prefix+"mlp.gate_proj",src,w.gate.data(),hidden,d_ff);
                project_draft(prefix+"mlp.up_proj",src,w.up.data(),hidden,d_ff,false,reuse_draft);
#ifdef STRIX_PACKED_ROWS_SM120
                if (tensor_ && nv) {
                    auto packed_p=reinterpret_cast<unsigned char*>(input_.data());
                    auto blocks_p=packed_p+std::size_t{block_}*d_ff/2;
                    strix::cuda::core::nvfp4::sm120::swiglu_pack_groups<<<(block_*d_ff/2+127)/128,128,0,stream>>>(
                        w.gate.data(),w.up.data(),packed_p,blocks_p,block_*d_ff/2,0x1p-8F);
                    project_draft(prefix+"mlp.down_proj",w.gate.data(),y,d_ff,hidden,shard,true);
                } else if (tensor_ && !nv && !peer_ && block_ <= w.a8_max_rows) {
                    strix::cuda::core::nvfp4::sm120::swiglu_a8_rows(
                        w.gate.data(),w.up.data(),w.a8_row_max.data(),
                        w.a8_q8.data(),w.a8_scales.data(),w.a8_grp_sums.data(),
                        d_ff,block_,stream,true);
                    project_draft(prefix+"mlp.down_proj",w.gate.data(),y,d_ff,hidden,shard,true);
                } else
#endif
                {
                    op::swiglu<<<block_*d_ff/256,256,0,stream>>>(w.gate.data(),w.up.data());
                    project_draft(prefix+"mlp.down_proj",w.gate.data(),y,d_ff,hidden,shard);
                }
                conv(prefix+"mlp_conv.",true);
            }
            if (context) return;
            normalize_draft("norm",x,y);
#if defined(__HIPCC__)
            if (shard) {
                constexpr unsigned vocab_split=101056U;
                const unsigned vocab_base=rank_ ? vocab_split : 0U;
                const unsigned vocab_n=rank_ ? (vocab-vocab_split) : vocab_split;
                linear("lm_head",y,output_.data(),hidden,vocab_n,false,false,block_,vocab_base);
                if (!rank_) dense("candidate_selector.hidden_projection.weight",y,w.selector.data(),256);
                if (wmma_) {
                    df::packed::shortlist<<<dim3(block_-1,df::packed::chunks),256,0,stream>>>(
                        output_.data(),vocab_n,1.F,0.F,w.chunk_ids.data(),w.chunk_scores.data(),nullptr,nullptr,vocab_base);
                    df::packed::shortlist<true><<<block_-1,256,0,stream>>>(w.chunk_scores.data(),
                        df::packed::chunks*16,1,1,w.candidates.data(),w.unary.data(),w.chunk_ids.data(),w.failure.data());
                } else df::packed::shortlist<<<block_-1,256,0,stream>>>(output_.data(),vocab_n,1.F,
                    0.F,w.candidates.data(),w.unary.data(),nullptr,w.failure.data(),vocab_base);
                const unsigned sl_count=(block_-1)*16;
                const unsigned sl_blocks=(sl_count+255U)/256U;
                const unsigned sync_words=(block_+15U)&~15U;
                dist::pack_shortlist<<<sl_blocks,256,0,stream>>>(w.unary.data(),w.candidates.data(),mapped_->local(),sl_count);
                mapped_->submit(stream,sl_count*2,(!selector && !selector_peer) ? sync_words : 0U);
                if (!rank_) {
                    dist::unpack_shortlist<<<sl_blocks,256,0,stream>>>(
                        mapped_->local(),mapped_->remote(),w.chunk_scores.data(),w.chunk_ids.data(),block_-1,16);
                    df::packed::shortlist<true><<<block_-1,256,0,stream>>>(w.chunk_scores.data(),
                        32,1,1,w.candidates.data(),w.unary.data(),w.chunk_ids.data(),w.failure.data());
                }
            } else
#endif
            {
                linear("lm_head",y,output_.data(),hidden,vocab,false,false,block_);
                dense("candidate_selector.hidden_projection.weight",y,w.selector.data(),256);
                // The assistant scores raw head logits before adding the selector correction.
                if (wmma_ || tensor_) {
                    df::packed::shortlist<<<dim3(block_-1,df::packed::chunks),256,0,stream>>>(
                        output_.data(),vocab,1.F,0.F,w.chunk_ids.data(),w.chunk_scores.data());
                    df::packed::shortlist<true><<<block_-1,256,0,stream>>>(w.chunk_scores.data(),
                        df::packed::chunks*16,1,1,w.candidates.data(),w.unary.data(),w.chunk_ids.data(),w.failure.data());
                } else df::packed::shortlist<<<block_-1,256,0,stream>>>(output_.data(),vocab,1.F,
                    0.F,w.candidates.data(),w.unary.data(),nullptr,w.failure.data());
            }
            if (!selector && !selector_peer) {
                if (!rank_) df::packed::select_path<<<1,512,0,stream>>>(w.candidates.data(),w.unary.data(),w.selector.data(),
                    bits("candidate_selector.predecessor_codebook"),bits("candidate_selector.successor_codebook"),
                    w.command.data()+1,block_-1U);
#if defined(__HIPCC__)
                if (shard) {
                    const unsigned sync_words=(block_+15U)&~15U;
                    const unsigned sync_blocks=(sync_words+63U)/64U;
                    dist::pack_u32<<<sync_blocks,64,0,stream>>>(w.command.data()+1,mapped_->local(),block_,sync_words);
                    mapped_->submit(stream,sync_words);
                    if (rank_) dist::unpack_u32<<<sync_blocks,64,0,stream>>>(mapped_->remote(),w.command.data()+1,block_);
                }
#endif
            }
        };
        if (selector || selector_peer) {
            // Export all predecessor-conditioned scores before drawing the first candidate.
            // A greedy predecessor path cannot supply q after a sampled branch.
            auto bits = [&](const char* key) {
                return reinterpret_cast<const unsigned short*>(packed_draft_->tensor(key).data());
            };
            unsigned failure=0;
            const std::size_t sel_ids=std::size_t{block_-1U}*16U;
            const std::size_t sel_edges=std::size_t{block_-1U}*16U*16U;
            df::row_ops::EdgeScores edges{w.unary.data(),w.candidates.data(),w.selector.data()+256,
                bits("candidate_selector.predecessor_codebook"),bits("candidate_selector.successor_codebook"),
                ids.front(),vocab,16,256,0.F,false,w.edges.data(),w.failure.data()};
            auto prepare=[&] {
                assistant_step(false);
                if (!rank_) {
                    df::packed::ResidentEdges resident{edges,w.command.data()+1};
                    gpu::check(core::pointwise::elements(sel_edges,resident,stream),"Muse selector");
                }
            };
#if defined(__HIPCC__)
            if (sharded_draft_) {
                if (!rank_) {
                    Command command{start,block_ | selector_flag,w.capacity,{}};
                    command.tokens[0]=ids.front();
                    peer_->send(std::as_bytes(std::span(&command,1)));
                }
                mapped_->begin_step(stream, std::max(max_wire_floats(block_, true, false), (block_ - 1U) * 32U));
                constexpr unsigned selector_messages=5*2+1;
                if (direct_) {
                    if (mapped_->launch(w.direct_selector,stream,selector_messages,prepare)) ++selector_launches_;
                    else prepare();
                } else prepare();
                if (!rank_) {
                    gpu::copy(selector->ids.data(),w.candidates.data(),sel_ids*sizeof(unsigned),gpu::device_to_host,stream);
                    gpu::copy(selector->edges.data(),w.edges.data(),sel_edges*sizeof(float),gpu::device_to_host,stream);
                    gpu::copy(&failure,w.failure.data(),sizeof(failure),gpu::device_to_host,stream);
                }
                gpu::synchronize(stream);
                mapped_->check();
                if (!rank_ && failure) throw std::runtime_error("invalid Muse selector edge");
                return {};
            }
#endif
            if (w.selector_graph.try_launch_resident(stream,block_,prepare,block_)) ++selector_launches_;
            else prepare();
            gpu::copy(selector->ids.data(),w.candidates.data(),sel_ids*sizeof(unsigned),gpu::device_to_host,stream);
            gpu::copy(selector->edges.data(),w.edges.data(),sel_edges*sizeof(float),gpu::device_to_host,stream);
            gpu::copy(&failure,w.failure.data(),sizeof(failure),gpu::device_to_host,stream);
            gpu::synchronize(stream);
            if (failure) throw std::runtime_error("invalid Muse selector edge");
            return {};
        }
        const bool inline_propose = proposals && (!peer_
#if defined(__HIPCC__)
            || sharded_draft_
#endif
        );
        if (peer_ && !rank_) {
            if (proposals && !inline_propose) {
                auto propose=[&] { assistant_step(false); };
                if (!w.propose.try_launch_resident(stream,block_,propose,block_)) propose();
                gpu::copy(cmd.data()+1,w.command.data()+1,rows*sizeof(unsigned),gpu::device_to_host,stream);
                gpu::synchronize(stream);
            }
            Command command{start,rows | (calibrating ? probe_flag : 0U) | (plain ? plain_flag : 0U)
                | (inline_propose ? propose_flag : 0U),w.capacity,{}};
            if (inline_propose) command.tokens[0]=ids.front();
            else std::copy_n(cmd.data()+1,rows,command.tokens.data());
            peer_->send(std::as_bytes(std::span(&command,1)));
        }
#if defined(__HIPCC__)
        if (mapped_) {
            unsigned max_msg = rows > block_ ? (rows * hidden)
                                             : max_wire_floats(rows, true, !plain && packed_draft_ && sharded_draft_);
            if (inline_propose && sharded_draft_)
                max_msg = std::max(max_msg, std::max(max_wire_floats(block_, true, false), (block_ - 1U) * 32U));
            mapped_->begin_step(stream, max_msg);
        }
#endif
        auto step = [&] {
            if (inline_propose) assistant_step(false);
            unsigned heads=peer_?16:32, kv=peer_?1:2, ff=peer_?9984:19968;
            embed_device(rows,true);

            auto cache=w.kv.data();
            auto cache_q4=w.kv_q4.data();
#if defined(__HIPCC__)
            // An unaligned prefill keeps separate residual norms. Collect peaks
            // in the ordinary pre-norm for the shared Q/K/V/gate and gate/up inputs.
            float* const norm_peaks = wmma_ && !nv && rows >= 16 ? input_.data() : nullptr;
            const bool fuse_norms = norm_peaks && (rows % 16) == 0;
            const auto step_wire = peer_ ? select_wire(rows, hidden, true) : pair::int8_g256_wire::WireFormat::fp32;
            const bool fuse_int8_norm = fuse_norms && step_wire == pair::int8_g256_wire::WireFormat::int8_g256;
            const bool fuse_bf16_norm = fuse_norms && step_wire == pair::int8_g256_wire::WireFormat::bf16;
            dist::ColChunks col_chunks{};
            if ((fuse_int8_norm || fuse_bf16_norm) && direct_ && !mapped_->is_recording() &&
                rows >= 128U && (rows % 128U) == 0U && ar_chunks_ >= 2U && hidden == 6656U) {
                col_chunks = build_col_chunks(rows, ar_chunks_, fuse_int8_norm);
            }
            const dist::ColChunks* col_ptr = col_chunks.count ? &col_chunks : nullptr;
            if (fuse_norms) norm(std::string(root)+"layers.0.input_layernorm",false,true,input_.data());
#elif defined(STRIX_PACKED_ROWS_SM120)
            const bool cuda_fuse_a8 = tensor_ && !nv && !peer_ && rows <= w.a8_max_rows;
            const bool cuda_fuse_nv_pack = tensor_ && nv && !peer_ && rows > 64U;
            const bool cuda_fuse_nv_swiglu = tensor_ && nv && !peer_;
            const bool fuse_norms = tensor_ && !peer_;
            auto* packed_in = reinterpret_cast<unsigned char*>(input_.data());
            auto* blocks_in_h = packed_in + std::size_t{rows} * hidden / 2;
            auto* blocks_in_ff = packed_in + std::size_t{rows} * ff / 2;
            if (cuda_fuse_a8) {
                strix::cuda::core::nvfp4::sm120::norm_a8_rows(
                    x, y, reinterpret_cast<const unsigned short*>(ptr(std::string(root)+"layers.0.input_layernorm.weight")),
                    w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(), hidden, 1e-5F, rows, stream);
            } else if (cuda_fuse_nv_pack) {
                strix::cuda::core::nvfp4::sm120::norm_pack_groups<<<rows,256,0,stream>>>(
                    x, reinterpret_cast<const unsigned short*>(ptr(std::string(root)+"layers.0.input_layernorm.weight")),
                    hidden, 1e-5F, packed_in, blocks_in_h, 0x1p-8F);
            } else if (fuse_norms) {
                norm(std::string(root)+"layers.0.input_layernorm");
            }
#else
            constexpr bool fuse_norms = false;
#endif
#if !defined(__HIPCC__)
            float* const norm_peaks = nullptr;
#endif
            for (unsigned l=0; l<52; ++l) {
                const auto& layer=plan_.layers[l];
                const auto prefix=std::string(root)+"layers."+std::to_string(l)+".";
                const auto att=prefix+"self_attn.";
                if (!fuse_norms) norm(prefix+"input_layernorm",false,true,norm_peaks);
                const bool q_prepacked =
#if defined(STRIX_PACKED_ROWS_SM120)
                    cuda_fuse_a8 || cuda_fuse_nv_pack;
#else
                    false;
#endif
                linear(att+"q_proj",y,w.q.data(),hidden,heads*128,false,false,0,0,q_prepacked,norm_peaks);
                // All four projections consume the same normalized rows.
                // Tensor FP4 uses the same dynamic unit outside the MLP.
                const bool reuse=(tensor_ && !peer_) || (wmma_ && !nv);
                linear(att+"k_proj",y,w.k.data(),hidden,kv*128,false,false,0,0,reuse);
                linear(att+"v_proj",y,w.v.data(),hidden,kv*128,false,false,0,0,reuse);
                linear(att+"gate_proj",y,w.gate.data(),hidden,heads*128,false,false,0,0,reuse);
                op::norm<<<rows*heads,128,0,stream>>>(w.q.data(),w.q.data(),nullptr,128,1e-5F,false,false,3.87F);
                op::norm<<<rows*kv,128,0,stream>>>(w.k.data(),w.k.data(),nullptr,128,1e-5F,false,false,1);
                unsigned capacity=layer.window ? layer.window+scratch : w.capacity;
                if (w.kv4_pack && !nv && !layer.window) {
                    op::store_heads<<<dim3(heads+kv,rows),64,0,stream>>>(w.q.data(),w.k.data(),w.v.data(),
                        cache_q4,w.command.data(),capacity,heads,kv,layer.theta);
#if defined(__HIPCC__)
                    if (wmma_ && rows<=block_)
                        strix::attn_core::split_decode::split_gate(w.q.data(),w.gate.data(),cache_q4,w.command.data(),capacity,
                            layer.window,heads,kv,rows,w.fragments.data(),stream,0,causal_reuse_,causal_adaptive_);
                    else if (wide_ && rows>=16 && rows%16==0)
                        op::causal_gate<4,4><<<dim3(heads,rows/16),128,0,stream>>>(w.q.data(),w.gate.data(),
                            cache_q4,w.command.data(),capacity,layer.window,heads,kv);
                    else
#endif
                    op::causal_gate<<<dim3(heads,rows),32,0,stream>>>(w.q.data(),w.gate.data(),
                        cache_q4,w.command.data(),capacity,layer.window,heads,kv);
                    cache_q4+=std::size_t{capacity}*16ULL;
                } else {
                    op::store_heads<<<dim3(heads+kv,rows),64,0,stream>>>(w.q.data(),w.k.data(),w.v.data(),
                        cache,w.command.data(),capacity,heads,kv,layer.theta,!nv && !layer.window);
#if defined(__HIPCC__)
                    // Fragment storage is idle between projection launches.
                    if (wmma_ && rows<=block_)
                        strix::attn_core::split_decode::split_gate(w.q.data(),w.gate.data(),cache,w.command.data(),capacity,
                            layer.window,heads,kv,rows,w.fragments.data(),stream,0,causal_reuse_,causal_adaptive_);
                    else if (wmma_ && wide_ && rows>=16)
                        op::causal_gate_wmma<<<dim3(heads,(rows+63)/64),128,0,stream>>>(w.q.data(),w.gate.data(),
                            cache,w.command.data(),capacity,layer.window,heads,kv,rows);
                    else if (wide_ && rows>=16 && rows%16==0)
                        op::causal_gate<4,4><<<dim3(heads,rows/16),128,0,stream>>>(w.q.data(),w.gate.data(),
                            cache,w.command.data(),capacity,layer.window,heads,kv);
                    else
#endif
#ifdef STRIX_PACKED_ROWS_SM120
                    if (tensor_ && rows<=block_)
                        strix::cuda::core::sm120::split_attention(w.q.data(),w.gate.data(),cache,w.command.data(),
                            capacity,layer.window,heads,kv,rows,0,w.partial.data(),stream);
                    else if (tensor_ && wide_ && rows>=256)
                        gpu::check(strix::cuda::core::sm120::launch_gqa_fa_wide(
                            w.q.data(),w.gate.data(),cache,w.command.data(),
                            capacity,layer.window,heads,kv,rows,stream), "gqa_fa_wide");
                    else if (tensor_ && wide_ && rows>=64)
                        strix::cuda::core::sm120::tensor_attention<<<dim3(heads,(rows+63)/64),128,0,stream>>>(
                            w.q.data(),w.gate.data(),cache,w.command.data(),capacity,layer.window,heads,kv,rows);
                    else if (wide_ && rows>=64)
                        strix::cuda::core::sm120::causal_rows<<<dim3(heads,(rows+15)/16),256,0,stream>>>(
                            w.q.data(),w.gate.data(),cache,w.command.data(),capacity,layer.window,heads,kv,rows);
                    else
#endif
                    op::causal_gate<<<dim3(heads,rows),32,0,stream>>>(w.q.data(),w.gate.data(),
                        cache,w.command.data(),capacity,layer.window,heads,kv);
                    cache+=capacity*512;
                }
#if defined(__HIPCC__)
                const bool use_iu4a4_mlp = !mlp_images_.empty() && !proposals && rows>block_;
                const bool use_iu4a4_down = !mlp_down_images_.empty() && !proposals && rows>block_;
                float* const ffn_peaks = use_iu4a4_mlp ? nullptr : input_.data();
#else
                constexpr bool use_iu4a4_mlp = false;
#endif
#if defined(__HIPCC__)
                const unsigned o_next_hint = (peer_ && use_iu4a4_down)
                    ? down_first_wire_floats(rows,step_wire,col_ptr) : rows;
                linear(att+"o_proj",w.q.data(),y,heads*128,hidden,true,false,0,0,false,nullptr,
                       fuse_int8_norm || fuse_bf16_norm, col_ptr, o_next_hint);
                if (fuse_int8_norm) {
                    if (col_ptr) {
                        dist::sum_mapped_int8_cols_norm_residual_prenorm<<<rows,256,0,stream>>>(
                            mapped_->local(),mapped_->remote(),col_chunks,
                            x,y,
                            reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                            reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                            hidden,1e-8F,1e-5F,ffn_peaks);
                    } else {
                        dist::sum_mapped_int8_norm_residual_prenorm<<<rows,256,0,stream>>>(
                            mapped_->local(),mapped_->remote(),(rows*hidden)/256U,
                            x,y,
                            reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                            reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                            hidden,1e-8F,1e-5F,ffn_peaks);
                    }
                } else if (fuse_bf16_norm) {
                    dist::sum_mapped_bf16_cols_norm_residual_prenorm<<<rows,256,0,stream>>>(
                        mapped_->local(),mapped_->remote(),col_chunks,
                        x,y,
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                        hidden,1e-8F,1e-5F,ffn_peaks);
                } else
#else
                linear(att+"o_proj",w.q.data(),y,heads*128,hidden,true,false,0,0,false,nullptr,false);
#endif
#if defined(STRIX_PACKED_ROWS_SM120)
                if (cuda_fuse_a8) {
                    strix::cuda::core::nvfp4::sm120::norm_residual_prenorm_a8_rows(
                        y, x,
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                        w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(),
                        hidden, 1e-8F, 1e-5F, rows, stream, w.a8_row_max.data());
                } else if (cuda_fuse_nv_pack) {
                    strix::cuda::core::nvfp4::sm120::norm_residual_prenorm_pack_groups<<<rows,256,0,stream>>>(
                        y, x,
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                        hidden, 1e-8F, 1e-5F, packed_in, blocks_in_h, scales_.at(prefix+"mlp.gate_proj.input_scale"));
                } else if (fuse_norms) {
                    op::norm_residual_prenorm<<<rows,256,0,stream>>>(
                        y, x,
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                        hidden, 1e-8F, 1e-5F, nullptr);
                } else
#elif defined(__HIPCC__)
                if (fuse_norms) {
                    op::norm_residual_prenorm<<<rows,256,0,stream>>>(
                        y,x,
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                        hidden,1e-8F,1e-5F,ffn_peaks);
                } else
#endif
                {
                    norm(prefix+"post_attention_layernorm",true);
                    norm(prefix+"pre_feedforward_layernorm",false,true,use_iu4a4_mlp ? nullptr : norm_peaks);
                }
#if defined(__HIPCC__)
                if (use_iu4a4_mlp) {
                    project_mlp_pair(l,rows,ff);
                } else
#endif
                {
                    const bool reuse_mlp = reuse && (!nv || scales_.at(prefix+"mlp.gate_proj.input_scale") == scales_.at(prefix+"mlp.up_proj.input_scale"));
                    linear(prefix+"mlp.gate_proj",y,w.gate.data(),hidden,ff,false,false,0,0,q_prepacked,norm_peaks);
                    linear(prefix+"mlp.up_proj",y,w.up.data(),hidden,ff,false,false,0,0,reuse_mlp);
                }
#if defined(__HIPCC__)
                if (use_iu4a4_down) {
                    project_mlp_down(l,rows,ff,fuse_int8_norm || fuse_bf16_norm,col_ptr,
                                     (l + 1U < 52U) ? rows : 0U, true);
                } else if (fuse_norms) {
                    float* peak_dst = (peer_ && !local_peaks_) ? mapped_->local() : input_.data();
                    op::swiglu_peak<<<rows,256,0,stream>>>(w.gate.data(),w.up.data(),peak_dst,ff);
                    linear(prefix+"mlp.down_proj",w.gate.data(),y,ff,hidden,true,false,0,0,false,peak_dst,
                           fuse_int8_norm || fuse_bf16_norm, col_ptr, (l + 1U < 52U) ? rows : 0U);
                } else
#elif defined(STRIX_PACKED_ROWS_SM120)
                if (cuda_fuse_a8) {
                    strix::cuda::core::nvfp4::sm120::swiglu_a8_rows(
                        w.gate.data(), w.up.data(), w.a8_row_max.data(),
                        w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(),
                        ff, rows, stream, false);
                    linear(prefix+"mlp.down_proj",w.gate.data(),y,ff,hidden,true,false,0,0,true);
                } else if (cuda_fuse_nv_swiglu) {
                    strix::cuda::core::nvfp4::sm120::swiglu_pack_groups<<<(rows*ff/2+127)/128,128,0,stream>>>(
                        w.gate.data(), w.up.data(), packed_in, blocks_in_ff, rows*ff/2,
                        scales_.at(prefix+"mlp.down_proj.input_scale"));
                    linear(prefix+"mlp.down_proj",w.gate.data(),y,ff,hidden,true,false,0,0,true);
                } else
#endif
                {
                    op::swiglu<<<rows*ff/256,256,0,stream>>>(w.gate.data(),w.up.data());
                    linear(prefix+"mlp.down_proj",w.gate.data(),y,ff,hidden,true);
                }
#if defined(__HIPCC__)
                if (fuse_int8_norm) {
                    const unsigned short* w_next = (l + 1U < 52U)
                        ? reinterpret_cast<const unsigned short*>(ptr(std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight"))
                        : nullptr;
                    if (col_ptr) {
                        dist::sum_mapped_int8_cols_norm_residual_prenorm<<<rows,256,0,stream>>>(
                            mapped_->local(),mapped_->remote(),col_chunks,
                            x,y,
                            reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                            w_next,
                            hidden,1e-8F,1e-5F,w_next?input_.data():nullptr);
                    } else {
                        dist::sum_mapped_int8_norm_residual_prenorm<<<rows,256,0,stream>>>(
                            mapped_->local(),mapped_->remote(),(rows*hidden)/256U,
                            x,y,
                            reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                            w_next,
                            hidden,1e-8F,1e-5F,w_next?input_.data():nullptr);
                    }
                } else if (fuse_bf16_norm) {
                    const unsigned short* w_next = (l + 1U < 52U)
                        ? reinterpret_cast<const unsigned short*>(ptr(std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight"))
                        : nullptr;
                    dist::sum_mapped_bf16_cols_norm_residual_prenorm<<<rows,256,0,stream>>>(
                        mapped_->local(),mapped_->remote(),col_chunks,
                        x,y,
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                        w_next,
                        hidden,1e-8F,1e-5F,w_next?input_.data():nullptr);
                } else if (fuse_norms && l + 1U < 52U) {
                    const auto next_in=std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight";
                    op::norm_residual_prenorm<<<rows,256,0,stream>>>(
                        y,x,
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(next_in)),
                        hidden,1e-8F,1e-5F,input_.data());
                } else
#elif defined(STRIX_PACKED_ROWS_SM120)
                if (cuda_fuse_a8 && l + 1U < 52U) {
                    const auto next_in=std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight";
                    strix::cuda::core::nvfp4::sm120::norm_residual_prenorm_a8_rows(
                        y, x,
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(next_in)),
                        w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(),
                        hidden, 1e-8F, 1e-5F, rows, stream);
                } else if (cuda_fuse_nv_pack && l + 1U < 52U) {
                    const auto next_in=std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight";
                    strix::cuda::core::nvfp4::sm120::norm_residual_prenorm_pack_groups<<<rows,256,0,stream>>>(
                        y, x,
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(next_in)),
                        hidden, 1e-8F, 1e-5F, packed_in, blocks_in_h, 0x1p-8F);
                } else if (fuse_norms && l + 1U < 52U) {
                    const auto next_in=std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight";
                    op::norm_residual_prenorm<<<rows,256,0,stream>>>(
                        y, x,
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(next_in)),
                        hidden, 1e-8F, 1e-5F, nullptr);
                } else
#endif
                {
                    norm(prefix+"post_feedforward_layernorm",true);
                }
                if (!plain && packed_draft_ && l%12==1)
                    op::store_tap<<<dim3((hidden+255)/256,rows),256,0,stream>>>(
                        w.taps.data()+(l/12)*hidden,x,hidden,5*hidden);
            }
            if (!rank_ && !body) {
                const unsigned heads_out=rows>block_ ? 1U : rows;
#if defined(__HIPCC__)
                if (rows>block_) {
                    const auto last = std::size_t{rows-1}*hidden;
                    auto weights = reinterpret_cast<const unsigned short*>(ptr(std::string(root)+"norm.weight"));
                    op::norm<<<1,256,0,stream>>>(x+last,y+last,weights,hidden,1e-5F,false,false,1);
                } else
#endif
                norm(std::string(root)+"norm",false,false);
                linear("lm_head",y+(rows-heads_out)*hidden,output_.data(),hidden,vocab,false,false,heads_out);
                op::capped_argmax<<<heads_out,256,0,stream>>>(output_.data(),vocab,plan_.multiplier,plan_.cap,w.result.data());
                if (proposals) df::packed::verify_prefix<<<1,1,0,stream>>>(
                    w.command.data()+2,w.result.data(),rows,w.stops.data());
            }
            if (!plain && packed_draft_) assistant_step(true);
        };
        bool launched=false;
        const bool has_splice = chunk_splice && !chunk_splice->empty();
        if (!has_splice && (rows==1 || rows==block_ || (direct_ && rows==4))) {
#if defined(__HIPCC__)
            if (direct_) {
                // Both ranks must replay the same widths even though only the
                // owner performs verification and prefix selection.
                auto& graph=plain ? w.direct_plain : rows==4 ? (proposals?w.direct_spec_four:w.direct_four)
                                    : (proposals?w.direct_speculative:rows==1?w.direct_single:w.direct_verify);
                const unsigned messages=52U*2U*dist::MappedReduction::projection_exchanges(!local_peaks_)
                    +(!plain && sharded_draft_ ? 1U : 0U)
                    +(inline_propose && sharded_draft_ ? (5U*2U+2U) : 0U);
                launched=mapped_->launch(graph,stream,messages,step);
            }
            else
#endif
            if (!peer_)
                launched=(plain?w.plain:proposals?w.speculative:rows==1?w.single:w.verify).try_launch_resident(stream,rows,step,block_);
        }
#ifdef STRIX_PACKED_ROWS_SM120
        if (!has_splice && !peer_ && !proposals && tensor_ && rows==prompt_tile)
            launched=w.library_prompt.try_launch(stream,step);
        else
#endif
#if defined(__HIPCC__)
        if (!has_splice && !peer_ && !proposals && (rows==4 || rows==prefill_tile_))
            launched=(rows==4?w.verify_four:body?w.prompt_body_graph:w.prompt_graph)
                .try_launch_resident(stream,rows,step,rows);
#else
        if (!has_splice && !peer_ && !proposals && (rows==4 || rows==256))
            launched=(rows==4?w.verify_four:w.prompt_graph).try_launch_resident(stream,rows,step,rows);
#endif
#ifdef STRIX_PACKED_ROWS_SM120
        if (!has_splice && !peer_ && rows>1 && rows<block_ && (proposals || rows!=4)) {
            auto& graph=proposals?w.partial_speculative[rows]:w.partial_verify[rows];
            launched=graph.try_launch_resident(stream,rows,step,block_);
        }
#endif
        if (launched && rows>block_) ++prompt_launches_;
        if (launched) ++graph_launches_;
        else step();
        // A single rank or GPU-direct TP2 owner queues body tiles on the terminal tile's stream.
        // Host-UMA TP2 still fences each tile so host callbacks do not race the next Command on peer_.
        if (body && (!peer_ || direct_)) {
#if defined(__HIPCC__)
            if (mapped_) mapped_->check();
#endif
            return {};
        }
        if (!rank_ && !body) gpu::copy(result.data(),w.result.data(),result.size()*sizeof(unsigned),gpu::device_to_host,stream);
        gpu::synchronize(stream);
#if defined(__HIPCC__)
        if (mapped_) mapped_->check();
#endif
        if (rank_) return {};
        if (proposals) {
            unsigned kept=result.back();
            if (!kept || kept>rows) throw std::runtime_error("invalid device commit");
            result.resize(kept);
        }
        return result;
    }

    Tokens forward(std::span<const std::uint32_t> ids, unsigned start,
                   const DeviceSplice* chunk_splice=nullptr) {
        const unsigned rows = static_cast<unsigned>(ids.size());
        if (device_target_) return resident_forward(ids,start,false,nullptr,false,false,false,chunk_splice);
        if (chunk_splice && !chunk_splice->empty())
            throw std::invalid_argument("Muse image splice requires --device-target");
        if (peer_ && !rank_) {
            Command command{start,rows,0,{}};
            std::copy(ids.begin(),ids.end(),command.tokens.begin());
            peer_->send(std::as_bytes(std::span(&command,1)));
        }
        const unsigned qw = peer_ ? 2048 : 4096, kw = peer_ ? 128 : 256;
        Vec x(std::size_t{rows}*hidden);
        for (unsigned r=0; r<rows; ++r) {
            auto row=std::span<float>(x).subspan(std::size_t{r}*hidden,hidden);
            embed(ids[r],row);
            rms(row,1e-5F);
        }
        if (draft_) taps_.resize(std::size_t{rows}*5*hidden);
        for (unsigned l=0; l<52; ++l) {
            const auto& layer = plan_.layers[l];
            auto& cache = cache_[l];
            cache.width = kw;
            cache.prepare(layer.window,start+rows,rows);
            const auto prefix = std::string(root)+"layers."+std::to_string(l)+".";
            const auto att = prefix+"self_attn.";
            Vec y = x;
            normalize(y,prefix+"input_layernorm");
            auto projections = group({att+"q_proj",att+"k_proj",att+"v_proj",att+"gate_proj"},std::move(y),rows);
            auto& q = projections[0];
            auto& k = projections[1];
            auto& v = projections[2];
            const auto& gate = projections[3];
            for (auto* values : {&q,&k})
                for (std::size_t i=0; i<values->size(); i+=128)
                    rms(std::span<float>(*values).subspan(i,128),1e-5F);
            for (auto& f : q) f = fp::bf16_round(f*3.87F);
            if (!plan_.nvfp4 && !layer.window) {
                for (auto* values : {&k,&v})
                    for (std::size_t i=0; i<values->size(); i+=32) {
                        auto group = std::span<float,32>(values->data()+i,32);
                        auto encoded = weight::FractionalKV::encode(group);
                        for (unsigned j=0; j<32; ++j) group[j] = encoded.decode(j);
                    }
            }
            Vec out(q.size());
            for (unsigned r=0; r<rows; ++r)
                layer.reference_row(start+r,std::span<float>(q).subspan(std::size_t{r}*qw,qw),
                    std::span<float>(k).subspan(std::size_t{r}*kw,kw),std::span<float>(v).subspan(std::size_t{r}*kw,kw),
                    std::span<const float>(gate).subspan(std::size_t{r}*qw,qw),cache.keys,cache.values,
                    std::span<float>(out).subspan(std::size_t{r}*qw,qw));
            for (auto& f : out) f = fp::bf16_round(f);
            y = project(att+"o_proj",std::move(out),rows);
            normalize(y,prefix+"post_attention_layernorm",true);
            for (std::size_t i=0; i<x.size(); ++i) x[i] = fp::bf16_round(x[i]+y[i]);
            y = x;
            normalize(y,prefix+"pre_feedforward_layernorm");
            auto mlp = group({prefix+"mlp.gate_proj",prefix+"mlp.up_proj"},std::move(y),rows);
            auto& g = mlp[0];
            const auto& up = mlp[1];
            for (std::size_t i=0; i<g.size(); ++i) g[i] = fp::bf16_round(gated(g[i],g[i])*up[i]);
            y = project(prefix+"mlp.down_proj",std::move(g),rows);
            normalize(y,prefix+"post_feedforward_layernorm",true);
            for (std::size_t i=0; i<x.size(); ++i) x[i] = fp::bf16_round(x[i]+y[i]);
            if (draft_ && l%12==1)
                for (unsigned r=0; r<rows; ++r)
                    std::copy_n(x.data()+std::size_t{r}*hidden,hidden,taps_.data()+(std::size_t{5}*r+l/12)*hidden);
        }
        if (rank_) return {};
        normalize(x,std::string(root)+"norm",false,false);
        Vec logits(std::size_t{rows}*vocab);
        head(x,rows,logits);
        for (auto& value : logits) value=plan_.logit(value);
        Tokens selected;
        for (unsigned r=0; r<rows; ++r) {
            auto begin = logits.begin()+static_cast<std::ptrdiff_t>(std::size_t{r}*vocab);
            selected.push_back(static_cast<unsigned>(std::max_element(begin,begin+vocab)-begin));
        }
        return selected;
    }

public:
    Engine(const std::filesystem::path& target, const std::filesystem::path& draft,
           dist::Transport* peer, unsigned rank, bool device_target, dist::DeviceExchange* direct, bool adaptive, bool wide, std::optional<WindowPrices> prices, bool tensor, bool turbo = false)
        : peer_(peer), rank_(rank), plan_(inspect(target)),
          owner_(std::make_shared<Resident>(target_checkpoint(target,plan_),peer ? std::optional<unsigned>{rank} : std::nullopt)), model_(*owner_) {
        device_target_=device_target;
        adaptive_=adaptive;
        prices_=prices.value_or(packed_prices());
        wide_=wide;
#if defined(__HIPCC__)
        if (peer_ && device_target && !plan_.nvfp4)
            decode_wire_ = pair::int8_g256_wire::decode_compact_wire_mode();
        if (device_target && !plan_.nvfp4 && envcfg::flag("STRIX_FRACTIONAL_WMMA",false,EnvFlagMatch::exact) &&
            !envcfg::flag("STRIX_PREFILL_EXACT_FP16",false)) {
            int device;
            hipDeviceProp_t prop{};
            wmma_=hipGetDevice(&device)==hipSuccess && hipGetDeviceProperties(&prop,device)==hipSuccess &&
                std::string_view(prop.gcnArchName).starts_with("gfx1151");
        }
#if defined(__HIPCC__)
        bool want_mlp_iu4a4 = false;
        bool want_mlp_down_iu4a4 = false;
        local_peaks_ = peer && device_target && !plan_.nvfp4 && dist::tp2_local_peaks_enabled();
#endif
        if (wmma_) {
#if defined(__HIPCC__)
            causal_reuse_ = envcfg::flag("STRIX_MUSE_CAUSAL_REUSE",false,EnvFlagMatch::exact);
            causal_adaptive_ = envcfg::flag("STRIX_MUSE_CAUSAL_ADAPTIVE",false,EnvFlagMatch::exact);
            want_mlp_iu4a4 = wide_ && envcfg::flag("STRIX_MUSE_MLP_IU4A4",false,EnvFlagMatch::exact);
            want_mlp_down_iu4a4 = wide_ && envcfg::flag("STRIX_MUSE_MLP_DOWN_IU4A4",false,EnvFlagMatch::exact);
#endif
            prefill_tile_ = 512U;
            aligned_body_ = envcfg::flag("STRIX_MUSE_PREFILL_ALIGNED_BODY", false, EnvFlagMatch::exact);
            if (const char* env = envcfg::lookup_unrecorded("STRIX_MUSE_PREFILL_TILE")) {
                const unsigned v = static_cast<unsigned>(std::strtoul(env, nullptr, 10));
                if (v == 256U || v == 512U || v == 1024U) prefill_tile_ = v;
            }
            int8_wire_ = envcfg::flag("STRIX_TP2_WIRE_INT8", turbo, EnvFlagMatch::exact);
        }
#endif
        tensor_=tensor;
        (void)turbo;
        block_=static_cast<unsigned>(envcfg::number<int>("STRIX_DFLASH_BLOCK",16,4,static_cast<int>(max_block)));
        kv4_pack_=envcfg::strict_flag("STRIX_MUSE_KV4_PACK",false) && !plan_.nvfp4;
        direct_=direct!=nullptr;
#if defined(__HIPCC__) && defined(__linux__)
        // Keep measured rounds local to the deployment. Explicit --window-ms
        // takes precedence, and other transports retain the fallback.
        if (wmma_ && adaptive_ && !prices && (!peer_ || direct_)) {
            std::error_code ec;
            auto exe=std::filesystem::read_symlink("/proc/self/exe",ec);
            if (!ec) {
                auto path=exe.parent_path()/(peer_ ? "muse-gfx1151-wmma-usb4gpu.ms" : "muse-gfx1151-wmma.ms");
                if (std::filesystem::exists(path)) prices_=read_window_prices(path);
            }
        }
#endif
        if (peer_) {
#if defined(__HIPCC__)
            if (device_target_) mapped_=std::make_unique<dist::MappedReduction>(*peer_,rank_,(wide_?scratch:block_)*hidden,direct);
#else
            if (device_target_) throw std::invalid_argument("device TP2 requires HIP UMA");
#endif
            if (plan_.nvfp4) throw std::invalid_argument("TP2 reference requires INT4");
            reduction_ = std::make_unique<RowReduction>(*peer_,rank_);
        }
        for (const auto& [name,file] : plan_.tensors) {
            if (!peer_ && !plan_.nvfp4 && (name.find(".o_proj.")!=name.npos || name.find(".down_proj.")!=name.npos))
                model_.split_columns(name,hidden);
            if (name.ends_with("norm.weight")) norms_[name] = plain(model_,name);
            if (name.ends_with(".input_scale") || name.ends_with(".weight_scale_2")) {
                const float f = read<float>(model_,name)[0];
                if (!(f>0 && std::isfinite(f))) throw std::invalid_argument("invalid scale "+name);
                scales_[name] = f;
            }
        }
        if (peer_ && device_target_) {
            unsigned want = ((!draft.empty() && !plan_.nvfp4) ? 1U : 0U) | (block_ << 8U), peer_want = 0;
#if defined(__HIPCC__)
            if (int8_wire_) want |= 2U;
            if (want_mlp_iu4a4) want |= 4U;
            want |= pair::int8_g256_wire::encode_decode_compact_wire(decode_wire_) << 3U;
            if (local_peaks_) want |= 32U;
            if (want_mlp_down_iu4a4) want |= 64U;
            if (causal_reuse_) want |= 128U;
            if (causal_adaptive_) want |= 1U << 16U;
            ar_chunks_ = static_cast<unsigned>(envcfg::number<int>("STRIX_TP2_AR_CHUNKS", int8_wire_ ? 3 : 4, 1, 5));
            want |= ar_chunks_ << 17U;
#endif
            peer_->exchange(std::as_bytes(std::span(&want,1)),std::as_writable_bytes(std::span(&peer_want,1)));
            sharded_draft_ = (want & 1U) && (peer_want & 1U);
            if (const unsigned peer_block = (peer_want >> 8U) & 0xFFU; peer_block >= 4U && peer_block <= max_block)
                block_ = std::min(block_, peer_block);
#if defined(__HIPCC__)
            int8_wire_ = (want & 2U) && (peer_want & 2U);
            want_mlp_iu4a4 = (want & 4U) && (peer_want & 4U);
            decode_wire_ = pair::int8_g256_wire::negotiate_decode_compact_wire(
                decode_wire_, pair::int8_g256_wire::decode_decode_compact_wire((peer_want >> 3U) & 3U));
            causal_reuse_ = causal_reuse_ && (peer_want & 128U);
            causal_adaptive_ = causal_adaptive_ && (peer_want & (1U << 16U));
            local_peaks_ = (want & 32U) && (peer_want & 32U);
            want_mlp_down_iu4a4 = (want & 64U) && (peer_want & 64U);
            const unsigned peer_chunks = (peer_want >> 17U) & 7U;
            if (peer_chunks < 1U || peer_chunks > 5U)
                throw std::runtime_error("invalid peer all-reduce chunk count");
            ar_chunks_ = std::min(ar_chunks_, peer_chunks);
#endif
        }
#if defined(__HIPCC__)
        if (want_mlp_iu4a4) prepare_mlp_images();
        if (want_mlp_down_iu4a4) prepare_mlp_down_images();
#endif
        if ((!rank_ && !draft.empty()) || sharded_draft_) {
            const auto config = assistant(draft,plan_.nvfp4);
            if (device_target_) {
                draft_config_=config;
                packed_draft_=std::make_shared<Resident>(draft_checkpoint(draft,plan_.nvfp4),
                    sharded_draft_ ? std::optional<unsigned>{rank_} : std::nullopt);
                if (plan_.nvfp4)
                    for (const auto& entry : df::inventory(config)) {
                        auto name=entry.first;
                        if (name!="fc.weight" && !name.ends_with("_proj.weight")) continue;
                        name+="_scale_2";
                        float f=read<float>(*packed_draft_,name)[0];
                        if (!(f>0 && std::isfinite(f))) throw std::invalid_argument("invalid draft scale "+name);
                        draft_scales_[name]=f;
                    }
#ifdef STRIX_PACKED_ROWS_SM120
                prepare_prompt();
#endif
                return;
            }
            Resident packed(draft_checkpoint(draft,plan_.nvfp4));
            shared_draft_ = std::make_shared<DraftWeights>(packed,config,plan_.nvfp4);
            draft_ = std::make_unique<df::Drafter>(config,std::make_unique<DraftView>(*shared_draft_),*this);
        }
#ifdef STRIX_PACKED_ROWS_SM120
        prepare_prompt();
#endif
    }

    explicit Engine(const Engine& first)
        : peer_(nullptr), rank_(0), plan_(first.plan_), owner_(first.owner_), model_(*owner_),
          shared_draft_(first.shared_draft_), norms_(first.norms_), scales_(first.scales_) {
        device_target_=first.device_target_;
        adaptive_=first.adaptive_;
        prices_=first.prices_;
        wide_=first.wide_;
        wmma_=first.wmma_;
        causal_reuse_=first.causal_reuse_;
        causal_adaptive_=first.causal_adaptive_;
#if defined(__HIPCC__)
        mlp_images_=first.mlp_images_;
        mlp_down_images_=first.mlp_down_images_;
        prefill_tile_=first.prefill_tile_;
        aligned_body_=first.aligned_body_;
        int8_wire_=first.int8_wire_;
        decode_wire_=first.decode_wire_;
        local_peaks_=first.local_peaks_;
        ar_chunks_=first.ar_chunks_;
#endif
        tensor_=first.tensor_;
        block_=first.block_;
        packed_draft_=first.packed_draft_;
        draft_config_=first.draft_config_;
        draft_scales_=first.draft_scales_;
        if (first.peer_) throw std::invalid_argument("TP2 reference supports one slot");
#ifdef STRIX_PACKED_ROWS_SM120
        prepare_prompt();
#endif
        if (first.draft_) draft_ = std::make_unique<df::Drafter>(first.draft_->config(),
            std::make_unique<DraftView>(*shared_draft_),*this);
    }

    void follow() {
        if (!peer_ || rank_!=1) throw std::logic_error("expected rank 1");
        unsigned start = 0, rows = 0;
        for (;;) {
            Command cmd{};
            peer_->receive(std::as_writable_bytes(std::span(&cmd,1)));
            if ((cmd.rows & cohort_flag)!=0) {
                const bool is_prepare=(cmd.rows & cohort_prepare_flag)!=0;
                const bool is_prefill=(cmd.rows & cohort_prefill_flag)!=0;
                const bool is_step=(cmd.rows & cohort_step_flag)!=0;
                const bool is_propose=(cmd.rows & cohort_propose_flag)!=0;
                const bool is_last=(cmd.rows & plain_flag)!=0;
                const unsigned n=cmd.rows & ~all_flags;
                if (!device_target_) throw std::runtime_error("mismatched Muse TP2 cohort mode");
                if (is_prepare) {
                    prepare_slots_impl(cmd.start, cmd.capacity);
                } else if (is_prefill) {
                    if (!work_ || cmd.start>=work_->num_slots || !n || n>scratch || cmd.capacity+n>work_->capacity)
                        throw std::runtime_error("invalid Muse TP2 cohort prefill");
                    std::vector<unsigned> pcmd(n+1);
                    std::vector<strix::exec::dense_step::RowPos> rpos(n);
                    pcmd[0]=cmd.capacity;
                    for (unsigned r=0; r<n; ++r) {
                        pcmd[r+1]=cmd.tokens[r];
                        rpos[r]=strix::exec::dense_step::RowPos{cmd.start, cmd.capacity+r, 0};
                    }
                    prefill_tile_impl(cmd.start, n, is_last, pcmd, rpos);
                } else if (is_step) {
                    if (!work_ || !n || n>work_->max_rows || n>scratch)
                        throw std::runtime_error("invalid Muse TP2 cohort step");
                    std::vector<unsigned> toks(cmd.tokens.begin(), cmd.tokens.begin()+n);
                    std::vector<strix::exec::dense_step::RowPos> rpos;
                    recv_cohort_rpos(cmd, n, rpos);
                    batch_step_impl(n, toks, rpos, false, cmd.start != 0U);
                } else if (is_propose) {
                    if (!work_ || !sharded_draft_ || !n || n>work_->max_rows || n>scratch)
                        throw std::runtime_error("invalid Muse TP2 cohort propose");
                    std::vector<unsigned> toks(cmd.tokens.begin(), cmd.tokens.begin()+n);
                    std::vector<strix::exec::dense_step::RowPos> rpos;
                    recv_cohort_rpos(cmd, n, rpos);
                    propose_batch_impl(cmd.start, cmd.capacity, n, toks, rpos);
                } else {
                    throw std::runtime_error("unknown Muse TP2 cohort command");
                }
                continue;
            }
            const bool probe=(cmd.rows & probe_flag)!=0;
            const bool plain=(cmd.rows & plain_flag)!=0;
            const bool sel=(cmd.rows & selector_flag)!=0;
            const bool propose=(cmd.rows & propose_flag)!=0;
            cmd.rows &= ~(probe_flag | plain_flag | selector_flag | propose_flag);
            if (sel) {
                if (propose || probe || plain || !device_target_ || !sharded_draft_ || cmd.rows!=block_ || cmd.capacity>context_tokens())
                    throw std::runtime_error("invalid Muse TP2 selector command");
                if (!work_ || work_->capacity!=cmd.capacity)
                    work_=std::make_unique<Workspace>(cmd.capacity,true,wmma_,false,true,1U,block_,kv4_pack_);
                resident_forward(std::span<const unsigned>(cmd.tokens).first(1),cmd.start,true,nullptr,false,false,true);
                continue;
            }
            if (propose && (!device_target_ || !sharded_draft_ || plain || probe || cmd.rows<2U || cmd.rows>block_))
                throw std::runtime_error("invalid Muse TP2 propose command");
            if (probe && (!device_target_ || !rows || cmd.start!=start+rows || cmd.rows>block_))
                throw std::runtime_error("invalid Muse TP2 calibration probe");
            if (!cmd.rows || cmd.rows>(device_target_ && wide_?scratch:block_) || cmd.start>context_tokens()-cmd.rows ||
                (cmd.start && (cmd.start<=start || cmd.start>start+rows)))
                throw std::runtime_error("invalid Muse TP2 frontier");
            if (device_target_) {
                if (cmd.capacity>context_tokens() || cmd.capacity<cmd.start+cmd.rows ||
                    (cmd.start && (!work_ || work_->capacity!=cmd.capacity)))
                    throw std::runtime_error("invalid peer cache capacity");
                if (!work_ || work_->capacity!=cmd.capacity)
                    work_=std::make_unique<Workspace>(cmd.capacity,sharded_draft_,wmma_,false,sharded_draft_,1U,block_,kv4_pack_);
                resident_forward(std::span<const unsigned>(cmd.tokens).first(cmd.rows),cmd.start,propose,nullptr,plain);
            } else {
                if (cmd.capacity) throw std::runtime_error("mismatched TP2 modes");
                if (cmd.start && cmd.start<start+rows)
                    for (unsigned i=0; i<52; ++i) cache_[i].rollback(plan_.layers[i].window,start,cmd.start-start,rows);
                forward(std::span<const unsigned>(cmd.tokens).first(cmd.rows),cmd.start);
            }
            // Probes overwrite only the suffix beyond the prompt. Leave the
            // committed frontier in place for the next probe or real round.
            if (!probe) {
                rows = cmd.rows;
                start = cmd.start;
            }
        }
    }

    bool supports_sampling() const override { return device_target_; }
    bool supports_embed_rows() const override { return device_target_ && !peer_; }

    std::uint64_t context_tokens() const override { return 1048576; }
    serve::GenerationStats generate(serve::GenerationJob& job) override {
        using Clock = std::chrono::steady_clock;
        if (poisoned_) throw std::runtime_error("Muse device stream failed");
        if (job.prompt.empty() || job.prompt.size()+job.max_tokens>context_tokens() || job.prompt_tail)
            throw std::invalid_argument("Muse requires a complete prompt within context");
        if (device_target_) {
            unsigned need=static_cast<unsigned>(job.prompt.size()+job.max_tokens);
            if (!prices_[1]) need=std::max(need,static_cast<unsigned>(job.prompt.size())+block_);
            if (!work_ || work_->capacity<need) work_=std::make_unique<Workspace>(std::max(4096U,need),bool(packed_draft_),wmma_,tensor_,sharded_draft_,1U,block_,kv4_pack_);
        }
        if (packed_draft_) {
            if (job.stop_tokens.size()>vocab) throw std::invalid_argument("too many stop tokens");
            Tokens stops{static_cast<unsigned>(job.stop_tokens.size())};
            stops.insert(stops.end(),job.stop_tokens.begin(),job.stop_tokens.end());
            transfer(work_->stops.data(),stops.data(),stops.size()*sizeof(unsigned),gpu::host_to_device);
        }
        if (job.on_admitted) job.on_admitted();
        serve::GenerationStats stats;
        graph_launches_ = selector_launches_ = prompt_launches_ = 0;
        const auto begin = Clock::now();
        if (draft_) draft_->truncate(0);
        const auto prompt_raw = std::span<const std::uint32_t>(job.prompt);
        std::vector<std::uint32_t> resolved_tokens;
        std::vector<std::uint16_t> splice_host;
        std::vector<DeviceSplice::Seg> splice_segs;
        if (job.embeds) {
            if (!device_target_ || peer_)
                throw std::invalid_argument("Muse image prompts require single-node --device-target");
            session::EmbedResolveRules rules;
            rules.width = hidden;
            rules.prompt_index_positions = true;
            auto resolved = session::resolve_embed_run(prompt_raw, job.embeds, rules);
            resolved_tokens = std::move(resolved.tokens);
            for (const auto& s : resolved.splice.segments) {
                splice_segs.push_back({s.run_row, s.rows, splice_host.size()});
                const std::size_t n = std::size_t{s.rows} * hidden;
                splice_host.insert(splice_host.end(), s.data, s.data + n);
            }
            if (!splice_host.empty()) {
                if (!splice_buf_ || splice_cap_ < splice_host.size()) {
                    splice_buf_ = std::make_unique<gpu::Buffer<std::uint16_t>>(splice_host.size());
                    splice_cap_ = splice_host.size();
                }
                gpu::copy(splice_buf_->data(), splice_host.data(),
                          splice_host.size() * sizeof(std::uint16_t),
                          gpu::host_to_device, stream_.get());
                gpu::synchronize(stream_.get());
            }
        }
        const auto prompt = job.embeds ? std::span<const std::uint32_t>(resolved_tokens) : prompt_raw;
        const auto& request=job.sampling;
        const bool sampled=request.temperature>0;
        if (sampled && !device_target_) throw std::invalid_argument("sampling requires --device-target");
        const auto temperature=static_cast<float>(request.temperature);
        const TokenSamplingPolicy policy{temperature,request.top_k,static_cast<float>(request.top_p),
                                         static_cast<float>(request.min_p),request.seed};
        const SpeculationRngIdentity rng{sampled && !request.seeded ? std::random_device{}() : request.seed,1,0};
        const spec::ExactCounter choose(rng);
        const bool planned=packed_draft_ && (adaptive_ || sampled);
        std::optional<spec::DualSam> history;
        if (planned) history.emplace(prompt);
        spec::AcceptanceCalibration calibration;
        std::array<spec::DraftFeatures,max_block-1> forecasts{};
        const auto& prices=prices_;
        auto target_law=[&](unsigned row) {
            Vec raw(vocab);
            transfer(raw.data(),output_.data()+std::size_t{row}*vocab,std::size_t{vocab}*sizeof(float),gpu::device_to_host);
            for (float& x:raw) x=plan_.logit(x);
            return head_law(raw,{},policy);
        };
        auto bonus=[&](unsigned row, unsigned position) {
            const auto law=target_law(row);
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
            const bool enabled=spec::deferred_bonus_enabled();
#else
            constexpr bool enabled=false;
#endif
            return select_bonus(law,choose.key,position,enabled);
        };
        unsigned pos = 0, pending = 0;
        spec::DepthSurvival depth;
#if defined(__HIPCC__)
        // Keep asynchronous upload sources stable through the final readback.
        std::deque<PromptCommand> body_commands;
        gpu::StreamDrainOnError prompt_drain(stream_.get(),poisoned_);
#endif
        while (pos<prompt.size()) {
            const unsigned left=static_cast<unsigned>(prompt.size())-pos;
            const unsigned count = prompt_pass(left);
            DeviceSplice chunk_splice;
            if (!splice_segs.empty()) {
                chunk_splice.device_rows = splice_buf_->data();
                const std::uint64_t c0 = pos, c1 = pos + count;
                for (const auto& seg : splice_segs) {
                    const std::uint64_t s0 = seg.run_row, s1 = s0 + seg.rows;
                    const std::uint64_t lo = std::max(s0, c0), hi = std::min(s1, c1);
                    if (lo < hi) {
                        chunk_splice.segs.push_back({
                            static_cast<unsigned>(lo - c0),
                            static_cast<unsigned>(hi - lo),
                            seg.src_elem + static_cast<std::size_t>(lo - s0) * hidden});
                    }
                }
            }
            const auto* splice = chunk_splice.empty() ? nullptr : &chunk_splice;
#if defined(__HIPCC__)
            if (device_target_ && count>block_ && count<left) {
                resident_forward(prompt.subspan(pos,count),pos,false,nullptr,false,false,false,
                                 splice,&body_commands.emplace_back());
            } else
#endif
            {
                pending = forward(prompt.subspan(pos,count),pos,splice).back();
            }
            if (draft_) draft_->append_context(taps_,count);
            pos += count;
            if (sampled && pos==prompt.size()) pending=bonus(count>block_?0:count-1,pos);
        }
        // Explicit calibration uses the uncommitted suffix. Every probe
        // restarts at pos, just like replay after a rejected draft. Only
        // the prompt prefix is visible to the next selector. Charge the
        // one-time warmup to the first request and keep file prices fixed.
        if (planned && !prices_[1] && work_->capacity-pos>=block_) {
            WindowPrices measured{};
            for (unsigned r=1; r<=block_; ++r) {
                std::array<double,3> samples{};
                for (unsigned trial=0; trial<=samples.size(); ++trial) {
                    const auto tick=Clock::now();
                    Tokens probe{pending};
                    if (r>1) {
                        PackedSelector selector;
                        resident_forward(probe,pos,true,&selector);
                        selector.forecast(std::span(forecasts).first(r-1),policy);
                        auto proposal=selector.propose(pos+1,r-1,policy,choose);
                        probe.insert(probe.end(),proposal.tokens.begin(),proposal.tokens.end());
                    }
                    resident_forward(probe,pos,false,nullptr,false,true);
                    if (trial) samples[trial-1]=std::chrono::duration<double,std::milli>(Clock::now()-tick).count();
                }
                std::ranges::sort(samples);
                measured[r]=samples[1];
            }
            prices_=measured;
            std::string receipt="Muse selector and target window-ms";
            for (unsigned r=1; r<=block_; ++r) receipt+=" "+std::to_string(prices_[r]);
            std::fprintf(stderr,"%s\n",receipt.c_str());
        }
        stats.prompt_tokens = pos;
        const auto decode = Clock::now();
        stats.prefill_ms = std::chrono::duration<double,std::milli>(decode-begin).count();
        auto stop = [&](unsigned t) { return std::ranges::find(job.stop_tokens,t)!=job.stop_tokens.end(); };
        Tokens emit{pending};
        // Greedy confidence is a softmax forecast, not an observed hit
        // rate. Allow exploration until it costs one extra full round.
        DraftBudget budget;
        double selector_ms=0;
        unsigned selector_calls=0;
        bool plain=false;
        const bool explore=wmma_ && !sampled && planned;
        while (stats.generated_tokens<job.max_tokens) {
            stats.generated_tokens += emit.size();
            if (job.on_tokens && !job.on_tokens(emit)) { stats.finish="cancelled"; break; }
            if (stop(emit.back())) { stats.finish="stop"; break; }
            if (stats.generated_tokens==job.max_tokens) break;
            const auto remaining = static_cast<unsigned>(job.max_tokens-stats.generated_tokens);
            Tokens inputs{emit.back()};
            if (draft_ && remaining>1) {
                df::Draft draft;
                draft_->draft(inputs.front(),std::min(block_-1,remaining-1),draft);
                inputs.insert(inputs.end(),draft.tokens.begin(),draft.tokens.end());
            }
            spec::BlockProposal chain;
            const unsigned limit=std::min(block_,remaining);
            unsigned neural=0, tail=0;
            if (planned) history->commit(emit);
            // Avoid submitting the selector if even perfect acceptance cannot
            // beat the no-proposal round at the supplied prices.
            const auto upper=planned ? spec::best_window_rate<double>(
                std::span(prices).subspan(1,limit),0,limit-1,0,0.,[](unsigned) { return 1.; }) : 0U;
            if (upper && !plain) {
                PackedSelector selector;
                const auto started=Clock::now();
                resident_forward(inputs,pos,true,&selector);
                selector_ms+=std::chrono::duration<double,std::milli>(Clock::now()-started).count();
                ++selector_calls;
                selector.forecast(std::span(forecasts).first(limit-1),policy);
                neural=spec::calibrated_window_rate(calibration,temperature,
                    std::span(forecasts).first(limit-1),std::span(prices).subspan(1,limit));
                if (explore && !neural) {
                    // Once the selector has run, try the best nonempty
                    // window. Its accepted prefix trains the next forecast.
                    neural=spec::best_window_rate<double>(std::span(prices).subspan(1,limit),
                        1,limit-1,0,0.,[&](unsigned j) {
                            return calibration.predict(temperature,j,forecasts[j]);
                        });
                }
                if (neural) chain=selector.propose(pos+1,neural,policy,choose);
                spec::WindowExpectation<double> expectation;
                for (unsigned j=0;j<neural;++j) expectation.extend(calibration.predict(temperature,j,forecasts[j]));
                const spec::SuffixTailPolicy copy_policy{prices,expectation.survival,expectation.tokens,1.,limit};
                if (sampled) {
                    tail=spec::append_suffix_tail(*history,chain.tokens,copy_policy);
                    for (unsigned j=0;j<tail;++j) chain.q.emplace_back(chain.tokens[neural+j]);
                } else {
                    // Only adaptive greedy verification consumes IDs without proposal laws.
                    tail=spec::greedy_suffix_window(*history,chain.tokens,copy_policy);
                    neural=static_cast<unsigned>(chain.tokens.size())-tail;
                }
                inputs.insert(inputs.end(),chain.tokens.begin(),chain.tokens.end());
            }
            bool propose=packed_draft_ && !planned && remaining>1;
            if (propose) inputs.resize(std::min(block_,remaining));
            auto predictions = plain ? resident_forward(inputs,pos,false,nullptr,true)
                                     : propose ? resident_forward(inputs,pos,true) : forward(inputs,pos);
            const unsigned rows = static_cast<unsigned>(inputs.size());
            if (sampled) {
                predictions.clear();
                for (unsigned j=0;j<rows;++j) {
                    if (j+1==rows) {
                        predictions.push_back(bonus(j,pos+1+j));
                        break;
                    }
                    const auto decision=spec::decide_token(target_law(j),chain.q[j],chain.tokens[j],pos+1+j,rng);
                    predictions.push_back(decision.token);
                    if (!decision.accepted || stop(decision.token)) break;
                }
            }
            const auto kept = (propose || sampled) ? static_cast<unsigned>(predictions.size()) : static_cast<unsigned>(spec::greedy_verified_rows(
                std::span<const unsigned>(inputs).subspan(1),predictions,remaining,job.stop_tokens));
            if (explore && (neural || tail)) plain=budget.retire(prices,rows,kept,block_);
            if (neural) {
                const auto reached=std::min(neural,kept-unsigned(stop(predictions[kept-1])));
                calibration.observe(temperature,std::span(forecasts).first(reached),std::min(reached,kept-1));
            }
            ++stats.cycles;
            stats.proposed += rows-1;
            stats.accepted += kept-1;
            stats.ngram_rows += tail;
            stats.ngram_accepted += spec::accepted_suffix_rows(neural,tail,kept-1);
            depth.observe(rows-1,kept-1);
            if (!device_target_ && kept<rows)
                for (unsigned i=0; i<52; ++i) cache_[i].rollback(plan_.layers[i].window,pos,kept,rows);
            if (draft_) draft_->append_context(std::span<const float>(taps_).first(kept*5*hidden),kept);
            pos += kept;
            emit.assign(predictions.begin(),predictions.begin()+kept);
        }
        stats.decode_ms = std::chrono::duration<double,std::milli>(Clock::now()-decode).count();
        if (selector_calls) {
            stats.engine_extra.emplace_back("selector_ms",std::to_string(selector_ms));
            stats.engine_extra.emplace_back("selector_calls",std::to_string(selector_calls));
            stats.engine_extra.emplace_back("draft_bailout",plain?"1":"0");
        }
#if defined(__HIPCC__)
        if (!mlp_images_.empty())
            stats.engine_extra.emplace_back("mlp_prefill_gate_up",std::string("\"")+a4::kIdentity+"\"");
        if (!mlp_down_images_.empty())
            stats.engine_extra.emplace_back("mlp_prefill_down",std::string("\"")+a4::kIdentity+"\"");
        if (peer_ && decode_wire_ != pair::int8_g256_wire::WireFormat::fp32)
            stats.engine_extra.emplace_back("tp2_decode_wire",std::string("\"")+pair::int8_g256_wire::wire_format_name(decode_wire_)+"\"");
        if (local_peaks_)
            stats.engine_extra.emplace_back("tp2_local_peaks","1");
#endif
        if (wmma_) stats.engine_extra.emplace_back("fractional_wmma_v2","1");
        if (causal_reuse_) stats.engine_extra.emplace_back("causal_head_pair","1");
        if (causal_adaptive_) stats.engine_extra.emplace_back("causal_adaptive","1");
#if defined(__HIPCC__)
        if (wmma_ && wide_) {
            stats.engine_extra.emplace_back("prefill_tile",std::to_string(prefill_tile_));
            stats.engine_extra.emplace_back("prefill_aligned_body",aligned_body_?"1":"0");
        }
#endif
        if (planned) stats.engine_extra.emplace_back("selector_graph_launches",std::to_string(selector_launches_));
        if (wide_) stats.engine_extra.emplace_back("prompt_graph_launches",std::to_string(prompt_launches_));
        if (planned) stats.engine_extra.emplace_back("suffix_proposed",std::to_string(stats.ngram_rows));
        if (packed_draft_) {
            auto decimal=[](float value) {
                char buffer[64];
                const auto result=std::to_chars(buffer,buffer+sizeof(buffer),value);
                return std::string(buffer,result.ptr);
            };
            stats.engine_extra.emplace_back("assistant_theta",decimal(draft_config_.rope_theta));
            stats.engine_extra.emplace_back("assistant_epsilon",decimal(draft_config_.eps));
            stats.engine_extra.emplace_back("checkpoint_block",std::to_string(draft_config_.block));
            stats.engine_extra.emplace_back("runtime_block",std::to_string(block_));
            for (std::size_t i=0;i<depth.depths.size();++i) {
                const auto key=std::to_string(depth.depths[i]);
                stats.engine_extra.emplace_back("proposed_at_"+key,std::to_string(depth.proposed[i]));
                stats.engine_extra.emplace_back("survival_at_"+key,std::to_string(depth.survived[i]));
            }
        }
        stats.engine_extra.emplace_back(device_target_?"target_graph_launches":"projection_graph_launches",std::to_string(graph_launches_));
        return stats;
    }

    // ---- Shared-weight multi-slot BatchOps (single-rank or HIP TP2 on --device-target) ----
#if defined(__HIPCC__)
    static dist::ColChunks build_col_chunks(unsigned rows, unsigned k, bool int8_wire) {
        dist::ColChunks col_chunks{};
        unsigned widths[5]{};
        if (k == 2U) { widths[0]=3328U; widths[1]=3328U; }
        else if (k == 3U) { widths[0]=2304U; widths[1]=2304U; widths[2]=2048U; }
        else if (k == 4U) {
            if (!int8_wire) { widths[0]=1280U; widths[1]=1792U; widths[2]=1792U; widths[3]=1792U; }
            else { widths[0]=1792U; widths[1]=1792U; widths[2]=1536U; widths[3]=1536U; }
        } else { widths[0]=1536U; widths[1]=1280U; widths[2]=1280U; widths[3]=1280U; widths[4]=1280U; }
        col_chunks.count = k;
        unsigned col_off = 0U, f_off = 0U;
        for (unsigned c = 0U; c < k; ++c) {
            const unsigned cw = widths[c];
            col_chunks.floats_off[c] = f_off;
            col_chunks.vec_off[c] = col_off / 4U;
            col_chunks.vec_end[c] = (col_off + cw) / 4U;
            col_chunks.chunk_grps[c] = (rows * cw) / 256U;
            const unsigned wf = int8_wire ? dist::int8_g256_floats(rows * cw) : (rows * cw / 2U);
            f_off += (wf + 15U) & ~15U;
            col_off += cw;
        }
        return col_chunks;
    }
    unsigned cohort_max_wire_floats(unsigned count, bool allow_wire_compress, bool include_fc = true) const {
        return max_wire_floats(count, allow_wire_compress, include_fc && packed_draft_ && sharded_draft_);
    }
#endif

    void linear_batched(const std::string& name, float* src, float* dst, unsigned width,
                        unsigned n, unsigned count, bool split=false, bool assistant_matrix=false,
                        bool reuse=false, unsigned row_offset=0,
                        const float* precomputed_peaks=nullptr, bool defer_sum=false,
#if defined(__HIPCC__)
                        const dist::ColChunks* col_chunks=nullptr,
#else
                        const void* col_chunks=nullptr,
#endif
                        unsigned next_exchange_hint=0,
                        bool allow_wire_compress=true,
                        bool pack_bf16_out=false) {
        namespace op = strix::exec::dense_step;
        auto& w = *work_;
        const auto stream = stream_.get();
        const bool nv = plan_.nvfp4;
        auto& matrix = assistant_matrix ? *packed_draft_ : model_;
        auto& globals = assistant_matrix ? draft_scales_ : scales_;
        float global = !assistant_matrix && nv && name.find(".mlp.") != name.npos ? scales_.at(name+".input_scale") : 0.F;
        float* scratch_in = w.batch_input.data() ? w.batch_input.data() : input_.data();
#ifdef STRIX_PACKED_ROWS_SM120
        if (tensor_ && nv && !global) global = 0x1p-8F;
        if (global > 0 && n % 64 == 0 && width % 64 == 0) {
            auto packed = reinterpret_cast<unsigned char*>(scratch_in);
            auto blocks = packed + std::size_t{count} * width / 2;
            if (!reuse)
                strix::cuda::core::nvfp4::sm120::pack_groups<<<(count*width/2+127)/128,128,0,stream>>>(
                    src, packed, blocks, count*width/2, global);
            if (lt_ && lt_->project(matrix.tensor(name+".weight").data(),
                matrix.tensor(name+".weight_scale").data(), packed, blocks, dst, n, width, count,
                global * globals.at(name+".weight_scale_2"), stream)) return;
            strix::cuda::core::nvfp4::sm120::project_four<true>(
                reinterpret_cast<const unsigned*>(matrix.tensor(name+".weight").data()),
                matrix.tensor(name+".weight_scale").data(), nullptr, packed,
                reinterpret_cast<const unsigned*>(blocks), dst, n, width, count, 1,
                global * globals.at(name+".weight_scale_2"), stream);
            return;
        }
#endif
#ifdef STRIX_PACKED_ROWS_SM120
        if (tensor_ && !nv && !peer_ && count <= w.a8_max_rows &&
            n % 64U == 0U && width % (split ? 512U : 256U) == 0U && width <= 19968U) {
            const auto* codes_u32 = reinterpret_cast<const unsigned*>(
                matrix.tensor(name + ".weight_packed").data());
            const auto* scale_h = reinterpret_cast<const __half*>(
                matrix.tensor(name + ".weight_scale").data());
            const auto* offset_h = reinterpret_cast<const __half*>(
                matrix.tensor(name + ".weight_offset").data());
            if (!reuse)
                strix::cuda::core::nvfp4::sm120::quantize_a8_rows(
                    src, w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(), width, count, stream);
            strix::cuda::core::nvfp4::sm120::project_fractional_a8(
                codes_u32, scale_h, offset_h,
                w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(),
                dst, n, width, count, split ? 2U : 1U, stream);
            return;
        }
#endif
        const bool distributed = split && peer_;
        const float* remote = nullptr;
        const float* peak_local = precomputed_peaks;
        const float* peak_remote = nullptr;
        float* partial = dst;
#if defined(__HIPCC__)
        const unsigned parts = split && !peer_ ? 2 : 1;
        const auto wire_fmt = distributed ? select_wire(count, n, allow_wire_compress)
                                          : pair::int8_g256_wire::WireFormat::fp32;
        const bool int8_wire = wire_fmt == pair::int8_g256_wire::WireFormat::int8_g256;
        const bool bf16_wire = wire_fmt == pair::int8_g256_wire::WireFormat::bf16;
        const bool compact_wire = wire_fmt != pair::int8_g256_wire::WireFormat::fp32;
        const bool use_wmma = !nv && wmma_ && count > 0 && n % 64 == 0 && width % (256 * parts) == 0;
        const bool fuse_bf16_wire = distributed && use_wmma && bf16_wire;
        const unsigned wire_floats = static_cast<unsigned>(pair::int8_g256_wire::wire_floats(wire_fmt, std::size_t{count} * n));
        const bool fused_frag = use_wmma && !assistant_matrix && count >= 16 && (count % 16) == 0;
        const bool use_col_overlap = distributed && !assistant_matrix && !nv && use_wmma && compact_wire &&
            mapped_->has_direct() && !mapped_->is_recording() && col_chunks && col_chunks->count >= 2U;
        const unsigned first_wire = use_col_overlap
            ? (int8_wire ? dist::int8_g256_floats(count * (col_chunks->vec_end[0] - col_chunks->vec_off[0]) * 4U)
                         : (count * (col_chunks->vec_end[0] - col_chunks->vec_off[0]) * 2U))
            : wire_floats;
        const unsigned effective_next_hint = (local_peaks_ && !assistant_matrix && next_exchange_hint)
            ? first_wire : next_exchange_hint;
        if (distributed) {
            if (!assistant_matrix) {
                const auto peaks = mapped_->prepare_row_peaks(
                    stream, src, width, count, precomputed_peaks, !local_peaks_, first_wire);
                peak_local = peaks.local;
                peak_remote = peaks.remote;
            }
            remote = mapped_->remote();
            if (!compact_wire) partial = mapped_->local();
        }
#else
        constexpr bool fused_frag = false;
        (void)precomputed_peaks; (void)peak_local; (void)defer_sum; (void)col_chunks; (void)next_exchange_hint; (void)allow_wire_compress; (void)pack_bf16_out;
#endif
        if (!assistant_matrix && (!nv || global > 0) && !fused_frag) {
            unsigned group = nv ? 16 : width;
            if (!reuse) op::quantize<<<count*width/group, nv ? 16 : 256, 0, stream>>>(src, scratch_in, group, global, nullptr, nullptr, peak_remote);
            src = scratch_in;
        }
        const auto* codes_ptr = matrix.tensor(name + (nv ? ".weight" : ".weight_packed")).data();
        const auto* scale_ptr = matrix.tensor(name + ".weight_scale").data();
        const auto* offset_ptr = nv ? nullptr : matrix.tensor(name + ".weight_offset").data();
        if (row_offset && !nv) {
            codes_ptr += std::size_t{row_offset} * (width / 2);
            scale_ptr += std::size_t{row_offset} * (width / 256) * sizeof(__half);
            offset_ptr += std::size_t{row_offset} * (width / 256) * sizeof(__half);
        }
        auto codes = reinterpret_cast<const uint4*>(codes_ptr);
#ifdef STRIX_PACKED_ROWS_SM120
        if (tensor_ && !nv && n % 64 == 0 && width % (split ? 512 : 256) == 0) {
            if (fp8_int4_ && fp8_int4_->project(reinterpret_cast<const unsigned*>(codes),
                reinterpret_cast<const __half*>(scale_ptr),
                reinterpret_cast<const __half*>(offset_ptr),
                src, dst, n, width, count, split ? 2U : 1U, stream)) return;
            if (fractional_ && fractional_->project(reinterpret_cast<const unsigned*>(codes), scale_ptr,
                reinterpret_cast<const __half*>(offset_ptr),
                src, dst, n, width, count, split ? 2 : 1, stream)) return;
            strix::cuda::core::nvfp4::sm120::project_four<false>(
                reinterpret_cast<const unsigned*>(codes), scale_ptr,
                reinterpret_cast<const __half*>(offset_ptr),
                src, nullptr, dst, n, width, count, split ? 2 : 1, 1.F, stream);
            return;
        }
#endif
        auto launch = [&]<bool Nv, int R>(unsigned begin, unsigned take) {
            weight::packed_four_tile<Nv, R><<<dim3(n/4, take/R), 128, 0, stream>>>(
                codes, scale_ptr, Nv ? nullptr : reinterpret_cast<const __half*>(offset_ptr),
                Nv ? globals.at(name+".weight_scale_2") : 1.F,
                src + std::size_t{begin} * width, partial + std::size_t{begin} * n,
                width, split && !Nv && !peer_ ? 2 : 1, !distributed);
        };
        const unsigned full = count - count % 4;
        if (nv) {
            if (full) launch.template operator()<true, 4>(0, full);
            if (count > full) launch.template operator()<true, 1>(full, count - full);
        } else {
#if defined(__HIPCC__)
            if (use_col_overlap) {
                if (!reuse) {
                    if (fused_frag) {
                        weight::launch_quantized_fractional_fragments(
                            src, w.fragments.data(), scratch_in,
                            peak_local, peak_remote, width, count, stream);
                    } else {
                        weight::launch_fractional_fragments(src, w.fragments.data(), width, count, stream);
                    }
                }
                const unsigned n_chunks = col_chunks->count;
                for (unsigned c = 0; c < n_chunks; ++c) {
                    const unsigned c_col_off = col_chunks->vec_off[c] * 4U;
                    const unsigned c_n = (col_chunks->vec_end[c] - col_chunks->vec_off[c]) * 4U;
                    const auto* c_codes = codes_ptr + std::size_t{c_col_off} * (width / 2);
                    const auto* c_scale = scale_ptr + std::size_t{c_col_off} * (width / 256) * sizeof(__half);
                    const auto* c_offset = offset_ptr + std::size_t{c_col_off} * (width / 256) * sizeof(__half);
                    const unsigned c_wire_off = col_chunks->floats_off[c];
                    const unsigned c_wire = int8_wire ? dist::int8_g256_floats(count * c_n) : (count * c_n / 2U);
                    unsigned c_next = effective_next_hint;
                    if (c + 1U < n_chunks) {
                        const unsigned next_n = (col_chunks->vec_end[c + 1U] - col_chunks->vec_off[c + 1U]) * 4U;
                        c_next = int8_wire ? dist::int8_g256_floats(count * next_n) : (count * next_n / 2U);
                    }
                    if (int8_wire) {
                        float* c_dst = dst + std::size_t{count} * c_col_off;
                        weight::launch_fractional_wmma(
                            reinterpret_cast<const unsigned*>(c_codes),
                            reinterpret_cast<const __half*>(c_scale),
                            reinterpret_cast<const __half*>(c_offset),
                            w.fragments.data(), c_dst, width, count, 1, false, c_n, stream);
                        dist::pack_int8_g256<<<col_chunks->chunk_grps[c], 64, 0, stream>>>(
                            c_dst, mapped_->local() + c_wire_off, col_chunks->chunk_grps[c]);
                    } else {
                        weight::launch_fractional_wmma_packed_bf16(
                            reinterpret_cast<const unsigned*>(c_codes),
                            reinterpret_cast<const __half*>(c_scale),
                            reinterpret_cast<const __half*>(c_offset),
                            w.fragments.data(), mapped_->local() + c_wire_off, width, count, 1, c_n, stream);
                    }
                    mapped_->record_chunk_ready(stream, c);
                    mapped_->submit_chunk_async(c, c_wire_off, c_wire, c_next);
                }
                mapped_->wait_chunks(stream);
                return;
            }
            if (use_wmma) {
                if (!reuse) {
                    if (fused_frag) {
                        weight::launch_quantized_fractional_fragments(
                            src, w.fragments.data(), scratch_in,
                            peak_local, peak_remote, width, count, stream);
                    } else {
                        weight::launch_fractional_fragments(src, w.fragments.data(), width, count, stream);
                    }
                }
                if (fuse_bf16_wire) {
                    weight::launch_fractional_wmma_packed_bf16(
                        reinterpret_cast<const unsigned*>(codes), reinterpret_cast<const __half*>(scale_ptr),
                        reinterpret_cast<const __half*>(offset_ptr),
                        w.fragments.data(), mapped_->local(), width, count, parts, n, stream);
                } else if (pack_bf16_out) {
                    weight::launch_fractional_wmma_packed_bf16(
                        reinterpret_cast<const unsigned*>(codes), reinterpret_cast<const __half*>(scale_ptr),
                        reinterpret_cast<const __half*>(offset_ptr),
                        w.fragments.data(), partial, width, count, parts, n, stream);
                } else {
                    weight::launch_fractional_wmma(
                        reinterpret_cast<const unsigned*>(codes), reinterpret_cast<const __half*>(scale_ptr),
                        reinterpret_cast<const __half*>(offset_ptr),
                        w.fragments.data(), partial, width, count, parts, !distributed, n, stream);
                }
            } else
#endif
            {
                if (full) launch.template operator()<false, 4>(0, full);
                if (count > full) launch.template operator()<false, 1>(full, count - full);
            }
        }
#if defined(__HIPCC__)
        if (distributed) {
            if (int8_wire) {
                const unsigned groups = (count * n) / 256U;
                dist::pack_int8_g256<<<groups, 64, 0, stream>>>(dst, mapped_->local(), groups);
                mapped_->submit(stream, wire_floats, effective_next_hint);
                if (!defer_sum)
                    dist::sum_mapped_int8_g256<<<groups, 64, 0, stream>>>(mapped_->local(), remote, dst, groups);
            } else if (compact_wire) {
                if (!fuse_bf16_wire)
                    dist::pack_bf16<<<(count * n / 2U) / 256U, 256, 0, stream>>>(dst, mapped_->local());
                mapped_->submit(stream, count * n / 2U, effective_next_hint);
                if (!defer_sum)
                    dist::sum_mapped_bf16<<<(count * n / 2U) / 256U, 256, 0, stream>>>(mapped_->local(), remote, dst);
            } else {
                mapped_->submit(stream, count * n, effective_next_hint);
                dist::sum_mapped<<<count * n / 256U, 256, 0, stream>>>(partial, remote, dst);
            }
        }
#endif
    }

    void assistant_context_batched(unsigned count) {
        namespace op = strix::exec::dense_step;
        auto& w = *work_;
        const auto stream = stream_.get();
        auto bits = [&](const std::string& key) {
            return reinterpret_cast<const unsigned short*>(packed_draft_->tensor(key).data());
        };
#if defined(__HIPCC__)
        const bool shard = sharded_draft_;
#else
        constexpr bool shard = false;
#endif
        const unsigned d_kv = shard ? 4U : 8U;
        constexpr unsigned slots_cap = 2048 + scratch;
#if defined(__HIPCC__)
        if (shard) {
            const bool fc_bf16 = fc_compact_bf16(count);
            if (fc_bf16) {
                if (wmma_ && !plan_.nvfp4) {
                    linear_batched("fc", w.taps.data(), mapped_->local(), 5*hidden, hidden/2, count,
                                   false, true, false, 0, nullptr, false, nullptr, 0, true, true);
                } else {
                    linear_batched("fc", w.taps.data(), w.y.data(), 5*hidden, hidden/2, count, false, true);
                    dist::pack_bf16<<<(count*(hidden/4U))/256U, 256, 0, stream>>>(w.y.data(), mapped_->local());
                }
                mapped_->submit(stream, count*(hidden/4U));
                dist::concat_halves_bf16<<<(count*(hidden/4U))/256U, 256, 0, stream>>>(
                    mapped_->local(), mapped_->remote(), w.x.data(), hidden/2, rank_);
            } else {
                linear_batched("fc", w.taps.data(), mapped_->local(), 5*hidden, hidden/2, count, false, true);
                mapped_->submit(stream, count*(hidden/2U));
                dist::concat_halves<<<count*(hidden/2U)/256U, 256, 0, stream>>>(
                    mapped_->local(), mapped_->remote(), w.x.data(), hidden/2, rank_);
            }
        } else
#endif
        linear_batched("fc", w.taps.data(), w.x.data(), 5*hidden, hidden, count, false, true);
        op::norm<<<count, 256, 0, stream>>>(w.x.data(), w.y.data(), bits("hidden_norm.weight"),
            hidden, draft_config_.eps, false, false, 1);
        for (unsigned l = 0; l < 5; ++l) {
            auto att = "layers." + std::to_string(l) + ".self_attn.";
            const bool reuse_ctx = (wmma_ && !plan_.nvfp4) ||
#ifdef STRIX_PACKED_ROWS_SM120
                (tensor_ && plan_.nvfp4) || (tensor_ && !plan_.nvfp4 && !peer_ && count <= w.a8_max_rows);
#else
                false;
#endif
            linear_batched(att+"k_proj", w.y.data(), w.k.data(), hidden, d_kv*128, count, false, true);
            linear_batched(att+"v_proj", w.y.data(), w.v.data(), hidden, d_kv*128, count, false, true, reuse_ctx);
            op::norm<<<count*d_kv, 128, 0, stream>>>(w.k.data(), w.k.data(), bits(att+"k_norm.weight"),
                128, draft_config_.eps, false, false, 1);
            auto cache = w.draft_cache.data() + std::size_t{l} * slots_cap * (d_kv * 256);
            op::store_heads_batched<<<dim3(d_kv, count), 64, 0, stream>>>(
                w.q.data(), w.k.data(), w.v.data(), cache, w.row_pos.data(), w.slot_draft_stride,
                slots_cap, 0, d_kv, draft_config_.rope_theta, false);
        }
    }

    void target_layers_batched(unsigned total_rows, std::optional<unsigned> solo_slot = std::nullopt) {
        namespace op = strix::exec::dense_step;
        auto& w = *work_;
        const auto stream = stream_.get();
        const bool nv = plan_.nvfp4;
        float* scratch_in = w.batch_input.data() ? w.batch_input.data() : input_.data();
        auto ptr = [&](const std::string& name) { return model_.tensor(name).data(); };
        auto offsets = [&](const std::string& name) {
            return nv ? nullptr : reinterpret_cast<const __half*>(ptr(name+".weight_offset"));
        };
        auto outer = [&](const std::string& name) { return nv ? scales_.at(name+".weight_scale_2") : 1.F; };
        auto norm = [&](const std::string& name, bool post = false, bool centered = true, float* peaks = nullptr) {
            auto weights = reinterpret_cast<const unsigned short*>(ptr(name+".weight"));
            op::norm<<<total_rows, 256, 0, stream>>>(post ? w.y.data() : w.x.data(),
                post ? w.x.data() : w.y.data(), weights, hidden, post ? 1e-8F : 1e-5F, centered, post, 1, peaks);
        };
        auto embed_name = std::string(root) + "embed_tokens";
        op::embedding<<<dim3(hidden/256, total_rows), 256, 0, stream>>>(
            w.command.data() + 1, ptr(embed_name + (nv ? ".weight" : ".weight_packed")),
            ptr(embed_name + ".weight_scale"), offsets(embed_name), outer(embed_name), w.x.data(), hidden);
        op::norm<<<total_rows, 256, 0, stream>>>(w.x.data(), w.x.data(), nullptr, hidden, 1e-5F, false, false, 1);

        const unsigned heads = peer_ ? 16U : 32U, kv = peer_ ? 1U : 2U, ff = peer_ ? 9984U : 19968U;
        const bool allow_wire = solo_slot.has_value() || total_rows > 32U;
        auto cache = w.kv.data();
        auto cache_q4 = w.kv_q4.data();
#if defined(__HIPCC__)
        const bool fuse_norms = wmma_ && !nv && total_rows >= 16 && (total_rows % 16) == 0;
        const auto step_wire = peer_ ? select_wire(total_rows, hidden, allow_wire)
                                     : pair::int8_g256_wire::WireFormat::fp32;
        const bool fuse_int8_norm = fuse_norms && step_wire == pair::int8_g256_wire::WireFormat::int8_g256;
        const bool fuse_bf16_norm = fuse_norms && step_wire == pair::int8_g256_wire::WireFormat::bf16;
        dist::ColChunks col_chunks{};
        if ((fuse_int8_norm || fuse_bf16_norm) && direct_ && !mapped_->is_recording() &&
            total_rows >= 128U && (total_rows % 128U) == 0U && ar_chunks_ >= 2U && hidden == 6656U) {
            col_chunks = build_col_chunks(total_rows, ar_chunks_, fuse_int8_norm);
        }
        const dist::ColChunks* col_ptr = col_chunks.count ? &col_chunks : nullptr;
        if (fuse_norms) norm(std::string(root)+"layers.0.input_layernorm", false, true, scratch_in);
#elif defined(STRIX_PACKED_ROWS_SM120)
        const bool cuda_fuse_a8 = tensor_ && !nv && !peer_ && total_rows <= w.a8_max_rows;
        const bool cuda_fuse_nv_pack = tensor_ && nv && !peer_ && total_rows > 64U;
        const bool cuda_fuse_nv_swiglu = tensor_ && nv && !peer_;
        const bool fuse_norms = tensor_ && !peer_;
        auto* packed_in = reinterpret_cast<unsigned char*>(scratch_in);
        auto* blocks_in_h = packed_in + std::size_t{total_rows} * hidden / 2;
        auto* blocks_in_ff = packed_in + std::size_t{total_rows} * ff / 2;
        if (cuda_fuse_a8) {
            strix::cuda::core::nvfp4::sm120::norm_a8_rows(
                w.x.data(), w.y.data(),
                reinterpret_cast<const unsigned short*>(ptr(std::string(root)+"layers.0.input_layernorm.weight")),
                w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(), hidden, 1e-5F, total_rows, stream);
        } else if (cuda_fuse_nv_pack) {
            strix::cuda::core::nvfp4::sm120::norm_pack_groups<<<total_rows, 256, 0, stream>>>(
                w.x.data(), reinterpret_cast<const unsigned short*>(ptr(std::string(root)+"layers.0.input_layernorm.weight")),
                hidden, 1e-5F, packed_in, blocks_in_h, 0x1p-8F);
        } else if (fuse_norms) {
            norm(std::string(root)+"layers.0.input_layernorm");
        }
#else
        constexpr bool fuse_norms = false;
#endif
        for (unsigned l = 0; l < 52; ++l) {
            const auto& layer = plan_.layers[l];
            const auto prefix = std::string(root) + "layers." + std::to_string(l) + ".";
            const auto att = prefix + "self_attn.";
            if (!fuse_norms) norm(prefix + "input_layernorm");
            const bool reuse_a8 =
#ifdef STRIX_PACKED_ROWS_SM120
                tensor_ && !nv && !peer_ && total_rows <= w.a8_max_rows;
#else
                false;
#endif
            const bool q_prepacked =
#ifdef STRIX_PACKED_ROWS_SM120
                cuda_fuse_a8 || cuda_fuse_nv_pack;
#else
                false;
#endif
            const bool reuse_qkv = (tensor_ && nv) || reuse_a8 || (wmma_ && !nv);
            linear_batched(att + "q_proj", w.y.data(), w.q.data(), hidden, heads*128, total_rows, false, false, q_prepacked, 0,
#if defined(__HIPCC__)
                           fuse_norms ? scratch_in : nullptr
#else
                           nullptr
#endif
                           );
            linear_batched(att + "k_proj", w.y.data(), w.k.data(), hidden, kv*128, total_rows, false, false, reuse_qkv);
            linear_batched(att + "v_proj", w.y.data(), w.v.data(), hidden, kv*128, total_rows, false, false, reuse_qkv);
            linear_batched(att + "gate_proj", w.y.data(), w.gate.data(), hidden, heads*128, total_rows, false, false, reuse_qkv);
            op::norm<<<total_rows*heads, 128, 0, stream>>>(w.q.data(), w.q.data(), nullptr, 128, 1e-5F, false, false, 3.87F);
            op::norm<<<total_rows*kv, 128, 0, stream>>>(w.k.data(), w.k.data(), nullptr, 128, 1e-5F, false, false, 1);
            unsigned capacity = layer.window ? layer.window + scratch : w.capacity;
            if (w.kv4_pack && !nv && !layer.window) {
                op::store_heads_batched<<<dim3(heads+kv, total_rows), 64, 0, stream>>>(
                    w.q.data(), w.k.data(), w.v.data(), cache_q4, w.row_pos.data(), w.slot_kv_q4_stride,
                    capacity, heads, kv, layer.theta);
#if defined(__HIPCC__)
                if (solo_slot && wide_ && total_rows >= 16 && total_rows % 16 == 0)
                    op::causal_gate<4, 4><<<dim3(heads, total_rows/16), 128, 0, stream>>>(
                        w.q.data(), w.gate.data(), cache_q4 + std::size_t{*solo_slot} * w.slot_kv_q4_stride,
                        w.command.data(), capacity, layer.window, heads, kv);
                else if (wmma_ && total_rows <= w.num_slots * block_)
                    strix::attn_core::split_decode::split_gate_batched(w.q.data(), w.gate.data(), cache_q4, w.row_pos.data(), w.slot_kv_q4_stride,
                        capacity, layer.window, heads, kv, total_rows, w.fragments.data(), stream);
                else
#endif
                op::causal_gate_batched<<<dim3(heads, total_rows), 32, 0, stream>>>(
                    w.q.data(), w.gate.data(), cache_q4, w.row_pos.data(), w.slot_kv_q4_stride,
                    capacity, layer.window, heads, kv);
                cache_q4 += std::size_t{capacity} * 16ULL;
            } else {
                op::store_heads_batched<<<dim3(heads+kv, total_rows), 64, 0, stream>>>(
                    w.q.data(), w.k.data(), w.v.data(), cache, w.row_pos.data(), w.slot_kv_stride,
                    capacity, heads, kv, layer.theta, !nv && !layer.window);
#if defined(__HIPCC__)
                if (solo_slot && wmma_ && wide_ && total_rows >= 16)
                    op::causal_gate_wmma<<<dim3(heads, (total_rows+63)/64), 128, 0, stream>>>(
                        w.q.data(), w.gate.data(), cache + std::size_t{*solo_slot} * w.slot_kv_stride,
                        w.command.data(), capacity, layer.window, heads, kv, total_rows);
                else if (solo_slot && wide_ && total_rows >= 16 && total_rows % 16 == 0)
                    op::causal_gate<4, 4><<<dim3(heads, total_rows/16), 128, 0, stream>>>(
                        w.q.data(), w.gate.data(), cache + std::size_t{*solo_slot} * w.slot_kv_stride,
                        w.command.data(), capacity, layer.window, heads, kv);
                else if (wmma_ && total_rows <= w.num_slots * block_)
                    strix::attn_core::split_decode::split_gate_batched(w.q.data(), w.gate.data(), cache, w.row_pos.data(), w.slot_kv_stride,
                        capacity, layer.window, heads, kv, total_rows, w.fragments.data(), stream);
                else
#endif
#ifdef STRIX_PACKED_ROWS_SM120
                if (solo_slot && tensor_ && wide_ && total_rows >= 256)
                    gpu::check(strix::cuda::core::sm120::launch_gqa_fa_wide(
                        w.q.data(), w.gate.data(), cache + std::size_t{*solo_slot} * w.slot_kv_stride,
                        w.command.data(), capacity, layer.window, heads, kv, total_rows, stream), "gqa_fa_wide");
                else if (solo_slot && tensor_ && wide_ && total_rows >= 64)
                    strix::cuda::core::sm120::tensor_attention<<<dim3(heads, (total_rows+63)/64), 128, 0, stream>>>(
                        w.q.data(), w.gate.data(), cache + std::size_t{*solo_slot} * w.slot_kv_stride,
                        w.command.data(), capacity, layer.window, heads, kv, total_rows);
                else if (solo_slot && wide_ && total_rows >= 64)
                    strix::cuda::core::sm120::causal_rows<<<dim3(heads, (total_rows+15)/16), 256, 0, stream>>>(
                        w.q.data(), w.gate.data(), cache + std::size_t{*solo_slot} * w.slot_kv_stride,
                        w.command.data(), capacity, layer.window, heads, kv, total_rows);
                else if (tensor_ && total_rows <= w.num_slots * block_)
                    strix::cuda::core::sm120::split_attention_batched(
                        w.q.data(), w.gate.data(), cache, w.row_pos.data(), w.slot_kv_stride,
                        capacity, layer.window, heads, kv, total_rows, w.partial.data(), stream);
                else
#endif
                op::causal_gate_batched<<<dim3(heads, total_rows), 32, 0, stream>>>(
                    w.q.data(), w.gate.data(), cache, w.row_pos.data(), w.slot_kv_stride,
                    capacity, layer.window, heads, kv);
                cache += std::size_t{capacity} * 512;
            }
#if defined(__HIPCC__)
            const bool use_iu4a4_mlp = !mlp_images_.empty() && solo_slot && total_rows > block_;
            const bool use_iu4a4_down = !mlp_down_images_.empty() && solo_slot && total_rows > block_;
            float* const ffn_peaks = use_iu4a4_mlp ? nullptr : scratch_in;
            const unsigned o_next_hint = (peer_ && use_iu4a4_down)
                ? down_first_wire_floats(total_rows, step_wire, col_ptr) : total_rows;
            linear_batched(att + "o_proj", w.q.data(), w.y.data(), heads*128, hidden, total_rows, true, false, false, 0,
                           nullptr, fuse_int8_norm || fuse_bf16_norm, col_ptr, o_next_hint, allow_wire);
            if (fuse_int8_norm) {
                if (col_ptr) {
                    dist::sum_mapped_int8_cols_norm_residual_prenorm<<<total_rows, 256, 0, stream>>>(
                        mapped_->local(), mapped_->remote(), col_chunks,
                        w.x.data(), w.y.data(),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                        hidden, 1e-8F, 1e-5F, ffn_peaks);
                } else {
                    dist::sum_mapped_int8_norm_residual_prenorm<<<total_rows, 256, 0, stream>>>(
                        mapped_->local(), mapped_->remote(), (total_rows*hidden)/256U,
                        w.x.data(), w.y.data(),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                        hidden, 1e-8F, 1e-5F, ffn_peaks);
                }
            } else if (fuse_bf16_norm) {
                dist::sum_mapped_bf16_cols_norm_residual_prenorm<<<total_rows, 256, 0, stream>>>(
                    mapped_->local(), mapped_->remote(), col_chunks,
                    w.x.data(), w.y.data(),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                    hidden, 1e-8F, 1e-5F, ffn_peaks);
            } else
#else
            linear_batched(att + "o_proj", w.q.data(), w.y.data(), heads*128, hidden, total_rows, true);
#endif
#if defined(STRIX_PACKED_ROWS_SM120)
            if (cuda_fuse_a8) {
                strix::cuda::core::nvfp4::sm120::norm_residual_prenorm_a8_rows(
                    w.y.data(), w.x.data(),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                    w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(),
                    hidden, 1e-8F, 1e-5F, total_rows, stream, w.a8_row_max.data());
            } else if (cuda_fuse_nv_pack) {
                strix::cuda::core::nvfp4::sm120::norm_residual_prenorm_pack_groups<<<total_rows, 256, 0, stream>>>(
                    w.y.data(), w.x.data(),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                    hidden, 1e-8F, 1e-5F, packed_in, blocks_in_h, scales_.at(prefix+"mlp.gate_proj.input_scale"));
            } else if (fuse_norms) {
                op::norm_residual_prenorm<<<total_rows, 256, 0, stream>>>(
                    w.y.data(), w.x.data(),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                    hidden, 1e-8F, 1e-5F, nullptr);
            } else
#elif defined(__HIPCC__)
            if (fuse_norms) {
                op::norm_residual_prenorm<<<total_rows, 256, 0, stream>>>(
                    w.y.data(), w.x.data(),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"post_attention_layernorm.weight")),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"pre_feedforward_layernorm.weight")),
                    hidden, 1e-8F, 1e-5F, ffn_peaks);
            } else
#endif
            {
                norm(prefix + "post_attention_layernorm", true);
                norm(prefix + "pre_feedforward_layernorm");
            }
#if defined(__HIPCC__)
            if (use_iu4a4_mlp) {
                project_mlp_pair(l,total_rows,ff);
            } else
#endif
            {
                const bool reuse_mlp = (reuse_qkv && (!nv || scales_.at(prefix+"mlp.gate_proj.input_scale") == scales_.at(prefix+"mlp.up_proj.input_scale"))) || reuse_a8;
                linear_batched(prefix + "mlp.gate_proj", w.y.data(), w.gate.data(), hidden, ff, total_rows, false, false, q_prepacked, 0,
#if defined(__HIPCC__)
                               fuse_norms ? scratch_in : nullptr
#else
                               nullptr
#endif
                               );
                linear_batched(prefix + "mlp.up_proj", w.y.data(), w.up.data(), hidden, ff, total_rows, false, false, reuse_mlp);
            }
#if defined(__HIPCC__)
            if (use_iu4a4_down) {
                project_mlp_down(l, total_rows, ff, fuse_int8_norm || fuse_bf16_norm, col_ptr,
                                 (l + 1U < 52U) ? total_rows : 0U, allow_wire);
            } else if (fuse_norms) {
                float* peak_dst = (peer_ && !local_peaks_) ? mapped_->local() : scratch_in;
                op::swiglu_peak<<<total_rows, 256, 0, stream>>>(w.gate.data(), w.up.data(), peak_dst, ff);
                linear_batched(prefix + "mlp.down_proj", w.gate.data(), w.y.data(), ff, hidden, total_rows, true, false, false, 0,
                               peak_dst, fuse_int8_norm || fuse_bf16_norm, col_ptr, (l + 1U < 52U) ? total_rows : 0U, allow_wire);
            } else
#elif defined(STRIX_PACKED_ROWS_SM120)
            if (cuda_fuse_a8) {
                strix::cuda::core::nvfp4::sm120::swiglu_a8_rows(
                    w.gate.data(), w.up.data(), w.a8_row_max.data(),
                    w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(),
                    ff, total_rows, stream, false);
                linear_batched(prefix + "mlp.down_proj", w.gate.data(), w.y.data(), ff, hidden, total_rows, true, false, true, 0,
                               nullptr, false, nullptr, 0, allow_wire);
            } else if (cuda_fuse_nv_swiglu) {
                strix::cuda::core::nvfp4::sm120::swiglu_pack_groups<<<(total_rows*ff/2+127)/128, 128, 0, stream>>>(
                    w.gate.data(), w.up.data(), packed_in, blocks_in_ff, total_rows*ff/2,
                    scales_.at(prefix+"mlp.down_proj.input_scale"));
                linear_batched(prefix + "mlp.down_proj", w.gate.data(), w.y.data(), ff, hidden, total_rows, true, false, true, 0,
                               nullptr, false, nullptr, 0, allow_wire);
            } else
#endif
            {
                op::swiglu<<<total_rows*ff/256, 256, 0, stream>>>(w.gate.data(), w.up.data());
                linear_batched(prefix + "mlp.down_proj", w.gate.data(), w.y.data(), ff, hidden, total_rows, true, false, false, 0,
                               nullptr, false, nullptr, 0, allow_wire);
            }
#if defined(__HIPCC__)
            if (fuse_int8_norm) {
                const unsigned short* w_next = (l + 1U < 52U)
                    ? reinterpret_cast<const unsigned short*>(ptr(std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight"))
                    : nullptr;
                if (col_ptr) {
                    dist::sum_mapped_int8_cols_norm_residual_prenorm<<<total_rows, 256, 0, stream>>>(
                        mapped_->local(), mapped_->remote(), col_chunks,
                        w.x.data(), w.y.data(),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                        w_next, hidden, 1e-8F, 1e-5F, w_next ? scratch_in : nullptr);
                } else {
                    dist::sum_mapped_int8_norm_residual_prenorm<<<total_rows, 256, 0, stream>>>(
                        mapped_->local(), mapped_->remote(), (total_rows*hidden)/256U,
                        w.x.data(), w.y.data(),
                        reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                        w_next, hidden, 1e-8F, 1e-5F, w_next ? scratch_in : nullptr);
                }
            } else if (fuse_bf16_norm) {
                const unsigned short* w_next = (l + 1U < 52U)
                    ? reinterpret_cast<const unsigned short*>(ptr(std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight"))
                    : nullptr;
                dist::sum_mapped_bf16_cols_norm_residual_prenorm<<<total_rows, 256, 0, stream>>>(
                    mapped_->local(), mapped_->remote(), col_chunks,
                    w.x.data(), w.y.data(),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                    w_next, hidden, 1e-8F, 1e-5F, w_next ? scratch_in : nullptr);
            } else if (fuse_norms && l + 1U < 52U) {
                const auto next_in = std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight";
                op::norm_residual_prenorm<<<total_rows, 256, 0, stream>>>(
                    w.y.data(), w.x.data(),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                    reinterpret_cast<const unsigned short*>(ptr(next_in)),
                    hidden, 1e-8F, 1e-5F, scratch_in);
            } else
#elif defined(STRIX_PACKED_ROWS_SM120)
            if (cuda_fuse_a8 && l + 1U < 52U) {
                const auto next_in = std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight";
                strix::cuda::core::nvfp4::sm120::norm_residual_prenorm_a8_rows(
                    w.y.data(), w.x.data(),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                    reinterpret_cast<const unsigned short*>(ptr(next_in)),
                    w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(),
                    hidden, 1e-8F, 1e-5F, total_rows, stream);
            } else if (cuda_fuse_nv_pack && l + 1U < 52U) {
                const auto next_in = std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight";
                strix::cuda::core::nvfp4::sm120::norm_residual_prenorm_pack_groups<<<total_rows, 256, 0, stream>>>(
                    w.y.data(), w.x.data(),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                    reinterpret_cast<const unsigned short*>(ptr(next_in)),
                    hidden, 1e-8F, 1e-5F, packed_in, blocks_in_h, 0x1p-8F);
            } else if (fuse_norms && l + 1U < 52U) {
                const auto next_in = std::string(root)+"layers."+std::to_string(l+1U)+".input_layernorm.weight";
                op::norm_residual_prenorm<<<total_rows, 256, 0, stream>>>(
                    w.y.data(), w.x.data(),
                    reinterpret_cast<const unsigned short*>(ptr(prefix+"post_feedforward_layernorm.weight")),
                    reinterpret_cast<const unsigned short*>(ptr(next_in)),
                    hidden, 1e-8F, 1e-5F, nullptr);
            } else
#endif
            {
                norm(prefix + "post_feedforward_layernorm", true);
            }
            if (packed_draft_ && l % 12 == 1)
                op::store_tap<<<dim3((hidden+255)/256, total_rows), 256, 0, stream>>>(
                    w.taps.data() + (l/12)*hidden, w.x.data(), hidden, 5*hidden);
        }
    }

    void prepare_slots_impl(unsigned slots, unsigned context) {
        if (!device_target_)
            throw std::invalid_argument("Muse batched cohort requires --device-target");
        if (slots == 0 || context == 0 || context > context_tokens())
            throw std::invalid_argument("Muse batched cohort: invalid slots or context");
        work_ = std::make_unique<Workspace>(std::max(4096U, context), bool(packed_draft_), wmma_, tensor_, sharded_draft_, slots, block_, kv4_pack_);
#ifdef STRIX_PACKED_ROWS_SM120
        if (wide_ && tensor_ && !lt_ && !fractional_ && !fp8_int4_) prepare_prompt();
#endif
    }

    void prepare_slots(unsigned slots, unsigned context) override {
        prepare_slots_impl(slots, context);
        if (peer_ && !rank_) {
            Command command{slots, cohort_flag | cohort_prepare_flag, context, {}};
            peer_->send(std::as_bytes(std::span(&command, 1)));
        }
    }

    bool has_drafter() const override { return bool(packed_draft_); }
    unsigned vocab_size() const override { return vocab; }
    unsigned context_limit() const override { return work_ ? work_->capacity : 16384U; }
    unsigned prompt_tile_rows() const override {
#if defined(__HIPCC__)
        if (device_target_ && wide_ && wmma_) return prefill_tile_;
#endif
        return (device_target_ && wide_ && tensor_) ? prompt_tile : 256U;
    }
    unsigned cohort_tile_rows() const override {
#if defined(__HIPCC__)
        if (wmma_) {
            if (const char* env = envcfg::lookup_unrecorded("STRIX_MUSE_COHORT_TILE_ROWS")) {
                const unsigned v = static_cast<unsigned>(std::strtoul(env, nullptr, 10));
                if (v > 0U && v <= 256U) return v;
            }
            return 64U;
        }
#endif
        return 32U;
    }
    unsigned draft_block_rows() const override { return block_; }

    void prefill_tile_impl(unsigned slot, unsigned count, bool is_last,
                           const std::vector<unsigned>& cmd,
                           const std::vector<strix::exec::dense_step::RowPos>& rpos) {
        namespace op = strix::exec::dense_step;
        auto& w = *work_;
        const auto stream = stream_.get();
        gpu::StreamDrainOnError drain(stream, poisoned_);
        gpu::copy(w.command.data(), cmd.data(), cmd.size() * sizeof(unsigned), gpu::host_to_device, stream);
        gpu::copy(w.row_pos.data(), rpos.data(), rpos.size() * sizeof(op::RowPos), gpu::host_to_device, stream);
#if defined(__HIPCC__)
        if (mapped_) mapped_->begin_step(stream, cohort_max_wire_floats(count, true));
#endif
        auto step_prefill = [&] {
            target_layers_batched(count, slot);
            if (is_last && !rank_) {
                float* logits_out = w.batch_output.data() ? w.batch_output.data() : output_.data();
                auto weights = reinterpret_cast<const unsigned short*>(model_.tensor(std::string(root)+"norm.weight").data());
                const auto last = std::size_t{count - 1} * hidden;
                op::norm<<<1, 256, 0, stream>>>(w.x.data()+last, w.y.data()+last, weights, hidden, 1e-5F, false, false, 1);
                linear_batched("lm_head", w.y.data() + last,
                    logits_out, hidden, vocab, 1);
                op::capped_argmax<<<1, 256, 0, stream>>>(logits_out, vocab, plan_.multiplier, plan_.cap, w.result.data());
            }
            if (packed_draft_) assistant_context_batched(count);
        };
        bool launched = false;
#ifdef STRIX_PACKED_ROWS_SM120
        if (!peer_ && tensor_ && wide_ && count == prompt_tile) {
            const exec::GraphRouteScope route(exec::GraphRoute::cohort);
            launched = w.slot_prompt_graphs[{(slot << 1U) | unsigned(is_last), count}].try_launch(stream, step_prefill);
        }
#endif
        if (!launched) step_prefill();
#if defined(__HIPCC__)
        if (rank_ && mapped_) {
            gpu::synchronize(stream);
            mapped_->check();
        }
#endif
    }

    std::uint32_t prefill_slot(unsigned slot, unsigned pos,
                               std::span<const std::uint32_t> tokens) override {
        namespace op = strix::exec::dense_step;
        if (poisoned_) throw std::runtime_error("Muse device stream failed");
        if (!work_ || slot >= work_->num_slots) throw std::invalid_argument("Muse prefill_slot: invalid slot");
        if (tokens.empty() || pos + tokens.size() > work_->capacity)
            throw std::invalid_argument("Muse prefill_slot: prompt out of bounds");
        auto& w = *work_;
        const auto stream = stream_.get();
        // The owner fences only after the final tile. Do not overwrite
        // earlier command/position uploads while they may still be in flight.
        struct Upload {
            std::vector<unsigned> cmd;
            std::vector<op::RowPos> rpos;
        };
        std::deque<Upload> uploads;
        std::uint32_t next_id = 0;
        gpu::StreamDrainOnError drain(stream, poisoned_);
        unsigned done = 0;
        while (done < tokens.size()) {
            const unsigned left = static_cast<unsigned>(tokens.size()) - done;
            const unsigned count = prompt_pass(left);
            const unsigned cur = pos + done;
            const bool is_last = (done + count == tokens.size());
            auto& [cmd, rpos] = uploads.emplace_back();
            cmd.resize(count + 1);
            cmd[0] = cur;
            rpos.resize(count);
            for (unsigned r = 0; r < count; ++r) {
                const unsigned tok = tokens[done + r];
                if (tok >= vocab) throw std::invalid_argument("Muse token");
                cmd[r + 1] = tok;
                rpos[r] = op::RowPos{slot, cur + r, 0};
            }
            if (peer_ && !rank_) {
                Command command{slot, cohort_flag | cohort_prefill_flag | count | (is_last ? plain_flag : 0U), cur, {}};
                std::copy_n(cmd.data() + 1, count, command.tokens.data());
                peer_->send(std::as_bytes(std::span(&command, 1)));
            }
            prefill_tile_impl(slot, count, is_last, cmd, rpos);
            done += count;
        }
        gpu::copy(&next_id, w.result.data(), sizeof(next_id), gpu::device_to_host, stream);
        gpu::synchronize(stream);
#if defined(__HIPCC__)
        if (mapped_) mapped_->check();
#endif
        return next_id;
    }

    std::vector<std::uint32_t> batch_step_impl(unsigned total_rows,
                                               const std::vector<unsigned>& toks,
                                               const std::vector<strix::exec::dense_step::RowPos>& rpos,
                                               bool plain_batch,
                                               bool reads_scores = false) {
        namespace op = strix::exec::dense_step;
        auto& w = *work_;
        const auto stream = stream_.get();
        gpu::StreamDrainOnError drain(stream, poisoned_);
        gpu::copy(w.command.data() + 1, toks.data(), toks.size() * sizeof(unsigned), gpu::host_to_device, stream);
        gpu::copy(w.row_pos.data(), rpos.data(), rpos.size() * sizeof(op::RowPos), gpu::host_to_device, stream);
        const bool shard_head =
#if defined(__HIPCC__)
            peer_ && mapped_ && !plan_.nvfp4 && !reads_scores;
#else
            false;
#endif
        (void)reads_scores;
#if defined(__HIPCC__)
        if (mapped_) mapped_->begin_step(stream, cohort_max_wire_floats(total_rows, total_rows > 32U));
#endif
        auto step_batch = [&] {
            target_layers_batched(total_rows);
#if defined(__HIPCC__)
            if (shard_head) {
                constexpr unsigned vocab_split = 101056U;
                const unsigned vocab_base = rank_ ? vocab_split : 0U;
                const unsigned vocab_n = rank_ ? (vocab - vocab_split) : vocab_split;
                float* logits_out = w.batch_output.data() ? w.batch_output.data() : output_.data();
                auto weights = reinterpret_cast<const unsigned short*>(model_.tensor(std::string(root)+"norm.weight").data());
                op::norm<<<total_rows, 256, 0, stream>>>(w.x.data(), w.y.data(), weights, hidden, 1e-5F, false, false, 1);
                linear_batched("lm_head", w.y.data(), logits_out, hidden, vocab_n, total_rows, false, false, false, vocab_base);
                if (wmma_) {
                    df::packed::shortlist_batched<true><<<dim3(total_rows, df::packed::chunks), 256, 0, stream>>>(
                        logits_out, vocab_n, plan_.multiplier, plan_.cap, w.chunk_ids.data(), w.chunk_scores.data(), 1U, nullptr, vocab_base);
                    df::packed::shortlist<true><<<total_rows, 256, 0, stream>>>(
                        w.chunk_scores.data(), df::packed::chunks * 16U, 1.F, 0.F,
                        w.candidates.data(), w.unary.data(), w.chunk_ids.data(), w.failure.data());
                } else {
                    df::packed::shortlist_batched<true><<<dim3(total_rows, 1U), 256, 0, stream>>>(
                        logits_out, vocab_n, plan_.multiplier, plan_.cap, w.candidates.data(), w.unary.data(), 1U, w.failure.data(), vocab_base);
                }
                const unsigned sl_count = total_rows * 16U;
                const unsigned sl_blocks = (sl_count + 255U) / 256U;
                dist::pack_shortlist<<<sl_blocks, 256, 0, stream>>>(w.unary.data(), w.candidates.data(), mapped_->local(), sl_count);
                mapped_->submit(stream, sl_count * 2U);
                if (!rank_) {
                    dist::unpack_shortlist<<<sl_blocks, 256, 0, stream>>>(
                        mapped_->local(), mapped_->remote(), w.chunk_scores.data(), w.chunk_ids.data(), total_rows, 16U);
                    df::packed::shortlist<true><<<total_rows, 256, 0, stream>>>(
                        w.chunk_scores.data(), 32U, 1.F, 0.F, w.candidates.data(), w.unary.data(), w.chunk_ids.data(), w.failure.data());
                    gpu::check(hipMemcpy2DAsync(w.result.data(), sizeof(unsigned),
                        w.candidates.data(), 16U * sizeof(unsigned),
                        sizeof(unsigned), total_rows, hipMemcpyDeviceToDevice, stream),
                        "extract sharded target argmax");
                }
            } else
#endif
            if (!rank_) {
                float* logits_out = w.batch_output.data() ? w.batch_output.data() : output_.data();
                auto weights = reinterpret_cast<const unsigned short*>(model_.tensor(std::string(root)+"norm.weight").data());
                op::norm<<<total_rows, 256, 0, stream>>>(w.x.data(), w.y.data(), weights, hidden, 1e-5F, false, false, 1);
                linear_batched("lm_head", w.y.data(), logits_out, hidden, vocab, total_rows);
                op::capped_argmax<<<total_rows, 256, 0, stream>>>(logits_out, vocab, plan_.multiplier, plan_.cap, w.result.data());
            }
            if (packed_draft_) assistant_context_batched(total_rows);
        };
        bool launched = false;
        const bool use_lt =
#ifdef STRIX_PACKED_ROWS_SM120
            tensor_ && (plan_.nvfp4 ? (lt_ && total_rows == prompt_tile)
                                    : ((fp8_int4_ || fractional_) && total_rows == prompt_tile));
#else
            false;
#endif
        constexpr std::size_t kMaxBatchGraphs = 64U;
#if defined(__HIPCC__)
        if (direct_ && (!peer_ || shard_head) && (w.direct_batch_step_graphs.contains(total_rows) || w.direct_batch_step_graphs.size() < kMaxBatchGraphs)) {
            const unsigned messages = 52U * 2U * dist::MappedReduction::projection_exchanges(!local_peaks_)
                                    + (shard_head ? 1U : 0U) + (packed_draft_ && sharded_draft_ ? 1U : 0U);
            launched = mapped_->launch(w.direct_batch_step_graphs[total_rows], stream, messages, step_batch);
        } else
#endif
        if (!peer_ && !use_lt && (w.batch_step_graphs.contains(total_rows) || w.batch_step_graphs.size() < kMaxBatchGraphs)) {
            const exec::GraphRouteScope route(plain_batch ? exec::GraphRoute::cohort : exec::GraphRoute::cohort_wide);
            launched = w.batch_step_graphs[total_rows].try_launch_resident(stream, total_rows, step_batch, w.num_slots * block_);
        }
        if (!launched) step_batch();
        std::vector<std::uint32_t> out(rank_ ? 0U : total_rows);
        if (!rank_) gpu::copy(out.data(), w.result.data(), out.size() * sizeof(unsigned), gpu::device_to_host, stream);
        gpu::synchronize(stream);
#if defined(__HIPCC__)
        if (mapped_) mapped_->check();
#endif
        return out;
    }

    std::vector<std::uint32_t> batch_step_dispatch(std::span<const SlotSegment> segments, bool reads_scores) {
        namespace op = strix::exec::dense_step;
        if (poisoned_) throw std::runtime_error("Muse device stream failed");
        if (!work_ || segments.empty()) throw std::invalid_argument("Muse batch_step: empty segments");
        auto& w = *work_;
        std::vector<unsigned> toks;
        std::vector<op::RowPos> rpos;
        for (const auto& seg : segments) {
            if (seg.slot >= w.num_slots || seg.tokens.empty() || seg.pos + seg.tokens.size() > w.capacity)
                throw std::invalid_argument("Muse batch_step: invalid segment bounds");
            for (unsigned j = 0; j < seg.tokens.size(); ++j) {
                if (seg.tokens[j] >= vocab) throw std::invalid_argument("Muse token");
                toks.push_back(seg.tokens[j]);
                rpos.push_back(op::RowPos{seg.slot, seg.pos + j, 0});
            }
        }
        const unsigned total_rows = static_cast<unsigned>(toks.size());
        if (total_rows > w.max_rows) throw std::invalid_argument("Muse batch_step: rows exceed workspace");
        if (peer_ && !rank_) {
            send_cohort_rows(reads_scores ? 1U : 0U, cohort_flag | cohort_step_flag | total_rows, 0U, toks, rpos);
        }
        const bool plain_batch = (total_rows == segments.size());
        return batch_step_impl(total_rows, toks, rpos, plain_batch, reads_scores);
    }

    std::vector<std::uint32_t> batch_step(std::span<const SlotSegment> segments) override {
        return batch_step_dispatch(segments, false);
    }

    std::vector<std::uint32_t> batch_step_scored(std::span<const SlotSegment> segments) override {
        return batch_step_dispatch(segments, true);
    }

    std::vector<std::uint32_t> propose_batch_impl(unsigned batch, unsigned depth, unsigned total_rows,
                                                  std::vector<unsigned>& toks,
                                                  const std::vector<strix::exec::dense_step::RowPos>& rpos) {
        namespace op = strix::exec::dense_step;
        auto& w = *work_;
        const unsigned draft_rows = batch * depth;
        const auto stream = stream_.get();
        const bool nv = plan_.nvfp4;
        const bool reuse_draft = (wmma_ && !nv) || (tensor_ && nv) ||
#ifdef STRIX_PACKED_ROWS_SM120
            (tensor_ && !nv && !peer_ && total_rows <= w.a8_max_rows);
#else
            false;
#endif
        const bool allow_wire = total_rows > 32U;
#if defined(__HIPCC__)
        const bool shard = sharded_draft_;
#else
        constexpr bool shard = false;
#endif
        gpu::StreamDrainOnError drain(stream, poisoned_);
        gpu::copy(w.command.data() + 1, toks.data(), toks.size() * sizeof(unsigned), gpu::host_to_device, stream);
        gpu::copy(w.row_pos.data(), rpos.data(), rpos.size() * sizeof(op::RowPos), gpu::host_to_device, stream);
#if defined(__HIPCC__)
        if (mapped_ && shard)
            mapped_->begin_step(stream, std::max(cohort_max_wire_floats(total_rows, allow_wire, false), draft_rows * 32U));
#endif
        auto step_propose = [&] {
            auto ptr = [&](const std::string& name) { return model_.tensor(name).data(); };
            auto offsets = [&](const std::string& name) {
                return nv ? nullptr : reinterpret_cast<const __half*>(ptr(name+".weight_offset"));
            };
            auto outer = [&](const std::string& name) { return nv ? scales_.at(name+".weight_scale_2") : 1.F; };
            auto bits = [&](const std::string& key) {
                return reinterpret_cast<const unsigned short*>(packed_draft_->tensor(key).data());
            };
            auto dense = [&](const std::string& key, float* src, float* dst, unsigned n) {
                if (wmma_ && total_rows % 8 == 0)
                    df::packed::linear<8><<<dim3(n/4, total_rows/8), 128, 0, stream>>>(bits(key), src, dst, hidden);
                else
                    df::packed::linear<<<dim3(n/4, total_rows), 128, 0, stream>>>(bits(key), src, dst, hidden);
            };
            auto normalize_draft = [&](const std::string& key, float* src, float* dst, unsigned heads = 1) {
                op::norm<<<total_rows*heads, heads == 1 ? 256 : 128, 0, stream>>>(src, dst, bits(key+".weight"),
                    heads == 1 ? hidden : 128, draft_config_.eps, false, false, 1);
            };
            auto embed_name = std::string(root) + "embed_tokens";
            op::embedding<<<dim3(hidden/256, total_rows), 256, 0, stream>>>(
                w.command.data() + 1, ptr(embed_name + (nv ? ".weight" : ".weight_packed")),
                ptr(embed_name + ".weight_scale"), offsets(embed_name), outer(embed_name), w.x.data(), hidden);
            const unsigned d_heads = shard ? 16U : 32U, d_kv = shard ? 4U : 8U, d_ff = shard ? 9984U : 19968U;
            constexpr unsigned slots_cap = 2048 + scratch;
            for (unsigned l = 0; l < 5; ++l) {
                auto prefix = "layers." + std::to_string(l) + ".";
                auto att = prefix + "self_attn.";
                auto conv = [&](const std::string& key, bool post) {
                    if (!post) dense(key + "kernel_projection.weight", w.y.data(), w.delta.data(), 1664);
                    df::packed::filter_batched<<<dim3(block_*hidden/256, batch), 256, 0, stream>>>(
                        {w.y.data(), bits(key + "base_kernel"), w.delta.data(), w.filtered.data(), hidden, 2, 16, unsigned(post)},
                        block_, 1664, post ? w.x.data() : nullptr);
                };
                normalize_draft(prefix + "input_layernorm", w.x.data(), w.y.data());
                conv(prefix + "attention_conv.", false);
                float* src = w.filtered.data();
                linear_batched(att + "q_proj", src, w.q.data(), hidden, d_heads*128, total_rows, false, true);
                normalize_draft(att + "q_norm", w.q.data(), w.q.data(), d_heads);
                linear_batched(att + "k_proj", src, w.k.data(), hidden, d_kv*128, total_rows, false, true, reuse_draft);
                linear_batched(att + "v_proj", src, w.v.data(), hidden, d_kv*128, total_rows, false, true, reuse_draft);
                normalize_draft(att + "k_norm", w.k.data(), w.k.data(), d_kv);
                auto cache = w.draft_cache.data() + std::size_t{l} * slots_cap * (d_kv * 256);
                op::store_heads_batched<<<dim3(d_heads+d_kv, total_rows), 64, 0, stream>>>(
                    w.q.data(), w.k.data(), w.v.data(), cache, w.row_pos.data(), w.slot_draft_stride,
                    slots_cap, d_heads, d_kv, draft_config_.rope_theta, false);
#if defined(__HIPCC__)
                if (wmma_)
                    strix::attn_core::split_decode::split_gate_batched(w.q.data(), nullptr, cache, w.row_pos.data(), w.slot_draft_stride,
                        slots_cap, 2048, d_heads, d_kv, total_rows, w.fragments.data(), stream);
                else
#endif
#ifdef STRIX_PACKED_ROWS_SM120
                if (tensor_)
                    strix::cuda::core::sm120::split_attention_batched(
                        w.q.data(), nullptr, cache, w.row_pos.data(), w.slot_draft_stride,
                        slots_cap, 2048, d_heads, d_kv, total_rows, w.partial.data(), stream);
                else
#endif
                op::causal_gate_batched<<<dim3(d_heads, total_rows), 32, 0, stream>>>(
                    w.q.data(), nullptr, cache, w.row_pos.data(), w.slot_draft_stride,
                    slots_cap, 2048, d_heads, d_kv);
                linear_batched(att + "o_proj", w.q.data(), w.y.data(), d_heads*128, hidden, total_rows, shard, true,
                               false, 0, nullptr, false, nullptr, 0, allow_wire);
                conv(prefix + "attention_conv.", true);
                normalize_draft(prefix + "post_attention_layernorm", w.x.data(), w.y.data());
                conv(prefix + "mlp_conv.", false);
                linear_batched(prefix + "mlp.gate_proj", src, w.gate.data(), hidden, d_ff, total_rows, false, true);
                linear_batched(prefix + "mlp.up_proj", src, w.up.data(), hidden, d_ff, total_rows, false, true, reuse_draft);
#ifdef STRIX_PACKED_ROWS_SM120
                if (tensor_ && nv) {
                    float* scratch_in = w.batch_input.data() ? w.batch_input.data() : input_.data();
                    auto packed_p = reinterpret_cast<unsigned char*>(scratch_in);
                    auto blocks_p = packed_p + std::size_t{total_rows} * d_ff / 2;
                    strix::cuda::core::nvfp4::sm120::swiglu_pack_groups<<<(total_rows*d_ff/2+127)/128, 128, 0, stream>>>(
                        w.gate.data(), w.up.data(), packed_p, blocks_p, total_rows*d_ff/2, 0x1p-8F);
                    linear_batched(prefix + "mlp.down_proj", w.gate.data(), w.y.data(), d_ff, hidden, total_rows, shard, true,
                                   true, 0, nullptr, false, nullptr, 0, allow_wire);
                } else if (tensor_ && !nv && !peer_ && total_rows <= w.a8_max_rows) {
                    strix::cuda::core::nvfp4::sm120::swiglu_a8_rows(
                        w.gate.data(), w.up.data(), w.a8_row_max.data(),
                        w.a8_q8.data(), w.a8_scales.data(), w.a8_grp_sums.data(),
                        d_ff, total_rows, stream, true);
                    linear_batched(prefix + "mlp.down_proj", w.gate.data(), w.y.data(), d_ff, hidden, total_rows, shard, true,
                                   true, 0, nullptr, false, nullptr, 0, allow_wire);
                } else
#endif
                {
                    op::swiglu<<<total_rows*d_ff/256, 256, 0, stream>>>(w.gate.data(), w.up.data());
                    linear_batched(prefix + "mlp.down_proj", w.gate.data(), w.y.data(), d_ff, hidden, total_rows, shard, true,
                                   false, 0, nullptr, false, nullptr, 0, allow_wire);
                }
                conv(prefix + "mlp_conv.", true);
            }
            normalize_draft("norm", w.x.data(), w.y.data());
            float* logits_out = w.batch_output.data() ? w.batch_output.data() : output_.data();
            const bool compact_head = (depth < block_ - 1U) || !(wmma_ || tensor_);
            float* head_src = w.y.data();
            unsigned head_rows = total_rows;
            if (compact_head) {
                const std::size_t row_bytes = std::size_t{hidden} * sizeof(float);
#if defined(__HIPCC__)
                gpu::check(hipMemcpy2DAsync(w.taps.data(), std::size_t{depth} * row_bytes,
                    w.y.data() + hidden, std::size_t{block_} * row_bytes,
                    std::size_t{depth} * row_bytes, batch, hipMemcpyDeviceToDevice, stream),
                    "compact draft rows");
#else
                gpu::check(cudaMemcpy2DAsync(w.taps.data(), std::size_t{depth} * row_bytes,
                    w.y.data() + hidden, std::size_t{block_} * row_bytes,
                    std::size_t{depth} * row_bytes, batch, cudaMemcpyDeviceToDevice, stream),
                    "compact draft rows");
#endif
                head_src = w.taps.data();
                head_rows = draft_rows;
            }
#if defined(__HIPCC__)
            if (shard) {
                constexpr unsigned vocab_split = 101056U;
                const unsigned vocab_base = rank_ ? vocab_split : 0U;
                const unsigned vocab_n = rank_ ? (vocab - vocab_split) : vocab_split;
                linear_batched("lm_head", head_src, logits_out, hidden, vocab_n, head_rows, false, false, false, vocab_base);
                if (!rank_) dense("candidate_selector.hidden_projection.weight", w.y.data(), w.selector.data(), 256);
                if (wmma_) {
                    if (compact_head) {
                        df::packed::shortlist_batched<true><<<dim3(draft_rows, df::packed::chunks), 256, 0, stream>>>(
                            logits_out, vocab_n, 1.F, 0.F, w.chunk_ids.data(), w.chunk_scores.data(), depth, nullptr, vocab_base);
                    } else {
                        df::packed::shortlist_batched<false><<<dim3(draft_rows, df::packed::chunks), 256, 0, stream>>>(
                            logits_out, vocab_n, 1.F, 0.F, w.chunk_ids.data(), w.chunk_scores.data(), block_, nullptr, vocab_base);
                    }
                    df::packed::shortlist<true><<<draft_rows, 256, 0, stream>>>(
                        w.chunk_scores.data(), df::packed::chunks*16, 1, 1,
                        w.candidates.data(), w.unary.data(), w.chunk_ids.data(), w.failure.data());
                } else {
                    df::packed::shortlist_batched<true><<<dim3(draft_rows, 1), 256, 0, stream>>>(
                        logits_out, vocab_n, 1.F, 0.F, w.candidates.data(), w.unary.data(), depth, w.failure.data(), vocab_base);
                }
                const unsigned sl_count = draft_rows * 16U;
                const unsigned sl_blocks = (sl_count + 255U) / 256U;
                dist::pack_shortlist<<<sl_blocks, 256, 0, stream>>>(w.unary.data(), w.candidates.data(), mapped_->local(), sl_count);
                mapped_->submit(stream, sl_count * 2U);
                if (rank_) return;
                dist::unpack_shortlist<<<sl_blocks, 256, 0, stream>>>(
                    mapped_->local(), mapped_->remote(), w.chunk_scores.data(), w.chunk_ids.data(), draft_rows, 16U);
                df::packed::shortlist<true><<<draft_rows, 256, 0, stream>>>(
                    w.chunk_scores.data(), 32U, 1, 1, w.candidates.data(), w.unary.data(), w.chunk_ids.data(), w.failure.data());
            } else
#endif
            {
                linear_batched("lm_head", head_src, logits_out, hidden, vocab, head_rows);
                dense("candidate_selector.hidden_projection.weight", w.y.data(), w.selector.data(), 256);
                if (wmma_ || tensor_) {
                    if (compact_head) {
                        df::packed::shortlist_batched<true><<<dim3(draft_rows, df::packed::chunks), 256, 0, stream>>>(
                            logits_out, vocab, 1.F, 0.F, w.chunk_ids.data(), w.chunk_scores.data(), depth);
                    } else {
                        df::packed::shortlist_batched<false><<<dim3(draft_rows, df::packed::chunks), 256, 0, stream>>>(
                            logits_out, vocab, 1.F, 0.F, w.chunk_ids.data(), w.chunk_scores.data(), block_);
                    }
                    df::packed::shortlist<true><<<draft_rows, 256, 0, stream>>>(
                        w.chunk_scores.data(), df::packed::chunks*16, 1, 1,
                        w.candidates.data(), w.unary.data(), w.chunk_ids.data(), w.failure.data());
                } else {
                    df::packed::shortlist_batched<true><<<dim3(draft_rows, 1), 256, 0, stream>>>(
                        logits_out, vocab, 1.F, 0.F, w.candidates.data(), w.unary.data(), depth, w.failure.data());
                }
            }
            df::packed::select_path_batched<<<batch, 512, 0, stream>>>(
                w.candidates.data(), w.unary.data(), w.selector.data(),
                bits("candidate_selector.predecessor_codebook"),
                bits("candidate_selector.successor_codebook"),
                w.command.data() + 1, depth, block_);
        };
        bool launched = false;
        const bool use_lt =
#ifdef STRIX_PACKED_ROWS_SM120
            tensor_ && (plan_.nvfp4 ? (lt_ && (total_rows == prompt_tile || draft_rows == prompt_tile))
                                    : ((fp8_int4_ || fractional_) && (total_rows == prompt_tile || draft_rows == prompt_tile)));
#else
            false;
#endif
#if defined(__HIPCC__)
        if (direct_ && shard && (w.direct_propose_batch_graphs.contains({batch, depth}) || w.direct_propose_batch_graphs.size() < 64U)) {
            constexpr unsigned messages = 5U * 2U + 1U;
            launched = mapped_->launch(w.direct_propose_batch_graphs[{batch, depth}], stream, messages, step_propose);
        } else
#endif
        if (!use_lt && !(peer_ && shard)) {
            const exec::GraphRouteScope route(exec::GraphRoute::draft_lanes);
            launched = w.propose_batch_graphs[{batch, depth}].try_launch_resident(
                stream, total_rows, step_propose, w.num_slots * block_);
        }
        if (!launched) step_propose();
        if (!rank_) gpu::copy(toks.data(), w.command.data() + 1, toks.size() * sizeof(unsigned), gpu::device_to_host, stream);
        gpu::synchronize(stream);
#if defined(__HIPCC__)
        if (mapped_ && shard) mapped_->check();
#endif
        if (rank_) return {};
        std::vector<std::uint32_t> proposals(batch * (block_ - 1), 0U);
        for (unsigned b = 0; b < batch; ++b)
            for (unsigned r = 1; r <= depth; ++r)
                proposals[b * (block_ - 1) + (r - 1)] = toks[b * block_ + r];
        return proposals;
    }

    std::vector<std::uint32_t> propose_batch(std::span<const SlotProposalInput> slots) override {
        return propose_batch(slots, block_ - 1U);
    }

    std::vector<std::uint32_t> propose_batch(std::span<const SlotProposalInput> slots,
                                             unsigned max_draft_rows) override {
        namespace op = strix::exec::dense_step;
        if (poisoned_) throw std::runtime_error("Muse device stream failed");
        if (!work_ || !packed_draft_) throw std::invalid_argument("Muse propose_batch: drafter unavailable");
        auto& w = *work_;
        const unsigned batch = static_cast<unsigned>(slots.size());
        if (batch == 0 || batch > w.num_slots) throw std::invalid_argument("Muse propose_batch: invalid batch size");
        const unsigned depth = std::clamp(max_draft_rows, 1U, block_ - 1U);
        const unsigned total_rows = batch * block_;
        std::vector<unsigned> toks(total_rows, draft_config_.mask_token);
        std::vector<op::RowPos> rpos(total_rows);
        for (unsigned b = 0; b < batch; ++b) {
            if (slots[b].slot >= w.num_slots || slots[b].anchor >= vocab)
                throw std::invalid_argument("Muse propose_batch: invalid slot or anchor");
            toks[b * block_] = slots[b].anchor;
            const unsigned end_pos = slots[b].pos + block_;
            for (unsigned r = 0; r < block_; ++r)
                rpos[b * block_ + r] = op::RowPos{slots[b].slot, slots[b].pos + r, end_pos};
        }
        if (peer_ && !rank_ && sharded_draft_) {
            send_cohort_rows(batch, cohort_flag | cohort_propose_flag | total_rows, depth, toks, rpos);
        }
        return propose_batch_impl(batch, depth, total_rows, toks, rpos);
    }

    void read_logits(unsigned row, std::span<float> out) override {
        if (out.size() != vocab) throw std::invalid_argument("Muse read_logits: wrong vocab size");
        const float* logits_src = (work_ && work_->batch_output.data()) ? work_->batch_output.data() : output_.data();
        transfer(out.data(), logits_src + std::size_t{row} * vocab, vocab * sizeof(float), gpu::device_to_host);
        for (float& x : out) x = plan_.logit(x);
    }
};
} // namespace

std::unique_ptr<serve::GenerationEngine> reference_engine(const std::filesystem::path& target,
                                                         const std::filesystem::path& draft,
                                                         dist::Transport* peer, unsigned rank, bool device_target, dist::DeviceExchange* direct, bool adaptive, bool wide, std::optional<WindowPrices> prices, bool tensor, bool turbo) {
    return std::make_unique<Engine>(target,draft,peer,rank,device_target,direct,adaptive,wide,prices,tensor,turbo);
}
std::unique_ptr<serve::GenerationEngine> reference_slot(serve::GenerationEngine& engine) {
    return std::make_unique<Engine>(dynamic_cast<Engine&>(engine));
}
BatchOps* batch_ops(serve::GenerationEngine& engine) {
    return dynamic_cast<BatchOps*>(&engine);
}
void run_peer(serve::GenerationEngine& engine) { dynamic_cast<Engine&>(engine).follow(); }
} // namespace strix::models::muse_glimmer
