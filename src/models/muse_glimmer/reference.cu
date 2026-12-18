#include "reference.hpp"
#include "strix/models/muse_glimmer/tp.hpp"
#include "resident.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/weight/formats/fractional_q4.hpp"
#include "strix/weight/formats/packed_four_device.hpp"

namespace strix::models::muse_glimmer {
namespace {
namespace gpu = device::native;
namespace fp = weight::scalar_float;
namespace df = spec::dflash;
using Vec = std::vector<float>;
using Tokens = std::vector<std::uint32_t>;
constexpr unsigned hidden = 6656, vocab = 202048, block = 16;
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

class Engine final : public serve::GenerationEngine, public df::Target {
    struct Command {
        unsigned start, rows;
        std::array<unsigned,block> tokens;
    };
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
    gpu::Buffer<float> input_{block*19968}, output_{block*vocab};
    gpu::StreamOwner stream_;
    bool poisoned_ = false;
    std::map<std::pair<std::string,unsigned>,gpu::BasicStepGraph<>> graphs_;
    std::uint64_t graph_launches_ = 0;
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
        if ((rows==1 || rows==block) &&
            graphs_[{names.front(),rows}].try_launch_resident(stream,rows,launch,block)) ++graph_launches_;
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
        rms(row,1e-5F);
    }
    std::uint32_t vocab_out() const override { return vocab; }
    void head(std::span<const float> x, std::uint32_t rows, std::span<float> logits) override {
        if (!rows || rows>block || x.size()!=rows*hidden || logits.size()!=rows*vocab)
            throw std::invalid_argument("Muse head dimensions");
        const auto raw = project("lm_head",Vec(x.begin(),x.end()),rows);
        for (std::size_t i=0; i<raw.size(); ++i) logits[i] = plan_.logit(raw[i]);
    }

    Tokens forward(std::span<const std::uint32_t> ids, unsigned start) {
        const unsigned rows = static_cast<unsigned>(ids.size());
        if (peer_ && !rank_) {
            Command command{start,rows,{}};
            std::copy(ids.begin(),ids.end(),command.tokens.begin());
            peer_->send(std::as_bytes(std::span(&command,1)));
        }
        const unsigned qw = peer_ ? 2048 : 4096, kw = peer_ ? 128 : 256;
        Vec x(rows*hidden);
        for (unsigned r=0; r<rows; ++r) embed(ids[r],std::span<float>(x).subspan(r*hidden,hidden));
        if (draft_) taps_.resize(rows*5*hidden);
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
                layer.reference_row(start+r,std::span<float>(q).subspan(r*qw,qw),
                    std::span<float>(k).subspan(r*kw,kw),std::span<float>(v).subspan(r*kw,kw),
                    std::span<const float>(gate).subspan(r*qw,qw),cache.keys,cache.values,
                    std::span<float>(out).subspan(r*qw,qw));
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
                    std::copy_n(x.data()+r*hidden,hidden,taps_.data()+(5*r+l/12)*hidden);
        }
        if (rank_) return {};
        normalize(x,std::string(root)+"norm",false,false);
        Vec logits(rows*vocab);
        head(x,rows,logits);
        Tokens selected;
        for (unsigned r=0; r<rows; ++r) {
            auto begin = logits.begin()+r*vocab;
            selected.push_back(static_cast<unsigned>(std::max_element(begin,begin+vocab)-begin));
        }
        return selected;
    }

public:
    Engine(const std::filesystem::path& target, const std::filesystem::path& draft,
           dist::Transport* peer, unsigned rank)
        : peer_(peer), rank_(rank), plan_(inspect(target)),
          owner_(std::make_shared<Resident>(target_checkpoint(target,plan_),peer ? std::optional<unsigned>{rank} : std::nullopt)), model_(*owner_) {
        if (peer_) {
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
        if (!rank_ && !draft.empty()) {
            const auto config = assistant(draft,plan_.nvfp4);
            Resident packed(draft_checkpoint(draft,plan_.nvfp4));
            shared_draft_ = std::make_shared<DraftWeights>(packed,config,plan_.nvfp4);
            draft_ = std::make_unique<df::Drafter>(config,std::make_unique<DraftView>(*shared_draft_),*this);
        }
    }

    explicit Engine(const Engine& first)
        : peer_(nullptr), rank_(0), plan_(first.plan_), owner_(first.owner_), model_(*owner_),
          shared_draft_(first.shared_draft_), norms_(first.norms_), scales_(first.scales_) {
        if (first.peer_) throw std::invalid_argument("TP2 reference supports one slot");
        if (first.draft_) draft_ = std::make_unique<df::Drafter>(first.draft_->config(),
            std::make_unique<DraftView>(*shared_draft_),*this);
    }

    void follow() {
        if (!peer_ || rank_!=1) throw std::logic_error("expected rank 1");
        unsigned start = 0, rows = 0;
        for (;;) {
            Command cmd{};
            peer_->receive(std::as_writable_bytes(std::span(&cmd,1)));
            if (!cmd.rows || cmd.rows>block || cmd.start>context_tokens()-cmd.rows ||
                (cmd.start && (cmd.start<=start || cmd.start>start+rows)))
                throw std::runtime_error("invalid Muse TP2 frontier");
            if (cmd.start && cmd.start<start+rows)
                for (unsigned i=0; i<52; ++i) cache_[i].rollback(plan_.layers[i].window,start,cmd.start-start,rows);
            rows = cmd.rows;
            start = cmd.start;
            forward(std::span<const unsigned>(cmd.tokens).first(rows),start);
        }
    }

    std::uint64_t context_tokens() const override { return 1048576; }
    serve::GenerationStats generate(serve::GenerationJob& job) override {
        using Clock = std::chrono::steady_clock;
        if (poisoned_) throw std::runtime_error("Muse device stream failed");
        if (job.prompt.empty() || job.prompt.size()+job.max_tokens>context_tokens() || job.prompt_tail)
            throw std::invalid_argument("Muse requires a complete prompt within context");
        if (job.on_admitted) job.on_admitted();
        serve::GenerationStats stats;
        graph_launches_ = 0;
        const auto begin = Clock::now();
        if (draft_) draft_->truncate(0);
        const auto prompt = std::span<const std::uint32_t>(job.prompt);
        unsigned pos = 0, pending = 0;
        while (pos<prompt.size()) {
            const unsigned count = std::min(block,static_cast<unsigned>(prompt.size())-pos);
            pending = forward(prompt.subspan(pos,count),pos).back();
            if (draft_) draft_->append_context(taps_,count);
            pos += count;
        }
        stats.prompt_tokens = pos;
        const auto decode = Clock::now();
        stats.prefill_ms = std::chrono::duration<double,std::milli>(decode-begin).count();
        auto stop = [&](unsigned t) { return std::ranges::find(job.stop_tokens,t)!=job.stop_tokens.end(); };
        Tokens emit{pending};
        while (stats.generated_tokens<job.max_tokens) {
            stats.generated_tokens += emit.size();
            if (job.on_tokens && !job.on_tokens(emit)) { stats.finish="cancelled"; break; }
            if (stop(emit.back())) { stats.finish="stop"; break; }
            if (stats.generated_tokens==job.max_tokens) break;
            const auto remaining = static_cast<unsigned>(job.max_tokens-stats.generated_tokens);
            Tokens inputs{emit.back()};
            if (draft_ && remaining>1) {
                df::Draft draft;
                draft_->draft(inputs.front(),std::min(block-1,remaining-1),draft);
                inputs.insert(inputs.end(),draft.tokens.begin(),draft.tokens.end());
            }
            auto predictions = forward(inputs,pos);
            const unsigned rows = static_cast<unsigned>(inputs.size());
            const auto kept = static_cast<unsigned>(spec::greedy_verified_rows(
                std::span<const unsigned>(inputs).subspan(1),predictions,remaining,job.stop_tokens));
            ++stats.cycles;
            stats.proposed += rows-1;
            stats.accepted += kept-1;
            if (kept<rows)
                for (unsigned i=0; i<52; ++i) cache_[i].rollback(plan_.layers[i].window,pos,kept,rows);
            if (draft_) draft_->append_context(std::span<const float>(taps_).first(kept*5*hidden),kept);
            pos += kept;
            emit.assign(predictions.begin(),predictions.begin()+kept);
        }
        stats.decode_ms = std::chrono::duration<double,std::milli>(Clock::now()-decode).count();
        stats.engine_extra.emplace_back("projection_graph_launches",std::to_string(graph_launches_));
        return stats;
    }
};
} // namespace

std::unique_ptr<serve::GenerationEngine> reference_engine(const std::filesystem::path& target,
                                                         const std::filesystem::path& draft,
                                                         dist::Transport* peer, unsigned rank) {
    return std::make_unique<Engine>(target,draft,peer,rank);
}
std::unique_ptr<serve::GenerationEngine> reference_slot(serve::GenerationEngine& engine) {
    return std::make_unique<Engine>(dynamic_cast<Engine&>(engine));
}
void run_peer(serve::GenerationEngine& engine) { dynamic_cast<Engine&>(engine).follow(); }
} // namespace strix::models::muse_glimmer
