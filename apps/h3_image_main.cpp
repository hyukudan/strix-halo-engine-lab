// MiniMax H3 image runner. The transformer, text encoder, attention and sampler are shared with H3 video.
#include "strix/env_flags.hpp"
#include "h3/block/image_policy.hpp"
#include "h3/block/torch_rng.hpp"
#include "h3/common/png.hpp"
#include "h3/vae/image.hpp"
#include "h3/dist/image_parallel.hpp"
#include "h3/dist/pair_options.hpp"
#include "h3/common/alongside.hpp"
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <span>
#include <exception>
#include <future>
#ifdef STRIX_H3_IMAGE_PNG
#include <png.h>
#endif
#ifdef STRIX_H3_IMAGE_HIP
#include "core/sha256.hpp"
#include "h3/block/device_forward.hpp"
#include "h3/dist/accel.hpp"
#include "h3/dist/device_dist.hpp"
#include "h3/dist/pair_link_hip.hpp"
#include "h3/te/te_gpu.hpp"
#include "h3/te/te_pack_reader.hpp"
#include "h3/vae/vae_decoder.hpp"
#include "h3/vae/enc_gpu.hpp"
#endif
namespace b=strix::h3::block;
namespace v=strix::h3::vae;
namespace d=strix::h3::dist;
namespace {
// --pair-split-tail auto: measured per regime (1024: 20 %, 2048: 30 %; one-message schedule = 0)
constexpr std::uint32_t kSplitAuto=0xffffffffU;
[[maybe_unused]] std::uint32_t split_tail_for(std::uint32_t requested,std::uint32_t packed_rows) {
    return requested!=kSplitAuto?requested:(packed_rows<=2048U?20U:30U);
}
struct Args {
    std::string decode_latent,model,prompt,te_pack,output="image.png",vae,dit,tokenizer,pdd;
    std::string transport="usb4gpu";
    d::PairOptions pair;
    std::uint32_t width=1024,height=1024,seed=42,world=1,rank=0,requests=1;
#ifdef STRIX_H3_IMAGE_HIP
    v::ImageDecoder decoder = v::ImageDecoder::fp16;
#else
    v::ImageDecoder decoder = v::ImageDecoder::fp32_host;
#endif
    bool inspect=false,fast_sparse=false,dist=false,attn_2p15=false,latent_only=false;
    bool eager_prepare=true,vae_parallel=true,dump_receipts=false,no_te_cache=false,daemon=false;
    // sequence pair: tail row share of the split K/V schedule (0: one message per block), per-block exposure
    // receipts; TE before (not alongside) DiT residency; VAE loaded after (not during) sampling
    std::uint32_t split_tail=0;
    bool pair_fc1_fused=true, pair_timing=false,serial_te=false,serial_vae=false;
    d::ImageParallel parallel=d::ImageParallel::automatic;
    d::ImageWork work;
    std::vector<std::string> refs;
};
std::uint32_t integer(const std::string& s) {
    std::size_t n=0; const auto v=std::stoull(s,&n);
    if(n!=s.size() || v>0xffffffffULL || s.empty() || s[0]=='-') throw std::invalid_argument("invalid unsigned integer");
    return static_cast<std::uint32_t>(v);
}
Args parse(int argc,char** argv) {
    Args a;
    bool decoder_selected = false;
    bool staging_explicit = false;
    for(int i=1;i<argc;++i) {
        const std::string k=argv[i];
        auto val=[&]() { if(i+1>=argc) throw std::invalid_argument("missing option value"); return std::string(argv[++i]); };
        if(k=="--model") a.model=val(); else if(k=="--prompt") a.prompt=val();
        else if(k=="--dit") a.dit=val(); else if(k=="--tokenizer") a.tokenizer=val();
        else if(k=="--pdd-fused-heads") a.pdd=val();
        else if(k=="--prompt-file") { std::ifstream f(val()); if(!f) throw std::runtime_error("missing prompt file"); a.prompt.assign(std::istreambuf_iterator<char>(f),{}); }
        else if(k=="--te-pack") a.te_pack=val(); else if(k=="--vae") a.vae=val();
        else if(k=="--output") a.output=val(); else if(k=="--ref") a.refs.push_back(val());
        else if(k=="--width") a.width=integer(val()); else if(k=="--height") a.height=integer(val());
        else if(k=="--seed") a.seed=integer(val()); else if(k=="--world") a.world=integer(val());
        else if(k=="--rank") a.rank=integer(val());
        else if(k=="--requests") a.requests=integer(val());
        else if(k=="--parallel") a.parallel=d::image_parallel(val());
        else if(k=="--vae-parallel") { const auto p=val(); if(p!="auto" && p!="off") throw std::invalid_argument("vae parallel must be auto or off"); a.vae_parallel=p=="auto"; }
        else if(k=="--lazy-prepare") a.eager_prepare=false;
        else if(k=="--pair-split-tail") { const auto v=val(); if(v=="auto") a.split_tail=kSplitAuto; else { a.split_tail=integer(v); if(a.split_tail>=100) throw std::invalid_argument("--pair-split-tail must be auto or 0..99"); } }
        else if(k=="--pair-staging") { a.pair.staging(val()); staging_explicit=true; }
        else if(k=="--pair-crc") a.pair.crc(val());
        else if(k=="--pair-kv-fmt") a.pair.kv(val());
        else if(k=="--pair-fc1") {
            const auto v=val();
            if(v!="plain" && v!="fused") throw std::invalid_argument("--pair-fc1 must be plain or fused");
            a.pair_fc1_fused=v=="fused";
        }
        else if(k=="--pair-timing") a.pair_timing=true; else if(k=="--serial-te") a.serial_te=true; else if(k=="--serial-vae") a.serial_vae=true;
        else if(k=="--transport") { a.transport=val(); if(a.transport!="usb4auto" && a.transport!="usb4gpu" && a.transport!="usb4-host") throw std::invalid_argument("image transport must be usb4auto, usb4gpu or usb4-host"); }
        else if(k=="--print-config") a.inspect=true; else if(k=="--decode-latent") a.decode_latent=val(); else if(k=="--latent-only") a.latent_only=true;
        else if(k=="--fast-vae-fp16" || k=="--vae-fp32-gpu" || k=="--vae-fp32-host") {
            const auto decoder = k=="--fast-vae-fp16" ? v::ImageDecoder::fp16 :
                                 k=="--vae-fp32-gpu" ? v::ImageDecoder::fp32_gpu : v::ImageDecoder::fp32_host;
            if (decoder_selected && decoder != a.decoder) throw std::invalid_argument("select one image VAE path");
            a.decoder = decoder;
            decoder_selected = true;
        } else if(k=="--fast-sparse") a.fast_sparse=true;
        else if(k=="--dump-receipts") a.dump_receipts=true;
        else if(k=="--no-te-cache") a.no_te_cache=true;
        else if(k=="--daemon") a.daemon=true;
        else if(k=="--dist") a.dist=true; else if(k=="--attn-score-2p15") a.attn_2p15=true;
        else if(k=="--help") { std::cout<<"strix-h3-image --model MODEL_DIR_OR_FILE [--dit FILE] --prompt TEXT --te-pack TE_PACK [--tokenizer DIR] [--pdd-fused-heads FILE] --width W --height H --seed N [--ref PNG] [--vae FILE] [--output PNG] [--world 2 --rank R --transport usb4gpu|usb4auto|usb4-host] [--parallel auto|sequence|request] [--requests N (same prompt; seed+index)] [--daemon (resident stdin loop: SEED\\tOUTPUT\\tPROMPT)] [--vae-parallel auto|off] [--pair-kv-fmt bf16|i8|i4 (default bf16)] [--pair-split-tail auto|PCT (0..99; auto: 20 up to 2048 packed rows, else 30; 0 = one K/V message per block)] [--pair-fc1 plain|fused (default fused)] [--pair-staging copy|coherent (one K/V message)] [--pair-crc inline|deferred] [--pair-timing] [--serial-te] [--serial-vae] [--lazy-prepare] [--dump-receipts] [--no-te-cache] [--dist] [--vae-fp32-host|--vae-fp32-gpu|--fast-vae-fp16] [--fast-sparse] [--attn-score-2p15] [--print-config] [--latent-only] [--decode-latent LATENT.f32]\n"; std::exit(0); }
        else throw std::invalid_argument("unknown image option");
    }
    a.work=d::image_work(a.parallel,a.requests,a.seed,a.world,a.rank);
    if(!staging_explicit && (!a.work.sequence || (a.split_tail!=kSplitAuto && a.split_tail))) a.pair.coherent=false;
    if(a.pair.coherent && (!a.work.sequence || (a.split_tail!=kSplitAuto && a.split_tail)))
        throw std::invalid_argument("coherent staging requires the sequence pair and --pair-split-tail auto or 0");
    if(a.pair.coherent) a.split_tail=0;
    if(a.model.empty() || a.refs.size()>16 ||
       (a.dist && a.world==2 && !a.work.sequence) || (!a.decode_latent.empty() && (a.world!=1 || a.requests!=1)))
        throw std::invalid_argument("invalid model, rank/world, reference count or unsupported FAST pair route");
    if(a.width>16384 || a.height>16384) throw std::invalid_argument("image side exceeds runner memory admission bound");
    (void)b::ImageConfig::layout(1,a.width,a.height);
    if(std::filesystem::path(a.model).extension()==".safetensors") {
        a.dit=a.model;auto parent=std::filesystem::path(a.model).parent_path();
        a.model=(parent.filename()=="diffusion_models"?parent.parent_path():parent).string();
    }
    if(a.dit.empty()) {
        const std::string base=a.model+"/diffusion_models/minimax_h3_image_pruned_";
        const bool i8=std::filesystem::exists(base+"int8_convrot.safetensors"),w4=std::filesystem::exists(base+"w4a8.safetensors");
        if(i8 && w4) throw std::invalid_argument("image: multiple checkpoints; select --dit FILE");
        a.dit=i8?base+"int8_convrot.safetensors":w4?base+"w4a8.safetensors":a.model+"/transformer";
    }
    if(a.tokenizer.empty()) { const auto* env=strix::envcfg::lookup_unrecorded("H3_TOKENIZER_DIR");a.tokenizer=env?env:a.model+"/tokenizer"; }
    if(a.pdd.empty() && std::filesystem::exists(a.model+"/pdd_fused_heads.safetensors")) a.pdd=a.model+"/pdd_fused_heads.safetensors";
    if(a.vae.empty()) {
        a.vae=a.model+"/vae/minimax_h3_image_vae_fp16.safetensors";
        if(!std::filesystem::exists(a.vae)) a.vae=a.model+"/vae";
    }
    return a;
}
const char* decoder_name(v::ImageDecoder decoder) {
    if (decoder == v::ImageDecoder::fp16) return "FAST-image-vae-fp16-v1";
    if (decoder == v::ImageDecoder::fp32_gpu) return "image-vae-fp32-gpu-products-v1";
    return "image-vae-fp32-host-v1";
}

// One checkpoint inventory per request group. The optional encoder is
// released after the references. Only the selected decoder becomes resident.
struct ImagePipeline {
    explicit ImagePipeline(const std::string& path) : vae(path) {}
    v::ImageVae vae;
#ifdef STRIX_H3_IMAGE_HIP
    std::unique_ptr<v::GpuDecoder> fast;
    v::H16 tile_in;
#endif
    void prepare(const Args& a) {
        if (a.decoder == v::ImageDecoder::fp32_host) {
            vae.prepare_decoder();
            return;
        }
#ifdef STRIX_H3_IMAGE_HIP
        if (a.decoder == v::ImageDecoder::fp16) fast = std::make_unique<v::GpuDecoder>(a.vae, 24, true, true);
        else v::prepare_gpu_image(vae);
#else
        throw std::invalid_argument("selected image VAE requires an H3 HIP build");
#endif
    }
    v::ImageVae::TileFn tile_fn() {
#ifdef STRIX_H3_IMAGE_HIP
        static const bool vae_pipelined = [] {
            const char* raw = strix::envcfg::lookup_unrecorded("STRIX_H3_VAE_PIPELINED");
            return raw && raw[0] == '1' && raw[1] == '\0';
        }();
        if (fast) return [this, pipelined = vae_pipelined](const auto& pq, int h, int w) {
            if (pipelined) {
                tile_in.resize(pq.size());
                for (std::size_t i = 0; i < pq.size(); ++i) tile_in[i] = v::f2h(pq[i]);
                const auto p = fast->decode_call(tile_in, 1, h, w);
                std::vector<float> f(p.size());
                for (std::size_t i = 0; i < f.size(); ++i) f[i] = v::h2f(p[i]);
                return f;
            }
            v::H16 x(pq.size());
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = v::f2h(pq[i]);
            const auto p = fast->decode_call(x, 1, h, w);
            std::vector<float> f(p.size());
            for (std::size_t i = 0; i < f.size(); ++i) f[i] = v::h2f(p[i]);
            return f;
        };
#endif
        return {};
    }
};

#ifdef STRIX_H3_IMAGE_HIP
struct Pixels { int h=0,w=0; std::vector<float> rgb,chw; };
[[maybe_unused]] Pixels read_png(const std::string& file) {
#ifdef STRIX_H3_IMAGE_PNG
    png_image image{}; image.version=PNG_IMAGE_VERSION;
    if(!png_image_begin_read_from_file(&image,file.c_str())) throw std::runtime_error("reference PNG header failed");
    struct Guard { png_image* p; ~Guard(){png_image_free(p);} } guard{&image};
    if(image.width<32 || image.height<32 || image.width>16384 || image.height>16384 || image.width%32 || image.height%32)
        throw std::invalid_argument("reference PNG sides must be multiples of 32 in [32,16384]; pre-resize explicitly");
    image.format=PNG_FORMAT_RGB;
    std::vector<png_byte> raw(PNG_IMAGE_SIZE(image));
    if(!png_image_finish_read(&image,nullptr,raw.data(),0,nullptr)) throw std::runtime_error("reference PNG decode failed");
    Pixels p; p.h=int(image.height);p.w=int(image.width);p.rgb.resize(raw.size());p.chw.resize(raw.size());
    for(std::size_t i=0;i<raw.size();++i) { p.rgb[i]=float(raw[i])/255; p.chw[(i%3)*std::size_t(p.h)*std::size_t(p.w)+i/3]=p.rgb[i]; }
    return p;
#else
    (void)file; throw std::runtime_error("PNG reference input requires a build with libpng");
#endif
}
#endif
template<class T> std::uint64_t hash(const std::vector<T>& x) {
    const auto* bytes=reinterpret_cast<const unsigned char*>(x.data()); std::uint64_t h=14695981039346656037ULL;
    for(std::size_t i=0;i<x.size()*sizeof(T);++i) h=(h^bytes[i])*1099511628211ULL;
    return h;
}
void write_f32(const std::string& name,const std::vector<float>& values) {
    std::ofstream f(name,std::ios::binary); f.write(reinterpret_cast<const char*>(values.data()),std::streamsize(values.size()*4));
    if(!f) throw std::runtime_error("image receipt write failed");
}
#ifdef STRIX_H3_IMAGE_HIP
std::string request_output(const Args& a,std::uint32_t index) {
    if(a.requests==1) return a.output;
    const std::filesystem::path p(a.output);
    return (p.parent_path()/(p.stem().string()+".request-"+std::to_string(index)+p.extension().string())).string();
}
namespace te=strix::h3::te;
std::vector<std::uint16_t> narrow(const std::vector<float>& x) {
    std::vector<std::uint16_t> y(x.size()); for(std::size_t i=0;i<x.size();++i) y[i]=b::tob(x[i]);return y;
}
std::vector<float> widen(const std::vector<std::uint16_t>& x) {
    std::vector<float> y(x.size());for(std::size_t i=0;i<x.size();++i)y[i]=b::bf(x[i]);return y;
}
int run(const Args& a,const b::ImageConfig& cfg) {
    const bool write_receipts=a.dump_receipts && a.work.writes_output;
    if(a.work.requests.empty()) { std::cout<<"{\"image_rank_idle\":true}\n"; return 0; }
    if(a.te_pack.empty() || (!a.daemon && a.prompt.empty())) throw std::invalid_argument("execution needs --te-pack and --prompt");
    std::string active_prompt = a.prompt;
    const auto started=std::chrono::steady_clock::now();
    auto stage=[&](const char* name,std::chrono::steady_clock::time_point begin) {
        std::cout<<"{\"image_stage\":\""<<name<<"\",\"rank\":"<<a.rank<<",\"seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<"}\n";
    };
    auto stage_start=started;
    // Sequence pair: USB4 pairing (stream discovery, cable measurement) runs alongside TE and DiT residency; the
    // input/policy agreement and direct setup still happen after both, before any collective.
    const auto link_opt=d::pair_link_options(a.rank);
    d::PairLinkJob link;
    if(a.work.sequence) {
        if(a.split_tail) d::prepare_split_chunks();
        link=d::start_pair_link(link_opt);
    }
    std::vector<Pixels> refs; std::vector<b::RefBlock> shapes;
    for(const auto& file:a.refs) { refs.push_back(read_png(file)); const auto& p=refs.back();shapes.push_back({b::RefBlock::image,1,unsigned(p.h/16),unsigned(p.w/16),0}); }
    std::vector<float> conditions;
    std::unique_ptr<ImagePipeline> image;
    if (!refs.empty() || !a.latent_only) image = std::make_unique<ImagePipeline>(a.vae);
    if(!refs.empty()) {
        auto& vae = image->vae;
        std::unique_ptr<v::enc::GpuEncoder> fast;
        if(a.decoder==v::ImageDecoder::fp16) fast=std::make_unique<v::enc::GpuEncoder>(a.vae);
        v::ImageVae::TileFn fn;
        if(fast) fn=[&](const auto& tile,int h,int w) { const auto m=fast->moments(v::enc::normalize_pixels(tile,h,w)); std::vector<float> f(m.v.size());for(std::size_t i=0;i<f.size();++i)f[i]=v::h2f(m.v[i]);return f; };
        for(const auto& p:refs) {
            const auto z=vae.encode(p.chw,p.h,p.w,fn);
            // Each reference restarts the conditioning augmentation RNG, as the shared payload policy specifies.
            b::TorchCpuGenerator rng(0); const auto noise=rng.randn(std::size_t(p.h/32)*std::size_t(p.w/32)*96);
            const auto rows=b::cond_video_rows(z.data(),1,unsigned(p.h/16),unsigned(p.w/16),b::kVisualCondT,noise.data());
            conditions.insert(conditions.end(),rows.begin(),rows.end());
        }
        vae.release_encoder();
    }
    stage("reference_vae",stage_start);stage_start=std::chrono::steady_clock::now();
    std::vector<std::uint16_t> text; std::vector<std::int64_t> tags;
    auto te_cache_dir = [&]() -> std::filesystem::path {
        if (const auto* e = strix::envcfg::lookup_unrecorded("STRIX_H3_TE_CACHE_DIR"); e && *e) return e;
        if (const auto* x = strix::envcfg::lookup_unrecorded("XDG_CACHE_HOME"); x && *x) return std::filesystem::path(x) / "strix-h3-te";
        if (const auto* h = strix::envcfg::lookup_unrecorded("HOME"); h && *h) return std::filesystem::path(h) / ".cache" / "strix-h3-te";
        if (const auto* l = strix::envcfg::lookup_unrecorded("LOCALAPPDATA"); l && *l) return std::filesystem::path(l) / "strix-h3-te";
        return {};
    };
    auto te_cache_key = [&]() -> std::string {
        std::string key_in;
        if (te::is_comfy_single_file(a.te_pack)) {
            if (!std::filesystem::exists(a.te_pack)) return {};
            key_in = te::comfy_header_digest(a.te_pack);
        } else {
            const auto manifest = std::filesystem::path(a.te_pack) / "te-pack.json";
            if (!std::filesystem::exists(manifest)) return {};
            key_in = strix::core::sha256_file_hex(manifest.string());
        }
        key_in += '|';
        key_in += te::TextEncoder::requested_identity();
        if (!a.refs.empty()) {
            key_in += '|';
            key_in += te::VisionTower::requested_identity();
        }
        key_in += '|';
        const auto tok_json = std::filesystem::path(a.tokenizer) / "tokenizer.json";
        if (std::filesystem::exists(tok_json)) key_in += strix::core::sha256_file_hex(tok_json.string());
        key_in += '|';
        key_in += active_prompt;
        for (const auto& rf : a.refs) {
            key_in += '|';
            key_in += strix::core::sha256_file_hex(rf);
        }
        return strix::core::sha256_hex(key_in.data(), key_in.size());
    };
    auto try_load_te_cache = [&](const std::filesystem::path& file) -> bool {
        std::ifstream f(file, std::ios::binary);
        if (!f) return false;
        char magic[4]{};
        std::uint32_t ver = 0;
        std::uint64_t tn = 0, gn = 0;
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&ver), sizeof(ver));
        f.read(reinterpret_cast<char*>(&tn), sizeof(tn));
        f.read(reinterpret_cast<char*>(&gn), sizeof(gn));
        if (!f || std::memcmp(magic, "H3TE", 4) != 0 || ver != 1 || tn == 0 || tn % 5120 != 0) return false;
        std::vector<std::uint16_t> tbuf(tn);
        std::vector<std::int64_t> gbuf(gn);
        f.read(reinterpret_cast<char*>(tbuf.data()), std::streamsize(tn * sizeof(std::uint16_t)));
        f.read(reinterpret_cast<char*>(gbuf.data()), std::streamsize(gn * sizeof(std::int64_t)));
        if (!f) return false;
        text = std::move(tbuf);
        tags = std::move(gbuf);
        return true;
    };
    auto save_te_cache = [&](const std::filesystem::path& file) {
        std::error_code ec;
        std::filesystem::create_directories(file.parent_path(), ec);
        if (ec) return;
        const auto tmp = file.string() + ".tmp." + std::to_string(a.rank);
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[4] = {'H', '3', 'T', 'E'};
            const std::uint32_t ver = 1;
            const std::uint64_t tn = text.size(), gn = tags.size();
            f.write(magic, 4);
            f.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
            f.write(reinterpret_cast<const char*>(&tn), sizeof(tn));
            f.write(reinterpret_cast<const char*>(&gn), sizeof(gn));
            f.write(reinterpret_cast<const char*>(text.data()), std::streamsize(tn * sizeof(std::uint16_t)));
            f.write(reinterpret_cast<const char*>(tags.data()), std::streamsize(gn * sizeof(std::int64_t)));
            if (!f) return;
        }
        std::filesystem::rename(tmp, file, ec);
    };
    auto run_te=[&] {
        std::filesystem::path cache_file;
        std::string cache_key;
        if (!a.no_te_cache) {
            const auto dir = te_cache_dir();
            if (!dir.empty()) {
                cache_key = te_cache_key();
                if (!cache_key.empty()) {
                    cache_file = dir / (cache_key + ".h3te");
                    if (try_load_te_cache(cache_file)) {
                        std::cout << "{\"image_te_cache\":\"hit\",\"key\":\"" << cache_key << "\"}\n";
                        return;
                    }
                    std::cout << "{\"image_te_cache\":\"miss\",\"key\":\"" << cache_key << "\"}\n";
                }
            }
        }
        auto tok=te::Tokenizer::load(a.tokenizer);
        std::vector<te::RefItem> items(refs.size());
        const auto prompt=refs.empty() || active_prompt.rfind("Edit <Picture",0)==0 ? active_prompt : "Edit <Picture 1>. "+active_prompt;
        const auto pres=te::present(*tok,prompt,0,items);
        auto encoder=te::TextEncoder::load(a.te_pack,50);
        std::unique_ptr<te::VisionTower> vision;
        std::vector<te::Frames> frames;
        if(!refs.empty()) vision=te::VisionTower::load(a.te_pack);
        const auto processor_path=a.model+"/processor/preprocessor_config.json";
        const auto processor=std::filesystem::exists(processor_path)?b::read_json_file(processor_path):
            strix::h3::fixture::JsonParser(R"({"size":{"shortest_edge":65536,"longest_edge":16777216},"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]})").parse();
        const auto min_pixels=processor.at("size").at("shortest_edge").num();
        const auto max_pixels=processor.at("size").at("longest_edge").num();
        if(processor.at("patch_size").num()!=16 || processor.at("temporal_patch_size").num()!=2 || processor.at("merge_size").num()!=2 ||
           !std::isfinite(min_pixels) || !std::isfinite(max_pixels) || min_pixels<1024 || max_pixels<min_pixels || max_pixels>16777216 ||
           std::floor(min_pixels)!=min_pixels || std::floor(max_pixels)!=max_pixels)
            throw std::invalid_argument("image: unsupported vision processor geometry");
        for(const auto* key:{"image_mean","image_std"}) {
            const auto& values=processor.at(key).arr();
            if(values.size()!=3 || std::any_of(values.begin(),values.end(),[](const auto& value){return value.num()!=0.5;}))
                throw std::invalid_argument("image: unsupported vision normalization");
        }
        for (auto& p : refs) frames.push_back({1, p.h, p.w, a.daemon ? p.rgb : std::move(p.rgb), int(min_pixels), int(max_pixels)});
        std::vector<std::int32_t> presented_tags;
        const auto hidden = te::encode_presented(*encoder, vision.get(), pres, frames, {}, nullptr, nullptr, &presented_tags);
        text = narrow(hidden);
        tags.assign(presented_tags.begin(), presented_tags.end());
        if (!cache_file.empty()) save_te_cache(cache_file);
    }; // TE and vision residency end inside run_te.
    // Sequence pair and eager single node: TE runs on its own thread while the DiT checkpoint is read and made resident
    // (the same TE and DiT arithmetic; peak memory holds both). The admission check keeps the free memory seen before
    // both. The single-node block weights do not depend on the row count, which needs the TE's text length.
    const bool single_eager=!a.work.sequence && !a.dist && a.eager_prepare;
    const bool te_alongside=(a.work.sequence || single_eager) && !a.serial_te && !a.daemon;
    std::size_t free_before=0,total_before=0;
    std::future<strix::h3::Timed<void>> te_job;
    if(te_alongside) {
        if(hipMemGetInfo(&free_before,&total_before)!=hipSuccess) throw std::runtime_error("image: memory inspection failed");
        te_job=strix::h3::start_alongside([&run_te] { run_te(); });
    } else if(!a.daemon) {
        run_te();
        refs.clear(); refs.shrink_to_fit();
        stage("text_encoder",stage_start);stage_start=std::chrono::steady_clock::now();
    }
    b::SafeTensors st(a.dit,b::CheckpointNames::image_dit);
    std::cout<<"{\"image_checkpoint\":\""<<b::image_operand_identity(st)<<"\",\"timestep\":\""
             <<(st.find("adaln_t_table")?"checkpoint-curve-finite":"raw-mlp-finite")<<"\"}\n";
    auto g=b::load_global(st,b::ImageConfig::weights_policy(st));
    if(!a.pdd.empty()) { b::SafeTensors pdd(a.pdd); b::load_image_pdd(g,pdd,cfg); }
    else {
        if(g.pdd_steps!=6) throw std::invalid_argument("image: checkpoint needs six complete heads or --pdd-fused-heads FILE");
        // Detect raw PDD offset bank (base head[0] + small residual delta heads[1..5]) and fuse in place.
        const std::size_t out=b::kVideoPatch, k=g.video_out.k, slice=out*k;
        double sum0=0.0, sum_rest=0.0;
        for(std::size_t j=0;j<slice;++j) sum0+=double(g.video_out.w[j])*g.video_out.w[j];
        for(std::size_t i=1;i<6;++i) for(std::size_t j=0;j<slice;++j) { const double v=g.video_out.w[i*slice+j]; sum_rest+=v*v; }
        const double rms0=std::sqrt(sum0/double(slice)), rms_rest=std::sqrt(sum_rest/double(5*slice));
        if(rms0>0.0 && rms_rest<0.15*rms0) {
            for(std::size_t i=1;i<6;++i) {
                for(std::size_t j=0;j<slice;++j) g.video_out.w[i*slice+j]+=g.video_out.w[j];
                for(std::size_t j=0;j<out;++j) g.video_out.b[i*out+j]+=g.video_out.b[j];
            }
            std::cout<<"{\"image_pdd\":\"fused-raw-offset-bank\",\"rms0\":"<<rms0<<",\"rms_rest\":"<<rms_rest<<"}\n";
        }
        g.pdd_fused=true;
    }
    b::ImageBlockSource source(st,g,cfg);
    std::unique_ptr<d::DeviceModel> early_model;
    std::unique_ptr<b::DeviceForward> forward_owner;  // single node: driver and resident linear weights
    std::unique_ptr<b::GemmDeviceLinear> linear_owner;
    if(te_alongside) {
        const auto residency_start=std::chrono::steady_clock::now();
        if(a.work.sequence) early_model=std::make_unique<d::DeviceModel>(g,source,50,!a.pair_fc1_fused);
        else {
            forward_owner=std::make_unique<b::DeviceForward>(g);
            linear_owner=std::make_unique<b::GemmDeviceLinear>(0); // rows set once the text length is known
            forward_owner->prepare(source,*linear_owner);
        }
        stage("dit_residency_alongside_te",residency_start);
        const auto te_seconds=te_job.get().seconds;
        refs.clear(); refs.shrink_to_fit();
        std::cout<<"{\"image_stage\":\"text_encoder\",\"rank\":"<<a.rank<<",\"seconds\":"<<te_seconds<<",\"alongside_dit\":true}\n";
        stage("te_and_dit_residency",stage_start);
    }
    b::FlashDeviceAttention attention;
    std::vector<std::vector<float>> latents;
    std::unique_ptr<strix::dist::Communicator> comm;
    struct AbortPair {
        std::unique_ptr<strix::dist::Communicator>& comm;
        ~AbortPair() { if(std::uncaught_exceptions() && comm) comm->cancel_pending("image: request failed"); }
    } abort_pair{comm};
    std::uint64_t control_sequence=0;
    auto agree=[&](const auto& mine,std::uint32_t tag) {
        if(!comm) return;
        auto peer=mine;
        comm->exchange_host(std::as_bytes(std::span(mine)),std::as_writable_bytes(std::span(peer)),
            strix::dist::Tag{static_cast<std::uint32_t>(strix::dist::TagKind::control),tag,control_sequence++});
        if(mine!=peer) throw std::runtime_error("image: pair input, policy or output identity mismatch");
    };
    static const bool allow_i4_split = [] {
        const char* raw = strix::envcfg::lookup_unrecorded("STRIX_H3_I4_SPLIT_TAIL");
        return raw && raw[0] == '1' && raw[1] == '\0';
    }();
    static const bool allow_i4_prune = [] {
        const char* raw = strix::envcfg::lookup_unrecorded("STRIX_H3_I4_PRUNE");
        return raw && raw[0] == '1' && raw[1] == '\0';
    }();
    const std::uint64_t kv_setup_word = static_cast<std::uint64_t>(a.pair.kv_fmt) |
        (allow_i4_split ? (1ULL << 8) : 0ULL) | (allow_i4_prune ? (1ULL << 9) : 0ULL);
    auto json_escape = [](const std::string& in) {
        std::string out;
        out.reserve(in.size());
        for (unsigned char c : in) {
            if (c == '\\' || c == '"') { out.push_back('\\'); out.push_back(static_cast<char>(c)); }
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else if (c < 0x20U) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
            else out.push_back(static_cast<char>(c));
        }
        return out;
    };
    if(a.daemon) {
        // S1: resident daemon loop keeping DiT, VAE and pair USB4 link alive across prompts/seeds/outputs.
        // Stdin protocol: one line per request "SEED\tOUTPUT\tPROMPT", or "QUIT" to exit cleanly.
        if(!a.latent_only) {
            const auto vae_t0=std::chrono::steady_clock::now();
            image->prepare(a);
            stage("vae_load",vae_t0);
        }
        if(!forward_owner) forward_owner=std::make_unique<b::DeviceForward>(g);
        auto& forward=*forward_owner;
        if(a.attn_2p15) forward.set_attn_score_limit(b::kAttnScoreLimitExtended);
        std::unique_ptr<b::SparseAccel> sparse;
        if(a.fast_sparse) { sparse=std::make_unique<b::SparseAccel>(0.75F,1,2,"39-42"); b::AccelOptions opt; opt.sparse=sparse.get(); forward.set_accel(opt); }
        std::unique_ptr<d::DeviceModel> model;
        std::unique_ptr<d::DeviceDistRank> rank;
        std::unique_ptr<d::DistAccel> dist_accel;
        std::uint32_t resident_seq_len=0;
        const auto fn=a.latent_only ? v::ImageVae::TileFn{} : image->tile_fn();
        v::ImageVae::TileDispatch dispatch;
        if(a.work.sequence && a.vae_parallel) dispatch=[&](const auto& sizes,const auto& eval) {
            const d::ImageTileExchange layout(sizes);
            std::vector<std::vector<float>> tiles(sizes.size());
            for(auto i=layout.first(a.rank);i<layout.last(a.rank);++i) tiles[i]=eval(i);
            const auto mine=layout.pack(a.rank,tiles); std::vector<float> peer(mine.size());
            comm->exchange_host(std::as_bytes(std::span(mine)),std::as_writable_bytes(std::span(peer)),
                strix::dist::Tag{static_cast<std::uint32_t>(strix::dist::TagKind::raw_slots),0x56U,control_sequence++});
            return a.rank==0?layout.merge(mine,peer):layout.merge(peer,mine);
        };
        const auto base_L=b::ImageConfig::layout(0,a.width,a.height,shapes);
        d::DeviceRunOptions run_options;
        run_options.coherent_kv=a.pair.coherent;
        run_options.kv_fmt=a.pair.kv_fmt;
        run_options.hashes=false;
        run_options.score_bound=a.attn_2p15?d::kScoreBoundExtended:d::kScoreBound;
        run_options.timing=a.work.sequence && a.pair_timing;
        run_options.prune_sparse_kv=a.work.sequence && a.fast_sparse && (a.pair.kv_fmt==d::KvFmt::bf16 || (allow_i4_prune && a.pair.kv_fmt==d::KvFmt::i4));
        if(a.work.sequence || a.dist) {
            model=early_model?std::move(early_model):std::make_unique<d::DeviceModel>(g,source,50,!a.pair_fc1_fused);
            if(a.fast_sparse) {
                dist_accel=std::make_unique<d::DistAccel>(nullptr,false);
                strix::h3::levers::sparse::Params sp_params;
                sp_params.tau=0.75F; sp_params.dense_calls=1U; sp_params.dense_layers=2U;
                sp_params.dense_layer_mask=strix::h3::levers::sparse::layer_mask("39-42");
                dist_accel->set_sparse(sp_params);
            }
        } else if(a.eager_prepare) {
            if(!linear_owner) linear_owner=std::make_unique<b::GemmDeviceLinear>(base_L.seq_len);
            forward.prepare(source,*linear_owner);
        }
        d::ForwardTables tables;
        std::cout<<"{\"image_daemon_ready\":true,\"rank\":"<<a.rank<<",\"world\":"<<a.world
                 <<",\"width\":"<<a.width<<",\"height\":"<<a.height<<"}"<<std::endl;
        std::string line;
        std::uint64_t req_idx=0;
        while(std::getline(std::cin,line)) {
            if(!line.empty() && line.back()=='\r') line.pop_back();
            if(line.empty()) continue;
            if(line=="QUIT") break;
            const auto t1=line.find('\t');
            const auto t2=(t1==std::string::npos)?std::string::npos:line.find('\t',t1+1);
            if(t1==std::string::npos || t2==std::string::npos) {
                std::cout<<"{\"image_daemon_error\":\"expected SEED\\\\tOUTPUT\\\\tPROMPT\"}"<<std::endl;
                continue;
            }
            const auto req_t0=std::chrono::steady_clock::now();
            std::uint32_t req_seed=0;
            try { req_seed=integer(line.substr(0,t1)); }
            catch(const std::exception&) {
                std::cout<<"{\"image_daemon_error\":\"invalid_seed\"}"<<std::endl;
                continue;
            }
            const std::string req_output=line.substr(t1+1,t2-t1-1);
            active_prompt=line.substr(t2+1);
            if(req_output.empty() || active_prompt.empty()) {
                std::cout<<"{\"image_daemon_error\":\"empty_output_or_prompt\"}"<<std::endl;
                continue;
            }
            run_te();
            const auto text_len=static_cast<std::uint32_t>(text.size()/5120);
            const auto L=b::ImageConfig::layout(text_len,a.width,a.height,shapes);
            run_options.pair_split_tail_pct=a.work.sequence?split_tail_for(a.split_tail,L.seq_len):0U;
            if(a.work.sequence || a.dist) {
                if(!rank) {
                    resident_seq_len=L.seq_len;
                    const auto split=a.fast_sparse ? d::Split::sparse(L.seq_len) : d::Split::of(L.seq_len);
                    if(a.work.sequence) {
                        const auto link_start=std::chrono::steady_clock::now();
                        auto paired=std::move(link.get().value);
                        stage("pair_link_wait",link_start);
                        const std::array<std::uint64_t,24> setup={0x4833495331370004ULL,run_options.pair_split_tail_pct,a.width,a.height,0,L.seq_len,
                            hash(text),hash(conditions),hash(cfg.sigmas),std::uint64_t(a.decoder),std::uint64_t(a.attn_2p15),
                            1,std::uint64_t(a.vae_parallel),std::uint64_t(a.latent_only),hash(g.inv_freq),
                            hash(g.video_out.w),hash(g.video_out.b),hash(L.position_ids),hash(tags),
                            std::uint64_t(a.transport!="usb4-host"),sizeof(float),std::uint64_t(a.pair_fc1_fused),0ULL,
                            kv_setup_word};
                        const auto ty=v::split_tiles(int(a.height)),tx=v::split_tiles(int(a.width));
                        std::vector<std::size_t> sizes;
                        for(auto hh:ty.len) for(auto ww:tx.len) sizes.push_back(std::size_t(3)*std::size_t(hh)*std::size_t(ww));
                        const auto vae_bytes=d::ImageTileExchange(sizes).elements()*sizeof(float);
                        std::string receipt;
                        comm=d::open_pair(paired,link_opt,strix::dist::Group{a.rank,2,0x483349U,0x4833494d47ULL},
                            std::max({split.message_bytes(),vae_bytes,std::size_t(1024)}),a.transport!="usb4-host",a.pair,setup,receipt);
                        std::cerr<<"image daemon transport: "<<receipt<<"\nimage effective transport: "<<comm->transport_name()<<'\n';
                    }
                    rank=std::make_unique<d::DeviceDistRank>(*model,split,d::Role{a.work.sequence?a.rank:0U,a.work.sequence?2U:1U,false},comm.get());
                } else if(L.seq_len!=resident_seq_len) {
                    std::cout<<"{\"image_daemon_error\":\"seq_len_mismatch\",\"expected\":"<<resident_seq_len<<",\"got\":"<<L.seq_len<<"}"<<std::endl;
                    continue;
                }
            } else {
                if(!linear_owner) linear_owner=std::make_unique<b::GemmDeviceLinear>(L.seq_len);
                else linear_owner->set_max_rows(L.seq_len);
            }
            text=forward.refine_text(text.data(),text_len,attention);
            if(sparse) forward.reset_accel_run();
            if(dist_accel) dist_accel->begin_run();
            b::StreamInputs input; input.T=1; input.H=a.height/16; input.W=a.width/16; input.text=text; input.cond_video=conditions;
            b::TorchCpuGenerator rng(req_seed);
            const auto noise=rng.randn(std::size_t(24)*input.H*input.W);
            agree(std::array<std::uint64_t,5>{req_idx,req_seed,hash(noise),hash(text),hash(tags)},0x4AU);
            const bool resident=!rank && !a.dump_receipts && conditions.empty() && strix::envcfg::h3_device_euler();
            const auto result=b::sample_image_steps(cfg,noise,input,resident,
                [&](const b::AvState& x,float sigma,b::ImageEulerStep* euler) {
                if(!euler) input.video_x=narrow(x.video);
                const auto plan=b::ForwardPlan::build(L,sigma,tags,b::ImageConfig::plan_policy());
                const b::PddContext pc{cfg.sigmas,sigma,1,1,euler}; b::StreamOutputs out;
                if(rank) {
                    tables.update(g,L,plan);
                    auto f=rank->forward(L,plan,input,tables,50,run_options,dist_accel.get(),&pc);
                    out=std::move(f.out);
                } else {
                    out=forward.run(source,L,plan,input,*linear_owner,attention,nullptr,&pc);
                }
                return b::AvState{widen(out.video_neg_v),{}};
            });
            agree(std::array<std::uint64_t,2>{req_idx,hash(result.video)},0x4CU);
            if(!a.latent_only) {
                const auto pixels=image->vae.decode(result.video,int(a.height),int(a.width),fn,dispatch);
                agree(std::array<std::uint64_t,2>{req_idx,hash(pixels)},0x4DU);
                if(a.work.writes_output) {
                    std::vector<std::uint8_t> rgb(pixels.size()); const auto plane=std::size_t(a.height)*a.width;
                    for(std::size_t i=0;i<rgb.size();++i) rgb[i]=static_cast<std::uint8_t>(std::clamp(std::nearbyint(pixels[(i%3)*plane+i/3]*255),0.0F,255.0F));
                    strix::h3::io::write_png(req_output,rgb.data(),int(a.width),int(a.height));
                }
            }
            const double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-req_t0).count();
            std::cout<<"{\"image_daemon_complete\":true,\"request\":"<<req_idx<<",\"seed\":"<<req_seed
                     <<",\"output\":\""<<json_escape(req_output)<<"\",\"seconds\":"<<sec<<"}"<<std::endl;
            ++req_idx;
        }
        return 0;
    }
    const auto text_len=static_cast<std::uint32_t>(text.size()/5120);
    const auto L=b::ImageConfig::layout(text_len,a.width,a.height,shapes);
    const std::uint32_t split_tail=split_tail_for(a.split_tail,L.seq_len);
    std::size_t free_bytes=free_before,total_bytes=total_before;
    if(!te_alongside && hipMemGetInfo(&free_bytes,&total_bytes)!=hipSuccess) throw std::runtime_error("image: memory inspection failed");
    const std::uint64_t latent_hold=a.latent_only?0:std::uint64_t(a.work.requests.size())*24*(a.height/16)*(a.width/16)*sizeof(float);
    const auto vae_load = a.latent_only ? 0 : image->vae.plan().load_bytes(a.decoder);
    const bool want_overlap = !a.latent_only && !a.serial_vae;
    const bool vae_alongside = b::ImageConfig::admit_overlap(L.seq_len, free_bytes, latent_hold, vae_load, want_overlap);
    std::cout << "{\"image_vae\":\"" << decoder_name(a.decoder) << "\",\"load_bytes\":" << vae_load
              << ",\"alongside_dit\":" << (vae_alongside ? "true" : "false")
              << ",\"overlap_declined\":" << (want_overlap && !vae_alongside ? "true" : "false") << "}\n";
    auto load_vae = [&] { image->prepare(a); };
    std::future<strix::h3::Timed<void>> vae_job;
    {
        if(!forward_owner) forward_owner=std::make_unique<b::DeviceForward>(g);
        auto& forward=*forward_owner;
        if(a.attn_2p15) forward.set_attn_score_limit(b::kAttnScoreLimitExtended);
        text=forward.refine_text(text.data(),text_len,attention);
        std::unique_ptr<b::SparseAccel> sparse;
        if(a.fast_sparse) { sparse=std::make_unique<b::SparseAccel>(0.75F,1,2,"39-42"); b::AccelOptions opt; opt.sparse=sparse.get();forward.set_accel(opt);forward.reset_accel_run(); }
        // fused fc1+SwiGLU where the operand allows (int8_convrot), else fc1+K5
        if(linear_owner) linear_owner->set_max_rows(L.seq_len); else linear_owner=std::make_unique<b::GemmDeviceLinear>(L.seq_len);
        auto& linear=*linear_owner;
        std::unique_ptr<d::DeviceModel> model;
        std::unique_ptr<d::DeviceDistRank> rank;
        std::unique_ptr<d::DistAccel> dist_accel;
        const auto prepare_start=std::chrono::steady_clock::now();
        if(a.work.sequence || a.dist) {
            const auto split=a.fast_sparse ? d::Split::sparse(L.seq_len) : d::Split::of(L.seq_len);
            if(a.fast_sparse) {
                dist_accel=std::make_unique<d::DistAccel>(nullptr,false);
                strix::h3::levers::sparse::Params sp_params;
                sp_params.tau=0.75F; sp_params.dense_calls=1U; sp_params.dense_layers=2U;
                sp_params.dense_layer_mask=strix::h3::levers::sparse::layer_mask("39-42");
                dist_accel->set_sparse(sp_params);
            }
            // Residency before the pair agreement (the pairing itself started at entry, on its own thread).
            model=early_model?std::move(early_model):std::make_unique<d::DeviceModel>(g,source,50,!a.pair_fc1_fused);
            std::uint64_t fused_blocks=0;
            for(std::uint32_t i=0;i<model->num_blocks();++i)
                if(model->fc1_fused(i)) fused_blocks|=std::uint64_t{1}<<i;
            std::cerr<<"image pair fc1 requested "<<(a.pair_fc1_fused?"fused":"plain")<<", fused block mask "<<fused_blocks<<'\n';
            if(a.work.sequence) {
                const auto link_start=std::chrono::steady_clock::now();
                auto paired=std::move(link.get().value);
                stage("pair_link_wait",link_start);
                // Agree BEFORE direct setup or size-dependent collectives. usb4auto is the
                // GPU-preferred alias; usb4-host is an explicit diagnostic off switch.
                const std::array<std::uint64_t,24> setup={0x4833495331370004ULL,split_tail,a.width,a.height,a.seed,L.seq_len,
                    hash(text),hash(conditions),hash(cfg.sigmas),std::uint64_t(a.decoder),std::uint64_t(a.attn_2p15),
                    a.requests,std::uint64_t(a.vae_parallel),std::uint64_t(a.latent_only),hash(g.inv_freq),
                    hash(g.video_out.w),hash(g.video_out.b),hash(L.position_ids),hash(tags),
                    std::uint64_t(a.transport!="usb4-host"),sizeof(float),std::uint64_t(a.pair_fc1_fused),fused_blocks,
                    kv_setup_word};
                const auto ty=v::split_tiles(int(a.height)),tx=v::split_tiles(int(a.width));
                std::vector<std::size_t> sizes;
                for(auto h:ty.len) for(auto w:tx.len) sizes.push_back(std::size_t(3)*std::size_t(h)*std::size_t(w));
                const auto vae_bytes=d::ImageTileExchange(sizes).elements()*sizeof(float);
                std::string receipt;
                comm=d::open_pair(paired,link_opt,strix::dist::Group{a.rank,2,0x483349U,0x4833494d47ULL},
                    std::max({split.message_bytes(),vae_bytes,std::size_t(1024)}),a.transport!="usb4-host",a.pair,setup,receipt);
                std::cerr<<"image transport: "<<receipt<<"\nimage effective transport: "<<comm->transport_name()<<'\n';
                agree(std::array<std::uint64_t,17>{a.width,a.height,a.seed,L.seq_len,hash(text),hash(conditions),hash(cfg.sigmas),
                    std::uint64_t(a.decoder),std::uint64_t(a.attn_2p15),a.requests,std::uint64_t(a.vae_parallel),std::uint64_t(a.latent_only),
                    hash(g.inv_freq),hash(g.video_out.w),hash(g.video_out.b),hash(L.position_ids),hash(tags)},0x49U);
            }
            rank=std::make_unique<d::DeviceDistRank>(*model,split,d::Role{a.work.sequence?a.rank:0U,a.work.sequence?2U:1U,false},comm.get());
        } else if(a.eager_prepare) {
            forward.prepare(source,linear); // no-op for blocks already made resident alongside the TE
        }
        stage("dit_residency_and_pair",prepare_start);
        if(vae_alongside) vae_job=strix::h3::start_alongside(load_vae);
        d::DeviceRunOptions run_options;
        run_options.coherent_kv=a.pair.coherent;
        run_options.kv_fmt=a.pair.kv_fmt;
        run_options.hashes=false; // retain mandatory device digests/admission; avoid per-block host residual downloads
        run_options.score_bound=a.attn_2p15?d::kScoreBoundExtended:d::kScoreBound;
        run_options.pair_split_tail_pct=a.work.sequence?split_tail:0U; // handshaken in the pair setup above
        run_options.timing=a.work.sequence && a.pair_timing;
        run_options.prune_sparse_kv=a.work.sequence && a.fast_sparse && (a.pair.kv_fmt==d::KvFmt::bf16 || (allow_i4_prune && a.pair.kv_fmt==d::KvFmt::i4));
        b::StreamInputs input;input.T=1;input.H=a.height/16;input.W=a.width/16;input.text=text;input.cond_video=conditions;
        std::cout<<"{\"image_parallel\":\""<<(a.work.sequence?"sequence":"request")<<"\",\"rank\":"<<a.rank
                 <<",\"packed_tokens\":"<<L.seq_len<<",\"local_requests\":"<<a.work.requests.size()<<"}\n";
        d::ForwardTables tables; // per-sigma tables; the layout-only rope is computed and uploaded once
        for(const auto request:a.work.requests) {
            if(sparse) forward.reset_accel_run();
            if(dist_accel) dist_accel->begin_run();
            const auto output=request_output(a,request);
            b::TorchCpuGenerator rng(a.seed+request);
            const auto noise=rng.randn(std::size_t(24)*input.H*input.W);
            agree(std::array<std::uint64_t,2>{request,hash(noise)},0x4AU); // also wake the link before embedding/QKV
            if(write_receipts) write_f32(output+".noise.f32",noise);
            int step=0;
            const bool resident=!rank && !a.dump_receipts && conditions.empty() && strix::envcfg::h3_device_euler();
            const auto result=b::sample_image_steps(cfg,noise,input,resident,
                [&](const b::AvState& x,float sigma,b::ImageEulerStep* euler) {
                const auto begin=std::chrono::steady_clock::now();if(!euler) input.video_x=narrow(x.video);
                if(write_receipts) write_f32(output+".state"+std::to_string(step)+".f32",x.video);
                const auto plan=b::ForwardPlan::build(L,sigma,tags,b::ImageConfig::plan_policy());
                const b::PddContext pc{cfg.sigmas,sigma,1,1,euler};b::StreamOutputs out;
                if(rank) {
                    tables.update(g,L,plan);
                    auto f=rank->forward(L,plan,input,tables,50,run_options,dist_accel.get(),&pc);
                    if(comm) std::cerr<<"image pair request "<<request<<" step "<<step<<" rank "<<a.rank<<": "<<(f.run.coherent_kv?"coherent K/V ":"buffered K/V ")<<f.run.comm_stats<<'\n';
                    if(comm && run_options.timing) {
                        double blk=0,loc=0,ex=0,fin=0;
                        for(const auto& t:f.run.timing) { blk+=t.block_ms;loc+=t.local_ms;ex+=t.exposed_ms;fin+=t.finish_host_ms; }
                        std::cerr<<"image pair timing step "<<step<<" rank "<<a.rank<<": blocks "<<blk<<" ms, K4-end->local-end "<<loc
                                 <<" ms, local-end->rx-ready (exposed) "<<ex<<" ms, host finish "<<fin<<" ms, split tail "<<run_options.pair_split_tail_pct<<"%\n";
                    }
                    out=std::move(f.out);
                }
                else out=forward.run(source,L,plan,input,linear,attention,nullptr,&pc);
                const auto velocity=widen(out.video_neg_v);
                if(a.dump_receipts) {
                    agree(std::array<std::uint64_t,4>{request,std::uint64_t(step),hash(x.video),hash(velocity)},0x4BU);
                    if(write_receipts) write_f32(output+".step"+std::to_string(step)+".f32",velocity);
                }
                std::cout<<"{\"image_step\":"<<step<<",\"request\":"<<request<<",\"rank\":"<<a.rank<<",\"sigma\":"<<sigma;
                if(euler) std::cout<<",\"device_euler\":true";
                else std::cout<<",\"state_hash\":"<<hash(x.video)<<",\"velocity_hash\":"<<hash(velocity);
                std::cout<<",\"seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<"}\n";
                ++step;return b::AvState{velocity,{}};
            });
            agree(std::array<std::uint64_t,2>{request,hash(result.video)},0x4CU);
            if(!rank && strix::envcfg::h3_device_euler())
                std::cout<<"{\"device_euler\":"<<(resident?"true":"false")<<",\"latent_hash\":"<<hash(result.video)<<"}\n";
            if(write_receipts) write_f32(output+".latent.f32",result.video);
            if(!a.latent_only) latents.push_back(result.video);
        }
    }
    linear_owner.reset();forward_owner.reset(); // DiT residency ends before decoding (and before VAE loading with --serial-vae or in the pair)
    stage("dit_load_prepare_refiner_sample",stage_start);stage_start=std::chrono::steady_clock::now();
    if(a.latent_only) { std::cout<<"{\"image_complete\":\"latent-only\",\"seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"}"<<std::endl; return 0; }
    auto vae_set=(vae_job.valid()?std::move(vae_job):strix::h3::start_alongside(load_vae)).get();
    auto& vae = image->vae;
    // nested in vae_and_png (same start); decode+PNG = vae_and_png - vae_load. Alongside sampling: vae_load is the
    // load itself (hidden) and vae_load_wait the part left on the critical path.
    if(vae_alongside) { std::cout<<"{\"image_stage\":\"vae_load\",\"rank\":"<<a.rank<<",\"seconds\":"<<vae_set.seconds<<",\"alongside_dit\":true}\n";
        stage("vae_load_wait",stage_start); }
    else stage("vae_load",stage_start);
    const auto fn = image->tile_fn();
    v::ImageVae::TileDispatch dispatch;
    if(comm && a.vae_parallel) dispatch=[&](const auto& sizes,const auto& eval) {
        const d::ImageTileExchange layout(sizes);
        std::vector<std::vector<float>> tiles(sizes.size());
        for(auto i=layout.first(a.rank);i<layout.last(a.rank);++i) tiles[i]=eval(i);
        const auto mine=layout.pack(a.rank,tiles);std::vector<float> peer(mine.size());
        comm->exchange_host(std::as_bytes(std::span(mine)),std::as_writable_bytes(std::span(peer)),
            strix::dist::Tag{static_cast<std::uint32_t>(strix::dist::TagKind::raw_slots),0x56U,control_sequence++});
        return a.rank==0?layout.merge(mine,peer):layout.merge(peer,mine);
    };
    for(std::size_t j=0;j<latents.size();++j) {
        const auto request=a.work.requests[j];const auto output=request_output(a,request);
        const auto pixels=vae.decode(latents[j],int(a.height),int(a.width),fn,dispatch);
        agree(std::array<std::uint64_t,2>{request,hash(pixels)},0x4DU);
        if(write_receipts) write_f32(output+".rgb.f32",pixels);
        if(a.work.writes_output) {
            std::vector<std::uint8_t> rgb(pixels.size());const auto plane=std::size_t(a.height)*a.width;
            for(std::size_t i=0;i<rgb.size();++i) rgb[i]=static_cast<std::uint8_t>(std::clamp(std::nearbyint(pixels[(i%3)*plane+i/3]*255),0.0F,255.0F));
            strix::h3::io::write_png(output,rgb.data(),int(a.width),int(a.height));
        }
    }
    stage("vae_and_png",stage_start);
    std::cout<<"{\"image_complete\":true,\"seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"}\n";
    return 0;
}
#endif
}
int main(int argc,char** argv) try {
    const auto a=parse(argc,argv);const auto cfg=b::ImageConfig::load(a.model);
    if(a.inspect) {
        std::string operand="pending-checkpoint",timestep="pending-checkpoint";
        bool available=std::filesystem::is_regular_file(a.dit);
        if(std::filesystem::is_directory(a.dit)) for(const auto& e:std::filesystem::directory_iterator(a.dit))
            available=available || e.path().extension()==".safetensors";
        if(available) { b::SafeTensors st(a.dit,b::CheckpointNames::image_dit);operand=b::image_operand_identity(st);
            timestep=st.find("adaln_t_table")?"checkpoint-curve-finite":"raw-mlp-finite"; }
        const auto L=b::ImageConfig::layout(0,a.width,a.height);
        std::cout<<"{\"mode\":\"image\",\"audio_enabled\":false,\"image_tokens\":"<<L.seq_len
                 <<",\"reference_count\":"<<a.refs.size()<<",\"packed_tokens\":null,\"steps\":6,\"cfg\":false,\"world\":"<<a.world
                 <<",\"rank\":"<<a.rank<<",\"requests\":"<<a.requests<<",\"local_requests\":"<<a.work.requests.size()
                 <<",\"parallel\":\""<<(a.work.sequence?"sequence":"request")<<"\",\"eager_prepare\":"<<(a.eager_prepare || a.work.sequence || a.dist?"true":"false")
                 <<",\"pair_staging\":\""<<(a.work.sequence?(a.pair.coherent?"coherent":"copy"):"none")<<"\""
                 <<",\"pair_crc_requested\":\""<<(a.pair.defer_crc?"deferred-if-verified":"inline")<<"\""
                 <<",\"host_chunk_bytes\":"<<(a.work.sequence?d::host_chunk_bytes(a.split_tail!=0):0U)
                 <<",\"pair_fc1\":\""<<(a.work.sequence || a.dist?(a.pair_fc1_fused?"fused":"plain"):"none")<<"\""
                 <<",\"transport\":\""<<(a.work.sequence?a.transport:"none")<<"\",\"transport_effective\":\""<<(a.work.sequence?"pending-pairing":"none")<<"\",\"dist_reference\":"<<(a.dist && !a.work.sequence?"true":"false")
                 <<",\"vae_parallel\":"<<(a.work.sequence && a.vae_parallel && !a.latent_only?"true":"false")
                 <<",\"dit\":\""<<operand<<"\",\"timestep\":\""<<timestep<<"\",\"attention\":\""<<(a.fast_sparse?"FAST-h3-attn-sparse-thr-v1":"h3-flash-dense")
                 <<"\",\"attn_score_limit\":"<<(a.attn_2p15?"\"2^15-extended\"":"\"2^14\"")<<",\"vae\":\""<<decoder_name(a.decoder)
                 <<"\",\"qualification\":\"pending-native-and-fidelity\"}\n";
        return 0;
    }
    if(!a.decode_latent.empty()) {  // Decode the same normalized latent with any selected path.
        std::ifstream f(a.decode_latent,std::ios::binary); if(!f) throw std::runtime_error("missing latent file");
        std::vector<float> z(std::size_t(24)*(a.height/16)*(a.width/16));
        f.read(reinterpret_cast<char*>(z.data()),std::streamsize(z.size()*4)); if(!f || f.peek()!=EOF) throw std::runtime_error("latent size mismatch");
        const auto t0=std::chrono::steady_clock::now();
        ImagePipeline image(a.vae);
        image.prepare(a);
        const auto pixels = image.vae.decode(z, int(a.height), int(a.width), image.tile_fn());
        if(a.dump_receipts) write_f32(a.output+".rgb.f32",pixels);
        std::vector<std::uint8_t> rgb(pixels.size());const auto plane=std::size_t(a.height)*a.width;
        for(std::size_t i=0;i<rgb.size();++i) rgb[i]=static_cast<std::uint8_t>(std::clamp(std::nearbyint(pixels[(i%3)*plane+i/3]*255),0.0F,255.0F));
        strix::h3::io::write_png(a.output,rgb.data(),int(a.width),int(a.height));
        std::cout<<"{\"image_stage\":\""<<(a.decoder==v::ImageDecoder::fp32_host?"host_vae_decode":"gpu_vae_decode")
                 <<"\",\"vae\":\""<<decoder_name(a.decoder)<<"\",\"seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()<<"}"<<std::endl;
        return 0;
    }
#ifdef STRIX_H3_IMAGE_HIP
    return run(a,cfg);
#else
    throw std::runtime_error("execution requires an H3 HIP build; host build supports --print-config");
#endif
} catch(const std::exception& e) { std::cerr<<"image: "<<e.what()<<'\n';return 1; }
