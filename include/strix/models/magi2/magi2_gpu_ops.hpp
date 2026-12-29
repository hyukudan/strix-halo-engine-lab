#pragma once

#include "strix/models/magi2/magi2_pipeline.hpp"
#include "strix/models/magi2/magi2_strix_sharding.hpp"

#include "strix/exec/layer_sweep.hpp"

#include <memory>
#include <utility>

namespace strix::magi2::gpu {

// Host dispatch contract only. Native CUDA/HIP providers must supply every
// operation, synchronize borrowed spans before return and throw on failure.
// The caller owns a request-local backend including inputs, streams and outputs.
struct Partition {
    unsigned ranks = 1;
    unsigned rank = 0;

    sharding::Range heads() const {
        if (ranks == 1 && rank == 0) return {0, uma::heads};
        if (ranks == 2 && rank < ranks) return sharding::EP2::heads[rank];
        throw std::invalid_argument("MAGI-2 requires single or ep2-hybrid rank");
    }
};

struct Conditioning {
    virtual ~Conditioning() = default;
    std::size_t text_rows{};
};

struct TextEncoder {
    virtual ~TextEncoder() = default;
    virtual std::unique_ptr<Conditioning> encode(const TextRequest&) = 0;
};

// A session owns scratch, routes and resident weights. EP2 partitions attention
// and FFN projections and restricts split/router/merge to Partition::heads().
// reduce exchanges and combines BF16 branch partials in session scratch before
// the corresponding mHC post operation. Transport failures must abort both peers.
struct DitSession {
    virtual ~DitSession() = default;
    virtual std::vector<float> embed(const dit::Evaluation&) = 0;
    virtual dit::Weights bind(Bytes block, dit::Op, Bytes expert) = 0;
    virtual uma::Counts assignments(Bytes head) = 0;
    // Streaming sessions own one run per evaluation. Destroy it before its banks.
    virtual exec::LayerSweep* sweep() = 0;
    virtual void residency(Bytes routed_layer, Bytes head, const uma::Counts&) = 0;
    virtual void execute(Bytes block, dit::Op, std::span<float>, const dit::Weights&, Bytes expert) = 0;
    virtual void reduce(Bytes block, sharding::Phase) = 0;
    virtual dit::Latents velocity(const dit::Evaluation&, std::span<const float>) = 0;
};

struct Backend {
    virtual ~Backend() = default;
    virtual std::pair<Bytes, Bytes> stage_bytes(Stage, Partition) = 0;
    virtual std::unique_ptr<TextEncoder> load_qwen35(const std::filesystem::path&, const gguf::FileInfo&) = 0;
    virtual std::unique_ptr<DitSession> load_nvfp4(const safetensors::Checkpoint&,
                                                   const Conditioning&, Partition, const ModelConfig&) = 0;
    virtual void load_vae(const VaeAsset&) = 0;
    virtual std::vector<float> encode_wan22() = 0;
    virtual void encode_references(VaeCodec, dit::References&) = 0;
    virtual void decode_turbo(std::span<const float>) = 0;
    virtual void decode_ear(std::span<const float>) = 0;
    // vae_detail::execute also releases a partially loaded codec.
    virtual void release_vae(VaeCodec) noexcept = 0;
};

class GpuOps {
    Backend& backend_;
    Partition partition_;
    VaeCodec codec_{};
    std::vector<float> image_;
    dit::Latents latent_;

    struct Encoder {
        std::unique_ptr<TextEncoder> owner;
        auto encode(const TextRequest& request) {
            auto result = owner->encode(request);
            if (!result) throw std::runtime_error("missing MAGI-2 text conditioning");
            return result;
        }
    };

    struct Adapter {
        std::unique_ptr<DitSession> session;
        Partition partition;

        bool local(Bytes head) const {
            return head < uma::heads && partition.heads().owns(static_cast<unsigned>(head));
        }
        auto embed(const dit::Evaluation& in) { return session->embed(in); }
        uma::Counts assignments(Bytes head) {
            return local(head) ? session->assignments(head) : uma::Counts{};
        }
        void residency(Bytes layer, Bytes head, const uma::Counts& rows) {
            if (local(head)) session->residency(layer, head, rows);
        }
        dit::Weights bind(Bytes block, dit::Op op, Bytes expert) {
            if (op == dit::Op::routed && !local(expert / uma::width))
                throw std::logic_error("nonlocal MAGI-2 expert");
            return session->bind(block, op, expert);
        }
        void execute(Bytes block, dit::Op op, std::span<float> x, const dit::Weights& weights, Bytes expert) {
            if (partition.ranks == 2) {
                if (op == dit::Op::mhc_attn_post) session->reduce(block, sharding::Phase::attention);
                if (op == dit::Op::mhc_mlp_post) session->reduce(block, sharding::Phase::ffn);
            }
            if (op == dit::Op::mhc_attn_pre) {
                if (auto* sweep = session->sweep()) {
                    if (!block) sweep->start();
                    if (block >= dit::first_moe && block < dit::first_moe + moe_layers)
                        sweep->acquire(block - dit::first_moe);
                }
            }
            session->execute(block, op, x, weights, expert);
        }
        dit::Latents velocity(const dit::Evaluation& in, std::span<const float> hidden) {
            return session->velocity(in, hidden);
        }
    };

public:
    explicit GpuOps(Backend& backend, Partition partition = {})
        : backend_(backend), partition_(partition) {
        partition_.heads();
    }
    auto stage_bytes(Stage stage) { return backend_.stage_bytes(stage, partition_); }
    Encoder load_text(const std::filesystem::path& path, const gguf::FileInfo& header) {
        auto owner = backend_.load_qwen35(path, header);
        if (!owner) throw std::runtime_error("missing Qwen3.5-27B encoder");
        return {std::move(owner)};
    }
    Adapter load_dit(const safetensors::Checkpoint& checkpoint,
                     const std::unique_ptr<Conditioning>& conditioning, const ModelConfig& cfg) {
        if (!conditioning) throw std::invalid_argument("null MAGI-2 conditioning");
        auto session = backend_.load_nvfp4(checkpoint, *conditioning, partition_, cfg);
        if (!session) throw std::runtime_error("missing MAGI-2 NVFP4 session");
        return {std::move(session), partition_};
    }
    void load(const VaeAsset& asset) {
        codec_ = asset.codec;
        backend_.load_vae(asset);
    }
    void encode() {
        if (codec_ != VaeCodec::Wan22) throw std::logic_error("expected Wan2.2 encoder");
        image_ = backend_.encode_wan22();
        dit::check_values(image_);
    }
    std::span<const float> image_latents() const { return image_; }
    std::size_t text_rows(const std::unique_ptr<Conditioning>& conditioning) const {
        return conditioning->text_rows;
    }
    void encode_references(dit::References& refs) { backend_.encode_references(codec_, refs); }
    void set_latents(dit::Latents x) { latent_ = std::move(x); }
    void decode() {
        if (codec_ == VaeCodec::TurboVAED) backend_.decode_turbo(latent_.video);
        else if (codec_ == VaeCodec::Ear) backend_.decode_ear(latent_.audio);
        else throw std::logic_error("expected MAGI-2 decoder");
    }
    void release(VaeCodec codec) noexcept { backend_.release_vae(codec); }
};

} // namespace strix::magi2::gpu
