#include "nemochonk/reference.hpp"
#include "strix/exec/gpu_rows.cuh"
#include "strix/serve/json.hpp"
#include "strix/tokenizer/tekken.hpp"
#ifdef STRIX_ROW_TIERSTREAM
#include "nemochonk/tiers.hpp"
#endif
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>

namespace strix::nemochonk {
namespace gpu = exec::gpu_rows;
using Bytes = std::vector<std::uint8_t>;
using serve::Json;
const Json &field(const Json &j, const char *name) {
    auto p = j.find(name);
    if (!p)
        throw std::runtime_error(name);
    return *p;
}
Json load(const std::string &path) {
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error(path);
    return serve::parse_json_unique(std::string(std::istreambuf_iterator<char>(f), {}));
}
struct Runner : Reference {
    std::string pattern;
#ifdef STRIX_ROW_TIERSTREAM
    std::vector<std::unique_ptr<gpu::GatedBank>> tiers;
#else
    std::string dir;
#endif
    attn::IndexerSharing ledger;
    std::map<unsigned, gpu::Recurrent<128, 64, 3, 4>> recurrent;
    std::map<unsigned, gpu::Cache> caches;
    gpu::Ids selected;
    std::ofstream trace;
    void record(Row row) {
        if (trace.is_open())
            trace.write(reinterpret_cast<const char *>(row.data()), row.size_bytes());
    }
    unsigned capacity;
    gpu::ProjectionStore projections;
    gpu::Layout layout = gpu::Layout::planar;
    Runner(const std::string &root, unsigned cap, size_t device_bytes, size_t host_bytes)
        : Reference(root + "/consolidated.safetensors.index.json"), capacity(cap),
          projections(device_bytes, host_bytes) {
        auto params = load(root + "/params.json");
        pattern = field(params, "hybrid_layer_pattern").as_string();
        if (pattern.size() != 92 || field(params, "dim").as_int() != D ||
            field(params, "vocab_size").as_int() != 262144)
            throw std::runtime_error("model geometry");
        std::string consumers(92, '-');
        for (unsigned i = 1; i < 92; i++)
            if (pattern[i] == 'E')
                consumers[i - 1] = 'E';
        ledger = attn::IndexerSharing::parse(field(field(params, "dsa"), "sharing").as_string(), consumers);
        if (ledger.full != 12 || ledger.shared != 24)
            throw std::runtime_error("sharing");
    }
    void validate(const std::string &path, unsigned units) {
        banks = 0;
        auto desc = load(path);
        if (field(desc, "engine").as_string() != "nemochonk")
            throw std::runtime_error("TierStream engine");
        const auto &layers = field(desc, "layers").as_array();
        if (layers.empty() || layers.size() > 37)
            throw std::runtime_error("TierStream slots");
        for (const auto &l : layers) {
            const auto &parts = field(l, "parts").as_array();
            if (field(l, "index").as_int() != banks || field(l, "n_units").as_int() != units ||
                field(l, "top_k").as_int() != 10 || parts.size() != 1)
                throw std::runtime_error("TierStream layer");
            auto &part = parts[0];
            auto &fmt = field(part, "format").as_string();
            if (!banks && fmt == "x-nemochonk-mxfp4-b17")
                layout = gpu::Layout::b17;
            if (fmt !=
                    (layout == gpu::Layout::b17 ? "x-nemochonk-mxfp4-b17" : "x-nemochonk-mxfp4-e8m0") ||
                field(part, "stride").as_int() != block_bytes / 512 ||
                field(part, "bytes").as_int() != block_bytes / 512 ||
                field(part, "offset").as_int() != 0 || field(part, "source").as_int() != banks)
                throw std::runtime_error("TierStream expert layout");
            ++banks;
        }
    }
    unsigned banks = 0;
    void finish() {
#ifdef STRIX_ROW_TIERSTREAM
        for (auto &bank : tiers)
            std::cerr << "TierStream expert D2H " << bank->finish() << " B\n";
#endif
    }
    Vec norm(const std::string &key, Row x, bool centered = false) const {
        auto gain = w.dense(key + ".weight", {x.size()});
        auto bias = centered ? w.dense(key + ".bias", {x.size()}) : Vec{};
        return gpu::norm(x, gain, bias, centered ? 1e-6f : 1e-5f);
    }
    Vec mat(const std::string &key, Row x, unsigned n, float clamp = -1) {
        auto &t = w.require(key + ".weight", {n, x.size()});
        return projections.apply(key, t.payload, x, n, clamp);
    }
    Vec embed(unsigned id) { return w.embedding("tok_embeddings.weight", 262144, D, id); }
    Vec initial(unsigned id) {
        auto e = embed(id);
        Vec lanes;
        for (int i = 0; i < 3; i++)
            lanes.insert(lanes.end(), e.begin(), e.end());
        return lanes;
    }
    void gdp(unsigned layer, Vec &lanes) {
        gdp_layer("layers." + std::to_string(layer) + ".", lanes,
                  recurrent.try_emplace(layer, 40).first->second,
                  [this](const std::string &k, Row x, unsigned n) { return mat(k, x, n); });
    }
    // A raw checkpoint can serve cold routes when no packed bank was requested.
    Bytes raw(const std::string &p, unsigned id) {
        Bytes data(block_bytes / 512);
        size_t pos = 0;
        auto plane = [&](std::string name, unsigned rows, unsigned cols) {
            auto &t = w.require(p + "experts." + std::to_string(id) + "." + name, {rows, cols}, "U8");
            size_t n = rows * cols;
            weight::check_read(
                weight::read_slice(t.payload, std::as_writable_bytes(std::span(data).subspan(pos, n))));
            pos += n;
        };
        plane("w1.weight", 7168, 768);
        plane("w1.weight_scale", 7168, 48);
        plane("w2.weight", 1536, 3584);
        plane("w2.weight_scale", 1536, 224);
        return data;
    }
    Vec moe_row(const std::string &p, unsigned slot, Row x, Row shortcut) {
        Row routed = shortcut.empty() ? x : shortcut;
        auto z = mat(p + "routed_expert_down_proj", routed, 1536);
        auto mix = [&](auto &&fetch) {
            return gpu::mixture(mat(p + "gate", routed, 512), w.dense(p + "router_biases", {512}, "F32"),
                                contract.top_k, contract.scale, z, contract.hidden, contract.clamp, layout,
                                std::move(fetch));
        };
        Vec mixed;
#ifdef STRIX_ROW_TIERSTREAM
        if (!tiers.empty())
            mixed = mix(gpu::GatedRow{tiers, slot, gpu::Buffer<gpu::Byte>(block_bytes / 512)});
#else
        if (!dir.empty()) {
            if (slot >= banks)
                throw std::runtime_error("missing expert slot");
            weight::PlanarFile packed(dir + "/moe-" + (slot < 10 ? "0" : "") + std::to_string(slot) + ".bin",
                                      block_bytes);
            mixed = mix([&](unsigned id) {
                return packed.bytes().subspan(id * (block_bytes / 512), block_bytes / 512);
            });
        }
#endif
        else {
            Bytes cold;
            mixed = mix([&](unsigned id) -> moe::latent::Bytes {
                cold = raw(p, id);
                return cold;
            });
        }
        auto out = mat(p + "routed_expert_up_proj", norm(p + "routed_expert_norm", mixed), D);
        auto shared = mat(p + "shared_experts.w2", mat(p + "shared_experts.w1", x, 7168, 16), D);
        for (unsigned i = 0; i < D; i++)
            out[i] += shared[i];
        return out;
    }
    void block(unsigned layer, unsigned slot, Vec &lanes) {
        bool draft = layer == 92;
        std::string p = draft ? "mtp_layers.0." : "layers." + std::to_string(layer) + ".";
        auto a = p + "attention.", idx = a + "indexer.";
        Vec shortcut;
        if (!draft)
            shortcut = norm(p + "shortcut_moe_pre_norm", read(p + "shortcut_moe_reader", lanes));
        auto add = [&](std::string name, const Vec &v) {
            if (!draft)
                write(p + name + "_connection", lanes, v);
            else
                for (unsigned i = 0; i < D; i++)
                    lanes[i] += v[i];
        };
        // M+E slots have GDP projection shapes even though the next slot is routed.
        if (!draft && pattern[layer] == 'M')
            gdp(layer, lanes);
        else {
            auto &cache = caches.try_emplace(layer, capacity, 256, 128, 2048, !draft).first->second;
            auto x =
                norm(p + "attention_norm", draft ? lanes : read(p + "attention_connection.reader", lanes));
            Vec key, iq, weights;
            {
                key = norm(idx + "k_norm", mat(idx + "wk", x, 128), true);
                iq = mat(idx + "wq_b", norm(idx + "q_input_norm", x, true), 1024);
                weights = mat(idx + "weights_proj", x, 8);
            }
            auto y = cache.step(mat(a + "wq", x, 8192), mat(a + "wk", x, 256), mat(a + "wv", x, 256), key, iq,
                                weights, selected);
            add("attention", mat(a + "wo", y, D));
        }
        if (!draft)
            record(lanes);
        auto x = norm(p + "ffn_norm", draft ? lanes : read(p + "ffn_connection.reader", lanes));
        add("ffn", moe_row(p, slot, x, shortcut));
    }
    Vec target(unsigned id) {
        auto lanes = initial(id);
        unsigned slot = 0;
        for (unsigned l = 0; l < 92; l++) {
            if (pattern[l] == 'E')
                continue;
            if (l + 1 < 92 && pattern[l + 1] == 'E')
                block(l, slot++, lanes);
            else if (pattern[l] == 'M')
                gdp(l, lanes);
            else if (pattern[l] == '-') {
                auto p = "layers." + std::to_string(l) + ".";
                auto x = norm(p + "ffn_norm", read(p + "ffn_connection.reader", lanes));
                write(p + "ffn_connection", lanes,
                      mat(p + "ffn.ffn.w2", mat(p + "ffn.ffn.w1", x, 22528, 16), D));
            } else
                throw std::runtime_error("slot");
            record(lanes);
        }
        auto hidden = norm("norm", read("wide_residual_readout", lanes));
        record(hidden);
        return hidden;
    }
    Vec draft(const Vec &h, unsigned id) {
        auto x = norm("mtp_norm_e", embed(id)), u = norm("mtp_norm_h", h);
        x.insert(x.end(), u.begin(), u.end());
        auto fused = mat("mtp_linear", x, D);
        block(92, 36, fused);
        return norm("mtp_norm", fused);
    }
    bool first_selection = false;
    unsigned select(Row x) {
        auto &tensor = w.require("output.weight", {262144, D});
        float peak = -std::numeric_limits<float>::infinity();
        unsigned best = 0;
        double mass = 0;
        constexpr unsigned tile = 4096;

        for (unsigned r = 0; r < 262144; r += tile) {
            auto logits = projections.apply("output", tensor.payload, x, tile, -1, r);
            record(logits);
            for (unsigned j = 0; j < tile; j++) {
                if (!std::isfinite(logits[j]))
                    throw std::runtime_error("nonfinite logits");
                if (logits[j] > peak) {
                    if (first_selection)
                        mass *= std::exp(double(peak) - logits[j]);
                    peak = logits[j];
                    best = r + j;
                }
                if (first_selection)
                    mass += std::exp(double(logits[j]) - peak);
            }
        }
        if (first_selection) {
            std::cerr << "first probability " << 1 / mass << "\n";
            first_selection = false;
        }
        return best;
    }
};
} // namespace strix::nemochonk
int main(int argc, char **argv) try {
    using namespace strix;
    using namespace strix::nemochonk;
#ifdef STRIX_ROW_TIERSTREAM
    gpu::TierOptions options;
#endif
    std::string root, experts, prompt, probe;
    bool mtp_probe = false, chat = false, probability = false;
    unsigned count = 1, depth = 3;
    double ram = 0, vram = 0;
    auto budget = [](const std::string &value) {
        size_t used = 0;
        double gib = std::stod(value, &used);
        if (used != value.size() || !std::isfinite(gib) || gib <= 0 || gib >= double(SIZE_MAX) / (1ULL << 30))
            throw std::invalid_argument("invalid budget");
        return gib;
    };
    std::string trace_path;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--probability") {
            probability = true;
            continue;
        }
        if (arg == "--chat") {
            chat = true;
            continue;
        }
        if (arg == "--target-only") {
            depth = 0;
            continue;
        }
        if (++i == argc)
            throw std::runtime_error("missing value");
        std::string value = argv[i];
        if (arg == "--model")
            root = value;
        else if (arg == "--experts-dir")
            experts = value;
#ifdef STRIX_ROW_TIERSTREAM
        else if (arg == "--weight-dirs")
            options.dirs = value;
        else if (arg == "--max-pinned-gib")
            options.pinned = uint64_t(budget(value) * recipe::GiB);
        else if (arg == "--residency-seed")
            options.seed = value;
        else if (arg == "--residency-save")
            options.save = value;
#endif
        else if (arg == "--trace")
            trace_path = value;
        else if (arg == "--prompt")
            prompt = value;
        else if (arg == "--probe" || arg == "--mtp-probe") {
            mtp_probe = arg == "--mtp-probe";
            probe = value;
        } else if (arg == "--tokens") {
            size_t used = 0;
            auto n = std::stoull(value, &used);
            if (!n || n > 1048576 || used != value.size())
                throw std::invalid_argument("invalid tokens");
            count = n;
        } else if (arg == "--vram-total-gib")
            vram = budget(value);
        else if (arg == "--ram-total-gib")
            ram = budget(value);
        else
            throw std::runtime_error(arg);
    }
    if (root.empty())
        throw std::runtime_error("required --model DIRECTORY");
    tokenizer::Tekken tok(root + "/tekken.json");
    auto ids = chat ? tok.chat(prompt) : tok.encode(prompt);
    if (!chat)
        ids.insert(ids.begin(), tok.special("<s>"));
    size_t cap = ids.size() + size_t(count);
    if (!probe.empty())
        cap = mtp_probe ? 3 : 2;
    constexpr size_t gib = 1ULL << 30;
    // Leave space for streamed matrices, recurrent state, workspaces and metadata.
    size_t state = gib + cap * (12 * 660 + (depth ? 2180 : 0));
    if (cap > 1048576 || (ram && ram < 2) || (vram && vram * gib < state))
        throw std::runtime_error("context or streaming budget");
    size_t device = vram ? size_t(vram * gib) - state : 0;
    size_t host = ram ? size_t(ram * gib) - 2 * gib : 0;
    auto descriptor = [](std::string path) {
        return std::filesystem::is_directory(path) ? path + "/desc.json" : path;
    };
#ifdef STRIX_ROW_TIERSTREAM
    if (experts.empty() && (!options.seed.empty() || !options.save.empty() || !options.dirs.empty() ||
                            options.pinned != TS_BUDGET_AUTO))
        throw std::invalid_argument("TierStream options require --experts-dir");
    std::vector<std::string> paths;
    gpu::TierSplit split{};
    if (!experts.empty()) {
#ifdef __HIPCC__
        // Two rank-local descriptors can share one UMA device for EP2 validation.
        if (auto separator = experts.find(';'); separator != std::string::npos) {
            paths.push_back(descriptor(experts.substr(0, separator)));
            experts.erase(0, separator + 1);
        }
#endif
        paths.push_back(descriptor(experts));
        split = gpu::split_tiers(size_t(vram * gib), size_t(ram * gib), state, 2 * gib,
                                 36 * gib, unsigned(paths.size()), options);
        device = split.projection_cache;
        host = 0;
    }
#endif
    Runner model(root, cap, device, host);
    model.first_selection = probability;
#ifdef STRIX_ROW_TIERSTREAM
    for (unsigned rank = 0; rank < paths.size(); ++rank) {
        auto layout = model.layout;
        auto layers = model.banks;
        model.validate(paths[rank], 512 / unsigned(paths.size()));
        if (rank && (layout != model.layout || layers != model.banks))
            throw std::runtime_error("inconsistent EP2 descriptors");
        model.tiers.push_back(open_bank(paths[rank], options, model.banks, split.device_per_rank,
                                        split.host_per_rank, rank, unsigned(paths.size())));
    }
#else
    if (!experts.empty()) {
        auto path = descriptor(experts);
        model.validate(path, 512);
        model.dir = std::filesystem::path(path).parent_path().string();
        if (model.dir.empty())
            model.dir = ".";
    }
#endif
    if (!probe.empty()) {
        std::ofstream f(probe, std::ios::binary);
        f.exceptions(std::ios::failbit | std::ios::badbit);
        if (mtp_probe) {
            Vec h = model.embed(1), lm(64 * D);
            weight::check_read(weight::read_float_slice(model.w.require("output.weight", {262144, D}), lm));
            unsigned id = 35909;
            for (unsigned step = 0; step < 3; step++) {
                h = model.draft(h, id);
                auto logits = gpu::project(lm, h, 64);
                id = std::max_element(logits.begin(), logits.end()) - logits.begin();
                float token = float(id);
                f.write(reinterpret_cast<const char *>(h.data()), h.size() * sizeof(float));
                f.write(reinterpret_cast<const char *>(&token), sizeof(token));
            }
            model.finish();
            return 0;
        }
        for (auto id : {1U, 35909U}) {
            auto lanes = model.initial(id);
            model.gdp(0, lanes);
            f.write((char *)lanes.data(), lanes.size() * 4);
            model.block(5, 0, lanes);
            f.write((char *)lanes.data(), lanes.size() * 4);
        }
        model.finish();
        return 0;
    }
    if (!trace_path.empty()) {
        model.trace.exceptions(std::ios::failbit | std::ios::badbit);
        model.trace.open(trace_path, std::ios::binary);
    }
    Vec h;
    for (auto id : ids)
        h = model.target(id);
    unsigned unused = 0;
    auto &cursor = depth ? model.caches.try_emplace(92, cap, 256, 128, 2048, false).first->second.used : unused;
    auto output = gpu::greedy(
        h, count, tok.special("</s>"), depth, [&](unsigned id) { return model.target(id); },
        [&](const Vec &x, unsigned id) { return model.draft(x, id); }, [&](Row x) { return model.select(x); },
        cursor);
    model.finish();
    for (auto id : output)
        std::cerr << id << " ";
    std::cerr << "\n";
    std::cout << tok.decode(output) << "\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
