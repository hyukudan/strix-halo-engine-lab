#include "nemochonk/reference.hpp"
#include "strix/core/profile_name.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/gpu_rows.cuh"
#ifndef __HIPCC__
#include "strix/exec/gpu_rows_screen.cuh"
#endif
#include "strix/serve/json.hpp"
#include "strix/spec/draft_budget.hpp"
#include "strix/tokenizer/tekken.hpp"
#ifdef STRIX_ROW_TIERSTREAM
#include "nemochonk/tiers.hpp"
#endif
#include <chrono>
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
    // Layer of each routed slot of the target.
    std::vector<unsigned> routed;
    // A held window keeps each expert of a layer's union on the device once,
    // without an export. Otherwise one export carries the rows of the window.
    bool hold = false, count_cold = false, stats = false;
    unsigned lookahead = 0;
    std::vector<unsigned> cold;
    std::vector<std::vector<std::uint8_t>> flags;
    std::uint64_t digest = 14695981039346656037ULL;
    void mark(Row hidden) {
        for (auto byte : std::as_bytes(hidden))
            digest = (digest ^ std::uint64_t(byte)) * 1099511628211ULL;
    }
#ifndef __HIPCC__
    std::unique_ptr<gpu::ScreenedHead> screen;
#endif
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
        for (unsigned i = 0; i + 1 < 92; i++)
            if (pattern[i] != 'E' && pattern[i + 1] == 'E')
                routed.push_back(i);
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
        for (auto &bank : tiers) {
            if (stats) {
                auto c = bank->counts();
                std::cerr << "TierStream tiers device " << c.device << " host " << c.host << " file " << c.file
                          << " overlap " << c.overlap << " disk-reads " << c.disk_reads << " held "
                          << c.held_units << " held-evicted " << c.held_evicted << " held-file-reads "
                          << c.held_file_reads << " held-writeback " << c.held_writeback_bytes
                          << " B landings " << c.landing_issued << " promoted " << c.landing_promoted << "\n";
            }
            std::cerr << "TierStream expert D2H " << bank->finish() << " B\n";
        }
#endif
#ifndef __HIPCC__
        if (stats && screen)
            std::cerr << "screened head picks " << screen->picks << " fallbacks " << screen->fallbacks
                      << " candidates " << screen->candidates << " rows " << screen->row_count() << "\n";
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
    // keep >= 0 snapshots the state after this row of a speculative window.
    void gdp(unsigned layer, Vec &lanes, int keep = -1) {
        auto &state = recurrent.try_emplace(layer, 40).first->second;
        gdp_layer("layers." + std::to_string(layer) + ".", lanes, state,
                  [this](const std::string &k, Row x, unsigned n) { return mat(k, x, n); });
        if (keep >= 0)
            state.save(unsigned(keep));
    }
    void dense(unsigned layer, Vec &lanes) {
        auto p = "layers." + std::to_string(layer) + ".";
        auto x = norm(p + "ffn_norm", read(p + "ffn_connection.reader", lanes));
        write(p + "ffn_connection", lanes, mat(p + "ffn.ffn.w2", mat(p + "ffn.ffn.w1", x, 22528, 16), D));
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
        return combine(p, x, mixed);
    }
    Vec combine(const std::string &p, Row x, Row mixed) {
        auto out = mat(p + "routed_expert_up_proj", norm(p + "routed_expert_norm", mixed), D);
        auto shared = mat(p + "shared_experts.w2", mat(p + "shared_experts.w1", x, 7168, 16), D);
        for (unsigned i = 0; i < D; i++)
            out[i] += shared[i];
        return out;
    }
    static std::string prefix(unsigned layer) {
        return layer == 92 ? "mtp_layers.0." : "layers." + std::to_string(layer) + ".";
    }
    void add(unsigned layer, const std::string &name, Vec &lanes, const Vec &v) {
        if (layer != 92)
            write(prefix(layer) + name + "_connection", lanes, v);
        else
            for (unsigned i = 0; i < D; i++)
                lanes[i] += v[i];
    }
    Vec shortcut_of(unsigned layer, const Vec &lanes) {
        auto p = prefix(layer);
        return norm(p + "shortcut_moe_pre_norm", read(p + "shortcut_moe_reader", lanes));
    }
    // Attention half of a routed block. Returns the router's input.
    Vec attend(unsigned layer, Vec &lanes, int keep = -1) {
        bool draft = layer == 92;
        std::string p = prefix(layer);
        auto a = p + "attention.", idx = a + "indexer.";
        Vec shortcut;
        if (!draft)
            shortcut = shortcut_of(layer, lanes);
        // M+E slots have GDP projection shapes even though the next slot is routed.
        if (!draft && pattern[layer] == 'M')
            gdp(layer, lanes, keep);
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
            add(layer, "attention", lanes, mat(a + "wo", y, D));
        }
        if (!draft)
            record(lanes);
        return shortcut;
    }
    Vec ffn_input(unsigned layer, const Vec &lanes) {
        auto p = prefix(layer);
        return norm(p + "ffn_norm", layer == 92 ? lanes : read(p + "ffn_connection.reader", lanes));
    }
    void block(unsigned layer, unsigned slot, Vec &lanes) {
        auto shortcut = attend(layer, lanes);
        add(layer, "ffn", lanes, moe_row(prefix(layer), slot, ffn_input(layer, lanes), shortcut));
    }
    bool present(unsigned slot, unsigned id) const {
#ifdef STRIX_ROW_TIERSTREAM
        for (size_t b = 0; b < tiers.size() && b < flags.size(); ++b)
            if (tiers[b]->present(flags[b], slot, id))
                return true;
        return tiers.empty();
#else
        (void)slot, (void)id;
        return true;
#endif
    }
    double waited() const {
        double seconds = 0;
#ifdef STRIX_ROW_TIERSTREAM
        for (auto &bank : tiers)
            seconds += bank->wait_seconds();
#endif
        return seconds;
    }
#ifdef STRIX_ROW_TIERSTREAM
    // Route later slots on the lanes entering this one and start their file reads.
    void foresee(unsigned slot, std::span<const Vec> lanes) {
        for (unsigned ahead = 1; ahead <= lookahead && slot + ahead < routed.size() && slot + ahead < banks;
             ++ahead) {
            auto p = prefix(routed[slot + ahead]);
            auto bias = w.dense(p + "router_biases", {512}, "F32");
            gpu::Ids ids;
            for (auto &row : lanes) {
                auto next = gpu::routes(mat(p + "gate", shortcut_of(routed[slot + ahead], row), 512), bias,
                                        contract.top_k)
                                .ids;
                ids.insert(ids.end(), next.begin(), next.end());
            }
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            for (auto &bank : tiers)
                bank->predict(slot + ahead, ids);
        }
    }
#endif
    // Expert mixtures of several rows of one slot: one visit of the sorted union.
    std::vector<Vec> sweep(const std::string &p, unsigned slot, std::span<const gpu::Routing> routing,
                           std::span<const Vec> z) {
        if (count_cold)
            gpu::first_use_cold(routing, [&](unsigned id) { return present(slot, id); }, std::span(cold));
        auto run = [&](auto &&bank) {
            return gpu::mixture_sweep(routing, z, contract.scale, contract.hidden, contract.clamp, layout,
                                      bank);
        };
#ifdef STRIX_ROW_TIERSTREAM
        if (!tiers.empty()) {
            gpu::GatedUnion bank{tiers, slot, gpu::Buffer<gpu::Byte>(block_bytes / 512)};
            if (!hold) {
                gpu::Ids ids;
                for (auto &row : routing)
                    ids.insert(ids.end(), row.ids.begin(), row.ids.end());
                bank.begin(ids, unsigned(routing.size()));
            }
            auto mixed = run(bank);
            if (bank.exported)
                bank.end();
            return mixed;
        }
#else
        if (!dir.empty()) {
            if (slot >= banks)
                throw std::runtime_error("missing expert slot");
            weight::PlanarFile packed(dir + "/moe-" + (slot < 10 ? "0" : "") + std::to_string(slot) + ".bin",
                                      block_bytes);
            return run([&](unsigned id) {
                return packed.bytes().subspan(id * (block_bytes / 512), block_bytes / 512);
            });
        }
#endif
        Bytes bytes;
        return run([&](unsigned id) -> std::span<const std::uint8_t> {
            bytes = raw(p, id);
            return bytes;
        });
    }
    void block_rows(unsigned layer, unsigned slot, std::vector<Vec> &lanes, bool speculative) {
        const auto p = prefix(layer);
        const size_t n = lanes.size();
#ifdef STRIX_ROW_TIERSTREAM
        if (lookahead && !tiers.empty())
            foresee(slot, lanes);
#endif
        std::vector<Vec> x(n), z(n);
        std::vector<gpu::Routing> routing(n);
        auto bias = w.dense(p + "router_biases", {512}, "F32");
        for (size_t r = 0; r < n; r++) {
            auto shortcut = attend(layer, lanes[r], speculative && r + 1 < n ? int(r) : -1);
            x[r] = ffn_input(layer, lanes[r]);
            z[r] = mat(p + "routed_expert_down_proj", shortcut, 1536);
            routing[r] = gpu::routes(mat(p + "gate", shortcut, 512), bias, contract.top_k);
        }
        auto mixed = sweep(p, slot, routing, z);
        for (size_t r = 0; r < n; r++)
            add(layer, "ffn", lanes[r], combine(p, x[r], mixed[r]));
    }
    // Layer-major rows. Each layer sees the rows in order, so every row equals
    // target() on the same inputs. A speculative window can be rolled back.
    std::vector<Vec> window(std::span<const unsigned> inputs, bool speculative) {
        std::vector<Vec> lanes;
        for (auto id : inputs)
            lanes.push_back(initial(id));
        const size_t n = lanes.size();
        cold.assign(n, 0);
        unsigned slot = 0;
        for (unsigned l = 0; l < 92; l++) {
            if (pattern[l] == 'E')
                continue;
            if (l + 1 < 92 && pattern[l + 1] == 'E')
                block_rows(l, slot++, lanes, speculative);
            else if (pattern[l] == 'M')
                for (size_t r = 0; r < n; r++)
                    gdp(l, lanes[r], speculative && r + 1 < n ? int(r) : -1);
            else if (pattern[l] == '-')
                for (auto &row : lanes)
                    dense(l, row);
            else
                throw std::runtime_error("slot");
        }
        for (auto &row : lanes)
            row = norm("norm", read("wide_residual_readout", row));
        return lanes;
    }
    // Keep the first rows of the last speculative window.
    void rollback(unsigned kept, unsigned total) {
        if (!kept || kept >= total)
            return;
        for (auto &entry : recurrent)
            entry.second.restore(kept - 1);
        for (auto &entry : caches)
            if (entry.first != 92)
                entry.second.used -= total - kept;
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
            else if (pattern[l] == '-')
                dense(l, lanes);
            else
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
    unsigned select(Row x) { return pick(x).id; }
    // First maximum of the full head. The screened head returns the same row.
    gpu::Picked pick(Row x, bool confidence = false) {
#ifndef __HIPCC__
        if (screen && !first_selection && !trace.is_open()) {
            auto picked = screen->pick(x, confidence);
            if (picked.screened)
                return {picked.id, picked.confidence};
        }
#endif
        const bool weigh = first_selection || confidence;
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
                    if (weigh)
                        mass *= std::exp(double(peak) - logits[j]);
                    peak = logits[j];
                    best = r + j;
                }
                if (weigh)
                    mass += std::exp(double(logits[j]) - peak);
            }
        }
        if (first_selection) {
            std::cerr << "first probability " << 1 / mass << "\n";
            first_selection = false;
        }
        return {best, weigh ? 1 / mass : 0};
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
    // Every schedule below keeps the tokens of the serial full-head path, so
    // each tier admits all of them. The tier only chooses the defaults.
    auto tier = profile::Name::standard;
    bool serial = false, digest = false, stats = false, target_only = false;
    int screened = -1, dynamic = -1, ahead = -1;
    auto number = [](const std::string &value, unsigned long long low, unsigned long long high) {
        size_t used = 0;
        auto n = std::stoull(value, &used);
        if (used != value.size() || n < low || n > high)
            throw std::invalid_argument("invalid number " + value);
        return unsigned(n);
    };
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
            target_only = true;
            continue;
        }
        if (arg == "--serial-rows" || arg == "--digest" || arg == "--stats") {
            (arg == "--serial-rows" ? serial : arg == "--digest" ? digest : stats) = true;
            continue;
        }
        if (arg == "--screened-lm-head" || arg == "--full-lm-head") {
            screened = arg == "--screened-lm-head";
            continue;
        }
        if (arg == "--mtp-dynamic" || arg == "--mtp-fixed") {
            dynamic = arg == "--mtp-dynamic";
            continue;
        }
        if (++i == argc)
            throw std::runtime_error("missing value");
        std::string value = argv[i];
        if (arg == "--model")
            root = value;
        else if (arg == "--profile")
            tier = profile::parse(value);
        else if (arg == "--lookahead")
            ahead = int(number(value, 0, 2));
        else if (arg == "--mtp-max-drafts")
            depth = number(value, 1, spec::DraftBudget::Cutter::max_rows - 1);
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
        else if (arg == "--tier-clean-copies")
            // Device experts that may keep a clean host copy. 0 keeps the tiers disjoint.
            options.clean_copies = int(number(value, 0, 4096));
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
    if (tier == profile::Name::quality)
        throw std::invalid_argument("--profile quality needs a loop section, which this model does not declare");
    if (target_only)
        depth = 0;
    // A trace or a probe records rows in token order.
    serial = serial || !trace_path.empty() || !probe.empty();
    const bool quick = tier != profile::Name::standard;
#ifdef __HIPCC__
    if (screened > 0)
        throw std::invalid_argument("--screened-lm-head is bound on CUDA only");
    screened = 0;
#else
    if (screened < 0)
        screened = quick;
#endif
    if (dynamic < 0)
        dynamic = quick;
    if (ahead < 0)
        ahead = tier == profile::Name::turbo ? 2 : quick;
    if (serial)
        dynamic = ahead = 0;
    // A trace records every logit, and a probe selects nothing.
    if (!trace_path.empty() || !probe.empty())
        screened = 0;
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
#ifndef __HIPCC__
    if (screened && probe.empty())
        state += gpu::ScreenedHead::device_bytes(262144, D, core::screened_head_plan::plane_bits());
#endif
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
        options.rows = serial ? 1 : 1 + depth;
        options.landings = 16 * unsigned(ahead);
        split = gpu::split_tiers(size_t(vram * gib), size_t(ram * gib), state, 2 * gib,
                                 36 * gib, unsigned(paths.size()), options);
        device = split.projection_cache;
        host = 0;
    }
#endif
    Runner model(root, cap, device, host);
    model.first_selection = probability;
    model.stats = stats;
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
#ifndef __HIPCC__
    if (screened)
        model.screen = std::make_unique<gpu::ScreenedHead>(
            model.w.require("output.weight", {262144, D}).payload, 262144, D, core::screened_head_plan::plane_bits());
#endif
    const unsigned stop = tok.special("</s>");
    unsigned unused = 0;
    auto &cursor = depth ? model.caches.try_emplace(92, cap, 256, 128, 2048, false).first->second.used : unused;
    spec::DraftBudget drafts;
    drafts.limit = depth;
    drafts.dynamic = dynamic && depth;
    gpu::Ids output;
    Vec h;
    if (serial) {
        for (auto id : ids)
            h = model.target(id);
        model.mark(h);
        output = gpu::greedy(
            h, count, stop, depth,
            [&](unsigned id) {
                auto hidden = model.target(id);
                model.mark(hidden);
                return hidden;
            },
            [&](const Vec &x, unsigned id) { return model.draft(x, id); },
            [&](Row x) { return model.select(x); }, cursor);
    } else {
        // Prompt rows run layer-major. With DG_PREFILL_TRANSIENT=1 each layer
        // holds its sorted expert union once, in borrowed slots. Otherwise a
        // tile is the rows one export carries.
        size_t tile = 256;
#ifdef STRIX_ROW_TIERSTREAM
        if (!model.tiers.empty()) {
            model.lookahead = unsigned(ahead);
            model.hold = envcfg::flag("DG_PREFILL_TRANSIENT", false);
            if (!model.hold)
                tile = options.rows;
        }
#endif
        const std::span<const unsigned> prompt_rows(ids);
        for (size_t at = 0; at < ids.size(); at += tile)
            h = std::move(model.window(prompt_rows.subspan(at, std::min(tile, ids.size() - at)), false).back());
        model.hold = false;
        model.mark(h);
        model.count_cold = drafts.dynamic;
        using Clock = std::chrono::steady_clock;
        auto seconds = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
        std::vector<Vec> pending;
        double pass = 0, wait = 0, drafting = 0;
        unsigned steps = 0;
        output = gpu::greedy_window(
            h, count, stop,
            [&](std::span<const unsigned> inputs) {
#ifdef STRIX_ROW_TIERSTREAM
                if (model.count_cold) {
                    model.flags.clear();
                    for (auto &bank : model.tiers)
                        model.flags.push_back(bank->on_device());
                }
#endif
                const auto before = model.waited();
                const auto start = Clock::now();
                pending = model.window(inputs, inputs.size() > 1);
                pass = seconds(Clock::now() - start);
                wait = model.waited() - before;
                return pending;
            },
            [&](unsigned kept, unsigned total) {
                model.rollback(kept, total);
                for (unsigned i = 0; i < kept; i++)
                    model.mark(pending[i]);
                drafts.observe(total, kept - 1, std::max(0., pass - wait), wait, model.cold,
                               steps ? drafting / steps : -1);
                drafting = 0;
                steps = 0;
            },
            [&](const Vec &x, unsigned id) {
                const auto start = Clock::now();
                auto hidden = model.draft(x, id);
                drafting += seconds(Clock::now() - start);
                ++steps;
                return hidden;
            },
            [&](Row x) { return model.pick(x, drafts.dynamic); }, drafts, cursor);
    }
    model.finish();
    if (stats)
        std::cerr << "profile " << (quick ? profile::name(tier) : "exact") << " rows "
                  << (serial ? "serial" : "sweep") << " prompt " << ids.size() << " head "
                  << (screened ? "screened" : "full") << " lookahead " << ahead << " drafts " << depth
                  << (drafts.dynamic ? " dynamic" : " fixed") << " windows " << drafts.windows << " drafted "
                  << drafts.drafted << " accepted " << drafts.accepted << " refused " << drafts.refused
                  << " dropped " << drafts.dropped << "\n";
    if (digest)
        std::cerr << "hidden digest " << model.digest << "\n";
    for (auto id : output)
        std::cerr << id << " ";
    std::cerr << "\n";
    std::cout << tok.decode(output) << "\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
