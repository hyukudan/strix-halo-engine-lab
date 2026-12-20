// Host inventory and read-only GGUF v3 metadata/tensor validation for NemoChonk-Nano-95B-A7B-Preview.
// Usage:
//   nemochonk_nano_config_tests MODEL.toml SHARD1.gguf SHARD2.gguf MTP.gguf
#include "strix/model_description.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace md = strix::model_description;

namespace {

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

std::string_view ggml_type_name(std::uint32_t t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 30: return "BF16";
        case 39: return "MXFP4";
        default: return "UNKNOWN";
    }
}

struct GgufValue {
    std::uint32_t type = 0;
    std::variant<std::monostate, std::uint64_t, std::int64_t, double, bool, std::string,
                 std::vector<std::uint64_t>, std::vector<std::int64_t>> data;
};

struct GgufTensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t ggml_type = 0;
    std::uint64_t offset = 0;
};

struct GgufHeader {
    std::uint32_t version = 0;
    std::uint64_t tensor_count = 0;
    std::uint64_t kv_count = 0;
    std::map<std::string, GgufValue> kv;
    std::vector<GgufTensor> tensors;
};

class Reader {
public:
    explicit Reader(const std::string& path) : buf_(1 << 20), in_(path, std::ios::binary) {
        require(static_cast<bool>(in_), "failed to open GGUF: " + path);
        in_.rdbuf()->pubsetbuf(buf_.data(), static_cast<std::streamsize>(buf_.size()));
    }

    template <class T>
    T read() {
        T v{};
        in_.read(reinterpret_cast<char*>(&v), sizeof(T));
        require(static_cast<bool>(in_), "truncated GGUF read");
        return v;
    }

    std::string read_str() {
        const auto len = read<std::uint64_t>();
        require(len <= (1ULL << 26), "GGUF string length out of bounds");
        std::string s(len, '\0');
        if (len > 0) {
            in_.read(s.data(), static_cast<std::streamsize>(len));
            require(static_cast<bool>(in_), "truncated GGUF string");
        }
        return s;
    }

    void skip_bytes(std::uint64_t n) {
        if (n <= 4096) {
            char tmp[4096];
            in_.read(tmp, static_cast<std::streamsize>(n));
            require(static_cast<bool>(in_), "GGUF buffered skip failed");
            return;
        }
        in_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        require(static_cast<bool>(in_), "GGUF seek failed");
    }

    void skip_val(std::uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: skip_bytes(1); return;
            case 2: case 3: skip_bytes(2); return;
            case 4: case 5: case 6: skip_bytes(4); return;
            case 10: case 11: case 12: skip_bytes(8); return;
            case 8: {
                const auto len = read<std::uint64_t>();
                skip_bytes(len);
                return;
            }
            case 9: {
                const auto et = read<std::uint32_t>();
                const auto cnt = read<std::uint64_t>();
                for (std::uint64_t i = 0; i < cnt; ++i) skip_val(et);
                return;
            }
            default:
                throw std::runtime_error("unsupported GGUF KV type: " + std::to_string(t));
        }
    }

    GgufValue read_val(std::uint32_t t) {
        GgufValue out;
        out.type = t;
        switch (t) {
            case 0: out.data = static_cast<std::uint64_t>(read<std::uint8_t>()); return out;
            case 1: out.data = static_cast<std::int64_t>(read<std::int8_t>()); return out;
            case 2: out.data = static_cast<std::uint64_t>(read<std::uint16_t>()); return out;
            case 3: out.data = static_cast<std::int64_t>(read<std::int16_t>()); return out;
            case 4: out.data = static_cast<std::uint64_t>(read<std::uint32_t>()); return out;
            case 5: out.data = static_cast<std::int64_t>(read<std::int32_t>()); return out;
            case 6: out.data = static_cast<double>(read<float>()); return out;
            case 7: out.data = (read<std::uint8_t>() != 0); return out;
            case 8: out.data = read_str(); return out;
            case 10: out.data = read<std::uint64_t>(); return out;
            case 11: out.data = read<std::int64_t>(); return out;
            case 12: out.data = read<double>(); return out;
            case 9: {
                const auto et = read<std::uint32_t>();
                const auto cnt = read<std::uint64_t>();
                if ((et == 4 || et == 5) && cnt <= 256) {
                    std::vector<std::uint64_t> arr;
                    arr.reserve(cnt);
                    for (std::uint64_t i = 0; i < cnt; ++i) {
                        if (et == 4) arr.push_back(read<std::uint32_t>());
                        else {
                            const auto v = read<std::int32_t>();
                            require(v >= 0, "negative int32 in GGUF array");
                            arr.push_back(static_cast<std::uint64_t>(v));
                        }
                    }
                    out.data = std::move(arr);
                } else {
                    for (std::uint64_t i = 0; i < cnt; ++i) skip_val(et);
                    out.data = std::monostate{};
                }
                return out;
            }
            default:
                throw std::runtime_error("unsupported GGUF KV type: " + std::to_string(t));
        }
    }

private:
    std::vector<char> buf_;
    std::ifstream in_;
};

GgufHeader read_gguf_header(const std::string& path) {
    Reader r(path);
    std::array<char, 4> magic{};
    for (auto& c : magic) c = r.read<char>();
    require(std::string_view(magic.data(), 4) == "GGUF", "bad GGUF magic in " + path);
    GgufHeader h;
    h.version = r.read<std::uint32_t>();
    require(h.version == 3, "expected GGUF v3 in " + path);
    h.tensor_count = r.read<std::uint64_t>();
    h.kv_count = r.read<std::uint64_t>();
    for (std::uint64_t i = 0; i < h.kv_count; ++i) {
        auto key = r.read_str();
        const auto type = r.read<std::uint32_t>();
        auto val = r.read_val(type);
        require(h.kv.emplace(std::move(key), std::move(val)).second, "duplicate GGUF KV key");
    }
    h.tensors.reserve(h.tensor_count);
    for (std::uint64_t i = 0; i < h.tensor_count; ++i) {
        GgufTensor t;
        t.name = r.read_str();
        const auto nd = r.read<std::uint32_t>();
        require(nd >= 1 && nd <= 4, "bad tensor rank for " + t.name);
        t.dims.resize(nd);
        for (std::uint32_t d = 0; d < nd; ++d) t.dims[d] = r.read<std::uint64_t>();
        t.ggml_type = r.read<std::uint32_t>();
        t.offset = r.read<std::uint64_t>();
        h.tensors.push_back(std::move(t));
    }
    return h;
}

std::int64_t toml_int(const md::ModelDescription& spec, const std::string& key) {
    const auto* v = spec.find(key);
    require(v != nullptr, "missing TOML key: " + key);
    auto* p = std::get_if<std::int64_t>(&v->data);
    require(p != nullptr, "TOML key not int: " + key);
    return *p;
}

std::string toml_str(const md::ModelDescription& spec, const std::string& key) {
    const auto* v = spec.find(key);
    require(v != nullptr, "missing TOML key: " + key);
    auto* p = std::get_if<std::string>(&v->data);
    require(p != nullptr, "TOML key not string: " + key);
    return *p;
}

std::vector<std::string> toml_str_array(const md::ModelDescription& spec, const std::string& key) {
    const auto* v = spec.find(key);
    require(v != nullptr, "missing TOML array: " + key);
    auto* arr = std::get_if<md::Value::Array>(&v->data);
    require(arr != nullptr, "TOML key not array: " + key);
    std::vector<std::string> out;
    for (const auto& item : *arr) {
        auto* s = std::get_if<std::string>(&item.data);
        require(s != nullptr, "TOML array element not string in: " + key);
        out.push_back(*s);
    }
    return out;
}

std::uint64_t kv_u64(const GgufHeader& h, const std::string& key) {
    auto it = h.kv.find(key);
    require(it != h.kv.end(), "missing GGUF KV: " + key);
    if (auto p = std::get_if<std::uint64_t>(&it->second.data)) return *p;
    if (auto p = std::get_if<std::int64_t>(&it->second.data)) {
        require(*p >= 0, "negative GGUF KV: " + key);
        return static_cast<std::uint64_t>(*p);
    }
    throw std::runtime_error("GGUF KV not integer: " + key);
}

std::string kv_str(const GgufHeader& h, const std::string& key) {
    auto it = h.kv.find(key);
    require(it != h.kv.end(), "missing GGUF KV: " + key);
    auto* p = std::get_if<std::string>(&it->second.data);
    require(p != nullptr, "GGUF KV not string: " + key);
    return *p;
}

bool kv_bool(const GgufHeader& h, const std::string& key) {
    auto it = h.kv.find(key);
    require(it != h.kv.end(), "missing GGUF KV: " + key);
    auto* p = std::get_if<bool>(&it->second.data);
    require(p != nullptr, "GGUF KV not bool: " + key);
    return *p;
}

double kv_f64(const GgufHeader& h, const std::string& key) {
    auto it = h.kv.find(key);
    require(it != h.kv.end(), "missing GGUF KV: " + key);
    auto* p = std::get_if<double>(&it->second.data);
    require(p != nullptr, "GGUF KV not float: " + key);
    return *p;
}

std::vector<std::uint64_t> kv_u32_vec(const GgufHeader& h, const std::string& key) {
    auto it = h.kv.find(key);
    require(it != h.kv.end(), "missing GGUF KV: " + key);
    auto* p = std::get_if<std::vector<std::uint64_t>>(&it->second.data);
    require(p != nullptr, "GGUF KV not u32 array: " + key);
    return *p;
}

struct ParsedSlot {
    char mixer = 0; // 'M' (GDP/SSM) or '*' (DSA attention+indexer)
    char ffn = 0;   // '-', 'E', or 0 (standalone)
};

std::vector<ParsedSlot> parse_pattern(const std::string& pattern) {
    std::vector<ParsedSlot> slots;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == 'M' || c == '*') {
            slots.push_back({c, 0});
        } else if (c == '-' || c == 'E') {
            require(!slots.empty() && slots.back().ffn == 0, "invalid hybrid_layer_pattern near index " + std::to_string(i));
            slots.back().ffn = c;
        } else {
            throw std::runtime_error("unexpected pattern symbol: " + std::string(1, c));
        }
    }
    return slots;
}

void validate_backbone_kv(const md::ModelDescription& spec, const GgufHeader& s1, const GgufHeader& s2) {
    require(kv_str(s1, "general.architecture") == toml_str(spec, "source.gguf_architecture"), "arch");
    require(kv_u64(s1, "split.count") == 2 && kv_u64(s1, "split.no") == 0, "shard1 split");
    require(kv_u64(s2, "split.count") == 2 && kv_u64(s2, "split.no") == 1, "shard2 split");
    require(kv_u64(s1, "split.tensors.count") == static_cast<std::uint64_t>(toml_int(spec, "source.split_tensors_count")),
            "split.tensors.count");
    require(kv_u64(s2, "split.tensors.count") == kv_u64(s1, "split.tensors.count"), "shard2 tensors.count");
    require(kv_u64(s1, "nemochonk.block_count") == static_cast<std::uint64_t>(toml_int(spec, "params.n_layers")), "block_count");
    require(kv_u64(s1, "nemochonk.context_length") == static_cast<std::uint64_t>(toml_int(spec, "params.max_position_embeddings")), "ctx");
    require(kv_u64(s1, "nemochonk.embedding_length") == static_cast<std::uint64_t>(toml_int(spec, "params.dim")), "dim");
    require(kv_u64(s1, "nemochonk.vocab_size") == static_cast<std::uint64_t>(toml_int(spec, "params.vocab_size")), "vocab");
    require(kv_u64(s1, "nemochonk.attention.head_count") == static_cast<std::uint64_t>(toml_int(spec, "params.n_heads")), "n_heads");
    require(kv_u64(s1, "nemochonk.attention.key_length") == static_cast<std::uint64_t>(toml_int(spec, "params.head_dim")), "k_dim");
    require(kv_u64(s1, "nemochonk.attention.value_length") == static_cast<std::uint64_t>(toml_int(spec, "params.head_dim")), "v_dim");
    require(kv_u64(s1, "nemochonk.expert_count") == static_cast<std::uint64_t>(toml_int(spec, "params.moe.num_experts")), "experts");
    require(kv_u64(s1, "nemochonk.expert_used_count") == static_cast<std::uint64_t>(toml_int(spec, "params.moe.num_experts_per_tok")), "top_k");
    require(kv_u64(s1, "nemochonk.expert_shared_count") == static_cast<std::uint64_t>(toml_int(spec, "params.moe.num_shared_experts")), "shared");
    require(kv_u64(s1, "nemochonk.moe_latent_size") == static_cast<std::uint64_t>(toml_int(spec, "params.moe.expert_latent_dim")), "latent");
    require(kv_str(s1, "nemochonk.router_bias_space") == toml_str(spec, "params.moe.router_bias_space"), "router_bias_space");
    require(kv_bool(s1, "nemochonk.expert_weights_norm"), "expert_weights_norm");
    require(std::fabs(kv_f64(s1, "nemochonk.expert_weights_scale") - 3.16) < 1e-4, "expert_weights_scale");
    require(kv_u64(s1, "nemochonk.attention.indexer.head_count") == static_cast<std::uint64_t>(toml_int(spec, "params.dsa.n_heads")), "idx_heads");
    require(kv_u64(s1, "nemochonk.attention.indexer.key_length") == static_cast<std::uint64_t>(toml_int(spec, "params.dsa.head_dim")), "idx_dim");
    require(kv_u64(s1, "nemochonk.attention.indexer.top_k") == static_cast<std::uint64_t>(toml_int(spec, "params.dsa.topk")), "idx_topk");
    require(kv_u64(s1, "nemochonk.ssm.conv_kernel") == static_cast<std::uint64_t>(toml_int(spec, "params.gdp.conv_kernel_size")), "ssm_conv");
    require(kv_u64(s1, "nemochonk.ssm.group_count") == static_cast<std::uint64_t>(toml_int(spec, "params.gdp.n_qk_heads")), "ssm_groups");
    require(kv_u64(s1, "nemochonk.ssm.state_size") == static_cast<std::uint64_t>(toml_int(spec, "params.gdp.qk_head_dim")), "ssm_state");
    require(kv_u64(s1, "nemochonk.ssm.time_step_rank") == static_cast<std::uint64_t>(toml_int(spec, "params.gdp.time_step_rank")), "ssm_dt_rank");
    require(kv_u64(s1, "nemochonk.ssm.inner_size") == static_cast<std::uint64_t>(toml_int(spec, "params.gdp.inner_size")), "ssm_inner");
    require(kv_u64(s1, "nemochonk.hyper_connection.count") == static_cast<std::uint64_t>(toml_int(spec, "params.residual.wide_residual.num_residuals")), "hc");
}

void validate_backbone_tensors(const md::ModelDescription& spec, const GgufHeader& s1,
                               const std::unordered_map<std::string, GgufTensor>& inventory) {
    const auto pattern = toml_str(spec, "params.hybrid_layer_pattern");
    const auto slots = parse_pattern(pattern);
    require(slots.size() == 40, "expected 40 backbone slots");

    const auto& kv_heads = kv_u32_vec(s1, "nemochonk.attention.head_count_kv");
    const auto& ffn_lens = kv_u32_vec(s1, "nemochonk.feed_forward_length");
    const auto& exp_lens = kv_u32_vec(s1, "nemochonk.expert_feed_forward_length");
    require(kv_heads.size() == 40 && ffn_lens.size() == 40 && exp_lens.size() == 40, "array sizes");

    std::set<std::string> remaining;
    for (const auto& [name, _] : inventory) remaining.insert(name);

    auto consume = [&](const std::string& prefix, const char* role, std::string_view expected_dtype = {}) {
        for (const auto& suffix : toml_str_array(spec, std::string("gguf_roles.") + role)) {
            const auto name = prefix + suffix;
            require(remaining.erase(name) == 1, "missing backbone tensor: " + name);
            if (!expected_dtype.empty()) {
                const auto& t = inventory.at(name);
                require(ggml_type_name(t.ggml_type) == expected_dtype, "unexpected dtype for " + name);
            }
        }
    };

    consume("", "root");
    int dense = 0, standalone = 0, attn_moe = 0, gdp_moe = 0;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const std::string prefix = "blk." + std::to_string(i) + ".";
        const auto& slot = slots[i];
        consume(prefix, "attention_common");
        consume(prefix, "hc_attn");

        if (slot.mixer == '*') {
            require(kv_heads[i] == 1, "expected kv_heads=1 at attn layer " + std::to_string(i));
            consume(prefix, "indexer");
        } else {
            require(kv_heads[i] == 0, "expected kv_heads=0 at GDP layer " + std::to_string(i));
            consume(prefix, "gdp");
        }

        if (slot.ffn == '-') {
            require(ffn_lens[i] == 12288 && exp_lens[i] == 0, "dense FFN mismatch at " + std::to_string(i));
            consume(prefix, "dense");
            consume(prefix, "hc_ffn");
            ++dense;
        } else if (slot.ffn == 'E') {
            require(ffn_lens[i] == 0 && exp_lens[i] == 4096, "MoE FFN mismatch at " + std::to_string(i));
            consume(prefix, "moe");
            consume(prefix, "hc_ffn");
            consume(prefix, "hc_moe");
            if (slot.mixer == '*') ++attn_moe;
            else ++gdp_moe;
            require(ggml_type_name(inventory.at(prefix + "ffn_up_exps.weight").ggml_type) == "MXFP4", "up_exps MXFP4");
            require(ggml_type_name(inventory.at(prefix + "ffn_down_exps.weight").ggml_type) == "MXFP4", "down_exps MXFP4");
        } else {
            require(ffn_lens[i] == 0 && exp_lens[i] == 0, "standalone mismatch at " + std::to_string(i));
            ++standalone;
        }
    }
    require(dense == 4 && standalone == 8 && attn_moe == 8 && gdp_moe == 20, "layer taxonomy mismatch");
    require(remaining.empty(), "unexpected backbone tensor: " + (remaining.empty() ? "" : *remaining.begin()));
}

void validate_mtp(const md::ModelDescription& spec, const GgufHeader& mtp) {
    require(kv_u64(mtp, "nemochonk.block_count") == 41, "MTP block_count");
    require(kv_u64(mtp, "nemochonk.nextn_predict_layers") == 1, "MTP nextn_predict_layers");
    require(mtp.tensors.size() == 29, "MTP tensor count");
    std::set<std::string> remaining;
    std::unordered_map<std::string, const GgufTensor*> by_name;
    for (const auto& t : mtp.tensors) {
        require(remaining.insert(t.name).second, "duplicate MTP tensor: " + t.name);
        by_name[t.name] = &t;
    }
    auto consume = [&](const std::string& prefix, const char* role) {
        for (const auto& suffix : toml_str_array(spec, std::string("gguf_roles.") + role)) {
            const auto name = prefix + suffix;
            require(remaining.erase(name) == 1, "missing MTP tensor: " + name);
        }
    };
    consume("", "mtp_root");
    const std::string p = "blk." + std::to_string(toml_int(spec, "params.mtp.block_index")) + ".";
    consume(p, "attention_common");
    consume(p, "indexer");
    consume(p, "moe");
    consume(p, "mtp_nextn");
    require(ggml_type_name(by_name.at(p + "ffn_up_exps.weight")->ggml_type) == "MXFP4", "MTP up_exps MXFP4");
    require(ggml_type_name(by_name.at(p + "ffn_down_exps.weight")->ggml_type) == "MXFP4", "MTP down_exps MXFP4");
    require(ggml_type_name(by_name.at(p + "nextn.eh_proj.weight")->ggml_type) == "BF16", "MTP eh_proj BF16");
    require(remaining.empty(), "unexpected MTP tensor: " + (remaining.empty() ? "" : *remaining.begin()));
}

} // namespace

int main(int argc, char** argv) try {
    require(argc == 5, "usage: nemochonk_nano_config_tests MODEL.toml SHARD1.gguf SHARD2.gguf MTP.gguf");
    const auto spec = md::load(argv[1]);
    const auto s1 = read_gguf_header(argv[2]);
    const auto s2 = read_gguf_header(argv[3]);
    const auto mtp = read_gguf_header(argv[4]);

    validate_backbone_kv(spec, s1, s2);

    std::unordered_map<std::string, GgufTensor> inventory;
    for (const auto* shard : {&s1, &s2}) {
        for (const auto& t : shard->tensors)
            require(inventory.emplace(t.name, t).second, "duplicate tensor across shards: " + t.name);
    }
    require(inventory.size() == 1048, "expected 1048 total backbone tensors");

    validate_backbone_tensors(spec, s1, inventory);
    validate_mtp(spec, mtp);

    // Negative check: removing a tensor must fail validation.
    auto broken = inventory;
    broken.erase(broken.begin());
    bool rejected = false;
    try {
        validate_backbone_tensors(spec, s1, broken);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "missing tensor was unexpectedly accepted");

    std::cout << "OK: nemochonk_nano_95b validated (backbone=" << inventory.size()
              << " tensors [shard1=" << s1.tensors.size() << ", shard2=" << s2.tensors.size()
              << "], mtp=" << mtp.tensors.size()
              << " tensors, pattern=4 dense M- + 8 standalone M + 8 DSA/MoE *E + 20 GDP/MoE ME, "
                 "negative missing-tensor check rejected)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
