// GLM-5.3-Flash TP2 rank-slice plan (see glm_rank_plan.hpp).
#include "glm/load/glm_rank_plan.hpp"
#include "strix/serve/json.hpp"
#include "strix/weight/shard_name.hpp"

#include <dirent.h>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string_view>

namespace strix::glm::load {

namespace {

const serve::Json& require_field(const serve::Json& obj, std::string_view key) {
    if (!obj.is_object()) throw std::runtime_error("json: expected object");
    const serve::Json* value = obj.find(key);
    if (value == nullptr) throw std::runtime_error("json: missing key '" + std::string(key) + "'");
    return *value;
}
std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamoff end = f.tellg();
    if (end < 0 || static_cast<std::uint64_t>(end) > weight::kSafetensorsManifestMaxBytes)
        throw std::runtime_error("not a readable JSON file of at most 64 MiB: " + path);
    std::string text(static_cast<std::size_t>(end), '\0');
    f.seekg(0);
    if (!f.read(text.data(), static_cast<std::streamsize>(text.size()))) throw std::runtime_error("cannot read " + path);
    return text;
}

}  // namespace

Index::Index(const std::string& dir) {
    std::vector<std::string> names;
    std::ifstream probe(dir + "/model.safetensors.index.json");
    if (probe) {
        const serve::Json j = serve::parse_json_unique(read_text(dir + "/model.safetensors.index.json"));
        std::set<std::string> s;
        for (const auto& entry : require_field(j, "weight_map").as_object()) s.insert(entry.second.as_string());
        names.assign(s.begin(), s.end());
    } else {
        DIR* d = ::opendir(dir.c_str());
        if (d == nullptr) throw std::runtime_error("cannot list " + dir);
        while (const dirent* e = ::readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) names.push_back(n);
        }
        ::closedir(d);
        std::sort(names.begin(), names.end());
    }
    weight::TensorIndex common; common.container=weight::Container::safetensors; common.schema="safetensors@1";
    for (const std::string& n : names) {
        const std::string path = dir + "/" + n;
        std::shared_ptr<const weight::Source> source;
        auto status=weight::open_source(path,source,n);
        weight::TensorIndex index;
        if(status)status=weight::index_safetensors(source,index);
        if(!status)throw std::runtime_error("GLM index: "+status.detail);
        const auto file=static_cast<std::uint32_t>(files_.size());files_.push_back(path);
        for(const auto& raw:index.tensors) {
            TensorInfo t;t.dtype=raw.wire_dtype;t.shape=raw.extents;
            t.file=file;t.offset=raw.payload.range.offset;t.bytes=raw.payload.range.bytes;
            if(!tensors_.emplace(raw.name,std::move(t)).second)throw std::runtime_error("duplicate tensor "+raw.name);
            common.tensors.push_back(raw);
        }
    }
    auto status=weight::bind_glm(common,weights_);
    if(!status)throw std::runtime_error("GLM admission: "+status.detail);
}

const TensorInfo* Index::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

Split::Split(const std::string& json_path) {
    const serve::Json j = serve::parse_json_unique(read_text(json_path));
    for (const auto& [name, e] : require_field(j, "tensors").as_object()) {
        SplitEntry s;
        s.exl3 = require_field(e, "kind").as_string() == "exl3";
        const std::string& m = require_field(e, "mode").as_string();
        s.mode = m == "out" ? Mode::out : m == "in" ? Mode::in : m == "rows" ? Mode::rows : Mode::replicate;
        if (m != "out" && m != "in" && m != "rows" && m != "replicate") throw std::runtime_error("split mode " + m);
        const auto& rr = require_field(e, "ranges").as_array();
        for (unsigned r = 0; r < 2; ++r)
            for (const serve::Json& p : rr.at(r).as_array())
                s.ranges[r].emplace_back(static_cast<std::int64_t>(p.as_array().at(0).as_double()),
                                         static_cast<std::int64_t>(p.as_array().at(1).as_double()));
        entries_.emplace(name, std::move(s));
    }
    const auto& rb = require_field(j, "rank_bytes").as_array();
    rank_bytes_[0] = rb.at(0).as_double();
    rank_bytes_[1] = rb.at(1).as_double();
}

std::vector<Slice> rank_plan(const Index& index, const Split& split, unsigned rank, std::size_t* missing) {
    if (rank > 1) throw std::invalid_argument("rank must be 0 or 1");
    std::vector<Slice> out;
    std::size_t miss = 0;
    auto add = [](Slice& s, const TensorInfo& t, std::uint64_t at, std::uint64_t len) {
        if (at + len > t.bytes) throw std::runtime_error("piece outside tensor " + s.name);
        if (len == 0) return;
        s.pieces.push_back({t.file, t.offset + at, len});
        s.bytes += len;
    };
    for (const auto& [name, e] : split.entries()) {
        Slice s;
        s.name = name;
        s.exl3 = e.exl3;
        const auto& ranges = e.ranges[rank];
        if (!e.exl3) {
            const TensorInfo* t = index.find(name);
            if (t == nullptr) {
                ++miss;
                continue;
            }
            if (e.mode == Mode::replicate) {
                add(s, *t, 0, t->bytes);
            } else {
                if (e.mode != Mode::rows || t->shape.empty()) throw std::runtime_error("plain tensor split must be rows: " + name);
                const std::uint64_t row = t->bytes / t->shape[0];
                for (const auto& [b, en] : ranges) {
                    if (b < 0 || en <= b || static_cast<std::uint64_t>(en) > t->shape[0]) throw std::runtime_error("rows range " + name);
                    add(s, *t, static_cast<std::uint64_t>(b) * row, static_cast<std::uint64_t>(en - b) * row);
                }
            }
            out.push_back(std::move(s));
            continue;
        }
        const TensorInfo* tr = index.find(name + ".trellis");
        const TensorInfo* suh = index.find(name + ".suh");
        const TensorInfo* svh = index.find(name + ".svh");
        const TensorInfo* mul = index.find(name + ".mul1");
        if (tr == nullptr || suh == nullptr || svh == nullptr) {
            ++miss;
            continue;
        }
        if (tr->shape.size() != 3 || tr->dtype != "I16" || suh->dtype != "F16" || svh->dtype != "F16") throw std::runtime_error("EXL3 layout " + name);
        const std::uint64_t K16 = tr->shape[0], N16 = tr->shape[1], w = tr->shape[2] * 2;  // bytes per 16x16 tile
        if (suh->shape.at(0) != K16 * 16 || svh->shape.at(0) != N16 * 16) throw std::runtime_error("EXL3 suh/svh " + name);
        s.bits = tr->shape[2] / 16;
        std::uint64_t n = 0;
        for (const auto& [b, en] : ranges) {
            if (e.mode == Mode::replicate) break;
            if (b < 0 || en <= b || b % 128 != 0 || en % 128 != 0) throw std::runtime_error("EXL3 range alignment " + name);
            n += static_cast<std::uint64_t>(en - b);
        }
        switch (e.mode) {
            case Mode::replicate:
                add(s, *tr, 0, tr->bytes);
                add(s, *suh, 0, suh->bytes);
                add(s, *svh, 0, svh->bytes);
                s.tr_bytes = tr->bytes, s.suh_bytes = suh->bytes, s.svh_bytes = svh->bytes;
                s.rows = N16 * 16, s.cols = K16 * 16;
                break;
            case Mode::out:
                for (std::uint64_t i = 0; i < K16; ++i)
                    for (const auto& [b, en] : ranges) {
                        if (static_cast<std::uint64_t>(en) > N16 * 16) throw std::runtime_error("out range " + name);
                        add(s, *tr, (i * N16 + static_cast<std::uint64_t>(b) / 16) * w, static_cast<std::uint64_t>(en - b) / 16 * w);
                    }
                s.tr_bytes = K16 * (n / 16) * w;
                add(s, *suh, 0, suh->bytes);
                for (const auto& [b, en] : ranges) add(s, *svh, static_cast<std::uint64_t>(b) * 2, static_cast<std::uint64_t>(en - b) * 2);
                s.suh_bytes = suh->bytes, s.svh_bytes = n * 2;
                s.rows = n, s.cols = K16 * 16;
                break;
            case Mode::in:
                for (const auto& [b, en] : ranges) {
                    if (static_cast<std::uint64_t>(en) > K16 * 16) throw std::runtime_error("in range " + name);
                    add(s, *tr, static_cast<std::uint64_t>(b) / 16 * N16 * w, static_cast<std::uint64_t>(en - b) / 16 * N16 * w);
                }
                s.tr_bytes = n / 16 * N16 * w;
                for (const auto& [b, en] : ranges) add(s, *suh, static_cast<std::uint64_t>(b) * 2, static_cast<std::uint64_t>(en - b) * 2);
                add(s, *svh, 0, svh->bytes);
                s.suh_bytes = n * 2, s.svh_bytes = svh->bytes;
                s.rows = N16 * 16, s.cols = n;
                break;
            case Mode::rows:
                throw std::runtime_error("EXL3 group in rows mode " + name);
        }
        if (mul != nullptr) {
            add(s, *mul, 0, mul->bytes);
            s.mul1_bytes = mul->bytes;
        }
        out.push_back(std::move(s));
    }
    if (missing != nullptr) *missing = miss;
    return out;
}

std::vector<Piece> coalesce(const std::vector<Piece>& pieces) {
    std::vector<Piece> out;
    for (const Piece& p : pieces) {
        if (!out.empty() && out.back().file == p.file && out.back().src + out.back().len == p.src) out.back().len += p.len;
        else out.push_back(p);
    }
    return out;
}

}  // namespace strix::glm::load
