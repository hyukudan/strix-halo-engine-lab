#include "strix/model_input.hpp"
#include "strix/weight_archive.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_files.hpp"

#include "strix/deepseek41_model.hpp"
#include "strix/gguf_reader.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>

namespace strix::ds41::dspark {
namespace {

std::vector<std::uint8_t> read_range(const std::string& path, std::uint64_t offset, std::uint64_t bytes) {
    strix::ModelInput file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    file.seekg(static_cast<std::streamoff>(offset));
    std::vector<std::uint8_t> out(bytes);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    if (!file) throw std::runtime_error("short read in " + path);
    return out;
}
void load(LoadedWeights& m, const std::string& path, const gguf::FileInfo& file, const std::vector<std::string>& names, bool map_upload) {
    const auto mapping = map_upload ? std::make_shared<weights::MappedFile>(path) : nullptr;
    if (mapping) {
        mapping->record_load(path);
        m.files.push_back(mapping);
    }
    for (const auto& name : names) {
        const auto it = std::find_if(file.tensors.begin(), file.tensors.end(), [&](const auto& t) { return t.name == name; });
        if (it == file.tensors.end()) throw std::runtime_error("missing tensor " + name);
        if (mapping) {
            if (it->absolute_offset > mapping->size() || it->byte_size > mapping->size() - it->absolute_offset)
                throw std::runtime_error("short tensor in " + path);
            m.views[name] = {mapping->data() + it->absolute_offset, it->byte_size};
        } else {
            m.bytes[name] = read_range(path, it->absolute_offset, it->byte_size);
            m.views[name] = m.bytes.at(name);
        }
    }
}
std::string source_revision_of(const gguf::FileInfo& file) {
    if (const auto* rev = file.find_metadata("general.source.revision"); rev != nullptr && rev->string_value)
        return *rev->string_value;
    return {};
}
std::span<const float> f32(const LoadedWeights& m, const std::string& name) {
    const auto& b = m.views.at(name);
    return {reinterpret_cast<const float*>(b.data()), b.size() / 4U};
}
F16Matrix f16(const LoadedWeights& m, const std::string& name, std::uint32_t width) {
    const auto& b = m.views.at(name);
    return {{reinterpret_cast<const std::uint16_t*>(b.data()), b.size() / 2U}, width, static_cast<std::uint32_t>(b.size() / 2U / width)};
}
Q8WeightGrid q8(const LoadedWeights& m, const std::string& name, std::uint32_t width) {
    const auto& b = m.views.at(name);
    const std::uint64_t row = width / 32U * 34U;
    if (b.size() % row != 0U) throw std::runtime_error(name + " is not a Q8_0 matrix of width " + std::to_string(width));
    return {b, width, static_cast<std::uint32_t>(b.size() / row)};
}

} // namespace

std::unique_ptr<LoadedWeights> load_weights(const std::string& target, const std::string& draft, bool borrow_target_embed, bool map_upload) {
    auto m = std::make_unique<LoadedWeights>();
    const char* stage_names[] = {"hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight", "attn_norm.weight", "hc_ffn_fn.weight",
                                 "hc_ffn_base.weight", "hc_ffn_scale.weight", "ffn_norm.weight", "attn_sinks.weight", "attn_q_a.weight",
                                 "attn_q_b.weight", "attn_q_a_norm.weight", "attn_kv.weight", "attn_kv_a_norm.weight", "attn_output_a.weight",
                                 "attn_output_b.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "exp_probs_b_vl.bias",
                                 "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_exps.weight",
                                 "ffn_up_exps.weight", "ffn_down_exps.weight"};
    std::vector<std::string> names{"mtp.0.main_proj.weight", "mtp.0.main_norm.weight", "mtp.2.norm.weight", "mtp.2.markov_head.embed.weight",
                                   "mtp.2.markov_head.head.weight", "mtp.2.confidence_head.proj.weight"};
    for (int s = 0; s < 3; ++s)
        for (const char* n : stage_names) names.push_back("mtp." + std::to_string(s) + "." + n);
    const auto target_file = gguf::read_file(target);
    const auto draft_file = gguf::read_file(draft);
    const std::string target_rev = source_revision_of(target_file);
    const std::string draft_rev = source_revision_of(draft_file);
    if (!deepseek41::pack_matches_base_revision(target_rev, target, draft_rev, draft))
        throw std::invalid_argument("ds41 dspark: checkpoint source revision mismatch (target='" +
                                    (target_rev.empty() ? std::filesystem::path(target).filename().string() : target_rev) +
                                    "', draft='" +
                                    (draft_rev.empty() ? std::filesystem::path(draft).filename().string() : draft_rev) + "')");
    load(*m, draft, draft_file, names, map_upload);
    load(*m, target, target_file, {"output.weight"}, map_upload);
    if (borrow_target_embed) {
        const auto& tensors = target_file.tensors;
        const auto it = std::find_if(tensors.begin(), tensors.end(), [](const auto& t) { return t.name == "token_embd.weight"; });
        if (it == tensors.end() || it->ggml_type != 1U || it->dimensions != std::vector<std::uint64_t>{hidden, vocab} ||
            it->byte_size != std::uint64_t{hidden} * vocab * sizeof(std::uint16_t))
            throw std::runtime_error("DSpark requires the target F16 token embedding");
    } else load(*m, target, target_file, {"token_embd.weight"}, map_upload);
    auto& w = m->weights;
    const auto& L = *m;
    w.main_proj = q8(L, "mtp.0.main_proj.weight", main_width);
    w.main_norm = f32(L, "mtp.0.main_norm.weight");
    w.final_norm = f32(L, "mtp.2.norm.weight");
    w.transition_token_embedding = f16(L, "mtp.2.markov_head.embed.weight", markov_rank);
    w.markov_head = f16(L, "mtp.2.markov_head.head.weight", markov_rank);
    w.confidence = f32(L, "mtp.2.confidence_head.proj.weight");
    w.token_embd = borrow_target_embed ? F16Matrix{{}, hidden, vocab} : f16(L, "token_embd.weight", hidden);
    w.output = q8(L, "output.weight", hidden);
    for (std::uint32_t s = 0; s < stages; ++s) {
        const std::string p = "mtp." + std::to_string(s) + ".";
        auto& st = w.stage[s];
        st.hc_attn_fn = f16(L, p + "hc_attn_fn.weight", stream_width); st.hc_ffn_fn = f16(L, p + "hc_ffn_fn.weight", stream_width);
        st.hc_attn_scale = f32(L, p + "hc_attn_scale.weight"); st.hc_attn_base = f32(L, p + "hc_attn_base.weight");
        st.hc_ffn_scale = f32(L, p + "hc_ffn_scale.weight"); st.hc_ffn_base = f32(L, p + "hc_ffn_base.weight");
        st.attn_norm = f32(L, p + "attn_norm.weight"); st.ffn_norm = f32(L, p + "ffn_norm.weight"); st.sinks = f32(L, p + "attn_sinks.weight");
        st.q_norm = f32(L, p + "attn_q_a_norm.weight"); st.kv_norm = f32(L, p + "attn_kv_a_norm.weight");
        st.q_a = q8(L, p + "attn_q_a.weight", hidden); st.q_b = q8(L, p + "attn_q_b.weight", q_rank); st.kv = q8(L, p + "attn_kv.weight", hidden);
        st.out_a = q8(L, p + "attn_output_a.weight", o_group_width); st.out_b = q8(L, p + "attn_output_b.weight", o_width);
        st.router = f32(L, p + "ffn_gate_inp.weight"); st.bias = f32(L, p + "exp_probs_b.bias"); st.bias_image = f32(L, p + "exp_probs_b_vl.bias");
        st.routed.gate_up_format = WeightFormat::mxfp4; st.routed.down_format = WeightFormat::mxfp4;
        st.routed.gate = L.views.at(p + "ffn_gate_exps.weight"); st.routed.up = L.views.at(p + "ffn_up_exps.weight");
        st.routed.down = L.views.at(p + "ffn_down_exps.weight"); st.routed.hidden = hidden; st.routed.inter = inter;
        st.shared.gate_up_format = WeightFormat::q8_0; st.shared.down_format = WeightFormat::q8_0;
        st.shared.gate = L.views.at(p + "ffn_gate_shexp.weight"); st.shared.up = L.views.at(p + "ffn_up_shexp.weight");
        st.shared.down = L.views.at(p + "ffn_down_shexp.weight"); st.shared.hidden = hidden; st.shared.inter = inter;
        if (st.q_a.outputs != q_rank || st.q_b.outputs != q_width || st.kv.outputs != head_dim || st.out_a.outputs != o_width ||
            st.out_b.outputs != hidden || st.router.size() % hidden != 0U)
            throw std::runtime_error("unexpected draft stage geometry");
        // 128 experts, or a pruned sidecar stage: top_k .. 128 router rows with bias and routed tensors of that count
        const std::size_t e = stage_experts(st);
        const std::size_t gate_bytes = st.routed.gate_row_bytes() * inter, down_bytes = st.routed.down_row_bytes() * hidden;
        if (e < top_k || e > max_experts || st.bias.size() != e || st.bias_image.size() != e || st.routed.gate.size() != e * gate_bytes ||
            st.routed.up.size() != e * gate_bytes || st.routed.down.size() != e * down_bytes)
            throw std::runtime_error("unexpected draft stage expert count");
    }
    if (w.main_proj.outputs != hidden || w.output.outputs != vocab || w.token_embd.outputs != vocab || w.markov_head.outputs != vocab ||
        w.confidence.size() != confidence_width)
        throw std::runtime_error("unexpected drafter geometry");
    return m;
}

} // namespace strix::ds41::dspark
