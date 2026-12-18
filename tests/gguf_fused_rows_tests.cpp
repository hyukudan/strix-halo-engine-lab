// Host test of the shared fused-row split (strix/gguf_fused_rows.hpp) and of the Qwen family rules
// (strix/qwen_fused_rows.hpp) on the published Qwen4 UD-Q4_K_XL geometry.
#include "strix/gguf_fused_rows.hpp"
#include "strix/qwen_fused_rows.hpp"
#include "strix/qwen_weight_packs.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

using strix::gguf::FileInfo;
using strix::gguf::MetadataEntry;
using strix::gguf::TensorInfo;

constexpr std::uint32_t q8_0 = 8, q5_k = 13, f32 = 0;

MetadataEntry u(const std::string& key, std::uint64_t value) {
    MetadataEntry e;
    e.key = key;
    e.type = strix::gguf::ValueType::uint32;
    e.unsigned_value = value;
    return e;
}

std::uint64_t row_bytes(std::uint32_t type, std::uint64_t columns) {
    const auto g = strix::gguf::tensor_type_geometry(type);
    return columns / g->block_elements * g->block_bytes;
}

// Tensors laid out back to back from `base` (relative offsets from 0), like a reader result.
struct Builder {
    FileInfo info;
    std::uint64_t at = 0;
    std::uint64_t base = 4096;
    void add(const std::string& name, std::uint32_t type, std::uint64_t columns, std::uint64_t rows) {
        TensorInfo t;
        t.name = name;
        t.ggml_type = type;
        t.dimensions = {columns, rows};
        t.byte_size = row_bytes(type, columns) * rows;
        t.relative_offset = at;
        t.absolute_offset = base + at;
        t.absolute_end = t.absolute_offset + t.byte_size;
        at += (t.byte_size + 31U) / 32U * 32U;
        info.tensors.push_back(t);
    }
};

Builder qwen4_geometry() {
    Builder b;
    MetadataEntry arch;
    arch.key = "general.architecture";
    arch.type = strix::gguf::ValueType::string;
    arch.string_value = "qwen4exp";
    b.info.metadata = {arch, u("qwen4exp.ssm.inner_size", 4096), u("qwen4exp.ssm.time_step_rank", 32),
                       u("qwen4exp.hyper_connection.low_rank", 256), u("qwen4exp.hyper_connection.count", 4)};
    b.add("blk.0.attn_norm.weight", f32, 2048, 1);
    b.add("blk.0.attn_qkv_gate.weight", q8_0, 2048, 12288);
    b.add("blk.0.ssm_beta_alpha.weight", q8_0, 2048, 64);
    b.add("blk.0.hc_attn_down_inject.weight", q8_0, 8192, 260);
    b.add("blk.0.hc_ffn_down_inject.weight", q8_0, 8192, 260);
    b.add("blk.40.hc_ffn_down_inject.weight", q5_k, 8192, 260);
    return b;
}

const TensorInfo* find(const FileInfo& info, const std::string& name) {
    for (const auto& t : info.tensors)
        if (t.name == name) return &t;
    return nullptr;
}

bool throws(FileInfo info, const char* needle) {
    try {
        (void)strix::gguf::split_fused_rows(info, strix::qwen_fused::rules);
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

}  // namespace

int main() {
    {  // the published geometry splits into the engine's names, byte ranges tile the fused tensor exactly
        auto b = qwen4_geometry();
        const auto fused = b.info.tensors;
        const auto receipt = strix::gguf::split_fused_rows(b.info, strix::qwen_fused::rules);
        check(receipt.splits.size() == 5U, "five fused tensors split");
        check(b.info.tensors.size() == fused.size() + 5U, "each fused tensor becomes two");
        check(b.info.tensors[0].name == "blk.0.attn_norm.weight", "unrelated tensor untouched and in place");
        check(b.info.tensors[1].name == "blk.0.attn_qkv.weight" && b.info.tensors[2].name == "blk.0.attn_gate.weight",
              "parts take the fused tensor's position, first part first");
        const auto* qkv = find(b.info, "blk.0.attn_qkv.weight");
        const auto* z = find(b.info, "blk.0.attn_gate.weight");
        const std::uint64_t r = row_bytes(q8_0, 2048);
        check(qkv && qkv->dimensions[1] == 8192U && qkv->dimensions[0] == 2048U, "attn_qkv = 8192 rows (rest)");
        check(z && z->dimensions[1] == 4096U, "attn_gate = ssm.inner_size rows");
        check(qkv && z && qkv->absolute_offset == fused[1].absolute_offset &&
                  z->absolute_offset == fused[1].absolute_offset + 8192U * r &&
                  z->absolute_end == fused[1].absolute_end && qkv->byte_size + z->byte_size == fused[1].byte_size,
              "qkv/gate byte ranges tile the fused bytes");
        check(z && z->relative_offset == fused[1].relative_offset + 8192U * r, "relative offset follows");
        check(z && z->ggml_type == q8_0, "type kept (no requantisation)");
        const auto* beta = find(b.info, "blk.0.ssm_beta.weight");
        const auto* alpha = find(b.info, "blk.0.ssm_alpha.weight");
        check(beta && alpha && beta->dimensions[1] == 32U && alpha->dimensions[1] == 32U &&
                  alpha->absolute_offset == beta->absolute_end,
              "beta = first 32 rows, alpha = next 32");
        const auto* down = find(b.info, "blk.0.hc_attn_down.weight");
        const auto* inject = find(b.info, "blk.0.hc_attn_inject.weight");
        check(down && inject && down->dimensions[1] == 256U && inject->dimensions[1] == 4U &&
                  inject->absolute_offset == down->absolute_offset + 256U * row_bytes(q8_0, 8192),
              "hc down = low_rank rows, inject = count rows");
        const auto* mtp_down = find(b.info, "blk.40.hc_ffn_down.weight");
        check(mtp_down && mtp_down->ggml_type == q5_k && mtp_down->byte_size == 256U * row_bytes(q5_k, 8192),
              "K-quant rows split the same way (Q5_K, MTP block)");
        check(find(b.info, "blk.0.attn_qkv_gate.weight") == nullptr, "fused name no longer listed");
        check(receipt.line() ==
                  "fused-rows: 5 tensors split into row views (attn_qkv_gate.weight x1, ssm_beta_alpha.weight x1, "
                  "hc_attn_down_inject.weight x1, hc_ffn_down_inject.weight x2)",
              "receipt line");
    }
    {  // split layout (every file the engine reads today): no change at all
        Builder b;
        MetadataEntry arch;
        arch.key = "general.architecture";
        arch.string_value = "qwen4exp";
        b.info.metadata = {arch};
        b.add("blk.0.attn_qkv.weight", q8_0, 2048, 8192);
        b.add("blk.0.attn_gate.weight", q8_0, 2048, 4096);
        const auto before = b.info.tensors;
        const auto receipt = strix::gguf::split_fused_rows(b.info, strix::qwen_fused::rules);
        check(receipt.splits.empty() && receipt.line() == "fused-rows: none", "split file: empty receipt");
        check(b.info.tensors.size() == before.size() && b.info.tensors[0].absolute_offset == before[0].absolute_offset &&
                  b.info.tensors[1].name == before[1].name,
              "split file: tensors unchanged");
    }
    {  // refusals
        auto mixed = qwen4_geometry();
        mixed.add("blk.0.attn_gate.weight", q8_0, 2048, 4096);
        check(throws(mixed.info, "mixed fused/split"), "fused + split name refused");

        auto missing = qwen4_geometry();
        missing.info.metadata.pop_back();  // hyper_connection.count
        check(throws(missing.info, "hyper_connection.count is missing"), "missing key refused");

        auto rows = qwen4_geometry();
        rows.info.tensors[2].dimensions[1] = 66;
        rows.info.tensors[2].byte_size = 66U * row_bytes(q8_0, 2048);
        check(throws(rows.info, "66 rows != declared 64"), "beta/alpha rows must add up");

        auto rest = qwen4_geometry();
        rest.info.tensors[1].dimensions[1] = 4096;
        rest.info.tensors[1].byte_size = 4096U * row_bytes(q8_0, 2048);
        check(throws(rest.info, "leave nothing"), "remainder part must be non-empty");

        auto size = qwen4_geometry();
        size.info.tensors[3].byte_size += 34U;
        check(throws(size.info, "byte size"), "byte size must be rows x row bytes");

        auto rank = qwen4_geometry();
        rank.info.tensors[2].dimensions = {2048, 64, 1};
        check(throws(rank.info, "2-D"), "non 2-D refused");

        auto noarch = qwen4_geometry();
        noarch.info.metadata.erase(noarch.info.metadata.begin());
        check(throws(noarch.info, "general.architecture"), "architecture needed");

        // crafted metadata: low_rank + count wraps around to the fused row count (260)
        auto wrap = qwen4_geometry();
        wrap.info.metadata[3].unsigned_value = UINT64_MAX;
        wrap.info.metadata[4].unsigned_value = 261;
        check(throws(wrap.info, "exceeds 260 rows"), "part rows > fused rows refused (no wrap)");

        auto sum = qwen4_geometry();
        sum.info.metadata[3].unsigned_value = 200;
        sum.info.metadata[4].unsigned_value = 100;
        check(throws(sum.info, "declared part rows exceed"), "part rows summing past the fused rows refused");

        auto big = qwen4_geometry();
        big.info.tensors[2].dimensions = {std::uint64_t{1} << 60, 64};
        check(throws(big.info, "overflow"), "rows x row bytes overflow refused");

        auto end = qwen4_geometry();
        end.info.tensors[2].absolute_end -= 34U;
        check(throws(end.info, "ends outside the fused tensor"), "view past the fused tensor end refused");
    }
    {  // no rules: nothing happens even on a fused file
        auto b = qwen4_geometry();
        const auto receipt = strix::gguf::split_fused_rows(b.info, {});
        check(receipt.splits.empty() && find(b.info, "blk.0.attn_qkv_gate.weight") != nullptr, "no rules: no change");
    }
    {  // the published UD inventory (one layer of each kind, split names) is the UD pack; our q4_k mix is not
        auto ud = qwen4_geometry();
        (void)strix::gguf::split_fused_rows(ud.info, strix::qwen_fused::rules);
        constexpr std::uint32_t q4_k = 12, q6_k = 14, iq4_nl = 20, bf16 = 30, f16 = 1, q5_1 = 7;
        ud.add("token_embd.weight", iq4_nl, 2048, 8);
        ud.add("per_layer_token_embd.weight", iq4_nl, 128, 8);
        ud.add("output.weight", q6_k, 2048, 8);
        ud.add("output_hc_down.weight", q8_0, 8192, 256);
        ud.add("blk.0.ffn_gate_exps.weight", q4_k, 2048, 512);
        ud.add("blk.0.ffn_up_exps.weight", q4_k, 2048, 512);
        ud.add("blk.0.ffn_down_exps.weight", q6_k, 512, 2048);
        ud.add("blk.1.ffn_gate_exps.weight", q5_k, 2048, 512);
        ud.add("blk.1.ffn_up_exps.weight", q5_k, 2048, 512);
        ud.add("blk.1.ffn_down_exps.weight", q5_k, 512, 2048);
        ud.add("blk.3.attn_output.weight", q8_0, 4096, 2048);
        ud.add("blk.3.indexer.k_proj.weight", bf16, 2048, 128);
        ud.add("blk.1.ple_conv1d.weight", f16, 4, 128);
        ud.add("blk.40.attn_q.weight", q5_k, 2048, 8192);
        const auto admitted = strix::qwen_packs::admit_qwen4_ud(ud.info);
        check(admitted.pack && admitted.pack->id == "qwen4-ud-q4kxl-v1" && admitted.pack->arithmetic == "exact",
              "UD inventory admitted by the UD declaration");
        auto ours = ud;
        for (auto& t : ours.info.tensors)
            if (t.name == "blk.0.ffn_down_exps.weight") t.ggml_type = q5_1;
        const auto declined = strix::qwen_packs::admit_qwen4_ud(ours.info);
        check(!declined.pack && declined.reason.find("blk.0.ffn_down_exps.weight (type 7)") != std::string::npos,
              "our q4_k mix (Q5_1 down) is not the UD pack");
        auto head = ud;
        for (auto& t : head.info.tensors)
            if (t.name == "output.weight") t.ggml_type = q8_0;
        check(!strix::qwen_packs::admit_qwen4_ud(head.info).pack, "lm head rule is the head only (attn_output is dense)");
        // The explicit Qwen4 list keeps UD as UD (exact arithmetic label, not TURBO class).
        const auto ud_again = strix::qwen_packs::admit_qwen4_pack(ud.info);
        check(ud_again.pack == &strix::qwen_packs::qwen4_explicit[0] && !strix::qwen_packs::turbo_class(*ud_again.pack),
              "explicit Qwen4 list: UD stays the exact-labelled UD pack");
        // UD+5: the same experts, Q8_0 embedding / head, Q5_1 PLE -> the TURBO-class pack.
        auto udp = ud;
        for (auto& t : udp.info.tensors) {
            const bool expert = t.name.find("_exps") != std::string::npos;
            if (t.name == "token_embd.weight" || t.name == "output.weight" || (!expert && t.ggml_type == q5_k))
                t.ggml_type = q8_0;  // our dense is Q8_0 everywhere (UD has Q5_K dense in the last block)
            if (t.ggml_type == f16) t.ggml_type = f32;  // our converter stores the PLE conv as F32
            if (t.name == "per_layer_token_embd.weight") t.ggml_type = q5_1;
        }
        const auto turbo = strix::qwen_packs::admit_qwen4_pack(udp.info);
        check(turbo.pack && turbo.pack->id == strix::qwen_packs::qwen4_udplus_pack_id &&
                  turbo.pack->arithmetic == "turbo:qwen4-udplus-native-v1" && strix::qwen_packs::turbo_class(*turbo.pack),
              "UD+5 inventory (Q4_K gate/up in block 0) keeps the UD+5 TURBO-class pack");
        // G5: UD+5 with every routed gate/up at Q5_K -> its own pack id, the Qwen4 TURBO pack.
        auto g5 = udp;
        for (auto& t : g5.info.tensors)
            if (t.name.find("_gate_exps") != std::string::npos || t.name.find("_up_exps") != std::string::npos)
                t.ggml_type = q5_k;
        const auto g5_pack = strix::qwen_packs::admit_qwen4_pack(g5.info);
        check(g5_pack.pack && g5_pack.pack->id == strix::qwen_packs::qwen4_g5_pack_id &&
                  strix::qwen_packs::qwen4_turbo_pack_id == strix::qwen_packs::qwen4_g5_pack_id &&
                  g5_pack.pack->arithmetic == "turbo:qwen4-udplus-native-v1" && strix::qwen_packs::turbo_class(*g5_pack.pack),
              "G5 inventory (Q5_K gate/up everywhere) admitted as the Qwen4 TURBO pack");
        auto quality = g5.info;
        for (auto& tensor : quality.tensors) {
            if (tensor.ggml_type == f32) continue;
            const bool hc = tensor.name.starts_with("output_hc_") ||
                            tensor.name.find(".hc_attn_") != std::string::npos ||
                            tensor.name.find(".hc_ffn_") != std::string::npos;
            tensor.ggml_type = hc ? bf16 : q8_0;
        }
        auto hc_norm = quality.tensors.front();
        hc_norm.name = "blk.0.hc_attn_norm.weight";
        hc_norm.ggml_type = f32;
        quality.tensors.push_back(hc_norm);
        const auto quality_pack = strix::qwen_packs::admit_qwen4_pack(quality);
        check(quality_pack.pack && quality_pack.pack->id == strix::qwen_packs::qwen4_q8hc_pack_id,
              "Q8 PLE and BF16 HC identify the Qwen4 Q8HC pack");
        for (auto& tensor : quality.tensors)
            if (tensor.name == "output_hc_down.weight") tensor.ggml_type = q8_0;
        check(!strix::qwen_packs::admit_qwen4_pack(quality).pack, "Q8HC refuses quantized HC projections");

        auto g5_one_q4 = g5;  // a single Q4_K gate/up block is UD+5, never G5
        for (auto& t : g5_one_q4.info.tensors)
            if (t.name == "blk.0.ffn_gate_exps.weight" || t.name == "blk.0.ffn_up_exps.weight") t.ggml_type = q4_k;
        const auto back = strix::qwen_packs::admit_qwen4_pack(g5_one_q4.info);
        check(back.pack && back.pack->id == strix::qwen_packs::qwen4_udplus_pack_id, "one Q4_K gate/up block: UD+5");
        auto g5_split = g5;  // gate Q5_K with up Q4_K in one block: the pair rule refuses both 4-bit TURBO packs
        for (auto& t : g5_split.info.tensors)
            if (t.name == "blk.0.ffn_up_exps.weight") t.ggml_type = q4_k;
        check(!strix::qwen_packs::admit_qwen4_pack(g5_split.info).pack, "gate/up of one block must share a type");
        auto g5_ud_head = g5;  // G5 experts with the UD IQ4_NL embedding: neither G5 nor UD (UD gate rule allows Q5_K)
        for (auto& t : g5_ud_head.info.tensors)
            if (t.name == "token_embd.weight") t.ggml_type = iq4_nl;
        const auto mixed = strix::qwen_packs::admit_qwen4_pack(g5_ud_head.info);
        check(!mixed.pack || mixed.pack->id != strix::qwen_packs::qwen4_g5_pack_id, "G5 requires the Q8_0 embedding");
        check(!strix::qwen_packs::admit_qwen4_ud(udp.info).pack, "UD+5 is not the UD pack (Q8_0 embedding/head)");
        auto exact = udp;  // our Q8_0 EXACT pack: Q8_0 routed experts -> neither explicit pack
        for (auto& t : exact.info.tensors)
            if (t.name.find("_exps") != std::string::npos) t.ggml_type = q8_0;
        check(!strix::qwen_packs::admit_qwen4_pack(exact.info).pack, "Q8_0 experts: no TURBO-class label");
        auto h32 = udp;
        constexpr auto rotated = strix::moe_core::h32::gguf_type;
        for (auto& t : h32.info.tensors)
            if (t.name.ends_with("_exps.weight")) t.ggml_type = rotated;
        const auto geom = strix::gguf::tensor_type_geometry(rotated);
        check(geom && geom->block_elements == 32 && geom->block_bytes == 18, "H32 IQ4_NL wire geometry");
        const auto h32_pack = strix::qwen_packs::admit_qwen4_pack(h32.info);
        check(h32_pack.pack && h32_pack.pack->id == strix::qwen_packs::qwen4_h32_pack_id &&
              strix::qwen_packs::turbo_class(*h32_pack.pack), "H32 experts use the explicit TURBO pack identity");
        strix::qwen_packs::require_qwen4_h32_pack(h32.info, true);
        const auto refuses_h32 = [](const auto& info, bool turbo_tier) {
            try { strix::qwen_packs::require_qwen4_h32_pack(info, turbo_tier); }
            catch (const std::invalid_argument&) { return true; }
            return false;
        };
        check(refuses_h32(h32.info, false), "H32 pack requires TURBO (FAST refused until gate v2)");
        namespace basis = strix::moe_core::h32;
        namespace packs = strix::qwen_packs;
        check(!packs::admit_cuda_h32(h32.info).pack, "CUDA requires the H32 version marker");
        Builder cuda_h32;
        cuda_h32.info.metadata = {h32.info.metadata.front(), u("qwen4exp.block_count", 1),
            u("qwen4exp.embedding_length", 96), u("qwen4exp.expert_feed_forward_length", 64),
            u("qwen4exp.expert_count", 2)};
        MetadataEntry marker;
        marker.key = basis::metadata_key;
        marker.type = strix::gguf::ValueType::string;
        marker.string_value = basis::version;
        cuda_h32.info.metadata.push_back(marker);
        const auto add_expert = [&](const char* name, unsigned k, unsigned n) {
            cuda_h32.add(name, rotated, k, n * 2U);
            cuda_h32.info.tensors.back().dimensions = {k, n, 2};
        };
        add_expert("blk.0.ffn_gate_exps.weight", 96, 64);
        add_expert("blk.0.ffn_up_exps.weight", 96, 64);
        add_expert("blk.0.ffn_down_exps.weight", 64, 96);
        cuda_h32.add("per_layer_token_embd.weight", packs::t::bf16, 32, 2);
        cuda_h32.add("token_embd.weight", q8_0, 96, 2);
        cuda_h32.add("output.weight", q8_0, 96, 2);
        check(row_bytes(rotated, 96) == 54, "CUDA H32 K96 uses three 18-byte blocks");
        const auto accept_cuda = [&](const FileInfo& info) { return packs::admit_file(info, basis::version).pack; };
        check(accept_cuda(cuda_h32.info) && accept_cuda(cuda_h32.info)->id == packs::qwen4_h32_pack_id,
              "CUDA admits the versioned H32 pack");
        check(!packs::admit_file(cuda_h32.info).pack, "the incumbent CUDA/EXACT reader rejects type 201");
        for (const auto ple_type : {packs::t::bf16, packs::t::iq4_nl, packs::t::q5_1, packs::t::q8_0}) {
            auto ple_info = cuda_h32.info;
            ple_info.tensors[3].ggml_type = ple_type;
            check(accept_cuda(ple_info) != nullptr, "H32 keeps an admitted PLE type");
        }
        auto bad = cuda_h32.info;
        bad.metadata.back().string_value = "h32-iq4-nl-v2";
        check(!accept_cuda(bad), "CUDA refuses an unknown H32 version");
        bad = cuda_h32.info;
        bad.tensors[2].dimensions[0] = 33;
        check(!accept_cuda(bad), "CUDA refuses a partial K32 group");
        bad = cuda_h32.info;
        bad.tensors[2].dimensions.pop_back();
        check(!accept_cuda(bad), "CUDA refuses the wrong expert tensor rank");
        bad = cuda_h32.info;
        bad.tensors.erase(bad.tensors.begin() + 2);
        check(!accept_cuda(bad), "CUDA refuses a missing down projection");
        bad = cuda_h32.info;
        bad.tensors[1].ggml_type = iq4_nl;
        check(!accept_cuda(bad), "CUDA refuses a mixed expert basis");

        for (unsigned block = 0; block < 3; ++block) {
            float values[basis::width]{}, original[basis::width]{};
            for (unsigned j = 0; j < basis::width; ++j)
                values[j] = original[j] = static_cast<float>(static_cast<int>(j * 3U + block) % 17 - 8);
            basis::butterfly_fragment(values, 0, [](float value, unsigned) { return value; });
            for (unsigned out = 0; out < basis::width; ++out) {
                float sum = 0.0F;
                for (unsigned j = 0; j < basis::width; ++j) {
                    const bool minus = ((0x6a09e667U >> j) ^ static_cast<unsigned>(std::popcount(j & out))) & 1U;
                    sum += minus ? -original[j] : original[j];
                }
                check(values[out] == sum * basis::norm, "H32 signed butterfly matches the Sylvester matrix");
            }
            // Emulate the CUDA eight-lane exchange with an independent
            // direct evaluation of each requested peer at the previous stage.
            for (unsigned lane = 0; lane < 8; ++lane) {
                float fragment[4]{};
                for (unsigned j = 0; j < 4; ++j) fragment[j] = original[4U * lane + j];
                unsigned calls = 0;
                basis::butterfly_fragment(fragment, 4U * lane, [&](float, unsigned stride) {
                    const unsigned span = stride * 4U;
                    const unsigned peer = 4U * (lane ^ stride) + calls++ % 4U;
                    const unsigned base = peer - peer % span;
                    float sum = 0.0F;
                    for (unsigned j = 0; j < span; ++j) {
                        const bool minus = ((0x6a09e667U >> (base + j)) ^
                            static_cast<unsigned>(std::popcount(j & (peer % span)))) & 1U;
                        sum += minus ? -original[base + j] : original[base + j];
                    }
                    return sum;
                });
                for (unsigned j = 0; j < 4; ++j)
                    check(fragment[j] == values[4U * lane + j], "H32 CUDA fragment traversal covers all signs and groups");
            }
        }
        for (auto& t : h32.info.tensors)
            if (t.name == "blk.0.ffn_up_exps.weight") t.ggml_type = q8_0;
        check(refuses_h32(h32.info, true), "H32 mixed basis is refused");
        auto ple = udp;  // an IQ4_NL PLE table with Q8_0 embedding/head is neither UD nor UD+5
        for (auto& t : ple.info.tensors)
            if (t.name == "per_layer_token_embd.weight") t.ggml_type = iq4_nl;
        check(!strix::qwen_packs::admit_qwen4_pack(ple.info).pack, "UD+5 requires the Q5_1 PLE table");
        // A Q8_0 PLE table (convert.py --repack-ple --ple-type q8_0): UD+5 and G5 keep the TURBO class under their own
        // ids, never the Q5_1-table ids; the H32 pack admits it like the other gather types; BF16 stays undeclared.
        const auto with_table = [&](const auto& base, std::uint32_t type) {
            auto b = base;
            for (auto& t : b.info.tensors)
                if (t.name == "per_layer_token_embd.weight") t.ggml_type = type;
            return b;
        };
        const auto g5_q8 = strix::qwen_packs::admit_qwen4_pack(with_table(g5, q8_0).info);
        check(g5_q8.pack && g5_q8.pack->id == strix::qwen_packs::qwen4_g5_q8ple_pack_id &&
                  g5_q8.pack->id != strix::qwen_packs::qwen4_turbo_pack_id &&
                  g5_q8.pack->arithmetic == g5_pack.pack->arithmetic && strix::qwen_packs::turbo_class(*g5_q8.pack),
              "G5 + Q8_0 PLE table: its own TURBO-class pack id");
        const auto udp_q8 = strix::qwen_packs::admit_qwen4_pack(with_table(udp, q8_0).info);
        check(udp_q8.pack && udp_q8.pack->id == strix::qwen_packs::qwen4_udplus_q8ple_pack_id &&
                  udp_q8.pack->arithmetic == turbo.pack->arithmetic && strix::qwen_packs::turbo_class(*udp_q8.pack),
              "UD+5 + Q8_0 PLE table: its own TURBO-class pack id");
        check(strix::qwen_packs::admit_qwen4_pack(g5.info).pack == g5_pack.pack &&
                  strix::qwen_packs::admit_qwen4_pack(udp.info).pack == turbo.pack,
              "the Q5_1-table packs keep their ids");
        check(!strix::qwen_packs::admit_qwen4_pack(with_table(g5, bf16).info).pack &&
                  !strix::qwen_packs::admit_qwen4_pack(with_table(g5, iq4_nl).info).pack,
              "G5 with a BF16 or IQ4_NL table stays undeclared");
        {
            auto h32_q8 = with_table(udp, q8_0);
            for (auto& t : h32_q8.info.tensors)
                if (t.name.ends_with("_exps.weight")) t.ggml_type = strix::moe_core::h32::gguf_type;
            const auto pack = strix::qwen_packs::admit_qwen4_pack(h32_q8.info);
            check(pack.pack && pack.pack->id == strix::qwen_packs::qwen4_h32_pack_id, "H32 experts + Q8_0 PLE table: the H32 pack");
            bool refused = false;
            try { strix::qwen_packs::require_qwen4_h32_pack(h32_q8.info, true); }
            catch (const std::invalid_argument&) { refused = true; }
            check(!refused, "H32 experts + Q8_0 PLE table load under TURBO");
        }
        const auto without = [&](std::string_view drop) {
            auto b = udp;
            std::erase_if(b.info.tensors, [&](const auto& t) { return t.name.find(drop) != std::string::npos; });
            return strix::qwen_packs::admit_qwen4_pack(b.info);
        };
        const auto no_ple = without("per_layer_token_embd");
        check(!no_ple.pack && no_ple.reason.find("per_layer_token_embd.weight") != std::string::npos,
              "UD+5 refused without its PLE table");
        check(!without("_exps").pack, "UD+5 refused without routed experts (an all-Q8_0 file of another model)");
        check(!without("token_embd.weight").pack, "UD+5 refused without the embedding (token_embd also covers the PLE name)");
        // G5 with the two PLE projections Q8_0 and the projection label: the census still names G5 (TURBO class), the
        // label is read apart and admitted.
        auto g5_ple = g5;
        g5_ple.add("blk.1.ple_key.weight", q8_0, 2048, 1024);
        g5_ple.add("blk.1.ple_value.weight", q8_0, 2048, 256);
        MetadataEntry label;
        label.key = std::string(strix::qwen_packs::qwen4_ple_projection_key);
        label.type = strix::gguf::ValueType::string;
        label.string_value = std::string(strix::qwen_packs::qwen4_ple_proj_q8_label);
        g5_ple.info.metadata.push_back(label);
        const auto g5_ple_pack = strix::qwen_packs::admit_qwen4_pack(g5_ple.info);
        const auto g5_ple_label = strix::qwen_packs::read_ple_projection_label(g5_ple.info);
        check(g5_ple_pack.pack == g5_pack.pack && g5_ple_label.refusal.empty() && g5_ple_label.pairs == 1,
              "G5 + Q8_0 PLE projections: census G5, label admitted apart");
    }
    {  // Qwen4 PLE projection label (convert.py --ple-proj-q8): shared reader, tier rule, receipt, census kept apart.
        namespace qp = strix::qwen_packs;
        constexpr std::uint32_t bf16 = 30, iq4_nl = 20;
        const auto label_entry = [](std::string value) {
            MetadataEntry e;
            e.key = std::string(qp::qwen4_ple_projection_key);
            e.type = strix::gguf::ValueType::string;
            e.string_value = std::move(value);
            return e;
        };
        // Two PLE blocks and the PLE table; `projections` and `table` are their storage types. One input width (2048);
        // the key projection's rows are the expanded width (4 x 256), the value projection's the hidden width (256).
        const auto ple_file = [&](std::uint32_t projections, std::uint32_t table) {
            auto b = qwen4_geometry();
            b.add("per_layer_token_embd.weight", table, 256, 64);
            for (const char* block : {"blk.0.", "blk.4."}) {
                b.add(std::string(block) + "ple_key.weight", projections, 2048, 1024);
                b.add(std::string(block) + "ple_value.weight", projections, 2048, 256);
            }
            return b;
        };
        const qp::PleProjectionRequest turbo{true, false}, fast{false, false}, preset{true, true};

        // Existing files: no key, nothing read, every profile admitted (Q8_0 table or Q8_0 projections alike).
        for (const auto projections : {bf16, q8_0}) {
            const auto plain = ple_file(projections, q8_0);
            const auto label = qp::read_ple_projection_label(plain.info);
            check(!label.labelled && label.refusal.empty() && qp::ple_projection_refusal(label, fast).empty(),
                  "an unlabelled file keeps its admission on every profile");
        }
        // The candidate: both projections Q8_0 in every block.
        auto candidate = ple_file(q8_0, iq4_nl);
        candidate.info.metadata.push_back(label_entry(std::string(qp::qwen4_ple_proj_q8_label)));
        const auto admitted = qp::read_ple_projection_label(candidate.info);
        check(admitted.labelled && admitted.refusal.empty() && admitted.pairs == 2, "the Q8_0 projection label is read");
        check(qp::ple_projection_refusal(admitted, turbo).empty(), "TURBO with an explicit path admits the label");
        check(qp::ple_projection_refusal(admitted, fast).find("--profile turbo") != std::string::npos,
              "the label refuses a non-TURBO profile");
        check(qp::ple_projection_refusal(admitted, preset).find("explicit model path") != std::string::npos,
              "the label refuses a preset-substituted model path");
        check(qp::ple_projection_refusal(admitted, {false, true}).find("--profile turbo") != std::string::npos,
              "the profile rule is reported first");
        check(admitted.line() == "ple-projection-pack: turbo:qwen4-ple-proj-q8-v1 q8_0 pairs 2 (candidate)",
              "the receipt line names label, type and pair count");
        // The pack census stays the census of the tensor types: an admitted label changes neither admission.
        const auto unlabelled = ple_file(q8_0, iq4_nl);
        const auto family_labelled = qp::admit_file(candidate.info), family_plain = qp::admit_file(unlabelled.info);
        check(family_labelled.pack == family_plain.pack && family_labelled.reason == family_plain.reason &&
                  family_labelled.fingerprint == family_plain.fingerprint,
              "an admitted label leaves the shared family admission to the tensor types");
        const auto qwen4_labelled = qp::admit_qwen4_pack(candidate.info), qwen4_plain = qp::admit_qwen4_pack(unlabelled.info);
        check(qwen4_labelled.pack == qwen4_plain.pack && qwen4_labelled.reason == qwen4_plain.reason,
              "the Qwen4 pack census ignores the label");

        // A Q8_0 PLE table with BF16 projections is not the Q8_0 projection pack.
        auto table_only = ple_file(bf16, q8_0);
        table_only.info.metadata.push_back(label_entry(std::string(qp::qwen4_ple_proj_q8_label)));
        const auto confused = qp::read_ple_projection_label(table_only.info);
        check(confused.refusal.find("ple_key.weight in Q8_0") != std::string::npos &&
                  !qp::ple_projection_refusal(confused, turbo).empty(),
              "a Q8_0 PLE table does not stand for Q8_0 projections");
        check(!qp::admit_file(table_only.info).pack, "the shared admission refuses a label its tensors do not hold");

        // Unknown and malformed labels are refused on every profile and by the shared admission.
        auto unknown = ple_file(q8_0, iq4_nl);
        unknown.info.metadata.push_back(label_entry("turbo:qwen4-ple-proj-q4-v9"));
        const auto unknown_label = qp::read_ple_projection_label(unknown.info);
        check(unknown_label.refusal.find("unknown Qwen4 PLE projection pack") != std::string::npos &&
                  qp::ple_projection_refusal(unknown_label, turbo) == unknown_label.refusal,
              "an unknown label is refused even under TURBO");
        const auto unknown_admission = qp::admit_file(unknown.info);
        check(!unknown_admission.pack && unknown_admission.reason == unknown_label.refusal,
              "the shared admission refuses an unknown label");
        auto numeric = ple_file(q8_0, iq4_nl);
        numeric.info.metadata.push_back(u(std::string(qp::qwen4_ple_projection_key), 1));
        check(qp::read_ple_projection_label(numeric.info).refusal.find("not a string") != std::string::npos,
              "a non-string label is refused");

        // Half-converted or mixed files.
        auto half = ple_file(q8_0, iq4_nl);
        half.info.metadata.push_back(label_entry(std::string(qp::qwen4_ple_proj_q8_label)));
        std::erase_if(half.info.tensors, [](const auto& t) { return t.name == "blk.4.ple_value.weight"; });
        check(qp::read_ple_projection_label(half.info).refusal.find("both PLE projections of blk.4") != std::string::npos,
              "a block missing one projection is refused");
        auto mixed = ple_file(q8_0, iq4_nl);
        mixed.info.metadata.push_back(label_entry(std::string(qp::qwen4_ple_proj_q8_label)));
        for (auto& t : mixed.info.tensors)
            if (t.name == "blk.0.ple_value.weight") t.ggml_type = bf16;
        check(!qp::read_ple_projection_label(mixed.info).refusal.empty(), "a mixed Q8_0/BF16 pair is refused");
        auto widths = ple_file(q8_0, iq4_nl);
        widths.info.metadata.push_back(label_entry(std::string(qp::qwen4_ple_proj_q8_label)));
        for (auto& t : widths.info.tensors)
            if (t.name == "blk.4.ple_value.weight") t.dimensions[0] = 1024;
        check(qp::read_ple_projection_label(widths.info).refusal.find("one input width") != std::string::npos,
              "projections of one block with different input widths are refused");
        auto ragged = ple_file(q8_0, iq4_nl);
        ragged.info.metadata.push_back(label_entry(std::string(qp::qwen4_ple_proj_q8_label)));
        for (auto& t : ragged.info.tensors)
            if (t.name.find(".ple_") != std::string::npos && t.name.ends_with("_key.weight")) t.dimensions = {2050, 1024};
        check(qp::read_ple_projection_label(ragged.info).refusal.find("multiple of 32") != std::string::npos,
              "an input width that is not whole Q8_0 blocks is refused");
        auto flat = ple_file(q8_0, iq4_nl);
        flat.info.metadata.push_back(label_entry(std::string(qp::qwen4_ple_proj_q8_label)));
        for (auto& t : flat.info.tensors)
            if (t.name == "blk.0.ple_key.weight") t.dimensions = {2048};
        check(!qp::read_ple_projection_label(flat.info).refusal.empty(), "a projection that is not 2-D is refused");
        auto none = qwen4_geometry();
        none.info.metadata.push_back(label_entry(std::string(qp::qwen4_ple_proj_q8_label)));
        check(qp::read_ple_projection_label(none.info).refusal.find("requires the PLE key/value projections") !=
                  std::string::npos,
              "a label without projections is refused");
    }
    {
        namespace packs = strix::qwen_packs;
        using packs::t::bf16;
        using packs::t::q4_k;
        using packs::t::q5_1;
        using packs::t::q6_k;
        auto b = qwen4_geometry();
        b.info.tensors.clear();
        b.info.metadata.push_back(u("qwen4exp.embedding_length", 2048));
        b.info.metadata.push_back(u("qwen4exp.block_count", 40));
        b.info.metadata.push_back(u("qwen4exp.nextn_predict_layers", 0));
        b.add("blk.0.ffn_gate_exps.weight", q4_k, 2048, 512);
        b.add("blk.0.ffn_up_exps.weight", q4_k, 2048, 512);
        b.add("blk.0.ffn_down_exps.weight", q4_k, 512, 2048);
        b.add("blk.0.hc_attn_inject.weight", q6_k, 8192, 4);
        b.add("blk.0.hc_ffn_up.weight", q6_k, 256, 8192);
        b.add("blk.0.hc_ffn_norm.weight", f32, 8192, 1);
        b.add("blk.0.ssm_alpha.weight", q8_0, 2048, 32);
        b.add("blk.0.ssm_a", f32, 32, 1);
        b.add("blk.1.ple_value.weight", bf16, 2048, 2048);
        b.add("blk.3.attn_output.weight", q6_k, 4096, 2048);
        b.add("blk.3.indexer.q_proj.weight", bf16, 2048, 512);
        b.add("blk.3.indexer.q_norm.weight", f32, 128, 1);
        b.add("output_hc_down.weight", q6_k, 8192, 256);
        b.add("output_hc_up.weight", q6_k, 256, 8192);
        b.add("per_layer_token_embd.weight", q5_1, 128, 8);
        b.add("token_embd.weight", q8_0, 2048, 8);
        b.add("output.weight", q8_0, 2048, 8);
        check(!packs::admit_qwen4_pack(b.info).pack, "an untagged pattern cannot claim the mixpack");
        MetadataEntry marker;
        marker.key = packs::qwen4_mixpack_key;
        marker.type = strix::gguf::ValueType::string;
        marker.string_value = packs::qwen4_mixpack_id;
        b.info.metadata.push_back(marker);
        const auto candidate = packs::admit_qwen4_pack(b.info);
        check(candidate.pack == &packs::qwen4_mixpack && packs::turbo_class(*candidate.pack),
              "tagged 4/6/8-bit target is explicitly TURBO-class");
        check(candidate.tensors_by_type.at(q4_k) == 3 && candidate.tensors_by_type.at(q6_k) == 5,
              "mixed inventory counts separate the 4- and 6-bit classes");
        check(!packs::admit_file(b.info).pack, "CUDA must not silently transcode the HIP candidate");
        const auto wrong_type = [&](std::string_view name, std::uint32_t type) {
            auto bad = b.info;
            for (auto& tensor : bad.tensors)
                if (tensor.name == name) tensor.ggml_type = type;
            return packs::admit_qwen4_pack(bad);
        };
        check(!wrong_type("blk.0.ffn_up_exps.weight", q5_k).pack, "mismatched expert pair refused");
        check(!wrong_type("blk.3.attn_output.weight", q8_0).pack, "Q8 attention inside a tagged pack refused");
        check(!wrong_type("output_hc_down.weight", q8_0).pack, "Q8 output mixer inside a tagged pack refused");
        check(!wrong_type("output.weight", q6_k).pack, "Q6 LM head inside a tagged pack refused");
        auto wrong_model = b.info;
        wrong_model.metadata[5].unsigned_value = 4096;
        check(!packs::admit_qwen4_pack(wrong_model).pack, "wrong target shape refused");
        auto missing_output_mix = b.info;
        std::erase_if(missing_output_mix.tensors, [](const auto& t) { return t.name == "output_hc_up.weight"; });
        check(!packs::admit_qwen4_pack(missing_output_mix).pack, "missing Q6 mixer refused");
        b.info.metadata.back().string_value = "other";
        check(!packs::admit_qwen4_pack(b.info).pack, "unknown marker cannot fall through to a legacy pack");
    }
    if (failures != 0) {
        std::fprintf(stderr, "gguf fused rows tests: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("gguf fused rows tests: PASS\n");
    return EXIT_SUCCESS;
}
