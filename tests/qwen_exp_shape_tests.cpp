// qwen_exp::Shape (include/strix/cuda/qwen_exp_shape.hpp): the CUDA Qwen exp engine's geometry per described model.
// Flash Next must keep every value the engine had as a literal before the shape was read from the spec (its kernels are
// then the same expressions); Qwen4-35B-A3B must match its spec header; shape_for() picks a build by GGUF keys.
#include <cstdio>
#include <cstdlib>

#include "strix/cuda/qwen_model_geometry.hpp"

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

namespace qx = strix::cuda::qwen_exp;

// Flash Next: the literals of the engine before this change (qwen_hc.hpp, qwen_gdn.hpp, qwen_qsa.hpp, qwen_moe.hpp,
// qwen_plemtp.hpp/.cu, qwen_mtp_draft.hpp, qwen_prefill_driver.cu:108-113).
static_assert(qx::kFlashNext.hidden == 2560 && qx::kFlashNext.expanded() == 10240 && qx::kFlashNext.hc_rank == 320);
static_assert(qx::kFlashNext.hc_streams == 4 && qx::kFlashNext.layers == 48 && qx::kFlashNext.full_interval == 4);
static_assert(qx::kFlashNext.gdn_layers() == 36 && qx::kFlashNext.qsa_layers() == 12);
static_assert(qx::kFlashNext.gdn_key_heads == 16 && qx::kFlashNext.gdn_value_heads == 48 && qx::kFlashNext.gdn_head_dim == 128);
static_assert(qx::kFlashNext.gdn_key_width() == 2048 && qx::kFlashNext.gdn_value_width() == 6144);
static_assert(qx::kFlashNext.gdn_conv_channels() == 10240 && qx::kFlashNext.conv_kernel == 4);
static_assert(qx::kFlashNext.qsa_heads == 24 && qx::kFlashNext.qsa_kv_heads == 2 && qx::kFlashNext.qsa_head_dim == 256);
static_assert(qx::kFlashNext.qsa_group() == 12);
static_assert(qx::kFlashNext.index_heads == 4 && qx::kFlashNext.index_head_dim == 128 && qx::kFlashNext.index_top_k() == 512);
static_assert(qx::kFlashNext.index_budget == 2048 && qx::kFlashNext.compress_ratio == 4);
static_assert(qx::kFlashNext.experts == 512 && qx::kFlashNext.top_k == 10 && qx::kFlashNext.ffn == 640);
static_assert(qx::kFlashNext.shared_ffn == 640 && qx::kFlashNext.vocab == 248320);
static_assert(qx::kFlashNext.ple_heads == 16 && qx::kFlashNext.ple_head_dim() == 160);
static_assert(qx::kFlashNext.ple_history_hash_base == 20000000 && qx::kFlashNext.ple_history_hash_seed == 1234);
static_assert(qx::kFlashNext.architecture == "qwen4exp" && qx::kFlashNext.shape_suffix.empty());

// Qwen4-35B-A3B (models/qwen4-35b-a3b.toml, q4_map SPEC Â§0).
static_assert(qx::kQwen4_35b.hidden == 2048 && qx::kQwen4_35b.expanded() == 8192 && qx::kQwen4_35b.hc_rank == 256);
static_assert(qx::kQwen4_35b.layers == 40 && qx::kQwen4_35b.gdn_layers() == 30 && qx::kQwen4_35b.qsa_layers() == 10);
static_assert(qx::kQwen4_35b.gdn_value_heads == 32 && qx::kQwen4_35b.gdn_ratio() == 2);
static_assert(qx::kQwen4_35b.gdn_value_width() == 4096 && qx::kQwen4_35b.gdn_conv_channels() == 8192);
static_assert(qx::kQwen4_35b.qsa_heads == 16 && qx::kQwen4_35b.qsa_group() == 8 && qx::kQwen4_35b.index_top_k() == 512);
static_assert(qx::kQwen4_35b.experts == 256 && qx::kQwen4_35b.top_k == 8 && qx::kQwen4_35b.ffn == 512);
static_assert(qx::kQwen4_35b.shared_ffn == 512 && qx::kQwen4_35b.ple_head_dim() == 128);
static_assert(qx::kQwen4_35b.ple_history_hash_base == 10000000 && qx::kQwen4_35b.ple_history_hash_divisor == 512);
static_assert(qx::kQwen4_35b.architecture == "qwen4exp" && !qx::kQwen4_35b.shape_suffix.empty());

// The engine's divisibility assumptions, for every shape (tiles of 256 features, HC tiles of 16 x 128, Q8 blocks).
template <const qx::Shape& S> constexpr bool divisible() {
    return S.hidden % 256 == 0 && S.expanded() % (16 * 128) == 0 && S.hc_rank % 64 == 0 && S.ffn % 32 == 0 &&
           S.shared_ffn % 32 == 0 && S.experts % 64 == 0 && S.top_k % 2 == 0 && S.top_k <= 16 &&
           S.gdn_value_heads % S.gdn_key_heads == 0 && S.qsa_group() <= 16 && S.ple_head_dim() % 32 == 0 &&
           S.layers % S.full_interval == 0;
}
static_assert(divisible<qx::kFlashNext>() && divisible<qx::kQwen4_35b>());

void check_model_geometry(const qx::ModelGeometry& shape) {
    namespace gguf = strix::gguf;
    gguf::FileInfo file;
    gguf::MetadataEntry arch;
    arch.key = "general.architecture";
    arch.type = gguf::ValueType::string;
    arch.string_value = shape.architecture;
    file.metadata.push_back(std::move(arch));
    const std::string prefix = std::string(shape.architecture) + ".";
    const auto number = [&](const char* name, unsigned value) {
        gguf::MetadataEntry entry;
        entry.key = prefix + name;
        entry.type = gguf::ValueType::uint32;
        entry.unsigned_value = value;
        file.metadata.push_back(std::move(entry));
    };
    number("embedding_length", shape.hidden);
    number("block_count", shape.layers + 1U);
    number("nextn_predict_layers", 1U);
    number("expert_used_count", shape.top_k);
    check(qx::model_geometry(file).name == shape.name, "GGUF model geometry");
    check(shape.is_qsa(3) && shape.gdn_ordinal(4) == 3 && shape.qsa_ordinal(7) == 1, "layer geometry");
    qx::validate_model_geometry({}, shape); // Continuation shard with no metadata.
    file.metadata.back().unsigned_value = shape.top_k + 1U;
    bool refused = false;
    try { (void)qx::model_geometry(file); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused, "conflicting expert geometry refused");
}

int main() {
    check_model_geometry(qx::kFlashNext);
    check_model_geometry(qx::kQwen4_35b);
    check(qx::shape_for("qwen4exp", 2560, 48) == &qx::kShapes[0], "Flash Next main GGUF (48 blocks)");
    check(qx::shape_for("qwen4exp", 2560, 49) == &qx::kShapes[0], "Flash Next with its MTP block");
    check(qx::shape_for("qwen4exp", 2048, 40) == &qx::kShapes[1], "Qwen4-35B main GGUF");
    check(qx::shape_for("qwen4exp", 2048, 41) == &qx::kShapes[1], "Qwen4-35B with its MTP block");
    check(qx::shape_for("qwen4exp", 2048, 48) == nullptr, "width of one shape, depth of another");
    check(qx::shape_for("qwen35", 2560, 48) == nullptr, "another architecture");
    check(qx::shape_for("qwen4exp", 4096, 40) == nullptr, "undescribed width");
#if STRIX_QWEN_EXP_SHAPE == 0
    check(&qx::kShape == &qx::kFlashNext, "default build is Flash Next");
    namespace declared = strix::model_data::qwen3_8_flash_next;
#else
    check(&qx::kShape == &qx::kQwen4_35b, "alternate build is Qwen4");
    namespace declared = strix::model_data::qwen4_35b_a3b;
#endif
    static_assert(qx::kShape.name == declared::name);
    static_assert(&qx::kDrafterArms == &declared::drafter::arms);
    if (failures != 0) return EXIT_FAILURE;
    std::puts("qwen_exp_shape_tests: OK");
    return EXIT_SUCCESS;
}
