#pragma once

#include "host_backend.hpp"
#include "api.hpp"
#include "strix/device/gate.hpp"
#include "strix/profiles/gemma4.hpp"
#include "strix/profile/promotion_scope.hpp"
#include "gemma4/eagle/session.hpp"
#include "gemma4/prefill/low_bit.hpp"
#include "gemma4/eagle/mtp/session.hpp"
#include "strix/weight/rot_lut_family.hpp"
#include <memory>

namespace strix::gemma4::engine {

struct Options {
    std::filesystem::path model, rope, tokenizer, draft, draft_rope, draft_eagle, draft_mtp, chat, ids;
    std::filesystem::path default_block_draft, default_block_rope;
    std::filesystem::path exl3_arm; // explicit changed-weight identity; model supplies BF16 exemptions
    std::vector<std::filesystem::path> fixtures;
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
    static constexpr const char* default_backend = "device"; // GPU builds run on the GPU unless --backend host
#else
    static constexpr const char* default_backend = "host";
#endif
    std::string prompt, output = "json", backend = default_backend, bind = "127.0.0.1";
    device::CommandLine device_selection;
    std::uint32_t threads = 16, streams = 1;
    std::string deploy;
    bool deploy_check = false;
    std::uint32_t deployment_context = 0; // zero preserves the native model limit
    std::uint32_t deploy_node = 0;
    std::uint16_t port = 8080;
    Request request;
    session::kv_precision::Resolution kv;
    profile::Resolution profile; // --profile exact|fast|turbo|quality, resolved and exported by parse_options
    profile::Inputs profile_inputs; // the explicit settings that resolution used (no decode regime): per-request re-resolution
    // Server only (prepare_serve): the decode attention (g4-dattn-f2) is resolved per request with the CLI's regime
    // and band rows (TURBO, device, lever not set explicitly); empty otherwise.
    DecodeAttentionBands decode_bands;
    bool inspect = false, help = false;
};
void bind_main_device(int& argc, char** argv);
Options parse_options(int argc, char** argv, bool cohort = false);
// The decode regime of one decode run on this device (prompt length and the ladder execution word): the single place
// the one-prompt CLI and the server spell it. No regime off gfx1151 or without a device backend.
// promotion_execution: the promotion key of the same run (empty unless the run spells it: promotion_key_wanted()).
struct DecodeRegime { std::uint64_t prompt_tokens = 0; std::string execution; std::string promotion_execution; };
using DecodeRegimeProvider =
    std::function<std::optional<DecodeRegime>(std::uint64_t tokens, std::uint64_t max_tokens, std::uint32_t lanes)>;
std::optional<DecodeRegime> device_decode_regime(std::uint64_t tokens, std::uint64_t max_tokens, std::uint32_t lanes);
// The same regime over a known device product and promotion scope (an unknown scope: no promotion execution). The
// ordinary execution word is unchanged by the scope.
DecodeRegime decode_regime_of(std::string_view product, std::uint64_t tokens, std::uint64_t max_tokens, std::uint32_t lanes,
                              const strix::profile::PromotionScope& scope);
// The promotion scope of this process's run (read once per run, only when promotion_key_wanted()): the model pack,
// route "cli" / "serve", one rank.
strix::profile::PromotionScope run_promotion_scope(const Options& o, std::string_view route);
// Server: the per-request decode attention resolver (empty unless TURBO on the device backend with the lever not set
// explicitly). `regime_of` is the device regime; host tests inject their own.
DecodeAttentionBands server_decode_bands(const Options& o, DecodeRegimeProvider regime_of = {});
// The MTP assistant's matrices: Q8_0 unless STRIX_G4_MTP_Q8 is 0 or off (the checkpoint's BF16 matrices).
[[nodiscard]] bool mtp_q8_from_environment();
std::string read_text(const std::filesystem::path& path);
class Runtime {
public:
    explicit Runtime(const Options& options);
    ModelManifest manifest;
    OwnedRopeTables rope;
    std::unique_ptr<dflash::DraftFile> draft;
    dflash::RopeFile draft_rope;
    std::unique_ptr<eagle::Weights> eagle_draft; // --draft-eagle, or --draft with STRIX_G4_DRAFT_KIND=eagle
    std::unique_ptr<eagle::mtp::Weights> mtp_draft; // --draft-mtp DIR (HF assistant layout), or --draft DIR with KIND=mtp
    std::shared_ptr<const gemma4::serve::Tokenizer> tokenizer;
    std::unique_ptr<Backend> backend;
    DraftFactory drafts;
};
// Shared by both executable shells. Validation and deployment inspection run
// before Runtime construction; model inspection retains its existing loader
// boundary, including deferred device/drafter preparation.
struct ServePreparation {
    Options options;
    strix::serve::DeploymentCallbacks deployment;
    std::optional<int> exit_code;
    // HTTP slot override from --streams or a deployment plan (0: STRIX_G4_SERVE_SLOTS applies).
    std::uint32_t deployment_slots = 0;
    std::string output;
    // Start lines of levers the server declines to apply (also printed to stderr by prepare_serve).
    std::vector<std::string> notices;
    bool bind_given = false, port_given = false;
};
ServePreparation prepare_serve(int argc, char** argv, bool cohort = false);
// Library-only activation. Runtime/service/legacy callers deliberately use OFF.
// This permits execution for operator qualification, not a native fidelity claim.
enum class NativeInputContinuation { off, exact_g4_v1 };
// Optional device library implements this factory and engine::Backend/StreamState.
// Model/tables outlive it; begin() returns its own KvTxn recognized by forward_rows.
#ifdef STRIX_GEMMA4_DEVICE_BACKEND
// `bands` (server, TURBO): per-request decode attention; the shadow mirror and scratch are then allocated for the
// largest context and every stream binds its own form (empty: the process form, STRIX_G4_DECODE_ATTN).
std::unique_ptr<Backend> make_device_backend(const ModelManifest& model, RopeTables tables, bool inspect = false,
    NativeInputContinuation continuation = NativeInputContinuation::off, DecodeAttentionBands bands = {},
    prefill::LowBit low_bit = prefill::LowBit::off, bool packed_ple = false,
    std::shared_ptr<const weight::rot_lut::family::Binding> rot_lut = {});
DraftFactory device_drafts(const dflash::Weights& weights, dflash::RopeView rope, LinearView embedding,
    Backend* backend = nullptr, bool prepare = true, LinearView head = {});
#endif

} // namespace strix::gemma4::engine
