#pragma once

#include "strix/engine_profile.hpp"
#include "strix/kv_storage.hpp"

namespace strix::attn {

struct HipDecodeWmma {
    static constexpr unsigned query_pack = 32U;
    static constexpr auto identity = "attn.hip.decode-wmma-bq32@1";

    bool enabled = false;

    [[nodiscard]] static constexpr HipDecodeWmma resolve(profile::Name tier, std::string_view arch, bool trial) {
        return {(tier == profile::Name::fast || tier == profile::Name::turbo) && arch == "gfx1151" && trial};
    }

    [[nodiscard]] constexpr bool admits(kv::Form form) const {
        return enabled && (form == kv::Form::bf16 || form == kv::Form::int8_token);
    }

    [[nodiscard]] constexpr HipDecodeWmma for_decode(bool decoding) const {
        return {enabled && decoding};
    }
};

inline constexpr profile::Lever kHipDecodeWmmaLever{
    .name = HipDecodeWmma::identity, .env = "STRIX_HIP_DECODE_WMMA", .option = "",
    .value = {}, .builtin = "0", .kind = profile::Kind::bit_changing,
    .runnable = {false, true, false, true}, .target = "1", .off = "0",
    .source = "HIP gfx1151 prepared decode and verify, BF16 or token-scaled INT8 KV. Explicit FAST/TURBO trial pending Gate v2 and timing.",
    .omit_builtin_fingerprint = true,
    .identity = {{{"0", "v1"}, {"1", HipDecodeWmma::identity}}}, .env_flag_match = EnvFlagMatch::exact,
    .omit_builtin_ladder = true,
};

} // namespace strix::attn
