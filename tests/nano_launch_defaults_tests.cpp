#include "strix/models/nemochonk/nano_launch_defaults.hpp"

#include "strix/env_flags.hpp"
#include "strix/spec/lookup/history_copy.hpp"

#include <cassert>

using namespace strix::nemochonk::nano_launch;

static_assert([] {
    for (unsigned t = 8; t <= 17; ++t) {
        const unsigned slots = t * 16U;
        if (hip_single_dedup256(t, 16, 256, true, t, slots, slots, 4 * slots) !=
            (t >= 9 && t <= 16)) return false;
    }
    return hip_single_dedup256(9, 10, 512, true, 9, 90, 90, 360) &&
           !hip_single_dedup256(9, 17, 512, true, 9, 640, 640, 6400) &&
           !hip_single_dedup256(16, 16, 256, false, 16, 256, 256, 1024) &&
           !hip_single_dedup256(16, 16, 256, true, 15, 256, 256, 1024) &&
           !hip_single_dedup256(16, 16, 256, true, 16, 255, 256, 1024) &&
           !hip_single_dedup256(16, 16, 256, true, 16, 256, 255, 1024) &&
           !hip_single_dedup256(16, 16, 256, true, 16, 256, 256, 1023);
}());

static_assert([] {
    for (unsigned t = 4; t <= 8; ++t) {
        const unsigned slots = t * 16U;
        if (hip_dense_bm8(t) != (t == 5 || t == 7 || t == 8)) return false;
        if (hip_single_dedup128(t, 10, 512, true, t, t * 10, 640, 6400) != (t >= 5)) return false;
        if (hip_single_dedup128(t, 16, 256, true, t, slots, slots, 2 * slots) != (t >= 5)) return false;
        if (t == 4) continue; // Existing one-word path.
        if (hip_single_dedup128(t, 16, 256, true, t - 1, slots, slots, 2 * slots) ||
            hip_single_dedup128(t, 16, 256, true, t, slots - 1, slots, 2 * slots) ||
            hip_single_dedup128(t, 16, 256, true, t, slots, slots - 1, 2 * slots) ||
            hip_single_dedup128(t, 16, 256, true, t, slots, slots, 2 * slots - 1)) return false;

        // Every row picks the same expert last. At T=8 this reaches bit 127.
        std::uint64_t mask[2]{};
        for (unsigned slot = 15; slot < slots; slot += 16)
            mask[slot / 64] |= std::uint64_t{1} << (slot % 64);
        unsigned hits = 0;
        for (auto word : mask)
            while (word && hits < dedup128_rows) {
                word &= word - 1;
                ++hits;
            }
        if (hits != t) return false;
    }
    return !hip_single_dedup128(9, 8, 256, true, 9, 128, 128, 256) &&
           !hip_single_dedup128(8, 17, 256, true, 8, 640, 640, 6400) &&
           !hip_single_dedup128(8, 16, 256, false, 8, 128, 128, 256) &&
           !hip_single_dedup128(5, 0, 256, true, 5, 128, 128, 256) &&
           !hip_single_dedup128(5, 16, 15, true, 5, 128, 128, 256);
}());

static_assert([] {
    constexpr std::size_t bytes = 16U * (128U + 2U * sizeof(float));
    for (unsigned c = 1; c <= 32U; ++c) {
        const bool verify = dense_t16_multislot(c, true);
        const bool decode = dense_t16_multislot(c, false);
        if (dense_t16_q8_1(2U * c, 128, 16, verify, bytes) != (c == 8U) ||
            dense_t16_q8_1(c, 128, 16, decode, bytes) != (c > 8U && c <= 16U)) return false;
    }
    for (unsigned t = 0; t <= 32U; ++t) {
        if (dense_t16_q8_1(t, 128, 16, true, bytes) != (t >= 9U && t <= 16U) ||
            dense_t16_q8_1(t, 128, 16, false, bytes) ||
            dense_t16_q8_1(t, 128, 16, true, bytes - 1)) return false;
    }
    return dense_t16_q8_1(16, 128, 16, true, bytes) &&
           !dense_t16_q8_1(16, 128, 16, true, bytes - 1) &&
           !dense_t16_q8_1(16, 128, 16, false, bytes) &&
           !dense_t16_q8_1(8, 128, 16, true, bytes) &&
           !dense_t16_q8_1(16, 64, 16, true, bytes) &&
           !dense_t16_q8_1(16, 0, 16, true, bytes) &&
           !dense_t16_q8_1(16, 128, 15, true, bytes);
}());

static_assert([] {
    for (unsigned rows : {1U, 4U, 8U, 16U}) {
        if (shared_ffn_overlap(rows, true, false, 1, 0, true, false) != (rows == 4U) ||
            !shared_ffn_overlap(rows, true, false, 1, 0, true, true) ||
            shared_ffn_overlap(rows, true, false, 1, 0, false, true) ||
            shared_ffn_overlap(rows, false, false, 1, 0, true, true) ||
            shared_ffn_overlap(rows, true, true, 1, 0, true, true) ||
            shared_ffn_overlap(rows, true, false, 2, 0, true, true) ||
            shared_ffn_overlap(rows, true, false, 1, 16, true, true)) return false;
    }
    for (unsigned rows : {0U, 2U, 3U, 6U, 12U, 32U})
        if (shared_ffn_overlap(rows, true, false, 1, 0, true, true)) return false;
    return true;
}());

template<class F>
void rejects(F fn, std::string_view expected = {}) {
    try {
        fn();
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find(expected) == std::string_view::npos)
            throw std::logic_error("missing override name");
        return;
    }
    throw std::logic_error("expected invalid_argument");
}

void set_switch(const char* name, const char* value) {
#ifdef _WIN32
    if (_putenv_s(name, value)) throw std::runtime_error(name);
#else
    if (*value ? setenv(name, value, 1) : unsetenv(name)) throw std::runtime_error(name);
#endif
}

void test_b17_tile_selection() {
    using Tile = strix::moe::B17Tile;
    for (const char* bm32 : {"", "0", "1"}) {
        for (const char* bk64 : {"", "0", "1"}) {
            set_switch("STRIX_NANO_MOE_BM32", bm32);
            set_switch("STRIX_NANO_MOE_BK64", bk64);
            const auto options = read_b17_tile_options();
            const auto fallback = *bm32 == '1' ? Tile::bm32 : Tile::baseline;
            const auto aligned = *bm32 == '1' ? Tile::bm32 : *bk64 == '1' ? Tile::bk64 : Tile::baseline;
            if (options.select(true, 128, 128) != Tile::var16 ||
                options.select(false, 128, 192) != aligned ||
                options.select(false, 96, 128) != fallback ||
                options.select(false, 128, 96) != fallback)
                throw std::runtime_error("B17 tile selection");
        }
    }
    set_switch("STRIX_NANO_MOE_BM32", "");
    set_switch("STRIX_NANO_MOE_BK64", "");
}

int main() {
    test_b17_tile_selection();
    const char* args[] = {"run", "--concurrency", "8", "--temp", "0", "--tokens"};
    int index = 3;
    check_greedy_option(args[index], 6, args, index);
    if (index != 4) return 1;
    check_greedy_option("--temperature=0.0", 6, args, index);
    if (index != 4) return 1;
    args[4] = "0.6";
    for (const char* option : {"--temp", "--temp=0.6", "--temperature", "--temp=nan",
                               "--temp=0junk", "--temp=-1", "--top-p", "--top-k=5", "--seed", "--min-p"}) {
        index = 3;
        try {
            check_greedy_option(option, 6, args, index);
            return 1;
        } catch (const std::invalid_argument& e) {
            if (std::string_view(e.what()).find("greedy-only") == std::string_view::npos) return 1;
        }
    }
    constexpr const char* quantized[] = {
        "STRIX_NANO_MOE_Q8_1", "STRIX_NANO_MOE_DEDUP256_T16",
        "STRIX_NANO_T8_Q8_1", "STRIX_NANO_T16_Q8_1",
        "STRIX_NANO_MULTI_Q8_1", "STRIX_NANO_Q8_FAST", "STRIX_NANO_T16_FP8",
        "STRIX_NANO_DENSE_IU4A4", "STRIX_NANO_FP8_FAST_ACCUM"};
    rejects([] { validate_mtp_path("turbo", 1, 1, false); }, "sidecar");
    rejects([] { validate_mtp_path("exact", 5, 0, true); }, "--mtp");
    validate_mtp_path("exact", 4, 1, true);
    validate_mtp_path("exact", 8, 0, false);
    for (auto name : quantized) set_switch(name, "");
    validate_exact("exact");
    for (auto name : quantized) {
        for (auto value : {"0", "false", "off"}) {
            set_switch(name, value);
            validate_exact("exact");
        }
        for (auto value : {"1", "true", "on", "1junk"}) {
            set_switch(name, value);
            rejects([] { validate_exact("exact"); }, name);
            validate_exact("fast");
            validate_exact("turbo");
        }
        set_switch(name, "");
    }
    for (auto fmt : {"iu4", "q8_0"}) {
        rejects([=] { validate_exact("exact", fmt, "bf16"); });
        rejects([=] { validate_exact("exact", "bf16", fmt); });
        validate_exact("fast", fmt, fmt);
        validate_exact("turbo", fmt, fmt);
    }

    static_assert(std::string_view(default_profile) == "turbo");
    constexpr const char* flags[] = {"", "0", "1", "off", "on", "false", "true"};
    for (auto dense : flags) {
        set_switch("STRIX_NANO_T16_Q8_1", dense);
        for (auto multi : flags) {
            set_switch("STRIX_NANO_MULTI_Q8_1", multi);
            for (std::string_view profile : {"exact", "fast", "turbo"}) {
                for (bool wave32 : {false, true}) {
                    for (bool gfx : {false, true}) {
                        const auto policy = hip_q8_policy(profile, wave32, gfx);
                        const bool eligible = profile == "turbo" && wave32;
                        const bool automatic = eligible && gfx;
                        if (policy.dense_t16 != (eligible && strict_flag("dense", dense, automatic)) ||
                            policy.multi != strict_flag("multi", multi, automatic))
                            throw std::runtime_error("HIP Q8_1 defaults or independent overrides");
                    }
                }
            }
        }
    }
    set_switch("STRIX_NANO_MULTI_Q8_1", "");
    for (const char* value : {"", "0", "1"}) {
        for (auto name : {"STRIX_NANO_GDP_FUSE_VERIFY", "STRIX_NANO_EP2_GRAPH_T8", "STRIX_NANO_COPY_NGRAM",
                          "STRIX_NANO_HTTP_K1", "STRIX_NANO_IU4_DENSE_RETILE", "STRIX_NANO_IU4_GDP6_RETILE",
                          "STRIX_NANO_SHARED_FFN_OVERLAP_ALL", "STRIX_NANO_T16_Q8_1"}) {
            set_switch(name, value);
        }
        const bool forced = *value == '1';
        if (strix::envcfg::nano_t16_q8_1() != forced) throw std::runtime_error("T16 Q8_1");
        const bool automatic = !*value;
        const auto extra = width_policy("STRIX_NANO_SHARED_FFN_OVERLAP_ALL");
        for (bool gfx : {false, true}) {
            for (unsigned rows : {0U, 1U, 2U, 4U, 8U, 16U, 32U}) {
                const bool expected = rows == 4U || (automatic && gfx && (rows == 8U || rows == 16U)) ||
                                      (forced && (rows == 1U || rows == 8U || rows == 16U));
                if (shared_ffn_overlap(rows, true, false, 1, 0, true, extra.extra_overlap(rows, gfx)) != expected)
                    throw std::runtime_error("shared FFN width");
                for (auto key : {"STRIX_NANO_IU4_DENSE_RETILE", "STRIX_NANO_IU4_GDP6_RETILE"}) {
                    const bool retile = gfx && ((rows == 4U && (automatic || forced)) || (rows == 1U && forced));
                    if (width_policy(key).retile(rows, gfx) != retile) throw std::runtime_error(key);
                }
            }
        }
        assert(strix::envcfg::nano_http_k1() == (*value == '1'));
        assert(strix::envcfg::nano_http_k1(true) == (*value != '0'));
        const bool enabled = *value != '0';
        assert(strix::envcfg::nano_gdp_fuse_verify() == enabled);
        assert(strix::envcfg::nano_ep2_graph_t8() == enabled);
        assert(strix::envcfg::nano_copy_ngram() == enabled);
        for (unsigned k = 2; k <= 5; ++k)
            assert(strix::envcfg::nano_copy_ngram(k) == enabled);
    }
    static_assert(http_k1_default(true, "turbo", 2, false, false));
    static_assert(http_k1_default(true, "turbo", 4, false, false));
    static_assert(!http_k1_default(true, "turbo", 5, false, false));
    static_assert(!http_k1_default(true, "turbo", 8, false, false));
    static_assert(!http_k1_default(true, "turbo", 1, false, false));
    static_assert(!http_k1_default(true, "turbo", 2, true, false));
    static_assert(!http_k1_default(true, "turbo", 2, false, true));
    static_assert(!http_k1_default(false, "turbo", 2, false, false));
    static_assert(!http_k1_default(true, "exact", 2, false, false));
    static_assert(!http_k1_default(true, "fast", 2, false, false));
    static_assert(http_mtp_eligible("exact", 1, false, false));
    static_assert(!http_mtp_eligible("fast", 2, false, false));
    static_assert(!http_mtp_eligible("fast", 2, true, true));
    static_assert(http_mtp_eligible("exact", 4, false, true));
    static_assert(!http_mtp_eligible("exact", 5, false, true));
    static_assert(http_mtp_eligible("fast", 8, false, true));
    static_assert(!http_mtp_eligible("turbo", 9, false, true));
    strix::lookup::HistoryCopyRing history;
    const unsigned ids[] = {1,2,3,4,5,6,7,8,42,1,2,3,4,5,6,7};
    history.append(ids);
    const auto hit = strix::lookup::propose_history_copy(history, 8, 1);
    assert(hit.count == 1 && hit.tokens[0] == 42);
    assert(!strix::lookup::propose_history_copy(history, 9, 1).count);

    constexpr auto hip = Backend::hip;
    constexpr auto cuda = Backend::cuda;
    constexpr auto gib = 1ULL << 30;
    static_assert(prefill_chunk(hip, 1, 8192, 16*gib, false, 0, true) == 8192);
    static_assert(prefill_chunk(hip, 1, 16384, 16*gib, false, 0, true) == 8192);
    static_assert(prefill_chunk(hip, 1, 8191, 16*gib, false, 0, true) == 4096);
    static_assert(prefill_chunk(hip, 1, 8192, 16*gib-1, false, 0, true) == 4096);
    static_assert(prefill_chunk(hip, 1, 8192, 16*gib, false, 0, false) == 4096);
    static_assert(prefill_chunk(hip, 2, 8192, 16*gib, false, 0, true) == 2048);
    static_assert(prefill_chunk(hip, 1, 8192, 16*gib, true, 1024, true) == 1024);
    static_assert(prefill_chunk(hip, 1, 8192, 5*gib-1, false, 0) == 2048);
    static_assert(prefill_chunk(hip, 1, 8192, 5*gib, false, 0) == 4096);
    static_assert(prefill_chunk(hip, 2, 8192, 16*gib, false, 0) == 2048);
    static_assert(prefill_chunk(cuda, 1, 8192, 12*gib-1, false, 0) == 2048);
    static_assert(prefill_chunk(cuda, 1, 8192, 12*gib, false, 0) == 8192);
    static_assert(prefill_chunk(cuda, 1, 3000, 12*gib, false, 0) == 3000);
    static_assert(prefill_chunk(hip, 1, 0, 0, false, 0) == 1);
    static_assert(prefill_chunk(hip, 1, 128, 0, true, 512) == 512);
    static_assert(prefill_chunk(hip, 1, 128, 5*gib, true, 0) == 1);

    for (auto tier : {"exact", "fast", "turbo"}) {
        const auto defaults = mtp_defaults(tier, 1, false, false, 0);
        assert(defaults.discover && defaults.depth_if_loaded == 1);
        assert(http_mtp_eligible(tier, 1, false, false) == defaults.discover);
        for (unsigned slots : {2U, 4U, 8U, 16U, 64U}) {
            const auto batch = mtp_defaults(tier, slots, false, false, 0);
            assert(!batch.discover);
            assert(!http_mtp_eligible(tier, slots, false, false));
            const bool admitted = std::string_view(tier) != "exact" || slots <= 4U;
            if (admitted) assert(batch.depth_if_loaded == 1); // explicit --mtp path
            assert(mtp_defaults(tier, slots, false, true, 1).discover == admitted);
            assert(http_mtp_eligible(tier, slots, false, true) == (admitted && slots <= 8U));
            assert(!mtp_defaults(tier, slots, false, true, 0).discover);
            const auto disabled = mtp_defaults(tier, slots, true, true, 1);
            assert(!disabled.discover && disabled.depth_if_loaded == 0);
        }
        assert(mtp_defaults(tier, 1, true, true, 3).depth_if_loaded == 0);
        assert(!mtp_defaults(tier, 1, true, false, 0).discover);
        assert(!mtp_defaults(tier, 1, false, true, 0).discover);
        assert(mtp_defaults(tier, 1, false, true, 3).depth_if_loaded == 3);
    }
    static_assert(!mtp_defaults("exact", 8, false, false, 0).discover);
    static_assert(!mtp_defaults("fast", 8, false, false, 0).discover);
    static_assert(mtp_defaults("turbo", 64, false, false, 0).depth_if_loaded == 1);
    validate_drafts("fast", 1, 5);
    validate_drafts("exact", 8, 0);
    validate_drafts("exact", 4, 1);
    rejects([] { validate_drafts("exact", 9, 0); });
    rejects([] { validate_drafts("exact", 5, 1); });
    rejects([] { validate_drafts("fast", 2, 2); });
    rejects([] { validate_drafts("turbo", 1, 6); });

    for (auto value : {"", "0", "1"}) {
        set_switch("STRIX_NANO_VERIFY_SPLIT_KV", value);
        assert(strix::envcfg::nano_verify_split_kv() == (*value == '1'));
    }
    set_switch("STRIX_NANO_VERIFY_SPLIT_KV", "");
    for (unsigned rows = 1; rows <= 64; ++rows) {
        assert(prefer_verify_split_kv(true, true, rows, 16) == (rows >= 9 && rows <= 16));
        assert(!prefer_verify_split_kv(false, true, rows, 64));
        assert(!prefer_verify_split_kv(true, false, rows, 64));
        assert(!prefer_verify_split_kv(true, true, rows, rows - 1));
    }
    assert(split_kv("fast", nullptr, false));
    assert(split_kv("turbo", "", true));
    constexpr auto automatic = AdaptiveSplits::automatic;
    static_assert(hip_adaptive_splits("turbo", 1, true, true, false, automatic));
    static_assert(!hip_adaptive_splits("turbo", 1, true, true, false, AdaptiveSplits::off));
    static_assert(!hip_adaptive_splits("fast", 1, true, true, false, automatic));
    static_assert(hip_adaptive_splits("fast", 1, true, true, false, AdaptiveSplits::on));
    static_assert(!hip_adaptive_splits("exact", 1, true, false, false, automatic));
    static_assert(!hip_adaptive_splits("turbo", 2, true, true, false, automatic));
    static_assert(!hip_adaptive_splits("turbo", 1, false, true, false, automatic));
    static_assert(!hip_adaptive_splits("turbo", 1, true, false, false, automatic));
    static_assert(!hip_adaptive_splits("turbo", 1, true, true, true, automatic));
    rejects([] { hip_adaptive_splits("turbo", 2, true, true, false, AdaptiveSplits::on); });
    rejects([] { hip_adaptive_splits("turbo", 1, true, true, true, AdaptiveSplits::on); });
    assert(!split_kv("exact", nullptr, false));
    for (auto flag : {"off", "0", "false"}) assert(!split_kv("fast", flag, false));
    for (auto flag : {"on", "1", "true"}) rejects([=] { split_kv("exact", flag, false); });
    rejects([] { split_kv("exact", "off", true); });
    assert(split_kv("fast", "yes", false));
    rejects([] { split_kv("fast", "invalid", false); });

    static_assert(full_width_solo_compute(false, true));
    static_assert(!full_width_solo_compute(true, true));
    static_assert(!full_width_solo_compute(false, false));
    static_assert(regw_store_admitted(true, true, true));
    static_assert(!regw_store_admitted(true, true, false));
    static_assert(!regw_store_admitted(true, false, true));
    static_assert(w2_pair_sparse_eligible(true, 1, true, false));
    static_assert(!w2_pair_sparse_eligible(false, 1, true, false));
    static_assert(!w2_pair_sparse_eligible(true, 2, true, false));
    static_assert(!w2_pair_sparse_eligible(true, 1, false, false));
    static_assert(!w2_pair_sparse_eligible(true, 1, true, true));
    for (unsigned c = 2; c <= 9; ++c) {
        assert(!rot_head_auto_enable(true, true, true, true, "turbo", c, true, false, 0, 7));
        assert(rot_head_auto_enable(true, true, true, true, "turbo", c, true, false, 0, 7, true) == (c <= 8));
        assert(!rot_head_auto_enable(true, true, true, true, "fast", c, true, false, 0, 7, true));
        assert(!rot_head_auto_enable(true, true, true, true, "turbo", c, true, false, 1, 7, true));
    }
    static_assert(rot_head_auto_enable(true, true, true, true, "turbo", 1, true, false, 1, 7));
    static_assert(!rot_head_auto_enable(true, true, true, false, "turbo", 1, true, false, 1, 7));
    static_assert(!rot_head_auto_enable(true, true, false, true, "turbo", 1, true, false, 1, 7));
    static_assert(!rot_head_auto_enable(true, true, true, true, "turbo", 1, true, false, 8, 7));

    {
        const std::uint32_t prompt[3] = {1U, 2U, 3U};
        RingIdentityInput base{};
        base.n_layers = 40; base.hidden = 3072; base.experts = 256;
        base.profile = "turbo"; base.dense_fmt = "bf16"; base.head_fmt = "bf16";
        base.iu4a4_group_mode = "g64"; base.window = 2048; base.seq = 1;
        const auto h0 = compute_ring_identity(base, prompt);
        assert(h0 != 0);
        auto b1 = base; b1.dsa_topk = true;
        auto b2 = base; b2.dsa_selected_64 = true;
        auto b3 = base; b3.moe_regw = true;
        auto b4 = base; b4.moe_regw_fast_up16 = true;
        assert(compute_ring_identity(b1, prompt) != h0);
        assert(compute_ring_identity(b2, prompt) != h0);
        assert(compute_ring_identity(b3, prompt) != h0);
        assert(compute_ring_identity(b4, prompt) != h0);
    }
}
