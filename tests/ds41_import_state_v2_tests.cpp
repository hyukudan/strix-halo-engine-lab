// Host-only tests for C++ POST /admin/import-state/v2 streaming receiver (strix::ds41::StateTransferV2Store + route).
#include "strix/deepseek41_attention_host.hpp"
#include "strix/deepseek41_attention_state.hpp"
#include "strix/ds41_attention.hpp"
#include "strix/ds41_state_transfer.hpp"
#include "strix/ds41_state_transfer_v2.hpp"
#include "strix/serve/http_client.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/rtx_prefill_client.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ds = strix::deepseek41;
namespace v2 = strix::ds41;
namespace sv = strix::serve;

namespace {

int g_checks = 0;

void require(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) throw std::runtime_error(std::string("FAIL: ") + msg);
}

template <class F>
void expect_throw(F&& fn, const char* msg) {
    ++g_checks;
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) throw std::runtime_error(std::string("FAIL (expected throw): ") + msg);
}

std::string sha_hex(std::span<const std::uint8_t> bytes) {
    return strix::model_content_identity_hex(strix::sha256_bytes(std::as_bytes(bytes)));
}

// Build a valid serialized DeepSeek V4.1 AttentionState whose kv.0 exceeds 4 MiB so multi-chunk streaming is exercised.
ds::AttentionState make_valid_state(std::uint32_t position = 32768U, std::uint32_t layers = 2U) {
    ds::AttentionState st;
    st.position = position;
    st.next_token = 42U;
    st.tokens.resize(position);
    for (std::uint32_t i = 0; i < position; ++i) st.tokens[i] = 100U + (i * 13U) % 50000U;
    st.layers.resize(layers);
    const std::size_t ring_bytes = std::size_t{ds::AttentionHost::ring_capacity} * v2::attn::kWindowEntryBytes;
    for (std::uint32_t l = 0; l < layers; ++l) {
        auto& L = st.layers[l];
        L.owns_kv = true;
        L.owns_index = true;
        L.carry_valid = true;
        L.topk_known = true;
        L.ratio = 2U;
        L.ring.resize(ring_bytes);
        for (std::size_t i = 0; i < ring_bytes; ++i) L.ring[i] = static_cast<std::uint8_t>((l * 17U + i * 31U) & 0xffU);
        const std::size_t kv_bytes = static_cast<std::size_t>(position / 2U) * 288U;  // 4.7 MiB at position=32768
        L.kv.resize(kv_bytes);
        for (std::size_t i = 0; i < kv_bytes; ++i) L.kv[i] = static_cast<std::uint8_t>((l * 7U + i * 19U + 3U) & 0xffU);
        const std::size_t idx_bytes = static_cast<std::size_t>(position / 2U) * 68U;  // 1.1 MiB
        L.idx_keys.resize(idx_bytes);
        for (std::size_t i = 0; i < idx_bytes; ++i) L.idx_keys[i] = static_cast<std::uint8_t>((l * 5U + i * 29U + 1U) & 0xffU);
        L.carry.assign(1024U, 0.25F + static_cast<float>(l));
        L.topk.resize(64U);
        for (std::uint32_t i = 0; i < 64U; ++i) L.topk[i] = i * 3U;
    }
    return st;
}

struct SplitState {
    std::vector<std::uint8_t> raw;
    std::string sha256;
    v2::StateTransferPlan plan;
    std::unordered_map<std::string, std::vector<std::uint8_t>> payloads;
    sv::Json begin_manifest;
    sv::Json finalize_manifest;
};

SplitState build_split(const ds::AttentionState& st, const std::string& identity, std::optional<std::uint32_t> reserve = std::nullopt) {
    SplitState out;
    out.raw = ds::serialize_attention_state(st);
    out.sha256 = sha_hex(out.raw);
    out.plan = v2::plan_state_transfer_v1(out.raw);

    for (const auto& sec : out.plan.sections) out.payloads[sec.name].resize(static_cast<std::size_t>(sec.bytes));
    for (const auto& sl : out.plan.slices) {
        std::memcpy(out.payloads[sl.section].data() + static_cast<std::size_t>(sl.section_offset),
                    out.raw.data() + static_cast<std::size_t>(sl.file_offset), static_cast<std::size_t>(sl.bytes));
    }

    out.begin_manifest = sv::Json::object();
    out.begin_manifest.set("position", sv::Json(static_cast<std::uint64_t>(out.plan.position)));
    out.begin_manifest.set("identity", sv::Json(identity));
    if (reserve) out.begin_manifest.set("reserve_tokens", sv::Json(static_cast<std::uint64_t>(*reserve)));
    sv::Json secs = sv::Json::array();
    for (const auto& sec : out.plan.sections) {
        sv::Json item = sv::Json::object();
        item.set("name", sv::Json(sec.name));
        // Mirror V2StateStream: declare generous upper-bound capacity for "final".
        const std::uint64_t cap = sec.name == "final" ? sec.bytes + (std::uint64_t{4} << 20U) : sec.bytes;
        item.set("bytes", sv::Json(cap));
        secs.push(std::move(item));
    }
    out.begin_manifest.set("sections", std::move(secs));

    out.finalize_manifest = sv::Json::object();
    out.finalize_manifest.set("sha256", sv::Json(out.sha256));
    sv::Json segs = sv::Json::array();
    for (const auto& sl : out.plan.slices) {
        sv::Json seg = sv::Json::object();
        seg.set("section", sv::Json(sl.section));
        seg.set("offset", sv::Json(sl.section_offset));
        seg.set("bytes", sv::Json(sl.bytes));
        segs.push(std::move(seg));
    }
    out.finalize_manifest.set("segments", std::move(segs));
    return out;
}

void upload_all(v2::StateTransferV2Store& store, const std::string& id, const SplitState& split, bool reverse_order = false) {
    (void)store.begin(id, split.begin_manifest);
    std::vector<std::string> names;
    for (const auto& sec : split.plan.sections) names.push_back(sec.name);
    if (reverse_order) std::reverse(names.begin(), names.end());
    for (const auto& name : names) {
        const auto& buf = split.payloads.at(name);
        std::vector<std::size_t> offsets;
        for (std::size_t at = 0; at < buf.size(); at += static_cast<std::size_t>(v2::StateTransferV2Store::kChunkMaxBytes))
            offsets.push_back(at);
        if (reverse_order) std::reverse(offsets.begin(), offsets.end());
        for (std::size_t at : offsets) {
            const std::size_t len = std::min<std::size_t>(static_cast<std::size_t>(v2::StateTransferV2Store::kChunkMaxBytes), buf.size() - at);
            const std::span<const std::uint8_t> piece(buf.data() + at, len);
            (void)store.chunk(id, name, at, piece, sha_hex(piece));
        }
    }
}

void test_store_lifecycle_and_errors(const ds::AttentionState& st, const SplitState& split) {
    const std::string key = "0123456789abcdef0123456789abcdef";
    auto now = std::chrono::steady_clock::now();

    std::vector<std::uint8_t> committed_bytes;
    v2::StateTransferV2Store::Config cfg;
    cfg.expected_identity = "fixture-id";
    cfg.max_context = 65536U;
    cfg.max_committed_receipts = 3U;
    cfg.now = [&] { return now; };
    cfg.on_commit = [&](const v2::StateTransferV2Store::CommitInput& in) {
        committed_bytes = *in.assembled;
        v2::StateTransferV2Store::CommitOutcome out;
        out.status = 200;
        out.body = sv::Json::object();
        out.body.set("committed", sv::Json(true));
        out.body.set("imported", sv::Json(true));
        out.body.set("id", sv::Json(in.id));
        out.body.set("sha256", sv::Json(in.sha256));
        out.body.set("position", sv::Json(static_cast<std::uint64_t>(in.position)));
        return out;
    };
    v2::StateTransferV2Store store(std::move(cfg));

    // Out-of-order upload + idempotent retries at every stage.
    upload_all(store, key, split, /*reverse_order=*/true);
    const auto begin_retry = store.begin(key, split.begin_manifest);
    require(begin_retry.find("retry")->as_bool(), "begin retry");

    const auto& kv0 = split.payloads.at("kv.0");
    const std::span<const std::uint8_t> first_chunk(kv0.data(), static_cast<std::size_t>(v2::StateTransferV2Store::kChunkMaxBytes));
    const auto chunk_retry = store.chunk(key, "kv.0", 0U, first_chunk, sha_hex(first_chunk));
    require(chunk_retry.find("retry")->as_bool(), "chunk retry");

    const auto fin = store.finalize(key, split.finalize_manifest);
    require(fin.find("finalized")->as_bool() && static_cast<std::uint64_t>(fin.find("bytes")->as_int()) == split.raw.size(), "finalize");
    require(store.finalize(key, split.finalize_manifest).find("retry")->as_bool(), "finalize retry");

    const auto val = store.validate(key);
    require(val.find("validated")->as_bool() && val.find("sha256")->as_string() == split.sha256 &&
                static_cast<std::uint32_t>(val.find("position")->as_int()) == st.position &&
                static_cast<std::uint32_t>(val.find("next_token")->as_int()) == st.next_token,
            "validate receipt");
    require(store.validate(key).find("retry")->as_bool(), "validate retry");

    const auto c1 = store.commit(key);
    const auto c2 = store.commit(key);
    require(c1.status == 200 && c2.status == 200 && c1.body.dump() == c2.body.dump(), "idempotent commit");
    require(committed_bytes == split.raw, "byte-exact assembled v1 state");
    expect_throw([&] { (void)store.abort(key); }, "cannot abort committed");

    // Validation & rejection rules.
    const std::string key2 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    expect_throw([&] { (void)store.begin("../escape", split.begin_manifest); }, "invalid id");
    {
        auto bad = sv::parse_json(split.begin_manifest.dump());
        bad.set("identity", sv::Json("wrong-id"));
        expect_throw([&] { (void)store.begin(key2, bad); }, "wrong identity");
    }
    {
        auto bad = sv::parse_json(split.begin_manifest.dump());
        bad.set("position", sv::Json(static_cast<std::uint64_t>(65536U)));
        expect_throw([&] { (void)store.begin(key2, bad); }, "position fills context");
    }
    (void)store.begin(key2, split.begin_manifest);
    expect_throw([&] { (void)store.begin("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", split.begin_manifest); }, "active transaction limit");
    expect_throw([&] { (void)store.validate(key2); }, "validate before finalize");
    expect_throw([&] { (void)store.commit(key2); }, "commit before validate");
    expect_throw([&] { (void)store.finalize(key2, split.finalize_manifest); }, "finalize missing bytes");

    const std::span<const std::uint8_t> small(kv0.data(), 32U);
    expect_throw([&] { (void)store.chunk(key2, "kv.0", 0U, small, std::string(64, '0')); }, "chunk bad sha");
    (void)store.chunk(key2, "kv.0", 0U, small, sha_hex(small));
    std::vector<std::uint8_t> diff(32U, 0xffU);
    expect_throw([&] { (void)store.chunk(key2, "kv.0", 0U, diff, sha_hex(diff)); }, "conflicting chunk retry");
    expect_throw([&] { (void)store.chunk(key2, "kv.0", 16U, small, sha_hex(small)); }, "overlapping chunk");
    expect_throw([&] { (void)store.chunk(key2, "kv.0", kv0.size(), small, sha_hex(small)); }, "out-of-bounds chunk");
    (void)store.abort(key2);
    require(store.active_count() == 0U, "abort frees active slot");

    // Orphan lease reaping without touching committed receipts.
    const std::string key3 = "cccccccccccccccccccccccccccccccc";
    const std::string key4 = "dddddddddddddddddddddddddddddddd";
    (void)store.begin(key3, split.begin_manifest);
    now += std::chrono::seconds(901);
    (void)store.begin(key4, split.begin_manifest);
    require(store.active_count() == 1U, "expired orphan reaped");
    expect_throw([&] { (void)store.abort(key3); }, "expired orphan removed");
    require(store.commit(key).status == 200, "committed receipt preserved after lease reap");
    (void)store.abort(key4);

    // Final SHA mismatch never commits.
    const std::string key5 = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
    upload_all(store, key5, split);
    auto bad_fin = sv::parse_json(split.finalize_manifest.dump());
    bad_fin.set("sha256", sv::Json(std::string(64, '0')));
    (void)store.finalize(key5, bad_fin);
    expect_throw([&] { (void)store.validate(key5); }, "bad final sha rejected");
    expect_throw([&] { (void)store.commit(key5); }, "commit rejected after failed validate");
    (void)store.abort(key5);

    // Committed receipt FIFO eviction keeps long-running servers unbounded.
    for (int i = 0; i < 5; ++i) {
        const std::string k = std::string(31, 'f') + std::to_string(i);
        upload_all(store, k, split);
        (void)store.finalize(k, split.finalize_manifest);
        (void)store.validate(k);
        require(store.commit(k).status == 200, "sequential commit with receipt eviction");
    }
    require(store.transaction_count() <= 3U, "committed receipts bounded by max_committed_receipts");
}

void test_commit_failure_is_retryable(const SplitState& split) {
    std::atomic<int> calls{0};
    v2::StateTransferV2Store::Config cfg;
    cfg.expected_identity = "fixture-id";
    cfg.on_commit = [&](const v2::StateTransferV2Store::CommitInput& in) {
        const int n = ++calls;
        v2::StateTransferV2Store::CommitOutcome out;
        if (n == 1) {
            out.status = 503;
            out.body = sv::Json::object();
            out.body.set("error", sv::Json("no free slot"));
            out.body.set("committed", sv::Json(false));
            out.body.set("fallback", sv::Json("pair"));
            return out;
        }
        out.status = 200;
        out.body = sv::Json::object();
        out.body.set("committed", sv::Json(true));
        out.body.set("imported", sv::Json(true));
        out.body.set("sha256", sv::Json(in.sha256));
        out.body.set("position", sv::Json(static_cast<std::uint64_t>(in.position)));
        return out;
    };
    v2::StateTransferV2Store store(std::move(cfg));
    const std::string key = "11111111111111111111111111111111";
    upload_all(store, key, split);
    (void)store.finalize(key, split.finalize_manifest);
    (void)store.validate(key);
    const auto first = store.commit(key);
    require(first.status == 503 && !first.body.find("committed")->as_bool(), "first commit fails with 503");
    const auto second = store.commit(key);
    require(second.status == 200 && second.body.find("committed")->as_bool(), "retry commit succeeds after 503");
    const auto third = store.commit(key);
    require(third.status == 200 && calls.load() == 2, "post-commit retry returns cached receipt without re-invoking callback");
}

struct NonStdCommitFault {
    int code = 0;
};

void test_commit_non_std_exception_and_concurrent_waiter_recovery(const SplitState& split) {
    // 1) Non-std::exception throw during on_commit while a concurrent waiter is blocked on Stage::committing:
    //    must revert stage to validated, wake the waiter without deadlocking, and let the waiter's retry succeed.
    std::mutex sync_mu;
    std::condition_variable sync_cv;
    bool in_first_commit = false;
    bool release_first_commit = false;
    std::atomic<int> calls{0};

    v2::StateTransferV2Store::Config cfg;
    cfg.expected_identity = "fixture-id";
    cfg.on_commit = [&](const v2::StateTransferV2Store::CommitInput& in) {
        const int n = ++calls;
        if (n == 1) {
            {
                const std::lock_guard lock(sync_mu);
                in_first_commit = true;
            }
            sync_cv.notify_all();
            std::unique_lock lock(sync_mu);
            sync_cv.wait(lock, [&] { return release_first_commit; });
            throw NonStdCommitFault{42};
        }
        v2::StateTransferV2Store::CommitOutcome out;
        out.status = 200;
        out.body = sv::Json::object();
        out.body.set("committed", sv::Json(true));
        out.body.set("imported", sv::Json(true));
        out.body.set("id", sv::Json(in.id));
        out.body.set("sha256", sv::Json(in.sha256));
        return out;
    };
    v2::StateTransferV2Store store(std::move(cfg));

    const std::string key = "66666666666666666666666666666666";
    upload_all(store, key, split);
    (void)store.finalize(key, split.finalize_manifest);
    (void)store.validate(key);

    v2::StateTransferV2Store::CommitOutcome first_outcome;
    std::thread t1([&] { first_outcome = store.commit(key); });
    {
        std::unique_lock lock(sync_mu);
        sync_cv.wait(lock, [&] { return in_first_commit; });
    }

    // Launch a concurrent waiter that parks in cv_.wait while t1 holds Stage::committing.
    v2::StateTransferV2Store::CommitOutcome waiter_outcome;
    std::atomic<bool> waiter_entered{false};
    std::thread t2([&] {
        waiter_entered.store(true, std::memory_order_release);
        waiter_outcome = store.commit(key);
    });
    while (!waiter_entered.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(15));

    // Release t1 so it throws NonStdCommitFault.
    {
        const std::lock_guard lock(sync_mu);
        release_first_commit = true;
    }
    sync_cv.notify_all();

    t1.join();
    t2.join();

    require(first_outcome.status == 500 && !first_outcome.body.find("committed")->as_bool() &&
                !first_outcome.body.find("imported")->as_bool() &&
                !first_outcome.body.find("error")->as_string().empty(),
            "non-std::exception in commit returns 500 JSON error");
    require(waiter_outcome.status == 200 && waiter_outcome.body.find("committed")->as_bool() && calls.load() == 2,
            "concurrent waiter wakes cleanly and succeeds after non-std::exception rollback");

    // 2) After a non-std::exception commit failure, the transaction is back in validated stage and can be aborted.
    v2::StateTransferV2Store::Config cfg2;
    cfg2.expected_identity = "fixture-id";
    cfg2.on_commit = [](const v2::StateTransferV2Store::CommitInput&) -> v2::StateTransferV2Store::CommitOutcome {
        throw NonStdCommitFault{99};
    };
    v2::StateTransferV2Store store2(std::move(cfg2));
    const std::string key2 = "77777777777777777777777777777777";
    upload_all(store2, key2, split);
    (void)store2.finalize(key2, split.finalize_manifest);
    (void)store2.validate(key2);
    const auto fail_out = store2.commit(key2);
    require(fail_out.status == 500 && !fail_out.body.find("committed")->as_bool(),
            "non-std::exception commit returns 500");
    const auto aborted = store2.abort(key2);
    require(aborted.find("aborted")->as_bool() && store2.active_count() == 0U,
            "transaction reverts from committing to validated so abort succeeds and store is not wedged");
}

void test_secure_equal_auth_and_multi_slot_config(const SplitState& split) {
    // 1) Server sizing helpers scale max_active cleanly and cap lease_seconds below 15-min lockout.
    static_assert(v2::StateTransferV2Store::server_max_active(0U) == 2U);
    static_assert(v2::StateTransferV2Store::server_max_active(1U) == 2U);
    static_assert(v2::StateTransferV2Store::server_max_active(4U) == 4U);
    static_assert(v2::StateTransferV2Store::server_max_active(8U) == 8U);
    static_assert(v2::StateTransferV2Store::server_max_active(16U) == 8U);
    static_assert(v2::StateTransferV2Store::server_lease_seconds(1000U) == 30U);
    static_assert(v2::StateTransferV2Store::server_lease_seconds(60000U) == 60U);
    static_assert(v2::StateTransferV2Store::server_lease_seconds(300000U) == 120U);

    auto now = std::chrono::steady_clock::now();
    v2::StateTransferV2Store::Config cfg;
    cfg.expected_identity = "fixture-id";
    cfg.max_active = v2::StateTransferV2Store::server_max_active(4U);
    cfg.lease_seconds = v2::StateTransferV2Store::server_lease_seconds(300000U);
    cfg.now = [&] { return now; };
    v2::StateTransferV2Store store(std::move(cfg));

    const std::string k1 = "81111111111111111111111111111111";
    const std::string k2 = "82222222222222222222222222222222";
    const std::string k3 = "83333333333333333333333333333333";
    (void)store.begin(k1, split.begin_manifest);
    (void)store.begin(k2, split.begin_manifest);
    require(store.active_count() == 2U, "multi-slot config allows concurrent active transactions");
    now += std::chrono::seconds(121);
    (void)store.begin(k3, split.begin_manifest);
    require(store.active_count() == 1U, "crashed sender lease expires after <= 120s instead of 15 min");
    (void)store.abort(k3);

    // 2) Route auth uses constant-time secure_equal on both Authorization and X-Api-Key headers.
    const std::string api_key = "ds41-secure-equal-key";
    sv::HttpServerConfig scfg;
    scfg.bind_address = "127.0.0.1";
    scfg.port = 0;
    sv::HttpServer server(scfg, [&](const sv::HttpRequest& req, sv::HttpResponseWriter& resp) {
        if (v2::handle_state_transfer_v2_route(store, api_key, false, req, resp)) return;
        resp.send(404, "application/json", R"({"error":"not found"})");
    });
    server.listen();
    std::thread server_thread([&] { server.serve(); });
    struct StopGuard {
        sv::HttpServer& s;
        std::thread& t;
        ~StopGuard() {
            s.stop();
            if (t.joinable()) t.join();
        }
    } guard{server, server_thread};

    sv::HttpKeepAliveClient client("http://127.0.0.1:" + std::to_string(server.port()), 15);
    const std::string base = "/admin/import-state/v2/91111111111111111111111111111111/";

    // Wrong same-length Bearer, prefix-only key, and missing key all get 401.
    require(client.post(base + "begin",
                        {{"Content-Type", "application/json"}, {"Authorization", "Bearer ds41-secure-equal-kez"}},
                        split.begin_manifest.dump()).first == 401,
            "wrong same-length Bearer rejected with 401");
    require(client.post(base + "begin",
                        {{"Content-Type", "application/json"}, {"X-Api-Key", "ds41-secure-equal-ke"}},
                        split.begin_manifest.dump()).first == 401,
            "prefix X-Api-Key rejected with 401");
    require(client.post(base + "begin",
                        {{"Content-Type", "application/json"},
                         {"Authorization", "Bearer wrong"},
                         {"X-Api-Key", "ds41-secure-equal-key"}},
                        split.begin_manifest.dump()).first == 200,
            "valid X-Api-Key succeeds even with mismatched Authorization");
    require(client.post(base + "abort",
                        {{"Content-Type", "application/json"},
                         {"Authorization", "Bearer " + api_key},
                         {"X-Api-Key", "wrong"}},
                        "{}").first == 200,
            "valid Bearer succeeds even with mismatched X-Api-Key");
}

void test_http_end_to_end_v2_and_v1_coexistence(const ds::AttentionState& st, const SplitState& split) {
    const std::string api_key = "ds41-v2-test-secret";
    std::atomic<bool> draining{false};
    std::atomic<int> v1_hits{0};
    std::uint64_t imported_digest = 0;
    std::optional<std::uint32_t> imported_reserve;

    v2::StateTransferV2Store::Config cfg;
    cfg.expected_identity = "fixture-id";
    cfg.max_context = 65536U;
    cfg.on_validate = [&](std::span<const std::uint8_t> bytes, std::uint32_t position, std::uint32_t next_token) -> std::shared_ptr<void> {
        auto parsed = std::make_shared<ds::AttentionState>(ds::deserialize_attention_state(bytes));
        if (parsed->layers.size() != st.layers.size() || parsed->position != position || parsed->next_token != next_token)
            throw std::invalid_argument("semantic state metadata mismatch");
        return parsed;
    };
    cfg.on_commit = [&](const v2::StateTransferV2Store::CommitInput& in) {
        const auto parsed = std::static_pointer_cast<ds::AttentionState>(in.validated_state);
        imported_digest = parsed->digest();
        imported_reserve = in.reserve_tokens;
        v2::StateTransferV2Store::CommitOutcome out;
        out.status = 200;
        out.body = sv::Json::object();
        out.body.set("validated", sv::Json(true));
        out.body.set("committed", sv::Json(true));
        out.body.set("imported", sv::Json(true));
        out.body.set("id", sv::Json(in.id));
        out.body.set("sha256", sv::Json(in.sha256));
        out.body.set("position", sv::Json(static_cast<std::uint64_t>(in.position)));
        out.body.set("next_token", sv::Json(static_cast<std::uint64_t>(in.next_token)));
        out.body.set("slot", sv::Json(static_cast<std::uint64_t>(0)));
        return out;
    };
    v2::StateTransferV2Store store(std::move(cfg));

    sv::HttpServerConfig scfg;
    scfg.bind_address = "127.0.0.1";
    scfg.port = 0;
    scfg.reserved_connections = 2U;
    scfg.reserved_route_prefix = "/admin/import-state";
    sv::HttpServer server(scfg, [&](const sv::HttpRequest& req, sv::HttpResponseWriter& resp) {
        if (req.path == "/admin/import-state") {
            ++v1_hits;
            resp.send(200, "application/json", R"({"route":"v1"})");
            return;
        }
        if (v2::handle_state_transfer_v2_route(store, api_key, draining.load(), req, resp)) return;
        resp.send(404, "application/json", R"({"error":"not found"})");
    });
    server.listen();
    std::thread server_thread([&] { server.serve(); });
    struct StopGuard {
        sv::HttpServer& s;
        std::thread& t;
        ~StopGuard() {
            s.stop();
            if (t.joinable()) t.join();
        }
    } guard{server, server_thread};

    const std::string origin = "http://127.0.0.1:" + std::to_string(server.port());
    sv::HttpKeepAliveClient client(origin, 15);
    const std::string key = "22222222222222222222222222222222";
    const std::string base = "/admin/import-state/v2/" + key + "/";
    const auto auth_headers = [&](std::vector<std::pair<std::string, std::string>> extra = {}) {
        extra.emplace_back("Authorization", "Bearer " + api_key);
        return extra;
    };

    // v1 route stays untouched.
    {
        const auto [status, body] = client.post("/admin/import-state", {}, "{}");
        require(status == 200 && v1_hits.load() == 1 && body.find("v1") != std::string::npos, "v1 route untouched");
    }

    // Auth required for v2.
    {
        const auto [status, _] = client.post(base + "begin", {{"Content-Type", "application/json"}}, split.begin_manifest.dump());
        require(status == 401, "v2 requires API key");
    }

    // Full V2StateStream keep-alive upload flow.
    {
        const auto [status, body] = client.post(base + "begin", auth_headers({{"Content-Type", "application/json"}}), split.begin_manifest.dump());
        require(status == 200 && sv::parse_json(body).find("begun")->as_bool(), "http begin");
    }
    for (const auto& sec : split.plan.sections) {
        const auto& buf = split.payloads.at(sec.name);
        for (std::size_t at = 0; at < buf.size(); at += static_cast<std::size_t>(v2::StateTransferV2Store::kChunkMaxBytes)) {
            const std::size_t len = std::min<std::size_t>(static_cast<std::size_t>(v2::StateTransferV2Store::kChunkMaxBytes), buf.size() - at);
            const std::span<const std::uint8_t> piece(buf.data() + at, len);
            const auto [status, body] = client.post(
                base + "chunk",
                auth_headers({{"Content-Type", "application/octet-stream"},
                              {"X-State-Section", sec.name},
                              {"X-State-Offset", std::to_string(at)},
                              {"X-State-Sha256", sha_hex(piece)}}),
                std::string_view(reinterpret_cast<const char*>(piece.data()), piece.size()));
            require(status == 200 && sv::parse_json(body).find("received")->as_bool(), "http chunk");
        }
    }
    // Premature commit rejected with 409.
    {
        const auto [status, _] = client.post(base + "commit", auth_headers({{"Content-Type", "application/json"}}), "{}");
        require(status == 409, "http premature commit 409");
    }
    {
        const auto [status, body] = client.post(base + "finalize", auth_headers({{"Content-Type", "application/json"}}), split.finalize_manifest.dump());
        require(status == 200 && sv::parse_json(body).find("finalized")->as_bool(), "http finalize");
    }
    {
        const auto [status, body] = client.post(base + "validate", auth_headers({{"Content-Type", "application/json"}}), "{}");
        const auto j = sv::parse_json(body);
        require(status == 200 && j.find("validated")->as_bool() && j.find("sha256")->as_string() == split.sha256, "http validate");
    }
    {
        const auto [status, body] = client.post(base + "commit", auth_headers({{"Content-Type", "application/json"}}), "{}");
        const auto j = sv::parse_json(body);
        require(status == 200 && j.find("committed")->as_bool() && j.find("imported")->as_bool() &&
                    j.find("sha256")->as_string() == split.sha256 &&
                    static_cast<std::uint32_t>(j.find("position")->as_int()) == st.position,
                "http commit");
        require(imported_digest == st.digest(), "committed AttentionState digest exact");
        require(imported_reserve.has_value() && *imported_reserve == 2048U, "reserve_tokens propagated");
    }

    // Draining rejects new begin with 503, still permits abort of an existing active transaction.
    const std::string key_drain = "33333333333333333333333333333333";
    {
        const auto [s1, _] = client.post("/admin/import-state/v2/" + key_drain + "/begin",
                                         auth_headers({{"Content-Type", "application/json"}}), split.begin_manifest.dump());
        require(s1 == 200, "begin before drain");
        draining.store(true);
        const auto [s2, _2] = client.post("/admin/import-state/v2/44444444444444444444444444444444/begin",
                                          auth_headers({{"Content-Type", "application/json"}}), split.begin_manifest.dump());
        require(s2 == 503, "begin while draining 503");
        const auto [s3, _3] = client.post("/admin/import-state/v2/" + key_drain + "/abort",
                                          auth_headers({{"Content-Type", "application/json"}}), "{}");
        require(s3 == 200, "abort while draining allowed");
        draining.store(false);
    }

    // Corrupt semantic checksum (valid SHA-256 of corrupted state bytes) is rejected at validate (409).
    {
        auto corrupt = split;
        corrupt.begin_manifest = sv::parse_json(split.begin_manifest.dump());
        corrupt.finalize_manifest = sv::parse_json(split.finalize_manifest.dump());
        corrupt.raw.back() ^= 1U;  // flip checksum byte
        corrupt.sha256 = sha_hex(corrupt.raw);
        corrupt.payloads.at("final").back() ^= 1U;
        corrupt.finalize_manifest.set("sha256", sv::Json(corrupt.sha256));
        const std::string kc = "55555555555555555555555555555555";
        const std::string bc = "/admin/import-state/v2/" + kc + "/";
        require(client.post(bc + "begin", auth_headers({{"Content-Type", "application/json"}}), corrupt.begin_manifest.dump()).first == 200, "corrupt begin");
        for (const auto& sec : corrupt.plan.sections) {
            const auto& buf = corrupt.payloads.at(sec.name);
            for (std::size_t at = 0; at < buf.size(); at += static_cast<std::size_t>(v2::StateTransferV2Store::kChunkMaxBytes)) {
                const std::size_t len = std::min<std::size_t>(static_cast<std::size_t>(v2::StateTransferV2Store::kChunkMaxBytes), buf.size() - at);
                const std::span<const std::uint8_t> piece(buf.data() + at, len);
                require(client.post(bc + "chunk",
                                    auth_headers({{"Content-Type", "application/octet-stream"},
                                                  {"X-State-Section", sec.name},
                                                  {"X-State-Offset", std::to_string(at)},
                                                  {"X-State-Sha256", sha_hex(piece)}}),
                                    std::string_view(reinterpret_cast<const char*>(piece.data()), piece.size())).first == 200,
                        "corrupt chunk");
            }
        }
        require(client.post(bc + "finalize", auth_headers({{"Content-Type", "application/json"}}), corrupt.finalize_manifest.dump()).first == 200, "corrupt finalize");
        require(client.post(bc + "validate", auth_headers({{"Content-Type", "application/json"}}), "{}").first == 409, "corrupt semantic checksum rejected at validate");
        require(client.post(bc + "commit", auth_headers({{"Content-Type", "application/json"}}), "{}").first == 409, "corrupt commit refused");
        require(client.post(bc + "abort", auth_headers({{"Content-Type", "application/json"}}), "{}").first == 200, "corrupt abort");
    }
}

void test_v2_url_helpers() {
    require(v2::default_rtx_prefill_handoff_path(/*force_v1=*/false) == "/admin/import-state/v2",
            "default DS41 --rtx-prefill handoff path is /admin/import-state/v2");
    require(v2::default_rtx_prefill_handoff_path(/*force_v1=*/true) == "/admin/import-state",
            "explicit --rtx-prefill-v1 handoff path is /admin/import-state");

    require(v2::handoff_url_uses_v2("http://127.0.0.1:8080/admin/import-state/v2"), "detects /v2 URL");
    require(v2::handoff_url_uses_v2("http://127.0.0.1:8080/admin/import-state/v2/"), "detects /v2/ URL");
    require(!v2::handoff_url_uses_v2("http://127.0.0.1:8080/admin/import-state"), "v1 URL is not v2");
    require(!v2::handoff_url_uses_v2(""), "empty URL is not v2");

    const std::string id = "0123456789abcdef0123456789abcdef";
    require(v2::state_transfer_v2_base_path("/admin/import-state", id) == "/admin/import-state/v2/" + id + "/",
            "v1 base path normalizes to /admin/import-state/v2/<id>/");
    require(v2::state_transfer_v2_base_path("/admin/import-state/v2", id) == "/admin/import-state/v2/" + id + "/",
            "v2 base path does not duplicate /v2/v2/");
    require(v2::state_transfer_v2_base_path("/admin/import-state/v2/", id) == "/admin/import-state/v2/" + id + "/",
            "v2 trailing-slash base path does not duplicate /v2/v2/");

    require(v2::state_transfer_v1_fallback_url("http://192.168.1.10:8080/admin/import-state/v2") ==
                "http://192.168.1.10:8080/admin/import-state",
            "v1 fallback strips /v2");
    require(v2::state_transfer_v1_fallback_url("http://192.168.1.10:8080/admin/import-state/v2/") ==
                "http://192.168.1.10:8080/admin/import-state",
            "v1 fallback strips /v2/");
    require(v2::state_transfer_v1_fallback_url("http://192.168.1.10:8080/admin/import-state").empty(),
            "v1 URL has empty v1 fallback");
}

// End-to-end loopback test proving the default DS41 --rtx-prefill path streams chunks through
// POST /admin/import-state/v2/<id>/{begin,chunk,finalize,validate,commit} into StateTransferV2Store,
// AND verifying both automatic v1 fallback (against a v1-only prefill service) and explicit --rtx-prefill-v1.
void test_rtx_prefill_default_v2_streaming_end_to_end(const ds::AttentionState& st, const SplitState& split) {
    const std::string api_key = "ds41-e2e-secret";
    std::atomic<int> v1_hits{0};
    std::atomic<int> v2_commits{0};
    std::uint64_t committed_digest = 0;
    std::string committed_sha;
    std::optional<std::uint32_t> committed_reserve;

    // 1) Decode server exposing BOTH /admin/import-state (v1) and /admin/import-state/v2/<id>/* (StateTransferV2Store).
    v2::StateTransferV2Store::Config scfg_store;
    scfg_store.max_context = 65536U;
    scfg_store.on_validate = [&](std::span<const std::uint8_t> bytes, std::uint32_t position, std::uint32_t next_token) -> std::shared_ptr<void> {
        auto parsed = std::make_shared<ds::AttentionState>(ds::deserialize_attention_state(bytes));
        if (parsed->layers.size() != st.layers.size() || parsed->position != position || parsed->next_token != next_token)
            throw std::invalid_argument("semantic mismatch");
        return parsed;
    };
    scfg_store.on_commit = [&](const v2::StateTransferV2Store::CommitInput& in) {
        const auto parsed = std::static_pointer_cast<ds::AttentionState>(in.validated_state);
        committed_digest = parsed->digest();
        committed_sha = in.sha256;
        committed_reserve = in.reserve_tokens;
        ++v2_commits;
        v2::StateTransferV2Store::CommitOutcome out;
        out.status = 200;
        out.body = sv::Json::object();
        out.body.set("validated", sv::Json(true));
        out.body.set("committed", sv::Json(true));
        out.body.set("imported", sv::Json(true));
        out.body.set("id", sv::Json(in.id));
        out.body.set("sha256", sv::Json(in.sha256));
        out.body.set("position", sv::Json(static_cast<std::uint64_t>(in.position)));
        out.body.set("next_token", sv::Json(static_cast<std::uint64_t>(in.next_token)));
        out.body.set("slot", sv::Json(static_cast<std::uint64_t>(0)));
        return out;
    };
    v2::StateTransferV2Store store(std::move(scfg_store));

    sv::HttpServerConfig decode_cfg;
    decode_cfg.bind_address = "127.0.0.1";
    decode_cfg.port = 0;
    decode_cfg.reserved_connections = 4U;
    decode_cfg.reserved_route_prefix = "/admin/import-state";
    sv::HttpServer decode_server(decode_cfg, [&](const sv::HttpRequest& req, sv::HttpResponseWriter& resp) {
        if (req.path == "/admin/import-state") {
            ++v1_hits;
            if (req.header("authorization") != "Bearer " + api_key) {
                resp.send(401, "application/json", R"({"error":"unauthorized"})");
                return;
            }
            const auto parsed = ds::deserialize_attention_state(std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(req.body.data()), req.body.size()));
            sv::Json reply = sv::Json::object();
            reply.set("imported", sv::Json(true));
            reply.set("position", sv::Json(static_cast<std::uint64_t>(parsed.position)));
            reply.set("sha256", sv::Json(sha_hex(std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(req.body.data()), req.body.size()))));
            resp.send(200, "application/json", reply.dump());
            return;
        }
        if (v2::handle_state_transfer_v2_route(store, api_key, false, req, resp)) return;
        resp.send(404, "application/json", R"({"error":"not found"})");
    });
    decode_server.listen();
    std::thread decode_thread([&] { decode_server.serve(); });

    struct ServerGuard {
        sv::HttpServer& s;
        std::thread& t;
        ~ServerGuard() {
            s.stop();
            if (t.joinable()) t.join();
        }
    } decode_guard{decode_server, decode_thread};

    // 2) Mock v2-capable RTX prefill service (mirrors cuda_ds41_prefill_service_main.cu per-request v2 dispatch).
    std::atomic<std::size_t> observed_chunks{0};
    std::string observed_handoff;
    std::string observed_protocol;
    sv::HttpServerConfig rtx_v2_cfg;
    rtx_v2_cfg.bind_address = "127.0.0.1";
    rtx_v2_cfg.port = 0;
    sv::HttpServer rtx_v2_server(rtx_v2_cfg, [&](const sv::HttpRequest& req, sv::HttpResponseWriter& resp) {
        if (req.path != "/v1/prefill") {
            resp.send(404, "application/json", R"({"error":"not found"})");
            return;
        }
        const auto body = sv::parse_json(req.body);
        const std::string handoff = body.find("handoff")->as_string();
        observed_handoff = handoff;
        if (const auto* proto = body.find("handoff_protocol"); proto && proto->is_string())
            observed_protocol = proto->as_string();
        else
            observed_protocol.clear();

        const bool use_v2 = (observed_protocol == "v2") || v2::handoff_url_uses_v2(handoff);
        if (!use_v2) {
            resp.send(400, "application/json", R"({"error":"expected v2"})");
            return;
        }
        v2::StateTransferV2UploadOptions up;
        up.handoff_url = handoff;
        if (const auto* k = body.find("api_key"); k && k->is_string()) up.api_key = k->as_string();
        if (const auto* rt = body.find("reserve_tokens"); rt && rt->is_number())
            up.reserve_tokens = static_cast<std::uint32_t>(rt->as_int());
        const auto uploaded = v2::upload_state_transfer_v2(split.raw, up);
        observed_chunks.store(uploaded.chunks_sent);
        sv::Json out = sv::Json::object();
        out.set("position", sv::Json(static_cast<std::uint64_t>(st.position)));
        out.set("sha256", sv::Json(uploaded.sha256));
        out.set("import", uploaded.receipt);
        resp.send(200, "application/json", out.dump());
    });
    rtx_v2_server.listen();
    std::thread rtx_v2_thread([&] { rtx_v2_server.serve(); });
    ServerGuard rtx_v2_guard{rtx_v2_server, rtx_v2_thread};

    // Drive RtxPrefillClient identically to default DS41 --rtx-prefill wiring.
    {
        sv::RtxPrefillOffloadConfig rcfg;
        rcfg.url = "http://127.0.0.1:" + std::to_string(rtx_v2_server.port());
        rcfg.min_tokens = 16;
        rcfg.timeout_s = 30;
        rcfg.handoff_api_key = api_key;
        rcfg.handoff_protocol = "v2";
        rcfg.auto_v1_fallback = true;
        sv::RtxPrefillClient client(std::move(rcfg));
        client.set_default_handoff_origin("127.0.0.1", decode_server.port(),
                                          v2::default_rtx_prefill_handoff_path(/*force_v1=*/false));

        const std::vector<std::uint32_t> prompt(32, 7U);
        std::string err;
        require(client.try_prefill(prompt, prompt.size(), 1024U, 0U, &err) && err.empty(),
                "default DS41 --rtx-prefill offloads via /admin/import-state/v2 end-to-end");
        require(client.offloaded() == 1U && client.v1_fallbacks() == 0U && client.fallbacks() == 0U,
                "default v2 offload succeeded without v1 fallback");
        require(observed_handoff == "http://127.0.0.1:" + std::to_string(decode_server.port()) + "/admin/import-state/v2",
                "default handoff URL targets /admin/import-state/v2");
        require(observed_protocol == "v2", "default handoff_protocol is v2");
        require(v1_hits.load() == 0, "monolithic v1 /admin/import-state was NOT hit on default v2 path");
        require(v2_commits.load() == 1, "StateTransferV2Store committed streamed state");
        require(observed_chunks.load() >= 6U, "multi-chunk (>4 MiB) v2 upload streamed multiple chunks");
        require(committed_digest == st.digest(), "end-to-end v2 committed AttentionState digest exact");
        require(committed_sha == split.sha256, "end-to-end v2 committed SHA-256 exact");
        require(committed_reserve.has_value() && *committed_reserve == 1024U, "end-to-end v2 reserve_tokens preserved");
    }

    // 3) Mock legacy v1-only RTX prefill service: blindly POSTs monolithic body to whatever handoff URL it received.
    sv::HttpServerConfig rtx_v1_cfg;
    rtx_v1_cfg.bind_address = "127.0.0.1";
    rtx_v1_cfg.port = 0;
    sv::HttpServer rtx_v1_legacy(rtx_v1_cfg, [&](const sv::HttpRequest& req, sv::HttpResponseWriter& resp) {
        if (req.path != "/v1/prefill") {
            resp.send(404, "application/json", R"({"error":"not found"})");
            return;
        }
        const auto body = sv::parse_json(req.body);
        const auto u = sv::parse_http_url(body.find("handoff")->as_string());
        const std::string origin = "http://" + u.host + ":" + u.port;
        sv::HttpKeepAliveClient poster(origin, 15);
        sv::HttpKeepAliveClient::Headers hdrs{
            {"Content-Type", "application/octet-stream"},
            {"X-State-Format", "strix/ds41-attention-state-v1"},
            {"X-State-Sha256", split.sha256},
        };
        if (const auto* k = body.find("api_key"); k && k->is_string())
            hdrs.emplace_back("Authorization", "Bearer " + k->as_string());
        const auto [status, reply] = poster.post(
            u.path, hdrs, std::string_view(reinterpret_cast<const char*>(split.raw.data()), split.raw.size()));
        if (status != 200) {
            sv::Json err = sv::Json::object();
            err.set("error", sv::Json("handoff: import-state answered HTTP " + std::to_string(status)));
            resp.send(502, "application/json", err.dump());
            return;
        }
        resp.send(200, "application/json", reply);
    });
    rtx_v1_legacy.listen();
    std::thread rtx_v1_thread([&] { rtx_v1_legacy.serve(); });
    ServerGuard rtx_v1_guard{rtx_v1_legacy, rtx_v1_thread};

    // 3a) Default v2 client against legacy v1-only service auto-falls-back to /admin/import-state and succeeds.
    {
        sv::RtxPrefillOffloadConfig rcfg;
        rcfg.url = "http://127.0.0.1:" + std::to_string(rtx_v1_legacy.port());
        rcfg.min_tokens = 16;
        rcfg.timeout_s = 30;
        rcfg.handoff_api_key = api_key;
        rcfg.handoff_protocol = "v2";
        rcfg.auto_v1_fallback = true;
        sv::RtxPrefillClient client(std::move(rcfg));
        client.set_default_handoff_origin("127.0.0.1", decode_server.port(),
                                          v2::default_rtx_prefill_handoff_path(/*force_v1=*/false));
        const std::vector<std::uint32_t> prompt(32, 9U);
        std::string err;
        require(client.try_prefill(prompt, prompt.size(), 512U, 0U, &err) && err.empty(),
                "end-to-end auto v1 fallback succeeds against v1-only prefill service");
        require(client.v1_fallbacks() == 1U && client.offloaded() == 1U && v1_hits.load() == 1,
                "auto v1 fallback delivered state to /admin/import-state");
    }

    // 3b) Explicit --rtx-prefill-v1 flag targets /admin/import-state directly with zero v2 probes.
    {
        sv::RtxPrefillOffloadConfig rcfg;
        rcfg.url = "http://127.0.0.1:" + std::to_string(rtx_v1_legacy.port());
        rcfg.min_tokens = 16;
        rcfg.timeout_s = 30;
        rcfg.handoff_api_key = api_key;
        sv::RtxPrefillClient client(std::move(rcfg));
        client.set_default_handoff_origin("127.0.0.1", decode_server.port(),
                                          v2::default_rtx_prefill_handoff_path(/*force_v1=*/true));
        const std::vector<std::uint32_t> prompt(32, 11U);
        std::string err;
        require(client.try_prefill(prompt, prompt.size(), 512U, 0U, &err) && err.empty(),
                "explicit --rtx-prefill-v1 hits /admin/import-state directly");
        require(client.v1_fallbacks() == 0U && client.offloaded() == 1U && v1_hits.load() == 2,
                "explicit v1 made zero v2 fallback probes");
    }
}

}  // namespace

int main() try {
    const auto st = make_valid_state(32768U, 2U);
    const auto split = build_split(st, "fixture-id", 2048U);
    test_v2_url_helpers();
    test_store_lifecycle_and_errors(st, split);
    test_commit_failure_is_retryable(split);
    test_commit_non_std_exception_and_concurrent_waiter_recovery(split);
    test_secure_equal_auth_and_multi_slot_config(split);
    test_http_end_to_end_v2_and_v1_coexistence(st, split);
    test_rtx_prefill_default_v2_streaming_end_to_end(st, split);
    std::printf("PASS ds41_import_state_v2_tests (%d checks)\n", g_checks);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
