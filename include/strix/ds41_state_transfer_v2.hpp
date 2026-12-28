#pragma once

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "strix/ds41_state_transfer.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/serve/http_client.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/secure_equal.hpp"

namespace strix::ds41 {

// Streaming receiver for POST /admin/import-state/v2/<id>/{begin,chunk,finalize,validate,commit,abort}.
// Mirrors the V2StateStream sender protocol (apps/cuda_ds41_prefill_service_main.cu) and tools/ds41_state_transfer_v2.py:
// immutable sections stream in <= 4 MiB SHA-256-checked chunks, then finalize supplies the assembly manifest,
// validate assembles the byte-exact v1 attention state and verifies full SHA-256 + optional semantic state,
// and commit hands the validated bytes to the caller's commit callback outside the store mutex.
class StateTransferV2Store {
public:
    static constexpr std::uint64_t kChunkMaxBytes = std::uint64_t{4} << 20U;
    static constexpr std::uint64_t kDefaultMaxBytes = std::uint64_t{1536} << 20U;
    static constexpr std::uint32_t kMaxPosition = 2097152U;
    static constexpr std::size_t kMaxSections = 130U;
    static constexpr std::size_t kMaxSegments = 512U;

    struct CommitInput {
        std::string id;
        std::string sha256;
        std::uint32_t position = 0;
        std::uint32_t next_token = 0;
        std::optional<std::uint32_t> reserve_tokens;
        std::uint64_t bytes = 0;
        double validation_s = 0.0;
        std::shared_ptr<std::vector<std::uint8_t>> assembled;
        std::shared_ptr<void> validated_state;
    };

    struct CommitOutcome {
        int status = 200;
        serve::Json body;
    };

    struct Config {
        std::uint64_t max_bytes = kDefaultMaxBytes;
        std::size_t max_active = 1U;
        std::size_t max_committed_receipts = 128U;
        std::uint64_t lease_seconds = 900U;
        std::uint32_t max_context = 0U;  // 0 = unchecked
        std::string expected_identity;   // empty = accept any non-empty 1..256 char string
        std::function<std::chrono::steady_clock::time_point()> now;
        std::function<std::shared_ptr<void>(std::span<const std::uint8_t>, std::uint32_t position, std::uint32_t next_token)> on_validate;
        std::function<CommitOutcome(const CommitInput&)> on_commit;
    };

    StateTransferV2Store() : StateTransferV2Store(Config{}) {}
    explicit StateTransferV2Store(Config config) : config_(std::move(config)) {
        if (!config_.now) config_.now = [] { return std::chrono::steady_clock::now(); };
    }

    [[nodiscard]] static bool is_valid_id(std::string_view id) noexcept { return is_hex_lower(id, 32U); }
    [[nodiscard]] static bool is_valid_sha256(std::string_view sha) noexcept { return is_hex_lower(sha, 64U); }
    [[nodiscard]] static constexpr std::size_t server_max_active(std::size_t slots) noexcept {
        return std::clamp<std::size_t>(slots, 2U, 8U);
    }
    [[nodiscard]] static constexpr std::uint64_t server_lease_seconds(std::uint32_t import_timeout_ms) noexcept {
        const std::uint64_t timeout_s = (std::uint64_t{import_timeout_ms} + 999U) / 1000U;
        return std::clamp<std::uint64_t>(timeout_s, 30U, 120U);
    }

    [[nodiscard]] serve::Json begin(const std::string& key, const serve::Json& manifest) {
        require(is_valid_id(key), "transaction id must be 32 lowercase hex digits");
        require(manifest.is_object(), "manifest must be an object");

        BeginManifest parsed;
        const auto pos64 = parse_json_u64(manifest.find("position"), "expected a non-negative integer for position");
        require(pos64 > 0U && pos64 <= kMaxPosition, "position outside 1..2M");
        parsed.position = static_cast<std::uint32_t>(pos64);
        if (config_.max_context != 0U)
            require(parsed.position + 1U < config_.max_context, "the state fills the context");

        parsed.identity = parse_json_string(manifest.find("identity"), "effective model identity required");
        require(!parsed.identity.empty() && parsed.identity.size() <= 256U, "effective model identity required");
        if (!config_.expected_identity.empty())
            require(parsed.identity == config_.expected_identity, "effective model identity differs");

        if (const auto* rt = manifest.find("reserve_tokens"); rt != nullptr && !rt->is_null()) {
            const auto rt64 = parse_json_u64(rt, "reserve_tokens must be a non-negative integer");
            require(rt64 <= std::numeric_limits<std::uint32_t>::max(), "reserve_tokens out of range");
            parsed.reserve_tokens = static_cast<std::uint32_t>(rt64);
        }

        const auto* sections = manifest.find("sections");
        require(sections != nullptr && sections->is_array() && !sections->as_array().empty() &&
                    sections->as_array().size() <= kMaxSections,
                "invalid sections");
        std::unordered_set<std::string> names;
        std::uint64_t total = 0;
        for (const auto& entry : sections->as_array()) {
            require(entry.is_object(), "invalid section");
            const std::string name = parse_json_string(entry.find("name"), "invalid/duplicate section name");
            const auto capacity = parse_json_u64(entry.find("bytes"), "expected a non-negative integer for section bytes");
            require(is_valid_section_name(name) && names.insert(name).second, "invalid/duplicate section name");
            require(capacity <= config_.max_bytes - total, "transaction exceeds byte budget");
            total += capacity;
            parsed.sections.push_back({name, capacity});
        }

        const std::lock_guard lock(mu_);
        const auto now = config_.now();
        reap_expired_locked(now);

        if (auto it = txs_.find(key); it != txs_.end()) {
            require(it->second.manifest == parsed, "conflicting begin retry");
            it->second.touched = now;
            serve::Json out = serve::Json::object();
            out.set("begun", serve::Json(true));
            out.set("id", serve::Json(key));
            out.set("retry", serve::Json(true));
            return out;
        }

        std::size_t active = 0;
        for (const auto& [_, tx] : txs_) {
            if (tx.stage != Stage::committed) ++active;
        }
        require(active < config_.max_active, "active transaction limit");

        Transaction tx;
        tx.manifest = std::move(parsed);
        tx.stage = Stage::begun;
        tx.touched = now;
        for (const auto& spec : tx.manifest.sections) {
            SectionData s;
            s.capacity = spec.bytes;
            tx.sections.emplace(spec.name, std::move(s));
        }
        txs_.emplace(key, std::move(tx));

        serve::Json out = serve::Json::object();
        out.set("begun", serve::Json(true));
        out.set("id", serve::Json(key));
        return out;
    }

    [[nodiscard]] serve::Json chunk(const std::string& key, const std::string& section_name, std::uint64_t offset,
                                    std::span<const std::uint8_t> body, const std::string& checksum) {
        require(!body.empty() && body.size() <= kChunkMaxBytes, "chunk outside section or 4 MiB bound");
        require(is_valid_sha256(checksum), "invalid SHA256");
        const auto got_sha = strix::model_content_identity_hex(strix::sha256_bytes(std::as_bytes(body)));
        require(got_sha == checksum, "chunk SHA256 mismatch");

        const std::lock_guard lock(mu_);
        auto it = txs_.find(key);
        require(it != txs_.end(), "unknown transaction");
        auto& tx = it->second;
        require(tx.stage == Stage::begun, "chunks require begun transaction");
        auto sit = tx.sections.find(section_name);
        require(sit != tx.sections.end(), "unknown section");
        auto& section = sit->second;
        require(offset <= section.capacity && body.size() <= section.capacity - offset, "chunk outside section or 4 MiB bound");

        if (auto cit = section.chunks.find(offset); cit != section.chunks.end()) {
            require(cit->second.length == body.size() && cit->second.sha256 == checksum, "conflicting chunk retry");
            tx.touched = config_.now();
            serve::Json out = serve::Json::object();
            out.set("received", serve::Json(true));
            out.set("retry", serve::Json(true));
            return out;
        }

        // Check predecessor and successor in offset-ordered map for overlaps.
        auto next_it = section.chunks.upper_bound(offset);
        if (next_it != section.chunks.end()) {
            require(offset + body.size() <= next_it->first, "overlapping chunk");
        }
        if (next_it != section.chunks.begin()) {
            auto prev_it = std::prev(next_it);
            require(prev_it->first + prev_it->second.length <= offset, "overlapping chunk");
        }

        const std::size_t end_pos = static_cast<std::size_t>(offset + body.size());
        if (section.data.size() < end_pos) section.data.resize(end_pos);
        std::memcpy(section.data.data() + static_cast<std::size_t>(offset), body.data(), body.size());
        section.chunks.emplace(offset, ChunkMeta{body.size(), checksum});
        tx.touched = config_.now();

        serve::Json out = serve::Json::object();
        out.set("received", serve::Json(true));
        out.set("bytes", serve::Json(static_cast<std::uint64_t>(body.size())));
        return out;
    }

    [[nodiscard]] serve::Json finalize(const std::string& key, const serve::Json& manifest) {
        require(manifest.is_object(), "finalize manifest must be an object");
        AssemblyManifest parsed;
        parsed.sha256 = parse_json_string(manifest.find("sha256"), "final SHA256 required");
        require(is_valid_sha256(parsed.sha256), "final SHA256 required");

        const auto* segments = manifest.find("segments");
        require(segments != nullptr && segments->is_array() && !segments->as_array().empty() &&
                    segments->as_array().size() <= kMaxSegments,
                "invalid assembly segments");
        for (const auto& seg : segments->as_array()) {
            require(seg.is_object(), "invalid assembly segment");
            AssemblySegment s;
            s.section = parse_json_string(seg.find("section"), "invalid assembly section");
            s.offset = parse_json_u64(seg.find("offset"), "invalid assembly offset");
            s.bytes = parse_json_u64(seg.find("bytes"), "invalid assembly bytes");
            parsed.segments.push_back(std::move(s));
        }

        const std::lock_guard lock(mu_);
        auto it = txs_.find(key);
        require(it != txs_.end(), "unknown transaction");
        auto& tx = it->second;

        if (tx.stage != Stage::begun) {
            require(tx.assembly == parsed, "conflicting finalize retry");
            tx.touched = config_.now();
            serve::Json out = serve::Json::object();
            out.set("finalized", serve::Json(true));
            out.set("retry", serve::Json(true));
            return out;
        }

        std::unordered_map<std::string, std::uint64_t> used;
        std::uint64_t total = 0;
        for (const auto& seg : parsed.segments) {
            auto sit = tx.sections.find(seg.section);
            require(sit != tx.sections.end() && seg.bytes > 0U, "invalid assembly section");
            const std::uint64_t expected_offset = used[seg.section];
            require(seg.offset == expected_offset && seg.bytes <= sit->second.capacity - seg.offset,
                    "assembly must cover each used section once in order");
            used[seg.section] = seg.offset + seg.bytes;
            require(seg.bytes <= config_.max_bytes - total, "assembly exceeds byte budget");
            total += seg.bytes;
        }

        for (const auto& [name, section] : tx.sections) {
            std::uint64_t covered = 0;
            for (const auto& [off, meta] : section.chunks) {
                require(off == covered, "missing section bytes");
                covered += meta.length;
            }
            const auto uit = used.find(name);
            const std::uint64_t expected = uit == used.end() ? 0U : uit->second;
            require(covered == expected, "assembly/chunk coverage differs");
        }

        tx.stage = Stage::finalized;
        tx.assembly = std::move(parsed);
        tx.total_bytes = total;
        tx.touched = config_.now();

        serve::Json out = serve::Json::object();
        out.set("finalized", serve::Json(true));
        out.set("bytes", serve::Json(total));
        return out;
    }

    [[nodiscard]] serve::Json validate(const std::string& key) {
        const auto started = std::chrono::steady_clock::now();
        const std::lock_guard lock(mu_);
        auto it = txs_.find(key);
        require(it != txs_.end(), "unknown transaction");
        auto& tx = it->second;

        if (tx.stage == Stage::validated || tx.stage == Stage::committing || tx.stage == Stage::committed) {
            tx.touched = config_.now();
            return make_validate_receipt(key, tx, /*retry=*/true);
        }
        require(tx.stage == Stage::finalized, "finalize required before validation");

        auto assembled = std::make_shared<std::vector<std::uint8_t>>();
        assembled->reserve(static_cast<std::size_t>(tx.total_bytes));
        strix::Sha256Fast digest;
        for (const auto& seg : tx.assembly.segments) {
            const auto& sec = tx.sections.at(seg.section);
            require(seg.offset <= sec.data.size() && seg.bytes <= sec.data.size() - seg.offset, "truncated staging buffer");
            const auto* ptr = sec.data.data() + static_cast<std::size_t>(seg.offset);
            const auto len = static_cast<std::size_t>(seg.bytes);
            assembled->insert(assembled->end(), ptr, ptr + len);
            digest.update(std::as_bytes(std::span(ptr, len)));
        }
        const auto got_sha = strix::model_content_identity_hex(digest.finalize());
        require(got_sha == tx.assembly.sha256, "assembled v1 SHA256 mismatch");

        require(assembled->size() >= 24U && std::memcmp(assembled->data(), "DS41ATST", 8U) == 0, "invalid assembled v1 header");
        const auto read_u32 = [&](std::size_t off) {
            return static_cast<std::uint32_t>((*assembled)[off]) |
                   (static_cast<std::uint32_t>((*assembled)[off + 1U]) << 8U) |
                   (static_cast<std::uint32_t>((*assembled)[off + 2U]) << 16U) |
                   (static_cast<std::uint32_t>((*assembled)[off + 3U]) << 24U);
        };
        const std::uint32_t version = read_u32(8U);
        const std::uint32_t position = read_u32(12U);
        const std::uint32_t next_token = read_u32(16U);
        const std::uint32_t layers = read_u32(20U);
        require(version == 1U && position == tx.manifest.position && layers > 0U && layers <= 64U,
                "assembled v1 metadata differs");
        if (config_.max_context != 0U)
            require(position + 1U < config_.max_context, "the state fills the context");

        std::shared_ptr<void> semantic_state;
        if (config_.on_validate) {
            semantic_state = config_.on_validate(*assembled, position, next_token);
        }

        const double validation_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        tx.assembled = std::move(assembled);
        tx.validated_state = std::move(semantic_state);
        tx.next_token = next_token;
        tx.validation_s = validation_s;
        tx.stage = Stage::validated;
        tx.touched = config_.now();
        // Free per-section chunk buffers now that the contiguous assembled v1 buffer is validated.
        for (auto& [_, sec] : tx.sections) {
            sec.data.clear();
            sec.data.shrink_to_fit();
        }
        return make_validate_receipt(key, tx, /*retry=*/false);
    }

    [[nodiscard]] CommitOutcome commit(const std::string& key) {
        CommitInput input;
        struct CommitGuard {
            StateTransferV2Store* self = nullptr;
            const std::string* key = nullptr;
            bool armed = false;
            void disarm() noexcept { armed = false; }
            ~CommitGuard() noexcept {
                if (!armed || !self || !key) return;
                try {
                    {
                        const std::lock_guard lock(self->mu_);
                        auto it = self->txs_.find(*key);
                        if (it != self->txs_.end() && it->second.stage == Stage::committing) {
                            it->second.stage = Stage::validated;
                            try {
                                it->second.touched = self->config_.now();
                            } catch (...) {
                            }
                        }
                    }
                    self->cv_.notify_all();
                } catch (...) {
                    self->cv_.notify_all();
                }
            }
        } guard;
        {
            std::unique_lock lock(mu_);
            auto it = txs_.find(key);
            require(it != txs_.end(), "unknown transaction");
            // If an earlier request is currently committing this transaction, wait for its verdict.
            cv_.wait(lock, [&] {
                it = txs_.find(key);
                return it == txs_.end() || it->second.stage != Stage::committing;
            });
            require(it != txs_.end(), "unknown transaction");
            auto& tx = it->second;
            if (tx.stage == Stage::committed) {
                tx.touched = config_.now();
                return {200, tx.commit_receipt};
            }
            require(tx.stage == Stage::validated, "validation required before commit");
            if (!config_.on_commit) {
                serve::Json receipt = make_validate_receipt(key, tx, /*retry=*/false);
                receipt.set("committed", serve::Json(true));
                receipt.set("imported", serve::Json(false));
                tx.commit_receipt = receipt;
                tx.stage = Stage::committed;
                tx.touched = config_.now();
                tx.assembled.reset();
                tx.validated_state.reset();
                record_committed_locked(key);
                return {200, receipt};
            }
            input.id = key;
            input.sha256 = tx.assembly.sha256;
            input.position = tx.manifest.position;
            input.next_token = tx.next_token;
            input.reserve_tokens = tx.manifest.reserve_tokens;
            input.bytes = tx.total_bytes;
            input.validation_s = tx.validation_s;
            input.assembled = tx.assembled;
            input.validated_state = tx.validated_state;
            tx.touched = config_.now();
            tx.stage = Stage::committing;
            guard.self = this;
            guard.key = &key;
            guard.armed = true;
        }

        CommitOutcome outcome;
        bool threw = false;
        try {
            outcome = config_.on_commit(input);
        } catch (const std::exception& e) {
            threw = true;
            outcome.status = 500;
            outcome.body = serve::Json::object();
            outcome.body.set("error", serve::Json(e.what()));
            outcome.body.set("committed", serve::Json(false));
            outcome.body.set("imported", serve::Json(false));
        } catch (...) {
            threw = true;
            outcome.status = 500;
            outcome.body = serve::Json::object();
            outcome.body.set("error", serve::Json("unknown commit exception"));
            outcome.body.set("committed", serve::Json(false));
            outcome.body.set("imported", serve::Json(false));
        }

        {
            const std::lock_guard lock(mu_);
            auto it = txs_.find(key);
            if (it != txs_.end() && it->second.stage == Stage::committing) {
                if (!threw && outcome.status == 200) {
                    it->second.commit_receipt = outcome.body;
                    it->second.stage = Stage::committed;
                    it->second.touched = config_.now();
                    it->second.assembled.reset();
                    it->second.validated_state.reset();
                    record_committed_locked(key);
                } else {
                    it->second.stage = Stage::validated;
                    it->second.touched = config_.now();
                }
            }
            guard.disarm();
        }
        cv_.notify_all();
        return outcome;
    }

    [[nodiscard]] serve::Json abort(const std::string& key) {
        const std::lock_guard lock(mu_);
        auto it = txs_.find(key);
        require(it != txs_.end(), "unknown transaction");
        require(it->second.stage != Stage::committed, "committed transaction cannot be aborted");
        require(it->second.stage != Stage::committing, "commit in progress cannot be aborted");
        txs_.erase(it);
        serve::Json out = serve::Json::object();
        out.set("aborted", serve::Json(true));
        return out;
    }

    [[nodiscard]] std::size_t active_count() const {
        const std::lock_guard lock(mu_);
        std::size_t count = 0;
        for (const auto& [_, tx] : txs_) {
            if (tx.stage != Stage::committed) ++count;
        }
        return count;
    }

    [[nodiscard]] std::size_t transaction_count() const {
        const std::lock_guard lock(mu_);
        return txs_.size();
    }

private:
    enum class Stage : std::uint8_t { begun, finalized, validated, committing, committed };

    struct SectionSpec {
        std::string name;
        std::uint64_t bytes = 0;
        bool operator==(const SectionSpec&) const = default;
    };

    struct BeginManifest {
        std::uint32_t position = 0;
        std::string identity;
        std::optional<std::uint32_t> reserve_tokens;
        std::vector<SectionSpec> sections;
        bool operator==(const BeginManifest&) const = default;
    };

    struct ChunkMeta {
        std::uint64_t length = 0;
        std::string sha256;
    };

    struct SectionData {
        std::uint64_t capacity = 0;
        std::vector<std::uint8_t> data;
        std::map<std::uint64_t, ChunkMeta> chunks;
    };

    struct AssemblySegment {
        std::string section;
        std::uint64_t offset = 0;
        std::uint64_t bytes = 0;
        bool operator==(const AssemblySegment&) const = default;
    };

    struct AssemblyManifest {
        std::string sha256;
        std::vector<AssemblySegment> segments;
        bool operator==(const AssemblyManifest&) const = default;
    };

    struct Transaction {
        BeginManifest manifest;
        Stage stage = Stage::begun;
        std::chrono::steady_clock::time_point touched;
        std::unordered_map<std::string, SectionData> sections;
        AssemblyManifest assembly;
        std::uint64_t total_bytes = 0;
        std::uint32_t next_token = 0;
        double validation_s = 0.0;
        std::shared_ptr<std::vector<std::uint8_t>> assembled;
        std::shared_ptr<void> validated_state;
        serve::Json commit_receipt;
    };

    static serve::Json make_validate_receipt(const std::string& key, const Transaction& tx, bool retry) {
        serve::Json receipt = serve::Json::object();
        receipt.set("validated", serve::Json(true));
        receipt.set("id", serve::Json(key));
        receipt.set("sha256", serve::Json(tx.assembly.sha256));
        receipt.set("position", serve::Json(static_cast<std::uint64_t>(tx.manifest.position)));
        receipt.set("next_token", serve::Json(static_cast<std::uint64_t>(tx.next_token)));
        receipt.set("bytes", serve::Json(tx.total_bytes));
        receipt.set("validation_s", serve::Json(tx.validation_s));
        if (retry) receipt.set("retry", serve::Json(true));
        return receipt;
    }

    static void require(bool ok, const char* why) {
        if (!ok) throw std::invalid_argument(why);
    }

    static bool is_hex_lower(std::string_view s, std::size_t len) noexcept {
        if (s.size() != len) return false;
        for (char c : s) {
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        }
        return true;
    }

    static bool is_valid_section_name(std::string_view s) noexcept {
        if (s.empty() || s.size() > 64U) return false;
        for (char c : s) {
            const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            c == '_' || c == '.' || c == '-';
            if (!ok) return false;
        }
        return true;
    }

    static std::uint64_t parse_u64_decimal(std::string_view s, const char* why) {
        require(!s.empty(), why);
        for (char c : s) require(c >= '0' && c <= '9', why);
        std::uint64_t value = 0;
        const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
        require(ec == std::errc{} && ptr == s.data() + s.size(), why);
        return value;
    }

    static std::uint64_t parse_json_u64(const serve::Json* v, const char* why) {
        require(v != nullptr && v->is_number(), why);
        return parse_u64_decimal(v->number_source(), why);
    }

    static std::string parse_json_string(const serve::Json* v, const char* why) {
        require(v != nullptr && v->is_string(), why);
        return v->as_string();
    }

    void reap_expired_locked(std::chrono::steady_clock::time_point now) {
        const auto lease = std::chrono::seconds(config_.lease_seconds);
        for (auto it = txs_.begin(); it != txs_.end();) {
            if (it->second.stage != Stage::committed && it->second.stage != Stage::committing &&
                (now - it->second.touched) > lease) {
                it = txs_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void record_committed_locked(const std::string& key) {
        committed_order_.push_back(key);
        while (config_.max_committed_receipts > 0U && committed_order_.size() > config_.max_committed_receipts) {
            const std::string oldest = std::move(committed_order_.front());
            committed_order_.pop_front();
            auto it = txs_.find(oldest);
            if (it != txs_.end() && it->second.stage == Stage::committed) txs_.erase(it);
        }
    }

    Config config_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::unordered_map<std::string, Transaction> txs_;
    std::deque<std::string> committed_order_;
};

// Handles POST /admin/import-state/v2/<32-hex-id>/{begin,chunk,finalize,validate,commit,abort}.
// Returns false if request.path does not start with "/admin/import-state/v2/".
inline bool handle_state_transfer_v2_route(StateTransferV2Store& store, const std::string& api_key, bool draining,
                                           const serve::HttpRequest& request, serve::HttpResponseWriter& response) {
    constexpr std::string_view kPrefix = "/admin/import-state/v2/";
    if (!std::string_view(request.path).starts_with(kPrefix)) return false;

    const auto fail = [&](int status, const std::string& message) {
        serve::Json out = serve::Json::object();
        out.set("error", serve::Json(message));
        out.set("committed", serve::Json(false));
        response.send(status, "application/json", out.dump());
    };

    if (request.method != "POST") {
        fail(405, "POST required for /admin/import-state/v2");
        return true;
    }
    if (!api_key.empty()) {
        // Both comparisons always run, each in time independent of the key content.
        const bool by_bearer = serve::secure_equal(request.header("authorization"), "Bearer " + api_key);
        const bool by_header = serve::secure_equal(request.header("x-api-key"), api_key);
        if (!by_bearer && !by_header) {
            fail(401, "invalid or missing API key");
            return true;
        }
    }

    const std::string_view rest = std::string_view(request.path).substr(kPrefix.size());
    const std::size_t slash = rest.find('/');
    if (slash == std::string_view::npos || rest.find('/', slash + 1U) != std::string_view::npos) {
        fail(409, "unknown v2 path");
        return true;
    }
    const std::string id(rest.substr(0, slash));
    const std::string_view action = rest.substr(slash + 1U);
    if (!StateTransferV2Store::is_valid_id(id)) {
        fail(409, "unknown v2 path");
        return true;
    }
    if (draining && action != "abort") {
        serve::Json out = serve::Json::object();
        out.set("error", serve::Json("the server is draining or failed"));
        out.set("committed", serve::Json(false));
        out.set("imported", serve::Json(false));
        response.send(503, "application/json", out.dump());
        return true;
    }
    if (request.body.size() > StateTransferV2Store::kChunkMaxBytes) {
        fail(409, "body exceeds 4 MiB bound");
        return true;
    }

    const auto require_empty_or_empty_object = [&] {
        std::string_view trimmed(request.body);
        while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) trimmed.remove_prefix(1U);
        while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back()))) trimmed.remove_suffix(1U);
        if (trimmed.empty()) return;
        const auto parsed = serve::parse_request_json(trimmed);
        if (!parsed.is_object() || !parsed.as_object().empty())
            throw std::invalid_argument("unexpected operation body");
    };

    try {
        if (action == "begin") {
            const auto body = serve::parse_request_json(request.body);
            const auto res = store.begin(id, body);
            response.send(200, "application/json", res.dump());
        } else if (action == "chunk") {
            const std::string section = request.header("x-state-section");
            const std::string offset_str = request.header("x-state-offset");
            const std::string sha = request.header("x-state-sha256");
            if (section.empty() || offset_str.empty() || sha.empty())
                throw std::invalid_argument("missing X-State-Section, X-State-Offset, or X-State-Sha256 header");
            for (char c : offset_str) {
                if (c < '0' || c > '9') throw std::invalid_argument("invalid X-State-Offset");
            }
            std::uint64_t offset = 0;
            const auto [ptr, ec] = std::from_chars(offset_str.data(), offset_str.data() + offset_str.size(), offset);
            if (ec != std::errc{} || ptr != offset_str.data() + offset_str.size())
                throw std::invalid_argument("invalid X-State-Offset");
            const std::span<const std::uint8_t> bytes(reinterpret_cast<const std::uint8_t*>(request.body.data()),
                                                      request.body.size());
            const auto res = store.chunk(id, section, offset, bytes, sha);
            response.send(200, "application/json", res.dump());
        } else if (action == "finalize") {
            const auto body = serve::parse_request_json(request.body);
            const auto res = store.finalize(id, body);
            response.send(200, "application/json", res.dump());
        } else if (action == "validate") {
            require_empty_or_empty_object();
            const auto res = store.validate(id);
            response.send(200, "application/json", res.dump());
        } else if (action == "commit") {
            require_empty_or_empty_object();
            const auto outcome = store.commit(id);
            response.send(outcome.status, "application/json", outcome.body.dump());
        } else if (action == "abort") {
            require_empty_or_empty_object();
            const auto res = store.abort(id);
            response.send(200, "application/json", res.dump());
        } else {
            fail(409, "unknown v2 operation");
        }
    } catch (const std::exception& e) {
        fail(409, e.what());
    } catch (...) {
        fail(500, "internal error");
    }
    return true;
}

struct StateTransferV2UploadOptions {
    std::string handoff_url;  // accepts either .../admin/import-state or .../admin/import-state/v2
    std::string api_key;
    std::string identity;  // empty defaults to kDefaultStateTransferV2Identity
    std::optional<std::uint32_t> reserve_tokens;
    int timeout_s = 30;
    std::size_t chunk_bytes = static_cast<std::size_t>(StateTransferV2Store::kChunkMaxBytes);
    std::string transaction_id;  // optional 32-char lowercase hex id; auto-generated when empty
};

struct StateTransferV2UploadResult {
    std::string transaction_id;
    std::string sha256;
    std::size_t chunks_sent = 0;
    std::uint64_t bytes_sent = 0;
    serve::Json receipt;
};

// Reusable host C++ chunked v2 streaming uploader over a persistent HttpKeepAliveClient.
// Splits a serialized v1 attention state via plan_state_transfer_v1 and executes
// begin -> chunk* -> finalize -> validate -> commit against POST /admin/import-state/v2/<id>/*.
[[nodiscard]] inline StateTransferV2UploadResult upload_state_transfer_v2(
    std::span<const std::uint8_t> v1_bytes, const StateTransferV2UploadOptions& opts) {
    const auto plan = plan_state_transfer_v1(v1_bytes);
    const std::string full_sha = strix::model_content_identity_hex(strix::sha256_bytes_fast(std::as_bytes(v1_bytes)));
    const auto parsed = serve::parse_http_url(opts.handoff_url);
    const std::string host = parsed.host.find(':') == std::string::npos ? parsed.host : "[" + parsed.host + "]";
    const std::string origin = "http://" + host + ":" + parsed.port;

    std::string tx_id = opts.transaction_id;
    if (tx_id.empty()) {
        std::random_device rd;
        auto hex16 = [](std::uint64_t v) {
            char buf[17];
            std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
            return std::string(buf);
        };
        tx_id = hex16((std::uint64_t{rd()} << 32U) | rd()) + hex16((std::uint64_t{rd()} << 32U) | rd());
    }
    if (!StateTransferV2Store::is_valid_id(tx_id))
        throw std::invalid_argument("v2 transaction_id must be 32 lowercase hex digits");

    const std::string base_path = state_transfer_v2_base_path(parsed.path, tx_id);
    const std::string identity = opts.identity.empty() ? std::string(kDefaultStateTransferV2Identity) : opts.identity;
    const std::size_t chunk_max = std::clamp<std::size_t>(
        opts.chunk_bytes == 0U ? static_cast<std::size_t>(StateTransferV2Store::kChunkMaxBytes) : opts.chunk_bytes,
        1U, static_cast<std::size_t>(StateTransferV2Store::kChunkMaxBytes));

    serve::HttpKeepAliveClient client(origin, opts.timeout_s > 0 ? opts.timeout_s : 30);
    const auto post = [&](const std::string& action, std::string_view payload,
                          serve::HttpKeepAliveClient::Headers headers) -> serve::Json {
        if (!opts.api_key.empty()) headers.emplace_back("Authorization", "Bearer " + opts.api_key);
        const auto [status, body] = client.post(base_path + action, headers, payload);
        if (status != 200)
            throw std::runtime_error("v2 " + action + " HTTP " + std::to_string(status) + ": " + body.substr(0, 256));
        return serve::parse_json(body);
    };
    const auto post_json = [&](const std::string& action, const serve::Json& obj) -> serve::Json {
        const std::string dumped = obj.dump();
        return post(action, dumped, {{"Content-Type", "application/json"}});
    };

    bool begun = false;
    try {
        serve::Json manifest = serve::Json::object();
        manifest.set("position", serve::Json(static_cast<std::uint64_t>(plan.position)));
        manifest.set("identity", serve::Json(identity));
        if (opts.reserve_tokens) manifest.set("reserve_tokens", serve::Json(static_cast<std::uint64_t>(*opts.reserve_tokens)));
        serve::Json sections = serve::Json::array();
        std::vector<std::uint8_t> final_buf;
        for (const auto& sec : plan.sections) {
            serve::Json item = serve::Json::object();
            item.set("name", serve::Json(sec.name));
            item.set("bytes", serve::Json(sec.bytes));
            sections.push(std::move(item));
            if (sec.name == "final") final_buf.resize(static_cast<std::size_t>(sec.bytes));
        }
        manifest.set("sections", std::move(sections));
        begun = true;
        (void)post_json("begin", manifest);

        StateTransferV2UploadResult out;
        out.transaction_id = tx_id;
        out.sha256 = full_sha;

        auto send_section_range = [&](const std::string& name, std::uint64_t base_offset,
                                      std::span<const std::uint8_t> data) {
            for (std::size_t at = 0; at < data.size(); at += chunk_max) {
                const std::size_t len = std::min(chunk_max, data.size() - at);
                const auto piece = data.subspan(at, len);
                const std::string csha = strix::model_content_identity_hex(strix::sha256_bytes_fast(std::as_bytes(piece)));
                (void)post("chunk",
                           std::string_view(reinterpret_cast<const char*>(piece.data()), piece.size()),
                           {{"Content-Type", "application/octet-stream"},
                            {"X-State-Section", name},
                            {"X-State-Offset", std::to_string(base_offset + at)},
                            {"X-State-Sha256", csha}});
                ++out.chunks_sent;
                out.bytes_sent += len;
            }
        };

        serve::Json segments = serve::Json::array();
        for (const auto& sl : plan.slices) {
            serve::Json seg = serve::Json::object();
            seg.set("section", serve::Json(sl.section));
            seg.set("offset", serve::Json(sl.section_offset));
            seg.set("bytes", serve::Json(sl.bytes));
            segments.push(std::move(seg));
            const auto src = v1_bytes.subspan(static_cast<std::size_t>(sl.file_offset), static_cast<std::size_t>(sl.bytes));
            if (sl.section == "final") {
                std::memcpy(final_buf.data() + static_cast<std::size_t>(sl.section_offset), src.data(), src.size());
            } else {
                send_section_range(sl.section, sl.section_offset, src);
            }
        }
        if (!final_buf.empty()) send_section_range("final", 0U, final_buf);

        serve::Json assembly = serve::Json::object();
        assembly.set("sha256", serve::Json(full_sha));
        assembly.set("segments", std::move(segments));
        (void)post_json("finalize", assembly);

        const auto check_receipt = [&](const serve::Json& r) {
            const auto* got = r.find("sha256");
            const auto* pos = r.find("position");
            if (!got || !got->is_string() || got->as_string() != full_sha ||
                !pos || !pos->is_number() || static_cast<std::uint64_t>(pos->as_int()) != plan.position) {
                throw std::runtime_error("v2 receipt SHA/position differs");
            }
        };
        check_receipt(post_json("validate", serve::Json::object()));
        out.receipt = post_json("commit", serve::Json::object());
        check_receipt(out.receipt);
        const auto* committed = out.receipt.find("committed");
        if (!committed || !committed->is_bool() || !committed->as_bool())
            throw std::runtime_error("v2 commit not acknowledged");
        return out;
    } catch (...) {
        if (begun) {
            try {
                serve::HttpKeepAliveClient abort_client(origin, std::min(opts.timeout_s > 0 ? opts.timeout_s : 30, 5));
                serve::HttpKeepAliveClient::Headers hdrs{{"Content-Type", "application/json"}};
                if (!opts.api_key.empty()) hdrs.emplace_back("Authorization", "Bearer " + opts.api_key);
                (void)abort_client.post(base_path + "abort", hdrs, "{}");
            } catch (...) {}
        }
        throw;
    }
}

}  // namespace strix::ds41
