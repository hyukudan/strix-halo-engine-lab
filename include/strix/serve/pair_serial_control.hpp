#pragma once
// Shared two-rank serial serving control plane (PR-5.3).
//
// Host-only, backend-neutral, dependency-free (uses only standard library +
// strix/fnv.hpp, strix/pair/control_channel.hpp, strix/pair/lockstep.hpp,
// strix/pair/phase_handoff.hpp).
//
// Owns:
//   - RequestOp (`request`, `keepalive`, `shutdown`)
//   - RequestFrame (fixed 80-byte trivially copyable wire frame with lockstep
//     round/ack_round/rank, request_seq, op, route, prompt_len, window_width,
//     max_tokens, mtp, copy_max, prompt_hash, digest)
//   - DecodeControlWord (fixed 40-byte per-round decode control word carrying
//     continue/stop, pos, token, bad_flag)
//   - Minimal byte-transport callback interface (`SendFn`, `RecvFn`, `ByteTransport`)
//   - Strict validation helpers (magic, version, padding, lockstep, request_seq,
//     prompt_hash, digest)
//   - FollowerLoop handling `request` / `keepalive` (5 s idle heartbeat to prevent
//     the 120 s USB4 no-progress timeout) / `shutdown` and aborting cleanly on
//     any validation or transport error.
//
// Home: shared (host shared).
#include "strix/fnv.hpp"
#include "strix/pair/control_channel.hpp"
#include "strix/pair/lockstep.hpp"
#include "strix/pair/phase_handoff.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace strix::serve::pair_control {

using strix::pair::ControlChannel;
using strix::pair::ControlFrame;
using strix::pair::Lockstep;
using strix::pair::LockstepHeader;
using strix::pair::ProtocolError;
using strix::pair::kNoRound;

inline constexpr std::uint32_t kPairSerialMagic = 0x53525035U;    // "5PRS"
inline constexpr std::uint32_t kDecodeControlMagic = 0x44435035U; // "5PCD"
inline constexpr std::uint32_t kPairSerialVersion = 1U;

// USB4 transport no-progress timeout is 120 s; idle keepalive heartbeat runs every 5 s.
inline constexpr std::chrono::seconds kDefaultKeepaliveInterval{5};
inline constexpr std::chrono::seconds kUsb4NoProgressTimeout{120};

enum class RequestOp : std::uint8_t {
    request = 1,
    keepalive = 2,
    shutdown = 3,
};

struct RequestFrame {
    std::uint32_t magic = kPairSerialMagic;
    std::uint32_t version = kPairSerialVersion;
    std::uint64_t round = 0;
    std::uint64_t ack_round = kNoRound;
    std::uint64_t request_seq = 0;
    std::uint64_t prompt_len = 0;
    std::uint64_t prompt_hash = 0;
    std::uint64_t digest = 0;
    std::uint32_t rank = 0;
    std::uint32_t window_width = 0;
    std::uint32_t max_tokens = 0;
    std::uint32_t copy_max = 0;
    std::uint8_t op = static_cast<std::uint8_t>(RequestOp::request);
    std::uint8_t prefill = static_cast<std::uint8_t>(pair::handoff::Prefill::solo);
    std::uint8_t decode = static_cast<std::uint8_t>(pair::handoff::Decode::solo);
    std::uint8_t shared_weights = 0;
    std::uint8_t drafter = 0;
    std::uint8_t mtp = 0;
    std::uint8_t reserved[2] = {0, 0};

    [[nodiscard]] pair::handoff::Route route() const noexcept {
        return pair::handoff::Route{
            static_cast<pair::handoff::Prefill>(prefill),
            static_cast<pair::handoff::Decode>(decode),
            shared_weights != 0U,
            drafter != 0U,
        };
    }

    void set_route(const pair::handoff::Route& r) noexcept {
        prefill = static_cast<std::uint8_t>(r.prefill);
        decode = static_cast<std::uint8_t>(r.decode);
        shared_weights = r.shared_weights ? 1U : 0U;
        drafter = r.drafter ? 1U : 0U;
    }

    [[nodiscard]] RequestOp op_kind() const noexcept {
        return static_cast<RequestOp>(op);
    }
};

static_assert(sizeof(RequestFrame) == 80, "RequestFrame must be tightly packed 80 bytes");
static_assert(std::is_trivially_copyable_v<RequestFrame>);

struct DecodeControlWord {
    std::uint32_t magic = kDecodeControlMagic;
    std::uint32_t version = kPairSerialVersion;
    std::uint64_t round = 0;
    std::uint64_t request_seq = 0;
    std::int32_t pos = 0;
    std::int32_t token = 0;
    std::uint8_t cont = 1;     // 1 = continue decoding, 0 = stop/cancel on this round
    std::uint8_t bad_flag = 0; // 1 = non-finite logits detected on peer; fail pair together
    std::uint8_t reserved[6] = {0, 0, 0, 0, 0, 0};

    [[nodiscard]] bool should_continue() const noexcept { return cont != 0U && bad_flag == 0U; }
    [[nodiscard]] bool is_bad() const noexcept { return bad_flag != 0U; }
};

static_assert(sizeof(DecodeControlWord) == 40, "DecodeControlWord must be tightly packed 40 bytes");
static_assert(std::is_trivially_copyable_v<DecodeControlWord>);

using SendFn = std::function<void(std::span<const std::byte>)>;
using RecvFn = std::function<void(std::span<std::byte>)>;

struct ByteTransport {
    SendFn send;
    RecvFn recv;

    void require_valid() const {
        if (!send || !recv) throw ProtocolError("pair_serial_control: incomplete byte transport");
    }
};

[[nodiscard]] inline std::uint64_t hash_prompt_ids(std::span<const std::int32_t> prompt_ids) noexcept {
    std::uint64_t h = host_fnv::field(host_fnv::offset64, "STRIX_PAIR_PROMPT_V1");
    h = host_fnv::word(h, static_cast<std::uint64_t>(prompt_ids.size()));
    for (const std::int32_t id : prompt_ids) {
        h = host_fnv::word(h, static_cast<std::uint32_t>(id));
    }
    return h;
}

[[nodiscard]] inline std::uint64_t compute_request_digest(const RequestFrame& f) noexcept {
    std::uint64_t h = host_fnv::field(host_fnv::offset64, "STRIX_PAIR_SERIAL_REQ_V1");
    h = host_fnv::word(h, static_cast<std::uint64_t>(f.magic));
    h = host_fnv::word(h, static_cast<std::uint64_t>(f.version));
    h = host_fnv::word(h, f.request_seq);
    h = host_fnv::byte(h, f.op);
    h = host_fnv::byte(h, f.prefill);
    h = host_fnv::byte(h, f.decode);
    h = host_fnv::byte(h, f.shared_weights);
    h = host_fnv::byte(h, f.drafter);
    h = host_fnv::word(h, f.prompt_len);
    h = host_fnv::word(h, static_cast<std::uint64_t>(f.window_width));
    h = host_fnv::word(h, static_cast<std::uint64_t>(f.max_tokens));
    h = host_fnv::byte(h, f.mtp);
    h = host_fnv::word(h, static_cast<std::uint64_t>(f.copy_max));
    h = host_fnv::word(h, f.prompt_hash);
    return h;
}

inline void validate_request_op(std::uint8_t op) {
    switch (static_cast<RequestOp>(op)) {
        case RequestOp::request:
        case RequestOp::keepalive:
        case RequestOp::shutdown:
            return;
        default:
            throw ProtocolError("pair_serial_control: unknown RequestOp " + std::to_string(op));
    }
}

inline void validate_request_bools(const RequestFrame& f) {
    if (f.shared_weights > 1U || f.drafter > 1U || f.mtp > 1U) {
        throw ProtocolError("pair_serial_control: non-boolean flag in RequestFrame");
    }
    if (f.prefill > static_cast<std::uint8_t>(pair::handoff::Prefill::stages) ||
        f.decode > static_cast<std::uint8_t>(pair::handoff::Decode::tensor)) {
        throw ProtocolError("pair_serial_control: invalid route enum in RequestFrame");
    }
    if (f.reserved[0] != 0U || f.reserved[1] != 0U) {
        throw ProtocolError("pair_serial_control: non-zero reserved bytes in RequestFrame");
    }
}

inline void validate_request_frame(const RequestFrame& f, Lockstep& lock, std::uint64_t expected_digest) {
    pair::check_control_magic(kPairSerialMagic, f.magic);
    pair::check_control_version(kPairSerialVersion, f.version);
    validate_request_op(f.op);
    validate_request_bools(f);
    lock.check(ControlChannel::header(f));
    if (f.digest != expected_digest) {
        throw ProtocolError("pair_serial_control: request frame digest mismatch");
    }
}

inline void validate_request_frame(const RequestFrame& f, Lockstep& lock) {
    validate_request_frame(f, lock, compute_request_digest(f));
}

inline void validate_request_seq(std::uint64_t prev_seq, bool has_prev, std::uint64_t next_seq) {
    if (has_prev && next_seq <= prev_seq) {
        throw ProtocolError("pair_serial_control: non-monotonic request_seq " + std::to_string(next_seq) +
                            " after " + std::to_string(prev_seq));
    }
}

inline void validate_decode_control_word(const DecodeControlWord& w, std::uint64_t expected_round,
                                         std::uint64_t expected_seq) {
    pair::check_control_magic(kDecodeControlMagic, w.magic);
    pair::check_control_version(kPairSerialVersion, w.version);
    if (w.round != expected_round) {
        throw ProtocolError("pair_serial_control: decode control round " + std::to_string(w.round) +
                            ", expected " + std::to_string(expected_round));
    }
    if (w.request_seq != expected_seq) {
        throw ProtocolError("pair_serial_control: decode control request_seq " + std::to_string(w.request_seq) +
                            ", expected " + std::to_string(expected_seq));
    }
    if (w.cont > 1U || w.bad_flag > 1U) {
        throw ProtocolError("pair_serial_control: non-boolean flag in DecodeControlWord");
    }
    for (const std::uint8_t b : w.reserved) {
        if (b != 0U) throw ProtocolError("pair_serial_control: non-zero reserved bytes in DecodeControlWord");
    }
}

// --- Wire send/recv helpers ---

inline void send_request_frame(const ByteTransport& tx, const RequestFrame& frame) {
    tx.require_valid();
    const auto block = ControlFrame<sizeof(RequestFrame)>::encode<sizeof(RequestFrame)>(frame);
    tx.send(std::span<const std::byte>(block));
}

[[nodiscard]] inline RequestFrame recv_request_frame(const ByteTransport& tx) {
    tx.require_valid();
    ControlFrame<sizeof(RequestFrame)>::Block block{};
    tx.recv(std::span<std::byte>(block));
    return ControlFrame<sizeof(RequestFrame)>::decode<RequestFrame>(block);
}

inline void send_prompt_ids(const ByteTransport& tx, std::span<const std::int32_t> prompt_ids) {
    tx.require_valid();
    if (prompt_ids.empty()) return;
    tx.send(std::as_bytes(prompt_ids));
}

[[nodiscard]] inline std::vector<std::int32_t> recv_prompt_ids(const ByteTransport& tx, std::size_t count) {
    tx.require_valid();
    if (count == 0U) return {};
    if (count > (std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t))) {
        throw ProtocolError("pair_serial_control: prompt_len overflows byte count");
    }
    std::vector<std::int32_t> ids(count);
    tx.recv(std::as_writable_bytes(std::span<std::int32_t>(ids)));
    return ids;
}

inline void send_digest(const ByteTransport& tx, std::uint64_t digest_value) {
    tx.require_valid();
    std::array<std::byte, sizeof(std::uint64_t)> bytes{};
    pair::put_control_le(bytes, 0, digest_value);
    tx.send(bytes);
}

[[nodiscard]] inline std::uint64_t recv_digest(const ByteTransport& tx) {
    tx.require_valid();
    std::array<std::byte, sizeof(std::uint64_t)> bytes{};
    tx.recv(bytes);
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        value |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(bytes[i])) << (i * 8U);
    }
    return value;
}

[[nodiscard]] inline std::uint64_t exchange_digest(const ByteTransport& tx, std::uint64_t local_digest,
                                                   std::uint32_t rank) {
    if (rank == 0U) {
        send_digest(tx, local_digest);
        return recv_digest(tx);
    }
    const std::uint64_t peer = recv_digest(tx);
    send_digest(tx, local_digest);
    return peer;
}

inline void send_decode_control(const ByteTransport& tx, const DecodeControlWord& word) {
    tx.require_valid();
    const auto block = ControlFrame<sizeof(DecodeControlWord)>::encode<sizeof(DecodeControlWord)>(word);
    tx.send(std::span<const std::byte>(block));
}

[[nodiscard]] inline DecodeControlWord recv_decode_control(const ByteTransport& tx) {
    tx.require_valid();
    ControlFrame<sizeof(DecodeControlWord)>::Block block{};
    tx.recv(std::span<std::byte>(block));
    return ControlFrame<sizeof(DecodeControlWord)>::decode<DecodeControlWord>(block);
}

// --- Frame builders ---

[[nodiscard]] inline RequestFrame make_request_frame(const Lockstep& lock, std::uint64_t request_seq,
                                                     const pair::handoff::Route& route,
                                                     std::span<const std::int32_t> prompt_ids,
                                                     std::uint32_t window_width, std::uint32_t max_tokens,
                                                     bool mtp, std::uint32_t copy_max) {
    RequestFrame f;
    ControlChannel::stamp(f, lock.header());
    f.op = static_cast<std::uint8_t>(RequestOp::request);
    f.request_seq = request_seq;
    f.set_route(route);
    f.prompt_len = static_cast<std::uint64_t>(prompt_ids.size());
    f.window_width = window_width;
    f.max_tokens = max_tokens;
    f.mtp = mtp ? 1U : 0U;
    f.copy_max = copy_max;
    f.prompt_hash = hash_prompt_ids(prompt_ids);
    f.digest = compute_request_digest(f);
    return f;
}

[[nodiscard]] inline RequestFrame make_keepalive_frame(const Lockstep& lock, std::uint64_t request_seq) {
    RequestFrame f;
    ControlChannel::stamp(f, lock.header());
    f.op = static_cast<std::uint8_t>(RequestOp::keepalive);
    f.request_seq = request_seq;
    f.digest = compute_request_digest(f);
    return f;
}

[[nodiscard]] inline RequestFrame make_shutdown_frame(const Lockstep& lock, std::uint64_t request_seq) {
    RequestFrame f;
    ControlChannel::stamp(f, lock.header());
    f.op = static_cast<std::uint8_t>(RequestOp::shutdown);
    f.request_seq = request_seq;
    f.digest = compute_request_digest(f);
    return f;
}

// --- Leader-side convenience helpers ---

inline void send_keepalive(const ByteTransport& tx, Lockstep& lock, std::uint64_t seq) {
    const RequestFrame out = make_keepalive_frame(lock, seq);
    send_request_frame(tx, out);
    const RequestFrame ack = recv_request_frame(tx);
    validate_request_frame(ack, lock);
    if (ack.op_kind() != RequestOp::keepalive || ack.request_seq != seq) {
        throw ProtocolError("pair_serial_control: unexpected keepalive ack");
    }
    lock.accept(ControlChannel::header(ack));
}

inline void send_shutdown(const ByteTransport& tx, Lockstep& lock, std::uint64_t seq) {
    const RequestFrame out = make_shutdown_frame(lock, seq);
    send_request_frame(tx, out);
    const RequestFrame ack = recv_request_frame(tx);
    validate_request_frame(ack, lock);
    if (ack.op_kind() != RequestOp::shutdown || ack.request_seq != seq) {
        throw ProtocolError("pair_serial_control: unexpected shutdown ack");
    }
    lock.accept(ControlChannel::header(ack));
}

// --- Follower loop (rank 1) ---

enum class FollowerExit : std::uint8_t {
    shutdown = 0,
    aborted = 1,
};

struct FollowerResult {
    FollowerExit exit = FollowerExit::shutdown;
    std::uint64_t requests_handled = 0;
    std::uint64_t keepalives_handled = 0;
    std::string error;
};

struct FollowerCallbacks {
    // Validates/recomputes local digest for an incoming request and returns the
    // local digest to exchange with rank 0 (may throw ProtocolError to abort).
    std::function<std::uint64_t(const RequestFrame&, std::span<const std::int32_t>)> verify_request;
    // Executes the agreed request on rank 1 after digest exchange succeeds.
    std::function<void(const RequestFrame&, std::span<const std::int32_t>)> run_request;
    // Optional heartbeat hook for keepalive frames.
    std::function<void(std::uint64_t seq)> on_keepalive;
    // Optional shutdown hook before exiting cleanly.
    std::function<void()> on_shutdown;
    // Optional abort hook invoked on any validation/transport error.
    std::function<void(const std::string& reason)> on_abort;
};

class FollowerLoop {
public:
    FollowerLoop(ByteTransport transport, Lockstep lock, FollowerCallbacks callbacks)
        : tx_(std::move(transport)), lock_(lock), cb_(std::move(callbacks)) {}

    [[nodiscard]] FollowerResult run() {
        FollowerResult result;
        bool has_prev_request_seq = false;
        std::uint64_t last_request_seq = 0;

        try {
            tx_.require_valid();
            for (;;) {
                const RequestFrame frame = recv_request_frame(tx_);
                validate_request_frame(frame, lock_);

                const RequestOp op = frame.op_kind();
                if (op == RequestOp::keepalive) {
                    const RequestFrame ack = make_keepalive_frame(lock_, frame.request_seq);
                    send_request_frame(tx_, ack);
                    lock_.accept(ControlChannel::header(frame));
                    ++result.keepalives_handled;
                    if (cb_.on_keepalive) cb_.on_keepalive(frame.request_seq);
                    continue;
                }

                if (op == RequestOp::shutdown) {
                    const RequestFrame ack = make_shutdown_frame(lock_, frame.request_seq);
                    send_request_frame(tx_, ack);
                    lock_.accept(ControlChannel::header(frame));
                    if (cb_.on_shutdown) cb_.on_shutdown();
                    result.exit = FollowerExit::shutdown;
                    return result;
                }

                // RequestOp::request
                validate_request_seq(last_request_seq, has_prev_request_seq, frame.request_seq);
                const std::vector<std::int32_t> prompt_ids =
                    recv_prompt_ids(tx_, static_cast<std::size_t>(frame.prompt_len));
                const std::uint64_t actual_prompt_hash = hash_prompt_ids(prompt_ids);
                if (actual_prompt_hash != frame.prompt_hash) {
                    throw ProtocolError("pair_serial_control: prompt hash mismatch");
                }

                const std::uint64_t local_digest =
                    cb_.verify_request ? cb_.verify_request(frame, prompt_ids) : compute_request_digest(frame);
                const std::uint64_t peer_digest = exchange_digest(tx_, local_digest, lock_.rank());
                if (peer_digest != local_digest) {
                    throw ProtocolError("pair_serial_control: handoff digest mismatch");
                }

                lock_.accept(ControlChannel::header(frame));
                has_prev_request_seq = true;
                last_request_seq = frame.request_seq;
                ++result.requests_handled;

                if (cb_.run_request) {
                    cb_.run_request(frame, prompt_ids);
                }
            }
        } catch (const std::exception& e) {
            result.exit = FollowerExit::aborted;
            result.error = e.what();
            if (cb_.on_abort) {
                try { cb_.on_abort(result.error); } catch (...) {}
            }
            return result;
        } catch (...) {
            result.exit = FollowerExit::aborted;
            result.error = "pair_serial_control: unknown follower failure";
            if (cb_.on_abort) {
                try { cb_.on_abort(result.error); } catch (...) {}
            }
            return result;
        }
    }

    [[nodiscard]] const Lockstep& lockstep() const noexcept { return lock_; }

private:
    ByteTransport tx_;
    Lockstep lock_;
    FollowerCallbacks cb_;
};

} // namespace strix::serve::pair_control
