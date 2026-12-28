#include "strix/pair/prefill_decode.hpp"
#include "strix/pair/state_decls.hpp"

#include <cmath>
#include <condition_variable>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>

namespace {
namespace pd = strix::pair::prefill_decode;
namespace state = strix::pair::state;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Mailboxes {
    std::mutex mutex;
    std::condition_variable cv;
    std::array<std::vector<std::byte>, 2> queue;
    bool closed = false;
};

class End final : public strix::dist::Transport {
public:
    End(Mailboxes& boxes, std::size_t rank, std::size_t corrupt_size = 0)
        : boxes_(boxes), rank_(rank), corrupt_size_(corrupt_size) {}
    void send(std::span<const std::byte> bytes) override {
        std::unique_lock lock(boxes_.mutex);
        auto& pending = boxes_.queue[rank_];
        boxes_.cv.wait(lock, [&] { return boxes_.closed || pending.empty(); });
        require(!boxes_.closed, "loopback closed during send");
        pending.assign(bytes.begin(), bytes.end());
        if (pending.size() == corrupt_size_) {
            pending.front() ^= std::byte{1};
            corrupt_size_ = 0;
        }
        boxes_.cv.notify_all();
    }
    void receive(std::span<std::byte> bytes) override {
        std::unique_lock lock(boxes_.mutex);
        auto& pending = boxes_.queue[1U - rank_];
        boxes_.cv.wait(lock, [&] { return boxes_.closed || !pending.empty(); });
        require(!boxes_.closed && pending.size() == bytes.size(), "loopback closed or message size mismatch");
        std::ranges::copy(pending, bytes.begin());
        pending.clear();
        boxes_.cv.notify_all();
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override { send(out); receive(in); }
    [[nodiscard]] std::string name() const override { return "loopback"; }
    [[nodiscard]] bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string&) noexcept override {
        std::lock_guard lock(boxes_.mutex);
        boxes_.closed = true;
        boxes_.cv.notify_all();
    }

private:
    Mailboxes& boxes_;
    std::size_t rank_;
    std::size_t corrupt_size_;
};

constexpr std::array<state::Piece, 4> pieces{{
    {"kv", 0, state::Owner::stage, state::Extent::rows, 2, 2, 1, 2, 1, 0, ""},
    {"pooled", 1, state::Owner::shared, state::Extent::rows, 1, 1, 2, 1, 2, 1, ""},
    {"carry", 2, state::Owner::per_rank, state::Extent::fixed, 18, 1, 0, 1, 1, 0, ""},
    {"rewritten", 3, state::Owner::shared, state::Extent::rows, 1, 1, 0, 1, 1, 0, ""},
}};
constexpr state::Family whole{"synthetic", "N", pieces, 1};
constexpr std::array<std::uint64_t, 3> windows{3, 6, 9};
constexpr std::array<std::size_t, 2> early{0, 1};
constexpr pd::Request kRequest{42, {3, 6, 9}};

unsigned char native_byte(std::size_t piece, std::uint32_t layer, std::uint64_t offset, std::uint64_t frontier) {
    const auto revision = piece < 2U ? 0U : frontier;
    return static_cast<unsigned char>(1U + 17U * piece + 5U * layer + 3U * offset + revision);
}

using Image = std::map<std::pair<std::size_t, std::uint32_t>, std::vector<std::byte>>;
constexpr std::array<std::byte, 4> logits{std::byte{1}, std::byte{27}, std::byte{12}, std::byte{18}};

Image reference() {
    Image native;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        const auto& p = pieces[i];
        for (std::uint32_t i_layer = 0; i_layer < p.layers; ++i_layer) {
            const auto layer = p.layer0 + i_layer * p.layer_stride;
            auto& data = native[{i, layer}];
            data.resize(static_cast<std::size_t>(state::piece_bytes(p, 0, windows.back())));
            for (std::size_t b = 0; b < data.size(); ++b) data[b] = std::byte{native_byte(i, layer, b, windows.back())};
        }
    }
    return native;
}

std::vector<unsigned> continue_decode(const Image& image, std::span<const std::byte> first_logits) {
    const auto best = std::ranges::max_element(first_logits);
    unsigned next = static_cast<unsigned>(best - first_logits.begin());
    std::vector<unsigned> out{next};
    for (const auto& entry : image) {
        for (const auto byte : entry.second) next = (next * 17U + std::to_integer<unsigned>(byte)) % 101U;
        out.push_back(next);
    }
    return out;
}

enum class Fault { none, request_fault, layout, crc, producer, restore, publish };

void loopback(Fault fault) {
    const pd::Plan producer(whole, windows, early, logits.size(), 13);
    const pd::Plan decoder(whole, windows, early, logits.size(), fault == Fault::layout ? 12 : 13);
    const auto native = reference();
    Image staged = native;
    for (auto& entry : staged) std::ranges::fill(entry.second, std::byte{0});
    Mailboxes boxes;
    End source(boxes, 0, fault == Fault::crc ? producer.frames().front().bytes : 0U), dest(boxes, 1);
    std::mutex progress_mutex;
    std::condition_variable progress_cv;
    bool streamed = false;
    std::vector<unsigned> ids;
    std::exception_ptr send_error, receive_error;
    unsigned windows_run = 0, commits = 0;
    std::thread consumer([&] {
        try {
            auto remote = kRequest;
            if (fault == Fault::request_fault) ++remote.id;
            pd::receive(dest, decoder, remote, [&](const pd::Range& r, std::span<const std::byte> data) {
                require(commits == 0, "restore after publication");
                if (fault == Fault::restore) throw std::runtime_error("injected restore failure");
                auto bytes = std::span(staged.at({r.piece, r.layer})).subspan(static_cast<std::size_t>(r.offset), r.bytes);
                require(std::ranges::all_of(bytes, [](auto b) { return b == std::byte{0}; }), "overlapping restore");
                std::ranges::copy(data, bytes.begin());
                if (r.piece == 0U) {
                    std::lock_guard lock(progress_mutex);
                    streamed = true;
                    progress_cv.notify_all();
                }
            }, [&](std::span<const std::byte> continuation) {
                if (fault == Fault::publish) throw std::runtime_error("injected commit refusal");
                require(staged == native, "published bytes differ from serial native state");
                require(std::ranges::equal(continuation, logits), "prompt logits differ");
                ids = continue_decode(staged, continuation);
                ++commits;
            });
        } catch (...) {
            receive_error = std::current_exception();
        }
    });
    try {
        std::uint64_t frontier = 0;
        pd::send(source, producer, kRequest, [&](std::uint64_t end) {
            ++windows_run;
            frontier = end;
            if (end == windows[1] && fault == Fault::none) {
                std::unique_lock lock(progress_mutex);
                require(progress_cv.wait_for(lock, std::chrono::seconds(3), [&] { return streamed; }),
                        "early KV did not reach decode before the next prefill window");
            }
            if (end == windows[1] && fault == Fault::producer) throw std::runtime_error("injected partial prefill");
        }, [&](const pd::Range& r, std::span<std::byte> data) {
            require(r.piece < 2U || frontier == windows.back(), "mutable state published before final frontier");
            for (std::size_t b = 0; b < data.size(); ++b)
                data[b] = std::byte{native_byte(r.piece, r.layer, r.offset + b, frontier)};
        }, [&](std::span<std::byte> continuation) { std::ranges::copy(logits, continuation.begin()); });
    } catch (...) {
        send_error = std::current_exception();
    }
    consumer.join();
    if (fault == Fault::none) {
        if (send_error) std::rethrow_exception(send_error);
        if (receive_error) std::rethrow_exception(receive_error);
        require(commits == 1 && windows_run == windows.size() && ids == continue_decode(native, logits),
                "resumed tokens differ from serial decode");
    } else {
        require(send_error && receive_error && commits == 0 && ids.empty(), "failed transfer became visible or blocked peer");
        if (fault == Fault::request_fault || fault == Fault::layout)
            require(windows_run == 0, "mismatched transaction reached prefill");
        if (fault == Fault::crc) require(!streamed, "unchecked bytes reached the private slot");
    }
}

void plan_and_budget() {
    const pd::Plan plan(whole, windows, early, logits.size(), 13);
    const strix::dist::LinkCost link{35.0, 1.0 / 3500.0, 0.0};
    constexpr std::array timings{5000.0, 5000.0, 5000.0};
    const auto price = pd::budget(plan, link, timings);
    const auto admitted = pd::budget(plan, link, timings, true);
    require(admitted.payload_bytes == price.payload_bytes &&
            std::abs(admitted.wire_us - price.wire_us - link.exchange_us(16U)) < 1e-8,
            "landing control is priced separately from state bytes");
    const pd::Plan deferred(whole, windows, {}, logits.size(), 13);
    const auto stop_and_send = pd::budget(deferred, link, timings);
    require(price.payload_bytes == 71 && stop_and_send.payload_bytes == price.payload_bytes &&
            price.extra_us < stop_and_send.extra_us && price.wire_requests_per_s > 0.0, "unexpected timing or traffic");
    const pd::Plan one_window(whole, std::span(windows).last(1), early, logits.size(), 13);
    constexpr std::array single_time{15'000.0};
    const auto one = pd::budget(one_window, link, single_time);
    require(std::abs(one.wire_us - one.extra_us) < 1e-8, "one window cannot overlap state transfer");

    constexpr std::array<std::uint64_t, 2> qwen_windows{30'720, 32'768};
    constexpr std::array<std::size_t, 4> qwen_rows{0, 1, 9, 10};
    const pd::Plan qwen(state::decl::qwen_single, qwen_windows, qwen_rows, logits.size());
    const auto price_qwen = pd::budget(qwen, link, std::span(timings).first(2));
    require(price_qwen.payload_bytes == 1'097'864'980U && qwen.first_frame(1) > 0, "Qwen whole-model state budget drift");

    const auto refuses = [](auto&& make) {
        try { make(); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("invalid plan or link admitted");
    };
    state::Family zero_world = whole;
    zero_world.world = 0;
    refuses([&] { (void)pd::Plan(zero_world, windows, {}, 4); });
    const pd::Plan qwen_pair_plan(state::decl::qwen_pair, qwen_windows, qwen_rows, logits.size());
    require(qwen_pair_plan.world() == 2U && qwen_pair_plan.hash() != qwen.hash(),
            "world > 1 (2x Strix) is admitted and distinguished in wire identity");
    constexpr std::array<std::size_t, 1> fixed{2};
    refuses([&] { (void)pd::Plan(whole, windows, fixed, 4); });
    constexpr std::array<std::uint64_t, 2> reversed{9, 3};
    refuses([&] { (void)pd::Plan(whole, reversed, early, 4); });
    refuses([&] { (void)pd::budget(plan, {}, timings); });
}

void multi_world_and_piece_compatibility() {
    // Backward-compatible default-initialized Piece values.
    constexpr state::Piece def_piece{};
    require(def_piece.dtype == state::Dtype::unspecified && def_piece.layout == state::Layout::unspecified &&
                def_piece.numeric_identity == 0U,
            "default-initialized Piece metadata must be unspecified/0");
    require(pieces[0].dtype == state::Dtype::unspecified && pieces[0].layout == state::Layout::unspecified &&
                pieces[0].numeric_identity == 0U,
            "legacy 11-field aggregate Piece initializer must default new metadata");
    require(bool(pd::check_piece_compatibility(pieces, pieces)), "default pieces are compatible");
    require(bool(pd::check_family_compatibility(whole, whole)), "default family is compatible");

    // world = 2 (e.g. 2x Strix) with matching explicit CUDA/HIP wire contract.
    std::array<state::Piece, 4> sender_pieces = pieces;
    sender_pieces[0].dtype = state::Dtype::bf16;
    sender_pieces[0].layout = state::Layout::row_major;
    sender_pieces[0].numeric_identity = 0xC0DA0001ULL;
    std::array<state::Piece, 4> receiver_pieces = sender_pieces;

    state::Family sender_fam = whole;
    sender_fam.world = 2;
    sender_fam.pieces = sender_pieces;
    state::Family receiver_fam = sender_fam;
    receiver_fam.pieces = receiver_pieces;

    require(bool(pd::check_family_compatibility(sender_fam, receiver_fam)),
            "matching world=2 families with identical piece metadata must be compatible");

    // End-to-end loopback with world = 2 and matching metadata commits cleanly.
    {
        const pd::Plan p_send(sender_fam, windows, early, logits.size(), 13);
        const pd::Plan p_recv(receiver_fam, windows, early, logits.size(), 13);
        require(p_send.world() == 2U && p_recv.world() == 2U && p_send.hash() == p_recv.hash(),
                "matching world=2 plans must agree on hash");
        Mailboxes boxes;
        End src(boxes, 0U), dst(boxes, 1U);
        std::array<pd::TransferResult, 2> results{};
        std::array<std::exception_ptr, 2> errors{};
        {
            std::jthread consumer([&] {
                try {
                    results[1] = pd::receive(dst, p_recv, kRequest, [](const auto&, auto) {},
                                             [](auto cont) { require(std::ranges::equal(cont, logits), "world=2 logits"); });
                } catch (...) { errors[1] = std::current_exception(); }
            });
            std::jthread producer([&] {
                try {
                    results[0] = pd::send(src, p_send, kRequest, [](auto) {},
                                          [](const auto&, auto out) { std::ranges::fill(out, std::byte{0}); },
                                          [](auto cont) { std::ranges::copy(logits, cont.begin()); });
                } catch (...) { errors[0] = std::current_exception(); }
            });
        }
        for (const auto& e : errors) if (e) std::rethrow_exception(e);
        require(results == std::array{pd::TransferResult::committed, pd::TransferResult::committed},
                "world=2 matching transfer must commit");
    }

    // Helper: verifies both check_family_compatibility fails closed with expected substring AND wire handshake rejects.
    const auto expect_mismatch = [&](const state::Family& s_fam, const state::Family& r_fam,
                                     std::string_view expected_diag, const char* what) {
        const auto compat = pd::check_family_compatibility(s_fam, r_fam);
        require(!compat && compat.reason.find(expected_diag) != std::string::npos, what);
        if (s_fam.world > 0U && r_fam.world > 0U) {
            const pd::Plan p_send(s_fam, windows, early, logits.size(), 13);
            const pd::Plan p_recv(r_fam, windows, early, logits.size(), 13);
            require(p_send.hash() != p_recv.hash(), what);
            Mailboxes boxes;
            End src(boxes, 0U), dst(boxes, 1U);
            std::exception_ptr e0, e1;
            unsigned windows_run = 0;
            {
                std::jthread consumer([&] {
                    try {
                        (void)pd::receive(dst, p_recv, kRequest, [](const auto&, auto) {}, [](auto) {});
                    } catch (...) { e1 = std::current_exception(); }
                });
                std::jthread producer([&] {
                    try {
                        (void)pd::send(src, p_send, kRequest, [&](auto) { ++windows_run; },
                                       [](const auto&, auto) {}, [](auto) {});
                    } catch (...) { e0 = std::current_exception(); }
                });
            }
            require(e0 && e1 && windows_run == 0U, "mismatched wire contract must fail closed before prefill");
        }
    };

    // World == 0 rejected by compatibility check.
    {
        auto bad = receiver_fam;
        bad.world = 0;
        const auto compat = pd::check_family_compatibility(sender_fam, bad);
        require(!compat && compat.reason.find("invalid world size") != std::string::npos, "world=0 must fail closed");
    }
    // World mismatch (world = 2 vs world = 1).
    {
        auto bad = receiver_fam;
        bad.world = 1;
        expect_mismatch(sender_fam, bad, "world mismatch", "world mismatch must fail closed");
    }
    // Bytes mismatch.
    {
        auto bad_pieces = receiver_pieces;
        bad_pieces[0].bytes = 4;
        auto bad = receiver_fam;
        bad.pieces = bad_pieces;
        expect_mismatch(sender_fam, bad, "bytes mismatch", "bytes mismatch must fail closed");
    }
    // Dtype mismatch: BF16 vs FP8.
    {
        auto bad_pieces = receiver_pieces;
        bad_pieces[0].dtype = state::Dtype::fp8_e4m3;
        auto bad = receiver_fam;
        bad.pieces = bad_pieces;
        expect_mismatch(sender_fam, bad, "dtype mismatch", "BF16 vs FP8 dtype mismatch must fail closed");
    }
    // Dtype mismatch: specified vs unspecified.
    {
        auto bad_pieces = receiver_pieces;
        bad_pieces[0].dtype = state::Dtype::unspecified;
        auto bad = receiver_fam;
        bad.pieces = bad_pieces;
        expect_mismatch(sender_fam, bad, "dtype mismatch", "specified vs unspecified dtype must fail closed");
    }
    // Layout mismatch: row_major vs paged.
    {
        auto bad_pieces = receiver_pieces;
        bad_pieces[0].layout = state::Layout::paged;
        auto bad = receiver_fam;
        bad.pieces = bad_pieces;
        expect_mismatch(sender_fam, bad, "layout mismatch", "row_major vs paged layout mismatch must fail closed");
    }
    // Numeric identity mismatch: CUDA vs HIP.
    {
        auto bad_pieces = receiver_pieces;
        bad_pieces[0].numeric_identity = 0xB1050002ULL;
        auto bad = receiver_fam;
        bad.pieces = bad_pieces;
        expect_mismatch(sender_fam, bad, "numeric_identity mismatch",
                        "CUDA vs HIP numeric_identity mismatch must fail closed");
    }
    // Numeric identity mismatch: specified vs unspecified (0).
    {
        auto bad_pieces = receiver_pieces;
        bad_pieces[0].numeric_identity = 0U;
        auto bad = receiver_fam;
        bad.pieces = bad_pieces;
        expect_mismatch(sender_fam, bad, "numeric_identity mismatch",
                        "specified vs unspecified numeric_identity must fail closed");
    }
    // Piece count mismatch.
    {
        auto bad = receiver_fam;
        bad.pieces = std::span(receiver_pieces).first(3);
        const auto compat = pd::check_family_compatibility(sender_fam, bad);
        require(!compat && compat.reason.find("piece count mismatch") != std::string::npos,
                "piece count mismatch must fail closed");
    }
}

void landing_pause_and_retry() {
    const pd::Plan plan(whole, windows, early, logits.size(), 13);
    auto incoming = kRequest;
    incoming.lookahead_rows = 5U;
    Mailboxes boxes;
    End producer(boxes, 0U), decoder(boxes, 1U);
    std::array<pd::TransferResult, 2> sent{}, received{};
    std::array<std::exception_ptr, 2> errors{};
    unsigned windows_run = 0U, reservations = 0U;
    std::shared_ptr<void> publication;
    {
        std::jthread consumer([&] {
            try {
                for (auto& result : received) {
                    result = pd::receive(decoder, plan, incoming, [](const auto&, auto) {},
                        [&](auto continuation, std::shared_ptr<void> landing) {
                            require(std::ranges::equal(continuation, logits) && landing, "publish requires the intact lease");
                            publication = std::move(landing);
                        }, {}, [&](std::uint64_t rows) -> std::shared_ptr<void> {
                            require(rows == windows.back() + 5U, "landing includes lookahead");
                            if (++reservations == 1U) return {};
                            return std::make_shared<std::uint64_t>(rows);
                        });
                }
            } catch (...) { errors[1] = std::current_exception(); }
        });
        std::jthread source([&] {
            try {
                for (auto& result : sent) {
                    result = pd::send(producer, plan, incoming, [&](auto) { ++windows_run; },
                        [](const auto&, auto bytes) { std::ranges::fill(bytes, std::byte{0}); },
                        [&](auto continuation) { std::ranges::copy(logits, continuation.begin()); });
                }
            } catch (...) { errors[0] = std::current_exception(); }
        });
    }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    require(sent == received && sent == std::array{pd::TransferResult::retry, pd::TransferResult::committed} &&
            windows_run == windows.size() && publication, "refusal pauses work and lets the same request retry");
}

// Link providing agreed crc_elided(): prefill_decode::open_pipe must honor crc_elided() over verifies_delivery(), so a
// link whose host transport verifies delivery but whose negotiated link agreement kept seam CRC (crc_elided() == false)
// still detects a corrupted payload byte.
void negotiated_crc_elided_honored() {
    struct AgreedLink {
        End& inner;
        bool elided = false;
        void send(std::span<const std::byte> b) { inner.send(b); }
        void receive(std::span<std::byte> b) { inner.receive(b); }
        void exchange(std::span<const std::byte> out, std::span<std::byte> in) { inner.exchange(out, in); }
        void abort(const std::string& why) { inner.abort(why); }
        [[nodiscard]] bool supports_peer_abort() const noexcept { return true; }
        [[nodiscard]] bool verifies_delivery() const noexcept { return true; }
        [[nodiscard]] bool crc_elided() const noexcept { return elided; }
    };
    const pd::Plan plan(whole, windows, early, logits.size(), 13);
    Mailboxes boxes;
    End raw_source(boxes, 0U, plan.frames().front().bytes), raw_dest(boxes, 1U);
    AgreedLink source{raw_source, false}, dest{raw_dest, false};
    std::exception_ptr send_error, receive_error;
    unsigned commits = 0;
    std::thread consumer([&] {
        try {
            (void)pd::receive(dest, plan, kRequest, [](const auto&, auto) {}, [&](auto) { ++commits; });
        } catch (...) { receive_error = std::current_exception(); }
    });
    try {
        (void)pd::send(source, plan, kRequest, [](auto) {},
            [](const auto&, auto bytes) { std::ranges::fill(bytes, std::byte{0}); },
            [&](auto continuation) { std::ranges::copy(logits, continuation.begin()); });
    } catch (...) { send_error = std::current_exception(); }
    consumer.join();
    require(send_error && receive_error && commits == 0,
            "crc_elided() == false must keep seam CRC even when verifies_delivery() == true");
}

// A transport lacking supports_peer_abort() (or returning false) must fail closed during agree().
void non_abortable_transport_refused() {
    struct NoAbortMethodLink {
        End& inner;
        void send(std::span<const std::byte> b) { inner.send(b); }
        void receive(std::span<std::byte> b) { inner.receive(b); }
        void exchange(std::span<const std::byte> out, std::span<std::byte> in) { inner.exchange(out, in); }
        void abort(const std::string& why) { inner.abort(why); }
    };
    struct AbortFalseLink {
        End& inner;
        void send(std::span<const std::byte> b) { inner.send(b); }
        void receive(std::span<std::byte> b) { inner.receive(b); }
        void exchange(std::span<const std::byte> out, std::span<std::byte> in) { inner.exchange(out, in); }
        void abort(const std::string& why) { inner.abort(why); }
        [[nodiscard]] bool supports_peer_abort() const noexcept { return false; }
    };
    const pd::Plan plan(whole, windows, early, logits.size(), 13);
    Mailboxes boxes;
    End raw_source(boxes, 0U), raw_dest(boxes, 1U);
    auto expect_invalid = [](auto&& fn, const char* label) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, label);
    };
    NoAbortMethodLink no_src{raw_source}, no_dst{raw_dest};
    expect_invalid([&] {
        (void)pd::send(no_src, plan, kRequest, [](auto) {}, [](const auto&, auto) {}, [](auto) {});
    }, "send rejects transport without supports_peer_abort()");
    expect_invalid([&] {
        (void)pd::receive(no_dst, plan, kRequest, [](const auto&, auto) {}, [](auto) {});
    }, "receive rejects transport without supports_peer_abort()");
    AbortFalseLink f_src{raw_source}, f_dst{raw_dest};
    expect_invalid([&] {
        (void)pd::send(f_src, plan, kRequest, [](auto) {}, [](const auto&, auto) {}, [](auto) {});
    }, "send rejects transport with supports_peer_abort() == false");
    expect_invalid([&] {
        (void)pd::receive(f_dst, plan, kRequest, [](const auto&, auto) {}, [](auto) {});
    }, "receive rejects transport with supports_peer_abort() == false");
}
} // namespace

int main() {
    try {
        plan_and_budget();
        multi_world_and_piece_compatibility();
        landing_pause_and_retry();
        negotiated_crc_elided_honored();
        non_abortable_transport_refused();
        for (const auto fault : {Fault::request_fault, Fault::layout, Fault::crc, Fault::producer, Fault::restore, Fault::publish,
                                 Fault::none}) loopback(fault);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    std::cout << "pair prefill/decode: loopback, continuation identity, faults and link budget passed\n";
}
