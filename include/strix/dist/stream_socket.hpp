#pragma once
// One TCP stream socket home (POSIX or Winsock) for the framed request/answer wires that run over a plain byte stream
// (DeepSeek's strix/ds41-pipeline-v1 stages and strix/ds41-expert-rpc-v1 expert servers). The framing (headers,
// message types) stays with each protocol; this file owns the socket: options, gathered writes, exact reads with a
// bounded wait, busy polling, the listener and the retrying connect. The pair route's ordered transport
// (dist::Transport, open_transport) is a different contract (fixed-size exchanges over usb4 or tcp).
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::dist {

class StreamError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// How set_busy_poll(true) waits for data.
enum class StreamBusy : std::uint8_t {
    // reads spin on MSG_DONTWAIT recv (writes stay blocking); SO_BUSY_POLL is requested (best effort); the timeout
    // restarts after every received chunk and is checked every 1024 empty spins
    recv_spin,
    // the socket becomes non-blocking: reads and writes spin; the timeout runs from the start of each call
    nonblocking,
};

struct StreamTuning {
    std::string label = "stream";       // prefix of every error message
    StreamBusy busy = StreamBusy::nonblocking;
    bool large_buffers = false;         // SO_RCVBUF / SO_SNDBUF 4 MiB (best effort)
    bool quickack_after_read = false;   // Linux TCP_QUICKACK after each whole read (request/answer links)
    bool strict_timeouts = true;        // a failing SO_RCVTIMEO / SO_SNDTIMEO throws (else ignored)
};

class StreamSocket {
public:
    // Takes ownership of a connected socket: TCP_NODELAY, buffers and timeouts per `tuning`.
    StreamSocket(std::intptr_t fd, std::chrono::milliseconds timeout, StreamTuning tuning);
    ~StreamSocket();
    // Interrupt blocking I/O from a cancellation callback. Ownership stays here.
    void shutdown() noexcept;
    StreamSocket(const StreamSocket&) = delete;
    StreamSocket& operator=(const StreamSocket&) = delete;
    // Every byte of every part, in order (one gathered system call per round, at most 16 parts each).
    void write_gather(std::span<const std::span<const std::uint8_t>> parts);
    // Exactly n bytes; `first_byte` (optional) receives the time the first chunk arrived.
    void read_all(std::uint8_t* p, std::size_t n, std::chrono::steady_clock::time_point* first_byte = nullptr);
    void set_busy_poll(bool on);
    [[nodiscard]] bool busy_poll() const noexcept { return busy_; }
    [[nodiscard]] const std::string& peer() const noexcept { return peer_; }

private:
    std::intptr_t fd_ = -1;
    std::chrono::milliseconds timeout_{0};
    StreamTuning tuning_;
    bool busy_ = false;
    std::string peer_;
};

class StreamListener {
public:
    // host: an address to bind ("0.0.0.0", "127.0.0.1", a LAN address, "" = any); port 0 picks a free one (port()).
    StreamListener(const std::string& host, std::uint16_t port, std::string label);
    ~StreamListener();
    StreamListener(const StreamListener&) = delete;
    StreamListener& operator=(const StreamListener&) = delete;
    // One connected socket, or -1 when `wait` elapses first (0 = wait forever).
    [[nodiscard]] std::intptr_t accept(std::chrono::milliseconds wait);
    [[nodiscard]] std::uint16_t port() const noexcept { return port_; }

private:
    std::intptr_t fd_ = -1;
    std::uint16_t port_ = 0;
    std::string label_;
};

// "HOST:PORT" (the last colon); throws std::invalid_argument.
[[nodiscard]] std::pair<std::string, std::uint16_t> split_host_port(const std::string& s);

// Connects to "HOST:PORT", retrying every 200 ms until `wait` elapses (the peer may still be loading); returns the
// connected socket (hand it to StreamSocket). A loopback connect that reaches itself (TCP simultaneous open on an
// ephemeral port with no listener) counts as refused.
[[nodiscard]] std::intptr_t stream_connect(const std::string& host_port, std::chrono::milliseconds wait, const std::string& label);

}  // namespace strix::dist
