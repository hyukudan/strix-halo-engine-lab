#include "strix/dist/stream_socket.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace strix::dist {
namespace {

#if defined(_WIN32)
using sock_t = SOCKET;
constexpr sock_t kBad = INVALID_SOCKET;
int last_error() { return WSAGetLastError(); }
bool would_block(int e) { return e == WSAEWOULDBLOCK || e == WSAETIMEDOUT; }
bool interrupted(int e) { return e == WSAEINTR; }
void close_socket(std::intptr_t fd) { ::closesocket(static_cast<sock_t>(fd)); }
std::string error_text(int e) { return "error " + std::to_string(e); }
struct WinsockInit {
    WinsockInit() {
        WSADATA d;
        if (WSAStartup(MAKEWORD(2, 2), &d) != 0) throw StreamError("WSAStartup failed");
    }
};
void ensure_init() { static WinsockInit init; }
constexpr int kCloexec = 0;
#else
using sock_t = int;
constexpr sock_t kBad = -1;
int last_error() { return errno; }
bool would_block(int e) { return e == EAGAIN || e == EWOULDBLOCK; }
bool interrupted(int e) { return e == EINTR; }
void close_socket(std::intptr_t fd) { ::close(static_cast<int>(fd)); }
std::string error_text(int e) { return std::strerror(e); }
void ensure_init() {}
constexpr int kCloexec = SOCK_CLOEXEC;
#endif

[[noreturn]] void sys_fail(const std::string& label, const std::string& what) {
    const int e = last_error();
    throw StreamError(label + " " + what + ": " + error_text(e));
}

void set_nonblocking(sock_t s, bool on, const std::string& label) {
#if defined(_WIN32)
    u_long mode = on ? 1UL : 0UL;
    if (::ioctlsocket(s, FIONBIO, &mode) != 0) sys_fail(label, "FIONBIO");
#else
    const int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0 || ::fcntl(s, F_SETFL, on ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK)) != 0) sys_fail(label, "O_NONBLOCK");
#endif
}

std::string peer_name(sock_t s) {
    sockaddr_storage a{};
    socklen_t n = sizeof(a);
    if (::getpeername(s, reinterpret_cast<sockaddr*>(&a), &n) != 0) return "?";
    char host[NI_MAXHOST] = {}, port[NI_MAXSERV] = {};
    if (::getnameinfo(reinterpret_cast<sockaddr*>(&a), n, host, sizeof(host), port, sizeof(port), NI_NUMERICHOST | NI_NUMERICSERV) != 0) return "?";
    return std::string(host) + ":" + port;
}

}  // namespace

StreamSocket::StreamSocket(std::intptr_t fd, std::chrono::milliseconds timeout, StreamTuning tuning)
    : fd_(fd), timeout_(timeout), tuning_(std::move(tuning)) {
    const auto s = static_cast<sock_t>(fd_);
    int one = 1;
    if (::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one)) != 0) {
        close_socket(fd_);
        fd_ = -1;
        sys_fail(tuning_.label, "TCP_NODELAY");
    }
    if (tuning_.large_buffers) {
        int buf = 4 << 20;
        (void)::setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf), sizeof(buf));
        (void)::setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf), sizeof(buf));
    }
    if (timeout.count() > 0) {
#if defined(_WIN32)
        DWORD ms = static_cast<DWORD>(timeout.count());
        const bool ok = ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms)) == 0 &&
                        ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms)) == 0;
#else
        timeval tv{};
        tv.tv_sec = static_cast<time_t>(timeout.count() / 1000);
        tv.tv_usec = static_cast<suseconds_t>((timeout.count() % 1000) * 1000);
        const bool ok = ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0 && ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0;
#endif
        if (!ok && tuning_.strict_timeouts) {
            close_socket(fd_);
            fd_ = -1;
            sys_fail(tuning_.label, "socket timeouts");
        }
    }
    peer_ = peer_name(s);
}

void StreamSocket::shutdown() noexcept {
#if defined(_WIN32)
    ::shutdown(static_cast<sock_t>(fd_), SD_BOTH);
#else
    ::shutdown(static_cast<sock_t>(fd_), SHUT_RDWR);
#endif
}

StreamSocket::~StreamSocket() {
    if (fd_ != -1) close_socket(fd_);
}

void StreamSocket::set_busy_poll(bool on) {
    busy_ = on;
    if (tuning_.busy == StreamBusy::nonblocking) {
        set_nonblocking(static_cast<sock_t>(fd_), on, tuning_.label);
        return;
    }
#ifdef SO_BUSY_POLL
    if (on) {
        const int us = 50;  // best effort (may need CAP_NET_ADMIN above net.core.busy_read); the spin works without it
        (void)::setsockopt(static_cast<sock_t>(fd_), SOL_SOCKET, SO_BUSY_POLL, &us, sizeof(us));
    }
#endif
}

void StreamSocket::write_gather(std::span<const std::span<const std::uint8_t>> parts) {
    std::vector<std::span<const std::uint8_t>> left;
    left.reserve(parts.size());
    for (const auto& p : parts)
        if (!p.empty()) left.push_back(p);
    const auto start = std::chrono::steady_clock::now();
    const bool spin = busy_ && tuning_.busy == StreamBusy::nonblocking;
    std::size_t at = 0;
    while (at < left.size()) {
        const std::size_t count = std::min<std::size_t>(left.size() - at, 16U);
#if defined(_WIN32)
        WSABUF bufs[16];
        for (std::size_t i = 0; i < count; ++i) {
            bufs[i].buf = reinterpret_cast<CHAR*>(const_cast<std::uint8_t*>(left[at + i].data()));
            bufs[i].len = static_cast<ULONG>(std::min<std::size_t>(left[at + i].size(), 1U << 30U));
        }
        DWORD sent = 0;
        const int rc = ::WSASend(static_cast<sock_t>(fd_), bufs, static_cast<DWORD>(count), &sent, 0, nullptr, nullptr);
        const long long k = rc == 0 ? static_cast<long long>(sent) : -1;
#else
        iovec iov[16];
        for (std::size_t i = 0; i < count; ++i) {
            iov[i].iov_base = const_cast<std::uint8_t*>(left[at + i].data());
            iov[i].iov_len = left[at + i].size();
        }
        msghdr mh{};
        mh.msg_iov = iov;
        mh.msg_iovlen = count;
        const long long k = ::sendmsg(static_cast<sock_t>(fd_), &mh, MSG_NOSIGNAL);
#endif
        if (k > 0) {
            auto n = static_cast<std::size_t>(k);
            while (n != 0U) {
                auto& p = left[at];
                const auto take = std::min(n, p.size());
                p = p.subspan(take);
                n -= take;
                if (p.empty()) ++at;
            }
            continue;
        }
        const int e = last_error();
        if (k < 0 && interrupted(e)) continue;
        if (k < 0 && would_block(e)) {
            if (spin && (timeout_.count() == 0 || std::chrono::steady_clock::now() - start < timeout_)) continue;
            throw StreamError(tuning_.label + " send timed out to " + peer_);
        }
        sys_fail(tuning_.label, "send to " + peer_);
    }
}

void StreamSocket::read_all(std::uint8_t* p, std::size_t n, std::chrono::steady_clock::time_point* first_byte) {
    const auto s = static_cast<sock_t>(fd_);
    const bool recv_spin = busy_ && tuning_.busy == StreamBusy::recv_spin;
    const bool socket_spin = busy_ && tuning_.busy == StreamBusy::nonblocking;
    const auto start = std::chrono::steady_clock::now();
    auto deadline = std::chrono::steady_clock::time_point::max();
    if (recv_spin && timeout_.count() > 0) deadline = start + timeout_;
    std::uint32_t spins = 0;
    bool got_any = false;
    while (n != 0U) {
        const auto chunk = std::min<std::size_t>(n, 1U << 30U);
#if defined(_WIN32)
        const long long k = ::recv(s, reinterpret_cast<char*>(p), static_cast<int>(chunk), 0);
#else
        const long long k = ::recv(s, p, chunk, recv_spin ? MSG_DONTWAIT : 0);
#endif
        if (k > 0) {
            if (!got_any && first_byte != nullptr) *first_byte = std::chrono::steady_clock::now();
            got_any = true;
            p += k;
            n -= static_cast<std::size_t>(k);
            if (recv_spin && timeout_.count() > 0) deadline = std::chrono::steady_clock::now() + timeout_;
            continue;
        }
        if (k == 0) throw StreamError(tuning_.label + " peer " + peer_ + " closed the connection");
        const int e = last_error();
        if (interrupted(e)) continue;
        if (would_block(e)) {
            if (recv_spin) {
                if ((++spins & 0x3ffU) == 0U && std::chrono::steady_clock::now() > deadline)
                    throw StreamError(tuning_.label + " receive timed out from " + peer_);
                continue;  // spin: the wake-up of a blocking read is what busy polling saves
            }
            if (socket_spin && (timeout_.count() == 0 || std::chrono::steady_clock::now() - start < timeout_)) continue;
            throw StreamError(tuning_.label + " receive timed out from " + peer_);
        }
        sys_fail(tuning_.label, "receive from " + peer_);
    }
#if defined(__linux__)
    if (tuning_.quickack_after_read) {
        int one = 1;  // answer promptly: no delayed ACK on a request/answer link
        (void)::setsockopt(s, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
    }
#endif
}

StreamListener::StreamListener(const std::string& host, std::uint16_t port, std::string label) : label_(std::move(label)) {
    ensure_init();
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    addrinfo* res = nullptr;
    const auto service = std::to_string(port);
    if (const int e = ::getaddrinfo(host.empty() ? nullptr : host.c_str(), service.c_str(), &hints, &res); e != 0 || res == nullptr)
        throw StreamError(label_ + " listen " + host + ": cannot resolve the address");
    std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> guard(res, &::freeaddrinfo);
    const sock_t s = ::socket(res->ai_family, res->ai_socktype | kCloexec, res->ai_protocol);
    if (s == kBad) sys_fail(label_, "socket");
    fd_ = static_cast<std::intptr_t>(s);
    int one = 1;
#if defined(_WIN32)
    (void)::setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&one), sizeof(one));
#else
    (void)::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
#endif
    if (::bind(s, res->ai_addr, static_cast<socklen_t>(res->ai_addrlen)) != 0) sys_fail(label_, "bind " + host + ":" + service);
    if (::listen(s, 4) != 0) sys_fail(label_, "listen");
    sockaddr_storage a{};
    socklen_t n = sizeof(a);
    if (::getsockname(s, reinterpret_cast<sockaddr*>(&a), &n) != 0) sys_fail(label_, "getsockname");
    port_ = ntohs(a.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6*>(&a)->sin6_port : reinterpret_cast<sockaddr_in*>(&a)->sin_port);
}

StreamListener::~StreamListener() {
    if (fd_ != -1) close_socket(fd_);
}

std::intptr_t StreamListener::accept(std::chrono::milliseconds wait) {
    const auto s = static_cast<sock_t>(fd_);
    int r;
#if defined(_WIN32)
    WSAPOLLFD p{};
    p.fd = s;
    p.events = POLLRDNORM;
    r = ::WSAPoll(&p, 1, wait.count() > 0 ? static_cast<int>(wait.count()) : -1);
#else
    pollfd p{s, POLLIN, 0};
    do r = ::poll(&p, 1, wait.count() > 0 ? static_cast<int>(wait.count()) : -1);
    while (r < 0 && errno == EINTR);
#endif
    if (r == 0) return -1;
    if (r < 0) sys_fail(label_, "poll on the listener");
#if defined(_WIN32)
    const sock_t c = ::accept(s, nullptr, nullptr);
#else
    const sock_t c = ::accept4(s, nullptr, nullptr, SOCK_CLOEXEC);
#endif
    if (c == kBad) sys_fail(label_, "accept");
    return static_cast<std::intptr_t>(c);
}

std::pair<std::string, std::uint16_t> split_host_port(const std::string& s) {
    const auto colon = s.rfind(':');
    if (colon == std::string::npos || colon == 0U || colon + 1U == s.size()) throw std::invalid_argument("expected HOST:PORT, got '" + s + "'");
    const auto port = std::stoul(s.substr(colon + 1U));
    if (port > 65535U) throw std::invalid_argument("port out of range in '" + s + "'");
    return {s.substr(0, colon), static_cast<std::uint16_t>(port)};
}

std::intptr_t stream_connect(const std::string& host_port, std::chrono::milliseconds wait, const std::string& label) {
    ensure_init();
    const auto [host, port] = split_host_port(host_port);
    const auto deadline = std::chrono::steady_clock::now() + wait;
    std::string last = "no address";
    for (;;) {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags = AI_NUMERICSERV;
        addrinfo* res = nullptr;
        if (const int e = ::getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res); e != 0 || res == nullptr) {
            last = "cannot resolve " + host;
        } else {
            std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> guard(res, &::freeaddrinfo);
            for (auto* a = res; a != nullptr; a = a->ai_next) {
                const sock_t s = ::socket(a->ai_family, a->ai_socktype | kCloexec, a->ai_protocol);
                if (s == kBad) continue;
                if (::connect(s, a->ai_addr, static_cast<socklen_t>(a->ai_addrlen)) == 0) {
                    sockaddr_storage local{}, remote{};
                    socklen_t ln = sizeof(local), rn = sizeof(remote);
                    if (::getsockname(s, reinterpret_cast<sockaddr*>(&local), &ln) == 0 &&
                        ::getpeername(s, reinterpret_cast<sockaddr*>(&remote), &rn) == 0 && ln == rn && std::memcmp(&local, &remote, ln) == 0) {
                        last = "connected to itself (no listener yet)";
                        close_socket(static_cast<std::intptr_t>(s));
                        continue;
                    }
                    return static_cast<std::intptr_t>(s);
                }
                last = error_text(last_error());
                close_socket(static_cast<std::intptr_t>(s));
            }
        }
        if (std::chrono::steady_clock::now() >= deadline) throw StreamError(label + " connect " + host_port + ": " + last);
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
}

}  // namespace strix::dist
