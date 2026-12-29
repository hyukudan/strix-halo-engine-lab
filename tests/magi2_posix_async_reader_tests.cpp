#include "strix/models/magi2/magi2_posix_async_reader.hpp"

#include <cstdio>
#include <future>
#include <iostream>
#include <string>

using namespace strix::magi2;
using Reader = PosixAsyncReader;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("reader test failed");
}

template<class Error, class F>
static void throws(F f) {
    try { f(); }
    catch (const Error&) { return; }
    throw std::runtime_error("missing expected exception");
}

static Reader::Sources ranges(int fd, Bytes start = 0) {
    Reader::Sources result{};
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = {fd, start + slot_offsets[i]};
    return result;
}

static void test_queue() {
    std::promise<void> started, resume;
    auto gate = resume.get_future();
    std::vector<int> order;
    bool signalled = false;
    Reader reader(4, [&](int fd, Bytes offset, std::byte* dst, std::size_t size) {
        if (order.empty()) {
            started.set_value();
            gate.wait();
        }
        check(offset % io_alignment == 0 && size % io_alignment == 0);
        check(reinterpret_cast<std::uintptr_t>(dst) % io_alignment == 0);
        order.push_back(fd);
        std::memset(dst, fd, size);
        return size;
    }, [&](Reader::Ticket) { return signalled; });

    const auto a = reader.submit({0,0,1}, ranges(1)).value();
    started.get_future().wait();
    check(!reader.evict(a));
    throws<std::logic_error>([&] { reader.complete(a); });
    const auto b = reader.submit({0,1,1}, ranges(2), 0).value();
    const auto c = reader.submit({1,0,1}, ranges(3), 0).value();
    const auto d = reader.submit({0,0,2}, ranges(4), 0).value();
    check(!reader.submit({0,0,3}, ranges(5)));
    check(reader.submit({0,0,2}, ranges(4), 2) == d);
    check(reader.submit({0,0,1}, ranges(1)) == a);
    throws<std::invalid_argument>([&] { reader.submit({0,0,1}, ranges(9)); });
    resume.set_value();
    for (auto id : {a,b,c,d}) check(reader.wait(id)[0] == static_cast<std::byte>(id));
    std::vector<int> expected;
    for (int fd : {1,4,2,3}) expected.insert(expected.end(), span_bytes.size(), fd);
    check(order == expected);
    reader.complete(a);
    check(!reader.evict(a));
    throws<std::logic_error>([&] { reader.complete(a, 2); });
    reader.complete(a);
    check(!reader.evict(a));
    signalled = true;
    check(reader.evict(a));
    reader.complete(d, 2);
    check(reader.evict(d) && reader.evict(b) && reader.evict(c));
    const auto replacement = reader.submit({0,0,1}, ranges(1)).value();
    check(replacement != a);
    throws<std::invalid_argument>([&] { reader.complete(a); });
    reader.wait(replacement);
    reader.complete(replacement);
    check(reader.evict(replacement));
}

static void test_short_read() {
    Reader reader(1, [](int, Bytes, std::byte*, std::size_t size) { return size - 1; });
    const auto id = reader.submit({}, ranges(0)).value();
    throws<std::runtime_error>([&] { reader.wait(id); });
    check(reader.evict(id));
}

#if defined(__unix__) || defined(__APPLE__)
static void test_file() {
    auto close_file = [](FILE* f) { std::fclose(f); };
    std::unique_ptr<FILE, decltype(close_file)> file(std::tmpfile(), close_file);
    check(file != nullptr);
    std::vector<unsigned char> bytes(slot_bytes + 37);
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<unsigned char>(i % 251);
    check(std::fwrite(bytes.data(), 1, bytes.size(), file.get()) == bytes.size());
    check(std::fflush(file.get()) == 0);
    Reader reader(1, expert_pread);
    const auto id = reader.submit({}, ranges(fileno(file.get()), 37)).value();
    check(std::memcmp(reader.wait(id), bytes.data() + 37, slot_bytes) == 0);
    reader.complete(id);
    check(reader.evict(id));
#if defined(__linux__) && defined(O_DIRECT)
    const auto path = "/proc/self/fd/" + std::to_string(fileno(file.get()));
    try {
        PosixExpertFile direct(path.c_str(), true);
        const auto ticket = reader.submit({}, ranges(direct.fd(), 37)).value();
        check(std::memcmp(reader.wait(ticket), bytes.data() + 37, slot_bytes) == 0);
        reader.complete(ticket);
        check(reader.evict(ticket));
    } catch (const std::system_error& e) {
        if (e.code().value() != EINVAL && e.code().value() != EOPNOTSUPP) throw;
        std::cout << "Temporary filesystem lacks direct I/O\n";
    }
#endif
}
#endif

int main() {
    static_assert(io_floor(4095) == 0 && io_floor(4097) == 4096);
    static_assert(io_ceil(0) == 0 && io_ceil(4096) == 4096 && io_ceil(4097) == 8192);
    throws<std::overflow_error>([] { io_ceil(UINT64_MAX); });
    test_queue();
    test_short_read();
#if defined(__unix__) || defined(__APPLE__)
    test_file();
#endif
    std::cout << "MAGI-2 async reader tests passed\n";
}
