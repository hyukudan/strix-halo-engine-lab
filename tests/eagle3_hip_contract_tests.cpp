#include "strix/spec/eagle3_gru_contract.hpp"

#include <array>
#include <cstdio>
#include <new>

namespace gru = strix::spec::eagle3_gru;
using Weights = gru::WeightView<std::uint16_t>;
using gru::Candidate;
using gru::Workspace;

static_assert(gru::width == 1024 && gru::taps == 9216 && gru::vocab == 262144);
static_assert(gru::bundle_bytes == 568401920);
static_assert(sizeof(Weights) == 72 && alignof(Weights) == 8);
static_assert(offsetof(Weights, pre) == 0 && offsetof(Weights, post) == 8);
static_assert(offsetof(Weights, bi) == 16 && offsetof(Weights, bh) == 24);
static_assert(offsetof(Weights, norm) == 32 && offsetof(Weights, projection) == 40);
static_assert(offsetof(Weights, embedding) == 48 && offsetof(Weights, wi) == 56);
static_assert(offsetof(Weights, wh) == 64);
static_assert(sizeof(Candidate) == 8 && offsetof(Candidate, score) == 0 && offsetof(Candidate, id) == 4);
static_assert(alignof(Workspace) == 16 && sizeof(Workspace) == 1122304);
static_assert(offsetof(Workspace, hidden) == 0 && offsetof(Workspace, x) == 4096);
static_assert(offsetof(Workspace, gates) == 40960 && offsetof(Workspace, logits) == 65536);
static_assert(offsetof(Workspace, partial) == 1114112 && sizeof(Workspace::partial) == 8192);

static bool check_bundle(const unsigned char* file) {
    // Synthetic NANODRFT v1 CRC fixture. The binder checks all header bytes
    // including padding, without parsing JSON or reading the device payload.
    std::array<unsigned char, 4096> header{'N','A','N','O','D','R','F','T',1};
    header[4092] = 0xba;
    header[4093] = 0xb5;
    header[4094] = 0x81;
    header[4095] = 0x7f;
    Weights w{};
    const auto bytes = gru::bundle_bytes;
    if (!gru::bind_view(w, header.data(), file, bytes)) return false;
    auto at = [file](const void* p, std::size_t offset) { return p == file + offset; };
    if (!at(w.pre, 4096) || !at(w.projection, 40960) || !at(w.post, 18915328) ||
        !at(w.embedding, 18919424) || !at(w.wi, 555790336) || !at(w.wh, 562081792) ||
        !at(w.bi, 568373248) || !at(w.bh, 568385536) || !at(w.norm, 568397824)) return false;
    if (gru::bind_view(w, nullptr, file, bytes) || gru::bind_view(w, header.data(), nullptr, bytes) ||
        gru::bind_view(w, header.data(), file + 1, bytes) || gru::bind_view(w, header.data(), file, bytes - 1) ||
        gru::bind_view(w, header.data(), file, bytes + 1)) return false;
    header[0] ^= 1;
    if (gru::bind_view(w, header.data(), file, bytes)) return false;
    header[0] ^= 1;
    header.back() ^= 1;
    return !gru::bind_view(w, header.data(), file, bytes);
}

static bool check_round() {
    // Encode the consumed tokens in the state. Only draft steps emit IDs.
    const int previous = 2, pending = 3;
    int state = 0, warmups = 0, emitted = 0;
    int ids[3]{};
    gru::detail::enqueue_round(&previous, &pending, ids, 3,
        [&] { state = 1; },
        [&](const int* token) { ++warmups; state = state * 10 + *token; },
        [&](const int* input, int* output) {
            state = state * 10 + *input;
            *output = 4 + emitted++;
        });
    return warmups == 1 && emitted == 3 && state == 12345 &&
           ids[0] == 4 && ids[1] == 5 && ids[2] == 6;
}

int main() {
    auto* file = static_cast<unsigned char*>(::operator new[](gru::bundle_bytes, std::align_val_t{256}));
    const bool valid = check_bundle(file);
    ::operator delete[](file, std::align_val_t{256});
    if (!valid || !check_round()) return 1;
    std::puts("EAGLE-3 CUDA/HIP CPU layout and round contract passed");
}
