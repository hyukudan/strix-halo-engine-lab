#include "strix/glm/pair_collectives.hpp"
#include "strix/pair/tensor_collectives.hpp"
#include "strix/profile/pair_collectives.hpp"
#include "strix/serve/slot_windows.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

namespace pair = strix::pair;
namespace profile = strix::profile;

void check(bool good, const char* message) {
    if (!good) throw std::runtime_error(message);
}

template<class Call>
void rejects(Call&& call) {
    try { call(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}

struct Loopback {
    std::barrier<> ready{2}, retired{2};
    std::array<std::span<const std::byte>, 2> outgoing;
};

// Both ranks send real bytes. Distinct slots stay live until both consumers
// have retired; the test's overlap callback runs before the read of peer data.
class Endpoint final : public strix::dist::Transport {
public:
    Endpoint(Loopback& link, unsigned rank) : link_(link), rank_(rank) {}

    void send(std::span<const std::byte>) override { throw std::logic_error("unexpected send"); }
    void receive(std::span<std::byte>) override { throw std::logic_error("unexpected receive"); }
    [[nodiscard]] std::string name() const override { return "loopback"; }

    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        exchange_overlapped(out, in, [](void*) {}, nullptr);
    }

    void exchange_overlapped(std::span<const std::byte> out, std::span<std::byte> in,
                             void (*on_wire)(void*), void* context) override {
        payloads.push_back(out.size());
        link_.outgoing[rank_] = out;
        link_.ready.arrive_and_wait();
        on_wire(context);
        const auto peer = link_.outgoing[1U - rank_];
        const bool same_size = peer.size() == in.size();
        if (same_size) std::copy(peer.begin(), peer.end(), in.begin());
        link_.retired.arrive_and_wait();
        check(same_size, "wire message sizes disagree");
    }

    std::vector<std::size_t> payloads;

private:
    Loopback& link_;
    unsigned rank_;
};

template<class Run>
void two_ranks(Run&& run) {
    Loopback link;
    std::array<std::exception_ptr, 2> errors;
    const auto rank_main = [&](unsigned rank) {
        try {
            Endpoint link_end(link, rank);
            run(rank, link_end);
        } catch (...) {
            errors[rank] = std::current_exception();
            link.ready.arrive_and_drop();
            link.retired.arrive_and_drop();
        }
    };
    {
        std::jthread a(rank_main, 0), b(rank_main, 1);
    }
    for (const auto& error : errors)
        if (error) std::rethrow_exception(error);
}

template<class Out>
void epilogue(float residual, std::span<const float> a, std::span<const float> b, std::span<Out> out) {
    std::array<float, 3> merged;
    float sum = 0;
    for (std::size_t c = 0; c < merged.size(); ++c) {
        merged[c] = residual + (a[c] + b[c]);
        sum = std::fma(merged[c], merged[c], sum);
    }
    const float inv = 1.0F / std::sqrt(sum / 3.0F + 1e-5F);
    for (std::size_t c = 0; c < merged.size(); ++c) {
        const float normed = merged[c] * inv;
        if constexpr (std::is_same_v<Out, float>) {
            out[c] = normed;
        } else {
            // The test models a native consumer that already uses BF16 RNE.
            const auto bits = std::bit_cast<std::uint32_t>(normed);
            out[c] = static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
        }
    }
}

template<class Native>
void prefill(pair::NormImage image) {
    constexpr unsigned rows = 6, width = 3;
    constexpr unsigned size = rows * width;
    const pair::TensorCollectives site{width, image, true, false};
    std::array<std::array<float, size>, 2> partial;
    std::array<Native, size> incumbent;
    for (unsigned i = 0; i < size; ++i) {
        partial[0][i] = static_cast<float>(i + 1) * 0.1F;
        partial[1][i] = static_cast<float>(i % 5) * -0.5F;
    }
    for (unsigned r = 0; r < rows; ++r)
        epilogue(static_cast<float>(r), std::span(partial[0]).subspan(r * width, width),
                 std::span(partial[1]).subspan(r * width, width), std::span<Native>(incumbent).subspan(r * width, width));

    two_ranks([&](unsigned rank, Endpoint& link) {
        std::array<float, size / 2> peer;
        std::array<Native, size> output;
        const auto norm = [&](unsigned first, std::span<const float> a, std::span<const float> b, std::span<Native> owned) {
            const auto row_count = static_cast<unsigned>(owned.size() / width);
            for (unsigned r = 0; r < row_count; ++r) {
                for (unsigned c = 0; c < width; ++c) {
                    const unsigned i = (first + r) * width + c;
                    check(a[r * width + c] == partial[0][i] && b[r * width + c] == partial[1][i],
                          "RS delivered partials in the wrong rank or row order");
                }
                epilogue(static_cast<float>(first + r), a.subspan(r * width, width), b.subspan(r * width, width),
                         owned.subspan(r * width, width));
            }
        };
        pair::exchange_norm_rows(site, rank, rows, partial[rank], peer, std::span<Native>(output),
            [&](auto out, auto in) { link.exchange(out, in); }, norm);
        check(std::memcmp(output.data(), incumbent.data(), sizeof(incumbent)) == 0, "prefill bits differ");
        const auto cost = pair::norm_wire_cost(site, rows, 1, {34.0, 1.0 / 3500.0, 0.0});
        check(link.payloads == std::vector<std::size_t>{cost.scatter_bytes, cost.gather_bytes}, "prefill wire accounting");
        check(cost.full_bytes == size * sizeof(float), "prefill baseline accounting");
        std::vector<float> full_peer(size);
        std::fill(output.begin(), output.end(), Native{});
        pair::exchange_reduce_norm(site, rank, rows, partial[rank], full_peer, std::span<Native>(output), link,
            [] {}, [&](auto a, auto b, auto normalized) { norm(0U, a, b, normalized); });
        check(std::memcmp(output.data(), incumbent.data(), sizeof(incumbent)) == 0, "fused RMS bits differ");
        check(link.payloads.size() == 3U && link.payloads.back() == cost.full_bytes, "fused RMS uses one exchange");
    });
}

void decode(bool pack, std::span<const strix::session::SlotRows> windows, unsigned expected_passes) {
    constexpr unsigned width = 2, layers = 3;
    const pair::TensorCollectives site{width, pair::NormImage::none, false, true};
    // An incumbent where one window (up to two rows) fits; the trial combines
    // windows in an already reserved four-row image.
    const auto capacity = profile::resolve_tp2_decode_capacity(site, 2, 2, 4, false,
        [pack](const char*) { return pack ? "1" : nullptr; });
    std::size_t total_rows = 0;
    for (const auto& window : windows) total_rows += window.rows;
    std::vector<float> incumbent(total_rows * width);
    const auto produce = [](float x, unsigned rank, unsigned phase) {
        return x * (rank == 0 ? 0.1F : -0.4F) + static_cast<float>(phase);
    };
    const auto consume = [](float a, float b, float x) { return x + (a + b); };
    for (std::size_t i = 0; i < incumbent.size(); ++i) {
        float x = static_cast<float>(i) + 1.25F;
        for (unsigned phase = 0; phase < 2 * layers; ++phase)
            x = consume(produce(x, 0, phase), produce(x, 1, phase), x);
        incumbent[i] = x;
    }

    two_ranks([&](unsigned rank, Endpoint& link) {
        unsigned overlap_calls = 0;
        strix::serve::for_each_slot_pass(windows, capacity,
            [&](std::size_t, std::size_t, std::size_t offset, std::size_t rows) {
                std::vector<float> state(rows * width), partial(state.size()), remote(state.size());
                for (std::size_t i = 0; i < state.size(); ++i)
                    state[i] = static_cast<float>(offset * width + i) + 1.25F;
                for (unsigned phase = 0; phase < 2 * layers; ++phase) {
                    for (std::size_t i = 0; i < state.size(); ++i)
                        partial[i] = produce(state[i], rank, phase);
                    pair::exchange_decode_partials(site, rank, static_cast<unsigned>(rows), partial, remote, link,
                        [&] { ++overlap_calls; }, [&](auto a, auto b) {
                            for (std::size_t i = 0; i < state.size(); ++i) {
                                check(a[i] == produce(state[i], 0, phase) && b[i] == produce(state[i], 1, phase),
                                      "decode rank or phase order changed");
                                state[i] = consume(a[i], b[i], state[i]);
                            }
                        });
                }
                check(std::memcmp(state.data(), incumbent.data() + offset * width, state.size() * sizeof(float)) == 0,
                      "dependency or decode bits differ");
            });
        check(link.payloads.size() == 2 * layers * expected_passes, "decode exchange count");
        check(overlap_calls == link.payloads.size(), "one independent callback per exchange");
        std::size_t bytes = 0;
        for (const auto size : link.payloads) bytes += size;
        check(bytes == total_rows * width * sizeof(float) * 2 * layers, "decode bytes changed");
    });
}

void policy() {
    using Mode = profile::PairCollectiveMode;
    const auto unset = [](const char*) -> const char* { return nullptr; };
    const auto one = [](const char*) { return "1"; };
    const auto invalid = [](const char*) { return "other"; };
    const auto& row = profile::kPackDecodeCollectives;
    const auto& glm = strix::glm::kOwnerNorm;
    check(profile::resolve_pair_collective(row, false, false, unset) == Mode::off, "packing is opt-in");
    check(profile::resolve_pair_collective(row, false, true, one) == Mode::on, "explicit packing wins");
    check(profile::resolve_pair_collective(glm, true, false, unset) == Mode::automatic, "keep native GLM auto");
    check(profile::resolve_pair_collective(glm, true, true, unset) == Mode::off, "keep baseline GLM off");
    check(!profile::admit_pair_collective(Mode::automatic, false, "ineligible"), "auto declines ineligible");
    rejects([&] { (void)profile::admit_pair_collective(Mode::on, false, "ineligible"); });
    rejects([&] { (void)profile::resolve_pair_collective(row, false, false, invalid); });
    rejects([&] { (void)profile::resolve_tp2_decode_capacity({4}, 2, 2, 4, false, one); });
    rejects([&] { (void)profile::resolve_tp2_decode_capacity(strix::glm::kTensorCollectives, 1, 2, 4, false, one); });
    rejects([&] { (void)profile::resolve_tp2_decode_capacity(strix::glm::kTensorCollectives, 2, 4, 2, false, one); });

    const auto fp32 = pair::norm_wire_cost(strix::glm::kTensorCollectives, 4096, 2, {34, 1.0 / 3500, 0});
    check(fp32.scatter_bytes + fp32.gather_bytes == fp32.full_bytes && fp32.sharded_us > fp32.full_us,
          "FP32 owner path cannot save serial wire time");
    auto bf16 = strix::glm::kTensorCollectives;
    bf16.norm_image = pair::NormImage::bf16;
    const auto narrow = pair::norm_wire_cost(bf16, 4096, 1, {34, 1.0 / 3500, 0});
    check(narrow.gather_bytes * 4 == narrow.full_bytes && narrow.sharded_us < narrow.full_us, "BF16 wire crossover");
    rejects([&] { (void)pair::norm_wire_cost(bf16, 4095, 1, {34, 1.0 / 3500, 0}); });
    rejects([&] { (void)pair::norm_wire_cost(bf16, 6, 2, {34, 1.0 / 3500, 0}); });

    // GLM direct DeviceExchange (usb4gpu) opt-in: host-only defaults stay unchanged; direct_available defaults
    // decode_xfer off (routes through CommExchange -> DeviceExchange) and declines auto seqpar unless forced.
    check(strix::glm::resolve_decode_xfer(true, false, nullptr), "GLM host-only keeps default decode_xfer=true");
    check(!strix::glm::resolve_decode_xfer(false, false, nullptr), "GLM host-only keeps baseline decode_xfer=false");
    check(!strix::glm::resolve_decode_xfer(true, false, "comm"), "GLM host-only STRIX_GLM_DECODE_XCH=comm");
    check(strix::glm::resolve_decode_xfer(false, false, "xfer"), "GLM host-only STRIX_GLM_DECODE_XCH=xfer");
    check(!strix::glm::resolve_decode_xfer(true, true, nullptr), "GLM direct DeviceExchange defaults decode to comm");
    check(!strix::glm::resolve_decode_xfer(true, true, "comm"), "GLM direct DeviceExchange explicit comm");
    check(strix::glm::resolve_decode_xfer(true, true, "xfer"), "GLM direct DeviceExchange explicit xfer override");
    check(strix::glm::resolve_decode_xfer(true, true, nullptr, true),
          "GLM direct DeviceExchange honors explicit CLI --decode-xch xfer");
    check(!strix::glm::resolve_decode_xfer(false, true, nullptr, true),
          "GLM direct DeviceExchange honors explicit CLI --decode-xch comm");
    check(!strix::glm::resolve_decode_xfer(true, true, "comm", true),
          "GLM direct DeviceExchange env STRIX_GLM_DECODE_XCH=comm overrides explicit CLI");
    check(strix::glm::resolve_decode_xfer(false, true, "xfer", true),
          "GLM direct DeviceExchange env STRIX_GLM_DECODE_XCH=xfer overrides explicit CLI");
    rejects([&] { (void)strix::glm::resolve_decode_xfer(true, true, "bogus"); });

    check(strix::glm::admit_seqpar_prefill(Mode::automatic, true, false, "ineligible"),
          "GLM host-only admits auto seqpar");
    check(!strix::glm::admit_seqpar_prefill(Mode::automatic, true, true, "ineligible"),
          "GLM direct DeviceExchange declines auto seqpar");
    check(strix::glm::admit_seqpar_prefill(Mode::on, true, true, "ineligible"),
          "GLM direct DeviceExchange honors explicit STRIX_GLM_PF_SEQPAR=1");
    check(!strix::glm::admit_seqpar_prefill(Mode::off, true, true, "ineligible"),
          "GLM direct DeviceExchange honors STRIX_GLM_PF_SEQPAR=0");
    rejects([&] { (void)strix::glm::admit_seqpar_prefill(Mode::on, false, true, "ineligible"); });
}

}  // namespace

int main() {
    try {
        policy();
        prefill<float>(pair::NormImage::fp32);
        prefill<std::uint16_t>(pair::NormImage::bf16);
        const std::array<strix::session::SlotRows, 4> windows{{{0, 2}, {1, 1}, {2, 2}, {3, 1}}};
        decode(false, windows, 4);
        decode(true, windows, 2);
        decode(true, std::span(windows).first(1), 1);
        std::cout << "TP2 norm and decode collective loopback PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
