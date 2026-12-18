// No model. A checked three-layer pack exercises both widths, repeated experts
// across rows, and the same slot order the shared combine consumes.
#include "strix/cuda/core/rot_lut_routed.hpp"
#include "strix/cuda/ds41_common.hpp"
#include "strix/ds41_hybrid_rot_lut.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>

namespace ds = strix::ds41::hybrid_rot_lut;
namespace hy = strix::weight::hybrid_rot_lut;
namespace rl = strix::weight::rot_lut;
using strix::ds41::cuda::DeviceBuffer;
using Banks = strix::cuda::core::RoutedPairs<DeviceBuffer>;

int main() try {
    constexpr unsigned hidden = 128, inter = 64, experts = 2, rows = 3, k = 2;
    const auto path = std::filesystem::temp_directory_path() /
        ("ds41-pair-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".pack");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{path};
    hy::Request request;
    request.pack = path.string();
    request.routed = request.routed275 = request.exact_opt_in = true;
    request.roles = 0;
    request.checkpoint = strix::weight::digest_bytes(std::as_bytes(std::span("synthetic")));
    std::vector<std::string> names;
    for (unsigned l = 0; l < 3; ++l)
        for (unsigned e = 0; e < experts; ++e)
            for (auto part : ds::kRoutedTensorNames)
                names.push_back("layers." + std::to_string(l) + ".ffn.experts." + std::to_string(e) + "." + std::string(part) + ".weight");
    const std::vector<std::string_view> views(names.begin(), names.end());
    strix::weight::LowbitPackWriter writer(*request.checkpoint, request.pack, views, strix::weight::PackVersion::checked);
    std::vector<float> data(hidden * inter);
    for (unsigned i = 0; i < names.size(); ++i) {
        for (unsigned j = 0; j < data.size(); ++j) data[j] = float(int((j * 73 + i * 19) % 97) - 48) / 128.f;
        const unsigned n = i % 3 == 2 ? hidden : inter, d = i % 3 == 2 ? inter : hidden;
        auto code = (i < 6 || (i >= 12 && i % 3 != 2)) ? rl::build::code_plain_pair_matrix<rl::build::PairFormat275>(data, n, d)
                          : rl::build::code_pair_matrix(data, n, d);
        rl::build::add_matrix(writer, names[i], "routed-expert", strix::weight::digest_bytes(std::as_bytes(std::span(data))), {}, std::move(code));
    }
    if (auto result = writer.finish(); !result) throw std::runtime_error(result.detail);
    auto overlay = hy::Overlay::open(ds::kRoutedFamily, request, "test", std::cerr);
    const auto plan = ds::plan_routed(overlay.sites(), 3, experts, hidden, inter);
    auto trusted = request;
    trusted.trust_pinned_trailer = true;
    if (hy::Overlay::probe(ds::kRoutedFamily, trusted).on()) throw std::runtime_error("trusted unpinned pack");
    trusted.pin = overlay.admitted_pack().identity();
    if (!hy::Overlay::probe(ds::kRoutedFamily, trusted).on()) throw std::runtime_error("rejected pinned pack");
    trusted.pin->bytes[0] ^= 1U;
    if (hy::Overlay::probe(ds::kRoutedFamily, trusted).on()) throw std::runtime_error("trusted wrong pack");
    Banks banks(overlay, plan, 3, hidden, inter, experts, k, rows, 1024 * 1024);
    Banks staged(overlay, plan, 3, hidden, inter, experts, k, rows, 1024 * 1024, true);
    std::vector<float> input(rows * hidden);
    for (unsigned i = 0; i < input.size(); ++i) input[i] = float(int(i % 37) - 18) / 32.f;
    const std::vector<unsigned> ids{0, 1, 1, 0, 0, 1};
    DeviceBuffer<float> x(input.size()), raw(rows * k * hidden);
    DeviceBuffer<unsigned> routes(ids.size());
    x.upload(input);
    routes.upload(ids);
    const auto check = [&]<class Tiles, class View, class DownTiles = Tiles, class DownView = View>(unsigned layer) {
        std::vector<std::uint8_t> matrices[3];
        for (unsigned m = 0; m < 3; ++m) {
            for (unsigned e = 0; e < experts; ++e) {
                const auto slice = [&](auto tiles) {
                    if (auto result = overlay.bind_tiles(*plan.layers[layer][e * 3 + m], tiles); !result)
                        throw std::runtime_error(result.detail);
                    const auto geometry = ds::routed_geometry<decltype(tiles.shape)>(hidden, inter, 0, experts);
                    matrices[m].resize(tiles.tiles.size() * experts);
                    ds::slice_routed_matrix(tiles.view(), geometry, m, std::span(matrices[m]).subspan(e * tiles.tiles.size(), tiles.tiles.size()));
                };
                if (m == 2) slice(DownTiles{});
                else slice(Tiles{});
            }
        }
        std::vector<float> want(raw.size());
        ds::routed_reference(View::open(matrices[0]), View::open(matrices[1]), DownView::open(matrices[2]), input, rows, ids, k, 10.f, want);
        for (auto* route : {&banks, &staged}) {
            route->enqueue(layer, x.get(), rows, routes.get(), raw.get(), 10.f, nullptr);
            const auto got = raw.download();
            if (std::memcmp(got.data(), want.data(), want.size() * sizeof(float))) throw std::runtime_error("pair output mismatch");
        }
    };
    check.operator()<rl::PackTiles275, strix::core::rot_lut275::View>(0);
    check.operator()<rl::PackTiles, strix::core::rot_lut325::View>(1);
    check.operator()<rl::PackTiles275, strix::core::rot_lut275::View, rl::PackTiles, strix::core::rot_lut325::View>(2);
    std::cout << "resident and staged 275/325 and mixed slot bytes PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
