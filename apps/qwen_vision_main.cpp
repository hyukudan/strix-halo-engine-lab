// strix-qwen4-vision: Qwen4 35B-A3B image input on the host (no GPU). The image tower and its merger run on the shared
// FP32 reference encoder; the result is an embed rows file (the rows the language model splices for one image).
//
//   strix-qwen4-vision describe MMPROJ.gguf
//   strix-qwen4-vision encode MMPROJ.gguf IMAGE OUT.rows [--f32 FILE] [--patches FILE] [--hidden FILE] [--grid FILE]
//       IMAGE: PNG or JPEG. --f32: the rows before their BF16 rounding, [rows][2048] FP32. --patches: the tower input,
//       [patches][3 * 2 * 16 * 16] FP32 in merge-block order. --hidden: the tower output after the merger norm,
//       [patches][1152] FP32. --grid: two uint32 (patch grid height, width).
//   strix-qwen4-vision expand IN.ids OUT.ids IMAGE.rows   (text ids; the image placeholder becomes one token per row)
//   strix-qwen4-vision-{hip,cuda} gate MMPROJ.gguf IMAGE [--cos-min C] [--rel-max R] [--device-hidden FILE] [--device-rows FILE]
//       device tower gate: the device encoder (HIP Encoder / CudaEncoder) and the host reference on the same patches;
//       tower output and projected rows compared (per-row cosine minimum, relative L2). Exit 0 = PASS.
//       The optional raw FP32 files allow a separate byte comparison between device schedules.
#include "qwen/vision/qwen_vision.hpp"

#include "strix/model_content_hash.hpp"
#include "strix/session/embed_rows_file.hpp"
#include "strix/vision/embed_span.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/gguf_weights.hpp"
#include "strix/vision/image.hpp"

#if defined(STRIX_QWEN_VISION_HIP)
#include "strix/vision/encoder.hpp"
#endif
#if defined(STRIX_QWEN_VISION_CUDA)
#include "strix/vision/encoder_cuda.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace vis = strix::vision;
namespace qv = strix::qwen_vision;

std::vector<std::byte> read_bytes(const std::string& path, std::uint64_t max_bytes) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    const auto size = static_cast<std::uint64_t>(in.tellg());
    if (size > max_bytes) throw std::invalid_argument(path + " is larger than " + std::to_string(max_bytes) + " bytes");
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in) throw std::runtime_error("short read of " + path);
    return bytes;
}

template <class T>
void write_values(const std::string& path, const std::vector<T>& values) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
    out.flush();
    if (!out) throw std::runtime_error("cannot write " + path);
}

struct Tower {
    vis::GgufWeights source;
    qv::VisionConfig model;
    std::string sha;
    explicit Tower(const std::string& path) : source(std::filesystem::path(path), qv::vision_gguf_limits()) {
        model = qv::validate_vision(source.info());
        qv::require_qwen4_35b_a3b_tower(model);
        sha = strix::model_content_identity_hex(strix::sha256_bytes_fast(std::span<const std::byte>(source.bytes())));
    }
};

int describe(const std::string& path) {
    const Tower t(path);
    const auto& c = t.model;
    std::printf("qwen4 vision: %u blocks, width %u, %u heads (dim %u), mlp %u, patch %u, merge %u, positions %ux%u\n", c.layers,
                c.width, c.heads, c.head_dim(), c.mlp_width, c.patch, c.merge, c.pos_grid, c.pos_grid);
    std::printf("merger: %u -> %u -> %u, norm eps %g\n", c.merged_width(), c.merged_width(), c.projection, static_cast<double>(c.eps));
    std::printf("sha256 %s\n", t.sha.c_str());
    return 0;
}

int encode(int argc, char** argv) {
    if (argc < 5) throw std::invalid_argument("encode MMPROJ.gguf IMAGE OUT.rows [--f32 FILE] [--patches FILE] [--hidden FILE] [--grid FILE]");
    std::string f32_out, patches_out, hidden_out, grid_out;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--f32" && i + 1 < argc) f32_out = argv[++i];
        else if (a == "--patches" && i + 1 < argc) patches_out = argv[++i];
        else if (a == "--hidden" && i + 1 < argc) hidden_out = argv[++i];
        else if (a == "--grid" && i + 1 < argc) grid_out = argv[++i];
        else throw std::invalid_argument("unknown option " + a);
    }
    using clock = std::chrono::steady_clock;
    const auto seconds = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const auto t0 = clock::now();
    Tower tower(argv[2]);
    qv::VisionAdapter adapter(tower.model, tower.sha, qv::qwen4_35b_a3b_binding());
    vis::EncoderWeights weights;
    adapter.bind(tower.source, weights);
    vis::ReferenceEncoder backend(adapter.config(), weights);
    const auto t1 = clock::now();

    const vis::DecodeLimits limits;
    const std::vector<std::byte> file = read_bytes(argv[3], limits.max_bytes);
    const vis::Image image = vis::decode(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(file.data()), file.size()), limits);
    const vis::PatchGrid grid = adapter.patches(image);
    if (!patches_out.empty()) write_values(patches_out, grid.data);
    if (!grid_out.empty()) write_values(grid_out, std::vector<std::uint32_t>{grid.grid_h, grid.grid_w});
    const vis::SpanLayout layout = adapter.layout(grid);
    std::fprintf(stderr, "image %dx%d -> %ux%u patches, %u rows; tower on the host reference (FP32)\n", image.width, image.height,
                 grid.grid_w, grid.grid_h, layout.rows());
    const auto t2 = clock::now();
    const vis::EncoderConfig config = adapter.config();
    const vis::EncoderOutput hidden = backend.encode(grid, adapter.positions(config, weights, grid));
    if (!hidden_out.empty()) write_values(hidden_out, hidden.hidden);
    const std::vector<float> wide = adapter.project_f32(hidden, grid, backend);
    vis::ProjectedRows projected;
    projected.width = tower.model.projection;
    projected.rows = layout.rows();
    projected.bf16 = vis::to_bf16_rows(wide.data(), wide.size());
    const auto t3 = clock::now();

    const std::string producer = adapter.identity() + "|" + backend.arithmetic();
    strix::Sha256Fast sha;
    sha.update(std::as_bytes(std::span<const char>(producer.data(), producer.size() + 1U)));
    sha.update(std::span<const std::byte>(file));
    const strix::session::EmbedRows rows = vis::span_embed_rows(layout, projected, sha.finalize().bytes);
    strix::session::write_embed_rows_file(argv[4], rows);
    {   // The merged grid beside the rows (the rows file holds 1D spans): strix-hip-decode-token --image-rows reads it.
        std::ofstream g(std::string(argv[4]) + ".grid", std::ios::trunc);
        g << layout.grid_h << ' ' << layout.grid_w << '\n';
        if (!g) throw std::runtime_error("cannot write the grid file");
    }
    if (!f32_out.empty()) write_values(f32_out, wide);
    std::printf("rows %u width %u grid %ux%u token %u -> %s (load %.2f s, preprocess %.2f s, encode %.2f s)\n", rows.rows, rows.width,
                layout.grid_w, layout.grid_h, rows.real_token_id, argv[4], seconds(t0, t1), seconds(t1, t2), seconds(t2, t3));
    std::printf("identity %s\n", producer.c_str());
    return 0;
}

// Text token ids (whitespace separated, as --prompt-ids reads them): the one image placeholder becomes the rows of the
// file (one image token per row); the vision start / end markers stay where the chat template put them.
int expand(int argc, char** argv) {
    if (argc != 5) throw std::invalid_argument("expand IN.ids OUT.ids IMAGE.rows");
    const auto lm = qv::qwen4_35b_a3b_binding();
    const auto rows = strix::session::read_embed_rows_file(argv[4], lm.hidden);
    if (rows.real_token_id != lm.image_token) throw std::invalid_argument("the rows file was made for another image token");
    std::ifstream in(argv[2]);
    if (!in) throw std::runtime_error(std::string("cannot open ") + argv[2]);
    std::vector<std::uint32_t> ids;
    for (unsigned long long v = 0; in >> v;) {
        if (v > 0xffffffffULL) throw std::invalid_argument("token id out of range");
        ids.push_back(static_cast<std::uint32_t>(v));
    }
    const auto out = qv::expand_image_placeholders(ids, lm.image_token, {rows.rows});
    std::ofstream o(argv[3], std::ios::trunc);
    for (const auto id : out.ids) o << id << '\n';
    if (!o) throw std::runtime_error(std::string("cannot write ") + argv[3]);
    std::printf("prompt %zu -> %zu tokens, image rows at %zu\n", ids.size(), out.ids.size(), out.span_first[0]);
    return 0;
}

#if defined(STRIX_QWEN_VISION_HIP) || defined(STRIX_QWEN_VISION_CUDA)
struct Agreement {
    double cos_min = 1.0, rel_l2 = 0.0;
};
Agreement compare(const std::vector<float>& device, const std::vector<float>& host, std::size_t width) {
    if (device.size() != host.size() || width == 0 || host.size() % width != 0) throw std::runtime_error("gate: extents differ");
    Agreement a;
    double diff = 0.0, norm = 0.0;
    for (std::size_t r = 0; r < host.size() / width; ++r) {
        double dot = 0.0, dd = 0.0, hh = 0.0;
        for (std::size_t j = r * width; j < (r + 1) * width; ++j) {
            const double d = device[j], h = host[j];
            dot += d * h; dd += d * d; hh += h * h;
            diff += (d - h) * (d - h); norm += h * h;
        }
        a.cos_min = std::min(a.cos_min, dd > 0.0 && hh > 0.0 ? dot / std::sqrt(dd * hh) : (dd == hh ? 1.0 : 0.0));
    }
    a.rel_l2 = norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
    return a;
}

int gate(int argc, char** argv) {
    if (argc < 4) throw std::invalid_argument("gate MMPROJ.gguf IMAGE [--cos-min C] [--rel-max R] [--device-hidden FILE] [--device-rows FILE]");
    std::string hidden_out, rows_out;
    double cos_min = 0.999, rel_max = 0.02;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cos-min" && i + 1 < argc) cos_min = std::stod(argv[++i]);
        else if (a == "--rel-max" && i + 1 < argc) rel_max = std::stod(argv[++i]);
        else if (a == "--device-hidden" && i + 1 < argc) hidden_out = argv[++i];
        else if (a == "--device-rows" && i + 1 < argc) rows_out = argv[++i];
        else throw std::invalid_argument("unknown option " + a);
    }
    if (!hidden_out.empty() && hidden_out == rows_out) throw std::invalid_argument("gate: device output paths must differ");
    Tower tower(argv[2]);
    qv::VisionAdapter adapter(tower.model, tower.sha, qv::qwen4_35b_a3b_binding());
    vis::EncoderWeights weights;
    adapter.bind(tower.source, weights);
    const vis::EncoderConfig config = adapter.config();
    const vis::DecodeLimits limits;
    const std::vector<std::byte> file = read_bytes(argv[3], limits.max_bytes);
    const vis::Image image = vis::decode(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(file.data()), file.size()), limits);
    const vis::PatchGrid grid = adapter.patches(image);
    const vis::PositionInputs positions = adapter.positions(config, weights, grid);
    std::string why;
#if defined(STRIX_QWEN_VISION_HIP)
    if (!vis::hip_supported(config, &why)) throw std::runtime_error("gate: the HIP tower does not take this shape: " + why);
    vis::EncoderOptions vision_tower_options;
    vision_tower_options.packed_cell_projector = true;  // the Qwen merger: the arithmetic identity states the projector that runs
    vis::Encoder device(config, vision_tower_options);
    const char* backend = "hip";
#else
    if (!vis::cuda_supported(config, &why)) throw std::runtime_error("gate: the CUDA tower does not take this shape: " + why);
    vis::CudaEncoder device(config);
    const char* backend = "cuda";
#endif
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    device.load(weights);
    const auto t1 = clock::now();
    const vis::EncoderOutput dev_hidden = device.encode(grid, positions);
    const std::vector<float> dev_rows = adapter.project_f32(dev_hidden, grid, device);
    const auto t2 = clock::now();
    vis::ReferenceEncoder host(config, weights);
    const vis::EncoderOutput host_hidden = host.encode(grid, positions);
    const std::vector<float> host_rows = adapter.project_f32(host_hidden, grid, host);
    const auto t3 = clock::now();
    const Agreement h = compare(dev_hidden.hidden, host_hidden.hidden, tower.model.width);
    const Agreement r = compare(dev_rows, host_rows, tower.model.projection);
    if (!hidden_out.empty()) write_values(hidden_out, dev_hidden.hidden);
    if (!rows_out.empty()) write_values(rows_out, dev_rows);
    const bool pass = r.cos_min >= cos_min && r.rel_l2 <= rel_max;
    const auto ms = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::printf("qwen4 vision gate %s: image %dx%d, %ux%u patches, %zu rows | tower cos_min %.7f rel_l2 %.3e | rows cos_min %.7f rel_l2 %.3e"
                " | load %.0f ms, device encode %.0f ms, host %.0f ms | arithmetic %s | %s (cos >= %g, rel <= %g)\n",
                backend, image.width, image.height, grid.grid_w, grid.grid_h, host_rows.size() / tower.model.projection, h.cos_min, h.rel_l2,
                r.cos_min, r.rel_l2, ms(t0, t1), ms(t1, t2), ms(t2, t3), device.arithmetic(), pass ? "PASS" : "FAIL", cos_min, rel_max);
    return pass ? 0 : 3;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "describe" && argc == 3) return describe(argv[2]);
        if (mode == "encode") return encode(argc, argv);
        if (mode == "expand") return expand(argc, argv);
#if defined(STRIX_QWEN_VISION_HIP) || defined(STRIX_QWEN_VISION_CUDA)
        if (mode == "gate") return gate(argc, argv);
#endif
        std::fprintf(stderr, "usage: %s describe MMPROJ.gguf\n       %s encode MMPROJ.gguf IMAGE OUT.rows [--f32 F] [--patches F] [--hidden F] [--grid F]\n",
                     argv[0], argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-qwen4-vision: %s\n", e.what());
        return 1;
    }
}
