#include "strix/models/nemochonk/nano_draft_v2_device.hpp"

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
namespace v2 = strix::models::nemochonk::nano_draft_v2;
using strix::core::sha256_hex;

// Golden tensor_layout() output, teacher_dim=11 (33 columns), vocab=7.
struct Row {
    const char* name;
    const char* shape;
    unsigned half, half_bytes, fp8, fp8_bytes, scale, scale_bytes, mx, mx_bytes;
};
constexpr Row rows[] = {
    {"decoder.bias_hh_l0", "4608", 19016192, 18432, 9568000, 18432, 0, 0, 5101056, 18432},
    {"decoder.bias_hh_l1", "4608", 47364608, 18432, 23797504, 18432, 0, 0, 12658176, 18432},
    {"decoder.bias_ih_l0", "4608", 18997760, 18432, 9549568, 18432, 0, 0, 5082624, 18432},
    {"decoder.bias_ih_l1", "4608", 47346176, 18432, 23779072, 18432, 0, 0, 12639744, 18432},
    {"decoder.weight_hh_l0", "4608,1536", 4841984, 14155776, 2471680, 7077888, 2453248, 18432, 1322496, 3760128},
    {"decoder.weight_hh_l1", "4608,1536", 33190400, 14155776, 16701184, 7077888, 16682752, 18432, 8879616, 3760128},
    {"decoder.weight_ih_l0", "4608,512", 123392, 4718592, 93952, 2359296, 75520, 18432, 69120, 1253376},
    {"decoder.weight_ih_l1", "4608,1536", 19034624, 14155776, 9604864, 7077888, 9586432, 18432, 5119488, 3760128},
    {"embedding.weight", "7,512", 116224, 7168, 71936, 3584, 71680, 28, 67072, 1904},
    {"fuse.0.weight", "33", 8448, 132, 8448, 132, 0, 0, 8448, 132},
    {"fuse.1.weight", "1536,33", 8704, 101376, 14848, 50688, 8704, 6144, 8704, 52224},
    {"fuse.2.weight", "1536", 110080, 6144, 65536, 6144, 0, 0, 60928, 6144},
    {"norm.weight", "1536", 47383040, 6144, 23815936, 6144, 0, 0, 12676608, 6144},
    {"project.weight", "512,1536", 47389184, 1572864, 23824128, 786432, 23822080, 2048, 12682752, 417792},
    {"tap_logits", "3", 8192, 12, 8192, 12, 0, 0, 8192, 12},
};

void check(bool pass) {
    if (!pass) throw std::runtime_error("V2 assertion failed");
}

template<class F>
void rejects(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("accepted malformed V2 bundle");
}

std::string prefix(const std::string& json, unsigned version = 2) {
    std::string result = "NANODRFT";
    for (auto n : {version, static_cast<unsigned>(json.size())})
        for (unsigned shift = 0; shift < 32; shift += 8)
            result += static_cast<char>((n >> shift) & 255);
    result += json;
    check(result.size() <= 8192);
    result.resize(8192);
    return result;
}

std::string manifest(std::string_view fmt, unsigned bytes) {
    std::ostringstream s;
    s << R"({"alignment":256,"arch_id":"Gru1536L2Factorized512","byte_order":"little","file_bytes":)"
      << bytes << R"(,"format":")" << fmt << R"(","gru_gates":["reset","update","new"],)"
      << R"("layers":2,"magic":"NANODRFT","order":"C","output_weight":"embedding.weight","residual":true,)"
      << R"("tap_mix":[1.0,1.0,1.0],"taps":[2,20,39],"teacher_dim":11,"tensors":{)";
    for (const auto& r : rows) {
        if (&r != rows) s << ',';
        s << '"' << r.name << R"(":{)";
        if (!r.scale) s << R"("dtype":"float32")";
        else if (fmt == "fp16") s << R"("dtype":"float16")";
        else if (fmt == "fp8") s << R"("dtype":"float8_e4m3fn")";
        else s << R"("block":"E8M0 then 16 E2M1 bytes, low i high i+16","block_elements":32,"dtype":"mxfp4")";
        s << R"(,"nbytes":)" << (fmt == "fp16" ? r.half_bytes : fmt == "fp8" ? r.fp8_bytes : r.mx_bytes)
          << R"(,"offset":)" << (fmt == "fp16" ? r.half : fmt == "fp8" ? r.fp8 : r.mx);
        if (r.scale && fmt == "fp8")
            s << R"(,"scale_dtype":"float32","scale_nbytes":)" << r.scale_bytes
              << R"(,"scale_offset":)" << r.scale << R"(,"scale_rule":"multiply_per_row")";
        if (r.scale && fmt == "mxfp4") s << R"(,"row_padding":"zero")";
        s << R"(,"shape":[)" << r.shape << "]}";
    }
    s << R"(},"version":2,"vocab":7,"vocab_rank":512,"width":1536})";
    return s.str();
}

void valid(v2::Format format, std::string_view name, unsigned bytes) {
    const auto h = v2::parse_header(prefix(manifest(name, bytes)), bytes);
    check(h.format == format && h.vocab == 7 && h.teacher_dim == 11 && h.tensors.size() == 15);
    for (const auto& r : rows) {
        const auto& t = h.tensors.at(r.name);
        if (name == "fp16") check(t.offset == r.half && t.nbytes == r.half_bytes);
        if (name == "mxfp4") check(t.offset == r.mx && t.nbytes == r.mx_bytes);
        if (name == "fp8") {
            check(t.offset == r.fp8 && t.nbytes == r.fp8_bytes);
            check(t.scale_offset == r.scale && t.scale_nbytes == r.scale_bytes);
        }
    }
}

void integrity() {
    constexpr unsigned size = 13100544;
    std::string payload(size - 8192, '\0');
    auto json = manifest("mxfp4", size);
    json.insert(json.find("\"tap_mix\""), "\"sha256\":\"" + sha256_hex(payload.data(), payload.size()) + "\",");
    json.insert(json.find("\"layers\""), "\"header_sha256\":\"" + std::string(64, '0') + "\",");
    auto file = prefix(json);
    const auto pos = file.find(std::string(64, '0'));
    file.replace(pos, 64, sha256_hex(file.data(), file.size()));
    file += payload;
    check(v2::load(file).sha256.size() == 64);
    file.back() = 1;
    rejects([&] { v2::load(file); });
    file[pos] = file[pos] == '0' ? '1' : '0';
    rejects([&] { v2::parse_header(file, size); });
    file[pos] = 'z';
    rejects([&] { v2::parse_header(file, size); });
}

void malformed() {
    constexpr unsigned size = 48962048;
    const auto json = manifest("fp16", size);
    const auto good = prefix(json);
    auto bad = [&](const std::string& data) { rejects([&] { v2::parse_header(data, size); }); };
    bad(good.substr(0, 15));
    bad(good.substr(0, 8191));
    bad(std::string(good).replace(0, 1, "X"));
    bad(std::string(good).replace(12, 4, 4, '\xff'));
    bad(std::string(good).replace(8191, 1, "x"));
    bad(prefix(json, 1));
    rejects([&] { v2::parse_header(good, size - 1); });
    rejects([&] { v2::load(good); });
    const std::string v1 = R"({"version":1,"format":"fp16","config":{},"alignment":256,"tensors":{}})";
    bad(prefix(v1, 1).substr(0, 4096));
    bad(prefix(v1, 2));
    auto change = [&](std::string from, std::string to) {
        bad(prefix(std::string(json).replace(json.find(from), from.size(), to)));
    };
    change("Factorized512", "Factorized768");
    change("fp16", "bf16");
    change("\"width\":1536", "\"width\":1024");
    change("\"vocab_rank\":512", "\"vocab_rank\":768");
    change("\"vocab\":7", "\"vocab\":0");
    change("\"teacher_dim\":11", "\"teacher_dim\":4294967296");
    change("116224", "8192");
    change("116224", "18446744073709551615");
    change("101376", "18446744073709551616");
    change("1536,33", "1536,32");
    change("\"version\":2", "\"version\":1");
}
} // namespace

static void device_arena() {
    v2::Header h{};
    h.format = v2::Format::mxfp4;
    h.file_bytes = 21;
    h.tensors["bias"] = {1, 0, 0, 4, 0, 0};
    h.tensors["matrix"] = {1, 32, 4, 17, 0, 0};
    std::vector<char> bytes(21);
    bytes[0] = 42;
    bytes[4] = char(160); // 2^33 cannot be represented in FP16.
    bytes[5] = 0x42;
    rejects([&] { v2::expand_device_matrices(h, bytes); });
    check(h.format == v2::Format::mxfp4 && bytes.size() == 21);
    bytes[4] = 127;
    v2::expand_device_matrices(h, bytes);
    check(h.format == v2::Format::fp16 && bytes.size() == 512 && bytes[0] == 42);
    check(h.tensors.at("matrix").offset == 256 && h.tensors.at("matrix").nbytes == 64);
    check(bytes[257] == 0x3c && bytes[289] == 0x40); // low/high nibble: 1 and 2
}

int main() {
    device_arena();
    valid(v2::Format::fp16, "fp16", 48962048);
    valid(v2::Format::fp8, "fp8", 24610560);
    valid(v2::Format::mxfp4, "mxfp4", 13100544);
    integrity();
    malformed();
    std::cout << "nano draft V2 loader tests passed\n";
}
