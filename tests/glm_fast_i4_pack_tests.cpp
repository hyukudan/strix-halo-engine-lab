// GLM fast_i4 pack manifest: bound to the checkpoint content, not to metadata (host-only, Linux).
//   - a weight byte changed with the same shard names and sizes invalidates the pack;
//   - the same content under another directory keeps it;
//   - a format 1 manifest (metadata-only model digest) is refused;
//   - the 76-byte safetensors counterexample: the format 1 digest collides, the content identity does not.
#include "glm/engine/glm_fast_i4_pack.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <unistd.h>

namespace fs = std::filesystem;
namespace i4 = strix::glm::engine::fast_i4;

namespace {

int checks = 0, failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        ++checks;                                                             \
        if (!(c)) {                                                           \
            ++failures;                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                     \
    } while (0)

// The format 1 digest, kept verbatim as the reference of what the old manifest could distinguish.
std::uint64_t legacy_model_digest(const std::string& dir) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&](const std::string& s) {
        for (const char ch : s) h = (h ^ static_cast<unsigned char>(ch)) * 0x100000001b3ULL;
    };
    for (const char* f : {"config.json", "model.safetensors.index.json"}) {
        std::ifstream in(dir + "/" + f, std::ios::binary);
        mix(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
    }
    std::vector<std::pair<std::string, std::uint64_t>> shards;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.is_regular_file() && e.path().extension() == ".safetensors") shards.emplace_back(e.path().filename().string(), e.file_size());
    std::sort(shards.begin(), shards.end());
    for (const auto& [n, s] : shards) mix(n + ":" + std::to_string(s) + ";");
    return h;
}

void write_file(const fs::path& p, const std::string& bytes) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out << bytes;
}

// 76-byte safetensors: u64 header length 60, a 60-byte JSON header for one F16 tensor "w" of 4 values (8 bytes).
std::string tiny_safetensors(char fill) {
    std::string json = "{\"w\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    json.append(60 - json.size(), ' ');
    std::string out(8, '\0');
    out[0] = static_cast<char>(json.size());
    out += json;
    out.append(8, fill);
    return out;
}

void make_model(const fs::path& dir, char fill) {
    fs::create_directories(dir);
    write_file(dir / "config.json", "{\"model_type\":\"glm\"}");
    write_file(dir / "model.safetensors.index.json", "{\"weight_map\":{\"w\":\"model-00001.safetensors\"}}");
    write_file(dir / "model-00001.safetensors", tiny_safetensors(fill));
}

i4::Pack open_pack(const fs::path& model, const fs::path& packdir, bool write, unsigned rank = 0) {
    ::setenv("STRIX_GLM_FAST_I4_PACK", packdir.c_str(), 1);
    ::setenv("STRIX_GLM_FAST_I4_PACK_WRITE", write ? "1" : "0", 1);
    return i4::Pack::open(model.string(), rank, 2, 1536, 3, "none", "fast_full");
}

}  // namespace

int main() {
    ::setenv("STRIX_HASH_CACHE", "0", 1);  // every identity is a full read: no persistent cache state under test
    const fs::path root = fs::temp_directory_path() / ("strix_glm_fast_i4_pack_tests_" + std::to_string(::getpid()));
    fs::remove_all(root);
    const fs::path a = root / "a", b = root / "b", moved = root / "elsewhere" / "renamed_model", packdir = root / "pack";
    make_model(a, 'A');
    make_model(b, 'B');  // same names and sizes, one weight region differs (8 bytes of fill)
    fs::create_directories(moved.parent_path());
    fs::copy(a, moved, fs::copy_options::recursive);

    CHECK(fs::file_size(a / "model-00001.safetensors") == 76);
    // 1. The metadata-only digest collides; the content identity does not.
    CHECK(legacy_model_digest(a.string()) == legacy_model_digest(b.string()));
    CHECK(i4::content_identity_hex(a.string()) != i4::content_identity_hex(b.string()));
    CHECK(i4::content_identity_hex(a.string()).size() == 64);
    // 2. One byte of a shard, name and size kept.
    {
        const fs::path c = root / "c";
        fs::copy(a, c, fs::copy_options::recursive);
        std::string shard = tiny_safetensors('A');
        shard[75] ^= 1;
        write_file(c / "model-00001.safetensors", shard);
        CHECK(legacy_model_digest(a.string()) == legacy_model_digest(c.string()));
        CHECK(i4::content_identity_hex(a.string()) != i4::content_identity_hex(c.string()));
    }
    // 3. The identity follows the content, not the path.
    CHECK(i4::content_identity_hex(a.string()) == i4::content_identity_hex(moved.string()));

    // Build a pack for model A (one stored layer), the way the engine does.
    {
        auto p = open_pack(a, packdir, true);
        CHECK(!p.dir.empty() && p.layers.empty());
        fs::create_directories(p.dir);
        write_file(fs::path(p.dir) / "L3.i4", std::string(16, 'x'));
        p.layers[3] = {16, 0x1234};
        p.save_manifest();
    }
    CHECK(open_pack(a, packdir, false).has(3));
    // a weight byte changed, names and sizes kept: the pack is stale and is not overwritten
    {
        auto p = open_pack(b, packdir, true);
        CHECK(!p.has(3));
        CHECK(!p.write);
    }
    // moved / renamed directory, same content: still valid
    CHECK(open_pack(moved, packdir, false).has(3));
    // another rank slice is another pack
    CHECK(!open_pack(a, packdir, false, 1).has(3));

    // 4. A format 1 manifest (metadata-only digest) is refused, even for the unchanged model.
    {
        const std::string rank_dir = open_pack(a, packdir, false).dir;
        std::ifstream in(rank_dir + "/manifest.txt");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        const auto nl = text.find("rank ");
        CHECK(nl != std::string::npos);
        char legacy_digest[17];
        std::snprintf(legacy_digest, sizeof(legacy_digest), "%016llx", static_cast<unsigned long long>(legacy_model_digest(a.string())));
        const std::string old_manifest = std::string(i4::kLegacyFormatLine) + "model " + legacy_digest + "\n" + text.substr(nl);
        write_file(rank_dir + "/manifest.txt", old_manifest);
        auto p = open_pack(a, packdir, true);
        CHECK(!p.has(3));
        CHECK(!p.write);
    }
    // 5. The header binds every determinant of the packed bytes.
    const std::string h0 = i4::header_text("00", 0, 2, 64, 3, "none", "fast_full");
    CHECK(h0 != i4::header_text("01", 0, 2, 64, 3, "none", "fast_full"));
    CHECK(h0 != i4::header_text("00", 1, 2, 64, 3, "none", "fast_full"));
    CHECK(h0 != i4::header_text("00", 0, 4, 64, 3, "none", "fast_full"));
    CHECK(h0 != i4::header_text("00", 0, 2, 32, 3, "none", "fast_full"));
    CHECK(h0 != i4::header_text("00", 0, 2, 64, 2, "none", "fast_full"));
    CHECK(h0 != i4::header_text("00", 0, 2, 64, 3, "none", ""));
    CHECK(h0.compare(0, std::strlen(i4::kFormatLine), i4::kFormatLine) == 0);
    // 6. A missing shard set is an error, not an empty digest.
    {
        const fs::path empty = root / "empty";
        fs::create_directories(empty);
        write_file(empty / "config.json", "{}");
        bool threw = false;
        try {
            (void)i4::content_identity_hex(empty.string());
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }

    fs::remove_all(root);
    std::printf("glm fast_i4 pack tests: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
