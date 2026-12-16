#include "strix/weight/file_receipt.hpp"

#include <chrono>
#include <iostream>

namespace fs = std::filesystem;
using namespace strix::weight;

int main() {
    const auto dir = fs::temp_directory_path() / ("receipt-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(dir)) return 1;
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{dir};
    const auto model = (dir / "model").string(), receipt = (dir / "receipt").string();
    const std::string hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    std::ofstream(model) << "abc";
    const auto time = fs::last_write_time(model);
    std::shared_ptr<const Source> file;
    if (!open_source(model, file)) return 1;
    const auto prefix = "{\"sha256\":\"" + hash + "\",\"admitted_sha256\":\"" + hash +
                        "\",\"bytes\":3,\"mtime_ns\":" + std::to_string(source_mtime_ns(*file)) + ",";
    const auto check = [&](const std::string& tail, bool accept) {
        std::ofstream(receipt) << prefix << tail;
        try {
            const auto admitted = admit_file(model, receipt, 3, hash);
            if (accept && source_file_key(*admitted) == source_file_key(*file)) return;
        } catch (const std::exception&) {
            if (!accept) return;
        }
        throw std::runtime_error("wrong admission: " + tail);
    };
    const std::string good = R"("match": true})";
    check(good, true);
    const auto held = admit_file(model, receipt, 3, hash);
    verify_admitted_file(held);
    check(R"("match":"true"})", false);
    check(R"("nested":{"match":true}})", false);
    check(R"("match":true,"m\u0061tch":false})", false);
    check(good + "garbage", false);
    std::ofstream(model) << "abd";
    fs::last_write_time(model, time);
    bool changed = false;
    try { verify_admitted_file(held); }
    catch (const std::runtime_error&) { changed = true; }
    if (!changed) throw std::runtime_error("changed held file accepted");
    check(good, false);
    std::ofstream(model) << "ab";
    check(good, false);

    // Self-describing receipt admission (used for 1214 / non-1017 checkpoints): validates match, size, mtime, hex SHA-256 and content.
    std::ofstream(model) << "abc";
    std::shared_ptr<const Source> file2;
    if (!open_source(model, file2)) return 1;
    const auto prefix2 = "{\"sha256\":\"" + hash + "\",\"admitted_sha256\":\"" + hash +
                         "\",\"bytes\":3,\"mtime_ns\":" + std::to_string(source_mtime_ns(*file2)) + ",";
    std::ofstream(receipt) << prefix2 << good;
    if (read_receipt_sha256(receipt) != hash) throw std::runtime_error("read_receipt_sha256 mismatch");
    std::string out_sha;
    const auto held2 = admit_file_from_receipt(model, receipt, &out_sha);
    if (out_sha != hash || source_file_key(*held2) != source_file_key(*file2))
        throw std::runtime_error("admit_file_from_receipt failed on valid file");
    verify_admitted_file(held2);
    out_sha.clear();
    const auto trusted = admit_file_from_receipt(model, receipt, &out_sha, true);
    if (out_sha != hash || source_file_key(*trusted) != source_file_key(*file2))
        throw std::runtime_error("trusted metadata mismatch");
    std::ofstream(receipt) << prefix2 << "\"match\":false}";
    try {
        (void)admit_file_from_receipt(model, receipt, nullptr, true);
        return 1;
    } catch (const std::runtime_error&) {}
    std::ofstream(receipt) << prefix2 << good;
    std::ofstream(model) << "abd";
    bool rejected = false;
    try { (void)admit_file_from_receipt(model, receipt); }
    catch (const std::runtime_error&) { rejected = true; }
    if (!rejected) throw std::runtime_error("admit_file_from_receipt accepted tampered content");
    std::cout << "file receipt tests passed\n";
}
