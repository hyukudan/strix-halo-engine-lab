#include "strix/cli/cli.hpp"
#include "strix/cli/model_store.hpp"
#include "strix/serve/json.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace cli = strix::cli;
namespace ms = strix::cli::model_store;
namespace fs = std::filesystem;

int g_checks = 0;
int g_failures = 0;

void expect(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << msg << '\n';
    }
}

template <class Fn>
void expect_refusal(Fn&& fn, std::string_view expected_substr, const std::string& msg) {
    ++g_checks;
    try {
        fn();
    } catch (const std::invalid_argument& err) {
        if (std::string_view(err.what()).find(expected_substr) != std::string_view::npos) return;
        ++g_failures;
        std::cerr << "FAIL: " << msg << " (got '" << err.what() << "', expected '" << expected_substr << "')\n";
        return;
    }
    ++g_failures;
    std::cerr << "FAIL: " << msg << " (expected std::invalid_argument)\n";
}

void write_bytes(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!out) throw std::runtime_error("failed to write test file: " + p.string());
}

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& tag) {
        path = fs::temp_directory_path() / ("strix_cli_pull_test_" + tag);
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

class DummyProbes final : public cli::DoctorProbes {
public:
    cli::Platform platform() const override { return cli::Platform::linux_host; }
    cli::Check os() const override { return {"os", cli::Status::ok, "test"}; }
    cli::Check cpu() const override { return {"cpu", cli::Status::ok, "test"}; }
    cli::Check ram() const override { return {"ram", cli::Status::ok, "test"}; }
    cli::Check runtime(std::string_view name) const override { return {std::string(name), cli::Status::skip, "test"}; }
    std::vector<std::string> architectures(std::string_view) const override { return {}; }
    cli::Check node(std::string_view name) const override { return {std::string(name), cli::Status::skip, "test"}; }
    cli::Check component(std::string_view name) const override { return {std::string(name), cli::Status::skip, "test"}; }
};

void test_parse_pull() {
    const auto req1 = cli::parse({"pull", "qwen3.8-flash", "--dry-run"});
    expect(req1.verb == cli::Verb::pull, "parse pull verb");
    expect(req1.model == "qwen3.8-flash", "parse pull model");
    expect(req1.dry_run, "parse pull --dry-run");
    expect(!req1.json, "parse pull default non-json");

    const auto req2 = cli::parse({"pull", "qwen", "--plan", "--json", "--profile=gsq", "--store-dir", "/tmp/store", "--catalog", "/tmp/cat.toml"});
    expect(req2.verb == cli::Verb::pull, "parse pull --plan verb");
    expect(req2.dry_run, "parse pull --plan sets dry_run");
    expect(req2.json, "parse pull --json");
    expect(req2.pull_profile == "gsq", "parse pull --profile=gsq");
    expect(req2.store_dir == "/tmp/store", "parse pull --store-dir");
    expect(req2.catalog == "/tmp/cat.toml", "parse pull --catalog");

    const auto req3 = cli::parse({"pull", "qwen", "--profile", "default"});
    expect(req3.pull_profile == "default", "parse pull --profile default");

    expect_refusal([] { (void)cli::parse({"pull"}); }, "requires MODEL", "pull without model refused");
    expect_refusal([] { (void)cli::parse({"pull", "--dry-run"}); }, "requires MODEL", "pull --dry-run without model refused");
    expect_refusal([] { (void)cli::parse({"pull", "qwen", "--dry-run", "--plan"}); }, "unexpected argument", "duplicate --dry-run/--plan refused");
    expect_refusal([] { (void)cli::parse({"pull", "qwen", "--profile="}); }, "requires a value", "empty --profile= refused");
    expect_refusal([] { (void)cli::parse({"pull", "qwen", "--profile", "a", "--profile", "b"}); }, "unexpected argument", "duplicate --profile refused");
    expect_refusal([] { (void)cli::parse({"pull", "qwen", "--store-dir"}); }, "requires a value", "--store-dir without value refused");
}

void test_pull_real_catalog_plan(const fs::path& repo_root) {
    TempDir store("real_catalog");
    DummyProbes probes;
    const cli::ExecutableExists exists = [](const auto&) { return true; };

    // Help text advertises strix pull.
    {
        std::ostringstream out;
        const int rc = cli::dispatch(cli::parse({"--help"}), "bin", repo_root, probes, exists, out);
        expect(rc == 0 && out.str().find("strix pull MODEL") != std::string::npos, "help documents strix pull");
    }

    // Offline --plan against real models/catalog.toml (human-readable).
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"pull", "qwen3.8-flash", "--plan", "--store-dir", store.path.string()}),
            "bin", repo_root, probes, exists, out);
        const std::string text = out.str();
        expect(rc == 0, "pull --plan exits 0");
        expect(text.find("qwen3.8-flash-next") != std::string::npos, "plan text shows model name");
        expect(text.find("https://huggingface.co/hyukudan/Qwen3.8-Flash-Next-GGUF-mirror/resolve/b056e49fcdf2f3251f956c8a89512397e2d2470d/") != std::string::npos,
               "plan text shows pinned HF URL");
        expect(text.find("8003d03db822cb089ab55caa5fff0f82f6f4199fe6ac58368bc9989365b6f8c2") != std::string::npos,
               "plan text shows pinned sha256");
    }

    // Offline --dry-run --json against real models/catalog.toml.
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"pull", "qwen", "--dry-run", "--json", "--store-dir", store.path.string()}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "pull --dry-run --json exits 0");
        const auto doc = strix::serve::parse_json(out.str());
        expect(doc.find("schema")->as_string() == "strix-pull-plan/v1", "json schema");
        expect(doc.find("status")->as_string() == "planned", "json dry-run status");
        expect(doc.find("dry_run")->as_bool(), "json dry_run true");
        expect(doc.find("model_id")->as_string() == "qwen3_8_flash_next", "json model_id");
        expect(doc.find("steps")->as_array().size() == 6, "json qwen default profile has 6 steps");
        expect(!doc.find("already_complete")->as_bool(), "json not already_complete in empty store");
    }

    // Unknown model & unknown profile rejected cleanly.
    expect_refusal([&] {
        std::ostringstream out;
        (void)cli::dispatch(cli::parse({"pull", "no-such-model", "--plan", "--store-dir", store.path.string()}),
                            "bin", repo_root, probes, exists, out);
    }, "unknown model", "unknown model refused");

    expect_refusal([&] {
        std::ostringstream out;
        (void)cli::dispatch(cli::parse({"pull", "qwen", "--profile", "no-such-profile", "--plan", "--store-dir", store.path.string()}),
                            "bin", repo_root, probes, exists, out);
    }, "unknown profile", "unknown profile refused");
}

void test_pull_resume_verify_and_offline_guard() {
    TempDir tmp("custom_catalog");
    const fs::path store_dir = tmp.path / "store";
    const fs::path catalog_path = tmp.path / "catalog.toml";
    const std::string model_bytes = "strix-pull-test-weights";
    const std::string model_sha = ms::sha256_hex(model_bytes);

    write_bytes(catalog_path,
        "schema = \"strix-catalog/v1\"\n"
        "[models.tiny_demo]\n"
        "name = \"tiny-demo\"\n"
        "aliases = [\"td\"]\n"
        "repo = \"org/tiny-demo\"\n"
        "revision = \"cafebabe\"\n"
        "[models.tiny_demo.files.model]\n"
        "path = \"tiny.gguf\"\n"
        "role = \"model\"\n"
        "sha256 = \"" + model_sha + "\"\n"
        "size_bytes = " + std::to_string(model_bytes.size()) + "\n"
        "required = true\n");

    DummyProbes probes;
    const cli::ExecutableExists exists = [](const auto&) { return true; };

    // 1. Partial .part file detected in --plan --json.
    write_bytes(store_dir / "tiny_demo" / "tiny.gguf.part", "strix-");
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"pull", "td", "--plan", "--json", "--store-dir", store_dir.string(), "--catalog", catalog_path.string()}),
            "bin", tmp.path, probes, exists, out);
        expect(rc == 0, "partial plan exits 0");
        const auto doc = strix::serve::parse_json(out.str());
        const auto& step = doc.find("steps")->as_array().at(0);
        expect(step.find("action")->as_string() == "download", "partial step action is download");
        expect(step.find("existing_part_bytes")->as_int() == 6, "partial .part byte count surfaced");
        expect(step.find("expected_sha256")->as_string() == model_sha, "expected sha256 surfaced");
        expect(step.find("url")->as_string() == "https://huggingface.co/org/tiny-demo/resolve/cafebabe/tiny.gguf", "exact URL surfaced");
    }

    // 2. When download backend is unavailable (e.g. curl missing), returns exit code 2 with clear actionable message.
    const ms::DownloadFn missing_curl = [](const ms::DownloadRequest&) -> ms::DownloadResult {
        return {false, true, 0, "curl not found on PATH; install curl or fetch the model files manually"};
    };
    {
        std::ostringstream out;
        const int rc = cli::dispatch_pull(
            cli::parse({"pull", "td", "--store-dir", store_dir.string(), "--catalog", catalog_path.string()}),
            tmp.path, out, missing_curl);
        expect(rc == 2, "missing curl pull returns exit code 2");
        expect(out.str().find("curl not found on PATH") != std::string::npos,
               "clear actionable message printed when download backend unavailable");
        expect(out.str().find("tiny.gguf.part (6 bytes)") != std::string::npos,
               "text output prints resumable .part info");
    }

    // 3. Non-dry-run with --json when backend unavailable emits valid JSON and returns 2.
    {
        std::ostringstream out;
        const int rc = cli::dispatch_pull(
            cli::parse({"pull", "td", "--json", "--store-dir", store_dir.string(), "--catalog", catalog_path.string()}),
            tmp.path, out, missing_curl);
        expect(rc == 2, "missing curl json pull returns 2");
        const auto doc = strix::serve::parse_json(out.str());
        expect(doc.find("status")->as_string() == "download_backend_unavailable", "json status download_backend_unavailable");
        expect(doc.find("message") != nullptr && !doc.find("message")->as_string().empty(), "json includes actionable message");
    }

    // 4. Resumable download from existing 6-byte .part file succeeds offline via mock downloader!
    {
        std::uint64_t observed_resume_offset = 0;
        const ms::DownloadFn resume_dl = [&](const ms::DownloadRequest& req) -> ms::DownloadResult {
            observed_resume_offset = req.resume_offset;
            std::ofstream f(req.part_path, std::ios::binary | std::ios::app);
            const std::string tail = model_bytes.substr(static_cast<std::size_t>(req.resume_offset));
            f.write(tail.data(), static_cast<std::streamsize>(tail.size()));
            return {true, false, 0, {}};
        };
        std::ostringstream out;
        const int rc = cli::dispatch_pull(
            cli::parse({"pull", "td", "--json", "--store-dir", store_dir.string(), "--catalog", catalog_path.string()}),
            tmp.path, out, resume_dl);
        expect(rc == 0, "resumed pull exits 0");
        expect(observed_resume_offset == 6, "resumed pull passed existing .part offset 6");
        const auto doc = strix::serve::parse_json(out.str());
        expect(doc.find("status")->as_string() == "completed", "resumed pull json status completed");
        expect(fs::exists(store_dir / "tiny_demo" / "tiny.gguf"), "resumed file promoted to dest_path");
        expect(!fs::exists(store_dir / "tiny_demo" / "tiny.gguf.part"), "resumed .part cleaned up");
        expect(ms::sha256_file_hex(store_dir / "tiny_demo" / "tiny.gguf") == model_sha, "resumed file sha256 matches");
    }

    // 5. Already-verified file -> non-dry-run pull via cli::dispatch succeeds offline with exit code 0!
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"pull", "td", "--json", "--store-dir", store_dir.string(), "--catalog", catalog_path.string()}),
            "bin", tmp.path, probes, exists, out);
        expect(rc == 0, "already-complete pull exits 0 without network");
        const auto doc = strix::serve::parse_json(out.str());
        expect(doc.find("status")->as_string() == "already_complete", "already_complete status");
        expect(doc.find("already_complete")->as_bool(), "already_complete true");
        expect(doc.find("steps")->as_array().at(0).find("action")->as_string() == "skip_verified", "verified file skipped");
    }

    // 6. Corrupt file -> plan reports redownload_corrupt, and SHA-256 mismatch during redownload is rejected.
    std::string corrupt = model_bytes;
    corrupt[0] = 'X';
    write_bytes(store_dir / "tiny_demo" / "tiny.gguf", corrupt);
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"pull", "td", "--plan", "--json", "--store-dir", store_dir.string(), "--catalog", catalog_path.string()}),
            "bin", tmp.path, probes, exists, out);
        expect(rc == 0, "corrupt plan exits 0");
        const auto doc = strix::serve::parse_json(out.str());
        expect(!doc.find("already_complete")->as_bool(), "corrupt file not already_complete");
        expect(doc.find("steps")->as_array().at(0).find("action")->as_string() == "redownload_corrupt",
               "corrupt file flagged as redownload_corrupt");
    }
    {
        const ms::DownloadFn bad_dl = [&](const ms::DownloadRequest& req) -> ms::DownloadResult {
            std::string wrong = model_bytes;
            wrong[0] = 'Y';
            write_bytes(req.part_path, wrong);
            return {true, false, 0, {}};
        };
        std::ostringstream out;
        const int rc = cli::dispatch_pull(
            cli::parse({"pull", "td", "--json", "--store-dir", store_dir.string(), "--catalog", catalog_path.string()}),
            tmp.path, out, bad_dl);
        expect(rc == 1, "sha256 mismatch returns exit code 1");
        const auto doc = strix::serve::parse_json(out.str());
        expect(doc.find("status")->as_string() == "failed", "sha256 mismatch status failed");
        expect(doc.find("message")->as_string().find("sha256 mismatch") != std::string::npos,
               "sha256 mismatch message surfaced");
        expect(!fs::exists(store_dir / "tiny_demo" / "tiny.gguf.part"), "corrupt .part cleaned up on mismatch");
    }

    // 7. Redownload corrupt with valid payload atomically replaces corrupt file.
    {
        std::uint64_t redownload_offset = 999;
        const ms::DownloadFn good_dl = [&](const ms::DownloadRequest& req) -> ms::DownloadResult {
            redownload_offset = req.resume_offset;
            write_bytes(req.part_path, model_bytes);
            return {true, false, 0, {}};
        };
        std::ostringstream out;
        const int rc = cli::dispatch_pull(
            cli::parse({"pull", "td", "--json", "--store-dir", store_dir.string(), "--catalog", catalog_path.string()}),
            tmp.path, out, good_dl);
        expect(rc == 0, "redownload_corrupt with valid bytes exits 0");
        expect(redownload_offset == 0, "redownload_corrupt starts from offset 0");
        expect(ms::sha256_file_hex(store_dir / "tiny_demo" / "tiny.gguf") == model_sha,
               "redownload_corrupt atomically replaced corrupt file");
    }
}

} // namespace

int main(int argc, char** argv) try {
    const fs::path repo_root = (argc >= 2) ? fs::path(argv[1]) : fs::current_path();
    test_parse_pull();
    test_pull_real_catalog_plan(repo_root);
    test_pull_resume_verify_and_offline_guard();
    std::cout << g_checks << " checks, " << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
} catch (const std::exception& err) {
    std::cerr << "cli_pull_tests: " << err.what() << '\n';
    return 1;
}
