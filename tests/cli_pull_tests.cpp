#include "strix/cli/cli.hpp"
#include "strix/cli/model_store.hpp"
#include "strix/serve/json.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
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
    std::vector<std::string> hip_archs;
    cli::Platform platform() const override { return cli::Platform::linux_host; }
    cli::Check os() const override { return {"os", cli::Status::ok, "test"}; }
    cli::Check cpu() const override { return {"cpu", cli::Status::ok, "test"}; }
    cli::Check ram() const override { return {"ram", cli::Status::ok, "test"}; }
    cli::Check runtime(std::string_view name) const override { return {std::string(name), cli::Status::skip, "test"}; }
    std::vector<std::string> architectures(std::string_view backend) const override {
        return backend == "hip" ? hip_archs : std::vector<std::string>{};
    }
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

    // 8. strix models list --installed, verify, and rm lifecycle.
    {
        // Parsing checks & refusals.
        const auto mlist = cli::parse({"models", "list", "--installed", "--json", "--store-dir", store_dir.string(),
                                       "--catalog", catalog_path.string()});
        expect(mlist.verb == cli::Verb::models && mlist.models_action == cli::ModelsAction::list && mlist.models_installed,
               "parse models list --installed");
        const auto mver = cli::parse({"models", "verify", "td", "--profile=default", "--json"});
        expect(mver.verb == cli::Verb::models && mver.models_action == cli::ModelsAction::verify &&
               mver.model == "td" && mver.pull_profile == "default", "parse models verify");
        const auto mrm = cli::parse({"models", "rm", "td", "--json"});
        expect(mrm.verb == cli::Verb::models && mrm.models_action == cli::ModelsAction::rm && mrm.model == "td",
               "parse models rm");
        expect_refusal([] { (void)cli::parse({"models", "list", "--store-dir", "/tmp"}); },
                       "require --installed", "models list --store-dir requires --installed");
        expect_refusal([] { (void)cli::parse({"models", "verify"}); }, "requires MODEL", "models verify requires MODEL");
        expect_refusal([] { (void)cli::parse({"models", "rm"}); }, "requires MODEL", "models rm requires MODEL");

        // models list --installed --json sees tiny_demo.
        {
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"models", "list", "--installed", "--json", "--store-dir", store_dir.string(),
                            "--catalog", catalog_path.string()}),
                "bin", tmp.path, probes, exists, out);
            expect(rc == 0, "models list --installed exits 0");
            const auto arr = strix::serve::parse_json(out.str()).as_array();
            expect(arr.size() == 1, "models list --installed finds 1 model");
            expect(arr[0].find("model_id")->as_string() == "tiny_demo", "installed model_id");
            expect(arr[0].find("model_name")->as_string() == "tiny-demo", "installed model_name");
            expect(arr[0].find("in_catalog")->as_bool(), "installed in_catalog true");
            expect(arr[0].find("file_count")->as_int() == 1, "installed file_count 1");
            expect(arr[0].find("total_bytes")->as_int() == static_cast<std::int64_t>(model_bytes.size()), "installed total_bytes");
        }

        // models verify passes when file matches sha256.
        {
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"models", "verify", "td", "--json", "--store-dir", store_dir.string(),
                            "--catalog", catalog_path.string()}),
                "bin", tmp.path, probes, exists, out);
            expect(rc == 0, "models verify passes on valid model");
            const auto doc = strix::serve::parse_json(out.str());
            expect(doc.find("schema")->as_string() == "strix-model-verify/v1", "verify schema");
            expect(doc.find("ok")->as_bool(), "verify ok true");
            expect(doc.find("files")->as_array().at(0).find("state")->as_string() == "ok", "verify file state ok");
        }

        // models verify fails (rc=1) when file is corrupted.
        write_bytes(store_dir / "tiny_demo" / "tiny.gguf", "corrupted-payload-bytes");
        {
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"models", "verify", "td", "--json", "--store-dir", store_dir.string(),
                            "--catalog", catalog_path.string()}),
                "bin", tmp.path, probes, exists, out);
            expect(rc == 1, "models verify returns 1 on corrupt file");
            const auto doc = strix::serve::parse_json(out.str());
            expect(!doc.find("ok")->as_bool(), "verify ok false on corrupt");
            expect(doc.find("files")->as_array().at(0).find("state")->as_string() == "hash_mismatch",
                   "verify reports hash_mismatch");
        }

        // models rm removes by alias and returns 0; second rm returns 1.
        {
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"models", "rm", "td", "--json", "--store-dir", store_dir.string(),
                            "--catalog", catalog_path.string()}),
                "bin", tmp.path, probes, exists, out);
            expect(rc == 0, "models rm exits 0 when removed");
            const auto doc = strix::serve::parse_json(out.str());
            expect(doc.find("schema")->as_string() == "strix-model-rm/v1", "rm schema");
            expect(doc.find("removed")->as_bool(), "rm removed true");
            expect(!fs::exists(store_dir / "tiny_demo"), "model dir deleted from store");
        }
        {
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"models", "rm", "td", "--json", "--store-dir", store_dir.string(),
                            "--catalog", catalog_path.string()}),
                "bin", tmp.path, probes, exists, out);
            expect(rc == 1, "models rm exits 1 when not installed");
            const auto doc = strix::serve::parse_json(out.str());
            expect(!doc.find("removed")->as_bool(), "rm removed false when absent");
        }
        // models rm works when --store-dir has a trailing slash (and still rejects path escapes).
        {
            write_bytes(store_dir / "tiny_demo" / "tiny.gguf", model_bytes);
            const std::string trailing_fwd = store_dir.string() + "/";
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"models", "rm", "td", "--json", "--store-dir", trailing_fwd,
                            "--catalog", catalog_path.string()}),
                "bin", tmp.path, probes, exists, out);
            expect(rc == 0, "models rm with trailing '/' exits 0");
            const auto doc = strix::serve::parse_json(out.str());
            expect(doc.find("removed")->as_bool(), "models rm with trailing '/' removed true");
            expect(!fs::exists(store_dir / "tiny_demo"), "models rm with trailing '/' deleted dir");
        }
#ifdef _WIN32
        {
            write_bytes(store_dir / "tiny_demo" / "tiny.gguf", model_bytes);
            const std::string trailing_back = store_dir.string() + "\\";
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"models", "rm", "td", "--json", "--store-dir", trailing_back,
                            "--catalog", catalog_path.string()}),
                "bin", tmp.path, probes, exists, out);
            expect(rc == 0, "models rm with trailing '\\\\' exits 0");
            expect(!fs::exists(store_dir / "tiny_demo"), "models rm with trailing '\\\\' deleted dir");
        }
#endif
        expect_refusal([&] {
            std::ostringstream out;
            (void)cli::dispatch(
                cli::parse({"models", "rm", "../escape", "--store-dir", store_dir.string() + "/",
                            "--catalog", catalog_path.string()}),
                "bin", tmp.path, probes, exists, out);
        }, "unsafe model id", "models rm still refuses path escape with trailing slash");
        {
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"models", "list", "--installed", "--store-dir", store_dir.string(),
                            "--catalog", catalog_path.string()}),
                "bin", tmp.path, probes, exists, out);
            expect(rc == 0 && out.str().find("no models installed") != std::string::npos,
                   "models list --installed text reports empty store");
        }
    }
}

void test_serve_and_run_auto_resolve_model_store(const fs::path& repo_root) {
    TempDir tmp("store_launch");
    const fs::path store_dir = tmp.path / "store";
    const fs::path catalog_path = tmp.path / "catalog.toml";
    const std::string gsq_bytes = "qwen-gsq-model-payload";
    const std::string def_bytes = "qwen-default-model-payload";

    write_bytes(catalog_path,
        "schema = \"strix-catalog/v1\"\n"
        "[models.qwen3_8_flash_next]\n"
        "name = \"qwen3.8-flash-next\"\n"
        "aliases = [\"qwen3.8-flash\", \"qwen\"]\n"
        "repo = \"org/qwen\"\n"
        "revision = \"deadbeef\"\n"
        "default_profile = \"default\"\n"
        "[models.qwen3_8_flash_next.files.model_default]\n"
        "path = \"Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf\"\n"
        "role = \"model\"\n"
        "sha256 = \"" + ms::sha256_hex(def_bytes) + "\"\n"
        "size_bytes = " + std::to_string(def_bytes.size()) + "\n"
        "required = true\n"
        "profiles = [\"default\"]\n"
        "[models.qwen3_8_flash_next.files.model_gsq]\n"
        "path = \"hybrid-q2.gguf\"\n"
        "role = \"model\"\n"
        "sha256 = \"" + ms::sha256_hex(gsq_bytes) + "\"\n"
        "size_bytes = " + std::to_string(gsq_bytes.size()) + "\n"
        "required = true\n"
        "profiles = [\"gsq\"]\n");

    DummyProbes probes;
    probes.hip_archs = {"gfx1151"};
    const cli::ExecutableExists exists = [](const auto&) { return true; };

    // 1. Before pull: explicit --store-dir gives actionable strix pull guidance.
    expect_refusal([&] {
        std::ostringstream out;
        (void)cli::dispatch(
            cli::parse({"serve", "qwen3.8-flash-next", "--store-dir", store_dir.string(),
                        "--catalog", catalog_path.string(), "--dry-run"}),
            "bin", repo_root, probes, exists, out);
    }, "strix pull qwen3.8-flash-next", "missing store model suggests strix pull");

    // 2. Pull default profile offline via mock downloader, then serve & run resolve it automatically!
    {
        const ms::DownloadFn dl = [&](const ms::DownloadRequest& req) -> ms::DownloadResult {
            write_bytes(req.part_path, def_bytes);
            return {true, false, 0, {}};
        };
        std::ostringstream out;
        const int rc = cli::dispatch_pull(
            cli::parse({"pull", "qwen3.8-flash-next", "--store-dir", store_dir.string(), "--catalog", catalog_path.string()}),
            repo_root, out, dl);
        expect(rc == 0, "pull qwen default profile succeeds");
    }
    const fs::path expected_default = store_dir / "qwen3_8_flash_next" / "Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf";
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"serve", "qwen3.8-flash-next", "--store-dir", store_dir.string(),
                        "--catalog", catalog_path.string(), "--dry-run"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "serve auto-resolves pulled model from store");
        expect(out.str().find(expected_default.string()) != std::string::npos,
               "serve dry-run includes resolved model_store path");
        expect(out.str().find("--http-serve") != std::string::npos, "serve dry-run launches HTTP route");
    }
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"run", "qwen3.8-flash-next", "--store-dir", store_dir.string(),
                        "--catalog", catalog_path.string(), "--dry-run", "--", "--generate", "16"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "run auto-resolves pulled model from store with engine flags after --");
        expect(out.str().find(expected_default.string()) != std::string::npos,
               "run dry-run includes resolved model_store path");
        expect(out.str().find("--generate") != std::string::npos && out.str().find("16") != std::string::npos,
               "run preserves engine args after --");
    }

    // 3. --store-profile selects alternate profile (gsq) without colliding with numerical --profile fast.
    write_bytes(store_dir / "qwen3_8_flash_next" / "hybrid-q2.gguf", gsq_bytes);
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"serve", "qwen3.8-flash-next", "--profile", "fast", "--store-profile=gsq",
                        "--store-dir", store_dir.string(), "--catalog", catalog_path.string(), "--dry-run"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "serve with --store-profile=gsq and --profile fast exits 0");
        expect(out.str().find("hybrid-q2.gguf") != std::string::npos, "serve --store-profile=gsq resolves hybrid-q2.gguf");
        expect(out.str().find("--profile") != std::string::npos && out.str().find("fast") != std::string::npos,
               "numerical --profile fast preserved");
    }

    // 4. Explicit --asset and positional asset after -- override model_store.
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"serve", "qwen3.8-flash-next", "--asset", "/custom/explicit.gguf",
                        "--store-dir", store_dir.string(), "--catalog", catalog_path.string(), "--dry-run"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "explicit --asset wins over model_store");
        expect(out.str().find("/custom/explicit.gguf") != std::string::npos, "dry-run uses explicit --asset");
        expect(out.str().find("Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf") == std::string::npos, "store path not injected when --asset set");
    }
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"serve", "qwen3.8-flash-next", "--store-dir", store_dir.string(),
                        "--catalog", catalog_path.string(), "--dry-run", "--", "/positional/override.gguf"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "positional asset after -- wins over model_store");
        expect(out.str().find("/positional/override.gguf") != std::string::npos, "dry-run uses positional asset");
        expect(out.str().find("Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf") == std::string::npos, "store path not injected when positional asset given");
    }

    // 5. serve --pair rejects --store-dir / --store-profile.
    expect_refusal([&] {
        std::ostringstream out;
        (void)cli::dispatch(
            cli::parse({"serve", "qwen3.8-flash-next", "--pair", "--replica", "http://a:8080",
                        "--replica", "http://b:8080", "--store-dir", store_dir.string(), "--dry-run"}),
            "bin", repo_root, probes, exists, out);
    }, "--pair routes to running workers", "serve --pair refuses --store-dir");

    // 6. Catalog aliases (qwen, qwen3.8-flash, ds41, glm, minimax) resolve in serve/run.
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"serve", "qwen", "--store-dir", store_dir.string(),
                        "--catalog", catalog_path.string(), "--dry-run"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "serve catalog alias 'qwen' exits 0");
        expect(out.str().find(expected_default.string()) != std::string::npos,
               "serve catalog alias 'qwen' resolves pulled model from store");
    }
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"run", "qwen3.8-flash", "--store-dir", store_dir.string(),
                        "--catalog", catalog_path.string(), "--dry-run", "--", "--generate", "8"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "run catalog alias 'qwen3.8-flash' exits 0");
        expect(out.str().find(expected_default.string()) != std::string::npos,
               "run catalog alias 'qwen3.8-flash' resolves pulled model from store");
        expect(out.str().find("--generate") != std::string::npos, "run alias preserves engine args");
    }
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"serve", "ds41", "--asset", "/tmp/ds41.gguf", "--dry-run",
                        "--", "--rank", "0", "--transport", "usb4auto"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "serve catalog alias 'ds41' resolves via real catalog");
        expect(out.str().find("strix-deepseek41-serve") != std::string::npos &&
                   out.str().find("/tmp/ds41.gguf") != std::string::npos,
               "serve 'ds41' routes to strix-deepseek41-serve");
    }
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"run", "ds41", "--asset", "/tmp/ds41.gguf", "--dry-run",
                        "--", "--rank", "0", "--transport", "usb4auto"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "run catalog alias 'ds41' resolves via real catalog");
        expect(out.str().find("strix-deepseek41-serve") != std::string::npos,
               "run 'ds41' routes to deepseek41 engine");
    }
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"serve", "glm", "--asset", "/tmp/glm_dir", "--dry-run",
                        "--", "--world", "2", "--rank", "0", "--transport", "usb4-auto"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "serve catalog alias 'glm' resolves via real catalog");
        expect(out.str().find("strix-glm5-serve") != std::string::npos &&
                   out.str().find("/tmp/glm_dir") != std::string::npos,
               "serve 'glm' routes to strix-glm5-serve");
    }
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"run", "glm", "--asset", "/tmp/glm_dir", "--dry-run",
                        "--", "--world", "2", "--rank", "0", "--transport", "usb4-auto"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "run catalog alias 'glm' resolves via real catalog");
        expect(out.str().find("strix-glm5-rank") != std::string::npos,
               "run 'glm' routes to strix-glm5-rank");
    }
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"serve", "minimax", "--asset", "/tmp/mm_dir", "--dry-run",
                        "--", "--rank", "0", "--transport", "usb4-auto"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "serve catalog alias 'minimax' resolves via real catalog");
        expect(out.str().find("strix-minimax-serve") != std::string::npos &&
                   out.str().find("/tmp/mm_dir") != std::string::npos,
               "serve 'minimax' routes to strix-minimax-serve");
    }
    {
        std::ostringstream out;
        const int rc = cli::dispatch(
            cli::parse({"run", "minimax", "--asset", "/tmp/mm_dir", "--dry-run",
                        "--", "0", "usb4-auto", "/tmp/mm_out"}),
            "bin", repo_root, probes, exists, out);
        expect(rc == 0, "run catalog alias 'minimax' resolves via real catalog");
        expect(out.str().find("strix-minimax-rank") != std::string::npos,
               "run 'minimax' routes to strix-minimax-rank");
    }

    // 7. Explicit --store-dir / --catalog / --store-profile overrides launch/<model>.toml defaults.
    {
        struct EnvGuard {
            std::string name;
            std::optional<std::string> prev;
            EnvGuard(std::string n, const std::string& val) : name(std::move(n)) {
                if (const char* cur = std::getenv(name.c_str())) prev = cur;
#ifdef _WIN32
                _putenv_s(name.c_str(), val.c_str());
#else
                setenv(name.c_str(), val.c_str(), 1);
#endif
            }
            ~EnvGuard() {
#ifdef _WIN32
                _putenv_s(name.c_str(), prev ? prev->c_str() : "");
#else
                if (prev) setenv(name.c_str(), prev->c_str(), 1);
                else unsetenv(name.c_str());
#endif
            }
        };
        const fs::path cfg_root = tmp.path / "cfg_root";
        const fs::path launch_toml = cfg_root / "strix" / "launch" / "qwen3.8-flash-next.toml";
        write_bytes(launch_toml, "[serve]\nasset = '/launch-default/local.gguf'\n");
#ifdef _WIN32
        EnvGuard cfg_env("APPDATA", cfg_root.string());
#else
        EnvGuard cfg_env("XDG_CONFIG_HOME", cfg_root.string());
#endif
        {
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"serve", "qwen3.8-flash-next", "--dry-run"}),
                "bin", repo_root, probes, exists, out);
            expect(rc == 0 && out.str().find("/launch-default/local.gguf") != std::string::npos,
                   "without explicit store flags, launch/<model>.toml default is used");
        }
        {
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"serve", "qwen3.8-flash-next", "--store-dir", store_dir.string(),
                            "--catalog", catalog_path.string(), "--dry-run"}),
                "bin", repo_root, probes, exists, out);
            expect(rc == 0, "explicit --store-dir with launch/<model>.toml present exits 0");
            expect(out.str().find(expected_default.string()) != std::string::npos,
                   "explicit --store-dir overrides launch/<model>.toml");
            expect(out.str().find("/launch-default/local.gguf") == std::string::npos,
                   "launch/<model>.toml asset ignored when explicit --store-dir passed");
        }
        {
            std::ostringstream out;
            const int rc = cli::dispatch(
                cli::parse({"serve", "qwen", "--store-profile=gsq", "--store-dir", store_dir.string(),
                            "--catalog", catalog_path.string(), "--dry-run"}),
                "bin", repo_root, probes, exists, out);
            expect(rc == 0 && out.str().find("hybrid-q2.gguf") != std::string::npos,
                   "explicit --store-profile with alias overrides launch/<model>.toml");
        }
    }
}

} // namespace

int main(int argc, char** argv) try {
    const fs::path repo_root = (argc >= 2) ? fs::path(argv[1]) : fs::current_path();
    test_parse_pull();
    test_pull_real_catalog_plan(repo_root);
    test_pull_resume_verify_and_offline_guard();
    test_serve_and_run_auto_resolve_model_store(repo_root);
    std::cout << g_checks << " checks, " << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
} catch (const std::exception& err) {
    std::cerr << "cli_pull_tests: " << err.what() << '\n';
    return 1;
}
