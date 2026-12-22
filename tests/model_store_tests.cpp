#include "strix/cli/model_store.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;
namespace ms = strix::cli::model_store;
namespace md = strix::model_description;

int g_checks = 0;
int g_failures = 0;

void expect(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << msg << '\n';
    }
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
        path = fs::temp_directory_path() / ("strix_model_store_test_" + tag);
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void test_store_path_resolution() {
    // Explicit override always wins.
    const auto ov = ms::resolve_store_dir("D:/custom/models", "/xdg", "C:/LocalApp", "/home/u", true);
    expect(ov == fs::path("D:/custom/models"), "STRIX_MODEL_DIR overrides all defaults");

    // Windows uses %LOCALAPPDATA%\strix\models.
    const auto win = ms::resolve_store_dir("", "/xdg", "C:/Users/u/AppData/Local", "C:/Users/u", true);
    expect(win == fs::path("C:/Users/u/AppData/Local") / "strix" / "models", "Windows uses LOCALAPPDATA");

    // POSIX prefers XDG_DATA_HOME.
    const auto xdg = ms::resolve_store_dir("", "/var/data", "", "/home/u", false);
    expect(xdg == fs::path("/var/data") / "strix" / "models", "POSIX uses XDG_DATA_HOME");

    // POSIX falls back to $HOME/.local/share/strix/models.
    const auto home = ms::resolve_store_dir("", "", "", "/home/u", false);
    expect(home == fs::path("/home/u") / ".local" / "share" / "strix" / "models", "POSIX falls back to HOME/.local/share");
}

void test_sha256_vectors() {
    expect(ms::sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
    expect(ms::sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    // Multi-block FIPS 180-4 / NIST vectors (56-byte boundary, 112-byte 2-block).
    expect(ms::sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
               "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
           "sha256 56-byte padding boundary");
    expect(ms::sha256_hex("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu") ==
               "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
           "sha256 112-byte multi-block");
    expect(ms::is_valid_sha256_hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"), "valid sha256");
    expect(!ms::is_valid_sha256_hex("short"), "short sha256 rejected");
    expect(!ms::is_safe_relative_path("../escape.gguf"), "parent traversal rejected");
    expect(!ms::is_safe_relative_path("/etc/passwd"), "absolute path rejected");
    expect(!ms::is_safe_relative_path("."), "dot path rejected");
    expect(!ms::is_safe_relative_path("a/./b"), "nested dot rejected");
    expect(!ms::is_safe_relative_path("aux/file.bin"), "DOS reserved AUX rejected");
    expect(!ms::is_safe_relative_path("CON.txt"), "DOS reserved CON.txt rejected");
    expect(!ms::is_safe_relative_path("foo."), "trailing dot rejected");
    expect(!ms::is_safe_relative_path("a:b"), "colon rejected");
    expect(!ms::is_safe_model_id("."), "model id '.' rejected");
    expect(!ms::is_safe_model_id(".."), "model id '..' rejected");
    expect(!ms::is_safe_model_id("aux"), "model id 'aux' rejected");
    expect(ms::is_safe_relative_path("metadata/tables.bin"), "safe nested path accepted");
}

void test_catalog_parse_and_real_file(const fs::path& repo_root) {
    const auto catalog_path = repo_root / "models" / "catalog.toml";
    const auto catalog = ms::load_catalog(catalog_path);
    expect(catalog.schema == "strix-catalog/v1", "catalog schema");
    expect(catalog.entries.size() >= 4, "catalog has >= 4 pinned entries");
    const auto* qwen = catalog.find("qwen3.8-flash");
    expect(qwen != nullptr, "find qwen3.8-flash alias");
    if (qwen) {
        expect(qwen->revision == "b056e49fcdf2f3251f956c8a89512397e2d2470d", "qwen pinned revision");
        const auto files = qwen->files_for_profile("default");
        expect(files.size() == 6, "qwen default profile has 4 shards + merged model + drafter");
    }

    // Duplicate model name across two distinct entries rejected.
    bool dup_threw = false;
    try {
        (void)ms::parse_catalog(md::parse(
            "schema = \"strix-catalog/v1\"\n"
            "[models.a]\nname = \"shared-name\"\n"
            "[models.b]\nname = \"shared-name\"\n"));
    } catch (const std::invalid_argument&) { dup_threw = true; }
    expect(dup_threw, "duplicate model name across entries rejected");

    // Empty-file catalog entries (e.g. glm-5.3-flash) must NOT resolve ok or already_complete.
    if (const auto* glm = catalog.find("glm")) {
        TempDir empty_tmp("empty_glm");
        expect(!ms::resolve_alias(catalog, "glm", empty_tmp.path).ok, "empty-files model does not resolve ok");
        expect(!ms::verify_model(*glm, empty_tmp.path).ok, "empty-files model fails verify_model");
        expect(!ms::build_pull_plan(*glm, empty_tmp.path).already_complete, "empty-files model not already_complete");
    }

    // Unknown profile must NOT resolve ok or already_complete.
    if (qwen) {
        TempDir prof_tmp("unknown_prof");
        expect(!ms::resolve_alias(catalog, "qwen", prof_tmp.path, "typo-profile").ok, "unknown profile rejected by resolve_alias");
        expect(!ms::verify_model(*qwen, prof_tmp.path, "typo-profile").ok, "unknown profile rejected by verify_model");
        expect(!ms::build_pull_plan(*qwen, prof_tmp.path, "typo-profile").already_complete, "unknown profile not already_complete");
    }

    // Invalid schema rejected.
    bool threw = false;
    try { (void)ms::parse_catalog(md::parse("schema = \"bad/v0\"\n[models.a]\nname = \"a\"\n")); }
    catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "bad catalog schema rejected");

    // Unsafe path rejected.
    threw = false;
    try {
        (void)ms::parse_catalog(md::parse(
            "schema = \"strix-catalog/v1\"\n"
            "[models.a]\nname = \"a\"\n"
            "[models.a.files.m]\npath = \"../evil.gguf\"\n"));
    } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "unsafe catalog file path rejected");
}

void test_resolve_verify_pull_list_remove() {
    TempDir tmp("ops");
    const std::string model_data = "model-weights-v1";
    const std::string tables_data = "tables-v1";
    const std::string rope_data = "rope-v1";
    const std::string draft_data = "drafter-v1";

    const std::string toml =
        "schema = \"strix-catalog/v1\"\n"
        "[models.demo_qwen]\n"
        "name = \"demo-qwen\"\n"
        "aliases = [\"dq\"]\n"
        "repo = \"org/demo-qwen\"\n"
        "revision = \"deadbeef\"\n"
        "[models.demo_qwen.files.model]\n"
        "path = \"model.gguf\"\nrole = \"model\"\nsha256 = \"" + ms::sha256_hex(model_data) + "\"\n"
        "size_bytes = " + std::to_string(model_data.size()) + "\nrequired = true\n"
        "[models.demo_qwen.files.tables]\n"
        "path = \"sidecars/tables.bin\"\nrole = \"tables\"\nsha256 = \"" + ms::sha256_hex(tables_data) + "\"\n"
        "size_bytes = " + std::to_string(tables_data.size()) + "\nrequired = true\n"
        "[models.demo_qwen.files.rope]\n"
        "path = \"sidecars/rope.bin\"\nrole = \"rope_table\"\nsha256 = \"" + ms::sha256_hex(rope_data) + "\"\n"
        "size_bytes = " + std::to_string(rope_data.size()) + "\nrequired = true\n"
        "[models.demo_qwen.files.drafter]\n"
        "path = \"draft.gguf\"\nrole = \"drafter\"\nsha256 = \"" + ms::sha256_hex(draft_data) + "\"\n"
        "size_bytes = " + std::to_string(draft_data.size()) + "\nrequired = false\n";

    const auto catalog = ms::parse_catalog(md::parse(toml));
    const auto* entry = catalog.find("dq");
    expect(entry != nullptr, "alias dq found");

    // 1. Missing store directory -> strict missing_files list, no silent fallback.
    const auto missing = ms::resolve_alias(catalog, "dq", tmp.path);
    expect(!missing.ok, "missing model does not resolve ok");
    expect(missing.missing_files.size() == 3, "reports 3 missing required files (drafter optional)");

    // 2. Pull plan with a partial .part file reports resume + download.
    const fs::path model_dir = tmp.path / "demo_qwen";
    write_bytes(model_dir / "model.gguf.part", "model-");
    const auto plan1 = ms::build_pull_plan(*entry, tmp.path);
    expect(!plan1.already_complete, "plan1 not complete");
    expect(plan1.steps.size() == 4, "plan1 has 4 ordered steps");
    bool saw_resume = false;
    for (const auto& step : plan1.steps) {
        if (step.key == "model") {
            expect(step.action == ms::PullAction::download, "partial file plans download/resume");
            expect(step.existing_part_bytes == 6, "partial byte count recorded");
            saw_resume = true;
        }
    }
    expect(saw_resume, "saw resume step");

    // 3. Populate files cleanly -> resolve succeeds with all roles.
    write_bytes(model_dir / "model.gguf", model_data);
    write_bytes(model_dir / "sidecars/tables.bin", tables_data);
    write_bytes(model_dir / "sidecars/rope.bin", rope_data);
    write_bytes(model_dir / "draft.gguf", draft_data);

    const auto ok_res = ms::resolve_alias(catalog, "dq", tmp.path);
    expect(ok_res.ok, "complete model resolves ok");
    expect(ok_res.path_for_role("model") != nullptr, "model role resolved");
    expect(ok_res.path_for_role("tables") != nullptr, "tables role resolved");
    expect(ok_res.path_for_role("rope_table") != nullptr, "rope_table role resolved");
    expect(ok_res.path_for_role("drafter") != nullptr, "drafter role resolved");

    // 4. Verify passes and pull plan reports already_complete.
    const auto v_ok = ms::verify_model(*entry, tmp.path);
    expect(v_ok.ok, "verify_model passes");
    const auto plan2 = ms::build_pull_plan(*entry, tmp.path);
    expect(plan2.already_complete, "plan2 already complete");

    // 5. Corrupt a file (same byte length, wrong contents) -> hash_mismatch rejected & redownload planned.
    std::string corrupt_model = model_data;
    corrupt_model[0] = 'X';
    write_bytes(model_dir / "model.gguf", corrupt_model);
    const auto v_bad = ms::verify_model(*entry, tmp.path);
    expect(!v_bad.ok, "verify_model rejects corrupt sha256");
    bool found_hash_mismatch = false;
    for (const auto& fv : v_bad.files) {
        if (fv.key == "model" && fv.state == ms::VerifyState::hash_mismatch) found_hash_mismatch = true;
    }
    expect(found_hash_mismatch, "corrupt file flagged as hash_mismatch");
    const auto plan3 = ms::build_pull_plan(*entry, tmp.path);
    bool found_redownload = false;
    for (const auto& step : plan3.steps) {
        if (step.key == "model" && step.action == ms::PullAction::redownload_corrupt) found_redownload = true;
    }
    expect(found_redownload, "corrupt file triggers redownload_corrupt");

    // 6. File with no pinned sha256 digest is VerifyState::unverified (never ok / already_complete).
    const auto unpinned_cat = ms::parse_catalog(md::parse(
        "schema = \"strix-catalog/v1\"\n"
        "[models.unpinned]\nname = \"unpinned\"\n"
        "[models.unpinned.files.model]\npath = \"m.gguf\"\nrole = \"model\"\nrequired = true\n"));
    const auto* unpinned = unpinned_cat.find("unpinned");
    write_bytes(tmp.path / "unpinned" / "m.gguf", "anything");
    const auto v_unp = ms::verify_model(*unpinned, tmp.path);
    expect(!v_unp.ok, "unverified file fails verify_model");
    expect(v_unp.files.size() == 1 && v_unp.files[0].state == ms::VerifyState::unverified, "state is unverified");
    const auto p_unp = ms::build_pull_plan(*unpinned, tmp.path);
    expect(!p_unp.already_complete, "unverified file not already_complete");
    expect(p_unp.steps.size() == 1 && p_unp.steps[0].action == ms::PullAction::verify_manifest, "unverified triggers verify_manifest");

    // 7. remove_model safety: reject ".", "..", empty store_dir, and don't let alias shadow literal dir.
    bool refused = false;
    try { (void)ms::remove_model(".", tmp.path, &catalog); } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "remove_model('.') refused");
    refused = false;
    try { (void)ms::remove_model("..", tmp.path, &catalog); } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "remove_model('..') refused");
    refused = false;
    try { (void)ms::remove_model("demo_qwen", fs::path{}, &catalog); } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "remove_model with empty store_dir refused");
    write_bytes(tmp.path / "dq" / "keep.txt", "literal-dir");
    expect(ms::remove_model("dq", tmp.path, &catalog), "literal dir 'dq' removed without alias shadowing");
    expect(!fs::exists(tmp.path / "dq"), "literal dir 'dq' gone");
    expect(fs::exists(tmp.path / "demo_qwen"), "aliased dir 'demo_qwen' untouched");

    // 8. List installed & remove.
    const auto installed = ms::list_installed(tmp.path, &catalog);
    expect(installed.size() == 2, "list_installed finds demo_qwen and unpinned");
    expect(ms::remove_model("dq", tmp.path, &catalog), "remove_model removes demo_qwen by alias once literal gone");
    expect(!ms::remove_model("dq", tmp.path, &catalog), "second remove_model returns false");
    expect(ms::remove_model("unpinned", tmp.path, &catalog), "remove_model removes unpinned");
    expect(ms::list_installed(tmp.path, &catalog).empty(), "store empty after remove");
}

} // namespace

int main(int argc, char** argv) try {
    const fs::path repo_root = (argc >= 2) ? fs::path(argv[1]) : fs::current_path();
    test_store_path_resolution();
    test_sha256_vectors();
    test_catalog_parse_and_real_file(repo_root);
    test_resolve_verify_pull_list_remove();
    std::cout << g_checks << " checks, " << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
} catch (const std::exception& err) {
    std::cerr << "model_store_tests: " << err.what() << '\n';
    return 1;
}
