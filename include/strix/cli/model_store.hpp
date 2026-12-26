#pragma once

#include "strix/model_description.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strix::cli::model_store {

struct FileSpec {
    std::string key;
    std::string path;         // Relative path inside <store>/<model_id>/
    std::string role;         // "model", "drafter", "tables", "rope_table", "vocab", "sidecar", "overlay", "trellis"
    std::string repo;         // Effective repo (inherits entry.repo if empty)
    std::string revision;     // Effective git commit revision (inherits entry.revision if empty)
    std::string remote_path;  // Path in remote repo (defaults to path)
    std::string url;          // Explicit URL or derived Hugging Face resolve URL
    std::string sha256;       // 64 lowercase hex chars, or empty if resolved from SHA256SUMS
    std::uint64_t size_bytes = 0;
    bool required = true;
    std::vector<std::string> profiles; // Empty = applies to all profiles
};

struct CatalogEntry {
    std::string id;
    std::string name;
    std::vector<std::string> aliases;
    std::string repo;
    std::string upstream;
    std::string revision;
    std::string default_profile = "default";
    std::string description;
    std::vector<FileSpec> files;

    [[nodiscard]] bool matches(std::string_view alias_or_name) const noexcept;
    [[nodiscard]] std::vector<const FileSpec*> files_for_profile(std::string_view profile = {}) const;
};

struct Catalog {
    std::string schema;
    std::vector<CatalogEntry> entries;

    [[nodiscard]] const CatalogEntry* find(std::string_view alias_or_name) const noexcept;
};

struct ResolvedFile {
    std::string key;
    std::string role;
    std::string relative_path;
    std::filesystem::path full_path;
    bool required = true;
};

struct ResolveResult {
    bool ok = false;
    std::string model_id;
    std::string model_name;
    std::string profile;
    std::filesystem::path model_dir;
    std::vector<ResolvedFile> resolved;
    std::vector<std::string> missing_files; // Relative paths of missing required files
    std::string error;                      // Non-empty when alias unknown or files missing

    [[nodiscard]] const std::filesystem::path* path_for_role(std::string_view role) const noexcept;
};

enum class VerifyState { ok, missing, size_mismatch, hash_mismatch, unverified, io_error };

struct FileVerification {
    std::string key;
    std::string relative_path;
    std::filesystem::path full_path;
    VerifyState state = VerifyState::missing;
    std::uint64_t expected_size = 0;
    std::uint64_t actual_size = 0;
    std::string expected_sha256;
    std::string actual_sha256;
    std::string message;
};

struct ModelVerification {
    std::string model_id;
    std::string model_name;
    std::filesystem::path model_dir;
    bool ok = false;
    std::string error;
    std::vector<FileVerification> files;
};

enum class PullAction { skip_verified, download, redownload_corrupt, verify_manifest };

struct PullStep {
    std::size_t order = 0;
    PullAction action = PullAction::download;
    std::string key;
    std::string role;
    std::string url;
    std::filesystem::path dest_path;
    std::filesystem::path part_path; // Resumable temp file: <dest>.part
    std::uint64_t existing_part_bytes = 0;
    std::uint64_t expected_size = 0;
    std::string expected_sha256;
    std::string reason;
};

struct PullPlan {
    std::string model_id;
    std::string model_name;
    std::string profile;
    std::filesystem::path model_dir;
    std::vector<PullStep> steps;
    std::uint64_t total_expected_bytes = 0;
    std::uint64_t download_bytes = 0;
    bool already_complete = false;
    std::string error;
};

struct InstalledModel {
    std::string model_id;
    std::filesystem::path path;
    std::uint64_t total_bytes = 0;
    std::size_t file_count = 0;
    bool in_catalog = false;
    std::string model_name;
};

struct DownloadRequest {
    std::string url;
    std::filesystem::path part_path;
    std::uint64_t resume_offset = 0;
    std::uint64_t expected_size = 0;
};

struct DownloadResult {
    bool ok = false;
    bool backend_unavailable = false;
    int exit_code = 0;
    std::string error;
};

using DownloadFn = std::function<DownloadResult(const DownloadRequest&)>;

enum class PullStepStatus { skipped_verified, downloaded, failed };

struct PullStepResult {
    std::size_t order = 0;
    std::string key;
    PullAction action = PullAction::download;
    PullStepStatus status = PullStepStatus::failed;
    std::filesystem::path dest_path;
    std::uint64_t resumed_from_bytes = 0;
    std::uint64_t final_bytes = 0;
    std::string actual_sha256;
    std::string error;
};

struct PullExecutionResult {
    bool ok = false;
    bool already_complete = false;
    bool backend_unavailable = false;
    std::string status; // "already_complete", "completed", "download_backend_unavailable", "failed"
    std::string error;
    std::vector<PullStepResult> steps;
};

// Optional I/O hooks so pull planning & verification tests run cleanly offline.
struct StoreIO {
    std::function<bool(const std::filesystem::path&)> exists;
    std::function<std::optional<std::uint64_t>(const std::filesystem::path&)> file_size;
    std::function<std::string(const std::filesystem::path&)> sha256_file;
};

// Cross-platform per-user store path resolution:
//   1. STRIX_MODEL_DIR (if set and non-empty)
//   2. Windows: %LOCALAPPDATA%\strix\models
//   3. POSIX:   $XDG_DATA_HOME/strix/models, else $HOME/.local/share/strix/models
[[nodiscard]] std::filesystem::path default_store_dir();
[[nodiscard]] std::filesystem::path resolve_store_dir(
    std::string_view strix_model_dir_env,
    std::string_view xdg_data_home_env,
    std::string_view local_app_data_env,
    std::string_view home_env,
    bool is_windows);

// Pure C++ FIPS 180-4 SHA-256 helpers (lowercase hex).
[[nodiscard]] std::string sha256_hex(std::string_view bytes);
[[nodiscard]] std::string sha256_file_hex(const std::filesystem::path& path);
[[nodiscard]] bool is_valid_sha256_hex(std::string_view hex) noexcept;

// Catalog parsing & loading (uses strix::model_description).
[[nodiscard]] Catalog parse_catalog(const model_description::ModelDescription& doc);
[[nodiscard]] Catalog load_catalog(const std::filesystem::path& path);

// Safe path, id, & URL validation: rejects empty, ".", "..", backslash, ":", control chars,
// trailing dots/spaces, and Windows DOS reserved device names (CON, PRN, AUX, NUL, COM1..9, LPT1..9).
// is_safe_download_url strictly requires https:// or http:// with a non-empty host and rejects
// control characters, whitespace, and shell metacharacters.
[[nodiscard]] bool is_safe_relative_path(std::string_view rel) noexcept;
[[nodiscard]] bool is_safe_model_id(std::string_view id) noexcept;
[[nodiscard]] bool is_safe_download_url(std::string_view url) noexcept;

// Resolve an alias/name strictly from `store_dir` using `catalog` (no silent fallback).
[[nodiscard]] ResolveResult resolve_alias(
    const Catalog& catalog,
    std::string_view alias_or_name,
    const std::filesystem::path& store_dir = default_store_dir(),
    std::string_view profile = {});

// Build an ordered, resumable pull plan with verification state for each file.
[[nodiscard]] PullPlan build_pull_plan(
    const CatalogEntry& entry,
    const std::filesystem::path& store_dir = default_store_dir(),
    std::string_view profile = {},
    const StoreIO& io = {});

// Default resumable HTTP(S) download backend invoking `curl` directly without a shell.
[[nodiscard]] DownloadResult download_with_curl(const DownloadRequest& req);

// Execute a PullPlan: downloads/resumes .part files, verifies size & SHA-256 before
// atomic promotion to dest_path, and cleans up corrupt .part files on verification failure.
[[nodiscard]] PullExecutionResult execute_pull_plan(
    const PullPlan& plan,
    const DownloadFn& downloader = {});

// Verify every file of a catalog entry in `store_dir`.
[[nodiscard]] ModelVerification verify_model(
    const CatalogEntry& entry,
    const std::filesystem::path& store_dir = default_store_dir(),
    std::string_view profile = {},
    const StoreIO& io = {});

// Enumerate installed model directories in `store_dir`.
[[nodiscard]] std::vector<InstalledModel> list_installed(
    const std::filesystem::path& store_dir = default_store_dir(),
    const Catalog* catalog = nullptr);

// Remove an installed model directory (by id or alias if catalog provided).
// Returns true if removed, false if not present. Throws on unsafe id.
bool remove_model(
    std::string_view model_id_or_alias,
    const std::filesystem::path& store_dir = default_store_dir(),
    const Catalog* catalog = nullptr);

} // namespace strix::cli::model_store
