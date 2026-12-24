#include "cuda/models/hy4/hy4_cuda_loader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace {

double to_gib(std::uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(1ULL << 30U);
}

double to_gb(std::uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / 1e9;
}

double to_mib(std::uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(1ULL << 20U);
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s --model <path> [options]\n"
                 "  --model <path>             HF checkpoint directory / index JSON / GGUF path\n"
                 "  --dfly <path>              DFly2 safetensors shard (default: auto-discover from index JSON)\n"
                 "  --dfly-format <q8|bf16>    DFly2 linear packing format (default: q8)\n"
                 "  --no-dfly                  Skip DFly2 sidecar loading\n"
                 "  --device <idx>             CUDA device index (default: 0)\n"
                 "  --threads <n>              Parallel loader worker threads (default: 8)\n"
                 "  --depth <n>                Load only first N trunk layers (default: 0 = all 42)\n"
                 "  --max-rows <n>             Verify/decode batch rows for KV budget table (default: 8)\n"
                 "  --engram-samples <n>       Random 192 B rows to verify per smoke (default: 256)\n"
                 "  --engram-cache-mib <n>     Override Engram CLOCK cache budget in MiB (default: PR-3 dynamic)\n"
                 "  --no-engram                Skip Windows/Linux Engram RowReader check\n",
                 argv0);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace strix::hy4::cuda_backend;
    LoaderOptions opts{};
    EngramSmokeConfig engram_cfg{};
    std::uint32_t kv_max_rows = 8U;
    bool run_engram = true;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto next = [&](const char* flag) -> std::string_view {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return std::string_view(argv[++i]);
        };
        if (arg == "--model") {
            opts.checkpoint_path = std::filesystem::path(next("--model"));
        } else if (arg == "--dfly") {
            opts.dfly_shard = std::filesystem::path(next("--dfly"));
        } else if (arg == "--dfly-format") {
            opts.dfly_format = strix::hy4::dfly::parse_pack_format(std::string(next("--dfly-format")));
        } else if (arg == "--no-dfly") {
            opts.load_dfly = false;
        } else if (arg == "--device") {
            opts.device_index = std::stoi(std::string(next("--device")));
        } else if (arg == "--threads") {
            opts.loader_threads = static_cast<unsigned>(std::stoul(std::string(next("--threads"))));
        } else if (arg == "--depth") {
            opts.depth = static_cast<std::uint32_t>(std::stoul(std::string(next("--depth"))));
        } else if (arg == "--max-rows") {
            kv_max_rows = static_cast<std::uint32_t>(std::stoul(std::string(next("--max-rows"))));
        } else if (arg == "--engram-samples") {
            engram_cfg.random_samples = static_cast<std::uint32_t>(std::stoul(std::string(next("--engram-samples"))));
        } else if (arg == "--engram-cache-mib") {
            const auto mib = std::stoull(std::string(next("--engram-cache-mib")));
            engram_cfg.payload_cache_bytes = mib << 20U;
        } else if (arg == "--no-engram") {
            run_engram = false;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (opts.checkpoint_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    try {
        std::printf("=== Hy4.1 CUDA Loader & VRAM Budget Probe ===\n");
        std::printf("checkpoint: %s\n", opts.checkpoint_path.string().c_str());

        auto scaffold = Hy4CudaForwardScaffold::load(opts);
        const auto& c = scaffold->config();
        const auto& s = scaffold->summary();

        std::printf("\n[Device]\n");
        std::printf("  gpu[%d]: %s (sm_%d%d, pci=%s)\n", s.device_index, s.device_name.c_str(), s.sm_major, s.sm_minor,
                    s.pci_bus_id.c_str());
        std::printf("  vram_total:       %.3f GiB (%.2f GB)\n", to_gib(s.vram_total_bytes), to_gb(s.vram_total_bytes));
        std::printf("  vram_free_before: %.3f GiB (cudaMemGetInfo)", to_gib(s.vram_free_before));
        if (s.nvml_available) {
            std::printf(" | %.3f GiB free / %.3f GiB used (NVML physical)", to_gib(s.nvml_free_before),
                        to_gib(s.nvml_used_before));
        }
        std::printf("\n");

        std::printf("\n[Model Geometry]\n");
        std::printf("  layers=%u (loaded=%zu) hidden=%u vocab=%u experts=%u top_k=%u latent=%u expert_ff=%u\n",
                    c.layers, scaffold->layers().size(), c.hidden, c.vocab, c.experts, c.top_k, c.latent, c.expert_ff);
        std::printf("  engram_layers=[");
        for (std::size_t i = 0; i < c.engram_layers.size(); ++i) {
            std::printf("%s%u", i ? "," : "", c.engram_layers[i]);
        }
        std::printf("] engram_dim=%u ngram=%u heads_per_ngram=%u\n", c.engram_dim, c.ngram, c.heads_per_ngram);
        if (scaffold->hf_assets().has_value()) {
            const auto& a = *scaffold->hf_assets();
            std::printf("  hf_assets: ctx=%llu bos=%u eos=%u pad=%u eos_text=%s\n",
                        static_cast<unsigned long long>(a.context_length), a.bos_token_id, a.eos_token_id,
                        a.pad_token_id, a.eos_token_text.c_str());
        }
        if (!scaffold->source_identity().empty()) {
            std::printf("  source_identity: %s\n", scaffold->source_identity().c_str());
        }
        if (scaffold->dfly().has_value()) {
            const auto& d = *scaffold->dfly();
            std::printf("  dfly2: shard=%s layers=%u block=%u fuse012=%d lc=%d(rank=%u,slots=%u) own_head=%d conf=%d format=%s\n",
                        d.shard_path.filename().string().c_str(), d.geometry.layers, d.geometry.block,
                        d.geometry.fuse012 ? 1 : 0, d.geometry.has_logit_correction ? 1 : 0, d.geometry.lc_rank,
                        d.geometry.lc_slots, d.geometry.has_own_lm_head ? 1 : 0, d.has_confidence ? 1 : 0,
                        d.format == strix::hy4::dfly::PackFormat::q8_0 ? "q8_0" : "bf16");
        }

        std::printf("\n[Resident VRAM Breakdown]\n");
        std::printf("  int4_g128 (experts 68B/g): %7.3f GiB (%7.2f GB)  [%u tensors]\n",
                    to_gib(s.int4_g128.bytes), to_gb(s.int4_g128.bytes), s.int4_g128.tensors);
        std::printf("  q8_0      (dense linears): %7.3f GiB (%7.2f GB)  [%u tensors]\n",
                    to_gib(s.q8_0.bytes), to_gb(s.q8_0.bytes), s.q8_0.tensors);
        std::printf("  bf16      (embd/head/rtr): %7.3f GiB (%7.2f GB)  [%u tensors]\n",
                    to_gib(s.bf16.bytes), to_gb(s.bf16.bytes), s.bf16.tensors);
        std::printf("  f32       (norms/hc/bias): %7.3f GiB (%7.2f GB)  [%u tensors]\n",
                    to_gib(s.f32.bytes), to_gb(s.f32.bytes), s.f32.tensors);
        if (s.ggml_raw.tensors > 0U) {
            std::printf("  ggml_raw  (other):         %7.3f GiB (%7.2f GB)  [%u tensors]\n",
                        to_gib(s.ggml_raw.bytes), to_gb(s.ggml_raw.bytes), s.ggml_raw.tensors);
        }
        std::printf("  trunk_arena_allocated:     %7.3f GiB (%zu slabs)\n", to_gib(s.trunk_allocated_bytes), s.trunk_slabs);
        std::printf("  dfly2_v4.1 sidecar:        %7.3f GiB (%7.2f GB)  [%u tensors, %zu slabs]\n",
                    to_gib(s.dfly.bytes), to_gb(s.dfly.bytes), s.dfly.tensors, s.dfly_slabs);
        std::printf("  total_resident_weights:    %7.3f GiB (%7.2f GB)\n",
                    to_gib(s.total_resident_bytes()), to_gb(s.total_resident_bytes()));
        if (s.nvml_available) {
            std::printf("  nvml_physical_delta_trunk: %7.3f GiB (used=%.3f GiB, free=%.3f GiB)\n",
                        to_gib(s.physical_vram_delta_trunk()), to_gib(s.nvml_used_after_trunk),
                        to_gib(s.nvml_free_after_trunk));
            std::printf("  nvml_physical_delta_dfly:  %7.3f GiB (used=%.3f GiB, free=%.3f GiB)\n",
                        to_gib(s.physical_vram_delta_dfly()), to_gib(s.nvml_used_after_dfly),
                        to_gib(s.nvml_free_after_dfly));
            std::printf("  nvml_physical_delta_total: %7.3f GiB\n", to_gib(s.physical_vram_delta_total()));
            std::printf("  nvml_physical_free_remain: %7.3f GiB (%7.2f GB)  [physical GDDR7 headroom for KV + workspaces]\n",
                        to_gib(s.nvml_free_after_dfly), to_gb(s.nvml_free_after_dfly));
        }
        std::printf("  cudaMemGetInfo_free_after: %7.3f GiB%s\n", to_gib(s.vram_free_after_dfly),
                    (s.nvml_available && s.vram_free_after_dfly == 0ULL && s.nvml_free_after_dfly > 0ULL)
                        ? "  (Windows WDDM soft-budget clamp; see NVML physical free above)"
                        : "");

        std::printf("\n[Load Speed & Host RAM]\n");
        std::printf("  open_s=%.3f trunk_load_s=%.3f (%.2f GB/s, %u threads) dfly_pack_s=%.3f dfly_upload_s=%.3f total_s=%.3f (%.2f GB/s)\n",
                    s.open_seconds, s.trunk_load_seconds, s.trunk_gb_per_s, s.loader_threads, s.dfly_pack_seconds,
                    s.dfly_upload_seconds, s.total_seconds, s.total_gb_per_s);
        std::printf("  host_rss_before=%.2f MiB host_rss_after=%.2f MiB host_peak_rss=%.2f MiB host_avail_after=%.2f GiB\n",
                    to_mib(s.host_rss_before), to_mib(s.host_rss_after), to_mib(s.host_peak_rss), to_gib(s.host_avail_after));

        std::printf("\n[KV + Indexer Cache VRAM Budget (max_rows=%u)]\n", kv_max_rows);
        for (const auto& r : scaffold->kv_budget_table(kv_max_rows)) {
            std::printf("  ctx=%6u: kv_total=%7.2f MiB (sliding=%.1f idx_lat=%.1f tok_ring=%.1f grp_keys=%.1f) -> free_after_kv=%6.3f GiB [%s]\n",
                        r.context, to_mib(r.total_kv_bytes), to_mib(r.sliding_latent_bytes),
                        to_mib(r.indexed_latent_bytes), to_mib(r.indexer_token_ring_bytes),
                        to_mib(r.indexer_group_key_bytes), to_gib(r.free_after_kv_bytes),
                        r.fits_in_vram ? "FITS" : "OVER");
        }

        if (run_engram && scaffold->has_engram()) {
            std::printf("\n[Engram RowReader Verification]\n");
            const auto rep = scaffold->verify_engram_reader(engram_cfg);
            std::printf("  shards=%zu total_rows=%llu total_disk=%.2f GB (%.2f GiB) row_bytes=%u direct_io=%s\n",
                        rep.shard_count, static_cast<unsigned long long>(rep.total_table_rows),
                        to_gb(rep.total_table_bytes), to_gib(rep.total_table_bytes), rep.row_bytes,
                        rep.direct_io_active ? "true (FILE_FLAG_NO_BUFFERING/O_DIRECT)" : "false (buffered)");
            for (std::size_t i = 0; i < rep.shard_paths.size(); ++i) {
                std::printf("    shard[%zu]: %s\n", i, rep.shard_paths[i].filename().string().c_str());
            }
            std::printf("  pr3_dynamic_cache: host_avail=%.2f GiB budget=%.2f GiB capacity=%llu rows storage=%.2f GiB\n",
                        to_gib(rep.host_avail_bytes), to_gib(rep.cache_budget_bytes),
                        static_cast<unsigned long long>(rep.cache_capacity_rows), to_gib(rep.cache_storage_bytes));
            std::printf("  tested=%u rows (boundary=%u page_straddling=%u)\n",
                        rep.rows_tested, rep.boundary_rows, rep.page_straddling_rows);
            std::printf("  cold_pass: %.2f ms (misses=%llu hits=%llu page_reads=%llu page_bytes=%llu) memcmp_mismatches=%u\n",
                        rep.cold_read_ms, static_cast<unsigned long long>(rep.cold_stats.payload_misses),
                        static_cast<unsigned long long>(rep.cold_stats.payload_hits),
                        static_cast<unsigned long long>(rep.cold_stats.page_reads),
                        static_cast<unsigned long long>(rep.cold_stats.page_bytes), rep.cold_memcmp_mismatches);
            std::printf("  warm_pass: %.2f ms (hits=%llu misses=%llu) memcmp_mismatches=%u\n",
                        rep.warm_read_ms, static_cast<unsigned long long>(rep.warm_stats.payload_hits),
                        static_cast<unsigned long long>(rep.warm_stats.payload_misses), rep.warm_memcmp_mismatches);
            std::printf("  engram_exactness: %s\n", rep.passed() ? "PASS (100% memcmp exact)" : "FAIL");
            if (!rep.passed()) return 1;
        }

        const auto mem_end = query_process_memory_bytes();
        std::printf("\n[Final Host RAM] rss=%.2f MiB peak_rss=%.2f MiB\n",
                    to_mib(mem_end.current_rss_bytes), to_mib(mem_end.peak_rss_bytes));
        std::printf("STATUS: PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
