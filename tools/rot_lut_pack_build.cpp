// strix-rot-lut-pack-build: matrices of a checkpoint -> one checked low-bit pack of rot-lut4-g32-v1 / rot-lut6-g32-v1
// entries (strix/weight/rot_lut_pack.hpp), coded straight from the source values by
// strix/weight/host_rot_lut_calib.hpp through strix/weight/rot_lut_pack_build.hpp.
//
//   strix-rot-lut-pack-build --weights CHECKPOINT --auto s2|s2+6|4+6|325+6|275+6          (one command, any family)
//       [--family generic|glm|minimax|deepseek41|hy4|inkling2-mini|ernie|qwen] [--out PACK] [--moments FILE --heldout MANIFEST] [--print-plan FILE]
//       [--cuda|--cuda-device N|--hip|--hip-device N]   (pair matrices on a device: the same bytes; CUDA also
//                                                      codes calibrated pair matrices)
//       [--dflash DRAFTER_CHECKPOINT [--dflash-bits 4|6] [--dflash-out PACK]]
//   strix-rot-lut-pack-build --weights CHECKPOINT --plan PLAN --out PACK
//       [--moments FILE]... [--heldout MANIFEST]... [--damp 0.005] [--sweeps 3] [--no-feedback] [--no-refit]
//       [--no-factor-cache] [--threads N] [--no-verify] [--jobs N] [--cuda|--cuda-device N|--hip|--hip-device N] [--report TSV]
//   strix-rot-lut-pack-build --inspect PACK [--weights CHECKPOINT]
//
// --auto MIX writes the plan itself (strix/weight/rot_lut_auto_plan.hpp): MIX 4+6 codes routed expert banks 4-bit,
// 325+6 codes routed expert banks rot-lut325 (3.25-bit), 275+6 codes them rot-lut275 (2.75-bit), and all three keep
// dense projections and the vocabulary head 6-bit; 6 or 4 code every matrix at that width. --family names the
// tensor naming map (the family's own, so the pack names what that family's binding admits; generic: the common GGUF
// and safetensors layer names). Without --out the pack is written as <checkpoint stem>.rotlut-pack beside the
// checkpoint, where an engine's sibling discovery finds it (strix/weight/rot_lut_family.hpp). --print-plan writes
// the generated plan (the --plan form) so it can be edited and passed back. A matrix the coder cannot take is listed
// as skipped with its reason. --dflash also codes the block drafter's checkpoint (fc.weight and every layer whose
// seven linears can be coded, 4-bit unless --dflash-bits 6) into its own pack beside the drafter, for
// --dflash-rot-lut. Progress goes to stderr; stdout carries the JSON lines only.
// --auto s2 keeps routed down and boundary experts at 325, middle gate/up at 275 and other matrices at 6.
// --moments binds matching consumers automatically. Unmatched matrices retain plain coding.
//
// CHECKPOINT: a safetensors or GGUF file, a checkpoint directory or its index (strix/weight/pack_source.hpp); a
// matrix is any source that reader decodes (BF16, Q8_0, an expert of a bank as BANK#EXPERT, ...).
// PLAN: one matrix per line; '#' in column 0 or after white space starts a comment (BANK#EXPERT keeps its '#'):
//       TENSOR BITS ROLE [INPUT|-] [iso-var=ALPHA] [cone=POOLED[:TAU]]
//   BITS 4, 6, 325 or 275 (rot-lut325-h64-pair-v1 at 3.25 bit per weight and rot-lut275-h64-pair-v1 at 2.75: the
//   routed-expert forms, one line per expert matrix, and one pack may hold both; without INPUT it is the plain fixed-table coder and such lines code side by side under --jobs, with INPUT
//   and optionally cone= it is the calibrated pair coder of strix/weight/host_rot_lut_pair_calib.hpp: block feedback,
//   scale refit and --sweeps descent sweeps under the input's moments, never above the plain coder's output error;
//   iso-var does not apply); ROLE a single-token label of the site (dense, head, expert-gate, ...); INPUT the name of the
//   matrix's input in one of the --moments files (strix-calib-moments/v4, full layout), "-" or absent for the plain
//   squared error; iso-var=ALPHA applies the output-variance correction to the row scales (the vocabulary head),
//   within the coder's bounds.
//   cone=POOLED[:TAU] codes a routed expert (BANK#EXPERT): INPUT names the moments of the rows routed to that expert,
//   each row scaled by its router weight when it was captured, POOLED the moments of every input row of the bank in
//   the same file; the expert's moments are shrunk towards the pooled ones with strength TAU rows (default by width:
//   512 from K = 2048, 128 below), so a rarely routed expert codes against the pool. An INPUT without rows takes the
//   pool.
// Matrices that read the same INPUT of a file share one inverse factor (it depends on the moments and --damp only):
// it is built at the first of them and released after the last. --no-factor-cache builds one per matrix instead; the
// pack bytes are the same either way.
// --moments needs at least one --heldout gate manifest: statistics whose windows overlap the held-out windows are
// refused (strix/weight/calib_provenance.hpp), so a pack built here can be judged on that gate set.
// Order of the entries: the matrices that read statistics, grouped by --moments file in the order given and in plan
// order inside a file (one file resident at a time), then the others in plan order. The pack bytes depend on the
// checkpoint, the plan, the statistics and the recipe only.
// Prints one JSON line per matrix and a final one for the pack (identity, tag, content identity, first gate).
// Unless --no-verify is set, a build ends by re-opening the published file against the checkpoint SHA-256 and verifying the whole-file digest
// and every payload digest (the "verified" stderr line); the pack line states the checkpoint and content identities.
// --inspect prints the pack line of an existing pack; with --weights the pack must be bound to that checkpoint.
// --threads N (default: the hardware threads) bounds hashing, verification and coding of one matrix; --jobs N (default: --threads) codes up to N
// plain matrices (no INPUT) of at most kPooledWeights weights at once, one thread each, so a checkpoint of many small
// matrices (the experts of a routed bank) keeps every thread busy instead of starting a thread team per matrix; a larger
// matrix waits for those and runs alone on --threads. Entries, JSON lines and report rows stay in plan order and the
// pack bytes are the same for any --threads and --jobs (the coder's result never depends on its thread count).
// --cuda / --cuda-device N or --hip / --hip-device N (one of them) code the plain rot-lut325 / rot-lut275 matrices on that device
// (strix/weight/rot_lut_pack_cuda.hpp, rot_lut_pack_hip.hpp; HIP includes Strix Halo gfx1151): the same payload bytes
// as the CPU coder, the source streamed in bounded slabs, one device matrix at a time. Both also return the error sums
// of the image, so the report needs no host decode. --cuda also codes the calibrated pair lines (INPUT with --moments)
// on the device, with the CPU coder's bytes and numbers. A build without that backend refuses the flag.
#include "strix/weight/calib_moments.hpp"
#include "strix/weight/calib_provenance.hpp"
#include "glm/load/glm_hybrid_rot_lut.hpp"
#include "hy4/hy4_rot_lut.hpp"
#include "inkling2/inkling2_mini_multipliers.hpp"
#include "minimax/engine/mm_hybrid_rot_lut.hpp"
#include "strix/ds41_hybrid_rot_lut.hpp"
#include "strix/ernie/rot_lut.hpp"
#include "strix/qwen_rot_lut.hpp"
#include "strix/weight/pack_parallel.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/rot_lut_auto_plan.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"
#include "strix/weight/rot_lut_pack_cuda.hpp"
#include "strix/weight/rot_lut_pack_hip.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;
namespace ap = strix::weight::rot_lut::auto_plan;

struct PlanLine {
    std::string tensor, role, input, cone;  // cone: the pooled input of a routed expert, or empty
    unsigned bits = 0;
    std::optional<double> iso_var, tau;
    std::uint64_t weights = 0;  // rows x columns of the source matrix
    bool done = false;
};

// Largest plain matrix coded alongside others (--jobs): 16 Mi weights hold 64 MiB of FP32 rows while coded.
constexpr std::uint64_t kPooledWeights = std::uint64_t{1} << 24U;

struct Args {
    std::string weights, plan, out, inspect, report;
    std::vector<std::string> moments, heldout;
    rl::build::Recipe recipe;
    bool factor_cache = true;
    bool no_verify = false;
    unsigned jobs = 0;  // plain matrices coded at once; 0: --threads
    bool cuda = false;
    bool cuda_fast = false;
    int cuda_device = 0;
    bool hip = false;  // the HIP plain pair coder (strix/weight/rot_lut_pack_hip.hpp)
    int hip_device = 0;
    // One-command mode.
    std::optional<ap::Mix> mix;
    std::string family = "generic", print_plan, dflash, dflash_out;
    unsigned dflash_bits = 4U;
};

// One pack to build: the checkpoint, where its plan comes from and where it goes.
struct Job {
    std::string weights, plan, out, report, family;
    std::optional<ap::Mix> mix;  // set: the plan is generated
    std::string print_plan;
    bool drafter = false;        // the block drafter's whole-layer rule
    bool statistics = true;      // --moments apply (the main pack only)
};

constexpr const char* kUsage =
    "usage: strix-rot-lut-pack-build --weights CHECKPOINT --auto s2|s2+6|4+6|325+6|275+6|225+6|6|4 [--family generic|glm|minimax|deepseek41|hy4|inkling2-mini|ernie|qwen] "    "[--out PACK] [--moments FILE --heldout MANIFEST] [--print-plan FILE] [--cuda|--cuda-device N|--hip|--hip-device N] [--dflash DRAFTER_CHECKPOINT [--dflash-bits 4|6] [--dflash-out PACK]]\n"
    "       strix-rot-lut-pack-build --weights CHECKPOINT --plan PLAN --out PACK [--moments FILE]... "
    "[--heldout MANIFEST]... [--damp D] [--sweeps N] [--no-feedback] [--no-refit] [--no-act-order] [--no-factor-cache] [--threads N] [--no-verify] "
    "[--jobs N] [--cuda|--cuda-fast|--cuda-device N|--hip|--hip-device N] [--report TSV]\n"
    "       strix-rot-lut-pack-build --inspect PACK [--weights CHECKPOINT]\n"
    "plan line: TENSOR BITS ROLE [INPUT|-] [iso-var=ALPHA] [cone=POOLED[:TAU]]";

[[noreturn]] void usage(const std::string& why) { throw std::invalid_argument(why + "\n" + kUsage); }

double number(const std::string& key, const std::string& text, double low, double high) {
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || !(v >= low) || !(v <= high)) usage("bad value for " + key + ": " + text);
    return v;
}

Args parse(int argc, char** argv) {
    Args a;
    a.recipe.threads = std::max(1U, std::thread::hardware_concurrency());
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage("missing value for " + key);
            return argv[++i];
        };
        if (key == "--weights") a.weights = value();
        else if (key == "--plan") a.plan = value();
        else if (key == "--out") a.out = value();
        else if (key == "--inspect") a.inspect = value();
        else if (key == "--report") a.report = value();
        else if (key == "--moments") a.moments.push_back(value());
        else if (key == "--heldout") a.heldout.push_back(value());
        else if (key == "--damp") a.recipe.damp = number(key, value(), 0.0, 1.0);
        else if (key == "--sweeps") a.recipe.options.cd_sweeps = static_cast<unsigned>(number(key, value(), 0.0, 64.0));
        else if (key == "--no-verify") a.no_verify = true;
        else if (key == "--threads") a.recipe.threads = static_cast<unsigned>(number(key, value(), 1.0, 1024.0));
        else if (key == "--jobs") a.jobs = static_cast<unsigned>(number(key, value(), 1.0, 1024.0));
        else if (key == "--cuda") a.cuda = true;
        else if (key == "--cuda-fast") {
            a.cuda = true;
            a.cuda_fast = true;
            a.recipe.cuda_fast = true;
        }
        else if (key == "--cuda-device") {
            a.cuda = true;
            a.cuda_device = static_cast<int>(number(key, value(), 0.0, 1024.0));
        }
        else if (key == "--hip") a.hip = true;
        else if (key == "--hip-device") {
            a.hip = true;
            a.hip_device = static_cast<int>(number(key, value(), 0.0, 1024.0));
        }
        else if (key == "--no-feedback") a.recipe.options.feedback = false;
        else if (key == "--no-refit") a.recipe.options.refit = false;
        else if (key == "--no-act-order") a.recipe.act_order = false;
        else if (key == "--no-factor-cache") a.factor_cache = false;
        else if (key == "--auto") {
            const auto text = value();
            a.mix = ap::parse_mix(text);
            if (!a.mix) usage("--auto takes s2, s2+6, 4+6, 325+6, 275+6, 225+6, 6 or 4, not " + text);
        } else if (key == "--family") a.family = value();
        else if (key == "--print-plan") a.print_plan = value();
        else if (key == "--dflash") a.dflash = value();
        else if (key == "--dflash-out") a.dflash_out = value();
        else if (key == "--dflash-bits") {
            const auto text = value();
            if (text != "4" && text != "6") usage("--dflash-bits takes 4 or 6");
            a.dflash_bits = text == "4" ? 4U : 6U;
        }
        else usage("unknown argument " + key);
    }
    if (!a.inspect.empty()) {
        if (a.no_verify || !a.plan.empty() || !a.out.empty() || !a.moments.empty() || a.mix || !a.dflash.empty() || a.cuda || a.hip)
            usage("--inspect takes only --weights and --threads");
        return a;
    }
    if (a.mix) {
        if (a.weights.empty()) usage("--auto requires --weights");
        if (!a.plan.empty()) usage("--auto writes the plan: give --plan or --auto, not both");
        if (a.moments.empty())
            std::fprintf(stderr, "--auto: plain coding. Add --moments FILE --heldout MANIFEST for calibrated LDLQ coding.\n");
        if (a.out.empty()) a.out = ap::default_output(a.weights);
        if (!a.dflash.empty() && a.dflash_out.empty()) a.dflash_out = ap::default_output(a.dflash);
    } else {
        if (a.family != "generic" || !a.print_plan.empty() || !a.dflash.empty() || !a.dflash_out.empty())
            usage("--family, --print-plan and --dflash belong to --auto");
        if (a.weights.empty() || a.plan.empty() || a.out.empty()) usage("--weights and --plan (or --auto) and --out are required");
    }
    if (!a.moments.empty() && a.heldout.empty()) usage("--moments requires at least one --heldout gate manifest");
    if (a.cuda && a.hip) usage("--cuda and --hip select one device coder: give one of them");
    if (a.cuda && !rl::cuda_pack::compiled())
        throw std::invalid_argument("--cuda requested but this build has no CUDA coder (reconfigure with -DSTRIX_ENABLE_CUDA=ON)");
    if (a.hip && !rl::hip_pack::compiled())
        throw std::invalid_argument("--hip requested but this build has no HIP coder (reconfigure with -DSTRIX_ENABLE_HIP_RUNTIME=ON)");
    return a;
}

bool label(std::string_view s) {
    return !s.empty() && s.size() <= 64U && std::ranges::all_of(s, [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.' || c == '@';
    });
}

std::vector<PlanLine> read_plan(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read plan " + path);
    std::vector<PlanLine> plan;
    std::set<std::string> names;
    std::string text;
    for (std::size_t number_of_line = 1; std::getline(in, text); ++number_of_line) {
        // A comment starts at a '#' in column 0 or after white space; BANK#EXPERT keeps its '#'.
        for (auto hash = text.find('#'); hash != std::string::npos; hash = text.find('#', hash + 1U))
            if (hash == 0U || text[hash - 1U] == ' ' || text[hash - 1U] == '	') {
                text.resize(hash);
                break;
            }
        std::istringstream fields(text);
        std::vector<std::string> f;
        for (std::string field; fields >> field;) f.push_back(field);
        if (f.empty()) continue;
        const auto bad = [&](const std::string& why) {
            throw std::runtime_error(path + ":" + std::to_string(number_of_line) + ": " + why);
        };
        if (f.size() < 3U || f.size() > 6U) bad("expected TENSOR BITS ROLE [INPUT|-] [iso-var=ALPHA] [cone=POOLED[:TAU]]");
        PlanLine line;
        line.tensor = f[0];
        if (f[1] != "4" && f[1] != "6" && f[1] != "325" && f[1] != "275" && f[1] != "225")
            bad("BITS must be 4, 6, 325 (rot-lut325, 3.25 bit per weight), 275 (rot-lut275, 2.75) or 225 (rot-lut225, 2.25)");
        line.bits = f[1] == "4"   ? 4U
                  : f[1] == "6"   ? 6U
                  : f[1] == "325" ? rl::kPairBits
                  : f[1] == "275" ? rl::kPair275Bits
                                  : rl::kPair225Bits;
        line.role = f[2];
        if (!label(line.role)) bad("ROLE must be a label of [a-z0-9_.@-], at most 64 characters");
        for (std::size_t i = 3; i < f.size(); ++i) {
            constexpr std::string_view iso = "iso-var=", cone = "cone=";
            if (f[i].starts_with(iso)) {
                if (line.iso_var) bad("iso-var given twice");
                if (rl::pair_width(line.bits)) bad("iso-var corrects row scales: a pair line has none");
                line.iso_var = number("iso-var", f[i].substr(iso.size()), 0.0, 1.0);
            } else if (f[i].starts_with(cone)) {
                if (!line.cone.empty()) bad("cone given twice");
                const auto colon = f[i].find(':', cone.size());
                line.cone = f[i].substr(cone.size(), colon == std::string::npos ? colon : colon - cone.size());
                if (line.cone.empty() || line.cone == "-") bad("cone needs the name of the pooled input");
                if (colon != std::string::npos) line.tau = number("cone tau", f[i].substr(colon + 1U), 0.0, 1.0e9);
            } else if (i == 3U) {
                if (f[i] != "-") line.input = f[i];
            } else {
                bad("unexpected field " + f[i]);
            }
        }
        if (!line.cone.empty() && line.input.empty()) bad("cone needs INPUT, the moments of the expert's own rows");
        if (!names.insert(line.tensor).second) bad("duplicate tensor " + line.tensor);
        plan.push_back(std::move(line));
    }
    if (plan.empty()) throw std::runtime_error(path + ": empty plan");
    return plan;
}

std::string hex(const wei::Digest256& d) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string s;
    for (const auto b : d.bytes) {
        s.push_back(digits[b >> 4U]);
        s.push_back(digits[b & 15U]);
    }
    return s;
}

// A JSON string body for names taken from files (quotes, backslashes and control bytes escaped).
std::string json(std::string_view s) {
    std::string out;
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (static_cast<unsigned char>(c) < 32U) {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            out += buffer;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

// The tensor naming map of --family over an open checkpoint (the family's own classifier, never a copy of it).
ap::RoleClassifier classifier_of(const std::string& family, const wei::PackCheckpoint& checkpoint) {
    using strix::profile::Name;
    const auto wrap_stage = [](rl::family::Classifier classify) -> ap::RoleClassifier {
        return [classify = std::move(classify)](std::string_view tensor) -> std::optional<ap::Classification> {
            if (const auto stage = classify(tensor)) return ap::Classification{*stage, {}};
            return std::nullopt;
        };
    };
    if (family == "generic") return wrap_stage([](std::string_view tensor) { return ap::generic_stage(tensor); });
    if (family == "dflash") return wrap_stage([](std::string_view tensor) { return ap::dflash_stage(tensor); });
    if (family == "glm")
        return [](std::string_view tensor) {
            return ap::hybrid_classification(strix::glm::hybrid_rot_lut::classify(tensor).role);
        };
    if (family == "minimax")
        return [](std::string_view tensor) {
            return ap::hybrid_classification(strix::minimax::hybrid_rot_lut::kFamily.classify(tensor).role);
        };
    if (family == "deepseek41")
        return [](std::string_view tensor) {
            return ap::hybrid_classification(strix::ds41::hybrid_rot_lut::classify(tensor).role);
        };
    if (family == "hy4") return wrap_stage(strix::hy4::rot_lut_request(Name::turbo, {}).classify);
    if (family == "inkling2-mini") return wrap_stage(strix::inkling2::mini_rot_lut_request(Name::turbo, {}, true).classify);
    if (family == "ernie") return wrap_stage(strix::ernie::rot_lut_request(Name::turbo, {}).classify);
    if (family == "qwen")
        return wrap_stage([&checkpoint](std::string_view tensor) -> std::optional<rl::family::Stage> {
            const auto* raw = checkpoint.find(tensor);
            if (!raw) return std::nullopt;
            strix::ManifestTensor manifest;
            manifest.name = std::string(tensor);
            manifest.ggml_type = raw->wire_type;
            const auto site = strix::qwen_rot_lut_site(manifest);
            if (!site) return std::nullopt;
            if (site->site == rl::Site::head) return rl::family::Stage::head;
            return rl::routed(site->site) ? rl::family::Stage::moe : rl::family::Stage::dense;
        });
    usage("unknown --family " + family + " (generic, glm, minimax, deepseek41, hy4, inkling2-mini, ernie, qwen)");
}

ap::Plan generate_plan(const Job& job, const wei::PackCheckpoint& checkpoint) {
    ap::Options options;
    options.mix = *job.mix;
    options.whole_dflash_layers = job.drafter;
    auto classify = classifier_of(job.family, checkpoint);
    if (options.mix == ap::Mix::s2 && job.family == "generic") {
        // Include the S2 family's shared and attention linears even without --family.
        classify = [ds = classifier_of("deepseek41", checkpoint), generic = std::move(classify)](std::string_view name) {
            if (const auto site = ds(name)) return site;
            return generic(name);
        };
    }
    const auto plan = ap::make(checkpoint, classify, options);
    std::fprintf(stderr, "plan: family %s, mix %s: %zu head, %zu dense, %zu routed-expert matrices, %llu weights, "
                 "%.1f MiB of pack payload; %zu skipped\n", job.family.c_str(), std::string(ap::mix_name(options.mix)).c_str(),
                 plan.by_stage[0], plan.by_stage[1], plan.by_stage[2], static_cast<unsigned long long>(plan.weights),
                 static_cast<double>(plan.payload_bytes) / (1024.0 * 1024.0), plan.skipped.size());
    for (const auto& skipped : plan.skipped)
        std::fprintf(stderr, "plan: skipped %s: %s\n", skipped.tensor.c_str(), skipped.reason.c_str());
    if (plan.empty())
        throw std::runtime_error("the " + job.family + " naming map finds no matrix to code in " + job.weights +
                                 " (try another --family, or write a --plan)");
    return plan;
}

void print_plan(const Job& job, const ap::Plan& plan) {
    if (!job.print_plan.empty()) {
        if (std::filesystem::exists(std::filesystem::symlink_status(job.print_plan)))
            throw std::invalid_argument("plan file already exists: " + job.print_plan);
        std::ofstream file(job.print_plan);
        file << ap::text(plan, job.family + " " + std::string(ap::mix_name(*job.mix)));
        file.close();
        if (!file) throw std::runtime_error("cannot write plan " + job.print_plan);
        std::fprintf(stderr, "plan: written to %s\n", job.print_plan.c_str());
    }
}

std::vector<PlanLine> coding_lines(const ap::Plan& plan) {
    std::vector<PlanLine> out;
    out.reserve(plan.lines.size());
    for (const auto& line : plan.lines) {
        PlanLine planned;
        planned.tensor = line.tensor;
        planned.role = line.role;
        planned.bits = line.bits;
        out.push_back(std::move(planned));
    }
    return out;
}

int print_pack(const std::string& path, const wei::Digest256* checkpoint, unsigned threads) {
    wei::LowbitPack pack;
    const auto opened = checkpoint ? wei::LowbitPack::open_host(path, *checkpoint, pack) : wei::LowbitPack::inspect(path, pack);
    if (!opened) throw std::runtime_error(opened.detail);
    rl::PackSummary summary;
    if (const auto status = rl::summarise(pack, summary); !status) throw std::runtime_error(status.detail);
    // Each bind calls map_tensor on this newly opened pack, verifying its payload SHA-256
    // exactly once. The whole-file SHA-256 is one ordered stream, independent of the binds.
    wei::detail::parallel_pack_entries(pack.entries().size() + 1U, threads, [&](std::size_t i) {
        if (i == 0) {
            if (const auto status = pack.verify_identity(); !status) throw std::runtime_error(status.detail);
            return;
        }
        const auto& e = pack.entries()[i - 1U];
        if (wei::is_rot_lut325_storage(e.storage)) {
            rl::PackTiles tiles;
            if (const auto status = rl::bind_tiles(pack, e.tensor, tiles); !status) throw std::runtime_error(status.detail);
            return;
        }
        if (wei::is_rot_lut275_storage(e.storage)) {
            rl::PackTiles275 tiles;
            if (const auto status = rl::bind_tiles(pack, e.tensor, tiles); !status) throw std::runtime_error(status.detail);
            return;
        }
        if (wei::is_rot_lut225_storage(e.storage)) {
            rl::PackTiles225 tiles;
            if (const auto status = rl::bind_tiles(pack, e.tensor, tiles); !status) throw std::runtime_error(status.detail);
            return;
        }
        rl::PackMatrix matrix;
        if (const auto status = rl::bind_matrix(pack, e.tensor, matrix); !status) throw std::runtime_error(status.detail);
    });
    std::fprintf(stderr, "verified %s: whole-file SHA-256 and %zu payload SHA-256 digests match%s; identity %s\n", path.c_str(),
                 pack.entries().size(), checkpoint ? ", bound to the checkpoint SHA-256" : " (checkpoint not checked)",
                 summary.tag.c_str());
    std::printf("{\"pack\":\"%s\",\"identity\":\"%s\",\"tag\":\"%s\",\"content_identity\":\"%s\",\"checkpoint\":\"%s\","
                "\"checkpoint_verified\":%s,\"first_gate\":\"%s\",\"lut4_entries\":%zu,\"lut6_entries\":%zu,\"lut325_entries\":%zu,\"lut275_entries\":%zu,\"lut225_entries\":%zu,\"weights\":%llu,"
                "\"payload_bytes\":%llu,\"bits_per_weight\":%.4f}\n",
                json(path).c_str(), summary.identity.c_str(), summary.tag.c_str(), hex(pack.identity()).c_str(),
                hex(pack.checkpoint()).c_str(), checkpoint ? "true" : "false", std::string(summary.first_gate).c_str(),
                summary.lut4_entries, summary.lut6_entries, summary.lut325_entries, summary.lut275_entries, summary.lut225_entries,
                static_cast<unsigned long long>(summary.weights),
                static_cast<unsigned long long>(summary.payload_bytes), summary.bits_per_weight());
    return 0;
}

// Routed down_proj / w2 experts have per-expert SwiGLU hidden coordinates that are unrelated across experts, so
// shrinking toward a cross-expert pooled matrix mixes incompatible bases; shrink toward each expert's own diag(H_e).
bool is_routed_down_proj(std::string_view tensor, std::string_view role) noexcept {
    if (role == "expert-down" || role == "down") return true;
    return tensor.find("ffn_down") != std::string_view::npos || tensor.find("down_proj") != std::string_view::npos ||
           tensor.find(".w2.") != std::string_view::npos || tensor.ends_with(".w2");
}

// Bind before factor accounting, while this file's validated moments are resident.
// A shared input can feed several consumers. A bank consumer supplies a pool,
// while BANK#EXPERT identifies the expert's own observations.
void bind_inputs(std::vector<PlanLine>& plan, const ap::Plan& generated, const wei::calib::MomentSet& set) {
    std::map<std::string_view, std::string_view> inputs;
    for (const auto& input : set.inputs())
        for (const auto& consumer : input.consumers) {
            const auto [it, inserted] = inputs.try_emplace(consumer, input.name);
            if (!inserted && it->second != input.name) it->second = {};
        }
    for (std::size_t i = 0; i < plan.size(); ++i) {
        auto& line = plan[i];
        if (line.done) continue;
        const auto own = inputs.find(line.tensor);
        if (own != inputs.end() && own->second.empty())
            throw std::runtime_error(line.tensor + ": ambiguous calibration inputs, select one with --plan");
        if (own != inputs.end()) line.input = own->second;
        else if (set.find(line.tensor)) line.input = line.tensor;
        else continue;
        if (generated.lines[i].stage != rl::family::Stage::moe) continue;

        // Routed captures also use L<N>.ffn_pool (listed under shared
        // gate/up consumers) and L<N>.act_pool (down).
        if (const auto layer = ap::layer_of(line.tensor)) {
            const auto pool = "L" + std::to_string(*layer) +
                              (is_routed_down_proj(line.tensor, line.role) ? ".act_pool" : ".ffn_pool");
            if (pool != line.input && set.find(pool)) line.cone = pool;
        }
        const auto hash = line.tensor.rfind('#');
        if (line.cone.empty() && hash != std::string::npos) {
            const auto bank = std::string_view(line.tensor).substr(0, hash);
            const auto pool = inputs.find(bank);
            if (pool != inputs.end() && pool->second.empty())
                throw std::runtime_error(line.tensor + ": ambiguous calibration pools, select one with --plan");
            if (pool != inputs.end() && pool->second != line.input) line.cone = pool->second;
            else if (bank != line.input && set.find(bank)) line.cone = bank;
        }
    }
}

rl::calib::ConeTarget cone_target_of(const PlanLine& line) noexcept {
    if (line.cone == "self-diag" || line.cone == "diag" || is_routed_down_proj(line.tensor, line.role))
        return rl::calib::ConeTarget::own_diagonal;
    return rl::calib::ConeTarget::pooled;
}

// The factor of an input in a statistics file: one per basis (a pair line rotates its moments by H64 blocks),
// cone target, cone pool, tau and damp.
std::string factor_key(const PlanLine& line, std::size_t columns, double damp, bool act_order) {
    const auto hex64 = [](double v) {
        char buf[17];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(std::bit_cast<std::uint64_t>(v)));
        return std::string(buf);
    };
    const auto target = line.cone.empty() ? rl::calib::ConeTarget::pooled : cone_target_of(line);
    const std::string_view pool = target == rl::calib::ConeTarget::own_diagonal ? std::string_view{} : std::string_view(line.cone);
    std::string key = rl::pair_width(line.bits) ? (act_order ? "pair_ao|" : "pair|") : "g32|";
    key += std::to_string(line.input.size()) + ":" + line.input + "|";
    key += std::to_string(static_cast<unsigned>(target)) + "|";
    key += std::to_string(pool.size()) + ":" + std::string(pool) + "|";
    const double tau = line.cone.empty() ? 0.0 : line.tau.value_or(rl::calib::cone_tau(columns));
    key += hex64(tau) + "|" + hex64(damp);
    return key;
}

struct Statistics {
    wei::calib::MomentSet set;
    wei::Digest256 digest{};
};

// The inverse factors of one statistics file that later plan lines will read again: built at the first use of an
// input, dropped after its last. Without the cache every matrix builds its own (uses stays empty).
struct FactorCache {
    struct Slot {
        std::shared_ptr<const rl::calib::Factor> factor;
        std::uint64_t gpu_token = 0;
        std::size_t uses = 0;  // plan lines still to code against this input
    };
    std::map<std::string, Slot> inputs;
    std::uint64_t next_token = 1U;
};

Statistics read_statistics(const std::string& path, const wei::calib::Provenance& heldout) {
    std::shared_ptr<const wei::Source> file;
    if (const auto status = wei::open_source(path, file); !status)
        throw std::runtime_error("open calibration moments: " + status.detail);
    auto stream = wei::source_stream(file);
    Statistics out{wei::calib::MomentSet::read_packed(*stream, path, std::numeric_limits<std::size_t>::max()), {}};
    if (const auto status = wei::digest_slice({file, {0, file->size()}}, out.digest); !status)
        throw std::runtime_error("digest calibration moments: " + status.detail);
    wei::calib::require_separation(out.set.provenance(), nullptr, heldout);
    return out;
}

int build(const Args& a, const Job& job) {
    using Clock = std::chrono::steady_clock;
    const auto seconds_since = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); };
    const auto started = Clock::now();
    if (std::filesystem::exists(std::filesystem::symlink_status(job.out))) throw std::invalid_argument("output already exists: " + job.out);
    std::fprintf(stderr, "indexing %s\n", job.weights.c_str());
    wei::PackCheckpoint checkpoint;
    if (const auto status = wei::PackCheckpoint::open(job.weights, checkpoint); !status)
        throw std::runtime_error("index " + job.weights + ": " + status.detail);
    auto generated = job.mix ? generate_plan(job, checkpoint) : ap::Plan{};
    auto plan = job.mix ? coding_lines(generated) : read_plan(job.plan);
    if (job.mix && (!job.statistics || a.moments.empty())) print_plan(job, generated);
    if (a.cuda)
        std::fprintf(stderr, "cuda coder enabled (device %d%s): rot-lut325 / rot-lut275 matrices (plain and calibrated) use CUDA; "
                             "others stay on CPU\n",
                     a.cuda_device, a.cuda_fast ? ", fast GPU FP64 factor + FP32 FFMA" : ", bit-exact FP64");
    if (a.hip)
        std::fprintf(stderr, "hip coder enabled (device %d): rot-lut325 / rot-lut275 plain matrices use HIP; others stay on CPU\n", a.hip_device);
    // Keep the last factor resident across matrices sharing an input.
    std::unique_ptr<rl::cuda_pack::PairCalibDevice> calib_device;
    static const std::vector<std::string> no_statistics;
    const auto& moment_files = job.statistics ? a.moments : no_statistics;
    // Every matrix resolves and has an admitted shape before the checkpoint is hashed or anything is written.
    for (auto& line : plan) {
        wei::PackMatrixSource source;
        if (const auto status = wei::resolve_pack_matrix(checkpoint, line.tensor, source); !status)
            throw std::runtime_error(line.tensor + ": " + status.detail);
        line.weights = static_cast<std::uint64_t>(source.rows) * source.columns;
        std::uint64_t bytes = 0;
        if (rl::pair_width(line.bits)) {
            if (rl::pair_payload_bytes(line.bits, source.rows, source.columns) == 0U)
                throw std::runtime_error(line.tensor + ": a " + std::string(rl::pair_name(line.bits)) +
                                         " matrix needs complete 64-column groups and tiles");
        } else if (const auto status = wei::rot_lut_payload_bytes(rl::storage_of(line.bits), source.rows, source.columns, bytes); !status)
            throw std::runtime_error(line.tensor + ": " + status.detail);
        if (!line.input.empty() && moment_files.empty()) throw std::runtime_error(line.tensor + ": input " + line.input + " needs --moments");
    }
    // Check the fast kernel image before paying for the checkpoint digest.
    if (a.cuda_fast && std::any_of(plan.begin(), plan.end(), [](const auto& line) {
            return rl::pair_width(line.bits) && !line.input.empty();
        })) {
        rl::cuda_pack::PairCalibOptions options;
        options.device = a.cuda_device;
        options.fast = true;
        calib_device = std::make_unique<rl::cuda_pack::PairCalibDevice>(options);
    }
    std::fprintf(stderr, "hashing the checkpoint (SHA-256)\n");
    const auto hash_started = Clock::now();
    wei::Digest256 checkpoint_digest{};
    if (const auto status = checkpoint.digest(checkpoint_digest, a.recipe.threads); !status)
        throw std::runtime_error("checkpoint digest: " + status.detail);
    std::fprintf(stderr, "checkpoint SHA-256 %s (%.1f s)\n", hex(checkpoint_digest).c_str(), seconds_since(hash_started));
    std::vector<std::string_view> names;
    for (const auto& line : plan) names.push_back(line.tensor);
    wei::LowbitPackWriter writer(checkpoint_digest, job.out, names, wei::PackVersion::checked);
    std::size_t coded_count = 0;
    std::ofstream report;
    if (!job.report.empty()) {
        if (std::filesystem::exists(std::filesystem::symlink_status(job.report))) throw std::invalid_argument("report already exists: " + job.report);
        report.open(job.report);
        if (!report) throw std::runtime_error("cannot open report " + job.report);
        report << "tensor\trole\tbits\trows\tcolumns\tinput\tbits_per_weight\trel_weight_error\trel_output_error\n";
    }

    // A coded matrix waiting for its turn in plan order.
    struct Coded {
        rl::build::CodedMatrix coded;
        wei::Digest256 source_digest{}, calibration{};
        bool factor_reused = false;
        bool has_kish_weights = false;
        double tau = 0.0, effective_rows = 0.0, seconds = 0.0;
    };
    // Decodes and codes one matrix on `threads` threads. It shares nothing written but the factor cache, which only the
    // statistics passes use (one matrix at a time), so plain matrices can be prepared on several threads at once.
    const auto prepare = [&](const PlanLine& line, const Statistics* statistics, FactorCache* cache, unsigned threads) {
        wei::PackMatrixSource source;
        if (const auto status = wei::resolve_pack_matrix(checkpoint, line.tensor, source); !status)
            throw std::runtime_error(line.tensor + ": " + status.detail);
        std::vector<float> w;
        Coded out;
        if (const auto status = source.decode(w, &out.source_digest); !status) throw std::runtime_error(line.tensor + ": " + status.detail);
        const bool pair = rl::pair_width(line.bits);
        if (pair && !statistics) {
            const auto pair_started = Clock::now();
            if (a.cuda) {
                // Bitwise the CPU coder's payload (rot_lut_pack_cuda.hpp); the rows stream through the device.
                rl::cuda_pack::PairCoderOptions options;
                options.device = a.cuda_device;
                rl::cuda_pack::PairCoderResult cuda_pair;
                rl::cuda_pack::code_pair_matrix(w, source.rows, source.columns, options, cuda_pair, line.bits);
                // The device's own error sums of the decoded image: no second decode on the host.
                out.coded = rl::build::pair_coded_matrix_of_result(line.bits, w, source.rows, source.columns, std::move(cuda_pair));
            } else if (a.hip) {
                // Bitwise the CPU coder's payload and error sums (rot_lut_pack_hip.hpp): no host decode.
                rl::hip_pack::PairCoderOptions options;
                options.device = a.hip_device;
                rl::hip_pack::PairCoderResult hip_pair;
                rl::hip_pack::code_pair_matrix(w, source.rows, source.columns, options, hip_pair, line.bits);
                out.coded = rl::build::pair_coded_matrix_of_result(line.bits, w, source.rows, source.columns, std::move(hip_pair));
            } else {
                out.coded = line.bits == rl::kPair225Bits
                    ? rl::build::code_plain_pair_matrix<rl::build::PairFormat225>(w, source.rows, source.columns)
                    : line.bits == rl::kPair275Bits
                    ? rl::build::code_plain_pair_matrix<rl::build::PairFormat275>(w, source.rows, source.columns)
                    : rl::build::code_plain_pair_matrix<rl::build::PairFormat325>(w, source.rows, source.columns);
            }
            out.seconds = seconds_since(pair_started);
            return out;
        }
        rl::build::Recipe recipe = a.recipe;
        recipe.bits = line.bits;
        recipe.iso_var = line.iso_var;
        recipe.threads = threads;
        std::shared_ptr<const rl::calib::Factor> factor;
        double gpu_factor_identity_error = 0.0;
        bool use_gpu_factor = false;
        wei::Digest256& calibration = out.calibration;
        bool& factor_reused = out.factor_reused;
        double& tau = out.tau;
        // A pair entry reads its moments in the H64 basis of its format, the others in the H256 one.
        const auto make_factor = [&](std::vector<double> moments, double damp) {
            return pair ? rl::build::make_pair_factor(std::move(moments), source.columns, damp, recipe.threads, recipe.act_order)
                        : rl::build::make_factor(std::move(moments), source.columns, damp, recipe.threads);
        };
        if (statistics) {
            const auto full = [&](const std::string& name) {
                const auto* input = statistics->set.find(name);
                if (!input) throw std::runtime_error(line.tensor + ": input " + name + " is not in the statistics file of " + line.input);
                const bool is_matrix = input->layout == wei::calib::MomentLayout::full ||
                                       input->layout == wei::calib::MomentLayout::packed_lower;
                if (!is_matrix || input->width != source.columns)
                    throw std::runtime_error(line.tensor + ": input " + name + " needs full moments of width " +
                                             std::to_string(source.columns));
                return input;
            };
            const auto build_cone_moments = [&](const wei::calib::InputMoments* own, const wei::calib::InputMoments* pooled,
                                                double cone_tau, rl::calib::ConeTarget target) {
                const double n_eff = own->effective_rows();
                if (own->layout == wei::calib::MomentLayout::packed_lower) {
                    const std::span<const float> own_span = own->rows != 0U ? std::span<const float>(own->h_packed) : std::span<const float>{};
                    const std::span<const float> pool_span = pooled ? std::span<const float>(pooled->h_packed) : std::span<const float>{};
                    return rl::build::cone_moments_packed(own_span, n_eff, pool_span, source.columns, cone_tau, recipe.damp, target);
                }
                static const std::vector<double> empty_moments;
                return rl::build::cone_moments_effective(own->rows != 0U ? own->h : empty_moments, n_eff,
                                                         pooled ? pooled->h : empty_moments, source.columns, cone_tau, recipe.damp, target);
            };
            const auto cached_factor = [&](const std::string& key, auto&& build_factor) {
                if (cache) {
                    const auto slot = cache->inputs.find(key);
                    if (slot != cache->inputs.end()) {
                        if (slot->second.factor) {
                            factor = slot->second.factor;
                            factor_reused = true;
                        } else {
                            factor = std::make_shared<const rl::calib::Factor>(build_factor());
                            slot->second.factor = factor;
                        }
                        if (--slot->second.uses == 0U) cache->inputs.erase(slot);
                        return;
                    }
                }
                factor = std::make_shared<const rl::calib::Factor>(build_factor());
            };
            const auto* input = full(line.input);
            out.has_kish_weights = input->has_kish_weights();
            out.effective_rows = input->effective_rows();
            const std::string key = factor_key(line, source.columns, recipe.damp, recipe.act_order);
            if (pair && a.cuda_fast) {
                std::uint64_t token = 0U;
                if (cache) {
                    const auto slot = cache->inputs.find(key);
                    if (slot != cache->inputs.end()) {
                        if (slot->second.gpu_token == 0U) slot->second.gpu_token = cache->next_token++;
                        token = slot->second.gpu_token;
                        if (--slot->second.uses == 0U) cache->inputs.erase(slot);
                    }
                }
                bool rebuilt = false;
                if (!line.cone.empty()) {
                    const auto target = cone_target_of(line);
                    const wei::calib::InputMoments* pooled = nullptr;
                    if (target == rl::calib::ConeTarget::pooled) {
                        pooled = full(line.cone);
                        wei::calib::require_rows(*pooled, "calibration");
                    }
                    tau = line.tau.value_or(rl::calib::cone_tau(source.columns));
                    auto moments = build_cone_moments(input, pooled, tau, target);
                    gpu_factor_identity_error = calib_device->bind_moments_gpu(token, moments, source.columns, 0.0, recipe.act_order, rebuilt);
                    const rl::build::Cone cone{target == rl::calib::ConeTarget::own_diagonal ? std::string_view("self-diag") : std::string_view(line.cone),
                                               tau, target};
                    calibration = rl::build::calibration_identity(statistics->digest, line.input, recipe, &cone);
                } else {
                    wei::calib::require_rows(*input, "calibration");
                    auto full_moments = input->expand_full();
                    gpu_factor_identity_error = calib_device->bind_moments_gpu(token, full_moments, source.columns, recipe.damp, recipe.act_order,
                                                                               rebuilt);
                    calibration = rl::build::calibration_identity(statistics->digest, line.input, recipe);
                }
                factor_reused = !rebuilt;
                use_gpu_factor = true;
            } else if (!line.cone.empty()) {
                // A routed expert: gate/up shrink toward the bank's pooled input moments; down_proj/w2 (or explicit
                // cone=self-diag) shrinks toward the expert's own diag(H_e) to avoid cross-expert hidden basis mixing.
                const auto target = cone_target_of(line);
                const wei::calib::InputMoments* pooled = nullptr;
                if (target == rl::calib::ConeTarget::pooled) {
                    pooled = full(line.cone);
                    wei::calib::require_rows(*pooled, "calibration");
                }
                tau = line.tau.value_or(rl::calib::cone_tau(source.columns));
                cached_factor(key, [&] {
                    auto moments = build_cone_moments(input, pooled, tau, target);
                    return make_factor(std::move(moments), 0.0);
                });
                const rl::build::Cone cone{target == rl::calib::ConeTarget::own_diagonal ? std::string_view("self-diag") : std::string_view(line.cone),
                                           tau, target};
                calibration = rl::build::calibration_identity(statistics->digest, line.input, recipe, &cone);
            } else {
                wei::calib::require_rows(*input, "calibration");
                cached_factor(key, [&] { return make_factor(input->expand_full(), recipe.damp); });
                calibration = rl::build::calibration_identity(statistics->digest, line.input, recipe);
            }
        }
        const auto code_started = Clock::now();
        if (pair && use_gpu_factor) {
            out.coded = line.bits == rl::kPair225Bits
                ? rl::build::code_pair_matrix_resident<rl::build::PairFormat225>(*calib_device, w, source.rows, source.columns,
                                                                                 gpu_factor_identity_error, recipe)
                : line.bits == rl::kPair275Bits
                ? rl::build::code_pair_matrix_resident<rl::build::PairFormat275>(*calib_device, w, source.rows, source.columns,
                                                                                 gpu_factor_identity_error, recipe)
                : rl::build::code_pair_matrix_resident<rl::build::PairFormat325>(*calib_device, w, source.rows, source.columns,
                                                                                 gpu_factor_identity_error, recipe);
        } else if (pair && a.cuda) {
            // Bitwise the CPU calibrated coder's entry and numbers (rot_lut_pack_cuda.hpp).
            if (!calib_device) {
                rl::cuda_pack::PairCalibOptions options;
                options.device = a.cuda_device;
                calib_device = std::make_unique<rl::cuda_pack::PairCalibDevice>(options);
            }
            out.coded = line.bits == rl::kPair225Bits
                ? rl::build::code_pair_matrix<rl::build::PairFormat225>(*calib_device, w, source.rows, source.columns, factor, recipe)
                : line.bits == rl::kPair275Bits
                ? rl::build::code_pair_matrix<rl::build::PairFormat275>(*calib_device, w, source.rows, source.columns, factor, recipe)
                : rl::build::code_pair_matrix<rl::build::PairFormat325>(*calib_device, w, source.rows, source.columns, factor, recipe);
        } else if (line.bits == rl::kPair225Bits) {
            out.coded = rl::build::code_pair_matrix<rl::build::PairFormat225>(w, source.rows, source.columns, *factor, recipe);
        } else if (line.bits == rl::kPair275Bits) {
            out.coded = rl::build::code_pair_matrix<rl::build::PairFormat275>(w, source.rows, source.columns, *factor, recipe);
        } else if (pair) {
            out.coded = rl::build::code_pair_matrix<rl::build::PairFormat325>(w, source.rows, source.columns, *factor, recipe);
        } else out.coded = rl::build::code_matrix(w, source.rows, source.columns, factor.get(), recipe);
        out.seconds = seconds_since(code_started);
        return out;
    };
    // Reports and appends a prepared matrix; called on this thread, in plan order.
    const auto commit = [&](PlanLine& line, Coded&& prepared) {
        auto& coded = prepared.coded;
        const bool factor_reused = prepared.factor_reused;
        const double tau = prepared.tau;
        rl::build::Recipe recipe = a.recipe;
        recipe.iso_var = line.iso_var;
        ++coded_count;
        std::fprintf(stderr, "[%zu/%zu] %s  %u-width %s  %zu x %zu  rel.err %.3e  (%.1f s, %.0f s elapsed)\n", coded_count,
                     plan.size(), line.tensor.c_str(), line.bits, line.role.c_str(), coded.rows, coded.columns,
                     coded.relative_weight_error, prepared.seconds, seconds_since(started));
        std::printf("{\"tensor\":\"%s\",\"role\":\"%s\",\"identity\":\"%s\",\"outputs\":%zu,\"inputs\":%zu,"
                    "\"bits_per_weight\":%.4f,\"payload_bytes\":%zu,\"table\":[",
                    json(line.tensor).c_str(), line.role.c_str(), std::string(rl::identity_of(line.bits)).c_str(), coded.rows,
                    coded.columns, coded.bits_per_weight(), coded.entry.payload.size());
        for (std::size_t i = 0; i < coded.table.size(); ++i) std::printf("%s%d", i ? "," : "", coded.table[i]);
        std::printf("],\"input\":\"%s\",\"relative_weight_error\":%.6e", json(line.input).c_str(), coded.relative_weight_error);
        if (coded.calibrated)
            std::printf(",\"damp\":%g,\"factor_identity_error\":%.3e,\"factor_reused\":%s,\"relative_output_error\":%.6e",
                        recipe.damp, coded.factor_identity_error, factor_reused ? "true" : "false", coded.relative_output_error);
        if (coded.calibrated && std::isfinite(coded.plain_output_error))
            std::printf(",\"plain_relative_output_error\":%.6e", coded.plain_output_error);
        if (!line.cone.empty()) {
            std::printf(",\"cone\":\"%s\",\"cone_target\":\"%s\",\"cone_tau\":%g,\"effective_rows\":%.6f", json(line.cone).c_str(),
                        cone_target_of(line) == rl::calib::ConeTarget::own_diagonal ? "own-diagonal" : "pooled", tau,
                        prepared.effective_rows);
            if (prepared.has_kish_weights) std::printf(",\"kish_weighted\":true");
        }
        if (recipe.iso_var) std::printf(",\"iso_var_alpha\":%g,\"iso_var_mean_factor\":%.6f", *recipe.iso_var, coded.iso_var_mean_factor);
        std::printf("}\n");
        std::fflush(stdout);
        if (report.is_open()) {
            report << line.tensor << '\t' << line.role << '\t' << line.bits << '\t' << coded.rows << '\t' << coded.columns << '\t'
                   << (line.input.empty() ? "-" : line.input) << '\t' << coded.bits_per_weight() << '\t'
                   << coded.relative_weight_error << '\t';
            if (coded.calibrated) report << coded.relative_output_error;
            else report << '-';
            report << '\n';
        }
        rl::build::add_matrix(writer, line.tensor, line.role, prepared.source_digest, prepared.calibration, std::move(coded));
        line.done = true;
    };
    const auto code = [&](PlanLine& line, const Statistics* statistics, FactorCache* cache) {
        commit(line, prepare(line, statistics, cache, a.recipe.threads));
    };

    if (!moment_files.empty()) {
        wei::calib::Provenance heldout;
        for (const auto& manifest : a.heldout) heldout.add_manifest(manifest);
        for (const auto& path : moment_files) {
            const Statistics statistics = read_statistics(path, heldout);
            if (job.mix) bind_inputs(plan, generated, statistics.set);
            // An input read by more than one matrix of this file keeps its factor until the last of them.
            FactorCache cache;
            if (a.factor_cache) {
                for (const auto& line : plan)
                    if (!line.done && !line.input.empty())
                        if (const auto* input = statistics.set.find(line.input))
                            ++cache.inputs[factor_key(line, input->width, a.recipe.damp, a.recipe.act_order)].uses;
                std::erase_if(cache.inputs, [](const auto& entry) { return entry.second.uses < 2U; });
            }
            // Keep every routed expert of a layer touched by this moments file contiguous in plan order so
            // uncalibrated tail experts do not break affine per-layer expert layouts (ds41_tier_site.cu).
            std::set<std::string> touched_expert_banks;
            for (const auto& line : plan) {
                if (line.done || line.input.empty() || line.role != "routed-expert") continue;
                if (!statistics.set.find(line.input)) continue;
                const auto pos = line.tensor.find(".experts.");
                if (pos != std::string::npos) touched_expert_banks.insert(line.tensor.substr(0U, pos + 9U));
            }
            for (auto& line : plan) {
                if (line.done) continue;
                if (!line.input.empty() && statistics.set.find(line.input)) {
                    code(line, &statistics, &cache);
                } else if (line.input.empty() && line.role == "routed-expert" && !touched_expert_banks.empty()) {
                    const auto pos = line.tensor.find(".experts.");
                    if (pos != std::string::npos && touched_expert_banks.contains(line.tensor.substr(0U, pos + 9U)))
                        code(line, nullptr, nullptr);
                }
            }
        }
        if (job.mix) {
            std::size_t matched = 0;
            for (std::size_t i = 0; i < plan.size(); ++i) {
                if (plan[i].input.empty()) continue;
                ++matched;
                generated.lines[i].input = plan[i].input;
                generated.lines[i].cone = plan[i].cone;
            }
            if (!matched) throw std::runtime_error("--auto: no matching consumers in --moments");
            std::fprintf(stderr, "--auto: %zu calibrated matrices, %zu unmatched (plain)\n", matched, plan.size() - matched);
            print_plan(job, generated);
        }
    }
    // The plain matrices: up to `jobs` small ones in flight on one thread each, committed in plan order.
    const unsigned jobs = a.jobs != 0U ? a.jobs : a.recipe.threads;
    std::deque<std::pair<PlanLine*, std::future<Coded>>> pending;
    const auto commit_oldest = [&] {
        auto [line, result] = std::move(pending.front());
        pending.pop_front();
        commit(*line, result.get());
    };
    for (auto& line : plan) {
        if (line.done) continue;
        const bool pooled = jobs > 1U && line.input.empty() && line.weights <= kPooledWeights && !((a.cuda || a.hip) && rl::pair_width(line.bits));
        while (!pending.empty() && (!pooled || pending.size() >= jobs)) commit_oldest();
        if (!line.input.empty()) throw std::runtime_error(line.tensor + ": no --moments file holds input " + line.input);
        if (!pooled) {
            code(line, nullptr, nullptr);
            continue;
        }
        pending.emplace_back(&line, std::async(std::launch::async, [&prepare, &line] { return prepare(line, nullptr, nullptr, 1U); }));
    }
    while (!pending.empty()) commit_oldest();
    if (const auto status = writer.finish(); !status) throw std::runtime_error(status.detail);
    if (report.is_open()) {
        report.close();
        if (!report) throw std::runtime_error("short write of " + job.report);
    }
    if (a.no_verify) {
        std::fprintf(stderr, "wrote %s (%zu matrices, %.0f s); verification skipped (--no-verify)\n",
                     job.out.c_str(), plan.size(), seconds_since(started));
        return 0;
    }
    std::fprintf(stderr, "wrote %s (%zu matrices, %.0f s); verifying\n", job.out.c_str(), plan.size(), seconds_since(started));
    // Re-open what was published: the line below describes the file a loader will read.
    return print_pack(job.out, &checkpoint_digest, a.recipe.threads);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse(argc, argv);
        if (a.inspect.empty()) {
            Job main_job{a.weights, a.plan, a.out, a.report, a.family, a.mix, a.print_plan, a.family == "dflash", true};
            if (const int status = build(a, main_job); status != 0 || a.dflash.empty()) return status;
            // The drafter's own pack, coded from the drafter's checkpoint (--dflash-rot-lut binds it).
            Job drafter{a.dflash, {}, a.dflash_out, {}, "dflash", a.dflash_bits == 4U ? ap::Mix::lut4 : ap::Mix::lut6, {}, true, false};
            return build(a, drafter);
        }
        if (a.weights.empty()) return print_pack(a.inspect, nullptr, a.recipe.threads);
        wei::PackCheckpoint checkpoint;
        if (const auto status = wei::PackCheckpoint::open(a.weights, checkpoint); !status)
            throw std::runtime_error("index " + a.weights + ": " + status.detail);
        wei::Digest256 digest{};
        if (const auto status = checkpoint.digest(digest, a.recipe.threads); !status) throw std::runtime_error("checkpoint digest: " + status.detail);
        return print_pack(a.inspect, &digest, a.recipe.threads);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-rot-lut-pack-build: %s\n", e.what());
        return 1;
    }
}
