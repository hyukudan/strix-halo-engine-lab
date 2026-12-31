#pragma once
// Model-family binding of a rot-lut pack (strix/weight/rot_lut_pack.hpp): one opt-in contract for every engine that
// wants rot-lut4-g32-v1 / rot-lut6-g32-v1 matrices for its vocabulary head, its dense projections or its routed expert
// banks. Host side, any model and backend; the device half is strix/hip_rot_lut_family.hpp.
//
//   STRIX_ROT_LUT_PACK   path of a checked pack (strix-lowbit-pack/v3) built by strix-rot-lut-pack-build from the
//                        checkpoint the engine loads. `0` / `off`: no pack, and no look beside the checkpoint.
//                        `auto`: the verified pack that sits beside the checkpoint under FAST / TURBO (below), for
//                        every family that binds through bind_pack(request, checkpoint_path, log). Unset: a family
//                        that reads pack_request_from_environment() discovers as for `auto`; a family that reads
//                        pack_from_environment() opens nothing and is the incumbent path, byte for byte.
//
// Sibling discovery (discover_sibling_pack). Placing a pack beside the checkpoint is the opt-in, as a drafter bundle
// beside a model is: no switch is needed. Candidates, in order: <stem>.rotlut-pack, <stem>.rotlut46.pack,
// <file name>.rotlut-pack, then every other *.rotlut-pack / *.rotlut46.pack of the checkpoint's directory by name.
// A candidate binds only when it opens as a rot-lut pack, the tier admits its first gate (6-bit only: FAST or TURBO;
// any 4-bit entry: TURBO) and its checkpoint digest equals the SHA-256 of the checkpoint (hashed once, and only when
// a candidate survived the index checks). EXACT, the default profile, quality and a baseline run never look. A
// discovered pack is never a refusal: one that does not verify or bind is skipped with one discovery line (and a
// strix-decline/v1 record when the tier or the family's naming map kept it out) and the incumbent weights run.
// Discovery is admission, not qualification: the pack's gate verdict and timing receipt are still the builder's to
// produce (AGENTS.md "Performance tiers").
//
// What a family supplies (and nothing else): its tensor naming map, as a classifier from a checkpoint tensor name to
// the stage class that tensor feeds (head / dense / moe), and the set of stage classes its forward can evaluate from a
// rot-lut matrix today (`stage_forms`). An expert bank may be packed whole or as BANK#EXPERT entries: the classifier
// sees the bank name.
//
// What the binding does, in this order, and refuses by name (std::invalid_argument, never a downgrade):
//   1. a baseline run keeps the incumbent weights;
//   2. the pack opens through rot_lut::open_pack against the SHA-256 of the checkpoint (a pack coded from other bytes
//      is stale), optionally pinned to a content identity;
//   3. the tier admits the pack's first gate: a pack of 6-bit entries only needs FAST or TURBO, any 4-bit entry needs
//      TURBO. EXACT, the default profile and quality never admit a pack;
//   4. every entry is a tensor the family declares, and binds against its checkpoint source (shape, source digest,
//      payload digest: rot_lut::bind_matrix).
// A bound stage class the family's forward has no rot-lut form for is recorded as a decline (strix-decline/v1,
// origin=backend): the matrices of that class stay on the incumbent weights and the receipt says so. A stage class the
// pack does not cover is not a decline: the pack decides what it replaces.
//
// Identity. A consumer states Binding::summary.tag in its receipts and keys its caches with it; a rot-lut evaluation
// is its own numerical identity, never the incumbent's.
// Home: shared (backend-neutral loading).
#include "strix/core/profile_name.hpp"
#include "strix/env_flags.hpp"
#include "strix/profile/decline.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/rot_lut_pack.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::weight::rot_lut::family {

inline constexpr const char* kPackEnv = "STRIX_ROT_LUT_PACK";
// Request::pack value that asks for sibling discovery (also the meaning of STRIX_ROT_LUT_PACK=auto).
inline constexpr std::string_view kAutoPack = "auto";
inline constexpr std::string_view kPackSuffix = ".rotlut-pack", kPack46Suffix = ".rotlut46.pack";
inline constexpr std::string_view kDiscoveryReceipt = "strix-rot-lut-pack-discovery/v1";
// Directory entries looked at by one discovery (a model directory is not a pack store).
inline constexpr std::size_t kSiblingScanLimit = 4096U, kSiblingCandidateLimit = 32U;

// True for the explicit off spellings of the switch: 0, off, false, no, none (any case).
[[nodiscard]] constexpr bool pack_switch_off(std::string_view value) noexcept {
    const auto same = [value](std::string_view word) {
        if (value.size() != word.size()) return false;
        for (std::size_t i = 0; i < word.size(); ++i) {
            const char c = value[i];
            if ((c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c) != word[i]) return false;
        }
        return true;
    };
    return same("0") || same("off") || same("false") || same("no") || same("none");
}
[[nodiscard]] constexpr bool pack_switch_auto(std::string_view value) noexcept { return value == kAutoPack; }

// Stage class of a matrix: which evaluation of the forward it feeds.
enum class Stage : std::uint8_t { head, dense, moe };
inline constexpr std::size_t kStages = 3;
[[nodiscard]] constexpr std::string_view stage_name(Stage stage) noexcept {
    switch (stage) {
        case Stage::head: return "head";
        case Stage::dense: return "dense";
        case Stage::moe: return "moe";
    }
    return "head";
}
[[nodiscard]] constexpr unsigned stage_bit(Stage stage) noexcept { return 1U << static_cast<unsigned>(stage); }

// The shared tensor roles (strix/weight/types.hpp) by stage class; no value for a role rot-lut matrices never carry.
[[nodiscard]] constexpr std::optional<Stage> stage_of(Role role) noexcept {
    switch (role) {
        case Role::head: return Stage::head;
        case Role::attention_q:
        case Role::attention_k:
        case Role::attention_v:
        case Role::attention_o:
        case Role::dense_gate:
        case Role::dense_up:
        case Role::dense_down: return Stage::dense;
        case Role::expert_gate:
        case Role::expert_up:
        case Role::expert_down: return Stage::moe;
        default: return std::nullopt;
    }
}

// BANK of a BANK#EXPERT entry name (weight::packed_expert_name), or the name itself.
[[nodiscard]] constexpr std::string_view bank_of(std::string_view tensor) noexcept {
    const auto mark = tensor.rfind('#');
    if (mark == std::string_view::npos || mark + 1U == tensor.size()) return tensor;
    for (const char c : tensor.substr(mark + 1U))
        if (c < '0' || c > '9') return tensor;
    return tensor.substr(0, mark);
}
// Expert index of a BANK#EXPERT entry name.
[[nodiscard]] constexpr std::optional<std::uint32_t> expert_of(std::string_view tensor) noexcept {
    const auto bank = bank_of(tensor);
    if (bank.size() == tensor.size()) return std::nullopt;
    std::uint64_t value = 0;
    for (const char c : tensor.substr(bank.size() + 1U)) {
        value = value * 10U + static_cast<std::uint64_t>(c - '0');
        if (value > 0xffffffffULL) return std::nullopt;
    }
    return static_cast<std::uint32_t>(value);
}

// The family's tensor naming map: the stage class of a checkpoint tensor (the bank name of an expert entry), or no
// value for a tensor the family does not evaluate as a matrix.
using Classifier = std::function<std::optional<Stage>(std::string_view tensor)>;
// The checkpoint source of a pack entry by name (weight::resolve_pack_matrix over the engine's checkpoint).
using SourceResolver = std::function<Status(std::string_view tensor, PackMatrixSource& out)>;

struct Request {
    std::string_view family;       // receipt name of the engine ("inkling2-mini", "hy4", "ernie")
    std::string pack;              // empty: off
    profile::Name tier = profile::Name::standard;
    bool baseline = false;
    unsigned stage_forms = 0U;     // stage_bit() of every class the engine's forward evaluates from a rot-lut matrix
    Classifier classify{};
    const Digest256* pinned = nullptr;  // optional: the content identity a receipt pinned
};

struct BoundMatrix {
    Stage stage = Stage::head;
    std::optional<std::uint32_t> expert{};  // BANK#EXPERT entries
    std::string bank;                       // classifier key
    unsigned bits = 0;                      // 4, 6 (matrix) | 325 (tiles325) | 275 (tiles275) | 225 (tiles225)
    PackMatrix matrix;
    PackTiles tiles325;
    PackTiles275 tiles275;
    PackTiles225 tiles225;

    [[nodiscard]] bool is_pair() const noexcept { return pair_width(bits); }
    [[nodiscard]] std::string_view tensor_name() const noexcept {
        if (bits == kPairBits) return tiles325.tensor;
        if (bits == kPair275Bits) return tiles275.tensor;
        if (bits == kPair225Bits) return tiles225.tensor;
        return matrix.tensor;
    }
};

struct Binding {
    std::shared_ptr<const LowbitPack> pack;  // null: off
    PackSummary summary{};
    std::vector<BoundMatrix> matrices;       // every entry of the pack, in pack order
    unsigned stage_forms = 0U;               // the request's
    std::array<std::size_t, kStages> bound{};  // entries per stage class

    [[nodiscard]] bool enabled() const noexcept { return pack != nullptr; }
    // The engine evaluates this stage class from the pack (it has the form and the pack covers the class).
    [[nodiscard]] bool consumes(Stage stage) const noexcept {
        return enabled() && (stage_forms & stage_bit(stage)) != 0U && bound[static_cast<std::size_t>(stage)] != 0U;
    }
    [[nodiscard]] const BoundMatrix* find(std::string_view tensor) const noexcept {
        for (const auto& m : matrices)
            if (m.tensor_name() == tensor) return &m;
        return nullptr;
    }
    // Expert `expert` of a bank packed as BANK#EXPERT entries.
    [[nodiscard]] const BoundMatrix* find_expert(std::string_view bank, std::uint32_t expert) const noexcept {
        for (const auto& m : matrices)
            if (m.bank == bank && m.expert && *m.expert == expert) return &m;
        return nullptr;
    }
    // One line for the startup stream and --print-effective-config.
    [[nodiscard]] std::string receipt(std::string_view family_name) const {
        std::string out = "strix-rot-lut-pack/v1 family=" + std::string(family_name);
        if (!enabled()) return out + " effective=off";
        out += " effective=bound identity=" + summary.tag + " first_gate=" + std::string(summary.first_gate);
        for (const Stage stage : {Stage::head, Stage::dense, Stage::moe}) {
            out += " " + std::string(stage_name(stage)) + "=" + std::to_string(bound[static_cast<std::size_t>(stage)]);
            if (bound[static_cast<std::size_t>(stage)] != 0U) out += consumes(stage) ? ":consumed" : ":declined";
        }
        return out;
    }
};

// Empty when `tier` admits a pack whose first gate is `first_gate` ("fast" or "turbo"), else the refusal.
[[nodiscard]] inline std::string tier_refusal(std::string_view first_gate, std::string_view tag, profile::Name tier,
    bool baseline) {
    const std::string value = std::string(kPackEnv) + " (" + std::string(tag) + ")";
    if (baseline) return value + " refused: a baseline run keeps the incumbent weights";
    const bool fast = tier == profile::Name::fast, turbo = tier == profile::Name::turbo;
    if (first_gate == "fast" ? (fast || turbo) : turbo) return {};
    return value + " requires a " + (first_gate == "fast" ? "FAST or TURBO" : "TURBO") + " profile";
}

// The binding over an already indexed checkpoint: `checkpoint` is its SHA-256 and `source` resolves an entry's source
// matrix. Throws std::invalid_argument for every refusal of the header comment; declines go to `log`.
[[nodiscard]] inline Binding bind_pack(const Request& request, const Digest256& checkpoint, const SourceResolver& source,
    std::ostream& log) {
    Binding out;
    if (request.pack.empty() || pack_switch_off(request.pack)) return out;
    if (pack_switch_auto(request.pack))
        throw std::invalid_argument(std::string(kPackEnv) + "=auto needs the checkpoint path (sibling discovery)");
    const std::string name(request.family);
    if (request.baseline) throw std::invalid_argument(tier_refusal("turbo", request.pack, request.tier, true));
    if (!request.classify) throw std::invalid_argument(name + ": no rot-lut tensor naming map");
    std::shared_ptr<const LowbitPack> pack;
    PackSummary summary;
    if (const auto status = open_pack(request.pack, checkpoint, pack, summary, request.pinned); !status)
        throw std::invalid_argument(std::string(kPackEnv) + "=" + request.pack + ": " + status.detail);
    if (const auto refusal = tier_refusal(summary.first_gate, summary.tag, request.tier, false); !refusal.empty())
        throw std::invalid_argument(refusal);
    out.matrices.reserve(pack->entries().size());
    for (const auto& entry : pack->entries()) {
        BoundMatrix bound;
        bound.bank = std::string(bank_of(entry.tensor));
        bound.expert = expert_of(entry.tensor);
        const auto stage = request.classify(bound.bank);
        if (!stage)
            throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + name +
                                        " declares no matrix stage for tensor " + entry.tensor);
        bound.stage = *stage;
        if (bound.expert && *stage != Stage::moe)
            throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + entry.tensor +
                                        " is an expert entry of a tensor that is not a routed bank");
        PackMatrixSource matrix_source;
        if (const auto status = source(entry.tensor, matrix_source); !status)
            throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + entry.tensor + ": " +
                                        status.detail);
        const unsigned bits = width_of(entry.storage);
        if (pair_width(bits)) {
            if (*stage != Stage::moe)
                throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + entry.tensor +
                                            " is a pair-format entry for a non-moe stage");
            std::optional<Slice> slice;
            if (const auto status = pack->find(entry.tensor, entry.storage, matrix_source, slice); !status)
                throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + entry.tensor + ": " +
                                            status.detail);
            const auto status = bits == kPairBits    ? bind_tiles(*pack, entry.tensor, bound.tiles325)
                              : bits == kPair275Bits ? bind_tiles(*pack, entry.tensor, bound.tiles275)
                                                     : bind_tiles(*pack, entry.tensor, bound.tiles225);
            if (!status)
                throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + entry.tensor + ": " +
                                            status.detail);
            bound.bits = bits;
        } else {
            if (const auto status = bind_matrix(*pack, entry.tensor, matrix_source, bound.matrix); !status)
                throw std::invalid_argument(std::string(kPackEnv) + " (" + summary.tag + "): " + entry.tensor + ": " +
                                            status.detail);
            bound.bits = bound.matrix.bits;
        }
        ++out.bound[static_cast<std::size_t>(bound.stage)];
        out.matrices.push_back(std::move(bound));
    }
    out.pack = std::move(pack);
    out.summary = std::move(summary);
    out.stage_forms = request.stage_forms;
    for (const Stage stage : {Stage::head, Stage::dense, Stage::moe}) {
        const auto count = out.bound[static_cast<std::size_t>(stage)];
        if (count == 0U || (request.stage_forms & stage_bit(stage)) != 0U) continue;
        profile::record_decline({std::string(kPackEnv) + ":" + std::string(stage_name(stage)), out.summary.tag, "incumbent",
            profile::DeclineOrigin::backend, {},
            name + " has no rot-lut " + std::string(stage_name(stage)) + " stage form bound (" + std::to_string(count) +
                " pack matrices stay on the incumbent weights)"}, log);
    }
    return out;
}

// ---- sibling discovery ----------------------------------------------------------------------------------------------
// The pack file names discovery looks for beside `checkpoint_path` (a checkpoint file, a checkpoint directory or its
// index JSON), existing regular files only, in binding order; names only, nothing is opened. Never throws.
[[nodiscard]] inline std::vector<std::string> sibling_pack_candidates(const std::string& checkpoint_path) {
    namespace fs = std::filesystem;
    std::vector<std::string> out;
    if (checkpoint_path.empty()) return out;
    std::error_code ec;
    fs::path input(checkpoint_path);
    // An index JSON stands for its directory, as PackCheckpoint::open reads it.
    if (input.extension() == ".json" && input.has_filename()) input = input.has_parent_path() ? input.parent_path() : fs::path(".");
    const bool directory = fs::is_directory(input, ec);
    if (directory && !input.has_filename()) input = input.parent_path();  // "ckpt/" names the directory "ckpt"
    const fs::path scan = directory ? input : (input.has_parent_path() ? input.parent_path() : fs::path("."));
    const fs::path beside = directory ? (input.has_parent_path() ? input.parent_path() : fs::path(".")) : scan;
    const auto add = [&](const fs::path& candidate) {
        std::error_code status;
        if (out.size() >= kSiblingCandidateLimit || !fs::is_regular_file(candidate, status)) return;
        auto text = candidate.string();
        if (std::ranges::find(out, text) == out.end()) out.push_back(std::move(text));
    };
    const std::string file = input.filename().string(), stem = input.stem().string();
    if (!stem.empty() && stem != "." && stem != "..") {
        add(beside / (stem + std::string(kPackSuffix)));
        add(beside / (stem + std::string(kPack46Suffix)));
        if (file != stem) add(beside / (file + std::string(kPackSuffix)));
        if (directory) {  // a pack kept inside the checkpoint directory under the directory's name
            add(input / (file + std::string(kPackSuffix)));
            add(input / (file + std::string(kPack46Suffix)));
        }
    }
    // Directory-adjacent packs under any other name: the checkpoint digest decides, the name only orders them.
    std::vector<std::string> others;
    std::size_t seen = 0;
    for (fs::directory_iterator it(scan, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end;
         it.increment(ec)) {
        if (++seen > kSiblingScanLimit) break;
        const auto name = it->path().filename().string();
        if (name.ends_with(kPackSuffix) || name.ends_with(kPack46Suffix)) others.push_back(it->path().string());
    }
    std::ranges::sort(others);
    for (const auto& other : others) add(other);
    return out;
}

// SHA-256 of the checkpoint a discovery verifies against; called at most once, and only for a surviving candidate.
using CheckpointDigest = std::function<Status(Digest256& out)>;

struct Discovery {
    std::string pack;                       // empty: nothing verified beside the checkpoint
    PackSummary summary{};                  // of `pack`
    std::optional<Digest256> checkpoint{};  // set when the checkpoint was hashed
    std::size_t candidates = 0;             // files looked at
    [[nodiscard]] bool found() const noexcept { return !pack.empty(); }
};

// The verified pack beside `checkpoint_path` that `tier` admits, or nothing. `digest` supplies the checkpoint's
// SHA-256 (default: a PackCheckpoint read of `checkpoint_path`). Index checks come first, the checkpoint hash once
// and last. One kDiscoveryReceipt line per skipped candidate and one for the result go to `log`; a candidate the tier
// keeps out is also a strix-decline/v1 record. Never throws for a file it finds.
[[nodiscard]] inline Discovery discover_sibling_pack(const std::string& checkpoint_path, profile::Name tier,
    std::ostream& log, const CheckpointDigest& digest = {}, std::string_view family = {}) {
    Discovery out;
    if (tier != profile::Name::fast && tier != profile::Name::turbo) return out;
    const auto candidates = sibling_pack_candidates(checkpoint_path);
    out.candidates = candidates.size();
    if (candidates.empty()) return out;
    const std::string who = family.empty() ? std::string() : " family=" + std::string(family);
    const auto skip = [&](const std::string& path, std::string_view reason) {
        log << kDiscoveryReceipt << who << " pack=" << path << " result=skipped reason=\"" << reason << "\"\n";
    };
    struct Open {
        std::string path;
        Digest256 checkpoint{};
        PackSummary summary;
    };
    std::vector<Open> admitted;
    for (const auto& path : candidates) {
        try {
            LowbitPack pack;
            if (const auto status = LowbitPack::inspect(path, pack); !status) {
                skip(path, status.detail);
                continue;
            }
            PackSummary summary;
            if (const auto status = summarise(pack, summary); !status) {
                skip(path, status.detail);
                continue;
            }
            if (!tier_refusal(summary.first_gate, summary.tag, tier, false).empty()) {
                // Recorded: a pack the user placed and the tier does not run is not off in silence.
                profile::record_decline({std::string(kPackEnv), summary.tag, "incumbent", profile::DeclineOrigin::resolver,
                    {}, "sibling pack " + path + " holds a 4-bit entry: it binds under --profile turbo only"}, log);
                continue;
            }
            admitted.push_back({path, pack.checkpoint(), std::move(summary)});
        } catch (const std::exception& error) {
            skip(path, error.what());
        }
    }
    if (admitted.empty()) return out;
    Digest256 checkpoint{};
    try {
        Status status{};
        if (digest) {
            status = digest(checkpoint);
        } else {
            PackCheckpoint opened;
            status = PackCheckpoint::open(checkpoint_path, opened);
            if (status) status = opened.digest(checkpoint);
        }
        if (!status) {
            skip(admitted.front().path, "checkpoint digest: " + status.detail);
            return out;
        }
    } catch (const std::exception& error) {
        skip(admitted.front().path, std::string("checkpoint digest: ") + error.what());
        return out;
    }
    out.checkpoint = checkpoint;
    for (auto& candidate : admitted) {
        if (candidate.checkpoint.bytes != checkpoint.bytes) {
            skip(candidate.path, "coded from another checkpoint (stale, or a neighbour's pack)");
            continue;
        }
        out.pack = std::move(candidate.path);
        out.summary = std::move(candidate.summary);
        log << kDiscoveryReceipt << who << " pack=" << out.pack << " result=found identity=" << out.summary.tag
            << " first_gate=" << out.summary.first_gate << " off_switch=" << kPackEnv << "=off\n";
        break;
    }
    return out;
}

// The binding for an engine that loads `checkpoint_path` (a safetensors or GGUF file, a checkpoint directory or its
// index: weight::PackCheckpoint).
//   request.pack empty or an off spelling   off, nothing is read
//   request.pack a path                     the explicit switch: every refusal of the header comment throws
//   request.pack "auto"                     sibling discovery under FAST / TURBO; nothing is read on another tier or
//                                           in a baseline run, and a pack that does not bind is declined, not thrown
// The checkpoint digest is a full read of the checkpoint, paid only by a run that names a pack or has one beside it.
[[nodiscard]] inline Binding bind_pack(const Request& request, const std::string& checkpoint_path, std::ostream& log) {
    if (request.pack.empty() || pack_switch_off(request.pack)) return {};
    const bool discover = pack_switch_auto(request.pack);
    if (discover && (request.baseline || (request.tier != profile::Name::fast && request.tier != profile::Name::turbo)))
        return {};
    if (request.baseline) throw std::invalid_argument(tier_refusal("turbo", request.pack, request.tier, true));
    PackCheckpoint checkpoint;
    Digest256 digest{};
    const auto open = [&]() -> Status {
        if (const auto status = PackCheckpoint::open(checkpoint_path, checkpoint); !status)
            return {status.code, "index " + checkpoint_path + ": " + status.detail};
        if (const auto status = checkpoint.digest(digest); !status)
            return {status.code, "checkpoint digest: " + status.detail};
        return {};
    };
    const SourceResolver source = [&checkpoint](std::string_view tensor, PackMatrixSource& out) {
        return resolve_pack_matrix(checkpoint, tensor, out);
    };
    if (!discover) {
        if (const auto status = open(); !status) throw std::invalid_argument(std::string(kPackEnv) + ": " + status.detail);
        return bind_pack(request, digest, source, log);
    }
    // Names first: a checkpoint with no pack beside it is never opened or hashed here.
    if (sibling_pack_candidates(checkpoint_path).empty()) return {};
    const auto found = discover_sibling_pack(checkpoint_path, request.tier, log, [&](Digest256& out) {
        const auto status = open();
        out = digest;
        return status;
    }, request.family);
    if (!found.found()) return {};
    Request bound = request;
    bound.pack = found.pack;
    try {
        return bind_pack(bound, digest, source, log);
    } catch (const std::invalid_argument& error) {
        profile::record_decline({std::string(kPackEnv), found.summary.tag, "incumbent", profile::DeclineOrigin::load, {},
            "sibling pack " + found.pack + " does not bind: " + error.what()}, log);
        return {};
    }
}

// Multi-part GGUF binding: opens all parts via PackCheckpoint::open_parts so split GGUF checkpoints bind
// identically to single-file checkpoints (including sibling discovery next to parts.front()).
[[nodiscard]] inline Binding bind_pack(const Request& request, std::span<const std::filesystem::path> parts,
    std::ostream& log) {
    if (request.pack.empty() || pack_switch_off(request.pack)) return {};
    if (parts.empty()) throw std::invalid_argument(std::string(kPackEnv) + ": checkpoint has no parts");
    if (parts.size() == 1U) return bind_pack(request, parts.front().string(), log);
    const bool discover = pack_switch_auto(request.pack);
    if (discover && (request.baseline || (request.tier != profile::Name::fast && request.tier != profile::Name::turbo)))
        return {};
    if (request.baseline) throw std::invalid_argument(tier_refusal("turbo", request.pack, request.tier, true));
    PackCheckpoint checkpoint;
    Digest256 digest{};
    const auto open = [&]() -> Status {
        if (const auto status = PackCheckpoint::open_parts(parts, checkpoint); !status)
            return {status.code, "index " + parts.front().string() + " (" + std::to_string(parts.size()) + " parts): " +
                                     status.detail};
        if (const auto status = checkpoint.digest(digest); !status)
            return {status.code, "checkpoint digest: " + status.detail};
        return {};
    };
    const SourceResolver source = [&checkpoint](std::string_view tensor, PackMatrixSource& out) {
        return resolve_pack_matrix(checkpoint, tensor, out);
    };
    if (!discover) {
        if (const auto status = open(); !status) throw std::invalid_argument(std::string(kPackEnv) + ": " + status.detail);
        return bind_pack(request, digest, source, log);
    }
    const std::string anchor = parts.front().string();
    if (sibling_pack_candidates(anchor).empty()) return {};
    const auto found = discover_sibling_pack(anchor, request.tier, log, [&](Digest256& out) {
        const auto status = open();
        out = digest;
        return status;
    }, request.family);
    if (!found.found()) return {};
    Request bound = request;
    bound.pack = found.pack;
    try {
        return bind_pack(bound, digest, source, log);
    } catch (const std::invalid_argument& error) {
        profile::record_decline({std::string(kPackEnv), found.summary.tag, "incumbent", profile::DeclineOrigin::load, {},
            "sibling pack " + found.pack + " does not bind: " + error.what()}, log);
        return {};
    }
}

// The switch (read once per process, recorded for --print-effective-config). Empty: unset.
[[nodiscard]] inline const std::string& pack_from_environment() {
    static const std::string path = [] {
        const char* value = envcfg::text("STRIX_ROT_LUT_PACK");
        return std::string(value != nullptr ? value : "");
    }();
    return path;
}
// The same switch for a family that binds a sibling pack by default: unset reads as "auto" (kAutoPack).
[[nodiscard]] inline const std::string& pack_request_from_environment() {
    static const std::string request = pack_from_environment().empty() ? std::string(kAutoPack) : pack_from_environment();
    return request;
}

}  // namespace strix::weight::rot_lut::family
