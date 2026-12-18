#pragma once
// Hybrid sidecar overlay: a checked rot-lut pack (strix/weight/rot_lut_pack.hpp) that replaces the resident form of
// the non-routed matrices of a large MoE model (in place of them: see Residency below). The routed expert banks
// stay on the storage the family loads them in (its trellis / FP8 / Q4_K image) unless the operator selects the
// routed replacement below, which only a family with a routed launch site can serve.
//
//   role (pack label)   matrices                                         in the overlay
//   head                the vocabulary projection                        yes
//   dense               attention projections, dense FFN layers          yes
//   shared-expert       the always-on expert of a MoE layer              yes
//   drafter             a matrix read by draft passes only               yes (the target verifies every draft)
//   routed-expert       routed expert banks                              only as pair entries (rot-lut325, rot-lut275),
//                                                                        only when that width is selected
//                                                                        (kRoutedEnv) and the family has a routed site;
//                                                                        any other routed entry refuses the pack as a whole
//
// Routed replacement (kRoutedEnv=rot-lut325). A routed expert matrix coded as a rot-lut325 entry
// (strix/weight/rot_lut_pack.hpp, 3.25 bit per weight, label routed-expert or expert) replaces the family's routed
// bank: the family skips the incumbent bank at plan time (keeps_incumbent is false for a bound routed site, so the
// incumbent bytes are never allocated) and assembles its resident bank from the entries (a tensor-parallel rank from
// its window of each). The evaluation is the family's routed launch on the shared integer walk
// (core::rot_lut325::kIntegerIdentity), for every pass. Off (the default), routed entries of an admitted pack stay
// unbound and the routed banks are untouched. A family without a routed site refuses a pack that codes a routed
// bank, as before. kRoutedEnv=rot-lut275 is the same statement for rot-lut275 entries (2.75 bit per weight,
// core::rot_lut275::kIntegerIdentity) of a family whose routed launch reads that width (Family::routed275_site);
// kRoutedEnv=rot-lut275+325 (or rot-lut325+275 / auto) binds both widths so a mixed pack replaces each layer at the
// width the pack codes for it. Selecting a single width leaves entries of the other width unbound.
//
// One contract for every family and backend. A family supplies its tensor naming map (Family::classify) and the
// matrices its build has a launch site for; everything else is here: the switches, the tier rule, the pack admission
// (checked container, checkpoint binding, pinned content identity, exact role, K % 256 == 0, declared shape), the
// evaluation each pass runs and the decline records. The device half is strix/hip_hybrid_rot_lut_overlay.hpp.
//
// Switches (all opt-in; unset means the incumbent path, byte for byte, and nothing here is read past one lookup):
//   STRIX_HYBRID_ROT_LUT_PACK          path of the pack. Unset, empty or 0: off.
//   STRIX_HYBRID_ROT_LUT_CHECKPOINT    64 hex digits: SHA-256 of the source checkpoint the pack was coded from, as its
//                                      build receipt states it. Required: a pack that is not bound to it is refused.
//                                      (A family that loads a requantised image of that checkpoint cannot derive the
//                                      digest from its own files, so the operator states it; the family's launch site
//                                      checks every bound matrix's shape against the loaded model.)
//   STRIX_HYBRID_ROT_LUT_PACK_ID       64 hex digits: pinned content identity of the pack (optional).
//   STRIX_HYBRID_ROT_LUT_ROLES         comma list of head, dense, shared-expert, drafter (default: all four).
//   STRIX_HYBRID_ROT_LUT_ROUTED        off (default) | rot-lut325 | rot-lut275 | rot-lut275+325 | rot-lut325+275 | auto:
//                                      bind the pack's routed-expert entries of the selected pair width(s) in place of
//                                      the family's routed banks (TURBO first gate; refused under EXACT).
//   STRIX_HYBRID_ROT_LUT_WIDE          off (default) | f16: draft and prefill passes of 17 rows or more through the
//                                      FP16 evaluation (its own numerical identity; decode and verify stay integer).
//   STRIX_HYBRID_ROT_LUT_EXACT_OPT_IN  0 (default) | 1: admit the overlay under the EXACT / quality profile as an
//                                      explicit candidate arm. The run then has the pack's identity, not EXACT.
//   STRIX_HYBRID_ROT_LUT_TIER          exact | fast | turbo | baseline: the tier of the run, exported by the family's
//                                      defaults resolver. Unset is exact.
//
// Residency (replace, never add). A bound matrix whose label serves every pass of its site (head, dense,
// shared-expert: route() never answers incumbent for them) supersedes the incumbent matrix it covers, so the family
// does not keep both: it skips the incumbent at plan time, or releases it once the overlay matrix is resident and its
// window verified (supersedes, keeps_incumbent). A drafter-labelled matrix serves draft passes only and its incumbent
// stays. A tensor-parallel family uploads only its rank's rows of a row-split matrix (RowWindow, even_rows; the HIP
// HybridDevice takes the head's window at load). Residency is the receipt of both: replaced_base_bytes,
// overlay_bytes, net_saved_bytes, and the double-resident bytes a superseded incumbent left resident (a defect).
//
// Tier rule. A pack of 6-bit entries only (first gate "fast") needs FAST or TURBO; a pack with a 4-bit entry needs
// TURBO; EXACT and quality need the explicit opt-in; a baseline run refuses the overlay. A refused request is a
// decline (strix-decline/v1), never a downgrade to another pack or width.
//
// A malformed switch throws std::invalid_argument naming the variable. Everything a run can legitimately lack (the
// tier, the pack file, its binding, a role, a launch site, device memory) declines to the incumbent with one record.
// Home: shared (backend-neutral loading).
#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/weight/rot_lut_pack.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix::weight::hybrid_rot_lut {

inline constexpr const char* kPackEnv = "STRIX_HYBRID_ROT_LUT_PACK";
inline constexpr const char* kCheckpointEnv = "STRIX_HYBRID_ROT_LUT_CHECKPOINT";
inline constexpr const char* kVerifyEnv = "STRIX_HYBRID_ROT_LUT_VERIFY";
inline constexpr const char* kPackIdEnv = "STRIX_HYBRID_ROT_LUT_PACK_ID";
inline constexpr const char* kRolesEnv = "STRIX_HYBRID_ROT_LUT_ROLES";
inline constexpr const char* kRoutedEnv = "STRIX_HYBRID_ROT_LUT_ROUTED";
inline constexpr const char* kWideEnv = "STRIX_HYBRID_ROT_LUT_WIDE";
inline constexpr const char* kExactOptInEnv = "STRIX_HYBRID_ROT_LUT_EXACT_OPT_IN";
inline constexpr const char* kTierEnv = "STRIX_HYBRID_ROT_LUT_TIER";
inline constexpr std::string_view kLever = "hybrid_rot_lut";

// ---- roles -------------------------------------------------------------------------------------------------------------
enum class Role : std::uint8_t { head, dense, shared_expert, drafter, routed_expert, unknown };
using RoleMask = std::uint8_t;
[[nodiscard]] constexpr RoleMask mask(Role role) noexcept {
    return role <= Role::drafter ? static_cast<RoleMask>(1U << static_cast<unsigned>(role)) : RoleMask{0};
}
inline constexpr RoleMask kOverlayRoles = mask(Role::head) | mask(Role::dense) | mask(Role::shared_expert) | mask(Role::drafter);

[[nodiscard]] constexpr std::string_view role_name(Role role) noexcept {
    switch (role) {
        case Role::head: return "head";
        case Role::dense: return "dense";
        case Role::shared_expert: return "shared-expert";
        case Role::drafter: return "drafter";
        case Role::routed_expert: return "routed-expert";
        case Role::unknown: break;
    }
    return "unknown";
}
// The role a pack entry's label names. "expert" is the label the pack tools give routed banks.
[[nodiscard]] constexpr Role parse_role(std::string_view label) noexcept {
    if (label == "head") return Role::head;
    if (label == "dense") return Role::dense;
    if (label == "shared-expert") return Role::shared_expert;
    if (label == "drafter") return Role::drafter;
    if (label == "routed-expert" || label == "expert") return Role::routed_expert;
    return Role::unknown;
}
[[nodiscard]] inline std::string roles_text(RoleMask roles);

// ---- passes and evaluations ----------------------------------------------------------------------------------------------
enum class Pass : std::uint8_t { decode, verify, draft, prefill };
enum class Evaluation : std::uint8_t { incumbent, integer, f16 };
enum class WideRoute : std::uint8_t { off, f16 };

inline constexpr unsigned kIntegerRows = 64U;   // rows of one integer launch of the overlay (at most hip_rot_lut::kMaxRowsInteger)
inline constexpr unsigned kWideFromRows = 17U;  // first row count the FP16 evaluation takes when the wide route is on

// What a pass of `rows` input rows runs on a bound matrix of `role`.
//   A drafter matrix serves draft passes only: every other pass keeps the incumbent matrix.
//   decode / verify: integer at every row count (one identity, so a verify window reproduces the decode bits); the
//     device half cuts a pass wider than kIntegerRows into integer launches.
//   draft / prefill: the same, unless the wide route is on and the pass has kWideFromRows rows or more.
[[nodiscard]] constexpr Evaluation route(Role role, Pass pass, unsigned rows, WideRoute wide) noexcept {
    if (rows == 0U || (mask(role) & kOverlayRoles) == 0U) return Evaluation::incumbent;
    if (role == Role::drafter && pass != Pass::draft) return Evaluation::incumbent;
    const bool wide_pass = pass == Pass::draft || pass == Pass::prefill;
    return wide == WideRoute::f16 && wide_pass && rows >= kWideFromRows ? Evaluation::f16 : Evaluation::integer;
}

// ---- request -------------------------------------------------------------------------------------------------------------
enum class Tier : std::uint8_t { exact, fast, turbo, baseline };
[[nodiscard]] constexpr std::string_view tier_word(Tier tier) noexcept {
    switch (tier) {
        case Tier::fast: return "fast";
        case Tier::turbo: return "turbo";
        case Tier::baseline: return "baseline";
        case Tier::exact: break;
    }
    return "exact";
}
// `quality` is a base tier plus depth and admits what EXACT admits.
[[nodiscard]] constexpr Tier tier_of(profile::Name name, bool baseline) noexcept {
    if (baseline) return Tier::baseline;
    return name == profile::Name::fast ? Tier::fast : name == profile::Name::turbo ? Tier::turbo : Tier::exact;
}

struct Request {
    std::string pack;                 // empty: off
    std::optional<Digest256> checkpoint, pin;
    bool trust_local_trailer = false;  // Environment route assumes a previously verified immutable pack.
    bool trust_pinned_trailer = false;  // Local immutable assets only. Does not verify payload bytes.
    RoleMask roles = kOverlayRoles;
    WideRoute wide = WideRoute::off;
    bool routed = false;              // kRoutedEnv=rot-lut325|...|auto: bind rot-lut325 routed-expert entries
    bool routed275 = false;           // kRoutedEnv=rot-lut275|...|auto: bind rot-lut275 routed-expert entries
    bool routed225 = false;           // kRoutedEnv=rot-lut225|...|auto: bind rot-lut225 routed-expert entries
    bool exact_opt_in = false;
    Tier tier = Tier::exact;
    [[nodiscard]] bool on() const noexcept { return !pack.empty(); }
    [[nodiscard]] bool routed_any() const noexcept { return routed || routed275 || routed225; }
};

[[nodiscard]] constexpr std::string_view routed_word(bool routed325, bool routed275, bool routed225 = false) noexcept {
    const unsigned m = (routed225 ? 1U : 0U) | (routed275 ? 2U : 0U) | (routed325 ? 4U : 0U);
    switch (m) {
        case 1U: return "rot-lut225";
        case 2U: return "rot-lut275";
        case 3U: return "rot-lut225+275";
        case 4U: return "rot-lut325";
        case 5U: return "rot-lut225+325";
        case 6U: return "rot-lut275+325";
        case 7U: return "rot-lut225+275+325";
        default: return "off";
    }
}
[[nodiscard]] constexpr std::string_view routed_word(const Request& r) noexcept {
    return routed_word(r.routed, r.routed275, r.routed225);
}

using Lookup = std::function<const char*(const char*)>;

// Pure parse of the switches (nullptr or empty: unset). Throws std::invalid_argument naming the variable for a value
// it does not understand, and for a parameter set without the pack. The tier is read from kTierEnv.
[[nodiscard]] inline Request request_from(const Lookup& env);
// The process's request, read once and recorded for --print-effective-config.
[[nodiscard]] inline const Request& process_request();

// ---- family --------------------------------------------------------------------------------------------------------------
// What a family's checkpoint has under a tensor name. rows / columns are zero when the family does not declare the
// shape here (its launch-site binding checks it).
struct Site {
    Role role = Role::unknown;
    std::uint32_t rows = 0, columns = 0;
};
struct Family {
    std::string_view name;            // "deepseek41" | "glm" | "minimax" | ...
    std::string_view routed_storage;  // the resident storage of the routed banks, for receipts
    Site (*classify)(std::string_view tensor) = nullptr;
    RoleMask head_serves = 0;         // pack labels the family's head site launches (head; drafter with a draft head pass)
    RoleMask bound = 0;               // roles of the other matrices this build has a launch site for
    bool routed_site = false;         // the build has a routed launch on rot-lut325 banks (the routed replacement)
    bool routed275_site = false;      // the same on rot-lut275 banks
    bool routed225_site = false;      // the same on rot-lut225 banks
    // Whether a matrix the family classifies as `family_role`, labelled `label` in the pack, has a launch site.
    [[nodiscard]] constexpr bool launches(Role family_role, Role label) const noexcept {
        return family_role == Role::head ? (head_serves & mask(label)) != 0U : (bound & mask(family_role) & mask(label)) != 0U;
    }
};

// Roles by the naming of the two checkpoint layouts the large families ship in (shapes are left to the launch site).
// Routers and norms are not overlay matrices (Role::unknown): a pack that codes one is refused.
//   module names: "...lm_head[.x]" head | ".experts.N." routed | ".shared_experts." shared | ".self_attn." / ".mlp." dense
//   GGUF names:   "output.weight" head | "*_exps.weight" routed | "*_shexp.weight" shared | "blk.N.attn_*" / ".ffn_*" dense
[[nodiscard]] inline Site classify_module_names(std::string_view tensor) noexcept;
[[nodiscard]] inline Site classify_gguf_names(std::string_view tensor) noexcept;

// ---- resolver side (no file access) --------------------------------------------------------------------------------------
// Empty when the tier admits a request before its pack is known, else the reason.
[[nodiscard]] inline std::string tier_refusal(const Request& request);
// The same once the pack's first gate ("fast" | "turbo") is known.
[[nodiscard]] inline std::string tier_refusal(const Request& request, std::string_view first_gate);

struct Resolution {
    Request request;                         // off when declined
    std::optional<profile::Decline> decline;
    std::string tier_export;                 // value the resolver exports as kTierEnv (empty: nothing to export)
};
// A family resolver's one call: parses the switches through `env`, takes the tier the resolver resolved, and refuses
// a preset kTierEnv that names another tier (std::invalid_argument). A tier refusal is the record Overlay::open
// writes for the same request, so a run that meets both declines once.
[[nodiscard]] inline Resolution resolve(const Family& family, const Lookup& env, profile::Name tier, bool baseline);
// One line for --print-effective-config (with include_path=false, omits mount paths so path-independent pair hashes
// depend only on verified pack identity rather than filesystem layout).
[[nodiscard]] inline std::string describe(const Family& family, const Resolution& resolution, bool include_path = true);

// ---- load side -------------------------------------------------------------------------------------------------------------
struct AdmittedSite {
    std::string tensor;
    Role role = Role::unknown;         // the pack label: what the matrix serves (a head may be labelled drafter)
    Role family_role = Role::unknown;  // what the family's checkpoint has under the name
    unsigned bits = 0;
    std::uint32_t rows = 0, columns = 0;
    bool bound = false;  // the family has a launch site for the role and the request selects it
};
// Width words of routed pair sites (AdmittedSite::bits), as in the pack tools.
inline constexpr unsigned kRoutedBits = rot_lut::kPairBits;
inline constexpr unsigned kRouted275Bits = rot_lut::kPair275Bits;  // the same for a rot-lut275 site
inline constexpr unsigned kRouted225Bits = rot_lut::kPair225Bits;  // the same for a rot-lut225 site

// An open, admitted overlay (or none). Every refusal is one strix-decline/v1 record written to `log` and to the
// process log; the object is then off and the family keeps its incumbent matrices.
class Overlay {
public:
    Overlay() = default;
    // Opens and admits the pack of `request` for `family`. Never throws for a decline. `log` receives the records.
    [[nodiscard]] static Overlay open(const Family& family, const Request& request, std::string_view regime,
                                      std::ostream& log);
    // Host-only admission probe (footprint / capacity planning): identical admission rules to open(), without writing
    // to stderr or mutating profile::process_declines().
    [[nodiscard]] static Overlay probe(const Family& family, const Request& request);

    // Tiered readers must retain the verified file handle and its exact entry extents.
    [[nodiscard]] const LowbitPack& admitted_pack() const {
        if (!pack_) throw std::logic_error("no admitted pack");
        return *pack_;
    }
    [[nodiscard]] bool on() const noexcept { return pack_ != nullptr; }
    [[nodiscard]] const rot_lut::PackSummary& summary() const noexcept { return summary_; }
    // Full 64-hex SHA-256 content identity of the verified pack (empty when off).
    [[nodiscard]] std::string content_hex() const;
    [[nodiscard]] const std::vector<AdmittedSite>& sites() const noexcept { return sites_; }
    // Narrow host admission before planning and upload. A family may need a
    // complete group of compatible projections. Never widen pack admission.
    template <class Predicate>
    void retain_bound(Predicate keep) {
        for (auto& site : sites_)
            if (site.bound && !keep(std::as_const(site))) site.bound = false;
    }
    [[nodiscard]] const AdmittedSite* find(std::string_view tensor) const noexcept;
    // The vocabulary head of the pack (at most one is admitted), or nullptr.
    [[nodiscard]] const AdmittedSite* head() const noexcept;
    [[nodiscard]] const Request& request() const noexcept { return request_; }
    [[nodiscard]] std::string_view family() const noexcept { return family_; }
    // The whole pack's content identity (what the pack tag shortens to 16 hex digits); all zero when the overlay is off.
    [[nodiscard]] Digest256 content_identity() const { return pack_ ? pack_->identity() : Digest256{}; }
    [[nodiscard]] const std::string& regime() const noexcept { return regime_; }
    // Maps a bound site (the checked container verifies its payload digest on this first access).
    [[nodiscard]] Status bind(const AdmittedSite& site, rot_lut::PackMatrix& out) const;
    // The same for a routed site: the tiles of one expert matrix, by the site's pair width (rot-lut325, rot-lut275, rot-lut225).
    [[nodiscard]] Status bind_tiles(const AdmittedSite& site, rot_lut::PackTiles& out) const;
    [[nodiscard]] Status bind_tiles(const AdmittedSite& site, rot_lut::PackTiles275& out) const;
    [[nodiscard]] Status bind_tiles(const AdmittedSite& site, rot_lut::PackTiles225& out) const;
    // Admitted routed-expert sites, and how many of them are bound.
    [[nodiscard]] std::size_t routed_sites() const noexcept { return routed_sites_; }
    [[nodiscard]] std::size_t routed_bound() const noexcept { return routed_bound_; }
    // "hybrid_rot_lut family=glm tag=rot-lut6-g32-v1@... routed=exl3 sites=head:lm_head(6b,bound) ..."
    [[nodiscard]] std::string describe() const;

private:
    static Overlay open_impl(const Family& family, const Request& request, std::string_view regime, std::ostream* log);
    std::shared_ptr<const LowbitPack> pack_;
    rot_lut::PackSummary summary_;
    std::vector<AdmittedSite> sites_;
    std::size_t routed_sites_ = 0, routed_bound_ = 0;
    Request request_;
    std::string family_, routed_storage_, regime_;
};

// ---- residency -------------------------------------------------------------------------------------------------------------
// Whether a bound matrix labelled `label` serves every pass of its site, so that the incumbent it covers is never read.
// A routed-expert site is bound only by the routed replacement, whose launch serves every pass of the bank.
[[nodiscard]] constexpr bool supersedes(Role label) noexcept {
    return label == Role::routed_expert || ((mask(label) & kOverlayRoles) != 0U && label != Role::drafter);
}
// The admitted site of `tensor` among `sites`, or nullptr.
[[nodiscard]] inline const AdmittedSite* find_site(std::span<const AdmittedSite> sites, std::string_view tensor) noexcept {
    for (const auto& site : sites)
        if (site.tensor == tensor) return &site;
    return nullptr;
}
// Whether the family keeps (loads, or does not release) its incumbent matrix for `tensor`: false only for a bound site
// whose label supersedes it. Every tensor of an off overlay, and every tensor the pack does not bind, keeps it.
[[nodiscard]] inline bool keeps_incumbent(std::span<const AdmittedSite> sites, std::string_view tensor) noexcept {
    const AdmittedSite* site = find_site(sites, tensor);
    return site == nullptr || !site->bound || !supersedes(site->role);
}

// Rows [first, first + count) of a row-split matrix that one rank keeps resident. Empty (count 0): the whole matrix.
struct RowWindow {
    std::uint32_t first = 0, count = 0;
    [[nodiscard]] constexpr bool whole() const noexcept { return count == 0U; }
};
// Whether a non-empty window lies inside a matrix of `rows` rows.
[[nodiscard]] constexpr bool inside(RowWindow window, std::uint64_t rows) noexcept {
    return window.count != 0U && window.first <= rows && window.count <= rows - window.first;
}
// The even split of `rows` rows over `parts` ranks (rank r owns [r * rows / parts, +rows / parts)), the vocabulary
// slices of a tensor-parallel head. Empty when the split is not even or the rank is not one of the parts.
[[nodiscard]] constexpr RowWindow even_rows(std::uint32_t rows, unsigned rank, unsigned parts) noexcept {
    if (parts == 0U || rank >= parts || rows % parts != 0U || rows == 0U) return {};
    const std::uint32_t count = rows / parts;
    return {rank * count, count};
}
// Optional per-tensor row windows (e.g. rank slices of row-split shared experts alongside a head window).
using RowWindowMap = std::unordered_map<std::string, RowWindow>;
[[nodiscard]] inline RowWindow site_window(const AdmittedSite& site, RowWindow head_rows,
                                           const RowWindowMap* site_rows) noexcept {
    if (site_rows != nullptr) {
        if (const auto it = site_rows->find(site.tensor); it != site_rows->end() && !it->second.whole()) return it->second;
    }
    if (site.family_role == Role::head && !head_rows.whole()) return head_rows;
    return {};
}

// Device-memory receipt of an overlay load against the family's incumbent matrices. All byte counts are device
// bytes. net_saved_bytes compares with the same run without the overlay (negative: the overlay costs memory);
// saved_vs_additive_bytes compares with an overlay kept next to every incumbent with every rank holding whole matrices.
struct Residency {
    std::uint64_t replaced_base_bytes = 0;     // superseded incumbent bytes released or never loaded
    std::uint64_t kept_base_bytes = 0;         // incumbent bytes a bound site still needs (a drafter label)
    std::uint64_t double_resident_bytes = 0;   // superseded incumbent bytes still resident: the defect this receipt catches
    std::uint64_t overlay_bytes = 0;           // device bytes the overlay holds
    std::uint64_t trimmed_overlay_bytes = 0;   // rows of other ranks the overlay did not upload

    // One bound site: its label, its incumbent's device bytes, the overlay bytes resident for it, the bytes it would
    // hold with every row, and whether the family released (or never loaded) the incumbent.
    void add(Role label, std::uint64_t base_bytes, std::uint64_t resident, std::uint64_t whole, bool base_released) noexcept {
        overlay_bytes += resident;
        trimmed_overlay_bytes += whole > resident ? whole - resident : 0U;
        if (!supersedes(label)) kept_base_bytes += base_bytes;
        else if (base_released) replaced_base_bytes += base_bytes;
        else double_resident_bytes += base_bytes;
    }
    [[nodiscard]] std::int64_t net_saved_bytes() const noexcept {
        return static_cast<std::int64_t>(replaced_base_bytes) - static_cast<std::int64_t>(overlay_bytes);
    }
    [[nodiscard]] std::uint64_t saved_vs_additive_bytes() const noexcept { return replaced_base_bytes + trimmed_overlay_bytes; }
    [[nodiscard]] bool double_resident() const noexcept { return double_resident_bytes != 0U; }
    // "replaced_base_bytes=... overlay_bytes=... net_saved_bytes=... kept_base_bytes=... trimmed_overlay_bytes=...
    //  saved_vs_additive_bytes=... double_resident_bytes=..."
    [[nodiscard]] std::string describe() const {
        return "replaced_base_bytes=" + std::to_string(replaced_base_bytes) + " overlay_bytes=" + std::to_string(overlay_bytes) +
               " net_saved_bytes=" + std::to_string(net_saved_bytes()) + " kept_base_bytes=" + std::to_string(kept_base_bytes) +
               " trimmed_overlay_bytes=" + std::to_string(trimmed_overlay_bytes) + " saved_vs_additive_bytes=" +
               std::to_string(saved_vs_additive_bytes()) + " double_resident_bytes=" + std::to_string(double_resident_bytes);
    }
};

// The decline record of this lever (requested = the pack path or what was asked, effective = "incumbent").
[[nodiscard]] inline profile::Decline decline_of(std::string_view requested, profile::DeclineOrigin origin,
                                                 std::string_view regime, std::string reason);

// ---- definitions (host-only, no file access) ---------------------------------------------------------------------------
namespace detail {

inline bool is_set(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }

[[noreturn]] inline void reject(const char* name, std::string_view value, const std::string& why) {
    throw std::invalid_argument(std::string(name) + "=" + std::string(value) + ": " + why);
}

inline Digest256 parse_digest(const char* name, std::string_view hex) {
    Digest256 out{};
    if (hex.size() != 2U * out.bytes.size()) reject(name, hex, "expected 64 hex digits");
    const auto nibble = [&](char c) -> unsigned {
        if (c >= '0' && c <= '9') return static_cast<unsigned>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<unsigned>(c - 'a') + 10U;
        if (c >= 'A' && c <= 'F') return static_cast<unsigned>(c - 'A') + 10U;
        reject(name, hex, "expected 64 hex digits");
    };
    for (std::size_t i = 0; i < out.bytes.size(); ++i)
        out.bytes[i] = static_cast<std::uint8_t>(nibble(hex[2U * i]) << 4U | nibble(hex[2U * i + 1U]));
    return out;
}

inline RoleMask parse_roles(std::string_view text) {
    RoleMask roles = 0;
    while (true) {
        const auto comma = text.find(',');
        const auto word = text.substr(0, comma);
        const Role role = parse_role(word);
        if ((mask(role) & kOverlayRoles) == 0U)
            reject(kRolesEnv, word.empty() ? std::string_view("(empty)") : word,
                   role == Role::routed_expert ? "routed experts keep their resident storage and are never in the overlay"
                                               : "expected a comma list of head, dense, shared-expert, drafter");
        roles = static_cast<RoleMask>(roles | mask(role));
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1U);
    }
    return roles;
}

inline Tier parse_tier(std::string_view word) {
    for (const Tier tier : {Tier::exact, Tier::fast, Tier::turbo, Tier::baseline})
        if (word == tier_word(tier)) return tier;
    reject(kTierEnv, word, "expected exact, fast, turbo or baseline");
}


}  // namespace detail

inline std::string roles_text(RoleMask roles) {
    std::string out;
    for (const Role role : {Role::head, Role::dense, Role::shared_expert, Role::drafter})
        if ((roles & mask(role)) != 0U) out += (out.empty() ? "" : ",") + std::string(role_name(role));
    return out.empty() ? std::string("none") : out;
}

inline Site classify_module_names(std::string_view tensor) noexcept {
    const auto has = [&](std::string_view part) { return tensor.find(part) != std::string_view::npos; };
    if (has(".experts.")) return {Role::routed_expert, 0U, 0U};
    if (has("norm") || has("router") || has(".gate.") || has("embed")) return {};
    if (tensor == "lm_head" || tensor.ends_with(".lm_head") || has("lm_head.")) return {Role::head, 0U, 0U};
    if (has(".shared_experts.")) return {Role::shared_expert, 0U, 0U};
    if (has(".self_attn.") || has(".mlp.")) return {Role::dense, 0U, 0U};
    return {};
}

inline Site classify_gguf_names(std::string_view tensor) noexcept {
    const auto has = [&](std::string_view part) { return tensor.find(part) != std::string_view::npos; };
    if (tensor.ends_with("_exps.weight")) return {Role::routed_expert, 0U, 0U};
    if (tensor == "output.weight") return {Role::head, 0U, 0U};
    if (has("norm") || has("ffn_gate_inp") || has("sinks") || has("embd") || has(".indexer.") || has("attn_compressor_") ||
        !tensor.ends_with(".weight"))
        return {};
    if (tensor.ends_with("_shexp.weight")) return {Role::shared_expert, 0U, 0U};
    if (tensor.starts_with("blk.") && (has(".attn_") || has(".attn.") || has(".ffn_") || has(".engram_kv."))) return {Role::dense, 0U, 0U};
    return {};
}

inline Request request_from(const Lookup& env) {
    Request request;
    const char* pack = env(kPackEnv);
    const bool on = detail::is_set(pack) && std::string_view(pack) != "0";
    const struct {
        const char* name;
        const char* value;
    } parameters[] = {{kCheckpointEnv, env(kCheckpointEnv)}, {kPackIdEnv, env(kPackIdEnv)}, {kRolesEnv, env(kRolesEnv)},
                      {kWideEnv, env(kWideEnv)}, {kExactOptInEnv, env(kExactOptInEnv)}, {kRoutedEnv, env(kRoutedEnv)},
                      {kVerifyEnv, env(kVerifyEnv)}};
    if (const char* tier = env(kTierEnv); detail::is_set(tier)) request.tier = detail::parse_tier(tier);
    if (!on) {
        // A parameter without the pack would be read by nothing: refuse it by name instead of ignoring it.
        for (const auto& p : parameters)
            if (detail::is_set(p.value)) detail::reject(p.name, p.value, std::string("requires ") + kPackEnv);
        return request;
    }
    request.pack = pack;
    const auto verify = parameters[6].value;
    if (detail::is_set(verify) && std::string_view(verify) != "0" && std::string_view(verify) != "1")
        detail::reject(kVerifyEnv, verify, "expected 0 or 1");
    request.trust_local_trailer = !detail::is_set(verify) || std::string_view(verify) == "0";
    if (detail::is_set(parameters[0].value)) request.checkpoint = detail::parse_digest(kCheckpointEnv, parameters[0].value);
    if (detail::is_set(parameters[1].value)) request.pin = detail::parse_digest(kPackIdEnv, parameters[1].value);
    if (detail::is_set(parameters[2].value)) request.roles = detail::parse_roles(parameters[2].value);
    if (detail::is_set(parameters[3].value)) {
        const std::string_view wide = parameters[3].value;
        if (wide == "f16") request.wide = WideRoute::f16;
        else if (wide != "off") detail::reject(kWideEnv, wide, "expected off or f16");
    }
    if (detail::is_set(parameters[4].value)) {
        const std::string_view opt = parameters[4].value;
        if (opt == "1") request.exact_opt_in = true;
        else if (opt != "0") detail::reject(kExactOptInEnv, opt, "expected 0 or 1");
    }
    if (detail::is_set(parameters[5].value)) {
        const std::string_view routed = parameters[5].value;
        if (routed == "rot-lut325") request.routed = true;
        else if (routed == "rot-lut275") request.routed275 = true;
        else if (routed == "rot-lut225") request.routed225 = true;
        else if (routed == "rot-lut275+325" || routed == "rot-lut325+275") {
            request.routed = true;
            request.routed275 = true;
        } else if (routed == "rot-lut225+275" || routed == "rot-lut275+225") {
            request.routed225 = true;
            request.routed275 = true;
        } else if (routed == "rot-lut225+325" || routed == "rot-lut325+225") {
            request.routed225 = true;
            request.routed = true;
        } else if (routed == "rot-lut225+275+325" || routed == "rot-lut325+275+225" || routed == "auto") {
            request.routed = true;
            request.routed275 = true;
            request.routed225 = true;
        } else if (routed != "off") {
            detail::reject(kRoutedEnv, routed,
                           "expected off, rot-lut325, rot-lut275, rot-lut225, a '+' mix (e.g. rot-lut225+275+325) or auto");
        }
    }
    return request;
}

inline const Request& process_request() {
    static const Request request = [] {
        // The pure resolver validates and decides. Off (the default) records nothing, so a run without the pack keeps
        // its effective-config text; on, the typed reads record the switches.
        Request resolved = request_from([](const char* name) { return envcfg::lookup_unrecorded(name); });
        if (!resolved.on()) return resolved;
        static_cast<void>(envcfg::text("STRIX_HYBRID_ROT_LUT_PACK"));
        static_cast<void>(envcfg::text("STRIX_HYBRID_ROT_LUT_CHECKPOINT"));
        static_cast<void>(envcfg::text("STRIX_HYBRID_ROT_LUT_VERIFY"));
        static_cast<void>(envcfg::text("STRIX_HYBRID_ROT_LUT_PACK_ID"));
        static_cast<void>(envcfg::text("STRIX_HYBRID_ROT_LUT_ROLES"));
        static_cast<void>(envcfg::text("STRIX_HYBRID_ROT_LUT_ROUTED"));
        static_cast<void>(envcfg::text("STRIX_HYBRID_ROT_LUT_WIDE"));
        static_cast<void>(envcfg::text("STRIX_HYBRID_ROT_LUT_EXACT_OPT_IN"));
        static_cast<void>(envcfg::text("STRIX_HYBRID_ROT_LUT_TIER"));
        return resolved;
    }();
    return request;
}

inline std::string tier_refusal(const Request& request) {
    if (!request.on()) return {};
    if (request.tier == Tier::baseline) return "a baseline run keeps the incumbent matrices";
    if (request.tier == Tier::exact && !request.exact_opt_in)
        return std::string("the EXACT profile admits bit-exact levers only (FAST or TURBO, or the explicit ") + kExactOptInEnv +
               "=1 candidate arm)";
    return {};
}

inline std::string tier_refusal(const Request& request, std::string_view first_gate) {
    if (auto early = tier_refusal(request); !early.empty()) return early;
    if (!request.on() || request.tier != Tier::fast || first_gate == "fast") return {};
    return "a pack with a 4-bit or 3.25-bit entry (first gate turbo) requires the TURBO profile";
}

inline profile::Decline decline_of(std::string_view requested, profile::DeclineOrigin origin, std::string_view regime,
                            std::string reason) {
    return {std::string(kLever), std::string(requested), "incumbent", origin, std::string(regime), std::move(reason)};
}

inline Resolution resolve(const Family& family, const Lookup& env, profile::Name tier, bool baseline) {
    Resolution out;
    Request request = request_from(env);
    const Tier resolved = tier_of(tier, baseline);
    if (const char* preset = env(kTierEnv); detail::is_set(preset) && request.tier != resolved)
        detail::reject(kTierEnv, preset, "the " + std::string(family.name) + " resolver resolved tier " +
                                     std::string(tier_word(resolved)) + " (the resolver exports this value; unset it)");
    request.tier = resolved;
    if (!request.on()) return out;
    out.tier_export = std::string(tier_word(resolved));
    if (auto refusal = tier_refusal(request); !refusal.empty()) {
        out.decline = decline_of(request.pack, profile::DeclineOrigin::resolver, {}, std::move(refusal));
        out.request.tier = resolved;
        return out;
    }
    out.request = std::move(request);
    return out;
}

inline std::string describe(const Family& family, const Resolution& resolution, bool include_path) {
    std::string out = "hybrid_rot_lut family=" + std::string(family.name);
    if (resolution.decline) {
        out += include_path ? " requested=" + resolution.decline->requested : std::string(" requested=pack");
        return out + " effective=incumbent reason=\"" + resolution.decline->reason + "\"";
    }
    const Request& r = resolution.request;
    if (!r.on()) return out + " off";
    const bool want325 = r.routed && family.routed_site;
    const bool want275 = r.routed275 && family.routed275_site;
    const bool want225 = r.routed225 && family.routed225_site;
    return out + (include_path ? " pack=" + r.pack : std::string()) + " tier=" + std::string(tier_word(r.tier)) +
           " roles=" + roles_text(r.roles) +
           " bound_roles=" + roles_text(static_cast<RoleMask>(r.roles & (family.head_serves | family.bound))) + " wide=" +
           (r.wide == WideRoute::f16 ? "f16" : "off") + " routed=" +
           ((want325 || want275 || want225)
                ? std::string(routed_word(want325, want275, want225)) + " (requested; in place of " + std::string(family.routed_storage) + ")"
                : std::string(family.routed_storage)) +
           (r.exact_opt_in ? " exact_opt_in=1" : "");
}

// Canonical post-load effective identity of a rank's hybrid rot-lut head, for cross-rank agreement and cache keys.
// Depends only on verified pack content, bound role and active wide arithmetic (never on the filesystem path), so two
// ranks mounting the same bytes at different paths agree, two ranks with different bytes at the same path disagree,
// and a rank that declined locally (OOM, SP4 conflict, shape mismatch) disagrees with a peer that bound the head.
[[nodiscard]] inline std::string effective_head_identity(bool requested, bool bound, std::string_view tag,
                                                         std::string_view content_hex, Role role,
                                                         WideRoute wide, bool wide_f16_resident) {
    if (!bound) return requested ? "declined" : "none";
    std::string out(tag);
    out += ":role=";
    out += role_name(role);
    out += ":wide=";
    out += (wide == WideRoute::f16 && wide_f16_resident) ? "f16" : "off";
    if (!content_hex.empty()) {
        out += ":content=";
        out += content_hex;
    }
    return out;
}

// Exact device bytes HybridDevice::load(overlay, max_rows, ..., head_rows, site_rows) allocates: every bound
// non-routed matrix (using its site window or head_rows when non-empty, else site.rows) plus the A8 input pack
// (codes + scales for min(max_rows, kIntegerRows)) and, when wide == WideRoute::f16 && max_rows >= kWideFromRows,
// the FP16 input pack. Returns 0 when the overlay is off, has no bound non-routed site, max_rows == 0, or any
// requested window lies outside its matrix.
[[nodiscard]] inline std::uint64_t planned_device_bytes(const Overlay& overlay, unsigned max_rows,
                                                        RowWindow head_rows = {},
                                                        const RowWindowMap* site_rows = nullptr) noexcept {
    if (!overlay.on() || max_rows == 0U) return 0U;
    std::uint64_t bytes = 0U;
    std::uint32_t width = 0U;
    std::size_t bound_count = 0U;
    for (const auto& site : overlay.sites()) {
        if (!site.bound || site.role == Role::routed_expert) continue;
        const RowWindow w = site_window(site, head_rows, site_rows);
        if (!w.whole() && !inside(w, site.rows)) return 0U;
        const std::uint64_t rows = !w.whole() ? w.count : site.rows;
        bytes += rot_lut::resident_bytes(site.bits, site.columns, rows);
        if (site.columns > width) width = site.columns;
        ++bound_count;
    }
    if (bound_count == 0U) return 0U;
    const unsigned integer_rows = max_rows < kIntegerRows ? max_rows : kIntegerRows;
    const std::uint64_t code_bytes = std::uint64_t{integer_rows} * (width / 4U) * sizeof(std::uint32_t);
    const std::uint64_t scale_bytes = std::uint64_t{integer_rows} * (width / 256U) * sizeof(float);
    bytes += code_bytes + scale_bytes;
    if (overlay.request().wide == WideRoute::f16 && max_rows >= kWideFromRows)
        bytes += std::uint64_t{max_rows} * width * sizeof(std::uint16_t);
    return bytes;
}

// True when `overlay` binds a vocabulary head matching the loaded model's (vocab, hidden) geometry.
[[nodiscard]] inline bool head_shape_admitted(const Overlay& overlay, std::uint64_t vocab,
                                              std::uint64_t hidden) noexcept {
    if (!overlay.on()) return false;
    const AdmittedSite* h = overlay.head();
    return h != nullptr && h->bound && h->rows == vocab && h->columns == hidden;
}

// 256-bit SHA-256 digest of a canonical effective head identity string.
[[nodiscard]] Digest256 effective_head_digest(std::string_view identity);

// Post-load effective hybrid head agreement across a rank pair. Exchanges the 32-byte SHA-256 digest of
// `local_identity` and refuses the pair whenever the two ranks' effective heads differ (local memory/SP4/shape
// decline on one rank, different pack bytes under the same path, different role, or different active wide route).
template <class Exchange>
inline void agree_head_identity(std::string_view engine, std::uint32_t rank, std::string_view local_identity,
                                Exchange&& exchange) {
    const Digest256 local = effective_head_digest(local_identity);
    Digest256 peer{};
    exchange(std::as_bytes(std::span<const std::uint8_t, 32>(local.bytes)),
             std::as_writable_bytes(std::span<std::uint8_t, 32>(peer.bytes)));
    if (peer.bytes != local.bytes)
        throw std::runtime_error(std::string(engine) + ": the ranks disagree on the hybrid rot-lut head (rank " +
                                 std::to_string(rank) + " runs " + std::string(local_identity) +
                                 "); bind the same STRIX_HYBRID_ROT_LUT_PACK on both ranks, or on neither");
}

}  // namespace strix::weight::hybrid_rot_lut
