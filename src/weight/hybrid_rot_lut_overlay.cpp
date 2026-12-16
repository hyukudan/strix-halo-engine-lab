#include "strix/weight/hybrid_rot_lut_overlay.hpp"

#include "core/sha256.hpp"

#include <utility>

namespace strix::weight::hybrid_rot_lut {
namespace {

std::string hex_of(const Digest256& d, std::size_t bytes) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string s;
    s.reserve(bytes * 2U);
    for (std::size_t i = 0; i < bytes; ++i) {
        s.push_back(digits[d.bytes[i] >> 4U]);
        s.push_back(digits[d.bytes[i] & 15U]);
    }
    return s;
}

std::string hex16(const Digest256& d) { return hex_of(d, 8U); }

}  // namespace

Overlay Overlay::open_impl(const Family& family, const Request& request, std::string_view regime, std::ostream* log) {
    Overlay off;
    if (!request.on()) return off;
    const auto decline = [&](profile::DeclineOrigin origin, std::string reason) {
        if (log != nullptr)
            static_cast<void>(profile::record_decline(decline_of(request.pack, origin, regime, std::move(reason)), *log));
        return Overlay{};
    };
    if (family.classify == nullptr) return decline(profile::DeclineOrigin::backend, "the family declares no tensor roles");
    if (auto refusal = tier_refusal(request); !refusal.empty()) {
        // The record a family resolver writes for the same request (no regime): the two collapse in the process log.
        if (log != nullptr)
            static_cast<void>(profile::record_decline(
                decline_of(request.pack, profile::DeclineOrigin::resolver, {}, std::move(refusal)), *log));
        return off;
    }
    if (!request.checkpoint)
        return decline(profile::DeclineOrigin::load, std::string("no checkpoint digest (") + kCheckpointEnv +
                                                         "): the pack cannot be bound to the loaded checkpoint");
    if (request.trust_pinned_trailer && !request.pin)
        return decline(profile::DeclineOrigin::load, "trusted pack requires a pinned identity");
    Overlay out;
    if (const auto status = rot_lut::open_pack(request.pack, *request.checkpoint, out.pack_, out.summary_,
                                               request.pin ? &*request.pin : nullptr, request.trust_pinned_trailer || request.trust_local_trailer);
        !status) {
        const char* what = status.code == Error::stale_source ? "the pack is not bound to this checkpoint or pinned identity: "
                                                              : "the pack is not an admissible rot-lut pack: ";
        return decline(profile::DeclineOrigin::load, what + status.detail);
    }
    if (auto refusal = tier_refusal(request, out.summary_.first_gate); !refusal.empty())
        return decline(profile::DeclineOrigin::resolver, out.summary_.tag + ": " + std::move(refusal));
    // Exact role admission: every entry is a matrix of this family, labelled with the role the family gives it, and
    // none is a routed bank. One entry outside the rule refuses the pack: nothing is half bound.
    for (const auto& e : out.pack_->entries()) {
        const Site site = family.classify(e.tensor);
        const Role label = parse_role(e.coding.role);
        const bool pair225 = is_rot_lut225_storage(e.storage);
        const bool pair275 = is_rot_lut275_storage(e.storage);
        const bool pair = is_rot_lut325_storage(e.storage) || pair275 || pair225;
        if (site.role == Role::routed_expert || label == Role::routed_expert) {
            // The routed replacement: a routed matrix of a family with a routed site for the entry's pair width,
            // labelled routed.
            const bool launches = pair && (pair225 ? family.routed225_site : pair275 ? family.routed275_site : family.routed_site);
            if (!launches || site.role != label) {
                std::string allowed;
                const auto add_w = [&](const char* w) {
                    if (!allowed.empty()) allowed += " or ";
                    allowed += w;
                };
                if (family.routed_site) add_w("rot-lut325");
                if (family.routed275_site) add_w("rot-lut275");
                if (family.routed225_site) add_w("rot-lut225");
                return decline(profile::DeclineOrigin::load,
                               e.tensor + ": routed experts keep their " + std::string(family.routed_storage) +
                                   " resident storage; the overlay admits " +
                                   (allowed.empty() ? std::string("no entry for one")
                                                    : "a routed bank as routed-expert " + allowed + " entries only"));
            }
            if ((site.rows != 0U && site.rows != e.rows) || (site.columns != 0U && site.columns != e.columns))
                return decline(profile::DeclineOrigin::load,
                               e.tensor + ": pack shape " + std::to_string(e.rows) + " x " + std::to_string(e.columns) +
                                   " is not the checkpoint's " + std::to_string(site.rows) + " x " + std::to_string(site.columns));
            AdmittedSite admitted;
            admitted.tensor = e.tensor;
            admitted.role = admitted.family_role = Role::routed_expert;
            admitted.bits = pair225 ? kRouted225Bits : pair275 ? kRouted275Bits : kRoutedBits;
            admitted.rows = static_cast<std::uint32_t>(e.rows);
            admitted.columns = static_cast<std::uint32_t>(e.columns);
            admitted.bound = pair225 ? request.routed225 : pair275 ? request.routed275 : request.routed;
            ++out.routed_sites_;
            out.routed_bound_ += admitted.bound ? 1U : 0U;
            out.sites_.push_back(std::move(admitted));
            continue;
        }
        if (pair) {
            const std::string p_name = pair225 ? "rot-lut225" : pair275 ? "rot-lut275" : "rot-lut325";
            return decline(profile::DeclineOrigin::load,
                           e.tensor + ": a " + p_name + " entry is a routed-expert matrix; role '" +
                               e.coding.role + "' has no " + p_name + " launch");
        }
        if (site.role == Role::unknown)
            return decline(profile::DeclineOrigin::load, e.tensor + ": not a matrix of " + std::string(family.name));
        // A head matrix may be coded for the drafter only; every other label must be the family's role.
        const bool drafter_of_head = label == Role::drafter && site.role == Role::head;
        if (label != site.role && !drafter_of_head)
            return decline(profile::DeclineOrigin::load, e.tensor + ": pack role '" + e.coding.role + "' is not the family role '" +
                                                             std::string(role_name(site.role)) + "'");
        if (e.columns == 0U || e.columns % 256U != 0U)
            return decline(profile::DeclineOrigin::load, e.tensor + ": K = " + std::to_string(e.columns) + " is not a multiple of 256");
        if ((site.rows != 0U && site.rows != e.rows) || (site.columns != 0U && site.columns != e.columns))
            return decline(profile::DeclineOrigin::load,
                           e.tensor + ": pack shape " + std::to_string(e.rows) + " x " + std::to_string(e.columns) +
                               " is not the checkpoint's " + std::to_string(site.rows) + " x " + std::to_string(site.columns));
        if (site.role == Role::head)
            for (const auto& other : out.sites_)
                if (other.family_role == Role::head)
                    return decline(profile::DeclineOrigin::load, e.tensor + ": the pack codes more than one vocabulary head (" +
                                                                     other.tensor + ")");
        AdmittedSite admitted;
        admitted.tensor = e.tensor;
        admitted.role = label;
        admitted.family_role = site.role;
        admitted.bits = rot_lut_bits(e.storage);
        admitted.rows = static_cast<std::uint32_t>(e.rows);
        admitted.columns = static_cast<std::uint32_t>(e.columns);
        admitted.bound = (request.roles & mask(label)) != 0U && family.launches(site.role, label);
        out.sites_.push_back(std::move(admitted));
    }
    out.request_ = request;
    out.family_ = std::string(family.name);
    out.routed_storage_ = std::string(family.routed_storage);
    out.regime_ = std::string(regime);
    if (log != nullptr) {
        // A selected role without a launch site in this build keeps its incumbent matrices: one record per role.
        for (const Role role : {Role::head, Role::dense, Role::shared_expert, Role::drafter}) {
            if ((request.roles & mask(role)) == 0U) continue;
            bool unbound = false;
            for (const auto& site : out.sites_) unbound = unbound || (site.role == role && !site.bound);
            if (unbound)
                static_cast<void>(profile::record_decline(
                    decline_of(std::string(role_name(role)) + "@" + out.summary_.tag, profile::DeclineOrigin::backend, regime,
                               "role " + std::string(role_name(role)) + " has no " + std::string(family.name) +
                                   " launch site in this build for a matrix of the pack: it stays on the incumbent storage"),
                    *log));
        }
        // A selected width the pack (or the family's build) has no routed entry for: the routed banks stay, one record.
        if (request.routed_any() && out.routed_bound_ == 0U) {
            const std::string width(routed_word(request));
            static_cast<void>(profile::record_decline(
                decline_of(std::string("routed-expert@") + out.summary_.tag, profile::DeclineOrigin::load, regime,
                           std::string(kRoutedEnv) + "=" + width + ": the pack codes no routed-expert " + width +
                               " entry; the routed banks stay on " + out.routed_storage_),
                *log));
        }
    }
    return out;
}

Overlay Overlay::open(const Family& family, const Request& request, std::string_view regime, std::ostream& log) {
    return open_impl(family, request, regime, &log);
}

Overlay Overlay::probe(const Family& family, const Request& request) {
    return open_impl(family, request, {}, nullptr);
}

const AdmittedSite* Overlay::find(std::string_view tensor) const noexcept {
    for (const auto& site : sites_)
        if (site.tensor == tensor) return &site;
    return nullptr;
}

const AdmittedSite* Overlay::head() const noexcept {
    for (const auto& site : sites_)
        if (site.family_role == Role::head) return &site;
    return nullptr;
}

Status Overlay::bind(const AdmittedSite& site, rot_lut::PackMatrix& out) const {
    if (!pack_) return {Error::malformed, "hybrid rot-lut overlay is off"};
    return rot_lut::bind_matrix(*pack_, site.tensor, out);
}

Status Overlay::bind_tiles(const AdmittedSite& site, rot_lut::PackTiles& out) const {
    if (!pack_) return {Error::malformed, "hybrid rot-lut overlay is off"};
    return rot_lut::bind_tiles(*pack_, site.tensor, out);
}
Status Overlay::bind_tiles(const AdmittedSite& site, rot_lut::PackTiles275& out) const {
    if (!pack_) return {Error::malformed, "hybrid rot-lut overlay is off"};
    return rot_lut::bind_tiles(*pack_, site.tensor, out);
}
Status Overlay::bind_tiles(const AdmittedSite& site, rot_lut::PackTiles225& out) const {
    if (!pack_) return {Error::malformed, "hybrid rot-lut overlay is off"};
    return rot_lut::bind_tiles(*pack_, site.tensor, out);
}

std::string Overlay::content_hex() const {
    if (!pack_) return {};
    return hex_of(pack_->identity(), pack_->identity().bytes.size());
}

Digest256 effective_head_digest(std::string_view identity) {
    strix::core::Sha256 h;
    h.update(identity.data(), identity.size());
    return {h.finish()};
}

std::string Overlay::describe() const {
    if (!on()) return "hybrid_rot_lut off";
    std::string out = "hybrid_rot_lut family=" + family_ + " tag=" + summary_.tag + " tier=" +
                      std::string(tier_word(request_.tier)) + " routed=" + routed_storage_ + " content=" +
                      hex16(pack_->identity()) + " sites=";
    // Routed sites are one matrix per expert (tens of thousands): one count for them, the other sites by name.
    bool first = true;
    for (const auto& s : sites_) {
        if (s.role == Role::routed_expert) continue;
        out += (first ? "" : ",") + std::string(role_name(s.role)) + ":" + s.tensor + "(" + std::to_string(s.bits) + "b," +
               (s.bound ? "bound" : "incumbent") + ")";
        first = false;
    }
    if (routed_sites_ != 0U) {
        bool has325 = false, has275 = false, has225 = false;
        for (const auto& s : sites_) {
            if (s.role != Role::routed_expert) continue;
            has325 = has325 || s.bits == kRoutedBits;
            has275 = has275 || s.bits == kRouted275Bits;
            has225 = has225 || s.bits == kRouted225Bits;
        }
        const std::string form(routed_word(has325, has275, has225));
        out += (first ? "" : ",") + std::string("routed-expert:") + std::to_string(routed_sites_) + " matrices(" + form + "," +
               std::to_string(routed_bound_) + " bound)";
    }
    return out;
}

}  // namespace strix::weight::hybrid_rot_lut
