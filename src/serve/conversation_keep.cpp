#include "strix/serve/conversation_keep.hpp"

#include <algorithm>
#include <utility>

namespace strix::serve {

ConversationKeep::ConversationKeep(std::uint64_t budget, PrefixBlockHash hash)
    : budget_(budget), hash_(hash != nullptr ? hash : &prefix_block_hash) {}

std::uint64_t ConversationKeep::key_hash(const KeepIdentity& identity, std::span<const std::uint32_t> ids) const {
    const std::uint32_t word[2] = {static_cast<std::uint32_t>(identity.variant),
                                   static_cast<std::uint32_t>(identity.variant >> 32)};
    return hash_(hash_(identity.model, std::span<const std::uint32_t>(word, 2)), ids);
}

const KeepEntry* ConversationKeep::find(const KeepIdentity& identity, std::span<const std::uint32_t> prompt) const {
    const KeepEntry* best = nullptr;
    for (const auto& e : entries_) {
        if (!(e.identity == identity) || e.ids.size() >= prompt.size() || e.frontier >= prompt.size()) continue;
        if (best && e.ids.size() <= best->ids.size()) continue;
        const auto head = prompt.first(e.ids.size());
        if (key_hash(identity, head) == e.hash && std::equal(e.ids.begin(), e.ids.end(), head.begin())) best = &e;
    }
    return best;
}

const KeepEntry* ConversationKeep::find_prompt(const KeepIdentity& identity,
                                               std::span<const std::uint32_t> prompt) const {
    if (prompt.empty()) return nullptr;
    const auto* entry = find_equal(identity, prompt, key_hash(identity, prompt));
    return entry && entry->kind == KeepKind::prompt_end && entry->frontier == prompt.size() ? entry : nullptr;
}

const KeepEntry* ConversationKeep::lookup(const KeepIdentity& identity, std::span<const std::uint32_t> prompt) {
    const auto* e = find(identity, prompt);
    if (!e) { ++counters_.misses; return nullptr; }
    const auto k = static_cast<std::size_t>(e->kind);
    ++counters_.hits;
    ++counters_.hits_by_kind[k];
    counters_.hit_tokens[k] += e->frontier;
    return e;
}

const KeepEntry* ConversationKeep::get(std::uint64_t id) const {
    for (const auto& e : entries_) if (e.id == id) return &e;
    return nullptr;
}

std::optional<std::uint64_t> ConversationKeep::staging_ceiling(std::uint64_t payload_bound, std::size_t tokens) const {
    const auto charge = checked_charge(payload_bound, tokens);
    const auto pending = pending_bytes();
    if (payload_bound == 0 || !charge || pending > budget_ || *charge > budget_ - pending) return std::nullopt;
    return budget_ - pending - *charge;
}

bool ConversationKeep::can_stage(std::uint64_t payload_bound, std::size_t tokens) const {
    const auto ceiling = staging_ceiling(payload_bound, tokens);
    return ceiling && bytes_ <= *ceiling;
}

bool ConversationKeep::prepare(KeepCandidate c) {
    pending_.clear();
    const auto bytes = checked_charge(c.payload_bytes, c.ids.size());
    if (c.payload_bytes == 0 || c.id == 0 || get(c.id) || !bytes || *bytes > budget_ ||
        static_cast<std::size_t>(c.kind) >= kKeepKinds) {
        ++counters_.refused;
        return false;
    }
    KeepEntry e;
    e.id = c.id;
    e.identity = c.identity;
    e.kind = c.kind;
    e.frontier = c.frontier;
    e.payload_bytes = c.payload_bytes;
    e.bytes = *bytes;
    e.hash = key_hash(c.identity, c.ids);
    e.ids = std::move(c.ids);
    pending_.push_back(std::move(e));
    return true;
}

const KeepEntry* ConversationKeep::find_equal(const KeepIdentity& identity, std::span<const std::uint32_t> ids,
                                                std::uint64_t hash) const {
    for (const auto& e : entries_)
        if (e.hash == hash && e.identity == identity && std::ranges::equal(e.ids, ids)) return &e;
    return nullptr;
}

std::uint64_t ConversationKeep::replacement_id() const {
    if (pending_.empty()) return 0;
    const auto& p = pending_.front();
    const auto* e = find_equal(p.identity, p.ids, p.hash);
    return e ? e->id : 0;
}

bool ConversationKeep::victims(std::vector<std::uint64_t>& out) const {
    out.clear();
    if (pending_.empty()) return false;
    const auto& pending = pending_.front();
    if (pending.bytes > budget_) return false;
    const auto ceiling = budget_ - pending.bytes;
    const bool intermediate = pending.kind == KeepKind::intermediate;
    std::uint64_t held = bytes_;
    const auto replaced = replacement_id();
    if (replaced) {
        const auto* e = get(replaced);
        if (e->leases || (intermediate && e->kind != KeepKind::intermediate)) return false;
        out.push_back(replaced);
        held -= e->bytes;
    }
    const auto append = [&](bool only_intermediate) {
        for (const auto& e : entries_) {
            if (held <= ceiling) break;
            if (e.leases || e.id == replaced || only_intermediate != (e.kind == KeepKind::intermediate)) continue;
            out.push_back(e.id);
            held -= e.bytes;
        }
    };
    append(true);
    if (!intermediate) append(false);
    if (held <= ceiling) return true;
    out.clear();
    return false;
}

bool ConversationKeep::pending_fits() const {
    return !pending_.empty() && replacement_id() == 0 && bytes_ <= budget_ && budget_ - bytes_ >= pending_.front().bytes;
}

bool ConversationKeep::commit(bool accept) noexcept {
    const bool ok = accept && pending_fits();
    if (accept && !ok) ++counters_.refused;
    if (ok) {
        bytes_ += pending_.front().bytes;
        ++counters_.stores;
        ++counters_.stores_by_kind[static_cast<std::size_t>(pending_.front().kind)];
        entries_.splice(entries_.end(), pending_);
    }
    pending_.clear();
    return ok;
}

bool ConversationKeep::store(KeepCandidate candidate) {
    if (!prepare(std::move(candidate))) return false;
    std::vector<std::uint64_t> v;
    if (!victims(v)) { pending_.clear(); ++counters_.refused; return false; }
    const auto replaced = replacement_id();
    for (const auto id : v) erase(id, id == replaced ? KeepEvict::replaced : KeepEvict::lru);
    return commit(true);
}

bool ConversationKeep::erase(std::uint64_t id, KeepEvict reason) {
    for (auto i = entries_.begin(); i != entries_.end(); ++i) {
        if (i->id != id) continue;
        bytes_ -= i->bytes;
        entries_.erase(i);
        ++counters_.evictions;
        if (reason == KeepEvict::pressure) ++counters_.pressure_evictions;
        return true;
    }
    return false;
}

void ConversationKeep::touch(std::uint64_t id) {
    for (auto i = entries_.begin(); i != entries_.end(); ++i)
        if (i->id == id) { entries_.splice(entries_.end(), entries_, i); return; }
}

void ConversationKeep::clear() {
    entries_.clear();
    pending_.clear();
    bytes_ = 0;
}

bool ConversationKeep::acquire(std::uint64_t id) {
    for (auto& e : entries_) if (e.id == id) { ++e.leases; return true; }
    return false;
}

void ConversationKeep::release(std::uint64_t id) {
    for (auto& e : entries_) if (e.id == id) { if (e.leases) --e.leases; return; }
}

// Unleased victims in eviction order: intermediate marks first, then the other kinds, each in LRU order.
bool ConversationKeep::append_lru_victims(std::uint64_t target_bytes, std::uint64_t skip,
                                          std::vector<std::uint64_t>& out) const {
    for (const bool intermediate : {true, false})
        for (const auto& e : entries_) {
            if (target_bytes == 0) return true;
            if (e.leases || e.id == skip || intermediate != (e.kind == KeepKind::intermediate)) continue;
            out.push_back(e.id);
            target_bytes -= std::min(target_bytes, e.bytes);
        }
    return target_bytes == 0;
}

std::vector<std::uint64_t> ConversationKeep::reclaim_plan(std::uint64_t target_bytes) const {
    std::vector<std::uint64_t> out;
    append_lru_victims(target_bytes, 0, out);
    return out;
}

std::vector<std::uint64_t> ConversationKeep::shrink_plan() const {
    return bytes_ > budget_ ? reclaim_plan(bytes_ - budget_) : std::vector<std::uint64_t>{};
}

std::vector<std::uint64_t> ConversationKeep::room_plan(std::uint64_t payload_bound, const KeepIdentity& identity,
                                                        std::span<const std::uint32_t> ids) const {
    const auto ceiling = staging_ceiling(payload_bound, ids.size());
    if (!ceiling || bytes_ <= *ceiling) return {};
    const auto* replacement = find_equal(identity, ids, key_hash(identity, ids));
    std::vector<std::uint64_t> plan;
    auto target = bytes_ - *ceiling;
    if (replacement) {
        if (replacement->leases) return {};
        plan.push_back(replacement->id);
        target -= std::min(target, replacement->bytes);
    }
    if (!append_lru_victims(target, replacement ? replacement->id : 0, plan)) return {};
    return plan;
}

std::uint64_t ConversationKeep::oldest() const {
    for (const bool intermediate : {true, false})
        for (const auto& e : entries_)
            if (!e.leases && intermediate == (e.kind == KeepKind::intermediate)) return e.id;
    return 0;
}

KeepStats ConversationKeep::stats() const {
    KeepStats s = counters_;
    s.bytes = bytes_;
    s.entries = entries_.size();
    s.budget = budget_;
    return s;
}

}  // namespace strix::serve
