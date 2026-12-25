#include "strix/session/prefix_cache.hpp"
#include "strix/session/page_locked_host_pool.hpp"
#include "strix/env_flags.hpp"
#include "strix/model_content_hash.hpp"
#include "../core/byte_budget.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace strix::session {
namespace {
void attach_owned(PrefixCacheCheckpoint& entry, std::shared_ptr<const void> owner, std::uint64_t bytes) {
  auto snapshot = std::make_shared<PrefixSnapshot>();
  snapshot->state.bytes = bytes;
  snapshot->state.ranks.push_back({std::move(owner), bytes});
  entry.charge = bytes;
  entry.opaque_payload = true;
  entry.snapshot = std::move(snapshot);
}

bool safe_checkpoint(const PrefixSnapshot& snapshot) {
  const auto& state = snapshot.state;
  if (!snapshot.identity.known() || state.pending || state.ranks.size() != snapshot.identity.ranks ||
      state.consumed != state.tokens.size() || state.consumed == 0 ||
      snapshot.attention_frontier != state.consumed || snapshot.recurrent_frontier != state.consumed)
    return false;
  std::uint64_t rank_bytes = 0;
  for (const auto& rank : state.ranks) {
    if (!rank.owner || rank.bytes > UINT64_MAX - rank_bytes) return false;
    rank_bytes += rank.bytes;
  }
  if (rank_bytes != state.bytes || state.tokens.size() >
      (UINT64_MAX - rank_bytes) / sizeof(std::uint32_t)) return false;
  return true;
}

std::size_t prefix_length(std::span<const std::uint32_t> a, std::span<const std::uint32_t> b) {
  std::size_t n = 0;
  while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
  return n;
}
bool same_turn(const TurnMetadata& a, const TurnMetadata& b) {
  return a.conversation == b.conversation && a.template_id == b.template_id && a.topology == b.topology;
}
// Charge both token/rank indices (public metadata and the provenance seal),
// list/snapshot ownership and string storage. The fixed envelope conservatively
// covers the private seal and shared-owner control metadata. Payload bytes are
// the family's complete retained allocation declaration, never KV-row estimates.
std::optional<std::uint64_t> charge(const Identity& id, const TurnMetadata* turn,
    std::uint64_t tokens, std::uint64_t payload) {
  auto n = payload;
  auto add = [&](std::uint64_t x) { if (x > UINT64_MAX - n) return false; n += x; return true; };
  if (tokens > UINT64_MAX / (2 * sizeof(std::uint32_t)) ||
      !add(tokens * 2 * sizeof(std::uint32_t)) ||
      !add(std::uint64_t(id.ranks) * 2 * sizeof(RankState)) ||
      !add(sizeof(PrefixSnapshot) + sizeof(PrefixCacheCheckpoint) + 2 * sizeof(std::uint64_t) + 8 * sizeof(void*) + 256)) return {};
  for (const auto* str : {&id.model, &id.profile, &id.state_format})
    if (!add(str->size()) || !add(1)) return {};
  if (turn) for (const auto* str : {&turn->conversation, &turn->template_id, &turn->topology, &turn->keep})
    if (!add(str->size()) || !add(1)) return {};
  return n;
}

std::optional<std::uint64_t> entry_charge(const Policy& policy, const Identity& id, const TurnMetadata* turn,
    std::uint64_t tokens, std::uint64_t payload) {
  // A turn-enabled cache charges EVERY entry against the same strict RAM bound.
  if (policy.completed_turns) return charge(id, turn, tokens, payload);
  if (tokens > (UINT64_MAX - payload) / sizeof(std::uint32_t)) return {};
  return payload + (policy.charge_token_bytes ? tokens * sizeof(std::uint32_t) : 0U);
}
}

bool PrefixCache::can_admit_prompt(const Identity& id, std::uint64_t tokens, std::uint64_t payload) const {
  if (!policy_.enabled || !policy_.store || !policy_.max_entries || !id.known() || !tokens) return false;
  const auto total = entry_charge(policy_, id, nullptr, tokens, payload);
  return total && (policy_.completed_turns ? room(*total, nullptr) :
      policy_.retain_one_oversize || *total <= policy_.max_bytes);
}

bool PrefixCache::turns_enabled() const noexcept {
  return policy_.enabled && policy_.completed_turns && policy_.max_entries &&
      policy_.max_bytes && policy_.max_bytes != UINT64_MAX &&
      (policy_.eviction == EvictionPolicy::lru || policy_.eviction == EvictionPolicy::fair);
}

PrefixCacheAllocator make_page_locked_allocator(std::shared_ptr<PageLockedHostPool> pool) {
  return [pool = std::move(pool)](std::uint64_t n) -> PrefixCacheBuffer {
    if (n > SIZE_MAX) throw PrefixCacheAllocationFailure();
    if (!pool || n == 0U) {
      return PrefixCacheBuffer{
          std::shared_ptr<std::byte>(new std::byte[static_cast<std::size_t>(n ? n : 1)],
              std::default_delete<std::byte[]>()),
          n};
    }
    try {
      auto buf = pool->allocate(n);
      if (!buf.data || buf.bytes < n) throw PrefixCacheAllocationFailure();
      return PrefixCacheBuffer{std::move(buf.data), buf.bytes};
    } catch (const std::bad_alloc&) {
      throw PrefixCacheAllocationFailure();
    }
  };
}
namespace {
PrefixCacheRetention default_cache_owner_retention() {
  return strix::envcfg::strict_flag("STRIX_PREFIX_CACHE_FAIR_EVICT", false)
      ? PrefixCacheRetention::fair
      : PrefixCacheRetention::lru;
}
}
std::shared_ptr<PrefixStateCache> make_cache_owner(std::uint64_t budget) {
  return make_cache_owner(budget, nullptr);
}
std::shared_ptr<PrefixStateCache> make_cache_owner(std::uint64_t budget,
    std::shared_ptr<PageLockedHostPool> pin_pool) {
  return make_cache_owner(budget, std::move(pin_pool), default_cache_owner_retention());
}
std::shared_ptr<PrefixStateCache> make_cache_owner(std::uint64_t budget,
    std::shared_ptr<PageLockedHostPool> pin_pool,
    PrefixCacheRetention retention) {
  PrefixStateCachePolicy p;
  p.host_byte_budget = std::max<std::uint64_t>(1, budget);
  p.retention = retention;
  return std::make_shared<PrefixStateCache>(p, make_page_locked_allocator(std::move(pin_pool)));
}
PrefixCache::PrefixCache(Policy policy, std::shared_ptr<PrefixStateCache> owner)
    : policy_(policy),
      owner_(owner ? std::move(owner)
                   : (policy.eviction == EvictionPolicy::fair
                          ? make_cache_owner(policy.max_bytes, nullptr, PrefixCacheRetention::fair)
                          : make_cache_owner(policy.max_bytes))),
      scope_(owner_->new_scope()) {}
PrefixCache::~PrefixCache() {
  owner_->set_scope_eviction_observer(scope_, {});
  owner_->remove(scope_, [](const auto&) { return true; }, false, false);
}
PrefixEntryPolicy PrefixCache::retention(bool strict) const {
  return {scope_, policy_.max_bytes, policy_.max_entries, policy_.eviction == EvictionPolicy::fifo,
      !strict && !policy_.completed_turns && policy_.retain_one_oversize, policy_.pin_leases};
}
std::size_t PrefixCache::size() const noexcept { return owner_->entry_count(scope_); }
bool PrefixCache::room(std::uint64_t total, const TurnMetadata* turn) const {
  return owner_->retention_room(retention(true), total, turn ? "turn:" + turn->conversation : std::string{},
      turn ? turn->keep : std::string_view{});
}

bool PrefixCache::can_admit_turn(const Identity& id, const TurnMetadata& turn,
    std::uint64_t tokens, std::uint64_t payload) const {
  if (!turns_enabled() || !policy_.store || !id.known() || !turn.known() || !tokens) return false;
  const auto total = charge(id, &turn, tokens, payload);
  return total && room(*total, &turn);
}

PrefixStateCache::Reservation PrefixCache::reserve_turn(const Identity& id, const TurnMetadata& turn,
    std::uint64_t tokens, std::uint64_t payload) {
  if (!can_admit_turn(id, turn, tokens, payload)) return {};
  const auto total = charge(id, &turn, tokens, payload);
  return total ? owner_->reserve(*total, nullptr, {}, true) : PrefixStateCache::Reservation{};
}

bool PrefixCache::admit(std::shared_ptr<const PrefixSnapshot> snapshot, PrefixStateCache::Reservation* credit) {
  return admit_impl(std::move(snapshot), credit, {});
}

bool PrefixCache::admit_leaf(std::shared_ptr<const PrefixSnapshot> snapshot, std::shared_ptr<const PromptLeaf> leaf) {
  if (!snapshot || !leaf || snapshot->turn || !snapshot->state.sealed() ||
      snapshot->state.purpose != SnapshotPurpose::prompt_reuse || leaf->frontier != snapshot->state.consumed ||
      leaf->tokens != snapshot->state.tokens ||
      std::ranges::any_of(snapshot->state.ranks, [](const auto& rank) { return !rank.bytes; })) return false;
  return admit_impl(std::move(snapshot), nullptr, std::move(leaf));
}

bool PrefixCache::admit_impl(std::shared_ptr<const PrefixSnapshot> snapshot, PrefixStateCache::Reservation* credit,
    std::shared_ptr<const PromptLeaf> leaf) {
  if (!policy_.enabled || !policy_.store || !snapshot || snapshot->leaf || !safe_checkpoint(*snapshot) || !policy_.max_entries)
    return false;
  const auto* turn = snapshot->turn ? &*snapshot->turn : nullptr;
  if (turn && (!turns_enabled() || !turn->known() || !snapshot->state.sealed() ||
      snapshot->state.purpose != SnapshotPurpose::prompt_reuse)) return false;
  // A turn-enabled cache charges EVERY entry against the same strict RAM bound.
  const bool strict = policy_.completed_turns || leaf;
  const auto extra = leaf ? leaf->bytes() : 0U;
  const auto charged = strict ? charge(snapshot->identity, turn, snapshot->state.tokens.size(), snapshot->state.bytes) :
      entry_charge(policy_, snapshot->identity, turn, snapshot->state.tokens.size(), snapshot->state.bytes);
  if (!charged || extra > UINT64_MAX - *charged) return false;
  const auto total = *charged + extra;
  if (strict ? !room(total, turn) : (total > policy_.max_bytes && !policy_.retain_one_oversize)) return false;

  auto entry = std::make_shared<PrefixCacheCheckpoint>();
  entry->retention = retention(strict);
  entry->charge = total;
  const auto metadata_charge = charge(snapshot->identity, turn, snapshot->state.tokens.size(), 0);
  if (!metadata_charge) return false;
  entry->declared_metadata = *metadata_charge + extra;
  entry->legacy_index_exemption = !strict;
  auto frozen = std::make_shared<PrefixSnapshot>(*snapshot);
  frozen->leaf = std::move(leaf);
  entry->snapshot = std::move(frozen);
  if (turn) { entry->replacement = "turn:" + turn->conversation; entry->keep = turn->keep; }
  else {
    // Separate namespace from turns/residency; exact tokens and identity are
    // still verified by the query facade before a restore can be attempted.
    std::vector<std::byte> key;
    const auto append = [&](const std::string* text) {
      const auto n = static_cast<std::uint64_t>(text->size());
      const auto bytes = std::as_bytes(std::span(&n, 1)); key.insert(key.end(), bytes.begin(), bytes.end());
      const auto body = std::as_bytes(std::span(text->data(), text->size())); key.insert(key.end(), body.begin(), body.end());
    };
    for (const auto* text : {&snapshot->identity.model, &snapshot->identity.profile, &snapshot->identity.state_format})
      append(text);
    if (entry->snapshot->leaf) {
      const auto& k = entry->snapshot->leaf->key;
      for (const auto* text : {&k.scope, &k.template_id, &k.topology, &k.producer}) append(text);
      const auto add_word = [&](auto word) {
        const auto bytes = std::as_bytes(std::span(&word, 1));
        key.insert(key.end(), bytes.begin(), bytes.end());
      };
      add_word(k.generation);
      add_word(k.vocabulary);
      add_word(k.route);
    }
    const auto ranks = std::as_bytes(std::span(&snapshot->identity.ranks, 1)); key.insert(key.end(), ranks.begin(), ranks.end());
    const auto tokens = std::as_bytes(std::span(snapshot->state.tokens)); key.insert(key.end(), tokens.begin(), tokens.end());
    ::strix::core::shared_byte_budget().acquire(key.size()); // cache hashing draws from the byte budget
    entry->replacement = (entry->snapshot->leaf ? "leaf:" : "prefix:") + model_content_identity_hex(sha256_bytes(key));
  }
  return owner_->retain(std::move(entry), turn || policy_.replace_duplicates, credit);
}

bool PrefixCache::admit_owned(std::shared_ptr<const void> value, std::uint64_t bytes) {
  if (!policy_.enabled || !policy_.store || !value) return false;
  auto entry = std::make_shared<PrefixCacheCheckpoint>();
  entry->retention = retention(true);
  attach_owned(*entry, std::move(value), bytes);
  return owner_->retain(std::move(entry), false);
}
std::shared_ptr<const void> PrefixCache::lookup_owned(const OwnedRank& rank) const {
  if (!policy_.enabled) return {};
  const auto entry = owner_->query(scope_, [&](const auto& c) {
    const auto* payload = c.owned_payload();
    return payload ? rank(payload) : 0;
  }, true, true);
  return entry ? std::shared_ptr<const void>(entry, entry->owned_payload()) : nullptr;
}
std::size_t PrefixCache::evict_unpinned_owned() noexcept {
  return owner_->remove(scope_, [](const auto& c) { return c.opaque_payload; }, true);
}

bool PrefixCache::admit_resident(const KvStore& store, KvHandle source,
    std::span<const std::uint32_t> tokens, const Identity& identity, std::uint64_t reply_rows) {
  if (!policy_.enabled || !policy_.store || !policy_.max_entries || !identity.known() ||
      identity.ranks != store.ranks() || reply_rows > tokens.size() || !store.resident_valid(source, tokens.size())) return false;
  const auto total = charge(identity, nullptr, tokens.size(), 0);
  if (!total || !room(*total, nullptr)) return false;
  const auto certificate = store.resident_prefix(source);
  if (!certificate || certificate->tokens().size() != tokens.size() ||
      prefix_length(certificate->tokens(), tokens) != tokens.size()) return false;
  auto value = std::make_shared<ResidentPrefix>(ResidentPrefix{identity, source, certificate, reply_rows});
  auto entry = std::make_shared<PrefixCacheCheckpoint>();
  entry->retention = retention(true); entry->charge = *total; entry->resident = std::move(value);
  entry->replacement = "resident:" + std::to_string(source.store) + ":" + std::to_string(source.slot);
  return owner_->retain(std::move(entry), true);
}
ResidentHit PrefixCache::lookup_resident(const KvStore& store, std::span<const std::uint32_t> prompt,
    const Identity& identity, std::uint64_t alignment) const {
  ResidentHit hit;
  if (!policy_.enabled || !identity.known() || !alignment || prompt.empty()) return hit;
  std::uint64_t best_rows = 0, ordinal = 0;
  std::uint32_t best_slot = UINT32_MAX;
  // One locked query returns the complete ownership lease. A monotonically
  // increasing selection ordinal preserves the slot tie-break without packing
  // or multiplying potentially large token counts into the rank.
  auto lease = owner_->query(scope_, [&](const PrefixCacheCheckpoint& c) -> std::uint64_t {
    if (!c.resident) return 0;
    const auto& r = *c.resident;
    if (r.identity != identity || !store.resident_valid(r.source, r.tokens().size())) return 0;
    auto n = std::min<std::uint64_t>(prefix_length(r.tokens(), prompt), prompt.size() - 1);
    n -= n % alignment;
    if (n > best_rows || (n && n == best_rows && r.source.slot < best_slot)) {
      best_rows = n; best_slot = r.source.slot;
      if (ordinal == UINT64_MAX) throw std::overflow_error("resident selection exhausted");
      return ++ordinal;
    }
    return 0;
  });
  if (lease) hit = {std::shared_ptr<const ResidentPrefix>(lease, lease->resident.get()), best_rows};
  return hit;
}
void PrefixCache::invalidate_resident(KvHandle h) noexcept {
  owner_->remove(scope_, [&](const auto& c) { return c.resident && c.resident->source.store == h.store && c.resident->source.slot == h.slot; });
}
void PrefixCache::invalidate_residents() noexcept {
  owner_->remove(scope_, [](const auto& c) { return bool(c.resident); });
}
std::size_t PrefixCache::purge_prefixes(std::span<const std::uint32_t> prompt, const Identity& identity) noexcept {
  std::size_t removed = 0;
  owner_->remove(scope_, [&](const PrefixCacheCheckpoint& c) {
    if (!c.snapshot || c.snapshot->identity != identity) return false;
    const auto& tokens = c.snapshot->state.tokens;
    const bool hit = tokens.size() <= prompt.size() && prefix_length(tokens, prompt) == tokens.size();
    removed += hit ? 1U : 0U;
    return hit;
  });
  return removed;
}
std::size_t PrefixCache::clear(bool notify) noexcept {
  return owner_->remove(scope_, [](const auto&) { return true; }, false, notify);
}
void PrefixCache::set_eviction_observer(PrefixStateCache::ScopeEvictionObserver observer) {
  owner_->set_scope_eviction_observer(scope_, std::move(observer));
}
bool PrefixCache::unpin(const std::string& keep) { return owner_->unpin(scope_, keep); }

std::shared_ptr<const PrefixSnapshot> PrefixCache::lookup(
    std::span<const std::uint32_t> prompt, const Identity& identity, const PromptLeafKey* key) const {
  return find(prompt, identity, nullptr, key);
}

PrefixHit PrefixCache::find_longest_prefix(
    std::span<const std::uint32_t> prompt, const Identity& identity,
    bool allow_positional_truncation, const PromptLeafKey* key) const {
  if (!policy_.enabled || !identity.known() || prompt.empty()) return {};
  const std::uint64_t cap = policy_.leave_one_token ? prompt.size() - 1U : prompt.size();
  if (!cap) return {};
  std::uint64_t best_matched = 0, ordinal = 0;
  bool best_exact = false;
  auto best = owner_->query(scope_, [&](const PrefixCacheCheckpoint& c) -> std::uint64_t {
    if (!c.snapshot) return 0;
    const auto& snapshot = *c.snapshot;
    if (!safe_checkpoint(snapshot) || snapshot.identity != identity || bool(snapshot.turn)) return 0;
    if (key && !snapshot.leaf) return 0;
    if (snapshot.leaf && (!key || snapshot.leaf->key != *key || snapshot.state.tokens.size() >= prompt.size()))
      return 0;
    const auto n = snapshot.state.tokens.size();
    const auto lcp = prefix_length(snapshot.state.tokens, prompt);
    const auto usable = std::min<std::uint64_t>(lcp, cap);
    if (!usable) return 0;
    const bool exact_match = (lcp == n && n <= cap);
    if (!exact_match && (!allow_positional_truncation || !snapshot.positional_kv_truncatable || snapshot.leaf))
      return 0;
    if (usable > best_matched || (usable == best_matched && exact_match && !best_exact)) {
      best_matched = usable;
      best_exact = exact_match;
      if (ordinal == UINT64_MAX) throw std::overflow_error("prefix selection exhausted");
      return ++ordinal;
    }
    return 0;
  });
  if (!best) return {};
  return {std::shared_ptr<const PrefixSnapshot>(best, best->snapshot.get()), best_matched, !best_exact};
}

namespace {
bool matches_leaf(const PrefixSnapshot& s, std::span<const std::uint32_t> prompt,
                  const Identity& identity, const PromptLeafKey& key) {
  return s.leaf && s.leaf->matches(key, prompt.size()) && s.identity == identity &&
      s.state.purpose == SnapshotPurpose::prompt_reuse && safe_checkpoint(s) &&
      std::ranges::equal(s.state.tokens, prompt) && s.state.sealed();
}
}

std::shared_ptr<const PrefixSnapshot> PrefixCache::lookup_leaf(
    std::span<const std::uint32_t> prompt, const Identity& identity, const PromptLeafKey& key) const {
  if (!policy_.enabled || !identity.known() || !key.known() || prompt.empty()) return {};
  auto lease = owner_->query(scope_, [&](const PrefixCacheCheckpoint& c) -> std::uint64_t {
    return c.snapshot && matches_leaf(*c.snapshot, prompt, identity, key) ? 1U : 0U;
  });
  if (!lease) return {};
  return std::shared_ptr<const PrefixSnapshot>(lease, lease->snapshot.get());
}

bool PrefixCache::leaf_current(const std::shared_ptr<const PrefixSnapshot>& lease,
    std::span<const std::uint32_t> prompt, const Identity& identity, const PromptLeafKey& key) const {
  if (!lease || !matches_leaf(*lease, prompt, identity, key)) return false;
  // Each retain privately freezes a new snapshot. A lease pins its address,
  // so even an identical replacement cannot satisfy this generation check.
  return bool(owner_->query(scope_, [&](const PrefixCacheCheckpoint& c) -> std::uint64_t {
    return c.snapshot.get() == lease.get() ? 1U : 0U;
  }, false));
}

std::shared_ptr<const PrefixSnapshot> PrefixCache::lookup_turn(
    std::span<const std::uint32_t> prompt, const Identity& identity, const TurnMetadata& turn) const {
  if (!turns_enabled() || !turn.known()) return {};
  return find(prompt, identity, &turn);
}

std::pair<std::shared_ptr<const PrefixSnapshot>, std::uint64_t> PrefixCache::lookup_turn_prefix(
    std::span<const std::uint32_t> prompt, const Identity& identity, const TurnMetadata& turn) const {
  if (!turns_enabled() || !turn.known() || !policy_.enabled || !identity.known() || prompt.empty()) return {};
  const std::uint64_t cap = policy_.leave_one_token ? prompt.size() - 1U : prompt.size();
  auto best = owner_->query(scope_, [&](const PrefixCacheCheckpoint& c) -> std::uint64_t {
    if (!c.snapshot) return 0;
    const auto& snapshot = *c.snapshot;
    if (!safe_checkpoint(snapshot) || snapshot.identity != identity || !snapshot.state.sealed() ||
        snapshot.state.purpose != SnapshotPurpose::prompt_reuse || !snapshot.turn || !same_turn(*snapshot.turn, turn))
      return 0;
    return std::min<std::uint64_t>(prefix_length(snapshot.state.tokens, prompt), cap);
  });
  if (!best) return {};
  const auto rows = std::min<std::uint64_t>(prefix_length(best->snapshot->state.tokens, prompt), cap);
  return {std::shared_ptr<const PrefixSnapshot>(best, best->snapshot.get()), rows};
}

std::shared_ptr<const PrefixSnapshot> PrefixCache::latest_turn(const Identity& identity, const TurnMetadata& turn) const {
  if (!turns_enabled() || !turn.known() || !policy_.enabled || !identity.known()) return {};
  auto best = owner_->query(scope_, [&](const PrefixCacheCheckpoint& c) -> std::uint64_t {
    if (!c.snapshot) return 0;
    const auto& snapshot = *c.snapshot;
    if (!safe_checkpoint(snapshot) || snapshot.identity != identity || !snapshot.state.sealed() ||
        snapshot.state.purpose != SnapshotPurpose::prompt_reuse || !snapshot.turn || !same_turn(*snapshot.turn, turn))
      return 0;
    return snapshot.state.tokens.size();
  });
  if (!best) return {};
  return std::shared_ptr<const PrefixSnapshot>(best, best->snapshot.get());
}

std::shared_ptr<const PrefixSnapshot> PrefixCache::find(
    std::span<const std::uint32_t> prompt, const Identity& identity, const TurnMetadata* turn,
    const PromptLeafKey* key) const {
  if (!policy_.enabled || !identity.known()) return {};
  auto best = owner_->query(scope_, [&](const PrefixCacheCheckpoint& c) -> std::uint64_t {
    if (!c.snapshot) return 0;
    const auto& snapshot = *c.snapshot;
    if (!safe_checkpoint(snapshot) || snapshot.identity != identity ||
        (turn && (!snapshot.state.sealed() || snapshot.state.purpose != SnapshotPurpose::prompt_reuse)) || (turn ? (!snapshot.turn || !same_turn(*snapshot.turn, *turn)) : bool(snapshot.turn))) return 0;
    // A leaf may also be a continuation cut, but only within its own scope
    // and only with a real suffix. Equal-length replay uses lookup_leaf.
    if (key && !snapshot.leaf) return 0;  // unscoped checkpoints cannot certify this producer
    if (snapshot.leaf && (!key || snapshot.leaf->key != *key || snapshot.state.tokens.size() >= prompt.size()))
      return 0;
    const auto n = snapshot.state.tokens.size();
    if (n > prompt.size() || (policy_.leave_one_token && n == prompt.size()) ||
        prefix_length(snapshot.state.tokens, prompt) != n) return 0;
    return n;
  });
  if (!best) return {};
  return std::shared_ptr<const PrefixSnapshot>(best, best->snapshot.get());
}

NamedStateCache::NamedStateCache(std::uint64_t bytes, std::uint64_t entries, std::shared_ptr<PrefixStateCache> owner)
    : owner_(owner ? std::move(owner) : make_cache_owner(bytes)), policy_{owner_->new_scope(), bytes, entries, false, false} {}
NamedStateCache::~NamedStateCache() { owner_->remove(policy_.scope, [](const auto&) { return true; }, false, false); }
std::uint64_t NamedStateCache::bytes() const noexcept { return owner_->retained_charge(policy_.scope); }
std::uint64_t NamedStateCache::evictions() const noexcept { return owner_->scope_evictions(policy_.scope); }
const std::map<std::string, NamedStateCache::Entry>& NamedStateCache::entries() const noexcept {
  return owner_->named_view(policy_.scope);
}
std::shared_ptr<const PrefixCacheCheckpoint> NamedStateCache::lease(const std::string& id) const {
  return owner_->query(policy_.scope, [&](const auto& c) -> std::uint64_t { return c.name == id ? 1 : 0; }, false);
}
const NamedStateCache::Bytes* NamedStateCache::find(const std::string& id) const noexcept {
  const auto c = lease(id); return c ? c->encoded.get() : nullptr;
}
std::vector<std::string> NamedStateCache::names() const {
  std::vector<std::string> result;
  for (const auto& entry : owner_->inspect(policy_.scope)) result.push_back(entry->name);
  std::sort(result.begin(), result.end());
  return result;
}
void NamedStateCache::touch(const std::string& id) {
  (void)owner_->query(policy_.scope, [&](const auto& c) -> std::uint64_t { return c.name == id ? 1 : 0; });
}
void NamedStateCache::erase(const std::string& id) noexcept {
  const auto matches = [&](const PrefixCacheCheckpoint& c) { return c.name == id; };
  owner_->remove(policy_.scope, std::cref(matches));
}
bool NamedStateCache::put(const std::string& id, Bytes value, PrefixStateCache::Reservation* staging) {
  if (!policy_.max_entries || value.size() > policy_.max_bytes) return false;
  auto c = std::make_shared<PrefixCacheCheckpoint>();
  c->retention = policy_; c->name = id; c->replacement = "named:" + id;
  return owner_->retain_encoded(std::move(c), std::move(value), staging);
}
bool NamedStateCache::put_charged_encoded(const std::string& id, Bytes value, std::uint64_t charge) {
  if (charge < value.size() || charge > policy_.max_bytes) return false;
  auto c = std::make_shared<PrefixCacheCheckpoint>();
  c->retention = policy_; c->name = id; c->replacement = "named:" + id; c->charge = charge;
  return owner_->retain_encoded(std::move(c), std::move(value));
}
bool NamedStateCache::put_owned(const std::string& id, std::shared_ptr<const void> value,
    std::uint64_t charge, std::vector<std::string>* victims) {
  if (victims) victims->clear();
  if (!value || !policy_.max_entries || charge > policy_.max_bytes) return false;
  auto c = std::make_shared<PrefixCacheCheckpoint>();
  c->retention = policy_; c->name = id; c->replacement = "named:" + id;
  attach_owned(*c, std::move(value), charge);
  // Retain replaces before enforcing the budget; this path never needs the
  // pre-admission reservation used by the encoded codec.
  return owner_->retain(std::move(c), true, nullptr, victims);
}
bool NamedStateCache::evict_until(const std::function<bool(std::uint64_t)>& fits, const std::optional<std::string>& protected_id) {
  return owner_->reclaim(policy_.scope, fits, protected_id);
}

} // namespace strix::session
