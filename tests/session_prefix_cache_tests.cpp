#include "strix/session/prefix_cache.hpp"
#include "strix/env_flags.hpp"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

using namespace strix::session;
namespace {
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
std::shared_ptr<PrefixSnapshot> make(std::vector<std::uint32_t> tokens, int marker = 1) {
  auto snapshot = std::make_shared<PrefixSnapshot>();
  snapshot->identity = {"model", "profile", "state-v1", 2};
  snapshot->state.tokens = std::move(tokens);
  snapshot->state.consumed = snapshot->state.tokens.size();
  snapshot->state.ranks = {{std::make_shared<int>(marker),4},{std::make_shared<int>(marker+1),5}};
  snapshot->state.bytes = 9;
  snapshot->attention_frontier = snapshot->state.consumed;
  snapshot->recurrent_frontier = snapshot->state.consumed;
  return snapshot;
}

void test_complete_leaf() {
  Hooks hooks;
  hooks.initialize = hooks.reset = hooks.release = [](KvHandle) {};
  hooks.view = hooks.capture = [](KvHandle, std::uint32_t) { return RankState{}; };
  hooks.restore = [](KvHandle, std::uint32_t, const RankState&) {};
  hooks.truncate = [](KvHandle, std::uint32_t, std::uint64_t) {};
  KvStore store(1, 2, hooks);
  auto snapshot = make({1, 2, 3, 4});
  const auto id = snapshot->identity;
  const auto ids = snapshot->state.tokens;
  const PromptLeafKey key{"scope", "template", "r0,r1", "plan", 7, 4, 2};
  float scores[]{1.0F, -0.0F, 2.0F, 2.0F};
  auto leaf = PromptLeaf::seal(key, ids, scores);
  Policy policy;
  policy.max_bytes = 16384;
  policy.max_entries = 1;
  policy.leave_one_token = true;
  policy.replace_duplicates = true;
  PrefixCache cache(policy);
  require(!cache.admit_leaf(snapshot, leaf), "unsealed state refused");
  snapshot->state = store.adopt_prompt(ids, snapshot->state.ranks);
  auto foreign_ids = ids;
  foreign_ids[1] = 77;
  require(!cache.admit_leaf(snapshot, PromptLeaf::seal(key, foreign_ids, scores)), "foreign row at same frontier refused");
  require(!cache.admit_leaf(snapshot, PromptLeaf::seal(key, std::span(ids).first(3), scores)), "wrong logit frontier refused");
  require(!PromptLeaf::seal(key, ids, std::span(scores).first(3)), "truncated score row refused");
  auto unknown = key;
  unknown.generation = 0;
  require(!PromptLeaf::seal(unknown, ids, scores), "unknown generation refused");
  scores[0] = std::numeric_limits<float>::infinity();
  require(!PromptLeaf::seal(key, ids, scores), "infinite score refused");
  scores[0] = std::numeric_limits<float>::quiet_NaN();
  require(!PromptLeaf::seal(key, ids, scores), "NaN score refused");
  require(cache.admit_leaf(snapshot, leaf), "sealed leaf admitted");
  require(!cache.lookup(ids, id) && !cache.lookup(ids, id, &key), "ordinary lookup still leaves a suffix");
  auto lease = cache.lookup_leaf(ids, id, key);
  require(lease && cache.leaf_current(lease, ids, id, key), "complete leaf lease");
  const float expected[]{1.0F, -0.0F, 2.0F, 2.0F};
  require(std::memcmp(expected, lease->leaf->logits.data(), sizeof(expected)) == 0, "native bits frozen");
  const auto charged = cache.bytes();
  require(charged >= leaf->bytes() + snapshot->state.bytes, "full row and state charged");
  auto tiny = policy;
  tiny.max_bytes = charged - 1U;
  tiny.retain_one_oversize = true;
  require(!PrefixCache(tiny).admit_leaf(snapshot, leaf), "oversize bypass refused");
  for (unsigned field = 0; field < 7; ++field) {
    auto other = key;
    switch (field) {
      case 0: other.scope += 'x'; break;
      case 1: other.template_id += 'x'; break;
      case 2: other.topology += 'x'; break;
      case 3: other.producer += 'x'; break;
      case 4: ++other.generation; break;
      case 5: ++other.vocabulary; break;
      default: ++other.route;
    }
    require(!cache.lookup_leaf(ids, id, other) && !cache.leaf_current(lease, ids, id, other),
            "mismatched leaf identity refused");
  }
  for (auto other : {Identity{"other", id.profile, id.state_format, 2},
                     Identity{id.model, "different", id.state_format, 2},
                     Identity{id.model, id.profile, "other-kv", 2},
                     Identity{id.model, id.profile, id.state_format, 1}})
    require(!cache.lookup_leaf(ids, other, key), "wrong snapshot identity refused");
  auto altered = ids;
  altered[2] ^= 1U;
  require(!cache.lookup_leaf(altered, id, key), "middle token checked");
  auto longer = ids;
  longer.push_back(8);
  require(!cache.lookup_leaf(longer, id, key) && cache.lookup(longer, id, &key), "longer prompt needs a suffix");
  require(cache.admit_leaf(snapshot, leaf) && !cache.leaf_current(lease, ids, id, key),
          "same-key replacement invalidates an outstanding lease");
  lease = cache.lookup_leaf(ids, id, key);
  require(cache.purge_prefixes(ids, id) == 1 && !cache.lookup_leaf(ids, id, key) &&
          !cache.leaf_current(lease, ids, id, key), "purged leaf cannot be resurrected");
  require(cache.admit_leaf(snapshot, leaf), "leaf re-admission");
  lease = cache.lookup_leaf(ids, id, key);
  require(cache.admit(make({9})) && !cache.leaf_current(lease, ids, id, key), "pressure invalidates a held lease");
}

void test_fair_eviction_policy_selection() {
  constexpr const char* key = "STRIX_PREFIX_CACHE_FAIR_EVICT";
  const char* prev_raw = strix::envcfg::lookup_unrecorded(key);
  const bool had_prev = prev_raw != nullptr;
  const std::string prev_val = prev_raw ? prev_raw : "";
  const auto set_env = [&](const char* value) {
#ifdef _WIN32
    require(_putenv_s(key, value ? value : "") == 0, "set env failed");
#else
    require((value ? ::setenv(key, value, 1) : ::unsetenv(key)) == 0, "set env failed");
#endif
  };
  struct EnvGuard {
    std::function<void()> restore;
    ~EnvGuard() { restore(); }
  } guard{[&] { set_env(had_prev ? prev_val.c_str() : nullptr); }};

  set_env(nullptr);
  require(make_cache_owner(1024)->policy().retention == strix::PrefixCacheRetention::lru,
          "default owner retention is LRU");
  require(PrefixCache(Policy{}).owner()->policy().retention == strix::PrefixCacheRetention::lru,
          "default PrefixCache owner retention is LRU");

  Policy fair_policy;
  fair_policy.eviction = EvictionPolicy::fair;
  require(PrefixCache(fair_policy).owner()->policy().retention == strix::PrefixCacheRetention::fair,
          "Policy EvictionPolicy::fair selects fair retention");
  require(make_cache_owner(1024, nullptr, strix::PrefixCacheRetention::fair)->policy().retention ==
              strix::PrefixCacheRetention::fair,
          "explicit make_cache_owner fair retention");

  set_env("1");
  require(make_cache_owner(1024)->policy().retention == strix::PrefixCacheRetention::fair,
          "STRIX_PREFIX_CACHE_FAIR_EVICT=1 selects fair retention");
  require(PrefixCache(Policy{}).owner()->policy().retention == strix::PrefixCacheRetention::fair,
          "PrefixCache honors STRIX_PREFIX_CACHE_FAIR_EVICT=1");

  set_env("false");
  require(make_cache_owner(1024)->policy().retention == strix::PrefixCacheRetention::lru,
          "STRIX_PREFIX_CACHE_FAIR_EVICT=false selects LRU");

  set_env("maybe");
  bool rejected = false;
  try {
    (void)make_cache_owner(1024);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "invalid STRIX_PREFIX_CACHE_FAIR_EVICT rejected strictly");

  // Scoped PrefixCache under EvictionPolicy::fair:
  // 1) Frequently reused hot entry survives over cold one-shot scans (unlike pure LRU).
  set_env(nullptr);
  {
    const Identity id{"model", "profile", "state-v1", 2};
    Policy p{true, true, false, 3, 100000, EvictionPolicy::fair};
    PrefixCache fair_cache(p);
    require(fair_cache.admit(make({1, 2}, 100)), "admit hot root");
    for (int i = 0; i < 6; ++i) {
      std::uint32_t probe[]{1, 2, 99};
      require(bool(fair_cache.lookup(probe, id)), "hot root lookup increments reuse");
    }
    // Admit two cold one-shot entries so the hot root becomes the oldest (LRU front).
    require(fair_cache.admit(make({3, 4}, 100)) && fair_cache.admit(make({5, 6}, 100)), "fill cache with cold entries");
    // Admit a fourth entry: LRU would evict hot root {1,2}, fair must evict cold {3,4} instead!
    require(fair_cache.admit(make({7, 8}, 100)), "admit fourth entry under fair pressure");
    std::uint32_t hot_probe[]{1, 2, 99};
    std::uint32_t cold_probe[]{3, 4, 99};
    require(bool(fair_cache.lookup(hot_probe, id)), "fair eviction preserves frequently-reused scoped entry");
    require(!fair_cache.lookup(cold_probe, id), "fair eviction evicts cold one-shot scoped entry");
  }

  // 2) Scoped PrefixCache under EvictionPolicy::fair is NOT limited by the unscoped 256-entry cap.
  {
    Policy p{true, true, false, 300, 10ULL << 20, EvictionPolicy::fair};
    PrefixCache large_fair(p);
    for (std::uint32_t i = 0; i < 270U; ++i) {
      require(large_fair.admit(make({1000U + i}, 16)), "admit >256 scoped entries under fair policy");
    }
    require(large_fair.size() == 270U, "scoped fair cache respects policy.max_entries beyond 256");
  }

  // 3) EvictionPolicy::fair supports completed_turns (turns_enabled() == true).
  {
    Policy tp;
    tp.completed_turns = true;
    tp.max_entries = 4;
    tp.max_bytes = 65536;
    tp.eviction = EvictionPolicy::fair;
    PrefixCache fair_turns(tp);
    require(fair_turns.turns_enabled(), "EvictionPolicy::fair enables completed turns");

    Policy fifo_tp = tp;
    fifo_tp.eviction = EvictionPolicy::fifo;
    require(!PrefixCache(fifo_tp).turns_enabled(), "EvictionPolicy::fifo still disables completed turns");
  }
}

void test_find_longest_prefix_positional_kv() {
  const Identity id{"model", "profile", "state-v1", 2};
  PrefixCache cache(Policy{true, true, false, 8, 4096, EvictionPolicy::lru});

  auto pos = make({1, 2, 3, 4}, 10);
  pos->positional_kv_truncatable = true;
  require(cache.admit(pos), "admit positional-KV snapshot");

  std::uint32_t diverging[]{1, 2, 3, 9};
  require(!cache.lookup(diverging, id), "exact lookup rejects diverging tail");
  auto no_trunc = cache.find_longest_prefix(diverging, id, false);
  require(!no_trunc.snapshot && no_trunc.matched_tokens == 0 && !no_trunc.truncated,
          "find_longest_prefix defaults to exact match only");

  auto trunc_hit = cache.find_longest_prefix(diverging, id, true);
  require(trunc_hit.snapshot && trunc_hit.matched_tokens == 3 && trunc_hit.truncated,
          "positional-KV entry hits longest common prefix when last token diverges");

  // Non-truncatable (hybrid/recurrent GDN/conv) entry must NEVER be truncated.
  auto hybrid = make({10, 20, 30, 40}, 20);
  require(!hybrid->positional_kv_truncatable, "snapshots default to non-truncatable");
  require(cache.admit(hybrid), "admit non-truncatable hybrid snapshot");
  // Mutating caller's snapshot after admission must not affect frozen cache state.
  hybrid->positional_kv_truncatable = true;

  std::uint32_t hybrid_diverge[]{10, 20, 30, 99};
  auto hybrid_miss = cache.find_longest_prefix(hybrid_diverge, id, true);
  require(!hybrid_miss.snapshot && hybrid_miss.matched_tokens == 0 && !hybrid_miss.truncated,
          "non-truncatable hybrid entry rejected on partial match even when truncation allowed");

  std::uint32_t hybrid_exact[]{10, 20, 30, 40, 50};
  auto hybrid_hit = cache.find_longest_prefix(hybrid_exact, id, true);
  require(hybrid_hit.snapshot && hybrid_hit.matched_tokens == 4 && !hybrid_hit.truncated,
          "non-truncatable hybrid entry still matches exact full prefix");

  // Mixed cache: shorter exact match + longer hybrid entry -> falls back to exact match.
  PrefixCache mixed(Policy{true, true, false, 8, 4096, EvictionPolicy::lru});
  require(mixed.admit(make({1, 2}, 30)) && mixed.admit(make({1, 2, 3, 4}, 31)), "mixed setup");
  auto mixed_hit = mixed.find_longest_prefix(diverging, id, true);
  require(mixed_hit.snapshot && mixed_hit.matched_tokens == 2 && !mixed_hit.truncated,
          "mixed cache returns shorter exact entry rather than truncating hybrid entry");

  // Tie-break: exact match of length 3 beats truncated positional match of length 3.
  require(cache.admit(make({1, 2, 3}, 40)), "admit exact length-3 entry");
  auto tie_hit = cache.find_longest_prefix(diverging, id, true);
  require(tie_hit.snapshot && tie_hit.matched_tokens == 3 && !tie_hit.truncated &&
              tie_hit.snapshot->state.tokens.size() == 3,
          "exact match preferred over truncated match of equal length");

  // leave_one_token boundary respects truncatability.
  PrefixCache leave_one(Policy{true, true, true, 8, 4096, EvictionPolicy::lru});
  auto pos_full = make({1, 2, 3, 4}, 50);
  pos_full->positional_kv_truncatable = true;
  require(leave_one.admit(pos_full) && leave_one.admit(make({5, 6, 7, 8}, 51)), "leave-one setup");
  std::uint32_t full_pos_prompt[]{1, 2, 3, 4};
  require(!leave_one.find_longest_prefix(full_pos_prompt, id, false).snapshot,
          "leave-one without truncation rejects equal-length positional entry");
  auto pos_cut = leave_one.find_longest_prefix(full_pos_prompt, id, true);
  require(pos_cut.snapshot && pos_cut.matched_tokens == 3 && pos_cut.truncated,
          "leave-one with truncation trims positional entry by one token");
  std::uint32_t full_hybrid_prompt[]{5, 6, 7, 8};
  require(!leave_one.find_longest_prefix(full_hybrid_prompt, id, true).snapshot,
          "leave-one with truncation still rejects non-truncatable entry");
}
}
int main() {
  test_complete_leaf();
  test_fair_eviction_policy_selection();
  test_find_longest_prefix_positional_kv();
  PrefixCache cache(Policy{true,true,false,4,1000,EvictionPolicy::lru});
  auto short_meta = make({1,2});
  auto long_meta = make({1,2,3,4});
  require(cache.admit(short_meta) && cache.admit(long_meta), "admission");
  short_meta->state.tokens[0] = 99;
  short_meta->identity.model = "mutated";
  std::uint32_t prompt[]{1,2,3,9};
  auto hit = cache.lookup(prompt, {"model","profile","state-v1",2});
  require(hit && hit->state.tokens.size() == 2, "longest safe matching candidate");
  require(hit->state.tokens[0] == 1, "metadata frozen at admission");
  require(!cache.lookup(prompt, {"model","profile","state-v2",2}), "format identity");
  require(!cache.lookup(prompt, {"model","profile","state-v1",1}), "topology identity");
  require(!cache.lookup(prompt, {"","profile","state-v1",2}), "unknown identity");
  auto held = hit;
  auto invalid = make({8});
  invalid->state.pending = 7;
  require(!cache.admit(invalid), "pending snapshot refusal");
  invalid = make({8});
  invalid->recurrent_frontier = 0;
  require(!cache.admit(invalid), "recurrent mismatch refusal");
  invalid = make({8});
  invalid->state.ranks[1].owner.reset();
  require(!cache.admit(invalid), "null rank refusal");
  require(held->state.tokens[0] == 1 && *static_cast<const int*>(held->state.ranks[0].owner.get()) == 1,
          "lookup ownership survives metadata mutation");

  PrefixCache lru(Policy{true,true,false,2,1000,EvictionPolicy::lru});
  require(lru.admit(make({1})) && lru.admit(make({2})), "lru setup");
  std::uint32_t one[]{1};
  require(bool(lru.lookup(one,{"model","profile","state-v1",2})), "touch LRU entry");
  require(lru.admit(make({3})), "LRU admission");
  std::uint32_t two[]{2};
  require(!lru.lookup(two,{"model","profile","state-v1",2}), "LRU eviction");
  require(bool(lru.lookup(one,{"model","profile","state-v1",2})), "LRU retained touched");

  PrefixCache fifo(Policy{true,true,false,2,1000,EvictionPolicy::fifo});
  require(fifo.admit(make({1})) && fifo.admit(make({2})), "fifo setup");
  require(bool(fifo.lookup(one,{"model","profile","state-v1",2})), "FIFO read");
  require(fifo.admit(make({3})), "FIFO admission");
  require(!fifo.lookup(one,{"model","profile","state-v1",2}) &&
          bool(fifo.lookup(two,{"model","profile","state-v1",2})), "FIFO oldest eviction");

  PrefixCache bounded(Policy{true,true,false,2,40,EvictionPolicy::lru});
  require(bounded.admit(make({5})), "bounded setup");
  std::uint32_t five[]{5};
  auto before = bounded.lookup(five,{"model","profile","state-v1",2});
  require(!bounded.admit(make(std::vector<std::uint32_t>(100,7))), "oversized refusal");
  require(bounded.size() == 1 && before && bounded.bytes() == 13, "refusal preserves existing entry");
  PrefixCache exact(Policy{true,true,true,3,1000,EvictionPolicy::lru});
  require(exact.admit(make({1,2})), "leave-one setup");
  std::uint32_t exact_prompt[]{1,2};
  require(!exact.lookup(exact_prompt,{"model","profile","state-v1",2}), "leave one token boundary");
  require(bool(exact.lookup(prompt,{"model","profile","state-v1",2})), "leave one token hit");
  PrefixCache off(Policy{false,true,false,3,1000,EvictionPolicy::lru});
  PrefixCache no_store(Policy{true,false,false,3,1000,EvictionPolicy::lru});
  require(!off.admit(make({1})) && !no_store.admit(make({1})), "disabled admission");
  require(!off.lookup(prompt,{"model","profile","state-v1",2}), "disabled lookup");

  require(!bounded.admit(make({5},9)) && bounded.bytes() == 13, "default duplicate refusal");
  Policy replacement{true,true,false,2,1000,EvictionPolicy::fifo};
  replacement.replace_duplicates = true;
  PrefixCache refresh(replacement);
  require(refresh.admit(make({1})) && refresh.admit(make({2})), "replacement setup");
  auto larger = make({1},40);
  larger->state.ranks[0].bytes = 20;
  larger->state.bytes = 25;
  require(refresh.admit(larger) && refresh.bytes() == 42 && refresh.size() == 2, "replacement byte accounting");
  larger->state.ranks[0].bytes = 99;
  require(refresh.admit(make({3})), "replacement refresh order");
  require(!refresh.lookup(two,{"model","profile","state-v1",2}), "FIFO replacement refreshes insertion");
  auto refreshed = refresh.lookup(one,{"model","profile","state-v1",2});
  require(refreshed && refreshed->state.bytes == 25 &&
      *static_cast<const int*>(refreshed->state.ranks[0].owner.get()) == 40, "replacement metadata frozen");
  replacement.eviction = EvictionPolicy::lru;
  PrefixCache refresh_lru(replacement);
  require(refresh_lru.admit(make({1})) && refresh_lru.admit(make({2})) &&
      refresh_lru.admit(make({1},7)) && refresh_lru.admit(make({3})), "LRU replacement setup");
  require(!refresh_lru.lookup(two,{"model","profile","state-v1",2}) &&
      bool(refresh_lru.lookup(one,{"model","profile","state-v1",2})), "replacement refreshes LRU");

  Policy oversize{true,true,false,2,10,EvictionPolicy::lru};
  oversize.retain_one_oversize = true;
  PrefixCache sole(oversize);
  require(sole.admit(make({1})) && sole.bytes() == 13 && sole.size() == 1, "sole oversize opt-in");
  require(sole.admit(make({2,3})) && sole.bytes() == 17 && sole.size() == 1, "oversize replaces previous retention");
  auto small = make({4});
  small->state.ranks[0].bytes = small->state.ranks[1].bytes = 1;
  small->state.bytes = 2;
  require(sole.admit(small) && sole.bytes() == 6 && sole.size() == 1, "bounded admission evicts old oversize");
  small->state.pending = 5;
  require(!sole.admit(small), "retention does not weaken safe checkpoints");
  Policy physical_only;physical_only.max_bytes=0;physical_only.retain_one_oversize=true;
  physical_only.replace_duplicates=true;physical_only.charge_token_bytes=false;
  PrefixCache resident(physical_only);
  require(resident.admit(make({1,2,3})) && resident.bytes()==9,"physical-only byte contract and zero-cap sole retention");
  require(resident.admit(make({1,2,3},8)) && resident.size()==1 && resident.bytes()==9,"physical duplicate replacement");
  NamedStateCache named(10,2);
  require(named.put("a",{1,2,3}) && named.put("b",{4,5,6}),"named retention setup");
  named.touch("a");
  require(named.put("c",{7,8,9}) && named.find("a") && !named.find("b") && named.evictions()==1,
          "named retention uses deterministic LRU");
  require(!named.put("a",std::vector<std::uint8_t>(11)) && named.find("a") && named.bytes()==6,
          "oversize refusal preserves the previous named checkpoint");
  require(named.evict_until([](auto n){return n<=3;},"a") && named.find("a") && !named.find("c"),
          "restore peak eviction protects the target checkpoint");
  require(!named.evict_until([](auto){return false;},"a") && named.find("a"),
          "an impossible protected peak fails closed");
  require(named.put("a",{8}) && named.bytes()==1 && named.entries().size()==1,
          "named replacement updates charged bytes");
  NamedStateCache disabled(10,0);
  require(!disabled.put("a",{1}) && disabled.entries().empty(),"zero named entries retains the off policy");
}
