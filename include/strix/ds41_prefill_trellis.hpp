#pragma once
// Trellis dense sites in the deepseek41 device prefill (ds41-trellis-k5-v1 / mixB, opt-in): the prefill reads the batch
// forward's prepared trellis sites for the dense linears they replace (q_a, kv, q_b, o_a, o_b, the shared expert and
// the vocabulary head), with the same library calls per row as the batch steps (enqueue_trellis_linear: chunks of the
// site's R class), and the batch forward then never loads the Q8_0 copies of the tensors whose every reader is a
// trellis site. Without this binding both copies stay resident (the Q8_0 one for the prefill): the double residency.
//
// STRIX_DS41_TRELLIS_PREFILL=1 (default off; read once): bind. It is a draft binding: the trellis route's prefill
// changes its numerical identity (trellis products instead of Q8_0 x A8), so it stays opt-in until its compiler,
// native execution, model fidelity and complete-workload gates pass. Unset or =0: every path keeps its bits and memory.
//
// This header is host-only: the replacement rule below is what the batch forward's load and its host-side sizing
// (file_form_weight_sizes, footprints) and the prefill's own load all consult, so the three cannot disagree.
#include "strix/ds41_layer.hpp"

#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::ds41 {

struct TrellisSite;
class TrellisContext;

// The trellis sites of one layer's attention projections on this rank, in the batch forward's order: q_b row slices
// (heads), o_a groups, o_b column slices (K halves, summed slice 0 then slice 1).
struct PrefillTrellisLayer {
    std::vector<const TrellisSite*> q_b, o_a, o_b;
};

// The batch forward's prepared sites the device prefill binds (not owned: the batch forward outlives the prefill).
// A host-only statement (context nullptr, no sites) carries just `replaced`: the deployment's sizing of the prefill's
// own weights (DevicePrefill::owned_weight_bytes) before anything is loaded.
struct PrefillTrellis {
    TrellisContext* context = nullptr;  // reserve() for the prefill's stream (per-stream workspaces)
    std::set<std::string> replaced;     // tensors with no Q8_0 copy on this rank: the prefill neither loads nor reads them
    std::map<std::string, const TrellisSite*> whole;  // q_a, kv, shared gate / up / down (whole tensors)
    std::vector<PrefillTrellisLayer> attn;            // indexed by layer; empty entries: Q8_0
    std::vector<std::pair<VocabSlice, const TrellisSite*>> head;  // this rank's head row slices
    [[nodiscard]] const TrellisSite* site(const std::string& name) const {
        const auto it = whole.find(name);
        return it == whole.end() ? nullptr : it->second;
    }
    [[nodiscard]] const PrefillTrellisLayer* layer(std::size_t l) const {
        return l < attn.size() && (!attn[l].q_b.empty() || !attn[l].o_a.empty() || !attn[l].o_b.empty()) ? &attn[l] : nullptr;
    }
};

// STRIX_DS41_TRELLIS_PREFILL (default off; read once).
[[nodiscard]] bool trellis_prefill_enabled() noexcept;

// The conditions under which a tensor's Q8_0 copy is replaced on this rank.
struct TrellisReplaceRule {
    bool binding = false;         // STRIX_DS41_TRELLIS_PREFILL=1 and a trellis pack (STRIX_DS41_TRELLIS / _MIX)
    bool dense_full = false;      // trellis_dense_full_enabled(): q_a / kv run on the pack
    bool shexp_tp = false;        // STRIX_DS41_SHEXP_TP=1: the shared expert is sliced, the prefill keeps Q8_0
    bool all_attention = false;   // no tensor-parallel attention: every q_b / o_b slice is prepared on this rank
    bool hybrid_head = false;     // a rot-lut hybrid head owns output.weight's role
    bool overlay = false;         // a weights overlay may pack any site: keep every Q8_0 copy
};

// Whether `name`'s Q8_0 copy need not be resident: every reader (batch forward and bound prefill) is a trellis site.
// class_enabled(name): trellis_class_enabled for the run's STRIX_DS41_TRELLIS_SITES. The indexer's own q_b (F16) is
// never a trellis site.
template <class ClassEnabled>
[[nodiscard]] bool trellis_replaces_q8(std::string_view name, const TrellisReplaceRule& rule, ClassEnabled&& class_enabled) {
    if (!rule.binding || rule.overlay || name.find("indexer.") != std::string_view::npos) return false;
    const auto ends = [&](std::string_view suffix) { return name.ends_with(suffix); };
    bool site = false;
    if (ends("attn_q_a.weight") || ends("attn_kv.weight")) site = rule.dense_full;
    else if (ends("ffn_gate_shexp.weight") || ends("ffn_up_shexp.weight") || ends("ffn_down_shexp.weight")) site = !rule.shexp_tp;
    else if (ends("attn_q_b.weight") || ends("attn_output_a.weight") || ends("attn_output_b.weight")) site = rule.all_attention;
    else if (name == "output.weight") site = !rule.hybrid_head;
    return site && class_enabled(std::string(name));
}

}  // namespace strix::ds41
