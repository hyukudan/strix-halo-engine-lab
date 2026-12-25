#include "strix/profile/multi_device.hpp"
#include "strix/device/topology.hpp"
#include "strix/pair/link_flags.hpp"
#include "strix/pair/partition_spec.hpp"
#include "strix/core/loop_spec.hpp"
#include "strix/pair/placement_inputs.hpp"
#include "strix/pair/stage_map_policy.hpp"
#include "strix/weight_archive.hpp"
#include "strix/weight_pack.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <variant>

namespace strix::profile::multi_device {
namespace {
using model_description::Value;
using serve::Json;

[[noreturn]] void refuse(const std::string& message) { throw std::invalid_argument("multi_device: " + message); }

const Value::Table& table(const Value& v, std::string_view path) {
    if (const auto* t = std::get_if<Value::Table>(&v.data)) return *t;
    refuse(std::string(path) + " must be a table");
}

const std::string& text(const Value& v, std::string_view path) {
    const auto* s = std::get_if<std::string>(&v.data);
    if (!s || s->empty()) refuse(std::string(path) + " must be a nonempty string");
    return *s;
}

std::int64_t integer(const Value& v, const std::string& path, std::int64_t lo, std::int64_t hi) {
    const auto* i = std::get_if<std::int64_t>(&v.data);
    if (!i || *i < lo || *i > hi)
        refuse(path + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return *i;
}

const std::string& one_of(const Value& v, std::string_view path, std::initializer_list<std::string_view> allowed) {
    const auto& s = text(v, path);
    if (std::ranges::find(allowed, std::string_view(s)) == allowed.end()) {
        std::string list;
        for (auto w : allowed) list += (list.empty() ? "" : ", ") + std::string(w);
        refuse(std::string(path) + " must be one of: " + list + " (got '" + s + "')");
    }
    return s;
}

std::vector<std::string> words(const Value& v, const std::string& path) {
    const auto* a = std::get_if<Value::Array>(&v.data);
    if (!a || a->empty()) refuse(path + " must be a nonempty array of strings");
    std::vector<std::string> out;
    for (const auto& item : *a) {
        out.push_back(text(item, path));
        if (std::ranges::count(out, out.back()) > 1) refuse(path + " repeats '" + out.back() + "'");
    }
    return out;
}

Json value_json(const Value& v) {
    return std::visit([](const auto& field) -> Json {
        using T = std::decay_t<decltype(field)>;
        if constexpr (std::is_same_v<T, Value::Array>) {
            Json array = Json::array();
            for (const auto& child : field) array.push(value_json(child));
            return array;
        } else if constexpr (std::is_same_v<T, Value::Table>) {
            Json object = Json::object();
            for (const auto& [key, child] : field) object.set(key, value_json(child));
            return object;
        } else {
            return Json(field);
        }
    }, v.data);
}

// "auto" or a positive integer (rows, cut layer).
void auto_or_count(const Value& v, const std::string& path) {
    if (std::holds_alternative<std::int64_t>(v.data)) (void)integer(v, path, 1, std::numeric_limits<std::int32_t>::max());
    else (void)text(v, path);   // "auto" or a validated map spelling owned by the binding route
}

const std::initializer_list<std::string_view> kWires{"reference", "bf16-exact", "fp16", "fp8-e4m3-g64-v1"};

int tier_rank(Name tier) noexcept { return tier == Name::turbo ? 2 : tier == Name::fast ? 1 : 0; }

Name parse_min_tier(const Value& v, const std::string& path) {
    const auto& s = one_of(v, path, {"exact", "fast", "turbo"});
    return s == "exact" ? Name::standard : s == "fast" ? Name::fast : Name::turbo;
}

Form form_word(const Value& v, const std::string& path) {
    const auto& s = text(v, path);
    const auto form = parse_form(s);
    if (!form) refuse(path + " names an unknown form '" + s +
                      "' (single, replica, layers, tensor, speculation, hybrid_ep_tp, rotated, grouped, rows, prefill_decode, ring)");
    return *form;
}

FormSpec parse_form_spec(Form form, const Value& v, const std::string& path) {
    FormSpec spec;
    spec.form = form;
    spec.ranks = form == Form::single ? 1 : 2;
    std::optional<std::size_t> declared_shares;
    for (const auto& [key, item] : table(v, path)) {
        const auto at = path + "." + key;
        const auto allowed = [&](std::initializer_list<Form> forms) {
            if (std::ranges::find(forms, form) == forms.end()) refuse("unknown key " + at);
        };
        if (key == "ranks") {
            allowed({Form::replica, Form::layers, Form::tensor, Form::speculation, Form::hybrid_ep_tp, Form::prefill_decode, Form::ring});
            spec.ranks = static_cast<std::uint32_t>(integer(item, at, 2, 64));
        } else if (key == "objective") {
            allowed({Form::replica});
            (void)one_of(item, at, {"throughput", "latency"});
        } else if (key == "axis") {
            allowed({Form::layers});
            (void)one_of(item, at, {"layer", "visit"});
        } else if (key == "cut" ) {
            allowed({Form::layers});
            auto_or_count(item, at);
        } else if (key == "cuts") {
            allowed({Form::layers});
            const auto* cuts = std::get_if<Value::Array>(&item.data);
            if (!cuts || cuts->empty() || cuts->size() >= 64) refuse(at + " requires 1..63 cuts");
            std::int64_t previous = 0;
            for (const auto& cut : *cuts) {
                previous = integer(cut, at, previous + 1, std::numeric_limits<std::uint32_t>::max());
                spec.cuts.push_back(static_cast<std::uint32_t>(previous));
            }
        } else if (key == "window_rows" || key == "rows_per_message") {
            allowed(key == "window_rows" ? std::initializer_list<Form>{Form::layers, Form::ring}
                                         : std::initializer_list<Form>{Form::tensor, Form::speculation, Form::hybrid_ep_tp});
            auto_or_count(item, at);
        } else if (key == "components") {
            allowed({Form::layers, Form::tensor, Form::hybrid_ep_tp});
            for (const auto& c : words(item, at))
                if (c != "trunk" && c != "attention" && c != "ffn" && c != "moe" && c != "head" && c != "drafter")
                    refuse(at + " has unknown component '" + c + "'");
        } else if (key == "state") {
            allowed({Form::layers});
            (void)one_of(item, at, {"relay-if-needed", "stage-owned"});
        } else if (key == "stages") {
            allowed({Form::tensor, Form::hybrid_ep_tp});
            (void)text(item, at);
        } else if (key == "expert_partition") {
            allowed({Form::tensor, Form::hybrid_ep_tp});
            const auto& mode = one_of(item, at, {"intermediate", "expert_ids", "slots"});
            if (form == Form::hybrid_ep_tp && mode != "expert_ids") refuse(at + " must be expert_ids for hybrid_ep_tp");
        } else if (key == "expert_schedule") {
            allowed({Form::hybrid_ep_tp});
            (void)one_of(item, at, {"route-balanced"});
            spec.expert_schedule = ExpertSchedule::route_balanced;
        } else if (key == "expert_shares") {
            allowed({Form::tensor, Form::hybrid_ep_tp});
            if (const auto* list = std::get_if<Value::Array>(&item.data)) {
                double sum = 0;
                for (const auto& share : *list) {
                    const auto* d = std::get_if<double>(&share.data);
                    if (!d || *d <= 0) refuse(at + " must be \"auto\" or positive fractions");
                    sum += *d;
                }
                if (list->size() < 2 || sum < 0.999 || sum > 1.001) refuse(at + " fractions must sum to 1");
                declared_shares = list->size();
            // "auto": the binding's own split. "rank-speed" (shares proportional to the ranks' measured speeds,
            // pair::rank_speed_shares over a pair::RankSpeedCalibration) is planner data that no engine binds yet:
            // it is refused by name, so a model that declares it does not silently run the "auto" split.
            } else if (text(item, at) == "rank-speed")
                refuse(at + " = \"rank-speed\" is not executed by any engine yet; declare \"auto\" or one fraction per rank");
            else if (text(item, at) != "auto")
                refuse(at + " must be \"auto\" or an array of fractions");
        } else if (key == "wire") {
            allowed({Form::layers, Form::tensor, Form::speculation, Form::hybrid_ep_tp, Form::prefill_decode, Form::ring});
            spec.wire = one_of(item, at, kWires);
        } else if (key == "draft_placement") {
            allowed({Form::tensor, Form::speculation, Form::hybrid_ep_tp});
            spec.draft_placement = one_of(item, at, {"none", "leader", "split"});
        } else if (key == "draft_rank") {
            allowed({Form::tensor, Form::speculation, Form::hybrid_ep_tp});
            spec.draft_rank = static_cast<std::uint32_t>(integer(item, at, 0, 63));
        } else {
            refuse("unknown key " + at);
        }
        spec.fields.emplace(key, value_json(item));
    }
    if (!spec.cuts.empty()) {
        if (spec.fields.contains("cut")) refuse(path + " cannot set both cut and cuts");
        const auto stages = static_cast<std::uint32_t>(spec.cuts.size() + 1);
        if (spec.fields.contains("ranks") && spec.ranks != stages) refuse(path + ".cuts must contain ranks - 1 boundaries");
        spec.ranks = stages;
    }
    // Asymmetric shares name every rank: a short list would leave a rank without experts.
    if (declared_shares && *declared_shares != spec.ranks)
        refuse(path + ".expert_shares needs one fraction per rank (" + std::to_string(spec.ranks) + ")");
    if (spec.expert_schedule == ExpertSchedule::route_balanced &&
        (spec.ranks != 2 || spec.wire != "reference" || !spec.fields.contains("expert_partition")))
        refuse(path + ".expert_schedule needs two ranks, expert_ids and the reference wire");
    if (form == Form::prefill_decode && (spec.ranks != 2 || spec.wire != "reference"))
        refuse(path + " requires two ranks and the reference wire");
    if (spec.draft_rank >= spec.ranks) refuse(path + ".draft_rank must name one of the form's ranks");
    if (spec.form == Form::speculation && spec.draft_placement == "none")
        refuse(path + ".draft_placement must be leader or split for the speculation form");
    return spec;
}

Regime parse_regime(const std::string& name, const Value& v, const std::string& path) {
    Regime r;
    r.name = name;
    for (const auto& [key, item] : table(v, path)) {
        const auto at = path + "." + key;
        constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
        if (key == "phase") {
            const auto& p = one_of(item, at, {"request", "prefill", "decode"});
            r.phase = p == "request" ? Phase::request : p == "prefill" ? Phase::prefill : Phase::decode;
        } else if (key == "ranks") r.ranks = static_cast<std::uint32_t>(integer(item, at, 2, 64));
        else if (key == "min_prompt_rows") r.min_prompt_rows = static_cast<std::uint64_t>(integer(item, at, 0, kMax));
        else if (key == "max_prompt_rows") r.max_prompt_rows = static_cast<std::uint64_t>(integer(item, at, 0, kMax));
        else if (key == "min_context_tokens") r.min_context_tokens = static_cast<std::uint64_t>(integer(item, at, 1, kMax));
        else if (key == "max_context_tokens") r.max_context_tokens = static_cast<std::uint64_t>(integer(item, at, 1, kMax));
        else if (key == "min_ready_requests") r.min_ready_requests = static_cast<std::uint64_t>(integer(item, at, 1, kMax));
        else if (key == "max_ready_requests") r.max_ready_requests = static_cast<std::uint64_t>(integer(item, at, 1, kMax));
        else if (key == "min_tier") r.min_tier = parse_min_tier(item, at);
        else if (key == "prefer") {
            for (const auto& w : words(item, at)) {
                const auto form = parse_form(w);
                if (!form) refuse(at + " names an unknown form '" + w + "'");
                r.prefer.push_back(*form);
            }
        } else if (key == "wire") r.wire = one_of(item, at, kWires);
        else if (key == "lever") r.lever = text(item, at);
        else if (key == "enabled" || key == "measured") {
            const auto* b = std::get_if<bool>(&item.data);
            if (!b) refuse(at + " must be a boolean");
            (key == "enabled" ? r.enabled : r.measured) = *b;
        } else refuse("unknown key " + at);
    }
    if (r.measured && r.prefer != std::vector{Form::prefill_decode} &&
                      (r.lever.empty() || r.phase != Phase::decode || r.min_tier != Name::fast ||
                       r.prefer != std::vector{Form::tensor}))
        refuse(path + " measured placement needs a FAST decode lever preferring tensor");
    if (r.prefer.empty()) refuse(path + ".prefer is required");
    if (r.min_prompt_rows && r.max_prompt_rows && *r.min_prompt_rows > *r.max_prompt_rows)
        refuse(path + " has min_prompt_rows > max_prompt_rows");
    if (r.min_context_tokens && r.max_context_tokens && *r.min_context_tokens > *r.max_context_tokens)
        refuse(path + " has min_context_tokens > max_context_tokens");
    if (r.min_ready_requests && r.max_ready_requests && *r.min_ready_requests > *r.max_ready_requests)
        refuse(path + " has min_ready_requests > max_ready_requests");
    if (!r.wire.empty() && !exact_wire(r.wire) && r.min_tier == Name::standard)
        refuse(path + ".wire '" + r.wire + "' changes bits: the regime needs min_tier = \"fast\" or \"turbo\"");
    return r;
}

// A regime may name only forms the model declares, and its wire must bind to forms that carry one: a disabled
// regime is data awaiting a receipt, so it obeys the same rules (enabling it changes nothing else).
void validate_regime(const Policy& policy, const Regime& r, const std::string& path) {
    for (auto form : r.prefer) {
        if (!policy.forms.contains(form))
            refuse(path + ".prefer names '" + std::string(form_name(form)) +
                   "', which the model does not declare under multi_device.forms");
        if (form == Form::prefill_decode &&
            (r.prefer.size() != 1U || r.phase != Phase::prefill || !r.measured || r.lever.empty() ||
             r.min_prompt_rows.value_or(0) == 0U || r.min_ready_requests.value_or(0) < 2U ||
             (!r.wire.empty() && r.wire != "reference")))
            refuse(path + " needs a measured prefill regime with a prompt minimum and concurrent requests for prefill_decode");
        const bool carries_wire = form != Form::single && form != Form::replica;
        if (!r.wire.empty() && !carries_wire)
            refuse(path + ".wire '" + r.wire + "' cannot apply to '" + std::string(form_name(form)) +
                   "' (it runs the reference wire): list only layers / tensor / speculation forms, or drop the wire");
        if (r.wire.empty() && carries_wire) {
            const auto& wire = policy.forms.at(form).wire;
            if (!exact_wire(wire) && r.min_tier == Name::standard)
                refuse(path + " prefers '" + std::string(form_name(form)) + "' whose wire '" + wire +
                       "' changes bits: the regime needs min_tier = \"fast\" or \"turbo\"");
        }
    }
}

std::string measured_reference(const Regime& regime, const Query& q) {
    const auto& e = q.execution;
    const auto* r = e.receipt;
    if (!r || r->id.empty() || e.model.empty() || e.pair.empty() || e.link.empty() || e.layout.empty() || e.device.empty() ||
        q.devices != r->ranks || r->ranks != regime.ranks.value_or(2) ||
        !ladder_gain(r->single_speedup, r->noise) || !q.prompt_rows || e.context == 0 || r->lever != regime.lever ||
        r->model != e.model || r->pair != e.pair || r->link != e.link || r->layout != e.layout || r->device != e.device ||
        *q.prompt_rows < r->min_prompt_rows || *q.prompt_rows > r->max_prompt_rows ||
        e.decode_tokens < r->min_decode_tokens || e.decode_tokens > r->max_decode_tokens)
        return {};
    if (regime.prefer.front() == Form::prefill_decode) {
        if (!r->prefill_decode || !q.prefill_decode) return {};
        const auto& band = *r->prefill_decode;
        const auto active = q.prefill_decode->active_decodes;
        if (band.tier != q.tier || e.context < r->min_context || e.context > r->max_context ||
            active == 0U || active < band.min_active_decodes || active > band.max_active_decodes ||
            !std::isfinite(band.ttft_limit_ms) || !(band.p95_ttft_ms > 0 && band.p95_ttft_ms <= band.ttft_limit_ms) ||
            !(band.p99_itl_ratio > 0 && band.p99_itl_ratio <= 1.0) || !ladder_gain(r->speedup, r->noise))
            return {};
        return "prefill-decode@1/" + r->id;
    }
    if (r->prefill_decode) return {};
    LadderArms arms;
    arms.execution = "pair-placement/v1";
    if (r->ranks > 2) arms.execution += "/ranks=" + std::to_string(r->ranks);
    // Length prefixes keep the tuple unambiguous. Reject delimiters reserved by LadderArms::over.
    for (const auto* part : {&e.model, &e.pair, &e.link, &e.layout, &e.device}) {
        if (part->find(';') != std::string::npos) return {};
        arms.execution += "/" + std::to_string(part->size()) + ":" + *part;
    }
    arms.levers = {regime.lever};
    arms.identities = {Identities{{{"layers", "layer-split@1"}, {"tensor", "tensor-decode@1"}}}};
    arms.values[LadderArms::slot(Name::standard)] = {"layers"};
    arms.incumbent[LadderArms::slot(Name::fast)] = {"layers"};
    LadderRow row{};
    row.lever = regime.lever;
    row.value = "tensor";
    row.device = e.device;
    row.min_context = r->min_context;
    row.max_context = r->max_context;
    row.speedup = r->speedup;
    row.noise = r->noise;
    row.receipt = r->id;
    // The receipt measured the declared tensor implementation; a band receipt binds only to that identity.
    row.identity = declared_identity(arms.identities.front(), row.value);
    row.band_bound = true;
    // A deployment receipt is the timing of its own band: both declared edges are its measured points.
    row.band_evidence.timed = {r->min_context, r->max_context};
    const auto reference = arms.over(Name::fast, row.lever, row.value);
    row.over = reference;
    const std::array rows{row};
    const profile::Regime priced{profile::Phase::decode, e.context, 1, e.device, arms.execution};
    return ladder_judge(rows, regime.lever, row.value, Name::fast, priced, reference,
                        "tensor-decode@1").rung == Rung::applies ? reference : std::string{};
}

bool rows_match(const std::optional<std::uint64_t>& value, const std::optional<std::uint64_t>& lo,
                const std::optional<std::uint64_t>& hi) {
    if (!lo && !hi) return true;
    if (!value) return false;
    return (!lo || *value >= *lo) && (!hi || *value <= *hi);
}

// Empty = the form can run for this query; otherwise the reason it cannot.
std::string blocked(const Policy& policy, Form form, const Query& q, std::string_view wire) {
    if (form == Form::single) return {};
    const auto it = policy.forms.find(form);
    if (it == policy.forms.end()) return std::string(form_name(form)) + " is not declared by the model";
    if (it->second.expert_schedule == ExpertSchedule::route_balanced && q.placement != form)
        return std::string(form_name(form)) + " with route-balanced experts needs explicit placement";
    if (q.devices < it->second.ranks)
        return std::string(form_name(form)) + " needs " + std::to_string(it->second.ranks) + " devices, " +
               std::to_string(q.devices) + " available";
    if (form == Form::prefill_decode) {
        if (q.phase == Phase::decode || q.devices != 2U || wire != "reference")
            return "prefill_decode needs a two-device prefill request with the reference wire";
        if (!q.prefill_decode || !q.prefill_decode->compatible_whole_models ||
            !q.prefill_decode->producer_available || !q.prefill_decode->decode_slot_reserved)
            return "prefill_decode needs a bound producer, compatible whole-model state and a reserved decode slot";
    }
    if (!exact_wire(wire) && tier_rank(q.tier) == 0)
        return std::string(form_name(form)) + " wire '" + std::string(wire) + "' changes bits and the tier is exact";
    return {};
}

Decision decided(const Policy& policy, Form form, const Query& q, std::string wire, std::string rule, std::string reason) {
    Decision d;
    d.form = form;
    d.ranks = form == Form::single ? 1 : form == Form::replica ? q.devices : policy.forms.at(form).ranks;
    d.wire = form == Form::single || form == Form::replica ? "reference" : std::move(wire);
    d.expert_schedule = form == Form::single ? ExpertSchedule::incumbent : policy.forms.at(form).expert_schedule;
    d.rule = std::move(rule);
    d.reason = std::move(reason);
    if (form == Form::layers) d.cuts = policy.forms.at(form).cuts;
    return d;
}

std::string form_wire(const Policy& policy, Form form) {
    const auto it = policy.forms.find(form);
    return it == policy.forms.end() ? std::string("reference") : it->second.wire;
}
namespace partition = pair::partition;
namespace place = pair::place;

} // namespace

pair::partition::Cluster partition_cluster(const device::Topology& topology) {
    partition::Cluster cluster;
    for (const auto& node : topology.nodes) {
        const auto available = node.placement_bytes();
        if (!(node.memory_gbytes_ps > 0) || !std::isfinite(node.memory_gbytes_ps) || !available)
            refuse("partition needs memory capacity and bandwidth for rank " + std::to_string(node.rank));
        cluster.rates.push_back(node.memory_gbytes_ps * 1.0e6);
        cluster.memory_bytes.push_back(static_cast<double>(available));
    }
    const auto world = topology.size();
    std::map<std::pair<std::uint32_t, std::uint32_t>, device::DirectLinkCost> edges;
    std::set<std::string_view> ports;
    cluster.link.bytes_per_ms = std::numeric_limits<double>::infinity();
    for (const auto& link : topology.links) {
        if (!(link.gbytes_ps > 0) || !(link.rtt_us > 0))
            refuse("partition needs rate and latency for link " + link.name);
        edges[{link.a, link.b}].add(link.gbytes_ps, link.rtt_us, link.uncertainty);
        cluster.concurrent &= ports.insert(link.port).second;
    }
    for (const auto& [ranks, cost] : edges) {
        if (!(cost.bytes_per_ms() > 0))
            refuse("invalid parallel link cost at rank " + std::to_string(ranks.first));
        cluster.link.bytes_per_ms = std::min(cluster.link.bytes_per_ms, cost.bytes_per_ms());
        cluster.link.latency_ms = std::max(cluster.link.latency_ms, cost.latency_ms());
        cluster.link_rate_uncertainty = std::max(cluster.link_rate_uncertainty, cost.uncertainty);
    }
    if (edges.size() == world * (world - 1U) / 2U) return cluster;
    for (std::uint32_t rank = 1; rank < world; ++rank)
        if (!edges.contains({rank - 1, rank})) refuse("partition needs a line, ring or mesh in rank order");
    if (edges.size() == world - 1U) cluster.graph = partition::Graph::line;
    else if (edges.size() == world && edges.contains({0U, world - 1U})) cluster.graph = partition::Graph::ring;
    else refuse("partition needs a line, ring or mesh in rank order");
    return cluster;
}

namespace {
std::int64_t tensor_layer(std::string_view name) {
    if (name.starts_with("blk.")) return place::block_of(name);
    // Checkpoint tables also use dotted layer paths, with or without a parent module.
    for (const auto key : {std::string_view("layers."), std::string_view("blocks.")}) {
        const auto at = name.find(key);
        if (at == std::string_view::npos || (at && name[at - 1] != '.')) continue;
        const auto suffix = name.substr(at + key.size());
        std::uint32_t layer = 0;
        const auto parsed = std::from_chars(suffix.data(), suffix.data() + suffix.size(), layer);
        if (parsed.ec == std::errc{} && parsed.ptr != suffix.data() + suffix.size() && *parsed.ptr == '.') return layer;
    }
    return -1;
}

place::PartitionRole tensor_role(std::string_view name, std::int64_t layer) {
    using Role = place::PartitionRole;
    const auto has = [&](std::string_view part) { return name.find(part) != std::string_view::npos; };
    if (layer < 0)
        return name.starts_with("output.") || name.starts_with("output_norm.") || has("lm_head.") ? Role::head : Role::resident_only;
    if (has("shared_expert") || has("_shexp")) return Role::shared_expert;
    if (has(".experts.") || has("_exps.")) return Role::experts;
    if (has(".mlp.") || has(".ffn.") || has(".ffn_")) return Role::dense;
    return Role::mixer;
}

partition::Spec price_spec(partition::Spec spec, const std::string& path, const model_description::ModelDescription& description) {
    std::map<std::string, std::uint64_t, std::less<>> bytes;
    if (std::filesystem::path(path).extension() == ".gguf") {
        gguf::Limits limits;
        limits.allow_hyphen_in_keys = true;
        for (const auto& part : weight_pack::gguf_parts(path))
            for (const auto& tensor : gguf::read_file(part, limits).tensors)
                if (!bytes.emplace(tensor.name, tensor.byte_size).second) refuse("duplicate tensor " + tensor.name);
    } else {
        for (const auto& [name, tensor] : weights::load_safetensors(path)) bytes.emplace(name, tensor.size);
    }
    std::vector<place::Record> records;
    records.reserve(bytes.size());
    for (const auto& [name, size] : bytes) {
        const auto tensor = std::string_view(name);
        if (!tensor.starts_with(spec.tensor_prefix)) continue;
        const auto local = tensor.substr(spec.tensor_prefix.size());
        records.push_back({tensor_layer(local), local, static_cast<double>(size)});
    }
    const auto role = [&](std::string_view name, std::int64_t layer) {
        if (layer < 0 && !spec.head_prefix.empty() && name.starts_with(spec.head_prefix)) return place::PartitionRole::head;
        return tensor_role(name, layer);
    };
    const auto loop = spec.native_visits ? std::optional(core::loop_spec(description).native()) : std::nullopt;
    return place::partition_spec(spec, records, role, loop ? &*loop : nullptr);
}

Form profile_form(partition::Form form) {
    switch (form) {
    case partition::Form::single: return Form::single;
    case partition::Form::replica: return Form::replica;
    case partition::Form::layers: return Form::layers;
    case partition::Form::tensor: return Form::tensor;
    case partition::Form::rotated: return Form::rotated;
    case partition::Form::grouped: return Form::grouped;
    case partition::Form::rows: return Form::rows;
    }
    return Form::single;
}

void price_partitions(Decision& decision, const model_description::ModelDescription& description, const Policy& policy,
                      const Query& query) {
    const auto declared = partition::declared_spec(description);
    if (!declared || !query.topology || query.asset.empty()) return;
    auto model = price_spec(*declared, query.asset, description);
    if (const auto* name = description.find("name")) model.name = text(*name, "name");
    const auto cluster = partition_cluster(*query.topology);
    partition::Query pass;
    pass.allow_fast = tier_rank(query.tier) > 0;
    pass.context_rows = query.execution.context;
    if (model.native_visits && pass.context_rows == 0) pass.context_rows = query.prompt_rows.value_or(0);
    if (const auto it = policy.forms.find(Form::layers); it != policy.forms.end()) {
        const auto& layers = it->second;
        if (layers.ranks <= query.devices) pass.layer_cuts = layers.cuts;
        if (const auto state = layers.fields.find("state"); state != layers.fields.end())
            pass.decode_keeps_layers = state->second.as_string() == "stage-owned";
    }
    if (query.ready_requests == 0 || query.ready_requests > std::numeric_limits<std::uint32_t>::max() - query.devices ||
        (query.prompt_rows && (*query.prompt_rows == 0 || *query.prompt_rows >= std::numeric_limits<std::uint32_t>::max())))
        refuse("partition workload outside row or concurrency limits");
    const auto ready = static_cast<std::uint32_t>(query.ready_requests);
    const auto prompt_rows = static_cast<std::uint32_t>(query.prompt_rows.value_or(1));
    const bool prefill_selected = query.phase == Phase::prefill ||
        (model.prefill_chunk_rows != 0 && query.prompt_rows && query.placement == Form::layers && query.phase == Phase::request);
    decision.partitions = Json::array();
    const auto price = [&](partition::Phase phase, std::uint32_t requests, bool active) {
        pass.phase = phase;
        const auto rows = phase == partition::Phase::prefill ? prompt_rows : 1U;
        pass.windows = phase == partition::Phase::prefill && model.prefill_chunk_rows != 0
            ? 1U + (rows - 1U) / model.prefill_chunk_rows : 1U;
        pass.rows = 1U + (rows - 1U) / pass.windows;
        pass.ready_requests = requests;
        pass.require_gain = !(active && (query.placement || !decision.ladder_reference.empty()));
        const auto plans = partition::resolve(model, cluster, pass, query.devices);
        const auto* plan = &plans.chosen;
        const auto preferred = query.placement ? query.placement :
            !decision.ladder_reference.empty() ? std::optional(decision.form) : std::nullopt;
        bool selected_preference = false;
        if (active && preferred) {
            const auto found = std::ranges::find_if(plans.all, [&](const auto& p) { return profile_form(p.form) == *preferred; });
            if (found != plans.all.end()) {
                if (!found->admissible && query.placement) refuse("--placement " + std::string(form_name(*preferred)) + ": " + found->reason);
                if (found->admissible) {
                    plan = &*found;
                    selected_preference = true;
                }
            }
        }
        decision.partitions.push(Json::Object{
            {"phase", phase == partition::Phase::prefill ? "prefill" : "decode"},
            {"rows", static_cast<std::uint64_t>(rows)}, {"ready_requests", static_cast<std::uint64_t>(requests)},
            {"admissible", plan->admissible}, {"line", partition::line(model, *plan)}});
        if (!active || (query.placement && !selected_preference)) return;
        decision.form = profile_form(plan->form);
        decision.ranks = 0;
        for (const auto& group : plan->groups) decision.ranks += static_cast<std::uint32_t>(group.ranks.size());
        decision.cuts.clear();
        if (plan->form == partition::Form::layers || plan->form == partition::Form::rotated)
            for (const auto& group : plan->groups)
                if (group.layer_end < model.layers) decision.cuts.push_back(group.layer_end);
        if (query.placement) {
            decision.rule = "explicit";
            decision.reason = "--placement";
            decision.wire = form_wire(policy, decision.form);
        } else if (!selected_preference) {
            decision.wire = "reference";
            decision.rule = "partition";
            decision.ladder_reference.clear();
            decision.reason = plan->admissible ? "lowest predicted time" : "no admissible partition: " + plan->reason;
        }
        if (!plan->admissible) decision.ranks = 0;
    };
    price(partition::Phase::prefill, 1, prefill_selected);
    for (const auto requests : {1U, 8U, 64U})
        price(partition::Phase::decode, requests, !prefill_selected && requests == ready);
    if (ready != 1 && ready != 8 && ready != 64 && !prefill_selected)
        price(partition::Phase::decode, ready, true);
}

} // namespace

std::string_view form_name(Form form) noexcept {
    switch (form) {
    case Form::single: return "single";
    case Form::replica: return "replica";
    case Form::layers: return "layers";
    case Form::tensor: return "tensor";
    case Form::speculation: return "speculation";
    case Form::hybrid_ep_tp: return "hybrid_ep_tp";
    case Form::rotated: return "rotated";
    case Form::grouped: return "grouped";
    case Form::rows: return "rows";
    case Form::prefill_decode: return "prefill_decode";
    case Form::ring: return "ring";
    }
    return "single";
}

std::optional<Form> parse_form(std::string_view word) noexcept {
    for (auto f : {Form::single, Form::replica, Form::layers, Form::tensor, Form::speculation, Form::hybrid_ep_tp,
                   Form::rotated, Form::grouped, Form::rows, Form::prefill_decode, Form::ring})
        if (form_name(f) == word) return f;
    return std::nullopt;
}

std::string_view phase_name(Phase phase) noexcept {
    return phase == Phase::prefill ? "prefill" : phase == Phase::decode ? "decode" : "request";
}

bool exact_wire(std::string_view wire) noexcept { return wire == "reference" || wire == "bf16-exact"; }

BandReceipt load_band_receipt(const std::string& path) {
    const auto d = model_description::load(path);
    const auto field = [&](const char* key) -> const Value& {
        const auto* value = d.find(key);
        if (!value) refuse(std::string("missing receipt key ") + key);
        return *value;
    };
    const auto& schema = one_of(field("schema"), "schema", {"strix-placement-receipt/v1", "strix-prefill-decode-receipt/v1"});
    const auto word = [&](const char* key) { return text(field(key), key); };
    const auto bound = [&](const char* key) {
        return static_cast<std::uint64_t>(integer(field(key), key, 1, std::numeric_limits<std::int64_t>::max()));
    };
    const auto real = [&](const char* key) {
        const auto& value = field(key);
        if (const auto* v = std::get_if<double>(&value.data)) return *v;
        if (const auto* v = std::get_if<std::int64_t>(&value.data)) return static_cast<double>(*v);
        refuse(std::string(key) + " must be a number");
    };
    BandReceipt r{word("id"), word("model"), word("lever"), word("pair"), word("link"), word("layout"), word("device"),
                  bound("min_context"), bound("max_context"), bound("min_prompt_rows"), bound("max_prompt_rows"),
                  bound("min_decode_tokens"), bound("max_decode_tokens"), real("speedup"), real("single_speedup"), real("noise")};
    if (const auto* ranks = d.find("ranks")) r.ranks = static_cast<std::uint32_t>(integer(*ranks, "ranks", 2, 64));
    (void)one_of(field("verdict"), "verdict", {"identity"});
    if (r.min_context > r.max_context || r.min_prompt_rows > r.max_prompt_rows || r.min_decode_tokens > r.max_decode_tokens ||
        !valid_ladder_measurement(r.speedup, r.noise) || !valid_ladder_measurement(r.single_speedup, r.noise))
        refuse("invalid placement receipt bounds or measurement");
    if (schema == "strix-prefill-decode-receipt/v1") {
        r.prefill_decode = PrefillDecodeBand{parse_min_tier(field("tier"), "tier"), bound("min_active_decodes"),
            bound("max_active_decodes"), real("p95_ttft_ms"), real("ttft_limit_ms"), real("p99_itl_ratio")};
        const auto& band = *r.prefill_decode;
        if (band.min_active_decodes > band.max_active_decodes || !std::isfinite(band.p95_ttft_ms) ||
            !std::isfinite(band.ttft_limit_ms) || !std::isfinite(band.p99_itl_ratio) ||
            band.p95_ttft_ms <= 0 || band.ttft_limit_ms <= 0 || band.p99_itl_ratio <= 0)
            refuse("invalid prefill_decode receipt bounds or measurement");
    }
    return r;
}

Policy parse_policy(const model_description::ModelDescription& description) {
    Policy policy;
    policy.forms.emplace(Form::single, FormSpec{});
    const auto* section = description.find("multi_device");
    if (!section) return policy;
    std::optional<Form> declared_default, declared_fallback;
    std::vector<std::string> order;
    const Value::Table* regimes = nullptr;
    bool placement_keys = false;   // a section that only carries the model's legacy inventory declares no placement policy
    bool stage_map = false;
    for (const auto& [key, item] : table(*section, "multi_device")) {
        const auto at = "multi_device." + key;
        placement_keys |= key != "legacy_env" && key != "partition" && key != "prefill_stage_map";
        if (key == "version") policy.version = integer(item, at, 1, 1);
        else if (key == "default") declared_default = form_word(item, at);
        else if (key == "fallback") declared_fallback = form_word(item, at);
        else if (key == "order") order = words(item, at);
        else if (key == "legacy_env") {
            for (const auto& [env, target] : table(item, at)) {
                const auto path = text(target, at + "." + env);
                if (!env.starts_with("STRIX_") || !path.starts_with("forms."))
                    refuse(at + "." + env + " must map a STRIX_* switch to a forms.* key");
                policy.legacy.push_back({env, path});
            }
            continue;
        }
        else if (key == "forms") {
            for (const auto& [name, spec] : table(item, at)) {
                const auto form = parse_form(name);
                if (!form || *form == Form::single) refuse(at + "." + name + " is not a declarable form");
                policy.forms[*form] = parse_form_spec(*form, spec, at + "." + name);
            }
        } else if (key == "partition") (void)pair::partition::declared_spec(description);
        // Opt-in pair prefill stage map: owned by pair::read_stage_map_policy, which the pair prefill binds. Checked
        // below against the model's declared layer count, so a malformed cost table is refused at inspection.
        else if (key == "prefill_stage_map") stage_map = true;
        else if (key == "regimes") regimes = &table(item, at);
        else refuse("unknown key " + at);
    }
    if (stage_map) {
        const auto* layer_count = description.find("multi_device.partition.layers");
        if (!layer_count) layer_count = description.find("dims.layers");
        // Without a declared layer count the binding route checks the table against the loaded model.
        if (layer_count) {
            const auto layers = integer(*layer_count, "layers", 1, std::numeric_limits<std::uint32_t>::max());
            try {
                (void)pair::read_stage_map_policy(description, static_cast<std::size_t>(layers));
            } catch (const std::invalid_argument& e) {
                const std::string_view what = e.what();
                if (what.starts_with("multi_device: ")) throw;
                refuse("prefill_stage_map: " + std::string(what));
            }
        }
    }
    if (!placement_keys) return policy;
    if (policy.version != 1) refuse("multi_device.version = 1 is required");
    if (const auto it = policy.forms.find(Form::layers); it != policy.forms.end() && !it->second.cuts.empty()) {
        const auto* layer_count = description.find("multi_device.partition.layers");
        if (!layer_count) layer_count = description.find("dims.layers");
        if (layer_count && it->second.cuts.back() >= integer(*layer_count, "layers", 1, std::numeric_limits<std::uint32_t>::max()))
            refuse("multi_device.forms.layers.cuts must be inside the model's layers");
    }
    policy.default_form = declared_default.value_or(Form::single);
    policy.fallback = declared_fallback.value_or(Form::single);
    if (policy.default_form == Form::prefill_decode) refuse("prefill_decode requires a measured regime or explicit placement");
    for (const auto& [form, path] : {std::pair{policy.default_form, "default"}, std::pair{policy.fallback, "fallback"}})
        if (!policy.forms.contains(form)) refuse(std::string("multi_device.") + path + " names an undeclared form");
    if (policy.fallback != Form::single) refuse("multi_device.fallback must be \"single\" (it runs on one device)");
    const std::size_t count = regimes ? regimes->size() : 0;
    if (count > 1 && order.size() != count) refuse("multi_device.order must list every regime exactly once");
    if (count == 1 && order.empty()) order.push_back(regimes->begin()->first);
    if (!regimes && !order.empty()) refuse("multi_device.order without regimes");
    for (const auto& name : order) {
        const auto it = regimes->find(name);
        if (it == regimes->end()) refuse("multi_device.order names an unknown regime '" + name + "'");
        auto regime = parse_regime(name, it->second, "multi_device.regimes." + name);
        validate_regime(policy, regime, "multi_device.regimes." + name);
        policy.regimes.push_back(std::move(regime));
    }
    return policy;
}

Decision select(const Policy& policy, const Query& q) {
    if (q.devices == 0) refuse("--device-count must be at least 1");
    if (q.placement) {
        const auto wire = form_wire(policy, *q.placement);
        if (auto why = blocked(policy, *q.placement, q, wire); !why.empty()) refuse("--placement " + why);
        return decided(policy, *q.placement, q, wire, "explicit", "--placement");
    }
    std::string skipped;
    for (const auto& r : policy.regimes) {
        if (!r.enabled) continue;
        if (r.ranks && q.devices != *r.ranks) continue;
        if (r.phase != Phase::request && r.phase != q.phase) continue;
        if (tier_rank(q.tier) < tier_rank(r.min_tier)) continue;
        if (!rows_match(q.prompt_rows, r.min_prompt_rows, r.max_prompt_rows)) continue;
        if ((r.min_context_tokens || r.max_context_tokens) &&
            (q.execution.context == 0 || !rows_match(q.execution.context, r.min_context_tokens, r.max_context_tokens))) continue;
        if (!rows_match(q.ready_requests, r.min_ready_requests, r.max_ready_requests)) continue;
        const auto reference = r.measured ? measured_reference(r, q) : std::string{};
        if (r.measured && reference.empty()) {
            skipped += (skipped.empty() ? "" : "; ") + std::string("no matching winning band for ") + r.name;
            continue;
        }
        for (auto form : r.prefer) {
            const auto wire = r.wire.empty() ? form_wire(policy, form) : r.wire;
            if (auto why = blocked(policy, form, q, wire); !why.empty()) {
                skipped += (skipped.empty() ? "" : "; ") + why;
                continue;
            }
            auto result = decided(policy, form, q, wire, "regime:" + r.name, skipped.empty() ? "matched" : skipped);
            result.ladder_reference = reference;
            if (r.ranks && *r.ranks > 2 && form == Form::tensor) result.ranks = *r.ranks;
            return result;
        }
    }
    const auto default_wire = form_wire(policy, policy.default_form);
    auto why = blocked(policy, policy.default_form, q, default_wire);
    if (why.empty())
        return decided(policy, policy.default_form, q, default_wire, policy.version ? "default" : "absent",
                       policy.version ? "no regime matched" : "model declares no [multi_device]");
    return decided(policy, policy.fallback, q, form_wire(policy, policy.fallback), "fallback", why);
}

std::vector<LegacyOverride> legacy_overrides(const Policy& policy, const Lookup& env) {
    std::vector<LegacyOverride> out;
    for (const auto& row : policy.legacy)
        if (const char* value = environment(env, row.env.c_str()); value && *value)
            out.push_back({row.env, value, "multi_device." + row.key});
    return out;
}

std::string_view executed_by(Form form) noexcept {
    if (form == Form::prefill_decode) return "prefill_decode";
    return form == Form::single ? "engine" : form == Form::replica ? "router" : "none";
}

void admit(const Decision& d, Executor executor) {
    const auto what = "multi_device form '" + std::string(form_name(d.form)) + "' (" + d.rule + ": " + d.reason + ")";
    if (d.ranks == 0) refuse(what);
    if (executor == Executor::rank_engine) {
        if (d.form == Form::single) return;
        const bool valid_cuts = d.form != Form::layers || d.cuts.empty() || d.cuts.size() + 1U == d.ranks;
        if ((d.form == Form::tensor || d.form == Form::layers || d.form == Form::ring) &&
            d.ranks >= 2U && exact_wire(d.wire) && valid_cuts) return;
        if (d.form == Form::replica)
            throw std::invalid_argument(what + " runs behind strix-router, which holds the endpoints; this launch runs "
                                        "one engine: start each worker with --device-count 1 and strix-router with the "
                                        "worker endpoints");
        if (d.form == Form::prefill_decode)
            throw std::invalid_argument(what + " requires a bound prefill/decode scheduler");
        throw std::invalid_argument(what + " is not executed by this rank engine yet");
    }
    if (executor == Executor::engine) {
        if (d.form == Form::single) return;
        if (d.form == Form::replica)
            throw std::invalid_argument(what + " runs behind strix-router, which holds the endpoints; this launch runs "
                                        "one engine: start each worker with --device-count 1 and strix-router with the "
                                        "worker endpoints");
        if (d.form == Form::prefill_decode)
            throw std::invalid_argument(what + " requires a bound prefill/decode scheduler");
        throw std::invalid_argument(what + " is not executed by any engine yet; a run / serve launch executes single");
    }
    if (executor == Executor::prefill_decode) {
        if (d.form == Form::prefill_decode) return;
        throw std::invalid_argument(what + " is not a prefill_decode placement");
    }
    if (d.form == Form::replica) return;
    throw std::invalid_argument(what + " is not a replica placement; strix-router executes only replica");
}

void configure_topology(Query& query, std::string_view path, std::optional<std::uint32_t> devices,
                        std::string_view rank, std::span<const std::string> arguments) {
    if (path.empty()) {
        const auto flag = std::ranges::find(arguments, "--topology");
        if (flag != arguments.end() && flag + 1 != arguments.end()) path = *(flag + 1);
    }
    const auto configured = path.empty() ? device::read_topology_environment().path : std::string(path);
    if (!configured.empty()) {
        auto topology = device::load_topology(configured);
        if (topology.size() > 2 || query.devices > 2) {
            if (devices && *devices != topology.size()) refuse("--device-count differs from the declared topology");
            query.devices = topology.size();
        }
        query.topology = std::make_shared<device::Topology>(std::move(topology));
        const auto flag = std::ranges::find(arguments, "--rank");
        if (rank.empty() && flag != arguments.end() && flag + 1 != arguments.end()) rank = *(flag + 1);
    }
    if (!rank.empty()) {
        const auto parsed = pair::parse_rank(rank);
        const auto world = query.topology ? query.topology->size() : 2U;
        if (!parsed || static_cast<unsigned>(*parsed) >= world)
            refuse(query.topology ? "--rank outside the declared topology" : "--rank must be 0 or 1 without --topology");
    }
}

Decision resolve(const model_description::ModelDescription& description, const Query& q, const Lookup& env) {
    return resolve(description, parse_policy(description), q, env);
}

Decision resolve(const model_description::ModelDescription& description, const Policy& policy, const Query& q, const Lookup& env) {
    if (q.topology && q.devices > 2 && q.devices != q.topology->size())
        refuse("device count differs from the declared topology");
    const bool priced = q.devices > 2 && q.topology && !q.asset.empty() && description.find("multi_device.partition");
    auto declarative = q;
    if (priced && q.placement && !policy.forms.contains(*q.placement) && *q.placement != Form::speculation && *q.placement != Form::hybrid_ep_tp)
        declarative.placement.reset();
    auto d = select(policy, declarative);
    if (priced) price_partitions(d, description, policy, q);
    else if (q.devices > 2 && description.find("multi_device.partition")) {
        d.partitions = Json::Object{{"status", "unpriced"}, {"reason", "partition predictions require a topology and tensor table"}};
    }
    d.legacy = legacy_overrides(policy, env);
    return d;
}

PlacementVote placement_vote(const Decision& decision) {
    if (decision.ranks <= 2 && decision.partitions.is_null()) return placement_vote(decision.form, decision.ladder_reference);
    auto layout = decision.ladder_reference + "/" + std::to_string(decision.ranks) + "/" + decision.wire;
    for (const auto cut : decision.cuts) layout += "/" + std::to_string(cut);
    if (!decision.partitions.is_null()) layout += "/" + decision.partitions.dump();
    return placement_vote(decision.form, layout);
}

void agree_placement(const PlacementVote& mine, std::uint32_t rank, std::uint32_t world, const dist::PeerExchange& exchange) {
    if (world == 2 && rank < world) {
        agree_placement(mine, [&](auto out, auto in) { exchange(1U - rank, out, in); });
        return;
    }
    std::vector<PlacementVote> all(world);
    dist::all_gather(rank, world, std::as_bytes(std::span(&mine, 1)), std::as_writable_bytes(std::span(all)), exchange);
    for (std::uint32_t peer = 0; peer < world; ++peer) {
        if (peer == rank) continue;
        try {
            agree_placement(mine, [&](auto, auto in) {
                std::ranges::copy(std::as_bytes(std::span(&all[peer], 1)), in.begin());
            });
        } catch (const std::runtime_error& e) {
            throw std::runtime_error("rank " + std::to_string(peer) + ": " + e.what());
        }
    }
}

serve::Json Decision::json(const Policy& policy, const Query& q) const {
    Json declared = Json::array();
    for (const auto& entry : policy.forms) declared.push(form_name(entry.first));
    Json out = Json::Object{{"version", policy.version}, {"form", form_name(form)},
        {"ranks", static_cast<std::int64_t>(ranks)}, {"devices", static_cast<std::int64_t>(q.devices)},
        {"phase", phase_name(q.phase)}, {"wire", wire},
        {"wire_status", exact_wire(wire) ? "exact" : "report-only: changes bits and no executor resolves a qualified lever yet"}, {"rule", rule}, {"reason", reason}, {"declared", declared},
        {"executed_by", ranks == 0 ? "none" : q.rank_executor && q.devices == 2 && (form == Form::layers || form == Form::tensor || form == Form::ring)
            ? "engine" : executed_by(form)}};
    if (!q.execution.pair.empty())
        out.set("execution", Json::Object{{"model", q.execution.model}, {"pair", q.execution.pair}, {"link", q.execution.link},
            {"layout", q.execution.layout}, {"device", q.execution.device}, {"context", q.execution.context}, {"decode_tokens", q.execution.decode_tokens}});
    if (!ladder_reference.empty()) out.set("ladder_reference", ladder_reference);
    if (!partitions.is_null()) out.set("partitions", partitions);
    if (!cuts.empty() && q.devices > 2) {
        Json boundaries = Json::array();
        for (const auto cut : cuts) boundaries.push(static_cast<std::uint64_t>(cut));
        out.set("cuts", std::move(boundaries));
    }
    if (const auto it = policy.forms.find(form); it != policy.forms.end() && !it->second.fields.empty()) {
        // The form block is the form's declared defaults; a regime's wire replaces the form's, so the effective wire
        // is reported once (top-level `wire`) and `settings.wire` agrees with it; the declared one stays visible.
        Json fields = Json::object();
        for (const auto& [key, value] : it->second.fields) fields.set(key, value);
        if (it->second.fields.contains("wire") && it->second.wire != wire) {
            fields.set("wire", wire);
            fields.set("declared_wire", it->second.wire);
        }
        out.set("settings", std::move(fields));
    }
    Json legacy_json = Json::array();
    for (const auto& o : legacy)
        legacy_json.push(Json::Object{{"env", o.env}, {"value", o.value}, {"read_by", "engine"}});
    out.set("legacy_env", std::move(legacy_json));
    return out;
}

} // namespace strix::profile::multi_device
