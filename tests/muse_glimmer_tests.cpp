#include "models/muse_glimmer/muse_cohort.hpp"
#include "models/muse_glimmer/reference.hpp"
#include "muse_glimmer_fixture.hpp"
#include "strix/models/muse_glimmer/plan.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#include "strix/weight/formats/packed_four.hpp"
#include "strix/models/muse_glimmer/tp.hpp"
#include "strix/weight/formats/fractional_q4.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>
#ifdef MUSE_MEMORY_PAIR
#include "strix/dist/communicator.hpp"
#else
#include <barrier>
#endif

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

#ifndef MUSE_MEMORY_PAIR
// Host-only builds do not link the HIP communicator.
struct Rendezvous {
    std::barrier<> ready{2};
    std::span<const std::byte> data[2];
};
class Endpoint final : public strix::dist::Transport {
    Rendezvous& shared_;
    unsigned id_;
public:
    Endpoint(Rendezvous& shared, unsigned id) : shared_(shared), id_(id) {}
    void send(std::span<const std::byte>) override { throw std::logic_error("send"); }
    void receive(std::span<std::byte>) override { throw std::logic_error("receive"); }
    std::string name() const override { return "test pair"; }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        shared_.data[id_] = out;
        shared_.ready.arrive_and_wait();
        const auto peer = shared_.data[1-id_];
        require(peer.size() == in.size(),"frame size");
        std::copy(peer.begin(),peer.end(),in.begin());
        shared_.ready.arrive_and_wait();
    }
};
#endif

void loopback() {
#ifdef MUSE_MEMORY_PAIR
    auto links = strix::dist::memory_pair();
#else
    Rendezvous rendezvous;
    auto links = std::make_pair(std::make_unique<Endpoint>(rendezvous,0),std::make_unique<Endpoint>(rendezvous,1));
#endif
    auto rank = [](strix::dist::Transport& link, unsigned id) {
        strix::models::muse_glimmer::RowReduction reduction(link,id);
        std::array<float,6656> local{};
        for (unsigned step = 0; step < 104; ++step) {
            for (unsigned i = 0; i < local.size(); ++i)
                local[i] = static_cast<float>((id + 1) * (step + i));
            reduction.sum(local);
            for (unsigned i = 0; i < local.size(); ++i)
                require(local[i] == static_cast<float>(3 * (step + i)), "pair reduction");
        }
    };
    std::jthread worker(rank, std::ref(*links.second), 1U);
    rank(*links.first, 0U);
}

// Stateful mock BatchOps proving MuseCohortDecoder + FixedKvCohort + CohortDecoder
// matches C=1 solo 128/128 exact IDs per slot at C=2 and C=4 (plain & speculative)
// with zero cross-slot KV contamination.
void check_muse_cohort_exactness() {
    using namespace strix;
    using namespace models::muse_glimmer;
    struct FakeOps final : BatchOps {
        enum : unsigned { kVocab = 1024 };
        bool draft_enabled = false;
        unsigned max_slots_in_step = 0;
        std::vector<std::vector<std::uint32_t>> kv;
        std::vector<std::uint32_t> last_picks;

        static std::uint32_t next_token(std::uint32_t hash, std::uint32_t pos) {
            return ((hash * 2654435761U) ^ (pos * 40503U + 17U)) % kVocab;
        }
        std::uint32_t eval_row(unsigned slot, unsigned pos, std::uint32_t tok) {
            auto& slab = kv.at(slot);
            if (pos >= slab.size()) slab.resize(pos + 1U, 0U);
            slab[pos] = tok;
            std::uint32_t h = 2166136261U;
            for (unsigned p = 0; p <= pos; ++p) h = (h ^ slab[p]) * 16777619U;
            return next_token(h, pos);
        }
        void prepare_slots(unsigned slots, unsigned) override { kv.assign(slots, {}); }
        bool has_drafter() const override { return draft_enabled; }
        unsigned vocab_size() const override { return kVocab; }
        unsigned context_limit() const override { return 4096U; }
        std::uint32_t prefill_slot(unsigned slot, unsigned pos, std::span<const std::uint32_t> tokens) override {
            std::uint32_t pick = 0;
            for (unsigned i = 0; i < tokens.size(); ++i) pick = eval_row(slot, pos + i, tokens[i]);
            last_picks = {pick};
            return pick;
        }
        std::vector<std::uint32_t> batch_step(std::span<const SlotSegment> segments) override {
            max_slots_in_step = std::max<unsigned>(max_slots_in_step, static_cast<unsigned>(segments.size()));
            std::vector<std::uint32_t> out;
            for (const auto& seg : segments)
                for (unsigned j = 0; j < seg.tokens.size(); ++j)
                    out.push_back(eval_row(seg.slot, seg.pos + j, seg.tokens[j]));
            last_picks = out;
            return out;
        }
        std::vector<std::uint32_t> propose_batch(std::span<const SlotProposalInput> slots) override {
            std::vector<std::uint32_t> out;
            out.reserve(slots.size() * 15U);
            for (const auto& s : slots) {
                // Deliberately match the first 3 tokens and diverge on the 4th to exercise partial accept + rollback!
                auto saved = kv.at(s.slot);
                std::uint32_t cur = s.anchor;
                for (unsigned r = 0; r < 15U; ++r) {
                    std::uint32_t pred = eval_row(s.slot, s.pos + r, cur);
                    if (r == 3U) pred = (pred + 1U) % kVocab;
                    out.push_back(pred);
                    cur = pred;
                }
                kv.at(s.slot) = std::move(saved);
            }
            return out;
        }
        void read_logits(unsigned row, std::span<float> out) override {
            std::fill(out.begin(), out.end(), -10.F);
            out[last_picks.at(row)] = 10.F;
        }
    };

    auto run = [](unsigned C, bool draft, const std::vector<std::vector<std::uint32_t>>& prompts,
                  unsigned& max_batch_out) {
        FakeOps ops;
        ops.draft_enabled = draft;
        MuseCohortConfig mcfg{C, 4096U, 16U, draft};
        auto backend = make_muse_cohort(ops, mcfg);
        auto cfg = muse_cohort_config(mcfg, draft);
        serve::CohortDecoder decoder(*backend, cfg);
        std::vector<std::vector<std::uint32_t>> outputs(prompts.size());
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            serve::CohortRequest req;
            req.id = i + 1U;
            req.prompt = prompts[i];
            req.max_tokens = 128U;
            decoder.submit(std::move(req));
        }
        while (!decoder.idle()) {
            decoder.step();
            for (auto& res : decoder.take_finished()) {
                require(res.error.empty(), "cohort request failed");
                require(res.ids.size() == 128U, "cohort generated 128 tokens");
                outputs[res.id - 1U] = std::move(res.ids);
            }
        }
        max_batch_out = ops.max_slots_in_step;
        return outputs;
    };

    const std::vector<std::vector<std::uint32_t>> prompts4 = {
        {11, 22, 33, 44, 55},
        {101, 202, 303, 404, 505, 606, 707},
        {7, 8, 9},
        {900, 800, 700, 600, 500, 400, 300, 200, 100},
    };
    std::vector<std::vector<std::uint32_t>> solo_ref(4);
    for (std::size_t i = 0; i < 4; ++i) {
        unsigned mb = 0;
        solo_ref[i] = run(1U, false, {prompts4[i]}, mb)[0];
    }
    for (bool draft : {false, true}) {
        for (unsigned C : {2U, 4U}) {
            std::vector<std::vector<std::uint32_t>> sub(prompts4.begin(), prompts4.begin() + C);
            unsigned max_batch = 0;
            auto got = run(C, draft, sub, max_batch);
            require(max_batch == C, "shared-weight batch_step must group all C active slots");
            for (unsigned i = 0; i < C; ++i)
                require(got[i] == solo_ref[i], "C=2/C=4 cohort tokens must match C=1 solo 128/128");
        }
    }
    const auto caps = muse_draft_caps_for_tile(8U, 15U, 32U);
    require(caps == std::vector<std::uint32_t>{15, 15, 9, 7, 5, 4, 3, 3},
            "single-tile draft depth cap table mismatch");
}
} // namespace

int main(int argc, char** argv) try {
    using namespace strix;
    using namespace models::muse_glimmer;
    {
        WindowPrices prices{};
        prices.fill(130.);
        prices[1]=100.;
        DraftBudget noise, productive;
        require(!noise.retire(prices,6,1) && noise.retire(prices,6,1),"empty draft guard");
        require(!productive.retire(prices,6,5),"initial savings");
        for (unsigned i=0;i<5;++i)
            require(!productive.retire(prices,6,1),"lost draft savings");
        prices[6]=600.;
        require(productive.retire(prices,6,1),"unprofitable drafting");
    }
    {
        muse_fixture::Fixture fixture;
        auto& checkpoint = fixture.checkpoint;
        require(!checkpoint.open().find("vision"),"vision exclusion");
        auto rejected = [&] {
            try { (void)checkpoint.open(); }
            catch (const std::runtime_error&) { return true; }
            return false;
        };
        checkpoint.specs.front().wire_dtype = "I8";
        require(rejected(),"wrong packed dtype");
        checkpoint.specs.front().wire_dtype = "U8";
        checkpoint.specs.front().extents = {128,2};
        require(rejected(),"wrong packed shape");
        checkpoint.specs.front().extents = {8,32};
        std::filesystem::resize_file(fixture.dir/"a.safetensors",32);
        require(rejected(),"truncated shard");
    }
    for (auto role : {Projection::query,Projection::key,Projection::value,Projection::attention_gate,
                      Projection::output,Projection::gate,Projection::up,Projection::down}) {
        const auto a = partition(role,0);
        const auto b = partition(role,1);
        require(a.columns % 256 == 0 && b.column % 256 == 0,"TP group boundary");
        require(a.reduce ? b.column == a.columns : b.row == a.rows,"TP ranges");
    }
    constexpr float magnitudes[]{0,.5F,1,1.5F,2,3,4,6};
    for (unsigned byte = 0; byte < 256; ++byte) {
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned q = j ? byte / 16 : byte % 16;
            require(weight::nibble(byte,j) == q,"packing");
            const auto v = weight::nvfp4_weight(q,0x40,0.25F);
            const float ref = (q >= 8 ? -0.5F : 0.5F) * magnitudes[q % 8];
            require(std::bit_cast<unsigned>(v) == std::bit_cast<unsigned>(ref),"fp4");
            require(weight::fractional_q4(q,-7.25F,.125F) ==
                    (static_cast<float>(q) - 7.25F) / 8,"q4");
        }
    }
    require(weight::fractional_q4(1,.00390625F,1) == 1,"bf16 tie");
    {
        PackedSelector selector;
        for (unsigned i=0;i<selector.ids.size();++i) selector.ids[i]=255-i;
        for (unsigned i=0;i<16;++i) selector.edges[256+i*16+i]=100.F;
        std::array<spec::DraftFeatures,2> features{};
        selector.forecast(features,{});
        require(features[0].confidence==0.0625 && features[1].confidence>0.99,"selector forecasts");
        const auto rng=spec::ExactCounter({41,1,0});
        const auto chain=selector.propose(12,2,TokenSamplingPolicy{1.F},rng);
        require(chain.q.size()==2 && chain.q[0].support().size()==16 &&
                chain.q[0].mass(255)==spec::ExactDistribution::denominator/16 &&
                chain.tokens[1]+16==chain.tokens[0] &&
                chain.q[1].mass(chain.tokens[1])==spec::ExactDistribution::denominator,
                "sampled predecessor must choose its own conditional row");
        const auto greedy=selector.propose(12,2,{},rng);
        require(greedy.tokens==std::vector<unsigned>{255,239},"greedy selector path");
        std::array<float,37> flat{};
        const auto law=head_law(flat,{},TokenSamplingPolicy{1.F});
        require(law.support().size()==37,"full target support");
        bool fallback=false;
        for (unsigned i=0;i<256;++i) {
            const auto full=select_bonus(law,rng.key,i,false);
            require(full==select_bonus(law,rng.key,i,true),"deferred bonus identity");
            fallback|=full>=16;
        }
        require(fallback,"exercise bonus beyond first sixteen ids");
    }
    std::array<std::uint32_t,15> draft{};
    std::array<std::uint32_t,16> target{};
    require(spec::greedy_verified_rows(draft,target,16) == 16,"bonus");
    target[7] = 4;
    require(spec::greedy_verified_rows(draft,target,16) == 8,"correction");
    const auto tools = serve::parse_json(R"([{"function":{"name":"f","parameters":{"properties":{"n":{"type":"integer"}}}}}])");
    const auto turn = parse_turn(" to=self<|message|>private<|eom|><|start|>assistant to=user<|message|>ok<|eot|>",tools);
    require(turn.content == "ok" && turn.reasoning == "private" && turn.reasoning_complete,"channels");
    const std::string call = " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n"
                             "<atem:parameter name=\"n\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    require(parse_turn(call,tools).unfinished_call && parse_turn(call,tools).tool_calls.size() == 0,"open call");
    require(parse_turn(call+"<|eot|>",tools).tool_calls.dump() == R"([{"name":"f","arguments":{"n":2}}])","typed call");
    // A verification block crossing slot 2047 must restore evicted rows,
    // including both sides of the wrap, for every possible acceptance count.
    for (unsigned window : {2048U,0U}) for (unsigned kept=1; kept<=16; ++kept) {
        ReferenceCache cache;
        cache.width = 1;
        constexpr unsigned start = 2043;
        cache.prepare(window,start,1);
        for (unsigned i=0; i<start; ++i) {
            cache.keys[i] = static_cast<float>(i+1);
            cache.values[i] = -cache.keys[i];
        }
        auto expected = cache;
        cache.prepare(window,start+16,16);
        expected.prepare(window,start+kept,kept);
        for (unsigned i=0; i<16; ++i) {
            unsigned slot = window ? (start+i)%window : start+i;
            cache.keys[slot] = static_cast<float>(3000+i);
            cache.values[slot] = -cache.keys[slot];
            if (i<kept) {
                expected.keys[slot] = cache.keys[slot];
                expected.values[slot] = cache.values[slot];
            }
        }
        cache.rollback(window,start,kept,16);
        require(cache.keys==expected.keys && cache.values==expected.values,"speculative KV rollback");
    }
    for (const Layer layer : {Layer{2048,500000},Layer{0,0}}) {
        std::vector<float> q(4096), k(256), v(256), gate(4096), output(4096);
        std::vector<float> keys(2049 * 256), values(keys.size());
        q[0] = 1;
        values[0] = 4098;
        v[128] = 4096;
        auto original = q;
        layer.reference_row(2048,q,k,v,gate,keys,values,output);
        for (unsigned rank=0; rank<2; ++rank) {
            std::vector<float> local_keys(2049*128), local_values(local_keys.size()), part(2048);
            if (!rank) local_values[0] = 4098;
            layer.reference_row(2048,std::span<float>(original).subspan(rank*2048,2048),
                std::span<float>(k).subspan(rank*128,128),std::span<float>(v).subspan(rank*128,128),
                std::span<float>(gate).subspan(rank*2048,2048),local_keys,local_values,part);
            require(std::equal(part.begin(),part.end(),output.begin()+rank*2048),"TP2 GQA");
        }
        require(output[0] == (layer.window ? 0.F : 1.F),"ring eviction");
        require(output[2048] == (layer.window ? 1.F : 2048.F/2049.F),"GQA second group");
        require(layer.window ? q[64] != 0 : (q[64] == 0 && q[0] == 1),"split-half rotation");
    }
    require(gated(4,0) == 2,"gate");
    loopback();
    check_muse_cohort_exactness();
    std::array<float,32> group{};
    auto kv = weight::FractionalKV::encode(group);
    require(kv.scale == 1 && kv.decode(31) == 0,"zero group");
    group.fill(-3.75F);
    kv = weight::FractionalKV::encode(group);
    require(kv.decode(0) == -3.75F && kv.decode(31) == -3.75F,"constant group");
    for (unsigned i = 0; i < 32; ++i) group[i] = static_cast<float>(i%16) - 7.25F;
    kv = weight::FractionalKV::encode(group);
    for (unsigned i = 0; i < 32; ++i) require(kv.decode(i) == group[i],"fractional KV");
    const std::array<float,5> input{-127,-1.5F,.5F,2.5F,127};
    std::array<std::int8_t,5> codes{};
    require(weight::dynamic_int8(input,codes) == 1 &&
            codes == std::array<std::int8_t,5>{-127,-2,0,2,127},"A8 ties");
    if (argc == 2) for (bool nv : {false,true}) {
        const auto dir = std::filesystem::path(argv[1]) /
            (nv ? "Muse-Glimmer-1.5-30B-NVFP4" : "Muse-Glimmer-1.5-30B-INT4");
        const auto bpe = tokenizer(dir);
        const std::string prompt = "<|begin_of_text|>Hello 12345<|eot|>";
        const auto ids = bpe->encode(prompt);
        require(ids.front() == 200000 && ids.back() == 200008 && bpe->decode(ids) == prompt,"BPE");
        const auto plan = inspect(dir);
        require(plan.nvfp4 == nv && plan.tensors.size() == (nv ? 1619U : 1463U),"inventory");
        std::set<std::string> files;
        for (const auto& entry : plan.tensors) files.insert(entry.second);
        require(files.size() == (nv ? 4U : 3U),"text shards");
        require(plan.layers[2].first_key(2048) == 1 && plan.layers[3].first_key(2048) == 0 &&
                plan.layers[3].theta == 0,"mask");
        require(std::abs(plan.logit(100) - 20 * std::tanh(5 / std::sqrt(26.0))) < 1e-5,"cap");
        for (const auto& cp : {target_checkpoint(dir,plan),draft_checkpoint(dir.string()+"-assistant",nv)}) {
            require(cp.specs.size() == cp.files.size(),"wire schema size");
            std::uint64_t total = 0;
            unsigned singleton = 0;
            for (const auto& spec : cp.specs) {
                require(cp.files.contains(spec.name),"schema role");
                auto bytes = weight::safetensors_dtype_bytes(spec.wire_dtype);
                for (auto extent : spec.extents) bytes *= extent;
                total += bytes;
                if (spec.wire_dtype=="F32" && spec.extents.size()==1) ++singleton;
            }
            if (cp.directory==dir) {
                require(total==(nv ? 15670316280ULL : 14364686336ULL),"text payload size");
                require(singleton==(nv ? 262U : 0U),"W4A16 global scale rank");
            } else require(singleton==0,"draft global scale rank");
            if (std::ranges::all_of(cp.files,[&](const auto& f) {
                return std::filesystem::is_regular_file(cp.directory/f.second);
            })) (void)cp.open();
        }
        const auto d = assistant(dir.string() + "-assistant",nv);
        require(d.block == 16 && d.softcap == 0,"draft");
        std::cout << dir << " text tensors " << plan.tensors.size() << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
