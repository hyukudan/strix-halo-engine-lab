#include "strix/weight/admission.hpp"
#include "strix/weight/gguf_metadata.hpp"
#include "strix/weight/tensor_access.hpp"
#include "strix/weight/formats/microscaled_matrix.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include "strix/weight/registry.hpp"
#include "strix/ds41_native_fp8.hpp"
#include "strix/vision/gguf_weights.hpp"
#include "gemma4/model/model.hpp"
#include "h3/block/safetensors.hpp"
#include <cstring>
#include <span>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace strix::weight;
namespace {
void check(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
void u64(std::vector<Byte>& b,std::uint64_t n,unsigned width=8){for(unsigned i=0;i<width;++i)b.push_back(Byte((n>>(8*i))&255));}
void text(std::vector<Byte>& b,std::string_view s){u64(b,s.size());for(auto c:s)b.push_back(Byte(c));}
std::vector<Byte> safe(std::string header,std::size_t payload){std::vector<Byte> b;u64(b,header.size());for(char c:header)b.push_back(Byte(c));for(std::size_t i=0;i<payload;++i)b.push_back(Byte(i&255));return b;}
void metadata_fields_test() {
    strix::gguf::FileInfo file;
    auto& arch = file.metadata.emplace_back();
    arch.key = "general.architecture";
    arch.string_value = "fixture";
    auto& field = file.metadata.emplace_back();
    field.key = "dimension";
    const GgufMetadata fields{file};
    check(fields.architecture_is("fixture") && !fields.architecture_is("fixture2") &&
          !fields.text("absent") && !fields.unsigned_value("general.architecture"), "GGUF metadata types");
    field.signed_value = 7;
    check(!gguf_u32(&field) && gguf_number(&field) == 7.0 && !fields.unsigned_value(field.key),
          "signed metadata is numeric only on opted-in fields");
    field.signed_value.reset();
    field.unsigned_value = 0;
    check(gguf_u32(&field) == 0U && !gguf_u32(&field, 1U) && !fields.real(field.key),
          "zero admission depends on the field");
    field.unsigned_value = 2;
    check(!gguf_u32(&field, 0U, 1U) && gguf_u32(&field, 1U) == 2U, "field-specific maximum");
    field.unsigned_value = UINT32_MAX;
    check(gguf_u32(&field) == UINT32_MAX, "maximum unsigned dimension");
    ++*field.unsigned_value;
    check(!gguf_u32(&field) && !gguf_u32(nullptr) && !gguf_number(nullptr), "missing or oversized dimension");
}

void tensor_access_test() {
    auto wire = safe(R"({
        "fp32":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},
        "codes":{"dtype":"F8_E4M3","shape":[1,1,32],"data_offsets":[8,40]},
        "scales":{"dtype":"U8","shape":[1,1,1],"data_offsets":[40,41]},
        "skip.image":{"dtype":"BF16","shape":[1],"data_offsets":[41,43]},
        "bf16":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}
    })", 43);
    const std::array scalars{Byte{0x80}, Byte{0x3f}, Byte{0x00}, Byte{0x80},
                            Byte{0x00}, Byte{0x00}, Byte{0x60}, Byte{0x40}};
    std::ranges::copy(scalars, wire.end() - 43);

    TensorIndex index;
    check(bool(index_safetensors(memory_source(wire), index)), "index sliced tensor fixture");
    const std::array specs{TensorSpec{"fp32", "F32", {1}}, TensorSpec{"bf16", "BF16", {2}},
                           TensorSpec{"codes", "F8_E4M3", {1, 1, 32}}, TensorSpec{"scales", "U8", {1, 1, 1}}};
    const TensorSchema schema{Container::safetensors, "safetensors@1", specs, "skip."};
    TensorSchemaSummary summary;
    check(bool(validate_tensor_schema(index, schema, summary)) && summary.tensors == 4 &&
          summary.ignored_tensors == 1 && summary.bytes == 41, "admit exact tensor schema");
    auto bad = index;
    bad.tensors.front().wire_dtype = "unexpected";
    check(validate_tensor_schema(bad, schema, summary).code == Error::unknown_format && summary.bytes == 41,
          "a dtype mismatch must not publish a partial summary");
    bad = index;
    bad.tensors.front().extents.push_back(1);
    check(validate_tensor_schema(bad, schema, summary).code == Error::unsupported_shape && summary.bytes == 41,
          "an extra axis must fail even when the element count matches");

    constexpr std::string_view manifest = R"({"metadata":{"total_size":43},"weight_map":{
        "fp32":"single.safetensors","bf16":"single.safetensors","codes":"single.safetensors",
        "scales":"single.safetensors","skip.image":"single.safetensors"}})";
    check(bool(validate_safetensors_shard_manifest(index, manifest, "single.safetensors")), "verify shard manifest");
    auto duplicate = index;
    duplicate.tensors[1] = duplicate.tensors[0];
    check(!validate_safetensors_shard_manifest(duplicate, manifest, "single.safetensors"),
          "manifest coverage requires distinct names");

    TensorLookup lookup;
    check(bool(lookup.bind(index, schema)) && !lookup.find("skip.image"), "bind only the declared tensor namespace");
    check(!lookup.bind(std::move(duplicate), schema) && lookup.find("fp32"), "failed admission preserves lookup");
    std::array<float, 1> scalar{};
    check(bool(lookup.read_floats("bf16", scalar, 1)) && std::bit_cast<std::uint32_t>(scalar[0]) == 0x80000000U,
          "partial BF16 read preserves negative zero");
    check(bool(lookup.read_floats("fp32", scalar)) && scalar[0] == 3.5F, "F32 read preserves file bits");
    check(lookup.read_floats("codes", scalar).code == Error::unknown_format &&
          lookup.read_floats("bf16", scalar, 2).code == Error::unsupported_shape,
          "plain read rejects wrong dtype and bounds");

    using namespace microscaled;
    ExpertSlabView slab{MatrixFormat::mxfp8, RowOrder::contiguous, 1, 1, 32, {}, {}, {}, {}};
    const ExpertSlabNames names{"codes", "scales", {}, {}};
    check(bool(slab.bind_sources(lookup, names)) && slab.codes.range.bytes == 32, "bind named packed slab");
    check(!slab.bind_sources(lookup, {"codes", "missing", {}, {}}) && slab.block_scales.range.bytes == 1,
          "failed slab binding preserves source slices");
    auto wrong_geometry = slab;
    wrong_geometry.columns = 64;
    check(wrong_geometry.bind_sources(lookup, names).code == Error::malformed,
          "named slab binding checks slice sizes against geometry");
}
}
static void dequantized_matrix_test() {
    using Tile = BlockScaledE4M3<2, 32, float>;
    constexpr std::size_t rows = 3, columns = 64;
    std::vector<std::uint8_t> fp8(rows * columns), packed(rows * columns / 2U), exps(rows * columns / 32U);
    for (std::size_t i = 0; i < fp8.size(); ++i) fp8[i] = static_cast<std::uint8_t>((i * 7U) % 120U);
    for (std::size_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<std::uint8_t>(i * 37U);
    for (std::size_t i = 0; i < exps.size(); ++i) exps[i] = static_cast<std::uint8_t>(120U + i);
    const std::vector<float> tile_scales{0.5F, 2.0F, 1.0F, 0.25F};
    std::vector<float> expected(rows * columns), whole(rows * columns), split(rows * columns);
    const Tile tile(fp8, tile_scales, rows, columns);
    for (std::size_t row = 0; row < rows; ++row) tile.decode_row(row, std::span(expected).subspan(row * columns, columns));
    microscaled::dequantize_fp8_block_matrix<Tile>(fp8, tile_scales, rows, columns, whole, microscaled::run_whole_matrix);
    microscaled::dequantize_fp8_block_matrix<Tile>(fp8, tile_scales, rows, columns, split, [](std::size_t count, const auto& work) {
        for (std::size_t row = count; row-- > 0;) work(row, row + 1U);
    });
    check(whole == expected && split == expected, "FP8 block matrix dequantization matches the row decoder");
    for (std::size_t row = 0; row < rows; ++row)
        microscaled::decode_mxfp4_row_table(std::span(packed).subspan(row * columns / 2U, columns / 2U),
                                            std::span(exps).subspan(row * 2U, 2U),
                                            std::span(expected).subspan(row * columns, columns));
    microscaled::dequantize_mxfp4_matrix(packed, exps, rows, columns, whole, {true}, microscaled::run_whole_matrix);
    check(whole == expected, "MXFP4 matrix dequantization matches the row decoder");
    microscaled::dequantize_mxfp4_matrix(packed, exps, rows, columns, whole, {}, microscaled::run_whole_matrix);
    for (std::size_t row = 0; row < rows; ++row)
        microscaled::decode_mxfp4_row(std::span(packed).subspan(row * columns / 2U, columns / 2U),
                                      std::span(exps).subspan(row * 2U, 2U),
                                      std::span(expected).subspan(row * columns, columns));
    check(whole == expected, "default MXFP4 decoder");
    bool refused = false;
    try { microscaled::dequantize_mxfp4_matrix(packed, exps, rows, 48, whole, {}, microscaled::run_whole_matrix); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused, "mismatched MXFP4 geometry is refused");
}
// Read the actual GGUF index so the binder sees the raw spellings, before
// any family loader renames them. The generic maps are first-match ordered.
struct RoleCase { const char* name; Role role; };

static TensorIndex role_index(std::span<const RoleCase> cases) {
    std::vector<Byte> gg;
    for (const char c : std::string_view("GGUF")) gg.push_back(Byte(c));
    u64(gg, 3, 4);
    u64(gg, std::size(cases));
    u64(gg, 0);
    std::uint64_t offset = 0;
    for (const auto& item : cases) {
        const bool expert = item.role == Role::expert_gate;
        text(gg, item.name);
        u64(gg, expert ? 3U : 2U, 4);
        u64(gg, 8);
        u64(gg, 2);
        if (expert) u64(gg, 3);
        u64(gg, 0, 4); // F32
        u64(gg, offset);
        offset += expert ? 192U : 64U;
    }
    while (gg.size() % 32U) gg.push_back(Byte{0});
    gg.resize(gg.size() + static_cast<std::size_t>(offset));
    TensorIndex index;
    check(bool(index_gguf(memory_source(gg), index)), "ordered role GGUF");
    return index;
}

static void ordered_roles() {
    constexpr RoleCase cases[] = {
        {"blk.0.attn_output.weight", Role::attention_o},
        {"output.weight", Role::head},
        {"lm_head.weight", Role::head},
        {"token_embd.weight", Role::embedding},
        {"blk.2.attn_q_norm.weight", Role::norm},
        {"blk.3.attn_k.weight", Role::attention_k},
        {"blk.4.attn_v.weight", Role::attention_v},
        {"blk.5.o_proj.weight", Role::attention_o},
        {"model.down_proj.bias", Role::bias},
        {"model.down_proj.weight", Role::dense_down},
        {"draft.1.attn_output.weight", Role::attention_o},
        {"blk.0.ffn_gate_inp.weight", Role::router},
        {"blk.0.ffn_gate_exps.weight", Role::expert_gate},
        {"unknown.weight", Role::dense_up},  // legacy fallback
    };
    const auto index = role_index(cases);
    const auto verify = [&](auto bind) {
        WeightMap map;
        check(bool(bind(index, map)) && map.size() == std::size(cases), "ordered role admission");
        for (std::size_t i = 0; i < map.size(); ++i) {
            const auto& binding = map[i].binding;
            check(binding.tensor == index.tensors[i].id && binding.role == cases[i].role &&
                  binding.expert_axis == (cases[i].role == Role::expert_gate ? 0U : UINT32_MAX), cases[i].name);
        }
    };
    for (auto bind : {bind_ds41, bind_gemma4, bind_glm, bind_minimax, bind_h3, bind_vision}) verify(bind);
    verify([](const TensorIndex& tensors, WeightMap& map) { return bind_qwen(tensors, map); });

    // Prefix exceptions and the vision fallback must not leak into other schemas.
    constexpr RoleCase special[] = {
        {"embed.weight", Role::embedding}, {"adaln_t_table", Role::lookup_row}, {"rope.inv_freq", Role::auxiliary},
        {"blk.1.ssm_a", Role::auxiliary}, {"blk.1.ssm_d", Role::auxiliary}, {"blk.1.ssm_a.extra", Role::dense_up}
    };
    const auto aliases = role_index(special);
    WeightMap map;
    check(bool(bind_h3(aliases, map)) && map.size() == 3 && map[0].binding.role == Role::dense_up &&
          map[1].binding.role == Role::lookup_row && map[2].binding.role == Role::auxiliary, "H3 standalone roles");
    map.clear();
    check(bool(bind_qwen(aliases, map)) && map.size() == 3 && map[0].binding.role == Role::embedding &&
          map[1].binding.tensor == aliases.tensors[3].id && map[1].binding.role == Role::auxiliary &&
          map[2].binding.tensor == aliases.tensors[4].id && map[2].binding.role == Role::auxiliary, "Qwen exact SSM suffixes");
    map.clear();
    check(bool(bind_vision(aliases, map)) && map.size() == std::size(special) &&
          map[0].binding.role == Role::embedding && map[1].binding.role == Role::dense_up, "vision fallback");
    for (auto bind : {bind_ds41, bind_gemma4, bind_glm, bind_minimax}) {
        map.clear();
        check(bool(bind(aliases, map)) && map.size() == 1 && map[0].binding.role == Role::embedding,
              "family inherited a standalone alias");
    }
}

bool wfmt_readers_test() try {
    metadata_fields_test();
    ordered_roles();
    tensor_access_test();
    dequantized_matrix_test();
    std::vector<Byte> gg;for(char c:std::string("GGUF"))gg.push_back(Byte(c));u64(gg,3,4);u64(gg,2);u64(gg,0);
    for(unsigned type:{1U,8U}){text(gg,type==1?"a.weight":"b.weight");u64(gg,2,4);u64(gg,32);u64(gg,2);u64(gg,type,4);u64(gg,type==1?0:128);}
    while(gg.size()%32)gg.push_back(Byte{0});const auto payload=gg.size();for(unsigned i=0;i<196;++i)gg.push_back(Byte(i&255));
    auto source=memory_source(gg,"mixed.gguf");TensorIndex index;check(bool(index_gguf(source,index)),"mixed GGUF index");
    check(index.tensors.size()==2 && index.tensors[0].wire_type==1 && index.tensors[1].wire_type==8,"mixed wire identities preserved");
    check(index.tensors[0].shape.rank==2 && index.tensors[0].shape.dims[0]==2 && index.tensors[0].shape.dims[1]==32,"canonical logical axes");
    check(index.tensors[1].payload.range.offset==payload+128 && index.tensors[1].payload.range.bytes==68,"GGUF exact byte range");
    auto retained=index.tensors[1].payload;index={};source.reset();std::array<Byte,68> bytes{};check(bool(read_slice(retained,bytes)),"source survives index destruction");
    check(std::equal(bytes.begin(),bytes.end(),gg.data()+payload+128),"GGUF payload unchanged");
    WeightMap vision_owned;
    {
        auto vision_source=memory_source(gg);auto vision_stream=source_stream(vision_source);auto info=strix::gguf::read(*vision_stream,gg.size());
        auto malformed=info;malformed.tensors[0].dimensions={1,1,1,2,32};TensorIndex impossible;
        const auto rank_status=index_gguf(malformed,vision_source,impossible);check(!rank_status && rank_status.code==Error::unsupported_shape,"externally supplied GGUF rank is bounded before copying axes");
        bool rank_refused=false;try{strix::vision::GgufWeights bad(malformed,gg);(void)bad.tensor("a.weight");}catch(const std::invalid_argument&){rank_refused=true;}check(rank_refused,"vision rejects over-rank external metadata before indexing fixed axes");
        strix::vision::GgufWeights legacy_vision(std::move(info),std::move(gg));const auto tensor=legacy_vision.tensor("a.weight");
        check(tensor.rows==2 && tensor.cols==32,"vision legacy shape unchanged");
        check(std::memcmp(tensor.data,legacy_vision.bytes().data()+payload,128)==0,"vision legacy operand bytes unchanged");
        vision_owned=legacy_vision.weight_map();check(vision_owned.size()==1,"vision requested tensor enters common admission");
        bool unsupported=false;try{(void)legacy_vision.tensor("b.weight");}catch(const std::invalid_argument&){unsupported=true;}check(unsupported,"vision unsupported quant remains rejected");
    }
    std::array<Byte,128> vision_bytes{};check(bool(read_slice(vision_owned[0].weight.payload,vision_bytes)),"vision common map retains memory after legacy source destruction");
    auto wire=safe(R"({"a.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"aux":{"dtype":"I64","shape":[1],"data_offsets":[8,16]}})",16);
    TensorIndex st;check(bool(index_safetensors(memory_source(wire,"sub-a/model.safetensors"),st)),"safetensors typed index");check(st.tensors.size()==2 && st.tensors[1].wire_dtype=="I64","typed dtype preserved");
    auto same=memory_source(wire,"sub-b/model.safetensors");TensorIndex other;check(bool(index_safetensors(same,other)),"other shard");check(st.tensors[0].id!=other.tensors[0].id,"same-basename relative shard paths remain distinct");
    TensorIndex copied;check(bool(index_safetensors(memory_source(wire,"sub-a/model.safetensors"),copied)),"copied source index");
    check(copied.tensors[0].id==st.tensors[0].id,"deployment copies preserve stable tensor identity");
    auto bad=wire;bad.pop_back();TensorIndex untouched;untouched.schema="unchanged";check(!index_safetensors(memory_source(bad),untouched),"truncation rejected");check(untouched.schema=="unchanged","failure does not publish partial index");
    check(!index_safetensors(memory_source(safe(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})",8)),other),"duplicate name rejected");
    check(!index_safetensors(memory_source(safe(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",4)),other),"overlap rejected");
    check(!index_safetensors(memory_source(safe(R"({"a":{"dtype":"F32","shape":[9223372036854775807,4],"data_offsets":[0,4]}})",4)),other),"shape overflow rejected");
    check(!index_safetensors(memory_source(safe(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})",8)),other),"unclaimed hole rejected");
    {
        // A rank-5 tensor (Conv3d patch embedding of a vision tower) must not fail the index; it is kept opaque.
        auto rank5=safe(R"({"vision_tower.patch_embedding.weight":{"dtype":"BF16","shape":[2,3,2,1,1],"data_offsets":[0,24]},"model.layers.0.mlp.down_proj.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[24,32]}})",32);
        TensorIndex r5;check(bool(index_safetensors(memory_source(rank5,"model-vision.safetensors"),r5)),"rank-5 safetensors indexed");
        check(r5.tensors.size()==2,"rank-5 index census");
        const auto& v=r5.tensors[0].name.starts_with("vision")?r5.tensors[0]:r5.tensors[1];
        const auto& d=r5.tensors[0].name.starts_with("vision")?r5.tensors[1]:r5.tensors[0];
        check(v.opaque() && v.shape.rank==0 && v.extents==std::vector<std::uint64_t>({2,3,2,1,1}),"rank-5 tensor opaque with full extents");
        check(v.wire_dtype=="BF16" && v.payload.range.bytes==24,"opaque tensor keeps dtype and byte range");
        check(!d.opaque() && d.shape.rank==2 && d.shape.dims[0]==2 && d.shape.dims[1]==2 && d.extents==std::vector<std::uint64_t>({2,2}),"viewable tensor shape unchanged");
        WeightMap mm;check(bool(bind_minimax(r5,mm)) && mm.size()==1,"family binding skips the opaque tensor and admits the rest");
        TensorBinding b{};b.tensor=v.id;b.role=Role::embedding;b.expert_axis=UINT32_MAX;b.admitted_formats={{"plain.bf16",1}};
        WeightMap direct;const auto status=admit(builtin_registry(),{&r5,{&b,1},{}},direct);
        check(!status && status.code==Error::unsupported_shape,"explicit view of an opaque tensor rejected per tensor");
        {
            // File-backed legacy tables (shared archive used by Gemma / Qwen vision, H3) keep the full rank-5 extents.
            const auto dir=std::filesystem::temp_directory_path()/("wfmt-rank5-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            std::filesystem::create_directory(dir);const auto file=dir/"model.safetensors";
            struct Gone{std::filesystem::path p;~Gone(){std::error_code ec;std::filesystem::remove(p,ec);std::filesystem::remove(p.parent_path(),ec);}} gone{file};
            {std::ofstream f(file,std::ios::binary);f.write(reinterpret_cast<const char*>(rank5.data()),std::streamsize(rank5.size()));}
            {
                auto archive=strix::gemma4::read_safetensors(file);check(archive.tensors.size()==2,"rank-5 archive census");
                const auto& t=archive.tensors[0].name.starts_with("vision")?archive.tensors[0]:archive.tensors[1];
                check(t.shape==std::vector<std::uint64_t>({2,3,2,1,1}) && t.bytes==24,"archive keeps rank-5 extents");
                strix::h3::block::SafeTensors h3(file.string());const auto& h=h3.at("vision_tower.patch_embedding.weight");
                check(h.shape==std::vector<std::int64_t>({2,3,2,1,1}),"H3 table keeps rank-5 extents");
            }
        }
        std::string ones;for(unsigned k=0;k<256;++k)ones+=k?",1":"1";
        check(!index_safetensors(memory_source(safe(R"({"a":{"dtype":"F32","shape":[)"+ones+R"(],"data_offsets":[0,4]}})",4)),other),"absurd rank rejected");
    }
    check(!index_pack(memory_source(wire),other),"unverified pack schema rejected");
    auto packed=safe(R"({"__metadata__":{"strix.weight.schema":"exl3.mul1.tiles16@1"},"x":{"dtype":"I16","shape":[1],"data_offsets":[0,2]}})",2);
    check(bool(index_pack(memory_source(packed),other)) && other.container==Container::pack,"declared pack indexed without advertising compute");
    // The existing DS41 API consumes exactly the same positioned bytes through its retained Source.
    const auto directory=std::filesystem::temp_directory_path()/("wfmt-source-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(directory);const auto path=directory/"model.safetensors";
    struct Cleanup{std::filesystem::path p;~Cleanup(){std::error_code ec;std::filesystem::remove(p,ec);std::filesystem::remove(p.parent_path(),ec);}} cleanup{path};
    {std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(wire.data()),std::streamsize(wire.size()));}
    std::weak_ptr<strix::gemma4::MappedFile> mapped_owner;
    Slice mapped_slice;
    {
        auto gemma=strix::gemma4::read_safetensors(path);check(gemma.tensors.size()==2,"Gemma common parser tensor census");
        const auto& tensor=gemma.tensors[0];check(tensor.dtype=="BF16" && tensor.shape==std::vector<std::uint64_t>({2,2}) && tensor.bytes==8,"Gemma legacy type/shape preserved");
        check(std::memcmp(gemma.storage->data()+tensor.offset,wire.data()+tensor.offset,8)==0,"Gemma mapped operand bytes unchanged");
        strix::h3::block::SafeTensors h3(path.string());const auto values=h3.read_vec<std::uint16_t>("a.weight",strix::h3::block::StDtype::bf16);
        check(values.size()==4 && std::memcmp(values.data(),wire.data()+tensor.offset,8)==0,"H3 legacy read_vec bytes unchanged");
        mapped_owner=gemma.storage;mapped_slice=gemma.index.tensors[0].payload;
    }
    check(!mapped_owner.expired(),"Gemma admission retains the execution mapping itself");
    std::array<Byte,8> mapped_bytes{};
    check(bool(read_slice(mapped_slice,mapped_bytes)),"Gemma slice survives wrapper destruction");
    {
        const auto mapping=mapped_owner.lock();
        check(std::memcmp(mapped_bytes.data(),mapping->data()+mapped_slice.range.offset,8)==0,"Gemma admission and execution use the same backing bytes");
    }
    mapped_slice={};
    check(mapped_owner.expired(),"Gemma mapping released after its last slice");
    std::shared_ptr<const Source> file;check(bool(open_source(path.string(),file)),"file source open");
    const auto digest=file->identity();check(digest.bytes==digest_bytes(wire).bytes,"source identity is SHA256 content, not metadata");
    TensorIndex file_index;check(bool(index_safetensors(file,file_index)),"file index");
    strix::ds41::SafetensorsCheckpoint::Tensor legacy;legacy.file=path;legacy.source=file_index.tensors[0].payload;legacy.offset=legacy.source.range.offset;legacy.bytes=legacy.source.range.bytes;
    strix::ds41::SafetensorsCheckpoint checkpoint(directory);
    const auto* old=checkpoint.find("a.weight");check(old!=nullptr,"DS41 wrapper indexes existing tensor name");
    std::array<std::uint8_t,8> legacy_bytes{};checkpoint.read(*old,legacy_bytes.data());
    check(std::equal(legacy_bytes.begin(),legacy_bytes.end(),wire.data()+old->offset,[](auto a,auto b){return a==std::to_integer<std::uint8_t>(b);}),"legacy DS41 wrapper bytes unchanged");
    // Positioned read through the source has the same bytes as the prior offset-based read API.
    std::array<Byte,8> observed{};check(bool(read_slice(legacy.source,observed)),"legacy slice read");
    check(std::equal(observed.begin(),observed.end(),wire.data()+legacy.offset),"legacy payload byte identity");
    {std::ofstream f(path,std::ios::binary|std::ios::app);f.put('x');}
    check(!file->read({0,1},{observed.data(),1}),"retained source mutation is stale");
    bool stale=false;try{(void)file->identity();}catch(const std::exception&){stale=true;}check(stale,"cached identity cannot mask source mutation");
    return true;
}catch(const std::exception& e){std::cerr<<"readers: "<<e.what()<<'\n';return false;}
