#include "strix/weight/admission.hpp"
#include "strix/serve/json.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
namespace strix::weight {
namespace {
const serve::Json& require(const serve::Json& root,const char* key) {
    auto p=root.find(key);if(!p)throw std::runtime_error(std::string("safetensors missing ")+key);return *p;
}
std::uint64_t integer(const serve::Json& j) {
    const auto n=j.as_int();if(n<0)throw std::runtime_error("safetensors negative extent");return std::uint64_t(n);
}
}
Status index_safetensors(std::shared_ptr<const Source> source,TensorIndex& out) {
    return load_safetensors(std::move(source), out);
}
Status index_safetensors(std::shared_ptr<const Source> source, TensorIndex& out, const SafetensorsIndexLimits& limits) {
    return load_safetensors(std::move(source), out, limits);
}
Status load_safetensors(const std::filesystem::path& path, TensorIndex& out, const SafetensorsIndexLimits& limits) {
    std::shared_ptr<const Source> source;
    if (auto status = open_source_path(path, source); !status) return status;
    return load_safetensors(std::move(source), out, limits);
}
Status load_safetensors(std::shared_ptr<const Source> source, TensorIndex& out, const SafetensorsIndexLimits& limits) {
    if(!source)return {Error::stale_source,"safetensors source is absent"};
    try {
        if(source->size()<8)return {Error::malformed,"truncated safetensors prefix"};
        std::array<Byte,8> prefix{};auto status=source->read({0,8},prefix);if(!status)return status;
        std::uint64_t n=0;for(unsigned i=0;i<8;++i)n|=std::uint64_t(std::to_integer<unsigned char>(prefix[i]))<<(i*8);
        if(n<2 || n>SafetensorsIndexLimits::default_header_bytes || n>limits.max_header_bytes || n>source->size()-8)
            return {Error::malformed,"invalid safetensors header size"};
        std::string text(std::size_t(n),'\0');status=source->read({8,n},{reinterpret_cast<Byte*>(text.data()),text.size()});if(!status)return status;
        const auto root=serve::parse_json_unique(text, limits.max_header_bytes, limits.max_json_values);
        const auto& members = root.as_object();
        if (members.size() > limits.max_tensors || limits.max_metadata_entries != std::numeric_limits<std::size_t>::max()) {
            const auto* metadata = root.find("__metadata__");
            if (members.size() - (metadata ? 1U : 0U) > limits.max_tensors)
                return {Error::malformed, "too many safetensors tensors"};
            if (metadata && !metadata->is_null() && metadata->as_object().size() > limits.max_metadata_entries)
                return {Error::malformed, "too many safetensors metadata entries"};
        }
        const auto base=8+n;
        TensorIndex result;result.container=Container::safetensors;result.schema="safetensors@1";result.owner=source;
        result.header_identity=digest_bytes({reinterpret_cast<const Byte*>(text.data()),text.size()});
        std::vector<std::pair<std::uint64_t,std::uint64_t>> spans;
        for(const auto& [name,d]:members) {
            if(name=="__metadata__") {if(d.is_null())continue;for(const auto& [key,value]:d.as_object())result.metadata.emplace_back(key,value.as_string());continue;}
            if(d.as_object().size()!=3)return {Error::malformed,"unsupported safetensors fields/strides"};
            RawTensor t;t.name=name;t.id=tensor_id(*source,name,result.header_identity);t.wire_dtype=require(d,"dtype").as_string();
            if (limits.allow_legacy_float_dtype_names) {
                if (t.wire_dtype == "float16") t.wire_dtype = "F16";
                else if (t.wire_dtype == "float32") t.wire_dtype = "F32";
                else if (t.wire_dtype == "bfloat16") t.wire_dtype = "BF16";
            }
            const auto width=safetensors_dtype_bytes(t.wire_dtype);if(width==0)return {Error::unknown_format,"unrecognised safetensors dtype "+t.wire_dtype};
            const auto& shape=require(d,"shape").as_array();if(shape.size()>255)return {Error::malformed,"safetensors rank out of range"};
            // Rank above the WeightView rank is indexed opaquely (see RawTensor::opaque) instead of failing the whole file.
            const bool viewable=shape.size()<=t.shape.dims.size();t.shape.rank=viewable?std::uint8_t(shape.size()):std::uint8_t(0);std::uint64_t count=1;
            for(std::size_t i=0;i<shape.size();++i){auto dim=integer(shape[i]);if(dim && count>UINT64_MAX/dim)return {Error::malformed,"safetensors shape overflow"};count*=dim;t.extents.push_back(dim);if(viewable)t.shape.dims[i]=dim;}
            const auto& offsets=require(d,"data_offsets").as_array();if(offsets.size()!=2)return {Error::malformed,"safetensors needs two offsets"};
            auto first=integer(offsets[0]),last=integer(offsets[1]);
            if(count>UINT64_MAX/width || last<first || last>source->size()-base || last-first!=count*width)
                return {Error::malformed,"safetensors extent mismatch "+name};
            t.payload={source,{base+first,last-first}};if(first!=last)spans.emplace_back(first,last);result.tensors.push_back(std::move(t));
        }
        std::sort(spans.begin(),spans.end());std::uint64_t end=0;
        for(auto [first,last]:spans){if(first!=end)return {Error::malformed,"safetensors overlap or unclaimed hole"};end=last;}
        if(end!=source->size()-base)return {Error::malformed,"unclaimed safetensors payload"};
        // Only an explicit versioned marker gives U8 codes/scales FP4 semantics.
        for(const auto& [key,value]:result.metadata)if(key=="strix.weight_schema") {
            if(value!="strix.nvfp4.safetensors@1")return {Error::unknown_format,"unsupported strix weight schema"};
            result.schema=value;
        }
        out=std::move(result);return {Error::ok,{}};
    }catch(const std::exception& e){return {Error::malformed,e.what()};}
}
Status validate_safetensors_manifest(std::span<const SafetensorsManifestEntry> tensors,
                                     std::string_view json, std::span<const std::string> missing_shards) {
    try {
        const auto manifest = serve::parse_json_unique(json);
        const auto* metadata = manifest.find("metadata");
        const auto* total_size = metadata ? metadata->find("total_size") : nullptr;
        const auto* weights = manifest.find("weight_map");
        if (!total_size || !weights || !weights->is_object())
            return {Error::malformed, "manifest needs total_size and weight_map"};

        std::map<std::string_view, std::string_view> shards;
        for (const auto& [name, owner] : weights->as_object()) shards.emplace(name, owner.as_string());

        std::uint64_t payload_bytes = 0;
        for (const auto& tensor : tensors) {
            const auto it = shards.find(tensor.name);
            if (it == shards.end() || it->second != tensor.shard)
                return {Error::malformed, "missing or incorrect shard mapping for " + std::string(tensor.name)};
            shards.erase(it);
            if (tensor.bytes > std::numeric_limits<std::uint64_t>::max() - payload_bytes)
                return {Error::malformed, "shard payload total overflows"};
            payload_bytes += tensor.bytes;
        }
        for (const auto& [name, shard] : shards)
            if (std::ranges::find(missing_shards, shard) == missing_shards.end())
                return {Error::malformed, "manifest tensor is absent from its shard: " + std::string(name)};
        const auto declared = total_size->as_int();
        if (declared < 0 || static_cast<std::uint64_t>(declared) < payload_bytes ||
            (shards.empty() && static_cast<std::uint64_t>(declared) != payload_bytes))
            return {Error::malformed, "manifest total_size disagrees with the shard payload"};
        return {Error::ok, {}};
    } catch (const serve::JsonError& error) {
        return {Error::malformed, error.what()};
    }
}

Status validate_safetensors_shard_manifest(const TensorIndex& index, std::string_view json,
                                         std::string_view shard) {
    if (index.container != Container::safetensors)
        return {Error::unknown_format, "expected a safetensors index"};
    std::vector<SafetensorsManifestEntry> entries;
    entries.reserve(index.tensors.size());
    for (const auto& tensor : index.tensors)
        entries.push_back({tensor.name, shard, tensor.payload.range.bytes});
    return validate_safetensors_manifest(entries, json);
}

std::uint64_t safetensors_dtype_bytes(std::string_view dtype) noexcept {
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL" || dtype == "F8_E4M3" || dtype == "F8_E4M3FN" ||
        dtype == "F8_E5M2" || dtype == "F8_E8M0") return 1;
    if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    return 0;
}

FormatId safetensors_format(std::string_view dtype) noexcept {
    if(dtype=="F32")return {"plain.f32",1};
    if(dtype=="F16")return {"plain.f16",1};
    if(dtype=="BF16")return {"plain.bf16",1};
    if(dtype=="F64")return {"typed.f64",1};
    if(dtype=="I8")return {"typed.i8",1};
    if(dtype=="U8")return {"typed.u8",1};
    if(dtype=="I16")return {"typed.i16",1};
    if(dtype=="U16")return {"typed.u16",1};
    if(dtype=="I32")return {"typed.i32",1};
    if(dtype=="U32")return {"typed.u32",1};
    if(dtype=="I64")return {"typed.i64",1};
    if(dtype=="U64")return {"typed.u64",1};
    if(dtype=="BOOL")return {"typed.bool8",1};
    if(dtype=="F8_E4M3" || dtype=="F8_E4M3FN")return {"typed.e4m3fn",1};
    if(dtype=="F8_E8M0")return {"typed.e8m0",1};
    if(dtype=="F8_E5M2")return {"typed.e5m2",1};
    return {{},0};
}
}
