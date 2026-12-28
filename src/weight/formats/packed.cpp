#include "catalog.hpp"
#include "strix/core/rot_lut325.hpp"
#include "strix/ds41_packed.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/weight/host_lowbit.hpp"
#include <algorithm>
#include <cstring>
namespace strix::weight::detail {
namespace {
Status pair_geometry(const Parameters&, Geometry& out) {
    namespace rl = core::rot_lut325;
    out = {rl::kTileWeights, rl::kTileBytes, rl::kGroup, rl::kGroup, 1, rl::kGroup, rl::kAlignment, false};
    return {Error::ok, {}};
}

FormatDescriptor pair_descriptor() {
    // Projections only. A readable image never implicitly enables a model binding.
    constexpr auto roles = (1ULL << unsigned(Role::router)) - (1ULL << unsigned(Role::head));
    auto result = descriptor(kRotLut325WeightStorage, core::rot_lut325::kIdentity, transformed_linear,
                             true, pair_geometry, false, roles);
    result.cost = [](const WeightView& weight, ImageId image) {
        auto value = cost(weight, image);
        value.image_bytes_per_weight = value.packed_bytes_per_weight;
        value.reuse_rows = core::rot_lut325::kMaxInputs;
        return value;
    };
    return result;
}
}  // namespace
template <unsigned Bits>
FormatDescriptor strixpack_descriptor(FormatId id, std::string_view layout) {
 using S = sp::Storage<Bits>;
 return descriptor(id, layout, quantized_linear, false, fixed<S::elements, S::bytes, S::group>);
}
std::span<const FormatDescriptor> packed_formats() {
 static const FormatDescriptor formats[] = {
  descriptor({"image.cb4",1},"derived-cb4",quantized_linear,true,fixed<32,18>),
  descriptor({"image.u5",1},"derived-u5",quantized_linear,true,fixed<32,22>),
  descriptor({"image.u6",1},"derived-u6",quantized_linear,true,fixed<32,26>),
  descriptor({"image.q6p32",1},"derived-q6p32",quantized_linear,true,fixed<32,26>),
  descriptor(kQ4G64WeightStorage,"derived-q4g64",quantized_linear,false,fixed<128,68,64>),
  descriptor(kQ6G64WeightStorage,"derived-q6g64",quantized_linear,false,fixed<128,100,64>),
  strixpack_descriptor<4>(kSP4WeightStorage,"derived-sp4"),
  strixpack_descriptor<3>(kSP3WeightStorage,"derived-sp3"),
  strixpack_descriptor<2>(kSP2WeightStorage,"derived-sp2"),
  descriptor(kSP4TWeightStorage,"derived-sp4t",quantized_linear,false,fixed<128,68,32>),
  // One 256-weight tile of a row; the FP32 row scales are a separate plane (strix/weight/rot_lut_pack.hpp).
  descriptor(kRotLut4G32WeightStorage,"derived-rot-lut4-g32",quantized_linear,false,fixed<256,132,32>),
  descriptor(kRotLut6G32WeightStorage,"derived-rot-lut6-g32",quantized_linear,false,fixed<256,196,32>),
  descriptor({"strix.int4_g128",1},"int4_g128:68b",quantized_linear,false,fixed<128,68,128>),
  pair_descriptor()
 };
 return formats;
}
Status decode_packed(const WeightView& view,const std::vector<Byte>& raw,std::vector<float>& out) {
 const auto width=view.shape.dims[view.shape.rank-1];
 const auto* bytes=reinterpret_cast<const std::uint8_t*>(raw.data());
 if(view.storage==kRotLut325WeightStorage) {
  core::rot_lut325::View::open({bytes,raw.size()}).unpack(out);
  return {Error::ok,{}};
 }
 if(view.storage.name=="image.q6p32") {
  std::vector<std::uint8_t> q8(out.size()/32*34);
  q6p::to_q8_0(bytes,out.size()/width,width,q8.data());
  ggml_dequant::dequantize_row(8,std::as_bytes(std::span(q8)),out);
  return {Error::ok,{}};
 }
 ds41::PackedChoice choice;
 choice.kind=view.storage.name=="image.cb4"?ds41::PackedKind::cb4:
             view.storage.name=="image.u5"?ds41::PackedKind::u5:ds41::PackedKind::u6;
 if(choice.kind==ds41::PackedKind::cb4) {
  const auto* table=sidecar(view,"codebook");
  if(!table || table->scalar!=Scalar::s8 || table->shape.rank!=1 || table->shape.dims[0]!=16 || table->data.range.bytes!=16)
   return {Error::malformed,"CB4 requires signed 16-entry codebook"};
  std::vector<Byte> codes; auto status=read(table->data,codes); if(!status) return status;
  std::memcpy(choice.table.data(),codes.data(),16);
  if(!std::is_sorted(choice.table.begin(),choice.table.end())) return {Error::malformed,"CB4 codebook must be sorted"};
 }
 ds41::PackedLayout layout;
 if(view.parameters.transform.empty() || view.parameters.transform=="interleaved") layout=ds41::PackedLayout::interleaved;
 else if(view.parameters.transform=="planar") layout=ds41::PackedLayout::planar;
 else return {Error::malformed,"unknown packed layout"};
 const auto row_bytes=ds41::packed_row_bytes(choice.kind,width);
 for(std::size_t row=0;row<out.size()/width;++row) for(std::size_t g=0;g<width/32;++g) {
  std::array<std::uint8_t,34> q8{};
  ds41::unpack_group(bytes+row*row_bytes,width,g,choice,layout,q8.data());
  ggml_dequant::dequantize_row(8,std::as_bytes(std::span(q8)),std::span(out).subspan(row*width+32*g,32));
 }
 return {Error::ok,{}};
}
}
