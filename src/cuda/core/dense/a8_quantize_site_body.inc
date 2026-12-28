template <Input I>
__global__ __launch_bounds__(256) void quantize_kernel(std::uint32_t rows, std::uint32_t width, const void* input,
                                                       std::uint64_t stride, std::int8_t* codes, float* deltas,
                                                       std::uint32_t pitch) {
    using Element = std::conditional_t<I == Input::bf16, std::uint16_t, float>;
    core::dense_a8::encode_activation<kCanonicalNan>(rows, width, static_cast<const Element*>(input), stride, codes, deltas, pitch);
}
