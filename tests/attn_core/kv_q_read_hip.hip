#include "attn_core/kv_q_read.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "attn_core/prepared_gqa_glue_hip.hpp"
#include "kv_q_read_cases.hpp"
#include "paged_kv_store_fixture.hpp"

#include <array>

namespace {
namespace lp = strix::lowprec;

struct Runtime {
    static void check(hipError_t status) {
        if (status == hipSuccess) return;
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(2);
    }

    template <class T>
    static T* allocate(std::size_t count) {
        void* data = nullptr;
        check(hipMallocManaged(&data, count * sizeof(T)));
        return static_cast<T*>(data);
    }

    static void free(void* data) { check(hipFree(data)); }
    static void synchronize() { check(hipDeviceSynchronize()); }
    static void enqueue(const lp::KvQReadArgs& args, const lp::Resolution<lp::KvQReadContract>& plan) {
        check(strix::attn_core::kv_q_read::enqueue(args, plan, nullptr));
    }
};

struct PreparedPolicy : strix::attn_core::dense::PreparedBf16Policy<128U, 2U, true, true> {
    static constexpr float kScaleLog2 = 0.125F * 1.4426950408889634F;
};

template <strix::kv::Form Form>
__global__ void compare_paired_kv(const std::uint8_t* rows, unsigned* failure) {
    using Head = strix::attn_core::dense::HipPagedHead<Form>;
    using strix::attn_core::tile::U4;
    constexpr typename Head::Layout layout{2U, 128U};
    const unsigned col = threadIdx.x * 8U;
    const auto* row = rows + blockIdx.x * layout.bytes();
    const auto value = Head::bind(layout, row, 1U).template load<U4>(col);
    const auto reference = strix::attn::kv_grouped_rows::read_piece<U4>(layout, row, 1U, col);
    const auto masked = Head::bind(layout, nullptr, 1U).template load<U4>(col);
    for (unsigned i = 0U; i < 4U; ++i)
        if (value[i] != reference[i] || masked[i] != 0U) atomicOr(failure, 1U);
}

bool paired_int8_bits() {
    constexpr strix::attn_core::dense::HipPagedInt8Head::Layout layout{2U, 128U};
    constexpr std::array scales{0U, 0x80000000U, 1U, 0x007fffffU, 0x3f800000U, 0x3f810000U,
        0x3ca6be9dU, 0xbf810000U, 0x7f7fffffU, 0x7f800000U, 0xff800000U, 0x7fc01234U, 0x7f800001U};
    kv_q_cases::Buffer<Runtime, std::uint8_t> rows(2U * scales.size() * layout.bytes());
    kv_q_cases::Buffer<Runtime, unsigned> failure(1U);
    *failure.get() = 0U;
    for (unsigned i = 0U; i < 2U * scales.size(); ++i) {
        auto* row = rows.get() + i * layout.bytes();
        *reinterpret_cast<float*>(layout.scales(row, 1U)) = __builtin_bit_cast(float, scales[i / 2U]);
        for (unsigned col = 0U; col < layout.dim; ++col)
            layout.codes(row, 1U)[col] = static_cast<std::uint8_t>(128U * (i % 2U) + col);
    }
    compare_paired_kv<strix::kv::Form::int8_token><<<static_cast<unsigned>(2U * scales.size()), 16U>>>(rows.get(), failure.get());
    Runtime::check(hipGetLastError());
    Runtime::synchronize();
    return *failure.get() == 0U;
}

template <strix::kv::Form Form>
bool paired_4bit_bits() {
    using F = strix::kv::Form;
    constexpr strix::attn::kv_grouped_rows::Row<Form> layout{2U, 128U};
    constexpr unsigned scale_count = Form == F::int4_g16 ? 65536U : 256U;
    constexpr unsigned groups = layout.dim / layout.group;
    constexpr unsigned count = scale_count / groups;
    kv_q_cases::Buffer<Runtime, std::uint8_t> rows(count * layout.bytes());
    kv_q_cases::Buffer<Runtime, unsigned> failure(1U);
    *failure.get() = 0U;
    for (unsigned i = 0U; i < count; ++i) {
        auto* row = rows.get() + i * layout.bytes();
        auto* codes = layout.codes(row, 1U);
        auto* scales = layout.scales(row, 1U);
        for (unsigned group = 0U; group < groups; ++group) {
            const unsigned scale = i * groups + group;
            if constexpr (Form == F::int4_g16)
                reinterpret_cast<std::uint16_t*>(scales)[group] = static_cast<std::uint16_t>(scale);
            else
                scales[group] = static_cast<std::uint8_t>(scale);
            for (unsigned j = 0U; j < layout.group / 2U; ++j)
                codes[group * layout.group / 2U + j] = static_cast<std::uint8_t>(2U * j | (2U * j + 1U) << 4U);
        }
    }
    compare_paired_kv<Form><<<count, 16U>>>(rows.get(), failure.get());
    Runtime::check(hipGetLastError());
    Runtime::synchronize();
    return *failure.get() == 0U;
}

struct GlueShape {
    static constexpr unsigned kQueryHeads = 2U, kKvHeads = 1U, kHeadWidth = 128U,
        kQueryWidth = 256U, kKvWidth = 128U, kConvTaps = 3U, kRelativeWidth = 16U, kRelativeExtent = 24U,
        kFullConvDivisor = 2U, kLocalConvDivisor = 2U, kPositionFloor = 8U;
    static constexpr float kPositionAlpha = 0.125F, kAttentionEpsilon = 1.0e-6F,
        kQkClip = 1.0F, kRelativeClip = 1.0F;
};

template <strix::kv::Form Form>
bool producer_paged_bits() {
    namespace ac = strix::attn_core;
    namespace grouped = strix::attn::kv_grouped_rows;
    constexpr unsigned dim = GlueShape::kHeadWidth, slots = grouped::page_rows_for(Form);
    constexpr grouped::Row<Form> layout{1U, dim};
    constexpr auto bytes = slots * layout.bytes();
    kv_q_cases::Buffer<Runtime, std::uint8_t> fused(2U * bytes), separate(2U * bytes);
    kv_q_cases::Buffer<Runtime, std::uintptr_t> tables(2U);
    const grouped::Pages fused_pages{tables.get(), 0U, bytes, {}, slots},
        separate_pages{tables.get() + 1U, 0U, bytes, {}, slots};
    tables.get()[0] = reinterpret_cast<std::uintptr_t>(fused.get());
    tables.get()[1] = reinterpret_cast<std::uintptr_t>(separate.get());
    kv_q_cases::Buffer<Runtime, float> raw(dim), conv(3U * dim), key_history(2U * dim), value_history(2U * dim),
        key(dim), value(dim), query(2U * dim), relative(32U), sinks(2U), taps(3U);
    kv_q_cases::Buffer<Runtime, std::uint16_t> gain(dim);
    kv_q_cases::Buffer<Runtime, unsigned> descriptor(2U);
    auto* const failure = descriptor.get(), * const position = failure + 1U;
    for (unsigned i = 0; i < dim; ++i)
        raw.get()[i] = static_cast<float>(static_cast<int>(i % 29U) - 14) * 0.0625F;
    std::fill_n(conv.get(), 3U * dim, 0.125F);
    std::fill_n(gain.get(), dim, std::uint16_t{0x3f80});
    std::fill_n(taps.get(), 3U, 0.0625F);
    ac::PreparedGqaGlueArgs args{};
    args.query = query.get();
    args.query_gain = gain.get();
    args.raw_keys = args.raw_values = raw.get();
    args.key_convolution = args.value_convolution = conv.get();
    args.dynamic_keys = args.dynamic_values = taps.get();
    args.key_history = key_history.get();
    args.value_history = value_history.get();
    args.key = key.get();
    args.value = value.get();
    args.relative_features = relative.get();
    args.relative_gain = gain.get();
    args.sinks = sinks.get();
    args.failure = failure;
    args.value_rms_epsilon = GlueShape::kAttentionEpsilon;
    args.kv = {nullptr, nullptr, slots, true, failure};
    args.device_position = position;
    const auto prepare = [&](ac::PreparedPagedKvDestination destination) {
        std::fill_n(key_history.get(), 2U * dim, -0.125F);
        std::fill_n(value_history.get(), 2U * dim, 0.25F);
        std::fill_n(query.get(), 2U * dim, 0.25F);
        std::fill_n(relative.get(), 32U, 0.5F);
        std::fill_n(sinks.get(), 2U, 0.0F);
        Runtime::check(ac::enqueue_prepared_gqa_glue<GlueShape>(args, nullptr, destination));
    };
    for (const bool full : {false, true}) {
        args.full = full;
        *position = full ? slots + 9U : slots - 1U;
        *failure = 0U;
        std::fill_n(fused.get(), 2U * bytes, std::uint8_t{0xa5U});
        std::fill_n(separate.get(), 2U * bytes, std::uint8_t{0xa5U});
        prepare({});
        const ac::paged_kv::Append store{separate_pages, key.get(), value.get(), 0U, 1U, 1U, dim, slots, true, failure};
        const ac::paged_kv::AppendRows lane{separate_pages, 0U, position, 0U, 1U};
        Runtime::check(ac::paged_kv::enqueue_quantized<Form>(store, lane, nullptr, false));
        Runtime::synchronize();
        prepare({fused_pages, Form});
        Runtime::synchronize();
        if (*failure || std::memcmp(fused.get(), separate.get(), 2U * bytes) != 0) return false;
        const auto* row = fused_pages.row(*position % slots, false, layout.bytes());
        if (std::all_of(row, row + layout.codes_per_head(), [](auto code) { return code == 0xa5U; })) return false;
    }
    return true;
}

struct WmmaPolicy : strix::attn_core::dense::PreparedBf16Policy<128U, 3U, true, true> {
    static constexpr float kScaleLog2 = PreparedPolicy::kScaleLog2;
    static constexpr bool kHipDecodeWmma = true;
};

template <class Policy = PreparedPolicy>
bool prepared_row_pages(strix::kv::Form form, bool bench, unsigned slots = 512U, unsigned window = 257U,
                        strix::attn::HipDecodeWmma wmma = {}) {
    namespace dense = strix::attn_core::dense;
    namespace grouped = strix::attn::kv_grouped_rows;
    constexpr unsigned heads = Policy::Shape::group, width = heads * 128U, extent = 24U, decode_rows = 64U;
    constexpr unsigned rows_per_prefill = 128U;
    const auto block_rows = grouped::page_rows_for(form);
    const bool wrapped = window != 0U;
    const unsigned first = wrapped ? slots - 1U : slots - decode_rows;
    const unsigned blocks = 1U + (slots - 1U) / block_rows;
    using strix::attn_core::PreparedGqaAttentionRows;
    const auto stride = grouped::stride(form, 128U, 128U);
    const auto plane_bytes = stride * block_rows;
    kv_q_cases::Buffer<Runtime, std::uint8_t> batch_storage(2U * blocks * plane_bytes), solo_storage(2U * blocks * plane_bytes);
    kv_q_cases::Buffer<Runtime, std::uintptr_t> batch_table(blocks), solo_table(blocks);
    std::fill_n(batch_storage.get(), 2U * blocks * plane_bytes, std::uint8_t{0});
    std::fill_n(solo_storage.get(), 2U * blocks * plane_bytes, std::uint8_t{0});
    for (unsigned block = 0U; block < blocks; ++block) {
        batch_table[block] = reinterpret_cast<std::uintptr_t>(batch_storage.get() + 2U * (blocks - 1U - block) * plane_bytes);
        solo_table[block] = reinterpret_cast<std::uintptr_t>(solo_storage.get() + 2U * block * plane_bytes);
    }
    const grouped::Pages batch_pages{batch_table.get(), 0U, plane_bytes, {}, block_rows},
        solo_pages{solo_table.get(), 0U, plane_bytes, {}, block_rows};
    kv_q_cases::Buffer<Runtime, float> q(rows_per_prefill * width), k(rows_per_prefill * 128U), v(rows_per_prefill * 128U),
        bias(rows_per_prefill * heads * extent), sink(rows_per_prefill * heads),
        a(rows_per_prefill * width), b(rows_per_prefill * width);
    kv_q_cases::Buffer<Runtime, std::uint16_t> legacy_k(slots * 128U), legacy_v(slots * 128U), zero(128U);
    const auto lane_workspace = dense::lane_workspace_floats(heads, 128U);
    const auto workspace_size = (wrapped ? 8U : 16U) * lane_workspace;
    kv_q_cases::Buffer<Runtime, float> scratch(workspace_size);
    const std::span<float> workspace(scratch.get(), workspace_size);
    kv_q_cases::Buffer<Runtime, unsigned> failure(1U);
    failure.get()[0] = 0U;
    std::fill_n(zero.get(), 128U, std::uint16_t{0});
    const auto fill = [](float* data, unsigned count, unsigned period, float scale) {
        for (unsigned i = 0; i < count; ++i)
            data[i] = static_cast<float>(static_cast<int>(i % period) - static_cast<int>(period / 2U)) * scale;
    };
    fill(q.get(), rows_per_prefill * width, 43U, 0.03125F);
    fill(k.get(), rows_per_prefill * 128U, 31U, 0.0625F);
    fill(v.get(), rows_per_prefill * 128U, 39U, 0.03125F);
    fill(bias.get(), rows_per_prefill * heads * extent, 17U, 0.0078125F);
    fill(sink.get(), rows_per_prefill * heads, 5U, 0.015625F);
    const dense::PreparedBf16Cache cache{legacy_k.get(), legacy_v.get(), zero.get(), slots, wrapped};
    const auto image = [&](unsigned pos, unsigned count, unsigned row, float* out) {
        return PreparedGqaAttentionRows{q.get() + row * width, k.get() + row * 128U, v.get() + row * 128U,
            bias.get() + row * heads * extent, sink.get() + row * heads, out + row * width, pos, count};
    };
    const auto append = [&](const PreparedGqaAttentionRows& in, grouped::Pages pages,
                            strix::attn::HipDecodeWmma policy = {}) {
        Runtime::check(dense::append_prepared_paged_rows<Policy, true>(1U, window, extent, in, cache, pages,
            form, failure.get(), nullptr, workspace, dense::small_row_key_splits(in.first_position, in.count, window),
            nullptr, {}, false, policy));
    };
    const auto reference = [&](const PreparedGqaAttentionRows& in) {
        if (form == strix::kv::Form::bf16) {
            Runtime::check(dense::append_prepared_bf16<Policy>(1U, window, extent, in, cache,
                failure.get(), nullptr, workspace, dense::small_row_key_splits(in.first_position, in.count, window)));
        } else {
            append(in, solo_pages);
        }
    };
    const auto same_output = [&](unsigned count) {
        if (*failure.get() != 0U) return false;
        if (!wmma.enabled) return std::memcmp(a.get(), b.get(), count * width * sizeof(float)) == 0;
        return std::equal(a.get(), a.get() + count * width, b.get(), [](float x, float y) {
            return std::abs(x - y) <= 0.008F;
        });
    };
    unsigned bound = 0U;
    while (bound < first) {
        const auto count = std::min({rows_per_prefill, first - bound, slots - window + 1U});
        append(image(bound, count, 0U, a.get()), batch_pages);
        reference(image(bound, count, 0U, b.get()));
        Runtime::synchronize();
        if (*failure.get() != 0U || std::memcmp(a.get(), b.get(), count * width * sizeof(float)) != 0) return false;
        bound += count;
    }
    std::array<grouped::Lane, decode_rows> lanes{};
    for (unsigned row = 0U; row < decode_rows; ++row) lanes[row] = {batch_pages, first + row};
    const auto batch = [&] {
        Runtime::check(dense::append_prepared_paged_lanes<Policy, true>(1U, window, extent,
            image(0U, decode_rows, 0U, a.get()), cache, lanes, form, failure.get(), nullptr, workspace, {}, wmma));
    };
    batch();
    for (unsigned row = 0U; row < decode_rows; ++row)
        reference(image(first + row, 1U, row, b.get()));
    Runtime::synchronize();
    if (!same_output(decode_rows)) return false;
    if (wmma.enabled && !wrapped && form == strix::kv::Form::bf16) {
        constexpr unsigned rows = 8U;
        std::array<dense::PreparedBf16Lane, rows> linear{};
        for (unsigned row = 0U; row < rows; ++row)
            linear[row] = {cache.keys, cache.values, first + row, slots, 0U};
        Runtime::check(dense::append_prepared_bf16_lanes<Policy>(1U, window, extent,
            image(first, rows, 0U, a.get()), linear, zero.get(), failure.get(), nullptr, workspace, wmma));
        Runtime::synchronize();
        if (!same_output(rows)) return false;
    }

    if (!bench && slots == 512U && form != strix::kv::Form::e4m3_e8m0_g32) {
        const unsigned graph_rows = wmma.enabled ? 8U : 3U;
        const unsigned padding = graph_rows - 1U;
        kv_q_cases::Buffer<Runtime, unsigned> descriptor(3U * graph_rows);
        auto* const pos = descriptor.get();
        auto* const slot = pos + graph_rows;
        auto* const writes = slot + graph_rows;
        std::fill_n(writes, padding, strix::state::kLaneWrites);
        pos[padding] = slot[padding] = UINT32_MAX;
        writes[padding] = 0U;
        kv_q_cases::Buffer<Runtime, strix::state::SlotEntry> entry(2U);
        entry.get()[0] = {reinterpret_cast<std::uintptr_t>(batch_table.get()), 0U, 0U, blocks, 0U};
        entry.get()[1] = {reinterpret_cast<std::uintptr_t>(solo_table.get()), 0U, 0U, blocks, 0U};
        const dense::PreparedPagedStepLanes step{{pos, slot, writes, entry.get(), 1U, 2U, graph_rows},
            {0U, 0U}, batch_pages, slots, true};
        const auto copy_slot = [&](unsigned index) {
            for (const bool value : {false, true})
                std::memcpy(solo_pages.row(index, value, stride), batch_pages.row(index, value, stride), stride);
        };
        for (unsigned index = 0U; index < slots; ++index) copy_slot(index);
        bool identical = true;
        for (const bool cohort : {false, true}) {
            hipStream_t stream{};
            hipGraph_t graph{};
            hipGraphExec_t executable{};
            Runtime::check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
            Runtime::check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            const unsigned count = cohort ? padding : 1U;
            const auto prepared = image(first, cohort ? graph_rows : 1U, 0U, a.get());
            if (cohort) {
                Runtime::check(dense::append_prepared_paged_step_lanes<Policy>(1U, window, extent,
                    prepared, step, form, zero.get(), failure.get(), stream,
                    workspace.first(wmma.enabled ? workspace.size() : lane_workspace), 0U, wmma));
            } else {
                Runtime::check(dense::append_prepared_paged_rows<Policy, true>(1U, window, extent,
                    prepared, cache, batch_pages, form, failure.get(), stream, workspace,
                    dense::lane_key_splits(first, window), pos, {}, false, wmma));
            }
            Runtime::check(hipStreamEndCapture(stream, &graph));
            Runtime::check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0U));
            for (unsigned repeat = 0U; repeat < 2U; ++repeat) {
                const unsigned at = first + repeat * grouped::page_rows;
                for (unsigned row = 0U; row < padding; ++row) {
                    pos[row] = at + row;
                    slot[row] = cohort ? repeat : 0U;
                }
                const auto eager_pages = slot[0] == 0U ? solo_pages : batch_pages;
                std::fill_n(a.get() + padding * width, width, -99.0F);
                Runtime::check(hipGraphLaunch(executable, stream));
                Runtime::check(hipStreamSynchronize(stream));
                for (unsigned row = 0U; row < count; ++row)
                    append(image(at + row, 1U, row, b.get()), eager_pages);
                Runtime::synchronize();
                identical = identical && same_output(count);
                if (cohort)
                    identical = identical && std::all_of(a.get() + padding * width, a.get() + graph_rows * width,
                                                         [](float value) { return value == 0.0F; });
                for (unsigned row = 0U; row < slots; ++row)
                    for (const bool value : {false, true})
                        identical = identical && std::memcmp(batch_pages.row(row, value, stride),
                            solo_pages.row(row, value, stride), stride) == 0;
            }
            Runtime::check(hipGraphExecDestroy(executable));
            Runtime::check(hipGraphDestroy(graph));
            Runtime::check(hipStreamDestroy(stream));
        }
        if (!identical) return false;
        std::puts("prepared paged single-row and cohort graphs replay at new positions and slots OK");
    }
    const auto name = strix::kv::name(form);
    std::printf("prepared paged %.*s prefill and %u-row %s OK\n",
                static_cast<int>(name.size()), name.data(), decode_rows, wrapped ? "ring wrap" : "append");
    if (bench) {
        constexpr unsigned repeats = 32U;
        hipEvent_t start{}, stop{};
        Runtime::check(hipEventCreate(&start));
        Runtime::check(hipEventCreate(&stop));
        const auto measure = [&](auto run) {
            run();
            Runtime::check(hipEventRecord(start, nullptr));
            for (unsigned i = 0U; i < repeats; ++i) run();
            Runtime::check(hipEventRecord(stop, nullptr));
            Runtime::check(hipEventSynchronize(stop));
            float ms = 0.0F;
            Runtime::check(hipEventElapsedTime(&ms, start, stop));
            return static_cast<double>(ms) * 1000.0 / repeats;
        };
        std::printf("prepared paged %.*s: %.3f us / %u rows, position %u, window %u\n",
                    static_cast<int>(name.size()), name.data(), measure(batch), decode_rows, first, window);
        if (!wrapped) {
            std::printf("prepared paged %.*s: %.3f us / 1 row, position %u\n",
                        static_cast<int>(name.size()), name.data(),
                        measure([&] { append(image(first, 1U, 0U, a.get()), batch_pages, wmma); }), first);
            std::printf("prepared paged %.*s: %.3f us / 32 rows, position %u\n",
                        static_cast<int>(name.size()), name.data(), measure([&] {
                            Runtime::check(dense::append_prepared_paged_lanes<Policy, true>(
                                1U, window, extent, image(0U, 32U, 0U, a.get()), cache, std::span(lanes).first(32U),
                                form, failure.get(), nullptr, workspace, {}, wmma));
                        }), first);
        }
        if (form == strix::kv::Form::bf16) {
            std::array<dense::PreparedBf16Lane, 16U> linear{};
            for (unsigned i = 0U; i < linear.size(); ++i)
                linear[i] = {cache.keys, cache.values, first + i, slots, wrapped ? 1U : 0U};
            for (const unsigned rows : {1U, 8U, 16U}) {
                const auto paged_run = [&] {
                    Runtime::check(dense::append_prepared_paged_lanes<Policy, true>(1U, window, extent,
                        image(0U, rows, 0U, a.get()), cache, std::span(lanes).first(rows), form,
                        failure.get(), nullptr, workspace, {}, wmma));
                };
                const auto linear_run = [&] {
                    Runtime::check(dense::append_prepared_bf16_lanes<Policy>(1U, window, extent,
                        image(0U, rows, 0U, b.get()), std::span(linear).first(rows), zero.get(),
                        failure.get(), nullptr, workspace, wmma));
                };
                const auto la = measure(linear_run), pa = measure(paged_run);
                const auto pb = measure(paged_run), lb = measure(linear_run);
                std::printf("prepared BF16 %u rows, window %u: linear %.3f/%.3f us, paged %.3f/%.3f us\n",
                            rows, window, la, lb, pa, pb);
            }
        }
        Runtime::check(hipEventDestroy(start));
        Runtime::check(hipEventDestroy(stop));
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return 77;
    hipDeviceProp_t props{};
    Runtime::check(hipGetDeviceProperties(&props, 0));
    const auto caps = lp::capabilities(lp::device_for_gfx(props.gcnArchName));
    const bool native = strix::attn_core::kv_q_read::supports_native(caps, lp::MatrixClass::iu8) &&
                        props.warpSize == 32;
    if (argc == 2 && std::strcmp(argv[1], "--bench-int8") == 0) {
        if (!native) return 77;
        kv_q_cases::benchmark_token_int8<Runtime>(lp::MatrixClass::iu8);
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--paged-store") == 0)
        return props.warpSize != 32 ? 77 : (paged_store_fixture::run<Runtime>() ? 0 : 1);
    if (argc == 2 && (std::strcmp(argv[1], "--wmma-fixture") == 0 ||
                      std::strcmp(argv[1], "--bench-wmma-4k") == 0)) {
        const std::string_view arch(props.gcnArchName);
        if (!native || arch.substr(0U, arch.find(':')) != "gfx1151") return 77;
        const bool bench_wmma = std::strcmp(argv[1], "--bench-wmma-4k") == 0;
        const auto wmma = bench_wmma ? strix::attn_core::dense::packed_decode::resolve_hip_decode_wmma(
            strix::profile::Name::fast) : strix::attn::HipDecodeWmma{true};
        for (auto form : {strix::kv::Form::bf16, strix::kv::Form::int8_token}) {
            if (!prepared_row_pages<WmmaPolicy>(form, bench_wmma, 4160U, 0U, wmma) ||
                (!bench_wmma && (!prepared_row_pages<WmmaPolicy>(form, false, 128U, 0U, wmma) ||
                                !prepared_row_pages<WmmaPolicy>(form, false, 512U, 257U, wmma)))) return 1;
        }
        std::printf("prepared WMMA BF16/INT8 fixture PASS enabled=%u\n", wmma.enabled ? 1U : 0U);
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-prepared-int8-4k") == 0) {
        if (!native) return 77;
        using strix::kv::Form;
        return prepared_row_pages(Form::bf16, true, 4160U, 0U) &&
               prepared_row_pages(Form::int8_token, true, 4160U, 0U) ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-prepared-4bit-4k") == 0) {
        if (!native) return 77;
        using strix::kv::Form;
        for (const auto form : {Form::bf16, Form::int4_g16, Form::nvfp4_g16_paged})
            if (!prepared_row_pages(form, true, 4160U, 0U)) return 1;
        return 0;
    }
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench-prepared-paged") == 0;
    if (bench && !native) return 77;
    if (native) {
        using strix::kv::Form;
        if (!bench) {
            if (!paged_store_fixture::run<Runtime>() || !paired_int8_bits() || !producer_paged_bits<Form::int8_token>()) {
                std::fputs("prepared paged INT8 packet or producer byte check failed\n", stderr);
                return 1;
            }
            std::puts("prepared paged INT8 packet and producer bytes PASS");
            if (!paired_4bit_bits<Form::int4_g16>() || !paired_4bit_bits<Form::nvfp4_g16_paged>() ||
                !producer_paged_bits<Form::int4_g16>() || !producer_paged_bits<Form::nvfp4_g16_paged>()) {
                std::fputs("prepared paged 4-bit packet or producer byte check failed\n", stderr);
                return 1;
            }
            std::puts("prepared paged INT4/NVFP4 packet and producer bytes PASS");
        }
        for (const auto form : {Form::bf16, Form::e4m3_e8m0_g32, Form::int8_token, Form::int4_g16,
                                Form::nvfp4_g16_row, Form::nvfp4_g16_paged}) {
            if (!prepared_row_pages(form, bench)) {
                std::fprintf(stderr, "prepared page fixture differs for %s\n", strix::kv::name(form).data());
                return 1;
            }
        }
        if (!prepared_row_pages(Form::bf16, false, 509U)) {
            std::fputs("prepared BF16 pages differ at an unaligned ring wrap\n", stderr);
            return 1;
        }
        for (const auto form : {Form::int8_token, Form::int4_g16, Form::nvfp4_g16_paged}) {
            if (!prepared_row_pages(form, false, 1085U, 1022U)) {
                std::fprintf(stderr, "prepared pages differ at split ring wrap for %s\n", strix::kv::name(form).data());
                return 1;
            }
        }
    }
    const bool pass =
        kv_q_cases::exercise<Runtime>(lp::kv_q::fp16, lp::MatrixClass::fp16, native) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::int8_token, lp::MatrixClass::iu8, native) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::int8_g16, lp::MatrixClass::iu8, native) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::int4_g16, lp::MatrixClass::iu4, native) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::fp8_token, lp::MatrixClass::fp8_e4m3, false) &&
        kv_q_cases::exercise<Runtime>(lp::kv_q::nvfp4, lp::MatrixClass::nvfp4, false);
    return pass ? 0 : 1;
}
