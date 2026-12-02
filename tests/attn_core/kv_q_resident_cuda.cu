#include "cuda/core/lowprec/kv_q_pack.cuh"
#include "cuda/core/lowprec/kv_q_read.cuh"
#include "strix/cuda_core/attention_step_lanes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
namespace kv = strix::kv;
namespace lp = strix::lowprec;
namespace read = strix::cuda::core::lowprec::kv_q_read;
namespace pack = strix::cuda::core::lowprec::kv_q_pack;

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

void check(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}

template <class T>
class Managed {
public:
    explicit Managed(std::size_t count) { check(cudaMallocManaged(&data, count * sizeof(T))); }
    ~Managed() { check(cudaFree(data)); }
    Managed(const Managed&) = delete;
    Managed& operator=(const Managed&) = delete;
    T* data = nullptr;
};

void fixture(kv::Form form, unsigned dims, unsigned heads, bool native, cudaStream_t stream) {
    constexpr unsigned rows = 258U, lanes = 2U;
    const auto slab = *strix::session::resident_kv_slab_layout(form, {1U, dims}, 128U, 3U);
    Managed<std::byte> physical(static_cast<std::size_t>(slab.bytes));
    Managed<std::uint32_t> pages(3U);
    Managed<std::uint64_t> generations(lanes);
    Managed<unsigned> failed(1U);
    Managed<std::uint16_t> keys(std::size_t{rows} * dims), values(std::size_t{rows} * dims);
    Managed<float> q(std::size_t{heads} * dims), o(std::size_t{lanes} * heads * dims), sinks(heads);
    Managed<pack::Lane> append(lanes);
    Managed<lp::kv_q::Lane> requests(lanes);

    std::fill_n(physical.data, static_cast<std::size_t>(slab.bytes), std::byte{0xa5U});
    std::fill_n(keys.data, std::size_t{rows} * dims, std::uint16_t{0x3f80U});  // one
    std::fill_n(values.data, std::size_t{rows} * dims, std::uint16_t{0x4000U}); // two
    std::fill_n(q.data, std::size_t{heads} * dims, 0.0F);
    std::fill_n(sinks.data, heads, 0.0F);
    std::fill_n(o.data, std::size_t{lanes} * heads * dims, -99.0F);
    pages.data[0] = 1U;
    pages.data[1] = 0U;
    pages.data[2] = 2U;
    generations.data[0] = 7U;
    generations.data[1] = 8U;
    const auto head_bytes = std::size_t{dims} * sizeof(float);
    lp::KvQReadArgs args{};
    args.q = {q.data, nullptr, nullptr, nullptr, heads * head_bytes, head_bytes};
    args.output = {o.data, heads * head_bytes, head_bytes};
    args.query_heads = heads;
    args.query_rows = 1U;
    args.kv_rows = rows;
    args.query_position = rows - 1U;
    slab.bind_read(args, physical.data, pages.data, 0U, 3U);
    append.data[0] = {keys.data, values.data, args.selection, 0U, 7U, rows, false};
    append.data[1] = {};
    requests.data[0] = {args, {{}, {sinks.data, heads}}, 7U};
    requests.data[1] = requests.data[0];
    requests.data[1].read.output.data = o.data + std::size_t{heads} * dims;

    const auto op = kv::operand(form);
    const bool int8 = form == kv::Form::int8_token;
    const auto accumulation = int8 ? lp::Accumulate::i32_then_fp32 : lp::Accumulate::fp32;
    const lp::KvQReadContract contract{{lp::Format::fp32}, op, op, accumulation,
                                      lp::Rounding::nearest_even_saturate, lp::Format::fp32};
    const auto matrix = int8 ? lp::MatrixClass::int8 :
        form == kv::Form::nvfp4_g16_row ? lp::MatrixClass::nvfp4 : lp::MatrixClass::fp8_e4m3;
    lp::Candidate<lp::KvQReadContract> candidate{};
    candidate.contract = contract;
    candidate.matrix = matrix;
    candidate.minimum_tier = lp::Tier::fast;
    const lp::Resolution<lp::KvQReadContract> resolution{
        candidate, native ? lp::Body::native : lp::Body::dequant_bf16};
    read::ReadProgram reader;
    const auto prepared = read::ReadProgram::prepare(resolution, {lanes, 1U, heads, 1U, dims, dims, rows},
                                                     true, reader);
    if (native && prepared == cudaErrorNotSupported) return;
    check(prepared);
    require(reader.bind_lane(requests.data[0]) && reader.bind_lane(requests.data[1]), "invalid read lane");
    Managed<float> partials(reader.workspace_bytes() / sizeof(float));
    pack::PackProgram writer;
    require(pack::PackProgram::prepare(slab, lanes, rows, writer), "invalid pack shape");
    check(writer.enqueue(append.data, generations.data, physical.data, failed.data, stream));
    check(cudaStreamSynchronize(stream));
    require(*failed.data == 0U, "device pack refused");

    std::vector<std::uint32_t> destinations(rows);
    for (unsigned row = 0; row < rows; ++row)
        destinations[row] = pages.data[row / slab.page_rows] * slab.page_rows + row % slab.page_rows;
    std::vector<std::byte> expected(static_cast<std::size_t>(slab.bytes), std::byte{0xa5U});
    require(kv::row_codec::pack_rows(form, slab.plane.shape, slab.plane.rows, expected,
                                    {keys.data, std::size_t{rows} * dims}, destinations), "host pack keys");
    require(kv::row_codec::pack_rows(form, slab.plane.shape, slab.plane.rows,
                                    std::span(expected).subspan(static_cast<std::size_t>(slab.value_offset)),
                                    {values.data, std::size_t{rows} * dims}, destinations), "host pack values");
    require(std::memcmp(physical.data, expected.data(), expected.size()) == 0, "physical bytes differ");

    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(reader.enqueue(requests.data, generations.data, partials.data, reader.workspace_bytes(), stream, failed.data));
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t executable{};
    check(cudaGraphInstantiate(&executable, graph, 0U));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    for (unsigned i = 0; i < heads * dims; ++i)
        require(std::fabs(o.data[i] - 2.0F * rows / (rows + 1U)) < 0.025F &&
                o.data[heads * dims + i] == -99.0F, "split, sink or generation mismatch");

    requests.data[0].read.window = 1U;
    pages.data[2] = UINT32_MAX;
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(o.data[0] == 0.0F, "captured reader ignored page update");
    pages.data[2] = 2U;
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(std::fabs(o.data[0] - 1.0F) < 0.025F, "window or one-sink result");

    constexpr unsigned prompt_rows = 17U;
    const auto prompt_elements = std::size_t{prompt_rows} * heads * dims;
    Managed<float> prompt_q(prompt_elements), prompt_out(prompt_elements * lanes), prompt_sinks(prompt_rows * heads);
    std::fill_n(prompt_q.data, prompt_elements, 0.0F);
    std::fill_n(prompt_out.data, prompt_elements * lanes, -99.0F);
    std::fill_n(prompt_sinks.data, prompt_rows * heads, 0.0F);
    read::ReadProgram prompt;
    check(read::ReadProgram::prepare(resolution, {lanes, prompt_rows, heads, 1U, dims, dims, rows}, false, prompt));
    for (unsigned i = 0; i < lanes; ++i) {
        auto prompt_args = args;
        prompt_args.query_rows = i == 0U ? prompt_rows : 3U;
        prompt_args.query_position = rows - prompt_args.query_rows;
        prompt_args.q.data = prompt_q.data;
        prompt_args.output.data = prompt_out.data + i * prompt_elements;
        requests.data[i] = {prompt_args, {{}, {prompt_sinks.data, heads}}, generations.data[i]};
        require(prompt.bind_lane(requests.data[i]), "invalid prompt lane");
    }
    check(prompt.enqueue(requests.data, generations.data, nullptr, 0U, stream, failed.data));
    check(cudaStreamSynchronize(stream));
    require(std::fabs(prompt_out.data[16U * heads * dims] - 2.0F * rows / (rows + 1U)) < 0.025F &&
            std::fabs(prompt_out.data[prompt_elements] - 2.0F * (rows - 2U) / (rows - 1U)) < 0.025F &&
            prompt_out.data[prompt_elements + 3U * heads * dims] == -99.0F, "ragged prompt tile crossed lane");

    values.data[std::size_t{rows} * dims - 1U] = 0x7fc0U;
    check(writer.enqueue(append.data, generations.data, physical.data, failed.data, stream));
    check(cudaStreamSynchronize(stream));
    require(*failed.data != 0U && std::memcmp(physical.data, expected.data(), expected.size()) == 0,
            "failed value pack changed slab");
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
}

void bf16_position_parity(cudaStream_t stream, bool wide) {
    namespace core = strix::cuda_core;
    constexpr core::AttentionDims dims{3U, 1U, 128U, 0.125F, 768U};
    constexpr unsigned start = 256U, pages_count = dims.max_positions / 128U;
    const unsigned rows = wide ? 641U : 258U, chunk = rows - start, window = wide ? 0U : 64U;
    const auto slab = *strix::session::resident_kv_slab_layout(kv::Form::bf16, {dims.kv_heads, dims.head_dim},
                                                             128U, pages_count);
    Managed<std::byte> physical(static_cast<std::size_t>(slab.bytes));
    Managed<std::uint32_t> pages(pages_count), position(1U);
    Managed<std::uint64_t> generation(1U);
    Managed<pack::Lane> append(1U);
    Managed<lp::kv_q::Lane> request(1U);
    Managed<unsigned> failure(1U);
    Managed<float> keys(rows * dims.head_dim), values(rows * dims.head_dim);
    Managed<__nv_bfloat16> legacy_k(dims.max_positions * dims.head_dim), legacy_v(dims.max_positions * dims.head_dim);
    const auto outputs = chunk * dims.heads * dims.head_dim;
    Managed<float> q(outputs), old_output(outputs), paged_output(outputs), sinks(chunk * dims.heads);
    for (unsigned i = 0; i < rows * dims.head_dim; ++i) {
        keys.data[i] = static_cast<float>(static_cast<int>(i % 97U) - 48) * 0.004F;
        values.data[i] = static_cast<float>(static_cast<int>(i % 69U) - 31) * 0.03F;
    }
    for (unsigned i = 0; i < outputs; ++i)
        q.data[i] = static_cast<float>(static_cast<int>(i % 47U) - 22) * 0.016F;
    std::fill_n(sinks.data, chunk * dims.heads, -0.5F);
    for (unsigned i = 0; i < pages_count; ++i) pages.data[i] = (i + 2U) % pages_count;
    *generation.data = 1U;
    *position.data = start;
    lp::KvQReadArgs args{};
    constexpr auto head_bytes = std::size_t{dims.head_dim} * sizeof(float);
    args.q = {q.data, nullptr, nullptr, nullptr, dims.heads * head_bytes, head_bytes, 0U, 0U, sizeof(float)};
    args.output = {paged_output.data, dims.heads * head_bytes, head_bytes};
    args.query_heads = dims.heads;
    args.query_rows = chunk;
    args.query_position = start;
    args.kv_position = window == 0U ? 0U : start - window + 1U;
    args.kv_rows = rows - args.kv_position;
    args.window = window;
    args.softmax_scale = dims.scale;
    slab.bind_read(args, physical.data, pages.data, 0U, pages_count);
    *request.data = {args, {{}, {sinks.data, dims.heads}}, 1U};
    *append.data = {keys.data, values.data, args.selection, 0U, 1U, rows, true};
    pack::PackProgram writer;
    require(pack::PackProgram::prepare(slab, 1U, rows, writer), "BF16 pack shape");
    check(writer.enqueue(append.data, generation.data, physical.data, failure.data, stream));
    check(core::kv_store_prepared_bf16(dims, keys.data, values.data, legacy_k.data, legacy_v.data, 0U, rows, false,
                                        stream));
    const core::PreparedBf16Flash policy{nullptr, sinks.data, 0U, window, false};
    core::PreparedPagedBf16Prefill prefill;
    check(core::PreparedPagedBf16Prefill::prepare(dims, 1U, chunk, core::FlashPipe::pad2, prefill));
    check(prefill.enqueue(request.data, generation.data, stream, failure.data));
    check(core::attention_prefill_prepared_bf16(dims, policy, q.data, legacy_k.data, legacy_v.data, start, chunk,
                                                  old_output.data, stream));
    check(cudaStreamSynchronize(stream));
    require(*failure.data == 0U && std::memcmp(paged_output.data, old_output.data, outputs * sizeof(float)) == 0,
            "BF16 paged prefill changed output bits");

    if (wide) {
        std::printf("BF16 paged prefill four-stage %d longest-first %d\n",
                    static_cast<int>(prefill.four_stage()), static_cast<int>(prefill.longest_first()));
        return;
    }
    request.data->read.query_rows = 1U;
    const auto split_bytes = core::paged_bf16_split_workspace_bytes(dims, 1U);
    const auto old_bytes = core::decode_split_workspace_bytes(dims, window);
    Managed<std::byte> split(split_bytes), old_split(old_bytes);
    check(core::attention_decode_paged_split_bf16(dims, 1U, request.data, generation.data, split.data, split_bytes,
                                                   stream, failure.data));
    check(core::decode_split_workspace_init(old_split.data, dims, window, stream));
    check(core::attention_decode_prepared_split_bf16(dims, policy, q.data, legacy_k.data, legacy_v.data, position.data,
                                                       old_output.data, old_split.data, old_bytes, stream));
    check(cudaStreamSynchronize(stream));
    require(std::memcmp(paged_output.data, old_output.data, dims.heads * head_bytes) == 0,
            "BF16 paged split changed output bits");
}

void prepared_row_pages(kv::Form form, cudaStream_t stream, bool bench = false) {
    namespace core = strix::cuda_core;
    namespace grouped = strix::attn::kv_grouped_rows;
    constexpr unsigned dim = 128U, heads = 4U, kv_heads = 2U, slots = 256U, extent = 24U;
    constexpr unsigned width = heads * dim, kv_width = kv_heads * dim, first_decode = 255U, decode_rows = 64U;
    constexpr core::AttentionDims dims{heads, kv_heads, dim, 0.125F, slots};
    const auto stride = grouped::stride(form, kv_width, dim);
    const auto block_rows = grouped::page_rows_for(form);
    const auto blocks = 1U + (slots - 1U) / block_rows;
    const auto plane_bytes = stride * block_rows;
    Managed<std::uint8_t> batch_storage(2U * blocks * plane_bytes), solo_storage(2U * blocks * plane_bytes);
    Managed<std::uintptr_t> batch_table(blocks), solo_table(blocks);
    for (unsigned block = 0U; block < blocks; ++block) {
        batch_table.data[block] = reinterpret_cast<std::uintptr_t>(
            batch_storage.data + 2U * (blocks - 1U - block) * plane_bytes);
        solo_table.data[block] = reinterpret_cast<std::uintptr_t>(solo_storage.data + 2U * block * plane_bytes);
    }
    const grouped::Pages batch_pages{batch_table.data, 0U, plane_bytes, {}, block_rows};
    const grouped::Pages solo_pages{solo_table.data, 0U, plane_bytes, {}, block_rows};
    Managed<float> q(128U * width), k(128U * kv_width), v(128U * kv_width);
    Managed<float> bias(128U * heads * extent), sink(128U * heads);
    Managed<float> batch_out(128U * width), solo_out(128U * width);
    Managed<__nv_bfloat16> linear_keys(slots * kv_width), linear_values(slots * kv_width);
    Managed<unsigned> failed(1U);
    *failed.data = 0U;
    const auto fill = [](float* data, unsigned count, unsigned period, float scale) {
        for (unsigned i = 0; i < count; ++i)
            data[i] = static_cast<float>(static_cast<int>(i % period) - static_cast<int>(period / 2U)) * scale;
    };
    fill(q.data, 128U * width, 43U, 0.03125F);
    fill(k.data, 128U * kv_width, 31U, 0.0625F);
    fill(v.data, 128U * kv_width, 39U, 0.03125F);
    fill(bias.data, 128U * heads * extent, 17U, 0.0078125F);
    fill(sink.data, 128U * heads, 5U, 0.015625F);
    const auto policy = [&](unsigned row) {
        return core::PreparedBf16Flash{bias.data + row * heads * extent, sink.data + row * heads,
                                       extent, 65U, true};
    };
    const auto append = [&](grouped::Pages pages, unsigned first, unsigned count, unsigned row, float* out) {
        check(core::append_attention_prepared_paged(dims, policy(row), q.data + row * width,
            k.data + row * kv_width, v.data + row * kv_width, pages, form, first, count,
            out + row * width, stream, failed.data));
    };
    unsigned bound = 0U;
    for (const unsigned count : {128U, first_decode - 128U}) {
        append(batch_pages, bound, count, 0U, batch_out.data);
        if (form == kv::Form::bf16) {
            check(core::append_attention_prepared_bf16(dims, policy(0U), q.data, k.data, v.data,
                linear_keys.data, linear_values.data, bound, count, solo_out.data, stream,
                core::FlashPipe::pad2, failed.data));
        } else {
            append(solo_pages, bound, count, 0U, solo_out.data);
        }
        check(cudaStreamSynchronize(stream));
        require(*failed.data == 0U, "prepared paged prefill failed");
        require(std::memcmp(batch_out.data, solo_out.data, count * width * sizeof(float)) == 0,
                "prepared paged prefill changed output for the same operands");
        bound += count;
    }
    std::array<grouped::Lane, decode_rows> lanes{};
    for (unsigned row = 0U; row < decode_rows; ++row) lanes[row] = {batch_pages, first_decode + row};
    const core::PreparedBf16LaneImages images{q.data, k.data, v.data, bias.data, sink.data, batch_out.data};
    const auto run_batch = [&] {
        check(core::append_attention_prepared_paged_lanes(dims, policy(0U), images, lanes, form, stream, failed.data));
    };
    run_batch();
    for (unsigned row = 0U; row < decode_rows; ++row) {
        if (form == kv::Form::bf16) {
            check(core::append_attention_prepared_bf16(dims, policy(row), q.data + row * width,
                k.data + row * kv_width, v.data + row * kv_width, linear_keys.data, linear_values.data,
                first_decode + row, 1U, solo_out.data + row * width, stream, core::FlashPipe::pad2, failed.data));
        } else {
            append(solo_pages, first_decode + row, 1U, row, solo_out.data);
        }
    }
    check(cudaStreamSynchronize(stream));
    require(*failed.data == 0U, "prepared paged wide verify failed");
    require(std::memcmp(batch_out.data, solo_out.data, decode_rows * width * sizeof(float)) == 0,
            "prepared paged batch changed output across ring wrap");
    if (form == kv::Form::bf16) {
        for (unsigned row = 0U; row < slots; ++row) {
            require(std::memcmp(batch_pages.row(row, false, stride), linear_keys.data + row * kv_width, stride) == 0 &&
                    std::memcmp(batch_pages.row(row, true, stride), linear_values.data + row * kv_width, stride) == 0,
                    "physical page permutation changed BF16 cache bits");
        }
    }
    if (!bench) {
        // Every grouped form: the captured step-lane route is the one served verify windows and
        // speculative rounds replay. Start both arms with identical live storage and distinct page order.
        for (unsigned row = 0U; row < slots; ++row)
            for (const bool value : {false, true})
                std::memcpy(solo_pages.row(row, value, stride), batch_pages.row(row, value, stride), stride);
        Managed<strix::state::SlotEntry> directory(2U);
        directory.data[0] = {reinterpret_cast<std::uintptr_t>(batch_table.data), 0U, 0U, slots, 0U};
        directory.data[1] = {reinterpret_cast<std::uintptr_t>(solo_table.data), 0U, 0U, slots, 0U};
        Managed<unsigned> positions(3U), slot_ids(3U), valid(3U);
        const auto capture = [&](auto work) {
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            work();
            cudaGraph_t graph{};
            check(cudaStreamEndCapture(stream, &graph));
            cudaGraphExec_t executable{};
            check(cudaGraphInstantiate(&executable, graph, 0U));
            check(cudaGraphDestroy(graph));
            return executable;
        };
        const auto compare = [&](unsigned count) {
            check(cudaStreamSynchronize(stream));
            require(*failed.data == 0U, "prepared paged replay failed");
            require(std::memcmp(batch_out.data, solo_out.data, count * width * sizeof(float)) == 0,
                    "prepared paged replay changed output bits");
            for (unsigned row = 0U; row < slots; ++row)
                for (const bool value : {false, true})
                    require(std::memcmp(batch_pages.row(row, value, stride), solo_pages.row(row, value, stride),
                                        stride) == 0, "prepared paged replay changed cache bytes");
        };
        const auto single = capture([&] {
            check(core::append_attention_prepared_paged(dims, policy(0U), q.data, k.data, v.data,
                batch_pages, form, 0U, 1U, batch_out.data, stream, failed.data, positions.data));
        });
        constexpr unsigned single_position = first_decode + 1U;
        *positions.data = single_position;
        check(cudaGraphLaunch(single, stream));
        append(solo_pages, single_position, 1U, 0U, solo_out.data);
        compare(1U);
        check(cudaGraphExecDestroy(single));

        const strix::attn::PagedStepLanes replay{
            {positions.data, slot_ids.data, valid.data, directory.data, 1U, 2U, 3U},
            {0U, 0U}, batch_pages, 0U, 3U};
        const auto batched = capture([&] {
            check(core::append_attention_prepared_paged_step_lanes(dims, policy(0U), images, replay, form,
                                                                   stream, failed.data));
        });
        valid.data[0] = valid.data[1] = strix::state::kLaneWrites;
        valid.data[2] = 0U;
        positions.data[2] = slot_ids.data[2] = UINT32_MAX;
        for (unsigned slot = 0U; slot < 2U; ++slot) {
            const unsigned position = first_decode + slot * grouped::page_rows;
            positions.data[0] = position;
            positions.data[1] = position + 1U;
            slot_ids.data[0] = slot_ids.data[1] = slot;
            std::fill_n(batch_out.data + 2U * width, width, -99.0F);
            const auto reference = slot == 0U ? solo_pages : batch_pages;
            check(cudaGraphLaunch(batched, stream));
            append(reference, position, 1U, 0U, solo_out.data);
            append(reference, position + 1U, 1U, 1U, solo_out.data);
            compare(2U);
            require(std::all_of(batch_out.data + 2U * width, batch_out.data + 3U * width,
                                [](float value) { return value == 0.0F; }), "padding read an invalid paged slot");
        }
        check(cudaGraphExecDestroy(batched));

        // One staged verify window: eight consecutive positions of one slot that cross a page
        // boundary and the ring wrap (slots 252..255 then 0..3), and one padding lane.
        constexpr unsigned window_rows = 8U, window_lanes = window_rows + 1U;
        constexpr unsigned window_first = 2U * slots - 4U;
        static_assert(window_first > first_decode + grouped::page_rows + 1U, "positions only advance");
        Managed<unsigned> window_positions(window_lanes), window_slots(window_lanes), window_valid(window_lanes);
        for (unsigned lane = 0U; lane < window_rows; ++lane) {
            window_positions.data[lane] = window_first + lane;
            window_slots.data[lane] = 0U;
            window_valid.data[lane] = strix::state::kLaneWrites;
        }
        window_positions.data[window_rows] = window_slots.data[window_rows] = UINT32_MAX;
        window_valid.data[window_rows] = 0U;
        const strix::attn::PagedStepLanes verify{
            {window_positions.data, window_slots.data, window_valid.data, directory.data, 1U, 2U, window_lanes},
            {0U, 0U}, batch_pages, 0U, window_lanes};
        const auto staged = capture([&] {
            check(core::append_attention_prepared_paged_step_lanes(dims, policy(0U), images, verify, form,
                                                                   stream, failed.data));
        });
        std::fill_n(batch_out.data + window_rows * width, width, -99.0F);
        check(cudaGraphLaunch(staged, stream));
        for (unsigned lane = 0U; lane < window_rows; ++lane)
            append(solo_pages, window_first + lane, 1U, lane, solo_out.data);
        compare(window_rows);
        require(std::all_of(batch_out.data + window_rows * width, batch_out.data + window_lanes * width,
                            [](float value) { return value == 0.0F; }), "window padding read an invalid paged slot");
        check(cudaGraphExecDestroy(staged));
        const auto replayed = kv::name(form);
        std::printf("prepared paged %.*s graph replay: 2 lanes x 2 slots + %u-row window across page and ring wrap OK\n",
                    static_cast<int>(replayed.size()), replayed.data(), window_rows);
    }
    const auto name = kv::name(form);
    std::printf("prepared paged %.*s prefill and %u-row ring wrap OK\n",
                static_cast<int>(name.size()), name.data(), decode_rows);
    if (bench) {
        constexpr unsigned repeats = 32U;
        cudaEvent_t start{}, stop{};
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        check(cudaEventRecord(start, stream));
        for (unsigned i = 0U; i < repeats; ++i) run_batch();
        check(cudaEventRecord(stop, stream));
        check(cudaEventSynchronize(stop));
        float ms = 0.0F;
        check(cudaEventElapsedTime(&ms, start, stop));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
        std::printf("prepared paged %.*s: %.3f us / %u rows, window 65\n",
                    static_cast<int>(name.size()), name.data(), static_cast<double>(ms) * 1000.0 / repeats, decode_rows);
    }
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    if (device.major < 8) return 77;
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench-prepared-paged") == 0;
    for (const bool native : {false, true}) {
        fixture(kv::Form::int8_token, 128U, 3U, native, stream);
        fixture(kv::Form::e4m3_e8m0_g32, 128U, 3U, native, stream);
        fixture(kv::Form::nvfp4_g16_row, 256U, 6U, native, stream);
    }
    bf16_position_parity(stream, false);
    bf16_position_parity(stream, true);
    for (const auto form : {kv::Form::bf16, kv::Form::e4m3_e8m0_g32, kv::Form::int8_token,
                            kv::Form::int4_g16, kv::Form::nvfp4_g16_row, kv::Form::nvfp4_g16_paged})
        prepared_row_pages(form, stream, bench);
    check(cudaStreamDestroy(stream));
}
