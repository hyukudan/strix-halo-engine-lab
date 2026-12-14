// No model weights. Run a local pair over the checked in-memory transport or
// give each machine its rank and USB4 transport to exercise the real rings.
#include "strix/device/runtime.hpp"
#include "strix/dist/lockstep_head_hip.hpp"
#include "strix/dist/lockstep_hybrid_hip.hpp"
#include "strix/dist/lockstep_target_hip.hpp"
#include "strix/dist/lockstep_witness_hip.hpp"
#include "strix/model_content_hash.hpp"
#include <sstream>
#include "strix/hip_launch_context.hpp"
#include "strix/q51_known_rows.hpp"
#include "strix/spec/mtp/hip_mtp_draft_head.hpp"
#include "strix/spec/mtp/hip_mtp_fast_draft.hpp"
#include "strix/hip_check.hpp"
#include "moe_core/lockstep_ep_hip.hpp"
#include <cstring>
#include <vector>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <future>
#include <string>
#include <string_view>

namespace {
using namespace strix;
using namespace strix::dist;
using namespace strix::dist::lockstep;
using device::native::Buffer;
constexpr unsigned rows = 7, width = 129, half = 127, support = 16;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class T, std::size_t N>
void upload(Buffer<T>& device, const std::array<T, N>& input, hipStream_t stream) {
    hip_check(hipMemcpyAsync(device.data(), input.data(), sizeof(input), hipMemcpyHostToDevice, stream));
}
template <class T, std::size_t N>
void download(std::array<T, N>& output, const Buffer<T>& device, hipStream_t stream) {
    hip_check(hipMemcpyAsync(output.data(), device.data(), sizeof(output), hipMemcpyDeviceToHost, stream));
}

// Both local ranks share one physical device. A synchronous allocation
// on the lagging rank may wait for every stream, including a peer already
// polling for this rank. Finish fixture setup before starting each batch.
void ready(LockstepLink& link, unsigned batch) {
    if (link.transport().in_process())
        link.agree(std::as_bytes(std::span(&batch, 1U)), "in-process fixture setup");
}

void witness(hipStream_t stream) {
    // Replayed inputs must be retained, not the rows seen on the host
    // while capturing. Use a byte copy as the full test projector.
    constexpr unsigned cols = 8U;
    Buffer<float> slab(2U * cols);
    LogitWitness tape(2U * cols, cols, 6U, true, [](const std::uint16_t* input, float* output, hipStream_t queue) {
        hip_check(hipMemcpyAsync(output, input, cols * sizeof(float), hipMemcpyDeviceToDevice, queue));
    });
    const auto view = [&](unsigned r) {
        struct Row { std::uintptr_t address, bytes; };
        return Row{reinterpret_cast<std::uintptr_t>(slab.data() + r * cols), cols * sizeof(float)};
    };
    hipGraph_t capture{};
    hipGraphExec_t executable{};
    hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    LogitWitness::record(false, 1U, stream, view); // A serial graph is outside this window.
    LogitWitness::record(true, 2U, stream, view);
    hip_check(hipStreamEndCapture(stream, &capture));
    hip_check(hipGraphInstantiate(&executable, capture, nullptr, nullptr, 0));
    std::array<float, 2U * cols> input{};
    std::ostringstream expected, observed;
    for (unsigned pass = 0; pass < 3U; ++pass) {
        for (unsigned i = 0; i < input.size(); ++i) input[i] = float(i + pass * 32U);
        upload(slab, input, stream);
        hip_check(hipGraphLaunch(executable, stream));
        hip_check(hipStreamSynchronize(stream));
        for (unsigned r = 0; r < 2U; ++r) {
            const auto bytes = std::as_bytes(std::span(input).subspan(r * cols, cols));
            expected << "lockstep-logits-v1 ordinal=" << pass * 2U + r << " row=" << r
                     << " rows=2 vocab=8 sha256=" << model_content_identity_hex(sha256_bytes(bytes)) << '\n';
        }
    }
    tape.finish(observed);
    require(observed.str() == expected.str(), "logit witness replay");
    hip_check(hipGraphLaunch(executable, stream));
    bool refused = false;
    try { tape.finish(observed); } catch (const std::runtime_error&) { refused = true; }
    hip_check(hipGraphExecDestroy(executable));
    hip_check(hipGraphDestroy(capture));
    require(refused, "logit witness overflow");
}

// The same packed banks and fixed routes feed a replicated union and a
// four-phase pair. Expert zero is shared by all rows, with shuffled slots.
void routed(LockstepLink& link) {
    constexpr unsigned h = 512, inner = 512, k = 8, e = 17, max_rows = 8;
    const auto queue = link.stream();
    Buffer<unsigned> routes(max_rows * k), errors(2);
    Buffer<float> scales(max_rows * k), raw(max_rows * h), slots(max_rows * k * inner * 2U);
    Buffer<std::uint16_t> input(max_rows * h), output(max_rows * h);
    Buffer<std::byte> plan(q51_known_rows::exact_union_layout(max_rows, e, k).bytes);
    Buffer<unsigned char> gate(e * inner * h / 256U * 144U), up(gate.span().size()), down(e * h * inner / 32U * 24U);
    unsigned seed = 41;
    auto random = [&] { return seed = seed * 1664525U + 1013904223U; };
    for (auto* bank : {&gate, &up, &down}) {
        std::vector<unsigned char> bytes(bank->span().size());
        for (auto& byte : bytes) byte = static_cast<unsigned char>(random() >> 24U);
        for (std::size_t offset = 0; offset < bytes.size(); offset += bank == &down ? 24U : 144U) {
            bytes[offset + 1U] = 0x18U;
            bytes[offset + 3U] = 0x14U;
        }
        hip_check(hipMemcpy(bank->data(), bytes.data(), bytes.size(), hipMemcpyHostToDevice));
    }
    std::array<unsigned, max_rows * k> ids{};
    std::array<float, max_rows * k> weights{};
    std::array<std::uint16_t, max_rows * h> inputs{};
    for (auto& token : inputs) token = static_cast<std::uint16_t>(0x3e00U + (random() >> 24U));
    for (unsigned r = 0; r < max_rows; ++r)
        for (unsigned j = 0; j < k; ++j) {
            const unsigned p = r * k + (j + r) % k;
            ids[p] = j == 0 ? 0U : 1U + ((j * 3U + r * 5U) % (e - 1U));
            weights[p] = float(1U + (random() >> 24U)) / 1024.0F;
        }
    upload(routes, ids, queue);
    upload(input, inputs, queue);
    hip_check(hipMemsetAsync(errors.data(), 0, 8U, queue));
    HipLaunchContext context;
    context.stream = queue;
    context.deferred_moe_status.arena_base = reinterpret_cast<std::uintptr_t>(errors.data());
    context.deferred_moe_status.arena_bytes = 8U;
    context.deferred_moe_status.execution_identity = 1U;
    context.deferred_moe_status.allocation_generation = 1U;
    HipLaunchScope scope(context);
    using Image = std::array<float, max_rows * h>;
    for (unsigned test = 0; test < 5U; ++test) {
        const bool columns = test == 4U;
        const auto mode = test < 2U || columns ? WireMode::exact_slots :
            test == 2U ? WireMode::fast_fp32_reduce : WireMode::fast_bf16_reduce;
        LockstepTarget target(link, {h, k, e, max_rows, 256, mode, columns ? max_rows * h * 2U : 0U},
            [](coop::Slice, const void*, unsigned, ExecutionBufferAddress, hipStream_t) {}, true);
        target.binding().routed.balance_tiles = test == 1U;
        target.binding().down_columns = columns;
        ready(link, 4U + test);
        Image prefix{};
        for (auto count : {1U, 4U, 8U}) {
            const auto body = [&] {
                enqueue_packed_experts({h, inner, e, k, count, gate.data(), up.data(), down.data(), input.data(),
                    routes.data(), scales.data(), output.data(), slots.data(), raw.data(), plan.data()});
            };
            const auto read = [&] {
                Image image{};
                std::array<unsigned, 2> status{};
                hip_check(hipMemcpyAsync(image.data(), raw.data(), count * h * 4U, hipMemcpyDeviceToHost, queue));
                download(status, errors, queue);
                hip_check(hipStreamSynchronize(queue));
                require(status[0] == 0U && status[1] == 0U, "native expert status");
                return image;
            };
            Image reference{};
            const auto parts = mode == WireMode::exact_slots ? 1U : 2U;
            for (unsigned owner = 0; owner < parts; ++owner) {
                auto selected = weights;
                for (unsigned i = 0; parts == 2U && i < count * k; ++i) {
                    unsigned lower = 0;
                    for (unsigned j = 0; j < k; ++j) lower += ids[i / k * k + j] < ids[i];
                    if ((lower >= k / 2U) != (owner == 1U)) selected[i] = 0.0F;
                }
                upload(scales, selected, queue);
                body();
                const auto partial = read();
                for (unsigned j = 0; j < count * h; ++j) {
                    const unsigned bits = std::bit_cast<unsigned>(partial[j]);
                    const auto rounded = (bits + 0x7fffU + ((bits >> 16U) & 1U)) & 0xffff0000U;
                    reference[j] += mode == WireMode::fast_bf16_reduce ? std::bit_cast<float>(rounded) : partial[j];
                }
            }
            upload(scales, weights, queue);
            ExecutionScope binding(target.binding());
            for (unsigned trial = 0; trial < 8; ++trial) {
                hip_check(hipMemsetAsync(raw.data(), 0xff, raw.span().size_bytes(), queue));
                target.binding().replay(71U, count, target.binding().routed_messages(), body);
                const auto actual = read();
                require(std::memcmp(reference.data(), actual.data(), sizeof(reference)) == 0, "native expert dot bits");
                if (count == 1U) prefix = actual;
                require(std::memcmp(prefix.data(), actual.data(), h * sizeof(float)) == 0, "proposal changed a prefix");
            }
        }
        link.quiesce(queue);
        require(target.captures() == (columns ? 6U : 12U) && target.launches() == 24U,
                "native expert phase count");
    }
    require(link.traffic().experts == 120U && !link.prepost_misses(), "native expert count");
}

void rounded_dot_images(LockstepLink& link) {
    namespace ep = moe_core::lockstep_ep;
    constexpr unsigned height = 3U, k = 4U, channels = 66U, n = height * k;
    const auto rank = link.rank();
    const auto stream = link.stream();
    constexpr auto capacity = wire_bytes(WireMode::exact_slots, height, channels, k);
    Buffer<unsigned> tx(capacity / 4U), rx(capacity / 4U), left(1), status(1), order(n), map(n);
    Buffer<float> scales(n), raw(n * channels), output(height * channels);
    std::array<unsigned, n> indices{}, owners{};
    std::array<float, n> weights{};
    std::array<float, n * channels> dots{};
    for (unsigned i = 0; i < n; ++i) {
        indices[i] = (i % k) * height + i / k;
        owners[i] = owner_slot(i, n / 2U);
        weights[i] = float(i + 1U) * 0.03125F;
    }
    upload(order, indices, stream);
    upload(map, owners, stream);
    upload(scales, weights, stream);
    upload(left, std::array<unsigned, 1>{n / 2U}, stream);
    hip_check(hipMemsetAsync(status.data(), 0, sizeof(unsigned), stream));
    moe_core::device_grouped::Args args{};
    args.rows = height;
    args.top_k = k;
    args.workspace = {nullptr, raw.data(), channels, 0U};
    args.out.failure = status.data();
    const moe_core::grouped_rows::CombineArgs combine{raw.data(), channels, order.data(), scales.data(),
        height, k, channels, output.data(), channels, status.data()};
    LockstepGraph replay(link);
    ready(link, 3U);
    for (unsigned trial = 0; trial < 8U; ++trial) {
        for (unsigned i = 0; i < dots.size(); ++i)
            dots[i] = std::bit_cast<float>(0x3e000000U + ((i + trial * 5U + rank * 13U) % 512U) * 0x8000U +
                                           ((i % 3U) - 1U));
        upload(raw, dots, stream);
        std::array<unsigned, height * channels> reference{};
        for (bool compact : {false, true}) {
            const auto bytes = compact ? rounded_slot_bytes(height, channels, k) : capacity;
            replay.run(20U + unsigned(compact), height, 1U, [&] {
                const auto words = static_cast<unsigned>(bytes / 4U);
                ep::pack_lockstep_slots_kernel<<<(words + 255U) / 256U, 256, 0, stream>>>(
                    args, rank, left.data(), tx.data(), words, compact);
                hip_check(hipGetLastError());
                link.exchange(stream, tx.data(), rx.data(), bytes, 0U, {3U, 1U, trial});
                ep::lockstep_combine_exact_kernel<<<dim3(1, height), 256, 0, stream>>>(combine,
                    {rank_part(0, rank, tx.data(), rx.data()), rank_part(1, rank, tx.data(), rx.data()),
                     map.data(), channels, compact}, left.data(), status.data());
                hip_check(hipGetLastError());
            });
            std::array<unsigned, height * channels> actual{};
            hip_check(hipMemcpyAsync(actual.data(), output.data(), sizeof(actual), hipMemcpyDeviceToHost, stream));
            hip_check(hipStreamSynchronize(stream));
            if (!compact) reference = actual;
            else require(actual == reference && actual.front(), "rounded dot image differs");
        }
    }
    std::array<unsigned, 1> error{};
    download(error, status, stream);
    hip_check(hipStreamSynchronize(stream));
    require(!error[0], "rounded slot status");
    dots[0] = std::bit_cast<float>(0x7f800001U);
    upload(raw, dots, stream);
    ep::pack_lockstep_slots_kernel<<<1, 256, 0, stream>>>(args, rank, left.data(), tx.data(), 128U, true);
    hip_check(hipGetLastError());
    download(error, status, stream);
    hip_check(hipStreamSynchronize(stream));
    require(error[0], "non-finite compact dot accepted");
}

// Poison every nonlocal operand. The integer-valued fixture has an exact
// scalar sum, including at the seam of both interleaved GDN bands.
void output_sums(LockstepLink& link) {
    constexpr unsigned features = 4096U, n = 48U, height = 8U;
    const auto stream = link.stream();
    Buffer<unsigned char> weights(n * (features / 32U) * 34U);
    Buffer<float> input(height * features);
    Buffer<std::uint16_t> result(height * n);
    HybridJoin join(link, features * height * 2U);
    LockstepGraph replay(link);
    const auto code = [](unsigned c, unsigned f) {
        return static_cast<int>((c * 7U + f * 13U + f / 31U) % 17U) - 8;
    };
    const auto value = [](unsigned r, unsigned f) {
        return static_cast<int>((r * 13U + f * 5U + f / 17U) % 11U) - 5;
    };
    std::array<unsigned char, n * (features / 32U) * 34U> bank{};
    for (unsigned c = 0; c < n; ++c) {
        for (unsigned f = 0; f < features; ++f) {
            const unsigned block = (c * features + f) / 32U * 34U;
            bank[block + 1U] = 0x3cU;
            bank[block + 2U + f % 32U] = static_cast<unsigned char>(code(c, f));
        }
    }
    upload(weights, bank, stream);
    std::array<std::uint16_t, n * height> reference{}, actual{};
    for (unsigned r = 0; r < height; ++r) {
        for (unsigned c = 0; c < n; ++c) {
            int sum = 0;
            for (unsigned f = 0; f < features; ++f) sum += code(c, f) * value(r, f);
            reference[r * n + c] = weight::scalar_float::bf16_encode(static_cast<float>(sum));
        }
    }
    ready(link, 8U);
    for (unsigned groups : {1U, 2U}) {
        std::array<float, height * features> x{};
        for (unsigned i = 0; i < x.size(); ++i) {
            const auto f = i % features;
            const auto owner = f / (features / (2U * groups)) % 2U;
            x[i] = owner == link.rank() ? static_cast<float>(value(i / features, f)) :
                std::bit_cast<float>(0x7fc00000U);
        }
        upload(input, x, stream);
        for (unsigned count : {1U, 2U, 4U, 8U}) {
            OutputProjection view{weights.data(), count, groups, features, n};
            for (unsigned r = 0; r < count; ++r) {
                view.input[r] = input.data() + r * features;
                view.output[r] = result.data() + r * n;
            }
            for (unsigned trial = 0; trial < 8U; ++trial) {
                hip_check(hipMemsetAsync(result.data(), 0xff, result.span().size_bytes(), stream));
                const bool columns = trial >= 4U;
                upload(input, x, stream);
                if (columns) replay.run(50U + groups, count, 2U, [&] { join.project_columns(view); });
                else replay.run(40U + groups, count, 1U, [&] { join.project_sum(view); });
                download(actual, result, stream);
                hip_check(hipStreamSynchronize(stream));
                require(std::equal(actual.begin(), actual.begin() + n * count, reference.begin()), "output-sum bits");
                require(std::all_of(actual.begin() + n * count, actual.end(), [](auto v) { return v == 0xffffU; }),
                    "output-sum stray store");
            }
        }
    }
    link.quiesce(stream);
    require(!join.failures() && replay.launches() == 64U && replay.captures() == 48U, "output projection replay");
}

// Compact chain heads need probabilities as well as a token. Test odd
// block counts, a ragged last block, unsorted real token IDs, a cross-rank
// tie and a moving vocabulary. Exercise a distinct proposal stream on physical pairs.
void selector(LockstepLink& link) {
    constexpr unsigned h = 128U, vocab = 4127U;
    device::native::StreamOwner owner;
    const auto queue = link.transport().in_process() ? link.stream() : owner.get();
    LockstepSelector exchange(link, vocab);
    std::vector<std::uint8_t> weights(vocab * (h / 32U) * 34U);
    for (unsigned block = 0; block < vocab * h / 32U; ++block) {
        auto* q = weights.data() + std::size_t{block} * 34U;
        q[1] = 0x20U;
        for (unsigned k = 0; k < 32U; ++k)
            q[k + 2U] = static_cast<std::uint8_t>((block * 31U + k * 11U + block / 13U) % 251U);
    }
    Buffer<std::uint8_t> bank(weights.size());
    Buffer<std::uint16_t> input(h);
    hip_check(hipMemcpyAsync(bank.data(), weights.data(), weights.size(), hipMemcpyHostToDevice, queue));
    HipMtpDraftHeadConfig config{h, vocab, 3U, false, {}, 40U, true};
    for (unsigned i = 0; i < 4087U; ++i) config.base_tokens.push_back(vocab - 1U - i);
    for (bool q4 : {false, true}) for (bool second : {false, true}) {
        config.q4 = q4;
        config.runner_up = second;
        config.selector = nullptr;
        HipMtpDraftHead native(bank.data(), config, queue);
        config.selector = &exchange;
        HipMtpDraftHead paired(bank.data(), config, queue);
        ready(link, 500U + unsigned(second));
        for (unsigned round = 0; round < 8U; ++round) {
            std::array<unsigned, 5> next{};
            for (unsigned j = 0; j < next.size(); ++j) next[j] = 5U * round + j;
            native.observe(next);
            paired.observe(next);
            native.begin_chain();
            paired.begin_chain();
            std::array<std::uint16_t, h> x{};
            if (round) for (unsigned j = 0; j < h; ++j)
                x[j] = static_cast<std::uint16_t>(0x3e00U + (j * 47U + round * 137U) % 512U);
            upload(input, x, queue);
            for (unsigned depth = 0; depth < 3U; ++depth) {
                // Both ranks share the same command processor in the local
                // fixture. Keep graph setup out of a queued peer wait.
                ready(link, 600U + round * 3U + depth);
                native.launch(input.data(), depth, queue);
                paired.launch(input.data(), depth, queue);
            }
            hip_check(hipStreamSynchronize(queue));
            require(native.read(3U) == paired.read(3U), "MTP selector token mismatch");
            for (unsigned d = 0; d < 3U; ++d) {
                require(std::bit_cast<unsigned>(native.probability(d)) ==
                        std::bit_cast<unsigned>(paired.probability(d)), "MTP normalizer mismatch");
                require(std::bit_cast<unsigned>(native.runner_up_probability(d)) ==
                        std::bit_cast<unsigned>(paired.runner_up_probability(d)), "MTP runner-up mismatch");
            }
        }
        link.quiesce(link.stream());
    }
    require(!exchange.divergence_traps() && !exchange.hidden_drifts() && exchange.launches() == 96U &&
            !link.prepost_misses(), "MTP selector receipt");
}

// Exercise the actual one-token FFN kernels without model assets. Only
// experts 0..7 are addressed. The same Q8 bytes serve all three matrices.
void draft_projections(LockstepLink& link) {
    constexpr HipMtpFfnGeometry g{2048U, 512U, 256U, 8U};
    constexpr unsigned attention = 4096U, q = 2U * attention, kv = 512U, total = q + 2U * kv;
    constexpr unsigned size = total * (g.hidden / 32U) * 34U;
    static_assert(total >= g.top_k * g.intermediate);
    device::native::StreamOwner owner;
    const auto queue = link.transport().in_process() ? link.stream() : owner.get();
    LockstepSelector exchange(link, 1024U, spec::DraftTrunk::all);
    Buffer<float> projected(total), joined(total);
    Buffer<std::uint8_t> bank(size);
    Buffer<std::uint16_t> input(g.hidden), reference(g.hidden), actual(g.hidden);
    Buffer<float> scalar(g.hidden), weights(g.top_k), work(hip_mtp_fast_moe_workspace_floats_for(g));
    Buffer<unsigned> routes(g.top_k), status(1U);
    std::vector<std::uint8_t> bytes(size);
    for (unsigned i = 0; i < size; i += 34U) {
        bytes[i + 1U] = 0x18U;
        for (unsigned j = 2; j < 34U; ++j) bytes[i + j] = static_cast<std::uint8_t>((i / 17U + j * 13U) % 251U);
    }
    const std::array<unsigned, g.top_k> ids{7, 0, 5, 6, 2, 1, 4, 3};
    const std::array<float, g.top_k> mix{0.25F, 0.125F, 0.125F, 0.125F, 0.125F, 0.125F, 0.0625F, 0.0625F};
    upload(routes, ids, queue);
    upload(weights, mix, queue);
    hip_check(hipMemcpyAsync(bank.data(), bytes.data(), size, hipMemcpyHostToDevice, queue));
    hip_check(hipMemsetAsync(status.data(), 0, sizeof(unsigned), queue));
    hip_check(hipMemsetAsync(scalar.data(), 0, g.hidden * sizeof(float), queue));
    const auto before = link.traffic().trunk;
    for (unsigned pass = 0; pass < 6U; ++pass) {
        std::array<std::uint16_t, g.hidden> x{}, expected{}, result{};
        for (unsigned i = 0; i < g.hidden; ++i)
            x[i] = static_cast<std::uint16_t>(0x3e00U + (i * 47U + pass * 137U) % 512U);
        upload(input, x, queue);
        HipMtpFastMoeViews v{input.data(), routes.data(), weights.data(), bank.data(), bank.data(), bank.data(),
            bank.data(), bank.data(), bank.data(), scalar.data(), work.data(), reference.data(), status.data(), g};
        launch_hip_mtp_fast_moe(v, queue);
        hip_check(hipMemsetAsync(work.data(), 0xff, work.span().size_bytes(), queue));
        hip_check(hipMemsetAsync(actual.data(), 0xff, actual.span().size_bytes(), queue));
        ready(link, 700U + pass);
        v.output = actual.data();
        launch_hip_mtp_fast_moe(v, queue, &exchange);
        download(expected, reference, queue);
        download(result, actual, queue);
        std::array<unsigned, 1> error{};
        download(error, status, queue);
        hip_check(hipStreamSynchronize(queue));
        require(!error[0] && expected == result, "MTP FFN projection bits");

        // Use three adjacent test matrices to exercise the grouped FP32
        // join and row offsets, then project the joined row to BF16.
        ready(link, 710U + pass);
        hip_check(hipMemsetAsync(joined.data(), 0xff, joined.span().size_bytes(), queue));
        const auto project = [&](unsigned start, unsigned count) {
            const auto part = spec::draft_slice(count, link.rank());
            const auto* matrix = bank.data() + start * (g.hidden / 32U) * 34U;
            launch_hip_mtp_draft_q8_gemv(input.data(), true, matrix, g.hidden, count, projected.data() + start, false, queue);
            launch_hip_mtp_draft_q8_gemv(input.data(), true, matrix, g.hidden, part.count,
                joined.data() + start + part.first, false, queue, false, nullptr, part.first);
        };
        project(0, q);
        project(q, kv);
        project(q + kv, kv);
        exchange.gather({spec::DraftPlane::split(joined.data(), q), spec::DraftPlane::split(joined.data() + q, kv),
            spec::DraftPlane::split(joined.data() + q + kv, kv)}, queue);
        const auto part = spec::draft_slice(g.hidden, link.rank());
        launch_hip_mtp_draft_q8_gemv(projected.data(), false, bank.data(), attention, g.hidden, reference.data(), true, queue);
        launch_hip_mtp_draft_q8_gemv(joined.data(), false, bank.data(), attention, part.count, actual.data() + part.first,
            true, queue, false, nullptr, part.first);
        exchange.gather({spec::DraftPlane::split(actual.data(), g.hidden)}, queue);
        std::array<float, total> full{}, split{};
        download(full, projected, queue);
        download(split, joined, queue);
        download(expected, reference, queue);
        download(result, actual, queue);
        hip_check(hipStreamSynchronize(queue));
        require(std::memcmp(full.data(), split.data(), sizeof(full)) == 0 && expected == result, "MTP attention projection bits");
    }
    link.quiesce(link.stream());
    require(link.traffic().trunk - before == 24U && !link.prepost_misses(), "MTP draft exchange receipt");
}

void run(unsigned rank, OpenedTransport transport) {
    // Co-resident ranks need independent queues during peer waits.
    // Keep streams nonblocking so a legacy-stream operation on one rank
    // cannot invalidate graph capture on the other.
    struct FixtureStream {
        hipStream_t handle{};
        ~FixtureStream() { if (handle) (void)hipStreamDestroy(handle); }
    } owner;
    if (transport.host && transport.host->in_process()) {
        int low = 0, high = 0;
        hip_check(hipDeviceGetStreamPriorityRange(&low, &high));
        hip_check(hipStreamCreateWithPriority(&owner.handle, hipStreamNonBlocking, rank ? high : low));
    } else {
        hip_check(hipStreamCreateWithFlags(&owner.handle, hipStreamNonBlocking));
    }
    const auto stream = owner.handle;
    LockstepLink link(std::move(transport), rank, 131072U, stream);
    PairAbortOnUnwind guard(&link.transport(), rank);
    LockstepGraph graph(link);
    LockstepDraft drafter(link, true);
    Buffer<float> hidden(rows * width), values(rows * support);
    Buffer<unsigned> ids(rows * support), failure(1), echo(1);
    Buffer<HipGreedyRowsPartial> candidates(rows);
    Buffer<HipGreedyRowsReply> replies(rows);
    Buffer<unsigned char> send(65536U), recv(65536U);
    LockstepHead head(link, 2U * half, width * sizeof(float),
        [&](coop::Slice slice, const void*, unsigned count, ExecutionBufferAddress partials, hipStream_t queue) {
            require(slice.first == rank * half && slice.count == half, "greedy slice");
            hip_check(hipMemcpyAsync(reinterpret_cast<void*>(partials.address), candidates.data(),
                sizeof(HipGreedyRowsPartial) * count, hipMemcpyDeviceToDevice, queue));
        });
    std::array<HipGreedyRowsPartial, rows> picks{};
    for (unsigned r = 0; r < rows; ++r)
        picks[r] = {float(rank * (r % 2U)), r + 3U, 0U, 1U};
    upload(candidates, picks, stream);
    hip_check(hipMemsetAsync(failure.data(), 0, sizeof(unsigned), stream));
    hip_check(hipMemsetAsync(hidden.data(), 0, hidden.span().size_bytes(), stream));

    ready(link, 1U);
    // Vary both sizes across the eager/graph boundary, then alternate two
    // different graph owners. A 3-message target cycles through every phase.
    for (unsigned i = 0; i < 20U; ++i) {
        const auto bytes = i < 10U ? 4096U : 65536U;
        hip_check(hipMemsetAsync(send.data(), int(rank + i), bytes, stream));
        const auto body = [&] {
            for (unsigned m = 0; m < 2; ++m)
                link.exchange(stream, send.data(), recv.data(), bytes, 0U, {2U, m, i});
            head.enqueue(hidden.data(), rows, i, 0U, replies.data(), stream);
        };
        if (i == 19U) ready(link, 100U);
        if (i == 0U || i == 19U) body();
        else graph.run(bytes, rows, 3U, body);
        std::array<HipGreedyRowsReply, rows> result{};
        download(result, replies, stream);
        unsigned char tail{};
        hip_check(hipMemcpyAsync(&tail, recv.data() + bytes - 1U, 1U, hipMemcpyDeviceToHost, stream));
        hip_check(hipStreamSynchronize(stream));
        if (tail != i + 1U - rank)
            throw std::runtime_error("stale payload at pass " + std::to_string(i) + " on rank " +
                std::to_string(rank) + " saw " + std::to_string(tail));
        for (unsigned r = 0; r < rows; ++r)
            require(!result[r].status && result[r].token == r + 3U + r % 2U * half, "rank-ordered winner");
    }
    ready(link, 101U);
    require(head.divergence_traps() == 0 && graph.captures() == 8U && graph.launches() == 18U, "target replay");
    ready(link, 102U);
    for (unsigned i = 0; i < 24U; ++i) {
        const unsigned k = i < 12U ? 1U : support;
        std::array<float, rows * support> logits{};
        std::array<unsigned, rows * support> tokens{};
        for (unsigned r = 0; r < rows; ++r) {
            for (unsigned j = 0; j < k; ++j) {
                logits[r * k + j] = j == 0U && !rank ? -0.0F : -float(j);
                tokens[r * k + j] = r + j;
            }
        }
        upload(values, logits, stream);
        upload(ids, tokens, stream);
        const bool drift = i == 23U;
        if (drift && rank) hip_check(hipMemsetAsync(hidden.data(), 1, sizeof(float), stream));
        const exec::DraftGraphInput metadata{nullptr, 0U, 0U, 100U + i, 900U + i};
        drafter.run({rows, rows + 1U, k}, false, false, metadata, [&](const auto* input) {
            hip_check(hipMemcpyAsync(echo.data(), &input->anchor, sizeof(unsigned), hipMemcpyDeviceToDevice, stream));
            drafter.merge({hidden.data(), width, rows, k, 2U * half, rank * half,
                           values.data(), ids.data(), failure.data(), stream});
        });
        std::array<unsigned, 1> status{}, actual{};
        download(status, failure, stream);
        download(actual, echo, stream);
        download(logits, values, stream);
        download(tokens, ids, stream);
        hip_check(hipStreamSynchronize(stream));
        require(actual[0] == metadata.anchor && status[0] == unsigned(drift), "draft descriptor or drift");
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned j = 0; j < k; ++j) {
                const auto expected = r + j / 2U + (j % 2U) * half;
                require(tokens[r * k + j] == expected, "draft candidate union");
                require(std::bit_cast<unsigned>(logits[r * k + j]) == std::bit_cast<unsigned>(-float(j / 2U)),
                        "draft logit bits");
            }
    }
    link.quiesce(stream);
    require(drafter.divergence_traps() == 1U && drafter.captures() == 8U && drafter.launches() == 24U,
            "injected drift was not detected exactly once");
    require(link.traffic().heads == 20U && link.traffic().drafts == 24U &&
            link.exchanges() == 84U && !link.prepost_misses(), "replay counts");
    // The projected rows are small integers, so the scalar dot, the native
    // reduction and a replicated side projection agree bit for bit.
    HybridJoin hybrid(link, 4096U), compact(link, 4096U, ColumnPolicy{true, true});
    constexpr unsigned inner = 256, columns = 32, pitch = inner + 16U;
    Buffer<float> activation(rows * inner), joined(rows * columns), side(rows * columns);
    Buffer<std::uint16_t> matrix(pitch * columns);
    std::array<float, rows * inner> x{};
    std::array<std::uint16_t, columns * pitch> w{};
    for (unsigned r = 0; r < rows; ++r) x[r * inner] = float(r + 1U);
    for (unsigned c = 0; c < columns; ++c)
        w[c * pitch] = static_cast<std::uint16_t>(std::bit_cast<unsigned>(float(c + 1U)) >> 16U);
    upload(activation, x, stream);
    upload(matrix, w, stream);
    ready(link, 2U);
    hip_check(hipMemsetAsync(failure.data(), 0, sizeof(unsigned), stream));
    for (unsigned trial = 0; trial < 8U; ++trial) {
        graph.run(100U, rows, 1U, [&] {
            const std::array projections{
                ColumnProjection{activation.data(), matrix.data(), joined.data(), columns, false, 2U * pitch},
                ColumnProjection{activation.data(), matrix.data(), side.data(), columns, true, 2U * pitch}};
            hybrid.project(inner, rows, projections);
        });
        std::array<float, rows * columns> y{}, z{};
        download(y, joined, stream);
        download(z, side, stream);
        hip_check(hipStreamSynchronize(stream));
        for (unsigned i = 0; i < rows * columns; ++i)
            require(y[i] == z[i] && z[i] == float((i / columns + 1U) * (i % columns + 1U)), "sharded columns");
    }
    for (unsigned trial = 0; trial < 8U; ++trial) {
        std::array<float, rows * columns> y{};
        for (unsigned i = 0; i < y.size(); ++i)
            if ((i / (columns / 4U)) % 2U == rank)
                y[i] = float((i / columns + 1U) * (i % columns + 1U));
        upload(joined, y, stream);
        graph.run(102U, rows, 1U, [&] {
            ColumnGroup group;
            group.resident = true;
            for (unsigned r = 0; r < rows; ++r)
                group.append(joined.data() + r * columns, 2U, columns / 4U);
            hybrid.gather(group);
        });
        download(y, joined, stream);
        hip_check(hipStreamSynchronize(stream));
        for (unsigned i = 0; i < y.size(); ++i)
            require(y[i] == float((i / columns + 1U) * (i % columns + 1U)), "banded head gather");
    }
    graph.run(101U, rows, 1U, [&] {
        auto* tx = hybrid.local(rows * columns * sizeof(float));
        hip_check(hipMemcpyAsync(tx, joined.data(), rows * columns * sizeof(float), hipMemcpyDeviceToDevice, stream));
        hybrid.sum(side.data(), rows * columns, failure.data());
    });
    std::array<float, rows * columns> summed{};
    download(summed, side, stream);
    link.quiesce(stream);
    hip_check(hipStreamSynchronize(stream));
    for (unsigned i = 0; i < rows * columns; ++i)
        require(summed[i] == float(2U * (i / columns + 1U) * (i % columns + 1U)), "row sum");
    // The local projection and a replicated side read the same dots. The
    // wire includes the first consumer's RNE step, including halfway cases.
    for (unsigned r = 0; r < rows; ++r) x[r * inner] += 1.0F / 256.0F;
    upload(activation, x, stream);
    for (unsigned pass = 0; pass < 8U; ++pass) {
        graph.run(103U, rows, 1U, [&] {
            const std::array projections{
                ColumnProjection{activation.data(), matrix.data(), joined.data(), columns, false, 2U * pitch},
                ColumnProjection{activation.data(), matrix.data(), side.data(), columns, true, 2U * pitch}};
            compact.project(inner, rows, projections);
        });
        std::array<float, rows * columns> y{}, z{};
        download(y, joined, stream);
        download(z, side, stream);
        hip_check(hipStreamSynchronize(stream));
        for (unsigned i = 0; i < rows * columns; ++i) {
            const auto v = x[(i / columns) * inner] * float(i % columns + 1U);
            const auto bits = std::bit_cast<unsigned>(v);
            const auto rounded = (bits + 32767U + ((bits >> 16U) & 1U)) & 0xffff0000U;
            require(v == z[i] && std::bit_cast<unsigned>(y[i]) == rounded, "rounded column mismatch");
        }
    }
    link.quiesce(stream);
    require(!compact.failures() && link.traffic().joins == 25U && !link.prepost_misses(), "hybrid counts");
    // Only the local head values are live. Poison the peer columns so a
    // compact gather or a partial that reads the wrong stride will fail.
    for (unsigned choice = 0; choice < 3U; ++choice) {
        HybridJoin heads(link, 8192U, ColumnPolicy{false, choice == 1U, true, choice == 2U});
        LockstepGraph replay(link);
        ready(link, 200U + choice);
        for (unsigned i = 0; i < columns; ++i)
            w[i * pitch + inner / 2U] = static_cast<std::uint16_t>(std::bit_cast<unsigned>(float(i + 2U)) >> 16U);
        upload(matrix, w, stream);
        for (unsigned pass = 0; pass < 8U; ++pass) {
            x.fill(std::bit_cast<float>(0x7fc00000U));
            for (unsigned r = 0; r < rows; ++r)
                for (unsigned c = 0; c < inner / 2U; ++c)
                    x[r * inner + rank * (inner / 2U) + c] = float(1U + r + rank + pass);
            upload(activation, x, stream);
            replay.run(140U, rows, 1U, [&] {
                heads.join_heads(inner, rows, activation.data(),
                    ColumnProjection{activation.data(), matrix.data(), joined.data(), columns, false, 2U * pitch});
            });
            std::array<float, rows * columns> y{};
            download(y, joined, stream);
            download(x, activation, stream);
            hip_check(hipStreamSynchronize(stream));
            for (unsigned r = 0; r < rows; ++r) {
                if (choice == 2U) {
                    for (unsigned c = 0; c < columns; ++c)
                        require(y[r * columns + c] == float((r + pass + 1U) * (c + 1U) +
                            (r + pass + 2U) * (c + 2U)), "pitched BF16 output sum");
                } else {
                    for (unsigned c = 0; c < inner; ++c)
                        require(x[r * inner + c] == float(1U + r + pass + c / (inner / 2U)), "gated head join");
                }
            }
        }
        require(!heads.failures() && replay.launches() == 8U && replay.captures() == 4U, "local head replay");
    }
    // The local rows use tight half strides and become full rows in place.
    // Verify both boundaries of each segment, signed zero and NaN payloads.
    LockstepDraft trunk(link, true, spec::DraftTrunk::all);
    trunk.prepare({spec::DraftTrunk::all, rows, 1U, columns, columns, columns, columns});
    ready(link, 210U);
    const auto test_bits = [](unsigned i, unsigned peer, unsigned pass) {
        return i == 0U ? peer * 0x80000000U : i == 1U ? 0x7fc10000U :
            ((i + pass + 1U) * 0x80010000U) ^ peer * 0xf0000000U;
    };
    for (unsigned pass = 0; pass < 8U; ++pass) {
        std::array<float, rows * columns> y{}, z{};
        for (unsigned i = 0; i < rows * columns / 2U; ++i) {
            y[i] = std::bit_cast<float>(test_bits(i, rank, pass));
            z[i] = std::bit_cast<float>(test_bits(i, 1U - rank, pass));
        }
        upload(joined, y, stream);
        upload(side, z, stream);
        graph.run(0x410001U, rows, 1U, [&] {
            trunk.gather(rows, std::array{spec::DraftColumns{joined.data(), columns / 2U},
                                          spec::DraftColumns{side.data(), columns / 4U}});
        });
        download(y, joined, stream);
        download(z, side, stream);
        hip_check(hipStreamSynchronize(stream));
        for (unsigned i = 0; i < rows * columns; ++i) {
            const unsigned local = (i / columns) * (columns / 2U) + i % (columns / 2U);
            const unsigned peer = i / (columns / 2U) % 2U;
            require(std::bit_cast<unsigned>(y[i]) == test_bits(local, peer, pass), "draft Q row bits");
        }
        for (unsigned i = 0; i < rows * columns / 2U; ++i) {
            const unsigned local = (i / (columns / 2U)) * (columns / 4U) + i % (columns / 4U);
            const unsigned peer = i / (columns / 4U) % 2U;
            require(std::bit_cast<unsigned>(z[i]) == test_bits(local, 1U - peer, pass), "draft KV row bits");
        }
    }
    require(link.traffic().trunk == 8U, "draft join count");
    rounded_dot_images(link);
    routed(link);
    output_sums(link);
    selector(link);
    draft_projections(link);
    witness(stream);
    std::printf("rank=%u MTP normalized selectors, routed R1/4/8, hybrid output sums, eager/graph, variable sizes, four phases, greedy, top-16 and injected drift PASS\n", rank);
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 3 && (std::string_view(argv[1]) == "0" || std::string_view(argv[1]) == "1")) {
        const unsigned rank = argv[1][0] == '1';
        PairOptions options;
        options.replay_coherent = true;
        run(rank, open_pair(argv[2], rank, options));
    } else {
        require(argc == 1, "usage: strix-hip-lockstep-replay-tests [0|1 usb4auto|usb4gpu]");
        auto [a, b] = memory_pair();
        OpenedTransport peer, local;
        peer.host = std::move(b);
        local.host = std::move(a);
        auto other = std::async(std::launch::async, run, 1U, std::move(peer));
        run(0U, std::move(local));
        other.get();
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "lockstep replay: %s\n", e.what());
    return 1;
}
