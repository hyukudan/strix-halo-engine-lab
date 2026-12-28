#include "batch_forward_impl.hpp"
#include "hip_ds41_carry_restore.hpp"

namespace strix::deepseek41 {

void BatchForward::commit(std::uint32_t slot, std::uint32_t kept) {
    auto& m = *impl_;
    const auto it = std::find_if(m.last_segments.begin(), m.last_segments.end(), [&](const auto& g) { return g.slot == slot; });
    if (it == m.last_segments.end()) throw std::invalid_argument("deepseek41 batch forward: the slot had no rows in the last step");
    const auto g = *it;
    if (kept == 0U || kept > g.count) throw std::invalid_argument("deepseek41 batch forward: commit keeps 1..R rows of the slot");
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (m.native && m.last_segments.size() == 1U)
        m.native->commit_deferred_admit(kept);
#endif
    if (m.last_segments.size() == 1U && m.engram_spec_rows != 0U) {
        m.engram_spec_rows = 0U;
        if (m.engram_reader) m.engram_reader->commit_speculative(kept);
    }
    if (kept == g.count) return;
    auto& S = m.slots[slot];
    const std::uint32_t last = g.position + kept - 1U;
    const std::size_t D = ds41::attn::kHeadDim;
    // the ratio-2 compressor's pending group after row kept - 1 (DeviceForward::commit_window, per request)
    if (m.compress_ring) {
        CarryRestores a{};
        std::uint32_t n = 0;
        const auto launch = [&] {
            if (n == 0U) return;
            restore_carries<<<n, 256, 0, m.stream>>>(a, last % 2U == 0U ? 1U : 0U);
            check(hipGetLastError(), "rollback carry");
            n = 0;
        };
        for (std::uint32_t l = m.last_first_layer; l < m.options.layers; ++l) {  // a TAIL step ran no layer before its cut
            const auto& r = m.roles[l];
            if (!r.owns_kv || r.ratio != 2U) continue;
            auto& L = S.layers[l];
            a.layer[n++] = {reinterpret_cast<std::uint32_t*>(L.carry[L.carry_cur].p), L.carry_valid[L.carry_cur].p,
                            reinterpret_cast<const std::uint32_t*>(m.ckv[l].p + (g.first + kept - 1U) * D),
                            reinterpret_cast<const std::uint32_t*>(m.cscore[l].p + (g.first + kept - 1U) * D)};
            if (n == max_carry_restores) launch();
        }
        launch();
    }
    for (std::uint32_t l = m.last_first_layer; l < m.options.layers && !m.compress_ring; ++l) {
        const auto& r = m.roles[l];
        if (!r.owns_kv || r.ratio != 2U) continue;
        auto& L = S.layers[l];
        float* state = L.carry[L.carry_cur].p;
        if (last % 2U == 0U) {
            check(hipMemcpyAsync(state, m.ckv[l].p + (g.first + kept - 1U) * D, D * 4U, hipMemcpyDeviceToDevice, m.stream), "rollback carry");
            check(hipMemcpyAsync(state + D, m.cscore[l].p + (g.first + kept - 1U) * D, D * 4U, hipMemcpyDeviceToDevice, m.stream), "rollback carry");
            check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(L.carry_valid[L.carry_cur].p), 1, 1, m.stream), "rollback carry");
        } else {
            check(hipMemsetAsync(state, 0, 2U * D * 4U, m.stream), "rollback carry");
            check(hipMemsetAsync(L.carry_valid[L.carry_cur].p, 0, 4U, m.stream), "rollback carry");
        }
    }
    S.hasher->truncate(g.position + kept);
    S.position = g.position + kept;
    it->count = kept;
    if (!m.compress_ring) check(hipStreamSynchronize(m.stream), "rollback");
}

std::span<const float> BatchForward::row_logits(std::uint32_t row) const {
    const auto& m = *impl_;
    if (m.logits_host.empty()) throw std::logic_error("deepseek41 batch forward: logits are kept only with slice_logits or gather_logits");
    if (row >= stats_.rows) throw std::out_of_range("deepseek41 batch forward: no such row in the last step");
    const std::size_t n = m.options.gather_logits ? m.model.config.vocab_size : m.head_slice.count;
    return {m.logits_host.data() + std::size_t{row} * n, n};
}

void BatchForward::Impl::gather_sampled_logits(prefill_xport::Communicator& wire, std::span<const std::uint32_t> indices) {
    if (!distributed()) return;
    const auto vocab = model.config.vocab_size;
    const auto other = ds41::vocab_slice(vocab, 2U, 1U - options.rank);
    const auto pitch = std::max(head_slice.count, other.count);
    const dist::Tag tag{static_cast<std::uint32_t>(dist::TagKind::argmax), 2U, 0U};
    if (indices.size() == 1U && head_slice.count == other.count) {
        auto* row = logits.p + std::size_t{indices.front()} * vocab;
        wire.exchange(stream, row + head_slice.first, row + other.first, std::size_t{pitch} * sizeof(float), tag);
        return;
    }
    const std::size_t row_bytes = std::size_t{pitch} * sizeof(float);
    const std::size_t comm_cap = options.communicator ? options.communicator->max_bytes() : 0U;
    const std::size_t chunk_rows = (comm_cap == 0U || row_bytes == 0U)
                                       ? indices.size()
                                       : std::max<std::size_t>(1U, std::min(indices.size(), comm_cap / row_bytes));
    for (std::size_t offset = 0; offset < indices.size(); offset += chunk_rows) {
        const auto chunk = indices.subspan(offset, std::min(chunk_rows, indices.size() - offset));
        const std::size_t bytes = chunk.size() * row_bytes;
        if (head_slice.count != pitch)
            check(hipMemsetAsync(sample_tx.p, 0, bytes, stream), "sample slice padding");
        for (std::size_t i = 0; i < chunk.size(); ++i)
            check(hipMemcpyAsync(sample_tx.p + i * pitch, logits.p + std::size_t{chunk[i]} * vocab + head_slice.first,
                                 std::size_t{head_slice.count} * sizeof(float), hipMemcpyDeviceToDevice, stream), "pack sampled logits");
        wire.exchange(stream, sample_tx.p, sample_rx.p, bytes, tag);
        for (std::size_t i = 0; i < chunk.size(); ++i)
            check(hipMemcpyAsync(logits.p + std::size_t{chunk[i]} * vocab + other.first, sample_rx.p + i * pitch,
                                 std::size_t{other.count} * sizeof(float), hipMemcpyDeviceToDevice, stream), "unpack sampled logits");
    }
}

void BatchForward::Impl::decide_sampled_logits(TokenSampler& sampler, std::span<const DeviceSampleRow> rows,
                                              std::span<std::uint32_t> tokens) {
    if (device_token_sampling_enabled(sampler.policy())) {
        const auto decisions = device_sampler->decide(sampler, rows, stream);
        for (std::size_t i = 0; i < rows.size(); ++i) tokens[i] = decisions[i].token;
    } else {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            read_hip_logits_row(rows[i].logits, model.config.vocab_size, stream, sample_host);
            // The plain (undrafted) decision without counting: the drafts are judged by the keep loop after the step.
            tokens[i] = sampler.decide_patched(sample_host, rows[i].position, nullptr).token;
        }
    }
}

void BatchForward::Impl::publish_sampled_tokens(std::span<std::uint32_t> tokens, std::uint32_t tag) {
    if (distributed()) {
        std::array<std::uint32_t, extended_max_rows> peer{};
        options.communicator->exchange_host(std::as_bytes(tokens), std::as_writable_bytes(std::span(peer).first(tokens.size())),
                                            {static_cast<std::uint32_t>(dist::TagKind::argmax), tag, 0U});
        if (options.rank != 0U) std::copy_n(peer.begin(), tokens.size(), tokens.begin());
    }
}

// A single rank can own multiple disjoint [row_capacity x slice.count] windows.
static void copy_head_row(auto& m, std::uint32_t index, std::uint32_t vocab) {
    auto* row = m.logits.p + std::size_t{index} * vocab;
    for (std::size_t k = 0; k < m.head_row_slices(); ++k) {
        const auto sl = m.head_row_slice(k);
        const auto [logits, pitch] = m.logits_rows(sl.first, vocab);
        check(hipMemcpyAsync(row + sl.first, logits + std::size_t{index} * pitch,
                             std::size_t{sl.count} * sizeof(float), hipMemcpyDeviceToDevice, m.stream),
              "read HEADOUT row");
    }
}

ExecutionBufferAddress BatchForward::gather_target_row(std::uint32_t index, std::span<const float> prompt) {
    auto& m = *impl_;
    const auto vocab = m.model.config.vocab_size;
    const auto sl = m.head_slice;
    if (!m.options.sampling || (prompt.empty() ? index >= stats_.rows : index != 0U || prompt.size() != vocab))
        throw std::invalid_argument("deepseek41 batch forward: invalid target score row");
    if (prompt.empty() && m.last_step_screened)
        throw std::logic_error("deepseek41 batch forward: resident logits are unavailable after a screened head step");
    auto* row = m.logits.p + std::size_t{index} * vocab;
    if (!prompt.empty()) {
        check(hipMemcpyAsync(row + sl.first, prompt.data() + sl.first, std::size_t{sl.count} * sizeof(float),
                             hipMemcpyHostToDevice, m.stream), "upload prefill logits");
    } else if (m.head_rows_valid) {
        copy_head_row(m, index, vocab);
    }
    prefill_xport::Communicator wire(m.options.communicator, nullptr, m.decode_runtime);
    m.gather_sampled_logits(wire, std::span(&index, 1U));
    return {{}, reinterpret_cast<std::uintptr_t>(row), std::uint64_t{vocab} * sizeof(float), 0U};
}

void BatchForward::read_target_logits(std::uint32_t index, std::span<const float> prompt, std::span<float> out) {
    const auto vocab = impl_->model.config.vocab_size;
    if (out.size() != vocab) throw std::invalid_argument("deepseek41 batch forward: invalid target vocabulary width");
    const auto row = gather_target_row(index, prompt);
    read_hip_logits_row(row, vocab, impl_->stream, out);
}

std::uint32_t BatchForward::sample_prefill_token(std::span<const float> logits, std::uint64_t position, TokenSampler* sampler) {
    if (logits.empty()) throw std::invalid_argument("deepseek41 batch forward: missing prefill logits");
    return sample_resident_token(0U, logits, position, sampler);
}

std::uint32_t BatchForward::sample_decode_token(std::uint32_t index, std::uint64_t position, TokenSampler* sampler) {
    return sample_resident_token(index, {}, position, sampler);
}

std::uint32_t BatchForward::sample_resident_token(std::uint32_t index, std::span<const float> prompt,
                                                   std::uint64_t position, TokenSampler* sampler) {
    auto& m = *impl_;
    if ((m.options.rank == 0U) != (sampler != nullptr))
        throw std::invalid_argument("deepseek41 batch forward: invalid sampler owner");
    const auto vocab = m.model.config.vocab_size;
    const DeviceSampleRow row{gather_target_row(index, prompt), position};
    check(hipStreamSynchronize(m.stream), "gather sampled logits");
    std::uint32_t token = vocab;
    std::exception_ptr error;
    if (sampler) {
        try {
            m.patch_sample_rows(*sampler, std::span(&row, 1U));
            m.decide_sampled_logits(*sampler, std::span(&row, 1U), std::span(&token, 1U));
        }
        catch (...) { error = std::current_exception(); }
    }
    m.publish_sampled_tokens(std::span(&token, 1U), 4U);
    if (error) std::rethrow_exception(error);
    if (token >= vocab) throw std::runtime_error("deepseek41 batch forward: rank 0 could not sample the row");
    if (sampler) sampler->count(TokenDecision{token});
    return token;
}

void BatchForward::sample_decode_rows(std::span<const batch_rows::SampledRow> rows, std::span<std::uint32_t> tokens, bool count) {
    auto& m = *impl_;
    const auto vocab = m.model.config.vocab_size;
    if (!m.options.sampling || rows.empty() || rows.size() != tokens.size() ||
        rows.size() > m.row_capacity || rows.size() > batch_rows::sampled_rows_per_step)
        throw std::invalid_argument("deepseek41 batch forward: invalid sampled row batch");
    if (m.last_step_screened)
        throw std::logic_error("deepseek41 batch forward: resident logits are unavailable after a screened head step");
    std::array<std::uint32_t, extended_max_rows> indices{};
    std::uint64_t seen = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto row = rows[i].row;
        if (row >= stats_.rows || row >= 64U || ((seen >> row) & 1U) != 0U)
            throw std::invalid_argument("deepseek41 batch forward: invalid target score row");
        if ((m.options.rank == 0U) != (rows[i].sampler != nullptr))
            throw std::invalid_argument("deepseek41 batch forward: invalid sampler owner");
        seen |= std::uint64_t{1} << row;
        indices[i] = row;
    }
    const auto gathered = std::span<const std::uint32_t>(indices).first(rows.size());
    if (m.head_rows_valid)
        for (const auto row : gathered) copy_head_row(m, row, vocab);
    prefill_xport::Communicator wire(m.options.communicator, nullptr, m.decode_runtime);
    m.gather_sampled_logits(wire, gathered);
    check(hipStreamSynchronize(m.stream), "gather sampled logits");
    std::array<std::uint32_t, extended_max_rows> decided;
    decided.fill(vocab);
    const auto sampled = std::span(decided).first(rows.size());
    std::exception_ptr error;
    if (m.options.rank == 0U) {
        try {
            std::array<DeviceSampleRow, extended_max_rows> request_rows{};
            std::array<DeviceSampleGroup, extended_max_rows> device_groups{};
            std::array<std::size_t, extended_max_rows> device_first{};
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto address = reinterpret_cast<std::uintptr_t>(m.logits.p + std::size_t{rows[i].row} * vocab);
                request_rows[i] = {{{}, address, std::uint64_t{vocab} * sizeof(float), 0U}, rows[i].position};
            }
            std::size_t groups = 0;
            for (std::size_t first = 0; first < rows.size();) {  // one request = consecutive entries of one sampler
                auto end = first + 1U;
                while (end < rows.size() && rows[end].sampler == rows[first].sampler) ++end;
                const auto request = std::span<const DeviceSampleRow>(request_rows).subspan(first, end - first);
                m.patch_sample_rows(*rows[first].sampler, request);
                if (device_token_sampling_enabled(rows[first].sampler->policy())) {
                    device_first[groups] = first;
                    device_groups[groups++] = {rows[first].sampler, request};
                } else {
                    m.decide_sampled_logits(*rows[first].sampler, request, sampled.subspan(first, request.size()));
                }
                first = end;
            }
            if (groups != 0U) {
                const auto decisions = m.device_sampler->decide(std::span<const DeviceSampleGroup>(device_groups).first(groups), m.stream);
                std::size_t at = 0;
                for (std::size_t k = 0; k < groups; ++k)
                    for (std::size_t r = 0; r < device_groups[k].rows.size(); ++r) sampled[device_first[k] + r] = decisions[at++].token;
            }
        } catch (...) {
            error = std::current_exception();
            decided.fill(vocab);
        }
    }
    m.publish_sampled_tokens(sampled, 5U);
    if (error) std::rethrow_exception(error);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (sampled[i] >= vocab) throw std::runtime_error("deepseek41 batch forward: rank 0 could not sample a decode row");
        tokens[i] = sampled[i];
    }
    if (count && m.options.rank == 0U)
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i].sampler->count(TokenDecision{tokens[i]});
}

}  // namespace strix::deepseek41
