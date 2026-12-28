// GpuDirectExchange's single-stream graph binding. Each epoch is one job on
// the ordinary queue worker. Only that worker touches ring sequence numbers,
// driver slots and preposts between prepare and retirement.
    DeviceReplay* replay(hipStream_t stream) override {
        // Uncached arenas only: a recorded scatter has no queryable producer
        // event, and nothing else orders a cached TX arena before DMA.
        if (!stream || !replay_coherent_ || depth_ != kReplayRingEpochs || timing_ || trace_ ||
            policy_.fence != GpuDirectScatterFence::wave_release) return nullptr;
        if (replay_stream_) return replay_stream_ == stream ? this : nullptr;
        int device = 0, khz = 0;
        check(hipGetDevice(&device), "replay device");
        check(hipDeviceGetAttribute(&khz, hipDeviceAttributeClockRate, device), "replay clock");
        if (khz <= 0) return nullptr;
        // STRIX_DIST_GPU_FUSED_PAIR (default on; 0 disables): a pair with nothing between its scatter and gather records
        // one launch when its grid fits the device's co-resident workgroup capacity (multiprocessors * active blocks per
        // multiprocessor). Same words, checksums and headers; off = two launches.
        if (strix::envcfg::flag("STRIX_DIST_GPU_FUSED_PAIR", true)) {
            int units = 0;
            check(hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device), "replay compute units");
            const unsigned per_mp = units > 0 ? direct_replay_fused_blocks_per_mp() : 0U;
            const auto total = static_cast<std::uint64_t>(units > 0 ? units : 0) * per_mp;
            fused_limit_ = total > std::numeric_limits<unsigned>::max()
                ? std::numeric_limits<unsigned>::max() : static_cast<unsigned>(total);
        }
        replay_view_.budget = xport::wait_budget_ticks(options_.timeout, static_cast<std::uint64_t>(khz));
        if (!replay_view_.budget) return nullptr;
        constexpr auto bytes = (kReplayRingEpochs + 1U) * kReplayRingStride * sizeof(std::uint64_t);
        check(hipHostMalloc(reinterpret_cast<void**>(&epoch_host_), bytes, hipHostMallocMapped | hipHostMallocCoherent),
              "replay ring");
        std::memset(epoch_host_, 0, bytes);
        check(hipHostGetDevicePointer(reinterpret_cast<void**>(&epoch_device_), epoch_host_, 0), "replay ring");
        replay_view_.abort = epoch_device_ + kReplayRingEpochs * kReplayRingStride;
        check(hipMalloc(reinterpret_cast<void**>(&replay_view_.gate), 64), "replay gate");
        check(hipMemsetAsync(replay_view_.gate, 0, 64, stream), "replay gate");
        replay_stream_ = stream;
        return this;
    }
    const std::uint64_t* sequence_base() const noexcept override { return replay_view_.gate + 1; }
    unsigned replay_phase() override {
        check_failure();
        if (started_) throw std::logic_error("gpu-direct: replay during an eager exchange");
        if (pending_job_) {
            quiesce(replay_stream_);  // joins the worker and drains every TX
            const auto deadline = std::chrono::steady_clock::now() + options_.timeout;
            try {
                for (unsigned s = 0; s < depth_; ++s)
                    if (recv_pending_[s]) spin_event(recv_done_[s], "consumer before replay", deadline);
            } catch (const std::exception& e) {
                cancel(e.what());
                throw;
            }
        }
        return static_cast<unsigned>(next_ % depth_);
    }
    void begin_replay(Round& round, std::size_t messages) override {
        round = {this, static_cast<unsigned>(next_ % depth_), std::make_shared<Shapes>()};
        round.shapes->reserve(messages);
        enqueue_direct_epoch(replay_view_.gate, epoch_device_, replay_stream_);
    }
    void record_exchange(Round& round, const void* tx, void* rx, std::size_t bytes,
                         unsigned rings_used, ExchangeIdentity identity,
                         const std::function<void()>& independent) override {
        if (round.owner != this || !bytes || bytes > capacity() || bytes % 64U)
            throw std::invalid_argument("gpu-direct: invalid replay geometry");
        auto& shapes = *round.shapes;
        const auto slot = (round.phase + shapes.size()) % depth_;
        const auto& g = shapes.emplace_back(geometry(bytes, rings_used));
        GpuDirectParts send{}, receive{};
        send.count = receive.count = static_cast<unsigned>(g.used);
        for (std::size_t j = 0; j < g.used; ++j) {
            send.slot[j] = links_[j].tx + slot * capacity_;
            receive.slot[j] = links_[j].rx + slot * capacity_;
            send.offset[j] = receive.offset[j] = g.parts[j].first;
            send.bytes[j] = receive.bytes[j] = g.parts[j].second;
        }
        enqueue_direct_pair(send, receive, tx, rx, {shapes.size(), identity.plan, 0U, bytes, identity.tag, identity.layer},
                            scratch_, produced_device_, flag_device_, error_device_, replay_view_, replay_stream_, independent,
                            fused_limit_);
    }
    bool prepare_replay(const Round& round, std::size_t messages) override {
        if (round.owner != this || prepared_ || !messages || round.shapes->size() != messages ||
            round.phase != replay_phase() || messages >= failed_flag - next_) return false;
        const auto ready = [&] { return epochs_.can_prepare(progress_.done()); };
        if (!dist::wait_until(std::chrono::steady_clock::now() + options_.timeout, ready,
                              [&] { check_failure(); return false; }, [] { relax(); })) {
            cancel("replay run-ahead deadline");
            check_failure();
        }
        check_failure();
        const auto epoch = epochs_.prepare(next_, messages, progress_.done());
        __atomic_store_n(epoch_host_ + replay_ring_word(0, epoch.id), next_, __ATOMIC_RELEASE);
        // The graph launch follows. Its kernels use both arenas until the
        // retirement event of submit_replay() is recorded and complete.
        *gpu_retired_ = false;
        untracked_ = true;
        prepared_ = &round;
        return true;
    }
    void submit_replay(const Round& round) override {
        if (prepared_ != &round) throw std::logic_error("gpu-direct: unprepared replay");
        // A single event protects the final consumer at shutdown and on
        // transition back to eager. The progress worker never queries it.
        check(hipEventRecord(recv_done_[0], replay_stream_), "graph retirement");
        received_[0] = true;
        untracked_ = false;
        awake_.touch();
        // Serialize the handoff with phase-two cancellation, as begin() does.
        const std::lock_guard owner(queue_owner_);
        check_cancelled();
        progress_.post([this, base = next_, shapes = round.shapes] {
            try {
                for (std::size_t i = 0; i < shapes->size(); ++i)
                    transfer_recorded(base + i, (*shapes)[i], i + 1U < shapes->size() ? &(*shapes)[i + 1U] : nullptr);
            } catch (const std::exception& e) {
                abort_links(e.what());
                throw;
            } catch (...) {
                abort_links("unknown replay error");
                throw;
            }
        }, true);
        replaying_ = true;
        next_ += round.shapes->size();
        epochs_.launch(progress_.posted());
        prepared_ = nullptr;
    }
    void fail_replay() noexcept override {
        prepared_ = nullptr;
        epochs_.abandon();
        cancel("graph submission failed");
    }
    void transfer_recorded(std::uint64_t k, const Geometry& g, const Geometry* next) {
        const auto slot = static_cast<unsigned>(k % depth_);
        Exchange x{k, k + 1U, slot, g.used, g.bytes, g.parts, g.wire, {}};
        x.replay = true;
        if (policy_.prepost && next) {
            x.has_next = true;
            x.next = *next;
        }
        if (prepost_.valid) {
            if (prepost_.index != k || !prepost_.geometry.same(g))
                throw std::logic_error("gpu-direct: recorded prepost disagrees with graph");
            x.preposted = true;
            x.ring_sequence = prepost_.ring_sequence;
            prepost_.valid = false;
            const std::lock_guard lock(stats_mutex_);
            ++stats_.preposted;
        } else {
            retire_rx(slot, {}, true);
            for (std::size_t j = 0; j < g.used; ++j) x.ring_sequence[j] = links_[j].take_sequence();
        }
        transfer(x);
        const std::lock_guard lock(stats_mutex_);
        ++stats_.exchanges;
        stats_.bytes += g.bytes;
        stats_.bytes_rx += g.bytes;
        stats_.bytes_tx += g.bytes;
    }
    ReplayRing epochs_;
    hipStream_t replay_stream_ = nullptr;
    GpuReplayView replay_view_{};
    std::uint64_t *epoch_host_ = nullptr, *epoch_device_ = nullptr;
    const Round* prepared_ = nullptr;
    bool replaying_ = false;
    bool replay_coherent_ = true;
    unsigned fused_limit_ = 0;  // STRIX_DIST_GPU_FUSED_PAIR: co-resident workgroups when on, else 0 (two launches)
