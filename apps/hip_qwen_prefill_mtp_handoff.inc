// Included inside strix::decode_cli after TiledMtpPrompt. This opt-in runner
// keeps the ordinary single-node and plain pair handoff prompt paths unchanged.
inline HipMtpTargetHiddenTicket run_pair_tiled_mtp_prompt(std::span<const std::uint32_t> tokens,
    const qwen_pp::PromptRoute& resolved,pair::StageCut cut,bool fixed_tiles,bool native_tail,
    const ModelContract& model,const CompiledSerialExecution& compiled,MtpDecodeTargetParents::TiledPrompt& tiled,
    SerialSessionContext& session,HipMtpTargetHidden& target,HipMtpRuntime& runtime,
    const QualifiedMtpDraftPlan& qualified,const ActivatedMtpDraftPlan& activated,
    const ExecutionRuntimeResources& resources,DirectLaunchDispatcher& dispatcher,std::byte* held,std::string& receipt) {
    const auto geometry=qwen_pp::PairGeometry::of(model.hidden_layers,model.hidden_size,model.hc_count);
    const unsigned rank=::strix::levers::raw("STRIX_QWEN_PF_PIPE_RANK")[0]=='0'?0U:1U;
    const auto all_tokens=tokens;
    const auto cut_text=cut.text();
    // A half-layer cut leaves the attention state of the cut layer with stage A.
    const auto state_begin=cut.state_begin();
    pair::PrefillFramePlan frames;
    // This rank's final pipelined prefix (0: solo) or its refusal. Every check that can refuse runs here, before the
    // final bilateral vote below, so no rank exits, throws or goes solo while its peer waits on the link.
    const auto resolve=[&]()->std::uint64_t {
        if(!qwen_pp::decode_enabled() || !tiled.rows || tokens.empty() ||
           session.next_position || runtime.next_source_position() ||
           tiled.cache || tiled.rtx_import || !resources.session_state_layout || !resources.session_state_memory ||
           !resources.model_weights || !tiled.block_owner ||
           tiled.block_owner->output_policy()==KnownWindowOutputPolicy::state_only)
            throw std::invalid_argument("pair handoff MTP requires fresh tiled prefill without prefix/session restore");
        const char* tiled_start=::strix::levers::raw("STRIX_MTP_TILED_START");
        if(tiled_start && tiled_start[0]=='0') throw std::invalid_argument("pair handoff MTP requires tiled start");
        // Respect the ordinary MTP owner's tail ladder, rather than inventing a
        // partial-T numerical route for rows that single-node MTP runs serially.
        auto route_plan=tiled.numerical_plan;
        route_plan.rows=tiled.rows;
        route_plan.schedule=qwen_bridge_plan_schedule(::strix::qpf2k::raw("STRIX_QPF2K_SCHED"),route_plan.prompt_packet);
        route_plan.suppressed=qpf2k::suppressed(qpf2k::Item::sched,tiled.blocks->gsq_model());
        route_plan.tiled_start=true;
        route_plan.ladder=tiled.ladder_tail_rows;
        const auto route_policy=[](KnownWindowOutputPolicy policy) {
            return policy==KnownWindowOutputPolicy::state_only?QwenPlanOutput::state_only:
                policy==KnownWindowOutputPolicy::all_rows?QwenPlanOutput::all_rows:QwenPlanOutput::terminal;
        };
        route_plan.block.rows=tiled.rows;
        route_plan.block.policy=route_policy(tiled.blocks->output_policy());
        for(std::size_t index=0;index<tiled.tails.size();++index) {
            route_plan.tails.at(index).rows=tiled.tails[index].rows;
            route_plan.tails.at(index).policy=route_policy(tiled.tails[index].backend->output_policy());
        }
        QwenPlanCursor route_cursor;
        std::uint64_t legal_rows=0U;
        bool serial_suffix = false;
        while(const auto unit=qwen_prompt_next(route_plan,route_cursor,legal_rows,tokens.size())) {
            if(unit->kind==QwenPlanKind::serial || unit->kind==QwenPlanKind::window) {
                serial_suffix = unit->kind == QwenPlanKind::serial;
                break;
            }
            legal_rows=unit->end;
        }
        // The CLI pair block resolved the route once (resolve_pair_route: length policy, cost file, single tiles);
        // the hand-off runs that route, cut back to the rows the tiled plan carries.
        const auto route=qwen_pp::handoff_route(resolved,legal_rows,tiled.rows);
        if(native_tail && resolved.prefix != 0U &&
           (route.prefix != resolved.prefix || (resolved.prefix != tokens.size() && !serial_suffix)))
            throw std::invalid_argument("native pair tail does not match the solo tiled-to-serial boundary");
        if(fixed_tiles && route.prefix!=tokens.size() && !native_tail)
            throw std::invalid_argument("forced pair MTP prefill requires the whole prompt on native tiles");
        if(!route.prefix) return 0U;
        const auto prefix=all_tokens.first(static_cast<std::size_t>(route.prefix));
        QwenPlanCursor frame_cursor;
        while(const auto unit=qwen_prompt_next(route_plan,frame_cursor,frames.rows,prefix.size())) {
            if(unit->kind==QwenPlanKind::serial || unit->kind==QwenPlanKind::window)
                throw std::invalid_argument("pair handoff MTP prefix has a non-tiled unit");
            frames.append(unit->begin,unit->end,unit->owner_rows,unit->merged);
        }
        if(!frames.units || frames.rows!=prefix.size())
            throw std::invalid_argument("pair handoff MTP prefix is missing tiled units");
        if(fixed_tiles) frames.check_fixed_tiles(prefix.size(),tiled.rows);
        // The target-only path's map rule: an explicit two-stage map must be this cut; MTP has no interleaved form.
        if(const char* map_text=strix::envcfg::text("STRIX_PAIR_STAGE_MAP"); map_text && *map_text) {
            const auto map=pair::StageMap::parse(map_text,geometry.layers);
            if(map.stages()!=2U || map.cuts.at(1U).text()!=cut_text)
                throw std::invalid_argument("STRIX_PAIR_STAGE_MAP "+map.text()+" is not the resolved two-stage cut "+cut_text+
                    " of the MTP handoff (MTP runs v = 1 only); clear it or set STRIX_QWEN_PF_PIPE_CUT");
        }
        return route.prefix;
    };
    // The final bilateral vote (pair::pair_handoff_vote) on the link the pair startup boundary admitted: both ranks take
    // the same prefix (an agreed 0 = both solo) or both fail with the refusing rank's reason. Without an admitted link
    // the boundary already agreed a solo route on both ranks (rank 1 left there): only local checks remain.
    std::unique_ptr<qwen_pp::PairTransport> link;
    std::uint64_t pipelined=0U;
    if(resolved.prefix!=0U || (tiled.pair_link && *tiled.pair_link)) {
        auto voted=pair::pair_handoff_vote(all_tokens.size(),resolve,[&]{
            if(tiled.pair_link && *tiled.pair_link) return std::move(*tiled.pair_link);
            return std::make_unique<qwen_pp::PairTransport>(rank);
        });
        link=std::move(voted.link);
        pipelined=voted.admission.prefix;
    } else pipelined=resolve();
    // Abort scope from link ownership through handoff completion: the wire agreement, fixed-tile hello, pipe, its
    // finish, link->finish() (HIP fence, pending exchanges) and the state transfer below.
    pair::LinkAbortScope link_abort(link,"pair handoff MTP failed on the peer rank");
    if(!pipelined) {
        link.reset();  // agreed solo on both ranks: rank 0 runs the whole prompt, rank 1 leaves
        if(rank==1U) return {};
        return run_tiled_mtp_prompt(tokens,model,compiled,tiled,session,target,runtime,
            qualified,activated,resources,dispatcher,held,receipt);
    }
    if(!link) throw std::logic_error("pair handoff MTP: a pipelined prefix without the admitted link");
    tokens=all_tokens.first(static_cast<std::size_t>(pipelined));
    const auto range=rank==0U?"0:"+cut_text:cut_text+":"+std::to_string(geometry.layers);
    // Window verification after handoff must never inherit the stage-only range.
    struct RestoreRange {
        std::string previous;
        bool present;
        ~RestoreRange() { reset(); }
        void reset() {
            qwen_pp::pipe_context={};
#ifdef _WIN32
            (void)_putenv_s("STRIX_QWEN_PF_LAYER_RANGE",present?previous.c_str():"");
#else
            if(present) (void)::setenv("STRIX_QWEN_PF_LAYER_RANGE",previous.c_str(),1);
            else (void)::unsetenv("STRIX_QWEN_PF_LAYER_RANGE");
#endif
        }
    };
    const char* previous_range=::strix::levers::raw("STRIX_QWEN_PF_LAYER_RANGE");
    RestoreRange restore{previous_range?previous_range:"",previous_range!=nullptr};
#ifdef _WIN32
    if(_putenv_s("STRIX_QWEN_PF_LAYER_RANGE",range.c_str())!=0)
#else
    if(::setenv("STRIX_QWEN_PF_LAYER_RANGE",range.c_str(),1)!=0)
#endif
        throw std::runtime_error("pair handoff MTP layer range update failed");
    // The same pre-worker agreement as the target-only path: form, cut, frames, fixed-tile hello, MTP handoff, the
    // device transfer mode and the CRC elision capability (elided only when both links verify delivery).
    pair::WireMode wire;
    wire.form=pair::WireForm::two_stage;
    wire.map_fnv=pair::two_stage_fnv(cut_text,geometry.layers);
    wire.frames=frames.units;
    wire.fixed_tiles=fixed_tiles;
    wire.handoff=true;
    wire.mtp=true;
    wire.transfer=link->requested_transfer();
    wire.crc_elided=link->verifies_delivery();
    wire.device_crc=link->requested_device_crc();
    const auto agreement=pair::agree_wire_mode(wire,
        [&](std::span<const std::byte> out,std::span<std::byte> in){link->exchange_control(out,in);});
    link->use_agreement(agreement);  // the agreed transfer mode and routed-piece CRC, never this rank's switches alone
    const bool crc_elided=agreement.crc_elided;
    if(fixed_tiles)
        link->agree_prefill(rank,geometry,cut,frames,native_tail ? all_tokens : tokens,resources.model_weights->model_content_identity,
            session.state_layout_identity,tiled.numerical_plan.block.execution,tiled.numerical_plan.block.kernel,
            runtime.resources().binding().compatibility_identity);
    qwen_pp::Pipe pipe(rank,frames.units,
        [&](std::span<const std::byte> data){link->send(data);},
        [&](std::span<std::byte> data){link->receive(data);},[&]{link->abort("pair handoff MTP stopped");},cut,
        [&]{
            auto staging=qwen_pp::make_hip_pipe_staging(static_cast<std::size_t>(tiled.rows)*geometry.seam.row_bytes());
            if(fixed_tiles)
                link->bind_staging(*staging);
            return staging;
        },
        [](std::span<const std::byte> data){return dist::crc32c(data);},
        [&](bool sending, qwen_pp::PipeStaging& staging, std::size_t offset, std::size_t bytes) {
            return link->piece(sending, staging, offset, bytes);
        },nullptr,geometry,crc_elided);
    auto& context=qwen_pp::pipe_context;
    context={&pipe,rank,0U,compiled.execution_identity^tiled.numerical_plan.block.execution^
        tiled.numerical_plan.block.kernel,cut.layer,nullptr,cut.half};
    const auto bind_content=[&](const ModelContentIdentity& content) {
        for(const char byte:model_content_identity_hex(content))
            context.identity=(context.identity^static_cast<unsigned char>(byte))*1099511628211ULL;
    };
    bind_content(resources.model_weights->model_content_identity);
    bind_content(runtime.resources().binding().model_content_identity);
    for(const auto& token:all_tokens)
        for(unsigned shift=0;shift<32U;shift+=8U)
            context.identity=(context.identity^((token>>shift)&255U))*1099511628211ULL;
    const auto start=std::chrono::steady_clock::now();
    TiledMtpPrompt prompt(tokens,model,compiled,tiled,session,target,runtime,qualified,activated,resources,dispatcher,held);
    while(!prompt.done()) {
        const auto begin=prompt.position();
        prompt.step_pair();
        frames.check_frame(context.sequence,prompt.position()-begin);
        if(rank==1U) pipe.release(context.sequence);
        ++context.sequence;
    }
    pipe.finish(context.sequence); // join the seam worker before one-shot state transfer
    link->finish();
    // The state transfer below stays inside link_abort (missing logits, predictor frontier, views, staging).
    HipMtpTargetHiddenTicket pending;
    if(rank==1U) pending=prompt.finish(receipt); // drains all tap/predictor work
    const auto check_copy=[](hipError_t status) {
        if(status!=hipSuccess) throw std::runtime_error(std::string("pair handoff MTP state copy/fence: ")+hipGetErrorString(status));
    };
    check_copy(hipDeviceSynchronize());
    const auto handoff_start=std::chrono::steady_clock::now();
    auto logits=prompt.take_pair_logits();
    if(rank==0U) logits.resize(static_cast<std::size_t>(model.vocab_size));
    if(logits.size()!=model.vocab_size) throw std::runtime_error("pair handoff MTP has no terminal logits");
    const auto& draft_model=runtime.resources().model();
    const auto hidden_bytes=mtp_cli_mul(mtp_cli_mul(model.hidden_size,model.hc_count),2U);
    const qwen_pp::MtpStateDescriptor descriptor{qwen_pp::mtp_state_magic,1U,tokens.size()-1U,tokens.back(),
        hidden_bytes,mtp_cli_mul(mtp_cli_mul(draft_model.kv_heads,draft_model.head_dim),4U),
        mtp_cli_mul(draft_model.indexer_head_dim,2U),runtime.numerical_profile_identity(),
        runtime.resources().binding().compatibility_identity};
    const auto extra=qwen_pp::mtp_state_parts(session.next_position,descriptor,geometry.layers);
    auto kv=runtime.resources().view(HipMtpBuffer::kv),raw=runtime.resources().view(HipMtpBuffer::raw_index);
    if(extra[2].bytes>kv.bytes || extra[3].bytes>raw.bytes)
        throw std::runtime_error("pair handoff MTP predictor rows exceed retained backing");
    if(rank==1U) {
        const auto cache=runtime.cache_state();
        if(cache.logical_rows!=descriptor[2] || cache.kv.address!=kv.address || cache.raw_index.address!=raw.address ||
           cache.kv.bytes!=extra[2].bytes || cache.raw_index.bytes!=extra[3].bytes)
            throw std::runtime_error("pair handoff MTP predictor frontier mismatch");
    }
    std::vector<qwen_pp::StatePart> parts(extra.begin(),extra.end());
    std::vector<std::uintptr_t> addresses{0U,reinterpret_cast<std::uintptr_t>(held),kv.address,raw.address};
    const auto& layout=*resources.session_state_layout;
    const auto& memory=*resources.session_state_memory;
    const auto append=[&](qwen_pp::StatePart part,std::uintptr_t address) {
        parts.push_back(part);addresses.push_back(address);
    };
    // Shared per-layer resolver; KV and raw-index slices clipped to the occupied rows [0, position).
    for(const auto& view:resolve_layer_states(layout,memory,model,state_begin,geometry.layers,session.next_position))
        append({view.layer,static_cast<std::uint32_t>(view.state.component),view.state.bytes},view.state.address);
    // Stage A owns the input PLE history; stage B skips that prelude. Keep
    // rank 0's history instead of installing stage B's unwritten allocation.
    const auto logits_index=parts.size();
    append({geometry.layers,0xffffffffU,model.vocab_size*sizeof(float)},0U);
    auto received_descriptor=descriptor;
    auto state_staging=qwen_pp::make_hip_state_staging();
    const auto bytes=qwen_pp::handoff_overlap(rank==1U,parts,
        qwen_pp::mtp_state_identity(context.identity^session.state_layout_identity,descriptor),
        session.next_position,state_begin,*state_staging,
        [&](std::span<const std::byte> data){link->send(data);},
        [&](std::span<std::byte> data){link->receive(data);},
        [&](bool save,std::size_t index,std::uint64_t offset,std::span<std::byte> data) {
            if(index==0U || index==logits_index) {
                auto host=index==0U?std::as_writable_bytes(std::span(received_descriptor)):
                    std::as_writable_bytes(std::span(logits));
                host=host.subspan(static_cast<std::size_t>(offset),data.size());
                if(save) std::copy(host.begin(),host.end(),data.begin());
                else {
                    std::copy(data.begin(),data.end(),host.begin());
                    if(index==0U && received_descriptor!=descriptor)
                        throw std::runtime_error("pair handoff MTP descriptor payload mismatch");
                }
            } else {
                auto* device=reinterpret_cast<void*>(addresses[index]+offset);
                state_staging->copy_device(save,device,data);
            }
        },[](std::span<const std::byte> data){return dist::crc32c(data);},
        [&]{link->abort("pair handoff MTP state transfer failed");},geometry.layers);
    check_copy(hipDeviceSynchronize());
    if(rank==0U) {
        runtime.restore_cache_frontier(qualified,activated,descriptor[2]);
        MtpDeviceView terminal{reinterpret_cast<std::uintptr_t>(held),hidden_bytes,0U};
        pending=target.adopt_prefill_row(session,tokens.back(),terminal,logits,model.rotary_identity());
        receipt="\"pair_mtp_handoff\":true,\"predictor_rows\":"+std::to_string(descriptor[2]);
    }
    std::fprintf(stderr,"qwen-handoff-mtp rank=%u cut=%s frames=%llu handoff-bytes=%llu handoff-seconds=%.6f prefill-handoff-seconds=%.6f\n",
        rank,cut_text.c_str(),static_cast<unsigned long long>(frames.units),static_cast<unsigned long long>(bytes),
        std::chrono::duration<double>(std::chrono::steady_clock::now()-handoff_start).count(),
        std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    restore.reset();
    if(rank==0U && tokens.size()<all_tokens.size()) {
        // The restored predictor has prefix-1 source rows and the held terminal
        // hidden row, exactly the existing session-resume frontier contract.
        TiledMtpPrompt suffix(all_tokens,model,compiled,tiled,session,target,runtime,qualified,activated,
            resources,dispatcher,held,{}, {}, {},true,!native_tail);
        while(!suffix.done()) suffix.step();
        pending=suffix.finish(receipt);
    }
    return pending;
}
