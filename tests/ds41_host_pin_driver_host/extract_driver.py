"""Compile the driver's real whole-layer planning route without CUDA or a model."""
from pathlib import Path
import sys

root, out = map(Path, sys.argv[1:])
source = (root / 'src/cuda/models/ds41/ds41_prefill_driver.cu').read_text(encoding='utf-8')
start = source.index('std::vector<ExpertTier> default_tiers(')
end = source.index('\n}\n', start) + 3
(out / 'default_tiers.inc').write_text(source[start:end], encoding='utf-8')
start = source.index('    const auto host_pin_fallback =')
end = source.index('\n    };', start) + len('\n    };')
(out / 'host_pin_fallback.inc').write_text(source[start:end], encoding='utf-8')
start = source.index('        if (!o.expert_residency) {', end)
end = source.index('            require(m.tiers.size()', start)
(out / 'whole_layer_route.inc').write_text(source[start:end] + '\n}\n', encoding='utf-8')

# Exercise the actual prefill graph invalidation and pending-job retirement with
# host graph handles, the real Engram hasher and no checkpoint or CUDA dependency.
def section(begin, end):
    a = source.index(begin)
    return source[a:source.index(end, a)]

(out / 'graph_state.inc').write_text(section('    struct Graphs {', '    std::uint32_t runs_done'), encoding='utf-8')
(out / 'graph_bind.inc').write_text(section('    auto& G = m.graphs;', '    bool capturing = false;'), encoding='utf-8')
(out / 'pending.inc').write_text(section('    bool pf_pending = false;', '    void submit_engram(') +
                                 section('    void cancel_pending_engram(', '    PinnedBuffer params;'), encoding='utf-8')
(out / 'select.inc').write_text(section('    if (slot == m.sequence) return;', '\n}'), encoding='utf-8')

source = (root / 'apps/cuda_ds41_prefill_main.cu').read_text(encoding='utf-8')
(out / 'same_floats.inc').write_text(section('bool same_floats(', 'std::uint64_t fnv('), encoding='utf-8')
compare = section('                    const bool le = batch_solo', '                    all_equal =')
start = source.index('if (js) js << s.str()', source.index(compare))
end = source.index('\n            }', start)
status = source[source.index(';', start)+1:end]
(out / 'batch_check.inc').write_text(compare + 'const bool all_equal = le;\n' + status, encoding='utf-8')

source = (root / 'apps/cuda_ds41_replica.cu').read_text(encoding='utf-8')
assignments = ['const std::uint32_t spare_reserve =', 'tin.residents =', 'bi.spare_slots =', 'to.spare_slots =']
(out / 'spares.inc').write_text(''.join(section(key, ';') + ';\n' for key in assignments), encoding='utf-8')
