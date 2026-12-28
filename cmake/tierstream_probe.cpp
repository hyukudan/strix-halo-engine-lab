#include <strix_stream/ss.h>
#include <tierstream/ts.h>

#if SS_ABI_VERSION != 1 || SS_MFILE != 1
#error Unsupported tierstream ABI or missing SS_MFILE
#endif

#ifdef STRIX_PROBE_DEVICE_GATED
#include <strix_stream/ss_test.h>
static_assert(SS_DG_PROTOCOL == 1 && sizeof(ss_dg_device_view::absent_err) == sizeof(void*));
#endif

int main() {
#ifdef STRIX_PROBE_DEVICE_GATED
    static_assert(sizeof(ss_options::source_identities) == sizeof(ss_file_identity*));
    auto* volatile view = &ts_dg_get_device_view_sized;
    auto* volatile export_ids = &ts_dg_enqueue_export;
    auto* volatile pressure = &ss_test_dg_pressure;
    if (!view || !export_ids || !pressure) return 1;
#endif
#ifdef STRIX_PROBE_HIP_DG
    static_assert(SS_DG_PROTOCOL == 1 && sizeof(ss_dg_device_view::absent_err) == sizeof(void*));
    auto* volatile layer = &ts_dg_begin_layer;
    auto* volatile hold = &ts_dg_make_resident;
    auto* volatile part = &ts_dg_enqueue_export_part;
    if (!layer || !hold || !part) return 1;
#endif
    auto* volatile open_file = &ss_mfile_open;
    ss_options options{};
    ss_budget budget{};
    ts_options_defaults(&options);
    ts_budget_defaults(&budget);
    return !open_file || ts_abi_version() != SS_ABI_VERSION || ss_abi_version() != SS_ABI_VERSION ||
           options.struct_size != sizeof(options) || budget.struct_size != sizeof(budget);
}
