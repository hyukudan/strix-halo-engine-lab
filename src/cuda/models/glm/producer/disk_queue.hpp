#pragma once
#include "strix/exec/tierstream_policy.hpp"
#include <cstdint>
#include <string>

namespace strix::glm::rtxpf::producer {
inline constexpr unsigned disk_queue_regime=~0u; // unset; 0 remains explicit auto
inline std::string disk_queue_requested(unsigned asked){return asked==disk_queue_regime?"unset: regime":asked?std::to_string(asked):"auto";}
inline unsigned resolved_disk_queue(unsigned asked,std::uint64_t billed_readers){return asked&&asked!=disk_queue_regime?asked:billed_readers>1?0u:1u;}
// Auto was never slower in measured cell means at 76 % file share; 61 % has a slower
// cold-1K cell. Full card (~1-4 % at tile 2048) ties. The cut sits between 61 % and 76 %.
inline constexpr unsigned disk_queue_regime_min_file_percent=70;
inline bool disk_queue_regime_admits(std::uint64_t file_units,std::uint64_t keys){return keys&&file_units*100>=keys*disk_queue_regime_min_file_percent;}
inline unsigned auto_disk_queue_bound(const std::string& weight_dirs,unsigned staging){
    return ::strix::exec::ts_policy::reader_bound(weight_dirs, staging);
}
}
