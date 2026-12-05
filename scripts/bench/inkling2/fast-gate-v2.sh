#!/usr/bin/env bash
# Run "arm" once per GPU ticket on the same machine and binary. Reduce on CPU.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source "$(dirname "${BASH_SOURCE[0]}")/gate-ticket.sh"
rows=64
vocabulary=200058
# Candidate weight arm: STRIX_INKLING_GATE_WEIGHTS = shared policy key (default the Q8_0 policy; low-bit mixes
# weights.attention_head.q6_g64@1, weights.attention_q4_g64.head_q6_g64@1, weights.attention_head.q4_g64@1,
# weights.head.q6_g64@1, weights.head.q4_g64@1, weights.head.sp4t@1 (Strix pack SP4, calibrated pack only)),
# STRIX_INKLING_GATE_TIER = fast (default) or turbo, STRIX_INKLING_GATE_STORAGE = the expected receipt storage text.
# A low-bit candidate pins its calibrated pack: STRIX_LOWBIT_PACK = the pack file (required; every case of CAND and CANDF
# must load that one file, its engine receipt must name a calibrated identity). "qual" writes OUT/qual-MODE.receipt:
# the reducer source digest and command, the pack digest and the reducer output; a decision row cites that file.
# STRIX_INKLING_GATE_ROUTE=decode-arm (the low-bit default) uses --qualify-decode-weights to collect evidence on
# BF16 prefill plus compact decode without a decision row. arm uses --qualify-weights (one image for all chunks).
# STRIX_INKLING_GATE_ROUTE=route-prune qualifies the TURBO route cap with BF16 weights in decode mode.
# STRIX_INKLING_GATE_ROUTE=hip-iu4 qualifies rotated IU4A4 on HIP prefill with the checkpoint's experts.
# STRIX_INKLING_GATE_ROUTE=kv, STRIX_INKLING_GATE_KV=fp8|int8|int4|nvfp4 qualify paged KV
# against paged BF16 with the same weights and route-tap protocol.
# Each candidate process must report its route and the full identity of the opened pack, if used.
# "resolved" checks a load-time image fingerprint supplied in STRIX_INKLING_GATE_PACK_IDENTITY.
weight_policy=${STRIX_INKLING_GATE_WEIGHTS:-weights.attention_head.q8_0@1}
default_policy=weights.attention_head.q8_0@1  # the policy the BF16 arms resolve under (no qualification arm)
legacy_policy=inkling2-mini-attention-head-bf16-q8_0@1
cand_tier=${STRIX_INKLING_GATE_TIER:-fast}
cand_storage=${STRIX_INKLING_GATE_STORAGE:-gguf.q8_0@1}
case "$cand_tier" in fast|turbo) ;; *) echo "STRIX_INKLING_GATE_TIER must be fast or turbo" >&2; exit 2 ;; esac
lowbit_candidate=0
[[ $weight_policy == *q4_g64* || $weight_policy == *q6_g64* || $weight_policy == *sp4t* ]] && lowbit_candidate=1
cand_route=${STRIX_INKLING_GATE_ROUTE:-$([[ $lowbit_candidate == 1 ]] && echo decode-arm || echo arm)}
pack_identity=${STRIX_INKLING_GATE_PACK_IDENTITY:-}
cand_kv=${STRIX_INKLING_GATE_KV:-}
case "$cand_route" in
    arm) ;;
    kv)
        case "$cand_kv" in
            fp8|int8|int4|nvfp4) ;;
            *) echo "kv route requires STRIX_INKLING_GATE_KV=fp8|int8|int4|nvfp4" >&2; exit 2 ;;
        esac
        weight_policy=$default_policy
        cand_storage=plain.bf16@1
        lowbit_candidate=0
        export STRIX_INK_KV_PAGED=1 STRIX_MOE_EXPERTS_NVFP4=0 STRIX_MOE_EXPERTS_SP3=0
        export STRIX_INK_LOWBIT_HEAD=0 STRIX_INK_CUDA_SP4=0
        export STRIX_INK_MOE_W4A4=0 STRIX_INKLING_DECODE_SPLIT=0 STRIX_INK_PREFILL_FP8=0 STRIX_INK_VERIFY_ROWS=0
        export STRIX_INK_DENSE_A4W4=0
        ;;
    route-prune)
        cand_tier=${STRIX_INKLING_GATE_TIER:-turbo}
        [[ $cand_tier == turbo ]] || { echo "route-prune requires the turbo tier" >&2; exit 2; }
        weight_policy=$default_policy
        cand_storage=plain.bf16@1
        lowbit_candidate=0
        ;;
    hip-iu4)
        cand_tier=${STRIX_INKLING_GATE_TIER:-turbo}
        [[ $cand_tier == turbo ]] || { echo "hip-iu4 requires the turbo tier" >&2; exit 2; }
        weight_policy=$default_policy
        cand_storage=plain.bf16@1
        lowbit_candidate=0
        unset STRIX_LOWBIT_PACK
        export STRIX_INK_MOE_W4A4=0 STRIX_INK_PREFILL_BATCH=0 STRIX_INK_PREFILL_FP8=0 STRIX_INK_DENSE_A4W4=0
        export STRIX_INK_KV_PAGED=0 STRIX_MOE_EXPERTS_NVFP4=0 STRIX_MOE_EXPERTS_SP3=0 STRIX_MOE_EXPERTS_C1=0
        export STRIX_INK_INTEGER_PREFILL_DENSE=0 STRIX_INK_INTEGER_PREFILL_MOE=0
        export STRIX_INK_LOWBIT_HEAD=0 STRIX_INK_CUDA_SP4=0
        export STRIX_INK_TENSOR_HEAD=0 STRIX_INK_TENSOR_ATTENTION=0 STRIX_INK_TENSOR_DRAFT=0
        ;;
    decode-arm) [[ $lowbit_candidate == 1 ]] || { echo "$cand_route needs a low-bit candidate policy" >&2; exit 2; } ;;
    resolved)
        [[ $pack_identity =~ ^[0-9a-f]{64}$ ]] || { echo "resolved route needs a complete pack fingerprint" >&2; exit 2; }
        ;;
    *) echo "STRIX_INKLING_GATE_ROUTE must be decode-arm, arm, resolved, route-prune, hip-iu4 or kv" >&2; exit 2 ;;
esac
ticket_settings="tier=$cand_tier policy=$weight_policy storage=$cand_storage route=$cand_route"
if [[ $cand_route == resolved ]]; then ticket_settings+=" pack=$pack_identity"; fi
if [[ $cand_route == kv ]]; then ticket_settings+=" layout=paged128 kv=$cand_kv"; fi

usage() {
    echo "usage: $0 arm BIN MODEL MANIFEST OUT REF|REF2|NULL|CAND|CANDF|NULLF prefill|decode [--case NAME ...] [ENGINE_ARGS...]" >&2
    echo "       $0 qual MANIFEST OUT prefill|decode [GATE_ARGS...]" >&2
    echo "       $0 --expect-identical MANIFEST OUT prefill|decode" >&2
    exit 2
}

fail() { echo "$*" >&2; exit 2; }

read_windows() {
    case "$mode" in prefill|decode) ;; *) usage ;; esac
    if [[ $cand_route == hip-iu4 && $mode != prefill ]]; then fail "hip-iu4 requires prefill mode"; fi
    manifest=$(realpath -- "$manifest")
    out=$(realpath -m -- "$out")
    local evidence
    evidence=$(python3 - "$manifest" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
manifest_bytes = manifest.read_bytes()
digest = hashlib.sha256(manifest_bytes)
names = {}
for line in manifest_bytes.decode("utf-8").splitlines():
    fields = line.split()
    if not fields or fields[0].startswith("#"):
        continue
    name = fields[0]
    if len(fields) != 3 or not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in names:
        sys.exit(f"invalid manifest line: {line!r}")
    names[name] = None
    digest.update(hashlib.sha256((manifest.parent / fields[2]).read_bytes()).digest())
if len(names) < 16:
    sys.exit("the kit requires at least 16 manifest windows")
classes = manifest.with_name("classes.json")
if not classes.is_file():
    sys.exit("declare a content class and prompt-length band for every window in classes.json")
classes_bytes = classes.read_bytes()
labels = json.loads(classes_bytes)
if not isinstance(labels, dict) or labels.keys() != names.keys() or any(
        not isinstance(label, str) or not label.strip() for label in labels.values()):
    sys.exit("classes.json must label each manifest window exactly once")
digest.update(hashlib.sha256(classes_bytes).digest())
bands = manifest.with_name("bands.json")
if bands.is_file():
    bands_bytes = bands.read_bytes()
    labels = json.loads(bands_bytes)
    if not isinstance(labels, dict) or labels.keys() != names.keys() or any(
            not isinstance(label, str) or not label.strip() for label in labels.values()):
        sys.exit("bands.json must label each manifest window exactly once")
    digest.update(hashlib.sha256(bands_bytes).digest())
print(digest.hexdigest())
print(*names, sep="\n")
PY
    )
    mapfile -t cases <<< "${evidence//$'\r'/}"
    inputs=${cases[0]}
    cases=("${cases[@]:1}")
}

check_outputs() {
    local arm=$1 case_name dump storage=plain.bf16@1 policy=$default_policy
    case "$arm" in CAND|CANDF) storage=$cand_storage policy=$weight_policy ;; esac
    shift
    for case_name in "$@"; do
        dump="$out/$case_name-$arm.f32"
        [[ -f $dump && $(stat -c %s -- "$dump") == "$((rows * vocabulary * 4))" ]] ||
            fail "missing or wrong-size dump: $dump"
        [[ -f "$out/$case_name-$arm.ids" && $(wc -l < "$out/$case_name-$arm.ids") == "$rows" ]] ||
            fail "missing or wrong-size ID dump: $case_name $arm"
        [[ -s "$out/log/$case_name.$arm.stderr" ]] || fail "missing route receipt for $case_name $arm"
        { grep -Fxq -- "strix-weight-load/v1 $policy $storage" "$out/log/$case_name.$arm.stderr" ||
            grep -Fxq -- "strix-weight-load/v1 $legacy_policy $storage" "$out/log/$case_name.$arm.stderr"; } ||
            fail "missing effective $storage receipt for $case_name $arm"
        case "$arm" in
            CAND|CANDF)
                if [[ $cand_route == resolved ]]; then
                    grep -Fxq -- "strix-weight-image/v1 $mode $pack_identity" "$out/log/$case_name.$arm.stderr" ||
                        fail "missing resolved $mode pack fingerprint for $case_name $arm"
                fi
                ;;
            NULL|NULLF)
                grep -Eq '^strix-route-file/v1 .*"null":\{"order":"[a-zA-Z0-9_.@-]+","applications":[1-9][0-9]*\}' \
                    "$out/log/$case_name.$arm.stderr" || fail "missing evaluation-order null receipt for $case_name $arm"
                ;;
        esac
        case "$arm" in
            REF|REF2|CANDF|NULLF)
                [[ -s "$out/routes/$case_name.$arm.rte" ]] || fail "missing routes for $case_name $arm"
                ;;
        esac
    done
}

check_ticket() {
    local arm=$1
    strix_gate_ticket_matches "$out/$arm.ticket" "$mode $rows $inputs $ticket_settings" ||
        fail "different gate inputs, tier, policy, storage or route: $arm"
    cmp -s -- "$out/REF.ticket" "$out/$arm.ticket" || fail "different binary or checkpoint: $arm"
    shift
    if [[ -d "$out/tickets" ]]; then
        for case_name in "$@"; do
            [[ -f "$out/tickets/$arm-$case_name" ]] || fail "missing completed case: $arm $case_name"
        done
    fi
    check_outputs "$arm" "$@"
}

check_reference_repeat() {
    check_ticket REF "${cases[@]}"
    check_ticket REF2 "${cases[@]}"
    local case_name
    for case_name in "${cases[@]}"; do
        cmp -- "$out/$case_name-REF.f32" "$out/$case_name-REF2.f32"
        cmp -- "$out/$case_name-REF.ids" "$out/$case_name-REF2.ids"
        cmp -- "$out/routes/$case_name.REF.rte" "$out/routes/$case_name.REF2.rte"
    done
    echo "PASS: REF and REF2 IDs, logits and routes are byte-identical across ${#cases[@]} windows"
}

action=${1:-}
case "$action" in
    arm)
        [[ $# -ge 7 ]] || usage
        binary=$(realpath -- "$2")
        model=$(realpath -- "$3")
        manifest=$4 out=$5 arm=$6 mode=$7
        shift 7
        read_windows
        mkdir -p -- "$out/routes"
        selected=()
        capture_manifest=$manifest
        while [[ ${1:-} == --case ]]; do
            [[ $# -ge 2 ]] || usage
            case_name=$2
            [[ " ${cases[*]} " == *" $case_name "* && "$case_name" =~ ^[a-zA-Z0-9_-]+$ ]] ||
                fail "unknown manifest case: $case_name"
            if (( ${#selected[@]} > 0 )); then
                [[ " ${selected[*]} " != *" $case_name "* ]] || fail "duplicate requested case: $case_name"
            fi
            selected+=("$case_name")
            shift 2
        done
        if (( ${#selected[@]} > 0 )); then
            [[ -d "$out/tickets" || ! -e "$out/REF.ticket" ]] || fail "cannot resume a whole-manifest ticket by case"
            mkdir -p -- "$out/tickets"
            for case_name in "${selected[@]}"; do
                [[ ! -e "$out/tickets/$arm-$case_name" ]] || fail "case already completed: $arm $case_name"
            done
            capture_manifest=$(mktemp -- "$(dirname "$manifest")/.stripe-inkling-windows.XXXXXX")
            trap 'rm -f -- "$capture_manifest"' EXIT
            awk -v selected="${selected[*]}" 'BEGIN {split(selected, cases); for (i in cases) wanted[cases[i]]=1}
                $1 in wanted {print}' "$manifest" > "$capture_manifest"
        else
            [[ ! -d "$out/tickets" ]] || fail "resume this capture with --case"
            [[ ! -e "$out/$arm.ticket" ]] || fail "ticket already completed: $arm"
            selected=("${cases[@]}")
        fi
        unset STRIX_MOE_ROUTES_OUT STRIX_MOE_ROUTES_IN STRIX_MOE_ROUTE_NULL STRIX_INK_ROUTE_PRUNE
        if [[ $cand_route == route-prune && $mode != decode ]]; then
            fail "route-prune requires decode mode"
        fi
        tier=exact
        weight_args=(--no-weight-q8)
        kv_args=()
        if [[ $cand_route == kv || $cand_route == hip-iu4 ]]; then kv_args=(--kv bf16); fi
        for option in "$@"; do
            case "$option" in
                --case|--profile|--qualify-q8|--qualify-weights|--qualify-decode-weights|--no-weight-q8|--gate-*) fail "the gate kit controls $option" ;;
                --kv|--kv=*) if [[ ${#kv_args[@]} != 0 ]]; then fail "the $cand_route gate controls $option"; fi ;;
            esac
        done
        case "$arm" in
            REF|REF2|CANDF|NULLF) export STRIX_MOE_ROUTES_OUT="$out/routes/{case}.$arm.rte" ;;
            CAND|NULL) export STRIX_MOE_ROUTES_IN="$out/routes/{case}.REF.rte" ;;
            *) usage ;;
        esac
        case "$arm" in
            CAND|CANDF)
                tier=$cand_tier
                case "$cand_route" in
                    decode-arm)
                        [[ $mode == decode ]] || fail "decode-arm requires decode mode"
                        weight_args=(--qualify-decode-weights "$weight_policy")
                        ;;
                    arm) weight_args=(--qualify-weights "$weight_policy") ;;
                    kv) kv_args=(--kv "$cand_kv") ;;
                    route-prune) export STRIX_INK_ROUTE_PRUNE=1 ;;
                    hip-iu4) export STRIX_INK_MOE_W4A4=iu4 ;;
                    resolved) weight_args=() ;;
                esac
                ;;
        esac
        pack_line=
        case "$arm" in
            CAND|CANDF)
                if [[ $lowbit_candidate == 1 && $cand_route != resolved ]]; then
                    [[ -n ${STRIX_LOWBIT_PACK:-} && -f $STRIX_LOWBIT_PACK ]] ||
                        fail "a low-bit candidate pins its calibrated pack: set STRIX_LOWBIT_PACK to the pack file"
                    pack_line="pack $(sha256sum < "$STRIX_LOWBIT_PACK" | cut -d' ' -f1) route $cand_route"
                fi
                ;;
            *) unset STRIX_LOWBIT_PACK ;;
        esac
        case "$arm" in NULL|NULLF) weight_args+=(--gate-order-null) ;; esac
        binary_hash=$(sha256sum < "$binary")
        # Checkpoint identity for this same-machine kit without re-reading the weights.
        model_identity=$(stat -Lc '%d %i %s %y %n' -- "$model")
        engine_args_hash=$(printf '%s\0' "$@" | sha256sum)
        ticket=$(printf '%s\n' "$mode $rows $inputs $ticket_settings" "$binary_hash" "$model_identity" "$engine_args_hash")
        if [[ $arm != REF ]]; then
            check_ticket REF "${selected[@]}"
        fi
        if [[ -e "$out/REF.ticket" ]]; then
            [[ $(< "$out/REF.ticket") == "$ticket" ]] || fail "use the reference binary, checkpoint and engine options"
        fi
        # The engine's load receipts (one process for every selected case) are kept next to the per-case logs.
        mkdir -p -- "$out/log"
        process_log="$out/log/$arm.$(date +%s).$$.process.stderr"
        status=0
        timeout -k 2s "${STRIX_INKLING_GATE_TIMEOUT:-110s}" "$binary" "$model" "$@" --profile "$tier" "${weight_args[@]}" "${kv_args[@]}" \
            --gate-manifest "$capture_manifest" --gate-out "$out" --gate-arm "$arm" --gate-rows "$rows" --gate-mode "$mode" \
            2> "$process_log" || status=$?
        cat -- "$process_log" >&2
        (( status == 0 )) || exit "$status"
        check_outputs "$arm" "${selected[@]}"
        if [[ $cand_route == kv ]]; then
            grep -Fxq 'kv_layout=paged128' "$process_log" &&
                grep -Fq "strix-kv: {\"precision\":\"${kv_args[1]}\"" "$process_log" ||
                fail "the $arm process did not execute paged ${kv_args[1]} KV"
        fi
        if [[ $cand_route == route-prune && ( $arm == CAND || $arm == CANDF ) ]]; then
            grep -Fxq 'Inkling route_prune inkling2-mini-route-prune@1' "$process_log" ||
                fail "the candidate did not bind the route-prune policy: $arm ${selected[*]}"
        fi
        if [[ $cand_route == hip-iu4 ]]; then
            case "$arm" in
                CAND|CANDF)
                    grep -Eq '^strix-moe-iu4a4 grouped-iu4a4-rot-v1 layers [1-9][0-9]*/[1-9][0-9]* ' "$process_log" ||
                        fail "the candidate did not load rotated IU4A4 expert images: $arm ${selected[*]}"
                    ;;
                *)
                    if grep -Fq 'strix-moe-iu4a4 ' "$process_log"; then fail "unexpected IU4A4 in the $arm arm"; fi
                    ;;
            esac
        fi
        if [[ -n $pack_line ]]; then
            # The pack this process opened (full identity) and the route it admitted: the decision row keeps the BF16
            # image for the prompt prefill and runs the low-bit copies in decode steps; the arm runs one image.
            # Route forms: the step band ("decode widths 1,8,16", or "1..N" since the band became a range) or a fixed
            # SP4T head image read by every width ("decode+verify every width").
            route_re='$'
            [[ $cand_route != arm ]] &&
                route_re=' image bf16\+lowbit decode( widths (1,8,16|1\.\.[0-9]+)|\+verify every width) \(prefill bf16\)$'
            opened=$(grep -E "^strix-lowbit-pack/v2 calibrated identity [0-9a-f]{64} matrices [0-9]+/[0-9]+$route_re" \
                "$process_log" | sort -u)
            [[ -n $opened && $(printf '%s\n' "$opened" | wc -l) == 1 ]] ||
                fail "the candidate did not load its calibrated pack on the $cand_route route: $arm ${selected[*]}"
            pack_line+=" identity $(printf '%s\n' "$opened" | cut -d' ' -f4)"
            if [[ -e "$out/candidate.pack" ]]; then
                [[ $(< "$out/candidate.pack") == "$pack_line" ]] || fail "every candidate case uses one pack and route"
            fi
            printf '%s\n' "$pack_line" > "$out/candidate.pack"
        fi
        if [[ $cand_route == resolved && ( $arm == CAND || $arm == CANDF ) ]]; then
            printf 'pack %s route %s\n' "$pack_identity" "$cand_route" > "$out/candidate.pack"
        fi
        printf '%s\n' "$ticket" > "$out/$arm.ticket"
        if [[ -d "$out/tickets" ]]; then
            for case_name in "${selected[@]}"; do touch -- "$out/tickets/$arm-$case_name"; done
        fi
        ;;
    qual)
        [[ $# -ge 4 ]] || usage
        manifest=$2 out=$3 mode=$4
        shift 4
        read_windows
        for arm in REF NULL CAND CANDF NULLF; do check_ticket "$arm" "${cases[@]}"; done
        promotion=0
        qual_args=()
        band_args=()
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --allow-null-floor) qual_args+=("$1"); band_args+=("$1"); shift ;;
                --promotion) promotion=1; qual_args+=("$1"); shift ;;
                --null-control-witness|--held-out-witness)
                    [[ $# -ge 2 && -f $2 ]] || fail "$1 needs a witness file"
                    qual_args+=("$1" "$2")
                    shift 2
                    ;;
                --frozen-qualification)
                    [[ $# -ge 3 && -f $2 && $3 =~ ^[0-9a-f]{64}$ ]] || fail "$1 needs a plan file and SHA-256"
                    qual_args+=("$1" "$2" "$3")
                    shift 3
                    ;;
                *) fail "unsupported qual option: $1" ;;
            esac
        done
        if [[ $promotion == 1 ]]; then check_reference_repeat; fi
        reducer=(python3 "$repo/tools/strix-gate/gate_v2.py" qual "$out" --format head --manifest "$manifest"
            --head-rows "$rows" --ref REF --null NULL --cand CAND --cand-free CANDF --null-free NULLF --tier "$cand_tier")
        reducer_args=("${reducer[@]}" "${qual_args[@]}")
        receipt="$out/qual-$mode.receipt"
        {
            echo "strix-gate-qual/v1 mode $mode tier $cand_tier policy $weight_policy storage $cand_storage route $cand_route inputs $inputs"
            if [[ $cand_route == kv ]]; then echo "layout paged128 kv $cand_kv"; fi
            echo "reducer $(sha256sum < "$repo/tools/strix-gate/gate_v2.py" | cut -d' ' -f1) ${reducer_args[*]}"
            if [[ -f "$out/candidate.pack" ]]; then cat -- "$out/candidate.pack"; else echo "pack none"; fi
        } > "$receipt"
        if [[ $promotion == 1 && -f "$(dirname "$manifest")/bands.json" ]]; then
            "${reducer[@]}" "${band_args[@]}" --classes "$(dirname "$manifest")/bands.json" --json "$out/gate-$mode-bands.json" |
                tee -a -- "$receipt"
        fi
        "${reducer_args[@]}" --classes "$(dirname "$manifest")/classes.json" --json "$out/gate-$mode.json" | tee -a -- "$receipt"
        if [[ $promotion == 0 && -f "$(dirname "$manifest")/bands.json" ]]; then
            "${reducer_args[@]}" --classes "$(dirname "$manifest")/bands.json" --json "$out/gate-$mode-bands.json" |
                tee -a -- "$receipt"
        fi
        ;;
    --expect-identical)
        [[ $# == 4 ]] || usage
        manifest=$2 out=$3 mode=$4
        read_windows
        check_reference_repeat
        ;;
    *) usage ;;
esac
