#!/bin/bash
#
# Pin GPU work to one GPU, chosen by a fragment of its name: NVIDIA or AMD.
#
#     source pin-gpu.sh 3070               # pin the rest of this terminal session to the RTX 3070
#     ./pin-gpu.sh 4090 raven-server       # or run one command pinned (a script cannot set its caller's environment)
#     ./pin-gpu.sh largest raven-server    # or by memory, on NVIDIA: `largest`, `smallest`
#
# NVIDIA: the GPU goes into CUDA_VISIBLE_DEVICES by its UUID, not by an index. Two numberings are in play and they
# do not agree: nvidia-smi enumerates in PCI bus order, CUDA (hence torch) by default fastest first, so on a machine
# with an eGPU and an internal dGPU the two are exactly inverted, and a bus order can change with a driver or kernel
# update. A UUID names the same physical card in every numbering, so none of that matters here.
#
# AMD: the GPU goes into ROCR_VISIBLE_DEVICES, found by its name in rocminfo, the ROCm runtime's own list. By its
# UUID where it has one; an APU reports only the placeholder GPU-XX, and is then given by its position in that list,
# which is the runtime's own numbering. `largest` and `smallest` are refused there: an APU's memory figure is the
# firmware's small carve-out, not what the GPU uses. Tested on an APU (pinning keeps the GPU visible to torch, a
# position past the end hides it); choosing among several AMD GPUs, and the UUID path, have not been tested.
#
# A fragment that matches no GPU, or more than one, is an error listing the GPUs. Matching reads names only: a UUID
# is hex, and a fragment such as 3070 could occur in one. On a machine with neither vendor's tools it does nothing
# but say so: the command runs unpinned, and a sourced call leaves the shell as it was.

_pin_gpu_nvidia() {  # _pin_gpu_nvidia WANT: print the chosen GPU's UUID, or explain on stderr and fail
    local want=$1 gpus matches
    gpus=$(nvidia-smi --query-gpu=memory.total,uuid,name --format=csv,noheader,nounits) || return 1
    case $want in
        largest) sort -t, -k1,1n <<< "$gpus" | tail -1 | cut -d, -f2 | tr -d ' '; return ;;
        smallest) sort -t, -k1,1n <<< "$gpus" | head -1 | cut -d, -f2 | tr -d ' '; return ;;
    esac
    matches=$(awk -F', ' -v want="$want" 'index(tolower($3), tolower(want)) {print $2}' <<< "$gpus")
    if [ "$(grep -c . <<< "$matches")" -ne 1 ]; then
        echo "pin-gpu: \"$want\" matches $( [ -z "$matches" ] && echo no GPU || echo more than one GPU); the GPUs:" >&2
        cut -d, -f3 <<< "$gpus" | sed 's/^ */  /' >&2
        return 1
    fi
    echo "$matches"
}

_pin_gpu_amd() {  # _pin_gpu_amd WANT: print the chosen GPU's UUID, or its position in rocminfo's list; or fail
    local want=$1 gpus matches uuid
    case $want in
        largest|smallest)
            echo "pin-gpu: \"$want\" works on NVIDIA only; name the AMD GPU by a fragment of its name" >&2
            return 1 ;;
    esac
    # One line per GPU agent: position, UUID, marketing name.
    gpus=$(rocminfo 2>/dev/null | awk '
        /^Agent [0-9]+/ {a++}
        /^ *Marketing Name:/ {sub(/^ *Marketing Name: */, ""); sub(/ *$/, ""); name[a] = $0}
        /^ *Device Type:/ {type[a] = $3}
        /^ *Uuid:/ {uuid[a] = $2}
        END {for (i = 1; i <= a; i++) if (type[i] == "GPU") printf "%d\t%s\t%s\n", g++, uuid[i], name[i]}')
    matches=$(awk -F'\t' -v want="$want" 'index(tolower($3), tolower(want))' <<< "$gpus")
    if [ "$(grep -c . <<< "$matches")" -ne 1 ]; then
        echo "pin-gpu: \"$want\" matches $( [ -z "$matches" ] && echo no GPU || echo more than one GPU); the GPUs:" >&2
        cut -f3 <<< "$gpus" | sed 's/^/  /' >&2
        return 1
    fi
    uuid=$(cut -f2 <<< "$matches")
    if [[ $uuid == GPU-* && $uuid != GPU-XX ]]; then
        echo "$uuid"
    else
        cut -f1 <<< "$matches"
    fi
}

_pin_gpu_choice() {  # _pin_gpu_choice WANT: print VARIABLE=VALUE to pin; exit 2 if there is nothing to pin with
    local value
    if command -v nvidia-smi > /dev/null; then
        value=$(_pin_gpu_nvidia "$1") && echo "CUDA_VISIBLE_DEVICES=$value"
    elif command -v rocminfo > /dev/null; then
        value=$(_pin_gpu_amd "$1") && echo "ROCR_VISIBLE_DEVICES=$value"
    else
        return 2
    fi
}

_pin_gpu_shell() {  # sourced: pin the calling shell. A function, so nothing but the pin is left in the shell.
    local choice status=0
    if [ -z "${1:-}" ]; then
        echo "pin-gpu: which GPU? A fragment of its name (4090), or largest, or smallest" >&2
        status=1
    else
        choice=$(_pin_gpu_choice "$1")
        case $? in
            0) export "${choice?}"; echo "pin-gpu: $choice" ;;
            2) echo "pin-gpu: no NVIDIA or AMD GPU tools here; nothing pinned" >&2 ;;
            *) status=1 ;;
        esac
    fi
    unset -f _pin_gpu_nvidia _pin_gpu_amd _pin_gpu_choice _pin_gpu_shell
    return $status
}

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    _pin_gpu_shell "$@"
    return  # with the function's status
fi

if [ $# -lt 2 ]; then
    echo "usage: pin-gpu.sh GPU COMMAND [ARGS...]    or, to pin this shell: source pin-gpu.sh GPU" >&2
    exit 1
fi
choice=$(_pin_gpu_choice "$1")
case $? in
    0) export "${choice?}" ;;
    2) echo "pin-gpu: no NVIDIA or AMD GPU tools here; running unpinned" >&2 ;;
    *) exit 1 ;;
esac
shift
exec "$@"
