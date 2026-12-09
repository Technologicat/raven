#!/bin/bash
#
# Pin CUDA work to one NVIDIA GPU, chosen by a fragment of its name.
#
#     source pin-gpu.sh 3070               # pin the rest of this terminal session to the RTX 3070
#     ./pin-gpu.sh 4090 raven-server       # or run one command pinned (a script cannot set its caller's environment)
#     ./pin-gpu.sh largest raven-server    # or choose by memory: `largest`, `smallest`
#
# The GPU goes into CUDA_VISIBLE_DEVICES by its UUID, not by an index. Two numberings are in play and they do not
# agree: nvidia-smi enumerates in PCI bus order, CUDA (hence torch) by default fastest first, so on a machine with
# an eGPU and an internal dGPU the two are exactly inverted, and a bus order can change with a driver or kernel
# update. A UUID names the same physical card in every numbering, so none of that matters here. A fragment that
# matches no GPU, or more than one, is an error listing the GPUs. On a machine without nvidia-smi (an AMD GPU, say)
# it does nothing but say so: the command runs unpinned, and a sourced call leaves the shell as it was.

_pin_gpu_uuid() {  # _pin_gpu_uuid WANT: print the chosen GPU's UUID, or explain on stderr and fail
    local want=$1 gpus
    gpus=$(nvidia-smi --query-gpu=memory.total,uuid,name --format=csv,noheader,nounits) || return 1
    case $want in
        largest) sort -t, -k1,1n <<< "$gpus" | tail -1 | cut -d, -f2 | tr -d ' ' ;;
        smallest) sort -t, -k1,1n <<< "$gpus" | head -1 | cut -d, -f2 | tr -d ' ' ;;
        *)
            # The name only: a UUID is hex, and a fragment such as 3070 could occur in one.
            local matches
            matches=$(awk -F', ' -v want="$want" 'index(tolower($3), tolower(want)) {print $2}' <<< "$gpus")
            if [ "$(grep -c . <<< "$matches")" -ne 1 ]; then
                echo "pin-gpu: \"$want\" matches $( [ -z "$matches" ] && echo no GPU || echo more than one GPU); the GPUs:" >&2
                cut -d, -f3 <<< "$gpus" | sed 's/^ */  /' >&2
                return 1
            fi
            echo "$matches"
            ;;
    esac
}

_pin_gpu_shell() {  # sourced: pin the calling shell. A function, so nothing but the pin is left in the shell.
    local choice status=0
    if [ -z "${1:-}" ]; then
        echo "pin-gpu: which GPU? A fragment of its name (4090), or largest, or smallest" >&2
        status=1
    elif ! command -v nvidia-smi > /dev/null; then
        echo "pin-gpu: no NVIDIA GPU here; nothing pinned" >&2
    elif choice=$(_pin_gpu_uuid "$1"); then
        export CUDA_VISIBLE_DEVICES=$choice
        echo "pin-gpu: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    else
        status=1
    fi
    unset -f _pin_gpu_uuid _pin_gpu_shell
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
if ! command -v nvidia-smi > /dev/null; then
    echo "pin-gpu: no NVIDIA GPU here; running unpinned" >&2
    shift
    exec "$@"
fi
choice=$(_pin_gpu_uuid "$1") || exit 1
shift
CUDA_VISIBLE_DEVICES=$choice exec "$@"
