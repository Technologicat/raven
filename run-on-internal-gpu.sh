#!/bin/bash
#
# Pin CUDA work to the internal GPU of a laptop with an eGPU (external GPU) attached: the GPU with less memory. The
# same as `source pin-gpu.sh smallest`; pin-gpu.sh's header explains why it pins by UUID, which makes the order in
# which nvidia-smi and CUDA number the GPUs irrelevant.
#
#     source run-on-internal-gpu.sh

if ! command -v nvidia-smi > /dev/null; then
    # Not an NVIDIA machine (an AMD GPU, say): there is no eGPU arrangement for this script to handle.
    echo "run-on-internal-gpu.sh: no NVIDIA GPU; nothing to do."
    # `return` ends a sourced script; executed, it fails, and `exit` ends it instead.
    # shellcheck disable=SC2317
    return 0 2>/dev/null || exit 0
fi
# shellcheck source-path=SCRIPTDIR
# shellcheck source=pin-gpu.sh
source "$(dirname "${BASH_SOURCE[0]}")/pin-gpu.sh" smallest
