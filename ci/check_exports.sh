#!/bin/bash
# Fail if libcudaDecon / libradialft stop exporting any C function that
# downstream ctypes wrappers (pycudadecon, LLSpy) look up by name.
# usage: check_exports.sh path/to/libcudaDecon.so path/to/libradialft.so
set -euo pipefail

check() {
  local lib=$1; shift
  local exported missing=0
  exported=$(nm -D --defined-only "$lib" | awk '{print $NF}')
  for sym in "$@"; do
    if ! grep -qx "$sym" <<<"$exported"; then
      echo "MISSING: $sym in $lib"
      missing=1
    fi
  done
  [ $missing -eq 0 ] && echo "ok: $lib exports all $# expected symbols"
  return $missing
}

status=0
check "$1" \
  RL_interface_init RL_interface RL_cleanup cuda_reset \
  get_output_nx get_output_ny get_output_nz get_version \
  Deskew_interface Affine_interface Affine_interface_RA \
  camcor_interface_init camcor_interface || status=1
check "$2" makeOTF || status=1
exit $status
