#!/usr/bin/env bash
# Build MiniTorch's CUDA shared libraries into minitorch/cuda_kernels/.
# Run from the repository root on a machine with nvcc.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v nvcc >/dev/null || {
  echo "nvcc not found; activate a CUDA toolkit environment" >&2
  exit 1
}
mkdir -p minitorch/cuda_kernels

# The LightSeq-derived helper headers are vendored so compilation is offline
# and reproducible. Fail before invoking nvcc if any dependency is incomplete.
printf '%s  %s\n' \
  f75257e5b157e3486517fef71287cd60490eec200d2be710cbc0c83252d2abd2 kernels/includes/block_reduce.h \
  3fbc7f199be46cdd7bc1128ad7f100493751bc7e6efe90c9948ebf0cafb7a07e kernels/includes/kernels.h \
  153559b2ec9df50f76f2335a09a8d88b828f93a3067c5ac807c76b08bffce45f kernels/includes/cuda_util.h \
  9edcd611c0df373073ab6bbf3c9c203cc85a4c9702b5e2f0f67b3c4fc6e35a6f kernels/includes/common.h \
  | sha256sum --check --status

for name in combine softmax_kernel layernorm_kernel ragged_attention; do
  nvcc -o "minitorch/cuda_kernels/${name}.so" --shared "kernels/${name}.cu" -Xcompiler -fPIC
done
echo "built: $(ls minitorch/cuda_kernels)"
