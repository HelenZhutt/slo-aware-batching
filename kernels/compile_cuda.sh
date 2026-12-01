#!/usr/bin/env bash
# Build MiniTorch's CUDA shared libraries into minitorch/cuda_kernels/.
# Run from the repository root on a machine with nvcc.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v nvcc >/dev/null || { echo "nvcc not found; activate a CUDA toolkit environment" >&2; exit 1; }
for header in block_reduce common cuda_util kernels; do
  test -f "kernels/includes/${header}.h" || { echo "missing kernels/includes/${header}.h" >&2; exit 1; }
done
mkdir -p minitorch/cuda_kernels
for name in combine softmax_kernel layernorm_kernel ragged_attention; do
  nvcc -o "minitorch/cuda_kernels/${name}.so" --shared "kernels/${name}.cu" -Xcompiler -fPIC
done
echo "built: $(ls minitorch/cuda_kernels)"
