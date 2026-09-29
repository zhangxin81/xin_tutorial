#!/usr/bin/env bash
# Task 11 one-shot script: build the FP32 LayerNorm comparison binary and run
# the three experiment configs (typical / short-row / cancellation stress).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCH="${CUDA_ARCH:-sm_90}"
BIN="${ROOT_DIR}/build/layernorm_compare"

for cuda_dir in /usr/local/cuda /usr/local/cuda-*; do
  if [[ -d "${cuda_dir}/bin" ]]; then
    export PATH="${cuda_dir}/bin:${PATH}"
  fi
done

mkdir -p "${ROOT_DIR}/build"
nvcc -O3 -std=c++17 -lineinfo -arch="${ARCH}" -o "${BIN}" "${ROOT_DIR}/src/layernorm_compare.cu"

echo "== 4096x1024 (typical hidden size) =="
"${BIN}" --rows=4096 --cols=1024 --iters=50 --warmup=10
echo
echo "== 65536x128 (short rows, many rows) =="
"${BIN}" --rows=65536 --cols=128 --iters=50 --warmup=10
echo
echo "== 4096x1024 offset=10000 (cancellation stress) =="
"${BIN}" --rows=4096 --cols=1024 --iters=50 --warmup=10 --offset=10000 --scale=1

echo
echo "Smoke test OK. For the recorded H20 numbers and the NCU workflow, see README.md."
