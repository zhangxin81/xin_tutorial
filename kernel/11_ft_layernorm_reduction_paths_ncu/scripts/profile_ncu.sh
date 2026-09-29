#!/usr/bin/env bash
# Profile the three LayerNorm kernels with Nsight Compute, then export evidence:
#   benchmark_stdout.txt                     three event-timing configs
#   ncu/layernorm_<kernel>_4096x1024.ncu-rep binary report (open with NCU UI)
#   ncu/layernorm_<kernel>_4096x1024.raw.csv raw metric table (--page raw --csv)
#   ncu/layernorm_<kernel>_4096x1024.sass.txt SASS with per-instruction counters
#   ncu_summary.md                           parsed summary (needs python3)
# Output goes OUTSIDE the repo by default:
#   <repo>/../worker_results/layernorm_reduction_paths_ncu_<UTC tag>/
# Override with OUT_DIR or RUN_TAG.
set -euo pipefail

TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="${CUDA_ARCH:-sm_90}"
RUN_TAG="${RUN_TAG:-$(date -u '+%Y%m%dT%H%M%SZ')}"
OUT_DIR="${OUT_DIR:-$(cd "${TASK_DIR}/../../.." && pwd)/worker_results/layernorm_reduction_paths_ncu_${RUN_TAG}}"
NCU_BIN="${NCU_BIN:-}"
BIN="${OUT_DIR}/layernorm_compare"
mkdir -p "${OUT_DIR}/ncu"

for cuda_dir in /usr/local/cuda /usr/local/cuda-*; do
  if [[ -d "${cuda_dir}/bin" ]]; then
    export PATH="${cuda_dir}/bin:${PATH}"
    export LD_LIBRARY_PATH="${cuda_dir}/lib64:${LD_LIBRARY_PATH:-}"
  fi
done

if [[ -z "${NCU_BIN}" ]]; then
  NCU_BIN="$(command -v ncu || true)"
fi
if [[ -z "${NCU_BIN}" ]]; then
  for candidate in \
    /usr/local/cuda/bin/ncu \
    /usr/local/cuda-*/bin/ncu \
    /opt/nvidia/nsight-compute/*/ncu \
    /opt/nvidia/nsight-compute/*/target/linux-desktop-glibc_*/ncu; do
    if [[ -x "${candidate}" ]]; then
      NCU_BIN="${candidate}"
      break
    fi
  done
fi
if [[ -z "${NCU_BIN}" || ! -x "${NCU_BIN}" ]]; then
  echo "ncu was not found in PATH. Set NCU_BIN=/path/to/ncu and retry." >&2
  exit 127
fi

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader \
  > "${OUT_DIR}/gpu.txt" 2>/dev/null || true
"${NCU_BIN}" --version > "${OUT_DIR}/ncu_version.txt" 2>&1
nvcc --version > "${OUT_DIR}/nvcc_version.txt" 2>&1
date -u '+run_utc,%Y-%m-%dT%H:%M:%SZ' > "${OUT_DIR}/run_context.txt"

nvcc -O3 -std=c++17 -lineinfo -arch="${ARCH}" -o "${BIN}" "${TASK_DIR}/src/layernorm_compare.cu"

{
  "${BIN}" --rows=4096 --cols=1024 --iters=300 --warmup=50
  "${BIN}" --rows=65536 --cols=128 --iters=300 --warmup=50
  "${BIN}" --rows=4096 --cols=1024 --iters=300 --warmup=50 --offset=10000 --scale=1
} | tee "${OUT_DIR}/benchmark_stdout.txt"

for kernel in block2 warp joint; do
  base="${OUT_DIR}/ncu/layernorm_${kernel}_4096x1024"
  "${NCU_BIN}" \
    --force-overwrite \
    --target-processes all \
    --launch-skip 20 \
    --launch-count 1 \
    --set full \
    --export "${base}" \
    "${BIN}" --rows=4096 --cols=1024 --iters=40 --warmup=20 --kernel="${kernel}" \
    > "${base}.stdout.txt" 2>&1

  "${NCU_BIN}" --import "${base}.ncu-rep" --page raw --csv \
    > "${base}.raw.csv" 2> "${base}.raw.stderr.txt" || true
  "${NCU_BIN}" --import "${base}.ncu-rep" --page source --print-source sass \
    > "${base}.sass.txt" 2> "${base}.sass.stderr.txt" || true
done

python3 "${TASK_DIR}/scripts/summarize_results.py" "${OUT_DIR}" \
  | tee "${OUT_DIR}/ncu_summary.md"

ln -sfn "${OUT_DIR}" "${OUT_DIR}/../layernorm_reduction_paths_ncu_latest"
echo "Evidence written to ${OUT_DIR}"
