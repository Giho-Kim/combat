#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
exec "${PYTHON_BIN:-python}" -u -m pointmass_rl.fixed_search_allocation_finetune \
 --device cuda --episodes "${1:-20000}" --out "${2:-runs/frozen_search_mass5_allocation_finetune}" \
 --horizon 1900 --handoff 100 --workers 8 --batch-episodes 8 --warmup 128 \
 --learning-rate 0.0001 --epochs 5 --critic-epochs 10 --minibatch-size 256 \
 --target-kl 5 --eval-episodes 30 --eval-interval 128 --seed 7
