#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
method="${1:-mc}"
exec "${PYTHON_BIN:-python}" -u -m pointmass_rl.fixed_handoff_finetune \
 --method "$method" --gae-lambda 0.97 --critic-warmup-episodes 128 \
 --exploration runs/fixed100_mass5_sources/exploration_mass5_2M.pt \
 --allocation runs/fixed100_mass5_sources/allocation_kl5_10M.pt \
 --config runs/fixed100_mass5_sources/config.json \
 --out "${2:-runs/fixed100_mass5_h1900_${method}}" --episodes "${EPISODES:-20000}" \
 --device cuda --seed 7 --total-horizon 1900 --handoff-seconds 100 --workers 8 --batch-episodes 8 \
 --learning-rate 0.0001 --critic-learning-rate 0.0001 \
 --epochs 5 --critic-epochs 10 --minibatch-size 16 --entropy-coef 0.001 --policy-clip 0.2 \
 --target-kl 5 --eval-interval 128 --eval-episodes 30 --eval-seed 10000 --checkpoint-interval 128
