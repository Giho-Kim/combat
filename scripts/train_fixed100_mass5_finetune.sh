#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
variant="${1:-conservative}"
case "$variant" in
 conservative) actor_lr=0.00001; critic_lr=0.0001 ;;
 medium) actor_lr=0.0001; critic_lr=0.0001 ;;
 original) actor_lr=0.0005; critic_lr=0.0005 ;;
 *) echo 'Choose conservative, medium, or original' >&2; exit 1 ;;
esac
exec "${PYTHON_BIN:-python}" -u -m pointmass_rl.fixed_handoff_finetune \
 --exploration runs/fixed100_mass5_sources/exploration_mass5_2M.pt \
 --allocation runs/fixed100_mass5_sources/allocation_kl5_10M.pt \
 --config runs/fixed100_mass5_sources/config.json \
 --out "${2:-runs/fixed100_mass5_${variant}}" --episodes "${EPISODES:-20000}" \
 --device "${DEVICE:-cuda}" --seed 7 --handoff-seconds 100 \
 --workers 8 --batch-episodes 8 --learning-rate "$actor_lr" --critic-learning-rate "$critic_lr" \
 --epochs 4 --critic-epochs 4 --minibatch-size 16 --entropy-coef 0.001 --policy-clip 0.2 \
 --target-kl 5 --eval-interval 128 --eval-episodes 30 --eval-seed 10000 --checkpoint-interval 128
