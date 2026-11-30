#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS="${BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${BLAS_THREADS:-1}"
export BLIS_NUM_THREADS="${BLAS_THREADS:-1}"
# Usage: bash scripts/train_belief_exploration_coma.sh [agent_transitions] [new_output_directory]
# Absolute-position exploration actor with joint-action Q and COMA advantages.
exec "${PYTHON_BIN:-python}" -u -m pointmass_rl train \
  --mode belief --algorithm target_allocation --device "${DEVICE:-cuda}" \
  --config "${CONFIG:-configs/belief_exploration.json}" \
  --steps "${1:-10000000}" --out "${2:-runs/belief_exploration_coma_entropy0001}" \
  --seed "${SEED:-7}" --n-envs "${N_ENVS:-8}" \
  --rollout-steps "${ROLLOUT_STEPS:-64}" \
  --epochs "${EPOCHS:-4}" --critic-epochs "${CRITIC_EPOCHS:-4}" \
  --minibatch-size "${MINIBATCH_SIZE:-32}" \
  --learning-rate "${LEARNING_RATE:-0.0005}" \
  --entropy-coef "${ENTROPY_COEF:-0.001}" --policy-clip "${POLICY_CLIP:-0.2}" \
  --coma-advantage q \
  --exploration-checkpoint-interval "${CHECKPOINT_INTERVAL:-500000}" \
  --eval-interval "${EVAL_INTERVAL:-500000}" --eval-revisit-guard \
  --eval-episodes "${EVAL_EPISODES:-10}" --eval-seed "${EVAL_SEED:-10000}"
