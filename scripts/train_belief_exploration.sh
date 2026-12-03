#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Each worker runs its own simulation. Avoid nested BLAS thread pools.
export OPENBLAS_NUM_THREADS="${BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${BLAS_THREADS:-1}"
export BLIS_NUM_THREADS="${BLAS_THREADS:-1}"
# Usage: bash scripts/train_belief_exploration.sh [agent_transitions] [new_output_directory]
# Actor inputs use absolute map positions and both previous intent channels.
# PPO critic uses same-candidate peer attention and one learnable team pooling query.
# Default config accumulates sensor miss likelihoods over the full search map.
# Collect one horizon per environment. Every approach step is an actor sample,
# including unchanged destinations; lock the choice throughout the region sweep.
exec "${PYTHON_BIN:-python}" -u -m pointmass_rl train \
  --mode belief --algorithm target_allocation --exploration-ppo --exploration-physics-rollout \
  --device "${DEVICE:-cuda}" \
  --config "${CONFIG:-configs/belief_exploration.json}" \
  --gamma 1.0 --gae-lambda 0.97 \
  --steps "${1:-10000000}" --out "${2:-runs/belief_exploration_context_ppo}" \
  --seed "${SEED:-7}" --n-envs "${N_ENVS:-8}" \
  --env-workers "${ENV_WORKERS:-8}" \
  --exploration-transit-reselect-seconds "${TRANSIT_RESELECT_SECONDS:-1}" \
  --rollout-steps "${ROLLOUT_STEPS:-1500}" \
  --epochs "${EPOCHS:-5}" --critic-epochs "${CRITIC_EPOCHS:-10}" \
  --num-minibatches "${NUM_MINIBATCHES:-32}" --target-kl 5 \
  --learning-rate "${LEARNING_RATE:-0.0005}" \
  --entropy-coef "${ENTROPY_COEF:-0.001}" --policy-clip "${POLICY_CLIP:-0.2}" \
  --exploration-checkpoint-interval "${CHECKPOINT_INTERVAL:-500000}" \
  --eval-interval "${EVAL_INTERVAL:-500000}" \
  --eval-workers "${EVAL_WORKERS:-8}" \
  --eval-episodes "${EVAL_EPISODES:-30}" --eval-seed "${EVAL_SEED:-10000}"
