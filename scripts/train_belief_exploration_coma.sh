#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS="${BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${BLAS_THREADS:-1}"
export BLIS_NUM_THREADS="${BLAS_THREADS:-1}"
# Usage: bash scripts/train_belief_exploration_coma.sh [agent_transitions] [new_output_directory]
# Peer-attention actor; selected-pair marking before global critic self-attention.
# Collect 8 environments x 1500 physics steps per update.
# Simulation workers stay at 8; actor loss still uses decision samples only.
# Reselect every approach step, retaining unchanged choices as actor samples.
# Lock the chosen region from the first sweep waypoint until sweep completion.
exec "${PYTHON_BIN:-python}" -u -m pointmass_rl train \
  --mode belief --algorithm target_coma --device "${DEVICE:-cuda}" \
  --config "${CONFIG:-configs/belief_exploration.json}" \
  --target-critic action_embedding \
  --steps "${1:-10000000}" --out "${2:-runs/belief_exploration_action_embedding_coma}" \
  --seed "${SEED:-7}" --n-envs "${N_ENVS:-8}" \
  --env-workers "${ENV_WORKERS:-8}" \
  --rollout-steps "${ROLLOUT_STEPS:-1500}" \
  --exploration-transit-reselect-seconds "${TRANSIT_RESELECT_SECONDS:-1}" \
  --epochs "${EPOCHS:-5}" --critic-epochs "${CRITIC_EPOCHS:-10}" \
  --num-minibatches "${NUM_MINIBATCHES:-32}" \
  --learning-rate "${LEARNING_RATE:-0.0005}" \
  --entropy-coef "${ENTROPY_COEF:-0.001}" --policy-clip "${POLICY_CLIP:-0.2}" \
  --coma-advantage q --target-kl 5 \
  --exploration-checkpoint-interval "${CHECKPOINT_INTERVAL:-500000}" \
  --eval-interval "${EVAL_INTERVAL:-100000}" \
  --eval-workers "${EVAL_WORKERS:-8}" \
  --eval-episodes "${EVAL_EPISODES:-30}" --eval-seed "${EVAL_SEED:-10000}"
