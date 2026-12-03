#!/usr/bin/env bash
# Allocation PPO with actor-shaped peer attention and team-query V(s).
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS="${BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${BLAS_THREADS:-1}"
export BLIS_NUM_THREADS="${BLAS_THREADS:-1}"
steps="${1:-10000000}"
out="${2:-runs/target_allocation_context_ppo}"
if [[ -e "$out/config.json" ]]; then
  echo "Existing experiment: $out. Choose a new output directory." >&2
  exit 1
fi
exec "${PYTHON_BIN:-python}" -m pointmass_rl train \
  --device "${DEVICE:-cuda}" --mode known --algorithm target_allocation \
  --config "${CONFIG:-configs/target_allocation_semicircle_random_drones.json}" --target-critic value \
  --steps "$steps" --out "$out" --seed "${SEED:-7}" \
  --gamma 1.0 --gae-lambda 0.97 --n-envs "${N_ENVS:-8}" --rollout-steps "${ROLLOUT_STEPS:-300}" \
  --env-workers "${ENV_WORKERS:-8}" --eval-workers "${EVAL_WORKERS:-8}" \
  --epochs "${EPOCHS:-5}" --critic-epochs "${CRITIC_EPOCHS:-10}" \
  --num-minibatches "${NUM_MINIBATCHES:-32}" --target-kl 5 \
  --entropy-coef "${ENTROPY_COEF:-0.001}" --actor-samples all --actor-decision-minibatches --decision-interval 1 \
  --checkpoint-interval 500000 --eval-interval "${EVAL_INTERVAL:-500000}" \
  --eval-episodes "${EVAL_EPISODES:-30}" --eval-seed 10000
