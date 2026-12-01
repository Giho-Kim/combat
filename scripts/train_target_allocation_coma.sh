#!/usr/bin/env bash
# Actor-shaped Q: mark selected pairs with one learned vector, then team pooling.
# Actor minibatches keep all decisions; critic retains all rollout states.
# Same setup as the 10M reference curve, plus an approximate-KL actor stop.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS="${BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${BLAS_THREADS:-1}"
export BLIS_NUM_THREADS="${BLAS_THREADS:-1}"
steps="${1:-10000000}"
out="${2:-runs/target_allocation_action_embedding_coma_parallel8}"
if [[ -e "$out/config.json" ]]; then
  echo "Existing experiment: $out. Choose a new output directory." >&2
  exit 1
fi
exec "${PYTHON_BIN:-python}" -u -m pointmass_rl train \
  --device "${DEVICE:-cuda}" --mode known --algorithm target_coma \
  --config "${CONFIG:-configs/target_allocation_semicircle_random_drones.json}" --target-critic action_embedding \
  --steps "$steps" --out "$out" --seed "${SEED:-7}" \
  --gamma 1.0 --gae-lambda 0.97 --n-envs "${N_ENVS:-32}" --rollout-steps "${ROLLOUT_STEPS:-200}" \
  --env-workers "${ENV_WORKERS:-8}" --eval-workers "${EVAL_WORKERS:-8}" \
  --epochs "${EPOCHS:-5}" --critic-epochs "${CRITIC_EPOCHS:-10}" \
  --learning-rate "${LEARNING_RATE:-0.0005}" --actor-learning-rate "${ACTOR_LEARNING_RATE:-0.0005}" \
  --target-kl "${TARGET_KL:-0.03}" \
  --minibatch-size "${MINIBATCH_SIZE:-256}" --critic-minibatch-size "${CRITIC_MINIBATCH_SIZE:-256}" \
  --coma-advantage q --entropy-coef "${ENTROPY_COEF:-0.001}" \
  --actor-samples "${ACTOR_SAMPLES:-all}" --actor-decision-minibatches --decision-interval 1 \
  --checkpoint-interval 500000 --eval-interval "${EVAL_INTERVAL:-500000}" \
  --eval-episodes "${EVAL_EPISODES:-30}" --eval-seed 10000
