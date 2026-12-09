#!/usr/bin/env bash
# Phase 3: 500-step calibration probe of the support weight, PushT near goals.
# charbonnier(0.05) and log(0.02) x lambda_support {0 (reference), .01, .05, .1};
# gamma 0.97, EMA target 0.2, pad 0.1. Two runs share the GPU at a time.
set -u
PY=${PY:-python}
export PYTHONUTF8=1
export STABLEWM_HOME=${STABLEWM_HOME:-data/swm_home}
OUT=data/runs/probe
mkdir -p "$OUT"

run() {  # reward lambda
  local tag="$1_l$2"
  "$PY" rl_based_planner/train_actor_critic.py \
    --out "$OUT/$tag" --steps 500 --log-every 50 --val-every 250 --val-batches 10 \
    --reward "$1" --charb-delta 0.05 --log-eps 0.02 --lambda-support "$2" \
    --gamma 0.97 --target-alpha 0.2 --pad-prob 0.1 \
    > "$OUT/$tag.log" 2>&1
}

for lam in ${LAMBDAS:-0 0.01 0.05 0.1}; do
  run charbonnier "$lam" &
  run log "$lam" &
  wait
done
