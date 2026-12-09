#!/usr/bin/env bash
# Phase 1: LePlanner (IterativeController) real-sim baselines at near and far
# goal offsets, PushT + TwoRoom. 50 eps, seed 42, rh=1; budget = 2x offset.
# Run from the repo root.
set -u
PY=${PY:-python}
export PYTHONUTF8=1
export STABLEWM_HOME=${STABLEWM_HOME:-data/swm_home}

pusht() {  # offset budget
  "$PY" scripts/eval_controller.py \
    --controller data/runs/ah_hold0.5/controller.pt \
    --receding-horizon 1 --num-eval 50 --seed 42 \
    --goal-offset "$1" --eval-budget "$2" \
    --out data/runs/eval_rl
}
tworoom() {  # offset budget
  "$PY" scripts/eval_controller.py \
    --controller data/runs/controller_tworoom/controller.pt \
    --wm-name quentinll/lewm-tworooms --env-name swm/TwoRoom-v1 \
    --dataset data/swm_home/datasets/tworoom.h5 \
    --state-col pos_agent --episode-col ep_idx \
    --receding-horizon 1 --num-eval 50 --seed 42 \
    --goal-offset "$1" --eval-budget "$2" \
    --out data/runs/eval_rl_tworoom
}

for ob in "25 50" "50 100" "75 150"; do tworoom $ob; done
for ob in "25 50" "50 100" "100 200"; do pusht $ob; done
