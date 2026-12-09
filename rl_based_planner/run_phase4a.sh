#!/usr/bin/env bash
# Phase 4A. Usage: bash rl_based_planner/run_phase4a.sh <stage>
#   probe_tworoom [lambdas...]   500-step TwoRoom support probe (parallel)
#   shac_charb | shac_log        20k PushT near-goal SHAC runs (auto-resume)
#   eval <run> <offset> <budget> [ckpt-file]
#                                real-sim eval of data/runs/<run>/<ckpt-file> (PushT)
#   ppo_probe                    500-iter PPO readiness check (PushT)
set -u
PY=${PY:-python}
export PYTHONUTF8=1
export STABLEWM_HOME=${STABLEWM_HOME:-data/swm_home}

# shared by every Phase 4A training run
COMMON="--gamma 0.97 --target-alpha 0.2 --pad-prob 0.25"
TWOROOM="--latents data/latents_tworoom --wm-name quentinll/lewm-tworooms \
  --density data/runs/density_tworoom/density.pt"

# SHAC with crash recovery: the laptop GPU has thrown a transient
# CUBLAS_STATUS_INTERNAL_ERROR mid-run, so always --resume from the last
# full-state checkpoint (<= val-every steps lost), at most 3 attempts.
# The log is only ever appended to.
shac() {  # run-name extra-args...
  local name=$1; shift
  local log=data/runs/$name.log
  for attempt in 1 2 3; do
    "$PY" rl_based_planner/train_actor_critic.py $COMMON --chain 1 --resume \
      --out "data/runs/$name" "$@" >> "$log" 2>&1
    grep -q "^done in" "$log" && return 0
    echo "=== attempt $attempt crashed ($(date)); resuming ===" >> "$log"
    sleep 30
  done
  return 1
}

stage=$1; shift
case $stage in
  probe_tworoom)
    mkdir -p data/runs/probe_tworoom
    for lam in "${@:-0.3 1.0}"; do
      for l in $lam; do
        "$PY" rl_based_planner/train_actor_critic.py $TWOROOM $COMMON \
          --out data/runs/probe_tworoom/charbonnier_l$l --steps 500 \
          --log-every 50 --val-every 250 --val-batches 10 \
          --reward charbonnier --charb-delta 0.05 --lambda-support "$l" \
          >> data/runs/probe_tworoom/charbonnier_l$l.log 2>&1 &
      done
    done
    wait ;;
  shac_charb)
    shac ac_charb_H5 --max-goal-offset 5 --lambda-support 1.0 --steps 20000 \
      --reward charbonnier --charb-delta 0.05 ;;
  shac_log)
    shac ac_log_H5 --max-goal-offset 5 --lambda-support 1.0 --steps 20000 \
      --reward log --log-eps 0.02 ;;
  eval)
    "$PY" scripts/eval_controller.py --planner actor \
      --controller "data/runs/$1/${4:-actor_critic.pt}" \
      --receding-horizon 1 --num-eval 50 --seed 42 \
      --goal-offset "$2" --eval-budget "$3" --out data/runs/eval_rl ;;
  ppo_probe)
    # PPO has no target critic: COMMON minus --target-alpha
    "$PY" rl_based_planner/train_ppo.py --gamma 0.97 --pad-prob 0.25 --max-goal-offset 5 \
      --lambda-support 1.0 --reward charbonnier --charb-delta 0.05 \
      --iters 500 --log-every 25 --val-every 250 --val-batches 10 \
      --out data/runs/probe/ppo_charb_l1.0 >> data/runs/probe/ppo_charb_l1.0.log 2>&1 ;;
  *)
    echo "unknown stage $stage" >&2; exit 2 ;;
esac
