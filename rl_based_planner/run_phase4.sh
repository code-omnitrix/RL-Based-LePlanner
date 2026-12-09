#!/usr/bin/env bash
# Phase 4B-4D (and their gates). Usage: bash rl_based_planner/run_phase4.sh <stage> [args]
#   gate_b                 four 500-iter PPO stability probes, PushT (parallel)
#   gate_a                 TwoRoom far SHAC, first 4k of the 20k schedule (FAILED at 2k:
#                          no learning; moved to data/runs/gate_a/critic). Follow-ups:
#                          data/runs/gate_a/{nocritic,warm_*}, run_warmup.sh
#   shac NAME ENV ARGS...  20k SHAC run (auto --resume, <=3 attempts); ENV pusht|tworoom
#   ppo NAME ENV SHAC_RUN ARGS...
#                          PPO with --time-budget-min = wall-clock of data/runs/SHAC_RUN
#   eval NAME ENV OFFSETS...
#                          real-sim eval of final + best ckpt (best skipped if same step),
#                          50 eps, seed 42, rh=1, budget 2x offset
#   4b_pusht | 4b_tworoom | 4c_pusht | 4c_tworoom | 4d_nosupport | 4d_nocritic_pusht |
#   4d_nocritic_tworoom    one queue item = train + evals
# Locked: charbonnier(0.05), gamma 0.97, pad 0.25, capped critic;
# SHAC adds chain 1, target-alpha 0.2. lambda 1.0 PushT / 0.3 TwoRoom.
# Logs are only ever appended to (>>).
set -u
PY=${PY:-python}
export PYTHONUTF8=1
export STABLEWM_HOME=${STABLEWM_HOME:-data/swm_home}

RWD="--reward charbonnier --charb-delta 0.05 --gamma 0.97 --pad-prob 0.25"
SHAC="$RWD --chain 1 --target-alpha 0.2"
TWOROOM="--latents data/latents_tworoom --wm-name quentinll/lewm-tworooms \
  --density data/runs/density_tworoom/density.pt"


envflags() {  # pusht|tworoom -> training flags
  case $1 in
    pusht)   echo "--max-goal-offset 20 --lambda-support 1.0" ;;
    tworoom) echo "$TWOROOM --max-goal-offset 15 --lambda-support 0.3 --lr 1e-4" ;;
  esac
}
evalflags() {
  case $1 in
    pusht)   echo "--out data/runs/eval_rl" ;;
    tworoom) echo "--wm-name quentinll/lewm-tworooms --env-name swm/TwoRoom-v1 \
      --dataset data/swm_home/datasets/tworoom.h5 --state-col pos_agent \
      --episode-col ep_idx --out data/runs/eval_rl_tworoom" ;;
  esac
}
ckpt_field() {  # file field
  "$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)[sys.argv[2]])" "$1" "$2"
}

# SHAC with crash recovery (CUBLAS_STATUS_INTERNAL_ERROR seen mid-run in 4A)
shac() {  # name env extra-args...
  local name=$1 env=$2; shift 2
  local log=data/runs/$name.log
  for attempt in 1 2 3; do
    "$PY" rl_based_planner/train_actor_critic.py $SHAC $(envflags $env) --steps 20000 \
      --resume --out "data/runs/$name" "$@" >> "$log" 2>&1
    grep -q "^done in" "$log" && return 0
    echo "=== attempt $attempt crashed ($(date)); resuming ===" >> "$log"
    sleep 30
  done
  return 1
}

# PPO has no resume: a crash restarts from scratch (the partial dir is kept)
ppo() {  # name env shac-run extra-args...
  local name=$1 env=$2 ref=$3; shift 3
  local log=data/runs/$name.log
  local secs; secs=$(ckpt_field "data/runs/$ref/actor_critic.pt" wall_clock_s) || return 1
  local mins; mins=$("$PY" -c "print(round($secs / 60, 2))")
  for attempt in 1 2; do
    echo "=== time budget $mins min = wall-clock of $ref ===" >> "$log"
    "$PY" rl_based_planner/train_ppo.py $RWD $(envflags $env) --lr 1e-4 --epochs 2 \
      --ent-coef 1e-3 --iters 1000000 --time-budget-min "$mins" \
      --out "data/runs/$name" "$@" >> "$log" 2>&1
    grep -q "^done (time budget" "$log" && return 0
    echo "=== attempt $attempt crashed ($(date)); restarting from scratch ===" >> "$log"
    mv "data/runs/$name" "data/runs/${name}_crash$attempt"
    sleep 30
  done
  return 1
}

evaluate() {  # name env offsets...
  local name=$1 env=$2; shift 2
  local dir=data/runs/$name files=actor_critic.pt
  if [ -f "$dir/actor_critic_best.pt" ] && \
     [ "$(ckpt_field $dir/actor_critic_best.pt step)" != "$(ckpt_field $dir/actor_critic.pt step)" ]; then
    files="$files actor_critic_best.pt"
  fi
  for f in $files; do
    for q in "$@"; do
      "$PY" scripts/eval_controller.py --planner actor --controller "$dir/$f" \
        --receding-horizon 1 --num-eval 50 --seed 42 \
        --goal-offset "$q" --eval-budget $((2 * q)) $(evalflags $env) \
        >> "data/runs/eval_${name}_${f%.pt}_q$q.log" 2>&1 || echo "EVAL FAILED $dir/$f q$q"
    done
  done
}

stage=$1; shift
case $stage in
  gate_b)
    mkdir -p data/runs/gate_b
    ppo() {  # tag extra-args...
      local tag=$1; shift
      "$PY" rl_based_planner/train_ppo.py $RWD --max-goal-offset 5 --lambda-support 1.0 \
        --iters 15500 --stop-at 500 --log-every 25 --val-every 250 --val-batches 10 \
        --out "data/runs/gate_b/$tag" "$@" >> "data/runs/gate_b/$tag.log" 2>&1
    }
    ppo lr3e-4_ent0_ep4   --lr 3e-4 --ent-coef 0    --epochs 4 &
    ppo lr1e-4_ent1e-3_ep4 --lr 1e-4 --ent-coef 1e-3 --epochs 4 &
    ppo lr1e-4_ent1e-3_ep2 --lr 1e-4 --ent-coef 1e-3 --epochs 2 &
    ppo lr1e-4_ent3e-3_ep4 --lr 1e-4 --ent-coef 3e-3 --epochs 4 &
    wait ;;
  gate_a)
    "$PY" rl_based_planner/train_actor_critic.py $TWOROOM $SHAC --resume \
      --max-goal-offset 15 --lambda-support 0.3 --lr 1e-4 --steps 20000 --stop-at 4000 \
      --out data/runs/ac_charb_tworoom_H15 "$@" >> data/runs/ac_charb_tworoom_H15.log 2>&1 ;;
  shac) shac "$@" ;;
  ppo)  ppo "$@" ;;
  eval) evaluate "$@" ;;
  4b_pusht)    shac ac_charb_pusht_H20 pusht && evaluate ac_charb_pusht_H20 pusht 25 50 100 ;;
  # Gate A: the critic's V(s_H) gradient swamps the TwoRoom distance signal
  # from step 0; 500 steps of reward-only actor updates while the critic fits
  4b_tworoom)  shac ac_charb_tworoom_H15 tworoom --critic-warmup 500 && evaluate ac_charb_tworoom_H15 tworoom 25 50 75 ;;
  4c_pusht)    ppo ppo_charb_pusht_H20 pusht ac_charb_pusht_H20 && \
                 evaluate ppo_charb_pusht_H20 pusht 25 50 100 ;;
  4c_tworoom)  ppo ppo_charb_tworoom_H15 tworoom ac_charb_tworoom_H15 && \
                 evaluate ppo_charb_tworoom_H15 tworoom 25 50 75 ;;
  4d_nosupport)
    # Phase 4A charbonnier run with lambda 0 (density still loaded: violations measured)
    shac ac_charb_H5_nosupport pusht --max-goal-offset 5 --lambda-support 0 && \
      evaluate ac_charb_H5_nosupport pusht 25 ;;
  4d_nocritic_pusht)
    shac ac_charb_pusht_H20_nocritic pusht --no-critic && \
      evaluate ac_charb_pusht_H20_nocritic pusht 25 50 100 ;;
  4d_nocritic_tworoom)
    shac ac_charb_tworoom_H15_nocritic tworoom --no-critic && \
      evaluate ac_charb_tworoom_H15_nocritic tworoom 25 50 75 ;;
  *)
    echo "unknown stage $stage" >&2; exit 2 ;;
esac
