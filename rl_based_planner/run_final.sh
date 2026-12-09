#!/usr/bin/env bash
# Final confound-closing pass. Usage: bash rl_based_planner/run_final.sh <stage>
#   tier0         zero-training evals: (1) PushT offset 125, (2) 4B SHAC at rh=5,
#                 (3) full-budget promptness / hold / inference latency
#   run1          piecewise LePlanner, PushT, goals <= 20 blocks, H=5 (+ evals)
#   run2_sanity   500 iters of stabilized PPO (min-std 0.1, target-kl 0.02)
#   run2          full 51-min stabilized PPO, PushT q<=20 (+ evals)
#   run3          PushT far SHAC with lambda_support 0 (+ evals)
#   run4          far-goal LePlanner, TwoRoom, goals <= 15 blocks, H=5 (+ evals)
#   run5          evals only: blank PushT cells in Table 2 (10 evals)
# Every eval: 50 episodes, seed 42, budget 2x offset; rh=1 unless stated.
# Logs are only ever appended to (>>).
set -u
PY=${PY:-python}
export PYTHONUTF8=1
export STABLEWM_HOME=${STABLEWM_HOME:-data/swm_home}
source <(sed -n '/^RWD=/,/^}$/p' rl_based_planner/run_phase4.sh)  # RWD SHAC TWOROOM envflags

LEP=data/runs/ah_hold0.5/controller.pt
LEP_TR=data/runs/controller_tworoom/controller.pt
TRFLAGS="--wm-name quentinll/lewm-tworooms --env-name swm/TwoRoom-v1 \
  --dataset data/swm_home/datasets/tworoom.h5 --state-col pos_agent --episode-col ep_idx"
EV="--num-eval 50 --seed 42"

ev() {  # log-name q rh out extra-args...   (budget = 2q)
  local name=$1 q=$2 rh=$3 out=$4; shift 4
  echo "=== $(date '+%F %T') $name q$q rh$rh $*" >> "data/runs/eval_$name.log"
  "$PY" scripts/eval_controller.py $EV --goal-offset "$q" --eval-budget $((2 * q)) \
    --receding-horizon "$rh" --out "$out" "$@" >> "data/runs/eval_$name.log" 2>&1 \
    || echo "EVAL FAILED $name q$q"
}
actor_evals() {  # run-dir offsets...  final + best (if a different step)
  local name=$1; shift
  local dir=data/runs/$name files=actor_critic.pt
  if [ -f "$dir/actor_critic_best.pt" ] && "$PY" -c "
import torch, sys
s = lambda f: torch.load(f, map_location='cpu', weights_only=False)['step']
sys.exit(s('$dir/actor_critic_best.pt') == s('$dir/actor_critic.pt'))"; then
    files="$files actor_critic_best.pt"
  fi
  for f in $files; do
    for q in "$@"; do
      ev "${name}_${f%.pt}_q$q" "$q" 1 data/runs/eval_rl --planner actor --controller "$dir/$f"
    done
  done
}

stage=$1; shift
case $stage in
  tier0)
    # (1) true extrapolation: offset 125 (> every training offset; 4B saw <= 100 steps)
    ev leplanner_q125 125 1 data/runs/eval_rl --planner controller --controller $LEP
    ev ac_charb_pusht_H20_actor_critic_q125 125 1 data/runs/eval_rl \
      --planner actor --controller data/runs/ac_charb_pusht_H20/actor_critic.pt
    ev ac_charb_pusht_H20_nocritic_actor_critic_q125 125 1 data/runs/eval_rl \
      --planner actor --controller data/runs/ac_charb_pusht_H20_nocritic/actor_critic.pt
    # (2) closed-loop flatness: execute the whole 5-block plan before replanning
    ev ac_charb_pusht_H20_actor_critic_q25_rh5 25 5 data/runs/eval_rl \
      --planner actor --controller data/runs/ac_charb_pusht_H20/actor_critic.pt --horizon 5
    ev leplanner_q25_rh5 25 5 data/runs/eval_rl --planner controller --controller $LEP
    # (3) full-budget runs (no stop at first success): arrival time, hold, latency.
    # Actors run --actor-direct (0 world-model calls); 4B SHAC also through the
    # imagine path once, to show identical actions and its 5-call latency.
    T0=data/runs/tier0
    ev t0_leplanner_pusht_q25 25 1 $T0 --full-budget --planner controller --controller $LEP
    ev t0_shac_pusht_q25 25 1 $T0 --full-budget --planner actor --actor-direct --horizon 1 \
      --controller data/runs/ac_charb_pusht_H20/actor_critic.pt
    ev t0_ppo_pusht_q25 25 1 $T0 --full-budget --planner actor --actor-direct --horizon 1 \
      --controller data/runs/ppo_charb_pusht_H20/actor_critic.pt
    ev t0_shac_imagine_pusht_q25 25 1 $T0 --full-budget --planner actor --horizon 5 \
      --controller data/runs/ac_charb_pusht_H20/actor_critic.pt
    for q in 25 75; do
      ev t0_leplanner_tworoom_q$q $q 1 $T0 --full-budget $TRFLAGS --planner controller \
        --controller $LEP_TR
      ev t0_shac_tworoom_q$q $q 1 $T0 --full-budget $TRFLAGS --planner actor --actor-direct \
        --horizon 1 --controller data/runs/ac_charb_tworoom_H15/actor_critic.pt
      ev t0_ppo_tworoom_q$q $q 1 $T0 --full-budget $TRFLAGS --planner actor --actor-direct \
        --horizon 1 --controller data/runs/ppo_charb_tworoom_H15/actor_critic.pt
    done ;;
  run1)
    # ah_hold0.5's exact recipe (batch 128, lr 3e-4, K=3, lambda_s 0.01, hold 0.5,
    # 20k steps) with goals 1..20 blocks from step 0 instead of its 2->3->5
    # curriculum; q >= H is scored as plain d_H (lejepa_control/losses.py)
    out=data/runs/leplanner_piecewise_q20
    echo "=== START $(date '+%F %T')" >> $out.log
    "$PY" scripts/train_controller.py --latents data/latents \
      --density data/runs/density/density.pt --out $out --steps 20000 --batch-size 128 \
      --lr 3e-4 --horizon 5 --refinements 3 --lambda-support 0.01 --arrival-hold \
      --hold-weight 0.5 --log-every 500 --val-every 2500 --curriculum 0:20 >> $out.log 2>&1
    echo "=== END $(date '+%F %T') exit $?" >> $out.log
    for q in 25 50 100 125; do
      ev leplanner_piecewise_q20_q$q $q 1 data/runs/eval_rl --planner controller \
        --controller $out/controller.pt
    done ;;
  run4)
    # TwoRoom far-goal LePlanner: controller_tworoom's exact recipe (batch 32, lr 1e-4,
    # K=3, lambda_s 0.01, terminal-only loss -- it was NOT trained with arrival+hold,
    # 20k steps) with goals 1..15 blocks from step 0 instead of its 2->3->5
    # curriculum = SHAC 4B TwoRoom's goal distribution.
    out=data/runs/leplanner_tworoom_q15
    echo "=== START $(date '+%F %T')" >> $out.log
    "$PY" scripts/train_controller.py --latents data/latents_tworoom \
      --density data/runs/density_tworoom/density.pt --wm-name quentinll/lewm-tworooms \
      --out $out --steps 20000 --batch-size 32 --lr 1e-4 --horizon 5 --refinements 3 \
      --lambda-support 0.01 --log-every 500 --val-every 2500 --curriculum 0:15 >> $out.log 2>&1
    echo "=== END $(date '+%F %T') exit $?" >> $out.log
    for q in 25 50 75; do
      ev leplanner_tworoom_q15_q$q $q 1 data/runs/eval_rl_tworoom $TRFLAGS \
        --planner controller --controller $out/controller.pt
    done ;;
  run2_sanity)
    "$PY" rl_based_planner/train_ppo.py $RWD --max-goal-offset 20 --lambda-support 1.0 \
      --lr 1e-4 --epochs 2 --ent-coef 1e-3 --min-std 0.1 --target-kl 0.02 \
      --iters 1000000 --time-budget-min 51.0 --stop-at 500 --log-every 25 \
      --val-every 250 --val-batches 10 --out data/runs/gate_ppo_fixed \
      >> data/runs/gate_ppo_fixed.log 2>&1 ;;
  run2)
    "$PY" rl_based_planner/train_ppo.py $RWD --max-goal-offset 20 --lambda-support 1.0 \
      --lr 1e-4 --epochs 2 --ent-coef 1e-3 --min-std 0.1 --target-kl 0.02 \
      --iters 1000000 --time-budget-min 51.0 --out data/runs/ppo_pusht_q20_fixed \
      >> data/runs/ppo_pusht_q20_fixed.log 2>&1
    actor_evals ppo_pusht_q20_fixed 25 50 100 ;;
  run3)
    "$PY" rl_based_planner/train_actor_critic.py $SHAC $(envflags pusht) --steps 20000 \
      --resume --lambda-support 0.0 --out data/runs/ac_charb_pusht_q20_nosup \
      >> data/runs/ac_charb_pusht_q20_nosup.log 2>&1
    actor_evals ac_charb_pusht_q20_nosup 25 50 100 ;;
  run5)
    # Fill Table 2's blank PushT cells: evals only, existing final checkpoints.
    afe() {  # run-dir offsets...  (final checkpoint only)
      local name=$1; shift
      for q in "$@"; do
        ev "${name}_actor_critic_q$q" "$q" 1 data/runs/eval_rl --planner actor \
          --controller "data/runs/$name/actor_critic.pt"
      done
    }
    afe ac_plain_H5 50 100 125
    afe ac_charb_H5 125
    afe ac_charb_H5_nosupport 50 100 125
    afe ac_charb_pusht_q20_nosup 125
    afe ppo_charb_pusht_H20 125
    afe ppo_pusht_q20_fixed 125 ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
