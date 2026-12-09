#!/usr/bin/env bash
# Phase 4B-4D, strictly sequential (one GPU job at a time: wall-clocks stay clean).
# Stage markers go to data/runs/phase4_queue.log.
cd "$(dirname "$0")/.."
Q=data/runs/phase4_queue.log
for st in ${STAGES:-4b_pusht 4b_tworoom 4c_pusht 4c_tworoom 4d_nosupport 4d_nocritic_pusht 4d_nocritic_tworoom}; do
  echo "START $st $(date '+%F %T')" >> $Q
  bash rl_based_planner/run_phase4.sh $st >> $Q 2>&1
  echo "END $st rc=$? $(date '+%F %T')" >> $Q
done
echo "QUEUE DONE $(date '+%F %T')" >> $Q
