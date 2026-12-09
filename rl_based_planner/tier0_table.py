"""Promptness / hold / latency table from ``--full-budget`` eval rows.

    py rl_based_planner/tier0_table.py data/runs/tier0/results.jsonl
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import row_label  # noqa: E402


def main():
    rows = {}
    for path in sys.argv[1:]:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get('full_budget'):
                    rows[(r['env'], r['goal_offset'], row_label(r))] = r
    print('| env | offset / budget | planner | success | median steps to first arrival '
          '| hold rate (of reached) | in tolerance at end | WM predictor calls / decision '
          '| solver ms / decision (median, 50-env batch) | solver s / episode |')
    print('|' + '---|' * 10)
    for (env, q, label), r in sorted(rows.items()):
        n = r['num_eval']
        reached = sum(r['episode_successes'])
        held = sum(h for h, s in zip(r['held_to_end'], r['episode_successes']) if s)
        print(f"| {env.split('/')[-1]} | {q} / {r['eval_budget']} | {label} "
              f"| {r['success_rate']:.0f}% | {r['median_first_arrival']} "
              f"| {held}/{reached} = {100 * (r['hold_rate'] or 0):.0f}% "
              f"| {r['final_success_rate']:.0f}% | {r['predictor_calls_per_solve']:.1f} "
              f"| {r['solver_ms_median']:.1f} | {r['solver_seconds_per_episode']:.4f} |")
        assert n == len(r['episode_successes'])


if __name__ == '__main__':
    main()
