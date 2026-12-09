"""Paired comparisons that respect goal offset / budget / env.

``scripts/paired_stats.py`` keys rows by planner + checkpoint only, so rows at
different ``--goal-offset`` (all seed 42) would be pooled as if they were extra
seeds. This reuses its McNemar + bootstrap but only pairs rows that share
env, goal offset, eval budget and seed, i.e. literally the same episodes.

    py rl_based_planner/paired.py data/runs/eval_rl/results.jsonl [more.jsonl ...]
    py rl_based_planner/paired.py data/runs/eval_rl/results.jsonl --ref ah_hold0.5
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from paired_stats import bootstrap_ci, label, mcnemar_exact  # noqa: E402


def row_label(row):
    tag = label(row)
    ckpt = row.get('checkpoint') or ''
    if tag.startswith('controller') and '[' not in tag and ckpt:
        tag += f'[{Path(ckpt).parent.name}]'
    # best / periodic snapshots of an RL run share its run-dir tag
    stem = Path(ckpt).stem
    if ckpt and stem.startswith('actor_critic_'):
        tag += ':' + stem[len('actor_critic_'):]
    # execution mode is part of the identity: an rh=5 row must not replace
    # the rh=1 row of the same checkpoint
    if row.get('receding_horizon', 1) != 1:
        tag += f'@rh{row["receding_horizon"]}'
    if row.get('actor_direct'):
        tag += '+direct'
    if row.get('full_budget'):
        tag += '+fb'
    return tag


def main():
    p = argparse.ArgumentParser()
    p.add_argument('results', nargs='+')
    # only compare against rows whose label contains this (default: all pairs)
    p.add_argument('--ref', default=None)
    args = p.parse_args()

    groups = {}
    for path in args.results:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get('episode_successes'):
                continue
            key = (r['env'], r['goal_offset'], r['eval_budget'], r.get('seed', 0))
            # a later row with the same label replaces an earlier one (rerun)
            groups.setdefault(key, {})[row_label(r)] = np.array(
                r['episode_successes'], dtype=bool)

    for (env, q, budget, seed), rows in sorted(groups.items()):
        print(f'\n== {env}  goal_offset {q}  budget {budget}  seed {seed}')
        for k, v in rows.items():
            print(f'  {k:<44} {v.mean() * 100:5.1f}%  (n={len(v)})')
        keys = list(rows)
        pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]
        if args.ref:
            pairs = [(a, b) if args.ref in a else (b, a)
                     for a, b in pairs if (args.ref in a) != (args.ref in b)]
        for a, b in pairs:
            sa, sb = rows[a], rows[b]
            if len(sa) != len(sb):
                print(f'  skip {a} vs {b}: different episode counts')
                continue
            lo, hi = bootstrap_ci(sa, sb)
            pval, na, nb = mcnemar_exact(sa, sb)
            print(f'  {a} - {b}: {(sa.mean() - sb.mean()) * 100:+6.1f} pts  '
                  f'95% CI [{lo:+.0f}, {hi:+.0f}]  McNemar p={pval:.4f}  '
                  f'(only-A {na}, only-B {nb}){" *" if pval < 0.05 else ""}')


if __name__ == '__main__':
    main()
