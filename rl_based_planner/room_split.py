"""TwoRoom success split by same-room vs cross-room goal.

The TwoRoom layout is fixed across the whole dataset (checked: wall axis 1 at
x = 112, one door centred at y = 49), so a position's room is ``x < 112``.
Start = ``pos_agent`` at the picked (episode, start step); goal = ``pos_agent``
``goal_offset`` steps later in the same episode, which is the state
``world.evaluate`` sets as the goal.

    py rl_based_planner/room_split.py --results data/runs/eval_rl_tworoom/results.jsonl
"""

import argparse
import json
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

WALL_X = 112.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='data/runs/eval_rl_tworoom/results.jsonl')
    p.add_argument('--dataset', default='data/swm_home/datasets/tworoom.h5')
    args = p.parse_args()

    with h5py.File(args.dataset, 'r') as f:
        ep_offset = f['ep_offset'][:]
        ep_len = f['ep_len'][:]
        obs = f['observation'][::997]
        assert np.all(obs[:, 4] == WALL_X), 'wall is not fixed at x=112'
        pos = f['pos_agent']
        rows = [json.loads(line) for line in open(args.results)]
        for row in rows:
            if 'episodes_idx' not in row:
                print(f'{row["planner"]}: no episodes_idx (pre-split harness), skipped')
                continue
            eps = np.array(row['episodes_idx'])
            starts = np.array(row['start_steps'])
            q = row['goal_offset']
            assert np.all(starts + q < ep_len[eps])
            s_idx = ep_offset[eps] + starts
            g_idx = s_idx + q
            sx = np.array([pos[i, 0] for i in s_idx])
            gx = np.array([pos[i, 0] for i in g_idx])
            cross = (sx < WALL_X) != (gx < WALL_X)
            ok = np.array(row['episode_successes'])
            same_rate = ok[~cross].mean() * 100 if (~cross).any() else float('nan')
            cross_rate = ok[cross].mean() * 100 if cross.any() else float('nan')
            ck = Path(row.get('checkpoint') or '')
            name = row['planner'] + (':' + ck.stem[len('actor_critic_'):] if ck.stem.startswith('actor_critic_') else '')
            print(f'{name:48s} offset {q:3d} budget {row["eval_budget"]:3d}  '
                  f'all {ok.mean() * 100:5.1f}%  '
                  f'same-room {ok[~cross].sum():2d}/{(~cross).sum():2d} ({same_rate:5.1f}%)  '
                  f'cross-room {ok[cross].sum():2d}/{cross.sum():2d} ({cross_rate:5.1f}%)')


if __name__ == '__main__':
    main()
