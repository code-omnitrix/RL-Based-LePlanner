"""Imagined vs. real: how wrong is the frozen LeWM, and where?

Same start, same actions, two rollouts:

* real:     the PushT simulator executes the actions from the exact dataset state;
            the frame at each block boundary is encoded with the frozen encoder.
* imagined: the frozen predictor rolls the same action blocks autoregressively
            from the same context (3 cached real latents + 2 past blocks), exactly
            as SHAC imagines during training (``LatentEnv``).

Candidates per start/goal pair are those of ``reward_audit.py``: the expert, the
expert with smooth noise, stopped early, at 0.7x / 1.3x speed, and the closed-loop
naive SHAC, final SHAC and LePlanner (their real executed actions are replayed
open-loop in imagination, so this isolates model error from policy reaction).

Per candidate and block b = 1..5:
  e_b       = ||z_hat_b - z_b||^2 / D             raw prediction error
  gap_b     = d(z_hat_b, z_G) - d(z_b, z_G)         reward-relevant error
                                                   (negative = model optimistic)
  nll_b     = support score of block b on the *real* context before it
Plus: does the imagined return rank the candidates like the real return does?

    py rl_based_planner/model_error_audit.py --groups 1000 --out data/runs/model_error_audit
    py rl_based_planner/model_error_audit.py --plot-only --out data/runs/model_error_audit
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

import stable_worldmodel  # noqa: F401
from lejepa_control.rollout import goal_distance
from lejepa_control.world_model import load_lewm
from rl_based_planner.latent_env import LatentEnv, load_density
from rl_based_planner.reward_audit import (BLOCK, HOLD, NB, Q, candidates, encode,
                                           load_policies, returns, run_policy,
                                           set_state)

H = Q // BLOCK  # 5 imagined blocks = SHAC's training horizon


def collect(args):
    device = 'cuda'
    f = h5py.File(args.h5, 'r')
    off, L = f['ep_offset'][:], f['ep_len'][:]
    print('loading state/action columns ...', flush=True)
    state, action = f['state'][:], f['action'][:]
    lat = np.load(args.latents, mmap_mode='r')
    stats = json.loads((Path(args.latents).parent / 'stats.json').read_text())
    a_mean = torch.tensor(stats['action_mean'], device=device).float()
    a_std = torch.tensor(stats['action_std'], device=device).float()
    model = load_lewm(name='quentinll/lewm-pusht', device=device)
    model.interpolate_pos_encoding = True
    D = model.predictor.input_dim
    density, c95 = load_density(args.density, D, device)
    pols = load_policies(device, D)
    env = gym.make('swm/PushT-v1').unwrapped
    env.reset(seed=0)
    rng = np.random.default_rng(args.seed)
    norm = lambda a: ((torch.as_tensor(a, device=device).float() - a_mean) / a_std)

    out = {k: [] for k in ('e', 'd_img', 'd_real', 'nll', 'success', 'floor', 'groups')}
    names = None
    t0 = time.time()
    while len(out['groups']) < args.groups:
        e = int(rng.integers(len(L)))
        if L[e] < Q + 12:
            continue
        t = int(rng.integers(10, L[e] - Q - 1))
        i, g = int(off[e] + t), int(off[e] + t + Q)
        expert = action[i:i + Q].astype(np.float64)
        a_hist = action[i - 10:i].astype(np.float64)
        if np.isnan(expert).any() or np.isnan(a_hist).any():
            continue
        if env.eval_state(state[g], state[i])[0]:
            continue
        zg = torch.from_numpy(lat[g].astype(np.float32)).to(device).view(1, -1)
        z_hist = torch.from_numpy(lat[[i - 10, i - 5, i]].astype(np.float32)).to(device)
        a_hist_t = torch.from_numpy(a_hist).to(device).float()
        cands = candidates(expert, rng)
        for name, (pol, mean, std) in pols.items():
            set_state(env, state[i])
            cands.append((name, run_policy(env, model, pol, mean, std, z_hist,
                                           a_hist_t, zg, device)))
        C = len(cands)
        names = [n for n, _ in cands]

        # real rollouts (+ hold, for the success label the audits share)
        frames = np.empty((C, NB + 1, 224, 224, 3), np.uint8)
        succ = np.zeros(C, bool)
        for c, (_, acts) in enumerate(cands):
            set_state(env, state[i])
            env._set_goal_state(state[g])
            frames[c, 0] = env.render()
            seq = np.concatenate([acts, np.zeros((HOLD, 2))])
            for k, a in enumerate(seq):
                _, _, term, _, _ = env.step(a.astype(np.float32))
                succ[c] |= bool(term)
                if (k + 1) % BLOCK == 0:
                    frames[c, (k + 1) // BLOCK] = env.render()
        z_real = encode(model, frames.reshape(-1, 224, 224, 3), device).view(C, NB + 1, D)

        # imagined rollouts of the same action blocks, from the same context
        blocks = norm(np.stack([a for _, a in cands])).view(C, H, BLOCK * 2)
        past0 = norm(a_hist).view(1, 2, BLOCK * 2).expand(C, -1, -1)
        ctx0 = z_hist.unsqueeze(0).expand(C, -1, -1)
        with torch.no_grad():
            le = LatentEnv(model)
            le.reset(ctx0, past0, zg.expand(C, -1))
            for b in range(H):
                le.step(blocks[:, b])
            z_img = le.predicted()  # (C, H, D)

            e_b = (z_img - z_real[:, 1:H + 1]).pow(2).mean(-1)
            d_img = goal_distance(z_img, zg.expand(C, -1))
            d_real = goal_distance(z_real, zg.expand(C, -1))
            # support score of each block on the real context before it:
            # latents [i-10, i-5, z_0, z_1, ...]
            seq = torch.cat([z_hist[:2].unsqueeze(0).expand(C, -1, -1),
                             z_real[:, :H]], 1)  # (C, H+2, D)
            nll = torch.stack([density.nll_per_dim(seq[:, b:b + 3], blocks[:, b])
                               for b in range(H)], 1)
            floor = (z_real[0, 0] - z_hist[2]).pow(2).mean()
        for k, v in (('e', e_b), ('d_img', d_img), ('d_real', d_real), ('nll', nll)):
            out[k].append(v.cpu().numpy())
        out['success'].append(succ)
        out['floor'].append(float(floor))
        out['groups'].append((e, t))
        n = len(out['groups'])
        if n % 25 == 0:
            print(f'  {n}/{args.groups}  {n / (time.time() - t0):.2f} groups/s', flush=True)
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    np.savez(od / 'model_error.npz', names=np.array(names), c95=c95,
             **{k: np.array(v) for k, v in out.items()})
    print(f'saved {od / "model_error.npz"}  ({time.time() - t0:.0f}s)')


def spearman(a, b):
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def analyze(args):
    od = Path(args.out)
    z = np.load(od / 'model_error.npz')
    names = list(z['names'])
    e, d_img, d_real, nll, S = z['e'], z['d_img'], z['d_real'], z['nll'], z['success']
    c95 = float(z['c95'])
    gap = d_img - d_real[:, :, 1:H + 1]
    res = {'n_groups': int(len(e)), 'c95': c95,
           'encoder_floor_mean': float(z['floor'].mean()),
           'by_candidate': {}}
    for c, n in enumerate(names):
        res['by_candidate'][n] = {
            'success': float(S[:, c].mean()),
            'e1': float(e[:, c, 0].mean()), 'e5': float(e[:, c, -1].mean()),
            'e5_median': float(np.median(e[:, c, -1])),
            'gap5_mean': float(gap[:, c, -1].mean()),
            'gap5_median': float(np.median(gap[:, c, -1])),
            'frac_optimistic5': float((gap[:, c, -1] < 0).mean()),
            'd_img5': float(d_img[:, c, -1].mean()), 'd_real5': float(d_real[:, c, H].mean()),
            'viol_rate': float((nll[:, c] > c95).mean()),
            'nll_max_mean': float(nll[:, c].max(1).mean()),
        }
    # error vs support: pool (group, candidate); x = max block NLL over the 5 blocks
    x = nll.max(2).ravel()
    qs = np.quantile(x, np.linspace(0, 1, 11))
    bins = []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (x >= lo) & (x <= hi)
        bins.append({'nll_lo': float(lo), 'nll_hi': float(hi), 'n': int(m.sum()),
                     'e5': float(e[:, :, -1].ravel()[m].mean()),
                     'gap5': float(gap[:, :, -1].ravel()[m].mean()),
                     'frac_optimistic5': float((gap[:, :, -1].ravel()[m] < 0).mean())})
    res['by_nll_decile'] = bins
    inside = x <= c95
    res['inside_vs_outside_c95'] = {
        k: {'n': int(m.sum()), 'e5': float(e[:, :, -1].ravel()[m].mean()),
            'gap5': float(gap[:, :, -1].ravel()[m].mean()),
            'abs_gap5': float(np.abs(gap[:, :, -1].ravel()[m]).mean())}
        for k, m in (('all_blocks_inside', inside), ('some_block_outside', ~inside))}
    # decision level: imagined vs real return over the same 5 blocks (+ tail)
    rank = {}
    mixed = S.any(1) & ~S.all(1)
    for kind, gamma in (('charbonnier', 0.97), ('mse', 0.9)):
        pad = lambda dd: np.concatenate([dd[..., :1] * 0, dd], -1)  # block 0 slot unused
        Ji = returns_h(d_img, kind, gamma)
        Jr = returns_h(d_real[:, :, 1:H + 1], kind, gamma)
        rho = [spearman(Ji[n], Jr[n]) for n in range(len(Ji))]
        ti, tr = Ji.argmax(1), Jr.argmax(1)
        rank[f'{kind}@{gamma}'] = {
            'spearman_mean': float(np.mean(rho)), 'spearman_median': float(np.median(rho)),
            'top1_agree': float((ti == tr).mean()),
            'real_success_of_imagined_top1_mixed': float(S[mixed][np.arange(mixed.sum()), ti[mixed]].mean()),
            'real_success_of_real_top1_mixed': float(S[mixed][np.arange(mixed.sum()), tr[mixed]].mean()),
            'imagined_top1_is': {n: float((ti == c).mean()) for c, n in enumerate(names)
                                 if (ti == c).mean() > 0.02},
        }
    res['ranking'] = rank
    (od / 'model_error_summary.json').write_text(json.dumps(res, indent=1))
    print(f'encoder floor {res["encoder_floor_mean"]:.4f}   c95 {c95:.3f}')
    print(f'{"candidate":>12} {"succ":>5} {"e1":>7} {"e5":>7} {"d_img5":>7} {"d_real5":>7} '
          f'{"gap5":>7} {"opt%":>5} {"viol%":>6}')
    for n, v in res['by_candidate'].items():
        print(f'{n:>12} {v["success"]:5.2f} {v["e1"]:7.3f} {v["e5"]:7.3f} {v["d_img5"]:7.3f} '
              f'{v["d_real5"]:7.3f} {v["gap5_mean"]:7.3f} {100 * v["frac_optimistic5"]:5.0f} '
              f'{100 * v["viol_rate"]:6.1f}')
    print('by max-NLL decile:')
    for b in bins:
        print(f'  nll [{b["nll_lo"]:6.2f},{b["nll_hi"]:6.2f}]  e5 {b["e5"]:.3f}  '
              f'gap5 {b["gap5"]:+.3f}  optimistic {100 * b["frac_optimistic5"]:.0f}%')
    print(json.dumps(res['inside_vs_outside_c95'], indent=1))
    print(json.dumps(rank, indent=1))
    return res


def returns_h(d, kind, gamma):
    """Return over blocks 1..H from (.., H) distances, final distance held."""
    from rl_based_planner.reward_audit import reward
    r = reward(d, kind)
    w = gamma ** np.arange(d.shape[-1])
    return (r * w).sum(-1) + gamma ** d.shape[-1] / (1 - gamma) * r[..., -1]


def plot(args, res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 6.5, 'axes.titlesize': 7, 'axes.labelsize': 6.5,
                         'xtick.labelsize': 6, 'ytick.labelsize': 6})
    od = Path(args.out)
    z = np.load(od / 'model_error.npz')
    names = list(z['names'])
    e, d_img, d_real, nll, S = z['e'], z['d_img'], z['d_real'], z['nll'], z['success']
    c95 = float(z['c95'])
    idx = {n: c for c, n in enumerate(names)}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    b = np.arange(1, H + 1)
    groups = [('expert', ['expert'], '#111', '-'),
              ('expert + small noise', ['noise0.05', 'noise0.1'], '#777', '-'),
              ('expert + large noise', ['noise0.3', 'noise0.4'], '#bbb', '-'),
              ('LePlanner', ['leplanner'], '#2b83ba', '-.'),
              ('final SHAC', ['final_shac'], '#1b7837', '-'),
              ('naive SHAC', ['naive_shac'], '#d95f02', '--')]
    for lab, ns, col, ls in groups:
        cs = [idx[n] for n in ns if n in idx]
        ax[0].plot(b, e[:, cs].mean((0, 1)), color=col, ls=ls, marker='o', ms=3, lw=1.5,
                   label=lab)
    ax[0].axhline(z['floor'].mean(), color='#999', lw=0.8, ls=':')
    ax[0].text(1, z['floor'].mean() * 1.15, 'encoder floor', fontsize=5.5, color='#777')
    ax[0].set_yscale('log')
    ax[0].set_xlabel('imagined block')
    ax[0].set_ylabel(r'prediction error $\|\hat z_b - z_b\|^2/D$')
    ax[0].set_title('Error grows with horizon', fontweight='bold')
    ax[0].legend(fontsize=5.2, loc='lower right')

    # panel 2: raw error vs support score (error grows; direction handled in panel 3)
    x = nll.max(2).ravel()
    e5 = e[:, :, -1].ravel()
    qs = np.quantile(x, np.linspace(0, 1, 13))
    rng = np.random.default_rng(0)
    mid, mean, lo, hi = [], [], [], []
    for a, bb in zip(qs[:-1], qs[1:]):
        m = (x >= a) & (x <= bb)
        v = e5[m]
        boot = [rng.choice(v, len(v)).mean() for _ in range(300)]
        mid.append(np.median(x[m])); mean.append(v.mean())
        lo.append(np.percentile(boot, 2.5)); hi.append(np.percentile(boot, 97.5))
    ax[1].plot(mid, mean, color='#333', marker='o', ms=3, lw=1.4)
    ax[1].fill_between(mid, lo, hi, color='#333', alpha=0.15, lw=0)
    ax[1].axvline(c95, color='#d95f02', lw=1, ls='--')
    ax[1].text(c95, 0.97, r' $c_{95}$', color='#d95f02', fontsize=6, va='top',
               transform=ax[1].get_xaxis_transform())
    ax[1].set_xlabel('max support score over the 5 blocks (NLL/dim)')
    ax[1].set_ylabel(r'error after 5 blocks $\|\hat z_5 - z_5\|^2/D$')
    ax[1].set_title('Off-support actions: less predictable', fontweight='bold')

    # panel 3: imagined vs real goal distance, binned by real distance, per source
    edges = np.array([0, .01, .03, .1, .3, .8, 1.5, 3.5])
    srcs = [('scripted (expert variants)',
             [c for n, c in idx.items() if n not in ('naive_shac', 'final_shac', 'leplanner')],
             '#888', '-'),
            ('LePlanner', [idx['leplanner']], '#2b83ba', '-.'),
            ('final SHAC', [idx['final_shac']], '#1b7837', '-'),
            ('naive SHAC', [idx['naive_shac']], '#d95f02', '--')]
    for lab, cs, col, ls in srcs:
        xr, yi = d_real[:, cs, H].ravel(), d_img[:, cs, -1].ravel()
        px, py = [], []
        for a, bb in zip(edges[:-1], edges[1:]):
            m = (xr >= a) & (xr < bb)
            if m.sum() >= 12:
                px.append(np.median(xr[m])); py.append(np.median(yi[m]))
        ax[2].plot(px, py, color=col, ls=ls, marker='o', ms=3, lw=1.5, label=lab)
    ax[2].plot([3e-3, 3], [3e-3, 3], color='#999', lw=0.8, ls=':')
    ax[2].set_xscale('log'); ax[2].set_yscale('log')
    ax[2].set_xlim(3e-3, 3); ax[2].set_ylim(3e-3, 3)
    ax[2].set_xlabel('real distance to goal after 5 blocks')
    ax[2].set_ylabel('imagined distance (median; dotted = exact)')
    ax[2].set_title('Policy failures look good in imagination', fontweight='bold')
    ax[2].legend(fontsize=5.2, loc='upper left')
    fig.tight_layout(pad=0.4)
    for ext in ('pdf', 'png'):
        fig.savefig(od / f'model_error.{ext}', dpi=220, bbox_inches='tight')
    print(f'saved {od / "model_error.png"}')


def plot_column(args, path):
    """Single-column, two-panel version for the write-up."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 6, 'axes.titlesize': 6.3, 'axes.labelsize': 6,
                         'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5})
    z = np.load(Path(args.out) / 'model_error.npz')
    names = list(z['names'])
    idx = {n: c for c, n in enumerate(names)}
    e, d_img, d_real, nll = z['e'], z['d_img'], z['d_real'], z['nll']
    c95 = float(z['c95'])
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.2))
    x, e5 = nll.max(2).ravel(), e[:, :, -1].ravel()
    qs = np.quantile(x, np.linspace(0, 1, 11))
    mid = [np.median(x[(x >= a) & (x <= b)]) for a, b in zip(qs[:-1], qs[1:])]
    mean = [e5[(x >= a) & (x <= b)].mean() for a, b in zip(qs[:-1], qs[1:])]
    ax[0].plot(mid, mean, color='#333', marker='o', ms=2.2, lw=1.2)
    ax[0].axhline(e[:, idx['expert'], -1].mean(), color='#111', lw=0.6, ls=':')
    ax[0].text(6.2, e[:, idx['expert'], -1].mean() + 0.02, 'expert', fontsize=4.8,
               ha='right', color='#333')
    ax[0].axvline(c95, color='#d95f02', lw=0.9, ls='--')
    ax[0].text(c95 + 0.1, 0.92, r'$c_{95}$', color='#d95f02', fontsize=5.5, va='top',
               transform=ax[0].get_xaxis_transform())
    ax[0].set_xlabel('support score (max NLL/dim, 5 blocks)')
    ax[0].set_ylabel(r'error $\|\hat z_5 - z_5\|^2/D$')
    edges = np.array([0, .01, .03, .1, .3, .8, 1.5, 3.5])
    srcs = [('scripted', [c for n, c in idx.items()
                          if n not in ('naive_shac', 'final_shac', 'leplanner')], '#888', '-'),
            ('LePlanner', [idx['leplanner']], '#2b83ba', '-.'),
            ('final SHAC', [idx['final_shac']], '#1b7837', '-'),
            ('naive SHAC', [idx['naive_shac']], '#d95f02', '--')]
    for lab, cs, col, ls in srcs:
        xr, yi = d_real[:, cs, H].ravel(), d_img[:, cs, -1].ravel()
        px, py = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (xr >= a) & (xr < b)
            if m.sum() >= 12:
                px.append(np.median(xr[m])); py.append(np.median(yi[m]))
        ax[1].plot(px, py, color=col, ls=ls, marker='o', ms=2.2, lw=1.2, label=lab)
    ax[1].plot([3e-3, 3], [3e-3, 3], color='#999', lw=0.6, ls=':')
    ax[1].set_xscale('log'); ax[1].set_yscale('log')
    ax[1].set_xlim(3e-3, 3); ax[1].set_ylim(3e-3, 3)
    ax[1].set_xlabel('real $d$ to goal after 5 blocks')
    ax[1].set_ylabel('imagined $d$ (median)')
    ax[1].legend(fontsize=4.6, loc='upper left', handlelength=1.6, borderpad=0.3,
                 labelspacing=0.15)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(path, bbox_inches='tight')
    print(f'saved {path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--h5', default='data/swm_home/datasets/pusht_expert_train.h5')
    p.add_argument('--latents', default='data/latents/latents.npy')
    p.add_argument('--density', default='data/runs/density/density.pt')
    p.add_argument('--groups', type=int, default=1000)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', default='data/runs/model_error_audit')
    p.add_argument('--plot-only', action='store_true')
    p.add_argument('--col-fig', default=None,
                   help='also write the single-column write-up figure here')
    args = p.parse_args()
    if not args.plot_only:
        collect(args)
    plot(args, analyze(args))
    if args.col_fig:
        plot_column(args, args.col_fig)


if __name__ == '__main__':
    main()
