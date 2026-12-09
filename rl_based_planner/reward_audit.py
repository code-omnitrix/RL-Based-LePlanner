"""Reward audit: which latent reward prefers the trajectories that actually succeed?

Table 1 in the write-up compares two *mean* imagined distance profiles. This script
replaces it with ground truth from the real simulator:

1. Sample (start, goal) pairs from the PushT dataset, goal = expert state 25 steps
   (5 blocks) later, the setting naive SHAC failed on.
2. For each pair, build K candidate 25-action sequences: the expert's own actions,
   the expert with smooth noise at several scales, the expert stopped early
   ("stall": execute the first k actions, then hold still), and the expert at
   0.7x / 1.3x speed.
3. Execute every candidate in the real simulator from the exact dataset state, then
   hold still (zero relative action) for 25 more steps. Record the real success
   flag (harness rule: inside tolerance at any step) and render a frame at every
   block boundary.
4. Encode the frames with the frozen LeWM encoder and compute the latent distance
   d_b to the goal latent at blocks b = 0..10 -- the same d the RL reward uses,
   but measured on real frames, so there is no world-model error in it.
5. Score every candidate with each reward shape x discount:
       J = sum_{b=1..10} g^(b-1) r(d_b) + g^10 / (1 - g) * r(d_10)
   (the tail assumes the final distance is held, which is what holding still does).

A reward is aligned with the task if, within a pair, it gives the real successes a
higher return than the real failures. Reported: pairwise accuracy (AUC) over
(success, failure) candidate pairs of the same start/goal, and top-1 success (the
success rate of the candidate a perfect optimizer of that reward would pick).

    py rl_based_planner/reward_audit.py --groups 600 --out data/runs/reward_audit
    py rl_based_planner/reward_audit.py --plot-only --out data/runs/reward_audit
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import h5py
import hdf5plugin  # noqa: F401  -- blosc filter for the h5
import numpy as np
import torch

import stable_worldmodel  # noqa: F401  -- registers swm/PushT-v1
from lejepa_control.rollout import goal_distance
from lejepa_control.world_model import load_lewm

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
Q = 25          # goal offset (env steps) = 5 blocks
HOLD = 25       # steps of holding still after the 25 actions
BLOCK = 5
NB = (Q + HOLD) // BLOCK  # 10 blocks after the start frame
SHAPES = ('mse', 'charbonnier', 'log')
PLOT_SHAPES = SHAPES
GAMMAS = (0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99)


def reward(d, kind, delta=0.05, eps=0.02):
    if kind == 'mse':
        return -d
    if kind == 'charbonnier':
        return -(np.sqrt(d + delta ** 2) - delta)
    if kind == 'log':
        return -np.log(d + eps)
    raise ValueError(kind)


def returns(d, kind, gamma):
    """d: (..., NB+1) distances at blocks 0..NB -> (...) discounted return."""
    r = reward(d[..., 1:], kind)
    w = gamma ** np.arange(NB)
    return (r * w).sum(-1) + gamma ** NB / (1 - gamma) * r[..., -1]


def smooth_noise(rng, sigma, n=Q, win=5):
    x = rng.normal(size=(n + win - 1, 2))
    k = np.ones(win) / win
    x = np.stack([np.convolve(x[:, j], k, mode='valid') for j in range(2)], 1)
    return sigma * x / x.std(0, keepdims=True).clip(1e-6)


def candidates(expert, rng):
    """expert: (Q, 2) raw actions -> list of (name, (Q, 2) actions)."""
    out = [('expert', expert)]
    for s in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
        for rep in range(2 if s >= 0.1 else 1):
            out.append((f'noise{s}', expert + smooth_noise(rng, s)))
    for k in (8, 12, 16, 20, 23):
        a = expert.copy()
        a[k:] = 0.0
        out.append((f'stop{k}', a))
    out.append(('speed0.7', expert * 0.7))
    out.append(('speed1.3', expert * 1.3))
    return out


def encode(model, frames, device):
    zs = []
    for s in range(0, len(frames), 512):
        x = torch.from_numpy(frames[s:s + 512]).to(device).permute(0, 3, 1, 2).float() / 255
        x = (x - MEAN.to(device)) / STD.to(device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = model.encoder(x, interpolate_pos_encoding=True)
            zs.append(model.projector(out.last_hidden_state[:, 0].float()).float())
    return torch.cat(zs)


def set_state(env, s):
    """Dataset state -> sim. ``_set_state`` leaves the block's velocity from the
    previous rollout untouched, so zero it first: every candidate must start
    from the identical physical state."""
    env.block.velocity = (0.0, 0.0)
    env.block.angular_velocity = 0.0
    env._set_state(s)


POLICIES = {  # name -> (kind, checkpoint)
    'naive_shac': ('actor', 'data/runs/ac_plain_H5/actor_critic.pt'),
    'final_shac': ('actor', 'data/runs/ac_charb_H5/actor_critic.pt'),
    'leplanner': ('controller', 'data/runs/ah_hold0.5/controller.pt'),
}


def load_policies(device, latent_dim):
    from lejepa_control.solver import load_controller
    from rl_based_planner.actor_critic import load_actor
    pols = {}
    for name, (kind, path) in POLICIES.items():
        if kind == 'actor':
            pol, ckpt = load_actor(path, device=device, horizon=5)
            pol.direct = True  # block 1 needs no world model
        else:
            pol, ckpt = load_controller(path, latent_dim=latent_dim, device=device)
        mean = torch.tensor(ckpt['action_mean'], device=device).float()
        std = torch.tensor(ckpt['action_std'], device=device).float()
        pols[name] = (pol, mean, std)
    return pols


@torch.no_grad()
def run_policy(env, model, pol, mean, std, z_hist, a_hist, zg, device):
    """Closed loop, replanning every block from the encoded real frame (rh=1).
    z_hist: (3, D) latents of frames t-10, t-5, t; a_hist: (10, 2) raw actions
    over [t-10, t). Returns 5 blocks of raw actions actually executed."""
    ctx = z_hist.clone().unsqueeze(0)
    past = ((a_hist - mean) / std).reshape(1, 2, 10)
    acts = []
    for b in range(Q // BLOCK):
        out = pol(model, ctx, past, zg)
        blk = out['plans'][-1][:, 0].float()  # (1, 10) normalized
        raw = (blk.view(BLOCK, 2) * std + mean).cpu().numpy()
        for a in raw:
            env.step(a.astype(np.float32))
        acts.append(raw)
        z = encode(model, env.render()[None], device)
        ctx = torch.cat([ctx[:, 1:], z.unsqueeze(1)], 1)
        past = torch.cat([past[:, 1:], blk.view(1, 1, 10)], 1)
    return np.concatenate(acts)


def collect(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    f = h5py.File(args.h5, 'r')
    off, L = f['ep_offset'][:], f['ep_len'][:]
    print('loading state/action columns ...', flush=True)
    state, action = f['state'][:], f['action'][:]
    lat = np.load(args.latents, mmap_mode='r')
    model = load_lewm(name='quentinll/lewm-pusht', device=device)
    model.interpolate_pos_encoding = True
    pols = load_policies(device, model.predictor.input_dim)
    env = gym.make('swm/PushT-v1').unwrapped
    env.reset(seed=0)
    rng = np.random.default_rng(args.seed)

    names, D, S, H, G = None, [], [], [], []
    t0 = time.time()
    done = 0
    while done < args.groups:
        e = int(rng.integers(len(L)))
        if L[e] < Q + 12:
            continue
        # t >= 10 so the policies get real history (3 frames, 2 past blocks)
        t = int(rng.integers(10, L[e] - Q - 1))
        i, g = int(off[e] + t), int(off[e] + t + Q)
        expert = action[i:i + Q].astype(np.float64)
        a_hist = action[i - 10:i].astype(np.float64)
        if np.isnan(expert).any() or np.isnan(a_hist).any():
            continue
        # skip trivial pairs: start already inside tolerance of the goal
        if env.eval_state(state[g], state[i])[0]:
            continue
        zg = torch.from_numpy(lat[g].astype(np.float32)).to(device).view(1, -1)
        z_hist = torch.from_numpy(lat[[i - 10, i - 5, i]].astype(np.float32)).to(device)
        a_hist_t = torch.from_numpy(a_hist).to(device).float()
        cands = candidates(expert, rng)
        # the trained policies: execute their own closed-loop actions, then
        # replay those actions below exactly like every other candidate
        for name, (pol, mean, std) in pols.items():
            set_state(env, state[i])
            cands.append((name, run_policy(env, model, pol, mean, std, z_hist,
                                           a_hist_t, zg, device)))
        frames = np.empty((len(cands), NB + 1, 224, 224, 3), np.uint8)
        succ = np.zeros(len(cands), bool)
        held = np.zeros(len(cands), bool)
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
            held[c] = bool(term)
        z = encode(model, frames.reshape(-1, 224, 224, 3), device)
        d = goal_distance(z.unsqueeze(1), zg)[:, 0].view(len(cands), NB + 1)
        names = [n for n, _ in cands]
        D.append(d.cpu().numpy())
        S.append(succ)
        H.append(held)
        G.append((e, t))
        done += 1
        if done % 25 == 0:
            rate = done / (time.time() - t0)
            print(f'  {done}/{args.groups} groups  {rate:.2f} groups/s  '
                  f'success so far {np.mean(S):.2f}', flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'audit.npz', d=np.stack(D), success=np.stack(S),
             held=np.stack(H), groups=np.array(G), names=np.array(names))
    print(f'saved {out / "audit.npz"}  ({time.time() - t0:.0f}s)')


def pairwise_acc(J, S):
    """Within-group P(J[success] > J[failure]); ties count 1/2. Per-group values."""
    acc = np.full(len(J), np.nan)
    for n in range(len(J)):
        js, jf = J[n][S[n]], J[n][~S[n]]
        if len(js) and len(jf):
            diff = js[:, None] - jf[None, :]
            acc[n] = (diff > 0).mean() + 0.5 * (diff == 0).mean()
    return acc


def preference(J, S, a, b):
    """Over groups where candidate a really succeeded and b really failed:
    fraction in which the reward scores a above b (ties 1/2)."""
    m = S[:, a] & ~S[:, b]
    if not m.any():
        return float('nan'), 0
    diff = J[m, a] - J[m, b]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean()), int(m.sum())


def analyze(args):
    out = Path(args.out)
    z = np.load(out / 'audit.npz')
    d, S, names = z['d'], z['success'], list(z['names'])
    mixed = S.any(1) & ~S.all(1)
    rng = np.random.default_rng(0)
    idx = {n: c for c, n in enumerate(names)}
    res = {'n_groups': int(len(d)), 'n_mixed': int(mixed.sum()),
           'success_rate_by_candidate': {n: float(S[:, c].mean()) for c, n in enumerate(names)},
           'random_pick_success': float(S[mixed].mean()),
           'rewards': {}}
    pairs = [('expert', 'naive_shac'), ('leplanner', 'naive_shac'),
             ('final_shac', 'naive_shac')]
    for kind in SHAPES:
        for gamma in GAMMAS:
            J = returns(d, kind, gamma)
            acc = pairwise_acc(J, S)[mixed]
            top = J[mixed].argmax(1)
            top1 = S[mixed][np.arange(mixed.sum()), top]
            bi = [rng.integers(0, mixed.sum(), mixed.sum()) for _ in range(1000)]
            r = {
                'pairwise_acc': float(acc.mean()),
                'pairwise_ci95': [float(np.percentile([acc[k].mean() for k in bi], q))
                                  for q in (2.5, 97.5)],
                'top1_success': float(top1.mean()),
                'top1_ci95': [float(np.percentile([top1[k].mean() for k in bi], q))
                              for q in (2.5, 97.5)],
            }
            for a, b in pairs:
                if a in idx and b in idx:
                    p, n = preference(J, S, idx[a], idx[b])
                    r[f'{a}>{b}'] = p
                    r[f'n_{a}>{b}'] = n
            res['rewards'][f'{kind}@{gamma}'] = r
    (out / 'audit_summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'rewards'}, indent=1))
    cols = ['pairwise_acc', 'top1_success'] + [f'{a}>{b}' for a, b in pairs]
    print(f'{"reward":>18} ' + ' '.join(f'{c:>22}' for c in cols))
    for k, v in res['rewards'].items():
        print(f'{k:>18} ' + ' '.join(f'{v.get(c, float("nan")):22.3f}' for c in cols))
    any_r = next(iter(res['rewards'].values()))
    print('pair counts:', {f'{a}>{b}': any_r.get(f'n_{a}>{b}') for a, b in pairs})
    return res


def plot(args, res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 6.5, 'axes.titlesize': 7, 'axes.labelsize': 6.5,
                         'xtick.labelsize': 6, 'ytick.labelsize': 6})
    out = Path(args.out)
    z = np.load(out / 'audit.npz')
    d, S, names = z['d'], z['success'], list(z['names'])
    idx = {n: c for c, n in enumerate(names)}
    R = res['rewards']
    style = {'mse': ('#d95f02', 'o', r'squared  $-d$'),
             'charbonnier': ('#1b7837', 's', 'Charbonnier'),
             'log': ('#7570b3', '^', r'$-\log(d{+}0.02)$')}

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    n_pair = R['mse@0.9'].get('n_expert>naive_shac', 0)
    for kind in PLOT_SHAPES:
        c, m, lab = style[kind]
        ax[0].plot(GAMMAS, [100 * (1 - R[f'{kind}@{g}']['expert>naive_shac']) for g in GAMMAS],
                   color=c, marker=m, ms=3.2, lw=1.5, label=lab)
        t = [100 * (1 - R[f'{kind}@{g}']['top1_success']) for g in GAMMAS]
        lo = [100 * (1 - R[f'{kind}@{g}']['top1_ci95'][1]) for g in GAMMAS]
        hi = [100 * (1 - R[f'{kind}@{g}']['top1_ci95'][0]) for g in GAMMAS]
        ax[1].plot(GAMMAS, t, color=c, marker=m, ms=3.2, lw=1.5, label=lab)
        ax[1].fill_between(GAMMAS, lo, hi, color=c, alpha=0.15, lw=0)
    ax[0].set_ylim(0, None)
    ax[0].set_ylabel('% preferring the failure')
    ax[0].set_title(f'Expert lands, naive SHAC fails:\nwhich scores higher? ({n_pair} pairs)',
                    fontsize=7, fontweight='bold')
    ax[1].set_ylim(0, None)
    ax[1].set_ylabel('% top-return candidate fails')
    ax[1].set_title(f'Top pick among {len(names)} real attempts\n'
                    f'({res["n_mixed"]} start/goal pairs; random pick fails '
                    f'{100 * (1 - res["random_pick_success"]):.0f}%)',
                    fontsize=7, fontweight='bold')
    for a in ax[:2]:
        a.set_xlabel(r'discount $\gamma$  (dashed: naive 0.9, final 0.97)')
        for g in (0.9, 0.97):
            a.axvline(g, color='#aaa', lw=0.7, ls='--')
    ax[0].legend(fontsize=5.5, loc='upper right')

    # the pairs the naive reward gets wrong: real-frame distance profiles
    i_e, i_n = idx['expert'], idx['naive_shac']
    pair = S[:, i_e] & ~S[:, i_n]
    Jn, Jf = returns(d, 'mse', 0.9), returns(d, 'charbonnier', 0.97)
    wrong = pair & (Jn[:, i_n] > Jn[:, i_e])
    b = np.arange(NB + 1)
    for c, col, lab, ls in ((i_e, '#111', 'expert (real success)', '-'),
                            (i_n, '#d95f02', 'naive SHAC (real failure)', '--')):
        ax[2].plot(b, d[wrong, c].mean(0), color=col, marker='o', ms=3, lw=1.6, ls=ls,
                   label=lab)
    ax[2].axvspan(Q / BLOCK, NB, color='#eee', lw=0)
    ax[2].text(7.5, 0.3, 'holding still', transform=ax[2].get_xaxis_transform(),
               fontsize=5.5, ha='center', color='#555')
    cnt = {(k, g): int((pair & (returns(d, k, g)[:, i_n] > returns(d, k, g)[:, i_e])).sum())
           for k in ('mse', 'charbonnier') for g in (0.9, 0.97)}
    txt = ('pairs preferring the failure:\n'
           '            $\\gamma$=0.9   $\\gamma$=0.97\n'
           f'squared     {cnt["mse", 0.9]:>3}       {cnt["mse", 0.97]:>3}\n'
           f'Charb.      {cnt["charbonnier", 0.9]:>3}       {cnt["charbonnier", 0.97]:>3}')
    ax[2].text(0.97, 0.62, txt, transform=ax[2].transAxes, fontsize=5.3, ha='right',
               va='center', family='monospace', bbox=dict(fc='white', ec='#bbb', lw=0.5))
    ax[2].set_xlabel('block (5 env steps)')
    ax[2].set_ylabel('latent distance to goal $d$')
    ax[2].set_title(f'The {int(wrong.sum())} pairs squared/$\\gamma$=0.9 gets wrong\n'
                    '(mean, real frames)', fontsize=7, fontweight='bold')
    ax[2].legend(fontsize=5.5, loc='upper right')
    fig.tight_layout(pad=0.4)
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'reward_audit.{ext}', dpi=220, bbox_inches='tight')
    print(f'saved {out / "reward_audit.png"}')


def plot_column(args, res, path):
    """Single-column, two-panel version for the write-up."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 6, 'axes.titlesize': 6.3, 'axes.labelsize': 6,
                         'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5})
    z = np.load(Path(args.out) / 'audit.npz')
    d, S, names = z['d'], z['success'], list(z['names'])
    i_e, i_n = names.index('expert'), names.index('naive_shac')
    R = res['rewards']
    style = {'mse': ('#d95f02', 'o', r'squared $-d$'),
             'charbonnier': ('#1b7837', 's', 'Charbonnier'),
             'log': ('#7570b3', '^', r'$-\log(d{+}0.02)$')}
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.05))
    for kind in PLOT_SHAPES:
        c, m, lab = style[kind]
        ax[0].plot(GAMMAS, [100 * (1 - R[f'{kind}@{g}']['expert>naive_shac']) for g in GAMMAS],
                   color=c, marker=m, ms=2.4, lw=1.2, label=lab)
    for g in (0.9, 0.97):
        ax[0].axvline(g, color='#aaa', lw=0.6, ls='--')
    ax[0].set_ylim(0, 44)
    ax[0].set_xlabel(r'discount $\gamma$')
    ax[0].set_ylabel('% prefer failure')
    ax[0].legend(fontsize=4.8, loc='upper right', handlelength=1.6, borderpad=0.3,
                 labelspacing=0.2)
    pair = S[:, i_e] & ~S[:, i_n]
    wrong = pair & (returns(d, 'mse', 0.9)[:, i_n] > returns(d, 'mse', 0.9)[:, i_e])
    b = np.arange(NB + 1)
    ax[1].plot(b, d[wrong, i_e].mean(0), color='#111', marker='o', ms=2.2, lw=1.2,
               label='expert (success)')
    ax[1].plot(b, d[wrong, i_n].mean(0), color='#d95f02', marker='o', ms=2.2, lw=1.2,
               ls='--', label='naive SHAC (failure)')
    ax[1].axvspan(Q / BLOCK, NB, color='#eee', lw=0)
    ax[1].text(7.5, 0.45, 'holding\nstill', transform=ax[1].get_xaxis_transform(),
               fontsize=5, ha='center', color='#555')
    ax[1].set_xlabel('block (5 env steps)')
    ax[1].set_ylabel('latent distance $d$')
    ax[1].set_xticks([0, 5, 10])
    ax[1].legend(fontsize=4.8, loc='upper right', handlelength=1.6, borderpad=0.3,
                 labelspacing=0.2)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(path, bbox_inches='tight')
    print(f'saved {path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--h5', default='data/swm_home/datasets/pusht_expert_train.h5')
    p.add_argument('--latents', default='data/latents/latents.npy')
    p.add_argument('--groups', type=int, default=600)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='data/runs/reward_audit')
    p.add_argument('--plot-only', action='store_true')
    p.add_argument('--col-fig', default=None,
                   help='also write the single-column write-up figure here')
    args = p.parse_args()
    if not args.plot_only:
        collect(args)
    res = analyze(args)
    plot(args, res)
    if args.col_fig:
        plot_column(args, res, args.col_fig)


if __name__ == '__main__':
    main()
