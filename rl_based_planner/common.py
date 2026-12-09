"""Pieces shared by the SHAC and PPO trainers: CLI, data, reward, validation,
checkpoint. Sharing them is what makes the two runs comparable — same starts,
same reward, same metrics, same checkpoint format for ``eval_controller.py``.
"""

import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lejepa_control.data import LatentGoalDataset, split_episodes
from rl_based_planner.actor_critic import imagine
from rl_based_planner.latent_env import REWARDS, Reward, load_density, pad_full


def add_common_args(p):
    p.add_argument('--latents', default='data/latents')
    p.add_argument('--wm-name', default='quentinll/lewm-pusht')
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--gamma', type=float, default=0.9)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--max-goal-offset', type=int, default=5)
    # reward = r_dist(d) - lambda_support * hinge(nll - c95)^2  (latent_env.py)
    p.add_argument('--reward', choices=REWARDS, default='mse')
    p.add_argument('--charb-delta', type=float, default=0.05)
    p.add_argument('--log-eps', type=float, default=0.02)
    p.add_argument('--lambda-support', type=float, default=0.0)
    # loaded whenever it exists, so the violation rate is always measured;
    # pass '' to skip (only allowed with --lambda-support 0)
    p.add_argument('--density', default='data/runs/density/density.pt')
    # probability a start is replaced by deploy-time warm-up padding
    p.add_argument('--pad-prob', type=float, default=0.1)
    # bound V <= r_max / (1 - gamma) (actor_critic.Critic); off = E1-era critic
    p.add_argument('--no-critic-bound', action='store_true')
    # also keep actor_critic_step{N}.pt every this many steps (0 = never)
    p.add_argument('--snapshot-every', type=int, default=5000)
    # stop (with a val + checkpoint) after this many steps/iters while the LR
    # schedule still spans the full --steps/--iters: a short gate run sees the
    # same early dynamics as the full run, and SHAC can --resume it (0 = off)
    p.add_argument('--stop-at', type=int, default=0)
    p.add_argument('--train-seed', type=int, default=0)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--val-every', type=int, default=1000)
    p.add_argument('--val-batches', type=int, default=20)
    return p


def load_stats(latents):
    return json.loads((Path(latents) / 'stats.json').read_text())


def build_reward(args, latent_dim, device):
    density, c95 = None, None
    if args.density and Path(args.density).exists():
        density, c95 = load_density(args.density, latent_dim, device)
        print(f'support model {args.density}  c95={c95:.4f}')
    elif args.lambda_support > 0:
        raise FileNotFoundError(f'--lambda-support > 0 needs --density ({args.density!r})')
    else:
        print('no support model: violation rate NOT measured')
    reward = Reward(args.reward, args.charb_delta, args.log_eps,
                    density, c95, args.lambda_support)
    print('reward', reward.config())
    return reward


def build_loaders(args, stats, batch_size):
    train_eps, val_eps = split_episodes(stats['n_episodes'])
    train_set = LatentGoalDataset(args.latents, max_offset=args.max_goal_offset,
                                  episodes=train_eps)
    val_set = LatentGoalDataset(args.latents, max_offset=args.max_goal_offset,
                                episodes=val_eps)
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                        drop_last=True, pin_memory=True)
    # shuffled from the global RNG, which evaluate() forks and seeds: every
    # validation sees the same samples and the same goal offsets
    val_loader = DataLoader(val_set, batch_size=512, shuffle=True)
    return loader, val_loader


def infinite(loader):
    while True:
        yield from loader


def q_buckets(max_goal_offset):
    return sorted({1, min(5, max_goal_offset), max_goal_offset})


@torch.no_grad()
def evaluate(actor, model, loader, device, reward, max_goal_offset,
             train_horizon, max_batches=20):
    """Imagined closed-loop validation, broken out by goal offset ``q``.

    The actor is rolled ``max(train_horizon, max_goal_offset)`` blocks, so a
    far goal's arrival block is actually reached even when training imagines
    fewer. Keys:

    * ``d1``: d after block 1; ``dH``: after ``train_horizon`` blocks.
    * ``arr``: d at block ``q`` averaged over q (E1's metric; hides q).
    * ``arr_q{k}``: d at block ``q`` over samples with ``q == k``.
    * ``arr_qmax_pad``: same at ``q = max``, from the padded t=0 deploy state.
    * ``viol1`` / ``viol``: support-violation rate of the first block / of all
      ``train_horizon`` blocks (NaN when no density model is loaded).
    """
    actor.eval()
    Hv = max(train_horizon, max_goal_offset)
    buckets = q_buckets(max_goal_offset)
    qmax = max_goal_offset
    sums, counts = defaultdict(float), defaultdict(int)

    def add(key, values):
        sums[key] += values.sum().item()
        counts[key] += values.numel()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)  # same q draws every validation
        batches = [b for _, b in zip(range(max_batches), loader)]
    for batch in batches:
        ctx = batch['context'].to(device)
        past = batch['past_actions'].to(device)
        goal = batch['goal'].to(device)
        q = batch['goal_offset'].to(device).clamp(1, Hv)

        out = imagine(model, actor, ctx, past, goal, Hv, reward)
        d = out['distances']
        arr = d.gather(1, (q - 1).unsqueeze(1)).squeeze(1)
        add('d1', d[:, 0])
        add('dH', d[:, train_horizon - 1])
        add('arr', arr)
        for k in buckets:
            if (q == k).any():
                add(f'arr_q{k}', arr[q == k])
        if 'violation' in out['info']:
            add('viol1', out['info']['violation'][:, 0])
            add('viol', out['info']['violation'][:, :train_horizon])

        sel = q == qmax
        if sel.any():
            c0, p0 = pad_full(ctx[sel], past[sel])
            outp = imagine(model, actor, c0, p0, goal[sel], qmax, reward)
            add('arr_qmax_pad', outp['distances'][:, -1])
            if 'violation' in outp['info']:
                add('viol1_pad', outp['info']['violation'][:, 0])
    actor.train()
    res = {k: sums[k] / counts[k] for k in sums}
    if 'viol1' not in res:
        res['viol1'] = res['viol'] = float('nan')
    return res


def mem_str():
    """Peak CUDA memory so far (allocated by tensors; reserved is a bit more)."""
    if not torch.cuda.is_available():
        return ''
    return (f'peak {torch.cuda.max_memory_allocated() / 2**30:.2f}G'
            f'/{torch.cuda.max_memory_reserved() / 2**30:.2f}G res')


def critic_vmax(args, reward):
    """``r_max / (1 - gamma)``, or None when the bound is switched off."""
    if args.no_critic_bound:
        return None
    return reward.max_reward() / (1.0 - args.gamma)


class Checkpointer:
    """Writes ``actor_critic.pt`` (latest), ``actor_critic_best.pt`` (lowest
    imagined val distance at the furthest goal offset) and periodic
    ``actor_critic_step{N}.pt`` snapshots, so a late divergence cannot
    destroy the only copy of a good policy."""

    def __init__(self, out_dir, max_goal_offset, snapshot_every):
        self.out_dir = Path(out_dir)
        self.key = f'arr_q{max_goal_offset}'
        self.snapshot_every = snapshot_every
        self.best = float('inf')

    def __call__(self, actor, stats, args, step, val, **extra):
        save_checkpoint(self.out_dir / 'actor_critic.pt', actor, stats, args,
                        step, val, **extra)
        score = val.get(self.key, float('inf'))
        if score < self.best:
            self.best = score
            save_checkpoint(self.out_dir / 'actor_critic_best.pt', actor, stats,
                            args, step, val, **extra)
            print(f'  [best] {self.key} {score:.4f} at step {step}', flush=True)
        if self.snapshot_every and step % self.snapshot_every == 0:
            save_checkpoint(self.out_dir / f'actor_critic_step{step}.pt', actor,
                            stats, args, step, val, **extra)


def format_val(val):
    return '  '.join(f'{k} {v:.4f}' for k, v in val.items())


def save_checkpoint(path, actor, stats, args, step, val, **extra):
    """The format ``actor_critic.load_actor`` (and so ``eval_controller.py
    --planner actor``) reads: ``actor``, ``args['hidden']``, ``latent_dim``,
    ``action_mean``/``action_std``, ``step``."""
    torch.save({
        'actor': actor.state_dict(),
        'args': vars(args),
        'step': step,
        'val': val,
        'latent_dim': stats['latent_dim'],
        'action_mean': stats['action_mean'],
        'action_std': stats['action_std'],
        **extra,
    }, path)
