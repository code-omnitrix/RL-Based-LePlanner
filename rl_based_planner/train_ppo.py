"""Minimal batched PPO in the frozen-LeWM latent env — the model-free baseline.

Same env (``latent_env.LatentEnv``), same reward (``latent_env.Reward``, support
hinge included), same start distribution (expert-latent starts with the same
``--pad-prob`` warm-up padding), same actor/critic networks, same validation
and checkpoint format as SHAC. The only difference is the learner: PPO never
differentiates through the world model, it only samples it.

Policy: ``a = squash(u)``, ``u ~ N(mu(s, g), diag(exp(log_std)))`` where
``mu`` is the SHAC ``Actor``'s pre-squash network and ``squash`` its tanh
bound. The PPO ratio is taken on ``u``: ``squash`` is a fixed bijection, so its
Jacobian cancels in ``pi_new / pi_old`` and the ratio is exact. The saved
``actor`` is the deterministic mean policy ``squash(mu)``, so
``eval_controller.py --planner actor`` runs PPO and SHAC checkpoints alike.

Each iteration: ``--n-envs`` fresh starts rolled ``--rollout-len`` blocks
(truncated, bootstrapped with ``V(s_T)``), GAE(gamma, lam), then
``--epochs`` x ``--minibatches`` clipped-surrogate updates.
"""

import argparse
import sys
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_based_planner.actor_critic import Actor, Critic  # noqa: E402
from rl_based_planner.common import (  # noqa: E402
    Checkpointer, critic_vmax,
    mem_str,
    add_common_args, build_loaders, build_reward, evaluate, format_val,
    infinite, load_stats, save_checkpoint,
)
from rl_based_planner.latent_env import LatentEnv, pad_like_eval  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data/runs/ppo')
    p.add_argument('--iters', type=int, default=5000)
    p.add_argument('--n-envs', type=int, default=1024)
    # blocks per rollout before truncation; default = SHAC's imagine horizon
    p.add_argument('--rollout-len', type=int, default=5)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatches', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--vf-coef', type=float, default=0.5)
    p.add_argument('--ent-coef', type=float, default=0.0)
    p.add_argument('--max-grad-norm', type=float, default=0.5)
    # pre-tanh std; exp(-1) = 0.37
    p.add_argument('--init-log-std', type=float, default=-1.0)
    # wall-clock matching: train for exactly this many minutes, the cosine LR
    # decaying over elapsed time instead of iterations; --iters is then only
    # a cap (0 = off, iteration schedule)
    p.add_argument('--time-budget-min', type=float, default=0.0)
    # floor on the pre-tanh std: log_std is clamped at log(min_std) (0 = off)
    p.add_argument('--min-std', type=float, default=0.0)
    # KL early stop: abandon the remaining epochs of an update as soon as a
    # minibatch's approx KL, mean((r - 1) - log r), exceeds 1.5 * target_kl
    # (checked before that minibatch's step; 0 = off)
    p.add_argument('--target-kl', type=float, default=0.0)
    add_common_args(p)
    args = p.parse_args(argv)
    if args.val_every == 1000:  # iterations are cheaper than SHAC steps
        args.val_every = 250
    if args.log_every == 100:
        args.log_every = 25
    return args


class GaussianPolicy(nn.Module):
    """Gaussian over the actor's pre-squash output, state-independent std."""

    def __init__(self, actor, init_log_std=-1.0, min_std=0.0):
        super().__init__()
        self.actor = actor
        self.log_std = nn.Parameter(torch.full((actor.block_dim,), float(init_log_std)))
        self.min_log_std = math.log(min_std) if min_std > 0 else None

    def std(self):
        """Effective std, ``(A,)``: ``exp(log_std)``, floored at ``min_std``."""
        log_std = self.log_std
        if self.min_log_std is not None:
            log_std = log_std.clamp(min=self.min_log_std)
        return log_std.exp()

    def dist(self, ctx, past, goal):
        mu = self.actor.raw(ctx, past, goal)
        return torch.distributions.Normal(mu, self.std().expand_as(mu))


def gae(rewards, values, gamma, lam):
    """Advantages and returns for truncated, non-terminating rollouts.

    Args:
        rewards: ``(T, B)``, ``rewards[t] = r_{t+1}``.
        values: ``(T+1, B)``, ``V(s_0..s_T)``; ``V(s_T)`` bootstraps.
    """
    T = rewards.size(0)
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values[:-1]


@torch.no_grad()
def collect(env, policy, critic, ctx, past, goal, T):
    """Roll ``T`` blocks with sampled actions; returns flat-able tensors."""
    obs = env.reset(ctx, past, goal)
    buf = {k: [] for k in ('ctx', 'past', 'u', 'logp', 'value', 'reward',
                           'd', 'violation')}
    for _ in range(T):
        c, p = obs
        dist = policy.dist(c, p, goal)
        u = dist.sample()
        buf['ctx'].append(c)
        buf['past'].append(p)
        buf['u'].append(u)
        buf['logp'].append(dist.log_prob(u).sum(-1))
        buf['value'].append(critic(c, p, goal))
        obs, r, info = env.step(policy.actor.squash(u))
        buf['reward'].append(r)
        buf['d'].append(info['d'])
        if 'violation' in info:
            buf['violation'].append(info['violation'])
    buf['value'].append(critic(*obs, goal))
    out = {k: torch.stack(v) for k, v in buf.items() if v}  # (T[+1], B, ...)
    out['goal'] = goal.unsqueeze(0).expand(T, -1, -1)
    return out


def ppo_update(policy, critic, opt, roll, args):
    """Clipped-surrogate PPO epochs over one rollout; returns mean stats."""
    adv, ret = gae(roll['reward'], roll['value'], args.gamma, args.lam)
    T, B = adv.shape
    flat = {
        'ctx': roll['ctx'].flatten(0, 1), 'past': roll['past'].flatten(0, 1),
        'goal': roll['goal'].flatten(0, 1), 'u': roll['u'].flatten(0, 1),
        'logp': roll['logp'].flatten(), 'adv': adv.flatten(), 'ret': ret.flatten(),
    }
    flat['adv'] = (flat['adv'] - flat['adv'].mean()) / (flat['adv'].std() + 1e-8)
    n = T * B
    mb = n // args.minibatches
    params = list(policy.parameters()) + list(critic.parameters())
    stats = {'pg': 0.0, 'vf': 0.0, 'ent': 0.0, 'kl': 0.0, 'clipfrac': 0.0}
    count = 0
    kl_limit = 1.5 * args.target_kl if getattr(args, 'target_kl', 0) else None
    stopped = False
    for _ in range(args.epochs):
        if stopped:
            break
        perm = torch.randperm(n, device=flat['adv'].device)
        for i in range(args.minibatches):
            idx = perm[i * mb:(i + 1) * mb]
            dist = policy.dist(flat['ctx'][idx], flat['past'][idx], flat['goal'][idx])
            logp = dist.log_prob(flat['u'][idx]).sum(-1)
            log_ratio = logp - flat['logp'][idx]
            ratio = log_ratio.exp()
            if kl_limit is not None:
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                if approx_kl > kl_limit:
                    stopped = True
                    break
            a = flat['adv'][idx]
            pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
            v = critic(flat['ctx'][idx], flat['past'][idx], flat['goal'][idx])
            vf = (v - flat['ret'][idx]).pow(2).mean()
            ent = dist.entropy().sum(-1).mean()
            loss = pg + args.vf_coef * vf - args.ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            opt.step()
            with torch.no_grad():
                stats['pg'] += pg.item()
                stats['vf'] += vf.item()
                stats['ent'] += ent.item()
                stats['kl'] += ((ratio - 1) - log_ratio).mean().item()
                stats['clipfrac'] += ((ratio - 1).abs() > args.clip).float().mean().item()
            count += 1
    out = {k: v / max(count, 1) for k, v in stats.items()}
    # fraction of the scheduled epochs x minibatches actually stepped
    out['updates'] = count / (args.epochs * args.minibatches)
    return out


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Checkpointer(out_dir, args.max_goal_offset, args.snapshot_every)

    from lejepa_control.world_model import load_lewm  # heavy import, CLI only

    stats = load_stats(args.latents)
    latent_dim = stats['latent_dim']
    a_mean = torch.tensor(stats['action_mean'])
    a_std = torch.tensor(stats['action_std'])
    model = load_lewm(name=args.wm_name, device=device)
    reward = build_reward(args, latent_dim, device)
    env = LatentEnv(model, reward)

    actor = Actor(latent_dim=latent_dim, action_dim=len(a_mean), hidden=args.hidden,
                  action_center=(-a_mean / a_std), action_scale=(1.0 / a_std)).to(device)
    policy = GaussianPolicy(actor, args.init_log_std, args.min_std).to(device)
    critic = Critic(latent_dim=latent_dim, block_dim=actor.block_dim,
                    hidden=args.hidden, v_max=critic_vmax(args, reward)).to(device)
    print(f'critic bound v_max {critic.v_max}')
    opt = torch.optim.Adam(list(policy.parameters()) + list(critic.parameters()),
                           lr=args.lr, eps=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters,
                                                       eta_min=0.03 * args.lr)
    loader, val_loader = build_loaders(args, stats, args.n_envs)
    data = infinite(loader)
    T = args.rollout_len
    print(f'PPO n_envs {args.n_envs}  T {T}  gamma {args.gamma}  '
          f'pad_prob {args.pad_prob}  epochs {args.epochs}x{args.minibatches}')

    t0, transitions, running, val = time.perf_counter(), 0, {}, {}
    end = min(args.iters, args.stop_at) if args.stop_at else args.iters
    budget_s = args.time_budget_min * 60
    lr0, lr_min = args.lr, 0.03 * args.lr
    for it in range(1, end + 1):
        batch = next(data)
        ctx = batch['context'].to(device, non_blocking=True)
        past = batch['past_actions'].to(device, non_blocking=True)
        goal = batch['goal'].to(device, non_blocking=True)
        ctx, past = pad_like_eval(ctx, past, args.pad_prob)

        roll = collect(env, policy, critic, ctx, past, goal, T)
        upd = ppo_update(policy, critic, opt, roll, args)
        if budget_s:
            frac = min(1.0, (time.perf_counter() - t0) / budget_s)
            for g in opt.param_groups:
                g['lr'] = lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * frac))
        else:
            sched.step()
        out_of_time = budget_s > 0 and time.perf_counter() - t0 >= budget_s
        transitions += args.n_envs * T

        disc = args.gamma ** torch.arange(T, device=device, dtype=torch.float32)
        logs = {
            'return': (disc[:, None] * roll['reward']).sum(0).mean().item(),
            'd1': roll['d'][0].mean().item(),
            'dT': roll['d'][-1].mean().item(),
            'std': policy.std().mean().item(),
            **upd,
        }
        if 'violation' in roll:
            logs['viol'] = roll['violation'].mean().item()
        for k, v in logs.items():
            running[k] = running.get(k, 0.0) + v

        if it % args.log_every == 0:
            n = args.log_every
            rate = it / (time.perf_counter() - t0)
            print(f'iter {it:6d}  ' + '  '.join(f'{k} {v / n:.4f}' for k, v in running.items())
                  + f'  {rate:.1f} it/s' + f'  {transitions / (time.perf_counter() - t0):.0f} tr/s  ' + mem_str(), flush=True)
            running = {}

        if it % args.val_every == 0 or it == end or out_of_time:
            val = evaluate(actor, model, val_loader, device, reward,
                           args.max_goal_offset, T, args.val_batches)
            print('  [val] ' + format_val(val), flush=True)
            ckpt(
                actor, stats, args, it, val,
                critic=critic.state_dict(), v_max=critic.v_max, log_std=policy.log_std.detach().cpu(),
                reward=reward.config(), algo='ppo',
                wall_clock_s=time.perf_counter() - t0, transitions=transitions, iters=it,
            )
        if out_of_time:
            break

    if out_of_time:
        word = f'done (time budget {args.time_budget_min:.1f} min, {it} iters)'
    else:
        word = 'done' if end == args.iters else f'stopped at iter {end} (--stop-at),'
    print(f'{word} in {(time.perf_counter() - t0) / 60:.1f} min, '
          f'{transitions / 1e6:.2f}M latent transitions -> {out_dir}')


if __name__ == '__main__':
    main()
