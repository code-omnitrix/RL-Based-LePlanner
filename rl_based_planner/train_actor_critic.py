"""Train a SuperMimic/SHAC-style actor-critic against the frozen LeWM.

The actor maximizes the imagined discounted return plus the critic's bootstrap
at the imagination horizon, by BPTT through the frozen predictor. Imagined
rollouts start from real (context, past blocks, goal) samples drawn from the
cached expert latents. Dataset actions are never used.

All shaping is in the scalar reward (``latent_env.Reward``)::

    r_{t+1} = r_dist(d_{t+1}) - lambda_support * max(0, nll(ctx_t, a_t) - c95)^2

so the support hinge is discounted, bootstrapped and predicted by the critic
like the distance term, instead of acting as a side loss on the actor only.
``--reward`` picks ``r_dist``: ``mse`` (E1), ``charbonnier`` or ``log``.

Defaults: SHAC's EMA target critic (``--target-alpha 0.2``, 0 = off) and
``--chain 1`` (restart from data every update; ``--chain T`` continues ``T``
windows from the previous detached end state, compounding LeWM drift).
``--pad-prob`` replaces a fraction of starts with the deploy-time warm-up
padding (repeated oldest frame, zero past blocks).

E1 (``data/runs/ac_plain_H5``) predates these flags; it is equivalent to
``--reward mse --lambda-support 0 --pad-prob 0 --target-alpha 0``.
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_based_planner.actor_critic import Actor, Critic, imagine, lambda_returns  # noqa: E402
from rl_based_planner.common import (  # noqa: E402
    Checkpointer, critic_vmax,
    mem_str,
    add_common_args, build_loaders, build_reward, evaluate, format_val,
    load_stats, save_checkpoint,
)
from rl_based_planner.latent_env import pad_like_eval  # noqa: E402
from lejepa_control.world_model import load_lewm  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data/runs/actor_critic')
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=3e-4)
    # imagination horizon, in world-model transitions (one = 5 env steps)
    p.add_argument('--imagine-horizon', type=int, default=5)
    p.add_argument('--critic-iters', type=int, default=5)
    # ablation (SuperMimic Fig. 4b/c): optimize the H-step reward sum only
    p.add_argument('--no-critic', action='store_true')
    # SHAC: windows per dataset start (1 = restart from data every update)
    p.add_argument('--chain', type=int, default=1)
    # SHAC: EMA target critic, target <- a*target + (1-a)*critic; 0 = off
    p.add_argument('--target-alpha', type=float, default=0.2)
    # continue from <out>/actor_critic.pt if it exists (weights, optimizers,
    # schedulers, step, wall-clock); older checkpoints without optimizer
    # state resume with fresh Adam moments and a fast-forwarded LR schedule
    p.add_argument('--resume', action='store_true')
    # goal-offset curriculum: training goals <= --curriculum-q blocks for the
    # first --curriculum-steps steps, then <= --max-goal-offset (val always
    # uses --max-goal-offset). 0 = off
    p.add_argument('--curriculum-q', type=int, default=0)
    # critic warmup (0 = off). --critic-warmup N: for the first N steps the
    # actor maximizes the H-step reward sum only (no gamma^H V(s_H) term)
    # while the critic fits as usual. --freeze-actor-steps N: the actor is
    # not updated at all for the first N steps; only the critic fits.
    p.add_argument('--critic-warmup', type=int, default=0)
    p.add_argument('--freeze-actor-steps', type=int, default=0)
    p.add_argument('--curriculum-steps', type=int, default=5000)
    add_common_args(p)
    return p.parse_args(argv)


def stack_states(states):
    """List of ``H+1`` ``(ctx, past)`` -> ``(H+1, B, ...)`` tensors."""
    return (
        torch.stack([c for c, _ in states]),
        torch.stack([p for _, p in states]),
    )


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Checkpointer(out_dir, args.max_goal_offset, args.snapshot_every)

    stats = load_stats(args.latents)
    latent_dim = stats['latent_dim']
    a_mean = torch.tensor(stats['action_mean'])
    a_std = torch.tensor(stats['action_std'])

    model = load_lewm(name=args.wm_name, device=device)  # frozen, eval
    reward = build_reward(args, latent_dim, device)

    # tanh bound on raw actions in [-1, 1], moved into normalized space
    actor = Actor(
        latent_dim=latent_dim,
        action_dim=len(a_mean),
        hidden=args.hidden,
        action_center=(-a_mean / a_std),
        action_scale=(1.0 / a_std),
    ).to(device)
    critic = Critic(
        latent_dim=latent_dim, block_dim=actor.block_dim, hidden=args.hidden,
        v_max=critic_vmax(args, reward),
    ).to(device)
    print(f'critic bound v_max {critic.v_max}')
    print(
        f'actor {sum(p.numel() for p in actor.parameters()) / 1e6:.2f}M  '
        f'critic {sum(p.numel() for p in critic.parameters()) / 1e6:.2f}M'
    )
    # critic used for bootstrapping and lambda-return values: itself, or
    # SHAC's EMA copy
    target = critic
    if args.target_alpha > 0:
        target = copy.deepcopy(critic).requires_grad_(False)
    print(f'chain {args.chain}  target_alpha {args.target_alpha}  '
          f'pad_prob {args.pad_prob}  gamma {args.gamma}  H {args.imagine_horizon}')

    loader, val_loader = build_loaders(args, stats, args.batch_size)
    H = args.imagine_horizon

    # SuperMimic: Adam(0.9, 0.95) for the actor, cosine decay to 0.03x
    opt_actor = torch.optim.Adam(actor.parameters(), lr=args.lr, betas=(0.9, 0.95))
    opt_critic = torch.optim.Adam(critic.parameters(), lr=args.lr)
    scheds = [
        torch.optim.lr_scheduler.CosineAnnealingLR(
            o, T_max=args.steps, eta_min=0.03 * args.lr
        )
        for o in (opt_actor, opt_critic)
    ]
    discount = args.gamma ** torch.arange(H, device=device, dtype=torch.float32)

    step, t0, running, transitions = 0, time.perf_counter(), {}, 0
    val, resumes = {}, []
    last = out_dir / 'actor_critic.pt'
    if args.resume and last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        actor.load_state_dict(state['actor'])
        critic.load_state_dict(state['critic'])
        if target is not critic:
            target.load_state_dict(state.get('target', state['critic']))
        step = state['step']
        transitions = state.get('transitions', 0)
        t0 -= state.get('wall_clock_s', 0.0)
        resumes = state.get('resumes', []) + [step]
        torch.manual_seed(args.train_seed + step)  # don't replay the same draws
        if 'opt_actor' in state:
            opt_actor.load_state_dict(state['opt_actor'])
            opt_critic.load_state_dict(state['opt_critic'])
            for sch, sd in zip(scheds, state['scheds']):
                sch.load_state_dict(sd)
            print(f'resumed full state at step {step}')
        else:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                for sch in scheds:
                    for _ in range(step):
                        sch.step()
            print(f'resumed WEIGHTS ONLY at step {step}: fresh Adam moments, '
                  f'lr fast-forwarded to {scheds[0].get_last_lr()[0]:.2e}')
        best = out_dir / 'actor_critic_best.pt'
        if best.exists():
            ckpt.best = torch.load(best, map_location='cpu', weights_only=False)[
                'val'].get(ckpt.key, float('inf'))
    end = min(args.steps, args.stop_at) if args.stop_at else args.steps
    train_set = loader.dataset
    while step < end:
        for batch in loader:
            want = (args.curriculum_q if args.curriculum_q and step < args.curriculum_steps
                    else args.max_goal_offset)
            if train_set.max_offset != want:  # read per sample (num_workers 0)
                train_set.set_max_offset(want)
                print(f'step {step}: training goals q <= {want}', flush=True)
            if step % args.chain == 0:
                ctx = batch['context'].to(device, non_blocking=True)
                past = batch['past_actions'].to(device, non_blocking=True)
                goal = batch['goal'].to(device, non_blocking=True)
                ctx, past = pad_like_eval(ctx, past, args.pad_prob)
            else:
                # SHAC: continue from where the last window ended
                ctx, past = (x.detach() for x in out['states'][-1])

            # --- actor: maximize imagined return (Eq. 2) -------------------
            frozen = step < args.freeze_actor_steps
            bootstrap = not args.no_critic and step >= args.critic_warmup
            with torch.set_grad_enabled(not frozen):
                out = imagine(model, actor, ctx, past, goal, H, reward)
            rewards = out['rewards']  # (B, H), support hinge included
            ret = (discount * rewards).sum(dim=1)
            if bootstrap:
                # critic weights fixed here; the gradient still flows through
                # V into the imagined terminal state s_H
                target.requires_grad_(False)
                c_H, p_H = out['states'][-1]
                ret = ret + args.gamma**H * target(c_H, p_H, goal)
                if target is critic:
                    critic.requires_grad_(True)
            loss_actor = -ret.mean()

            if frozen:
                grad = torch.zeros(())
            else:
                opt_actor.zero_grad(set_to_none=True)
                loss_actor.backward()
                grad = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                opt_actor.step()

            # --- critic: fit lambda-returns of the imagined rollout (Eq. 3) -
            loss_critic = torch.zeros((), device=device)
            if not args.no_critic:
                cs, ps = stack_states(out['states'])  # (H+1, B, ...)
                cs, ps = cs.detach(), ps.detach()
                goals = goal.unsqueeze(0).expand(H + 1, -1, -1)
                with torch.no_grad():
                    values = target(
                        cs.flatten(0, 1), ps.flatten(0, 1), goals.flatten(0, 1)
                    ).view(H + 1, -1).T  # (B, H+1)
                    targets = lambda_returns(
                        rewards.detach(), values, args.gamma, args.lam
                    )  # (B, H), fixed while the critic is fit
                for _ in range(args.critic_iters):
                    pred = critic(
                        cs[:H].flatten(0, 1), ps[:H].flatten(0, 1),
                        goals[:H].flatten(0, 1),
                    ).view(H, -1).T
                    loss_critic = (pred - targets).pow(2).mean()
                    opt_critic.zero_grad(set_to_none=True)
                    loss_critic.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_critic.step()
                if target is not critic:
                    with torch.no_grad():
                        for pt, pc in zip(target.parameters(), critic.parameters()):
                            pt.lerp_(pc, 1.0 - args.target_alpha)

            for s in scheds:
                s.step()
            transitions += ctx.size(0) * H

            d = out['distances'].detach()
            info = out['info']
            logs = [
                ('return', ret.mean().item()),
                ('d1', d[:, 0].mean().item()),
                ('dH', d[:, -1].mean().item()),
                ('r_dist', info['r_dist'].mean().item()),
            ]
            if 'violation' in info:
                logs += [('pen', info['penalty'].mean().item()),
                         ('viol', info['violation'].mean().item())]
            logs += [('critic', loss_critic.item()), ('grad', grad.item())]
            for k, v in logs:
                running[k] = running.get(k, 0.0) + v

            step += 1
            if step % args.log_every == 0:
                n = args.log_every
                rate = step / (time.perf_counter() - t0)
                print(
                    f'step {step:6d}  '
                    + '  '.join(f'{k} {v / n:.4f}' for k, v in running.items())
                    + f'  {rate:.1f} it/s' + f'  {transitions / (time.perf_counter() - t0):.0f} tr/s  ' + mem_str(),
                    flush=True,
                )
                running = {}

            if step % args.val_every == 0 or step == end:
                val = evaluate(actor, model, val_loader, device, reward,
                               args.max_goal_offset, H, args.val_batches)
                print('  [val] ' + format_val(val), flush=True)
                ckpt(
                    actor, stats, args, step, val,
                    critic=critic.state_dict(), v_max=critic.v_max,
                    target=target.state_dict(),
                    reward=reward.config(),
                    algo='shac',
                    wall_clock_s=time.perf_counter() - t0,
                    transitions=transitions,
                    opt_actor=opt_actor.state_dict(),
                    opt_critic=opt_critic.state_dict(),
                    scheds=[sch.state_dict() for sch in scheds],
                    resumes=resumes,
                )

            if step >= end:
                break

    word = 'done' if step >= args.steps else f'stopped at step {step} (--stop-at),'
    print(f'{word} in {(time.perf_counter() - t0) / 60:.1f} min, '
          f'{transitions / 1e6:.2f}M imagined transitions -> {out_dir}')


if __name__ == '__main__':
    main()
