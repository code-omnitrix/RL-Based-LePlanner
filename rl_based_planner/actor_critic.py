"""SuperMimic-style actor-critic over the frozen LeWM (arXiv:2610.28480, sec 3.3).

Instead of refining an open-loop plan, a reactive policy picks one action block
per step *inside* the imagined rollout, so it sees the predicted consequence of
its last block before choosing the next. The objective is the plain RL return:

    J = sum_{t<H} gamma^t r_{t+1} + gamma^H V(s_H, g)

with the reward from ``latent_env.Reward`` (E1: ``r_{t+1} = -d(z_{t+1}, z_G)``;
also concave distance terms and an in-reward support hinge).

maximized by backpropagation through time through the frozen predictor. The
critic V bootstraps the return beyond the imagination horizon and is fit to
lambda-returns over the imagined transitions (SuperMimic Eq. 3). There is no
termination head (LeWM has none), so the survival weight is constant 1.

A state ``s`` is what the policy sees: the last N latents, the N-1 action blocks
between them, and the goal latent — the same inputs the controller gets.
"""

import torch
from torch import nn

from lejepa_control.rollout import goal_distance
from rl_based_planner.latent_env import LatentEnv


def _mlp(in_dim, hidden, out_dim):
    # input LayerNorm: latents and normalized action blocks live on different
    # scales, and BPTT through the predictor is sensitive to input scale
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hidden),
        nn.ELU(),
        nn.Linear(hidden, hidden),
        nn.ELU(),
        nn.Linear(hidden, out_dim),
    )


def _features(ctx, past, goal):
    return torch.cat([ctx.flatten(1), past.flatten(1), goal], dim=-1)


class Actor(nn.Module):
    """Deterministic policy ``a_t = pi(s_t, g)`` emitting one bounded block.

    Also exposes the attributes and ``forward(model, ctx, past, goal)`` contract
    of ``IterativeController``, so ``ControllerSolver`` can drive it unchanged:
    at deploy time ``forward`` imagines ``horizon`` blocks closed-loop and
    returns them as the plan. Under ``receding_horizon=1`` only the first block
    is ever executed.
    """

    def __init__(
        self,
        latent_dim=192,
        action_dim=2,
        frameskip=5,
        num_context=3,
        hidden=512,
        horizon=5,
        action_center=0.0,
        action_scale=1.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.frameskip = frameskip
        self.num_context = num_context
        self.block_dim = frameskip * action_dim
        self.horizon = horizon  # plan length emitted at deploy time
        self.refinements = 0  # ControllerSolver reads/writes this; unused

        in_dim = (num_context + 1) * latent_dim + (num_context - 1) * self.block_dim
        self.net = _mlp(in_dim, hidden, self.block_dim)

        center = torch.as_tensor(action_center).float().expand(action_dim)
        scale = torch.as_tensor(action_scale).float().expand(action_dim)
        self.register_buffer('action_center', center.clone())
        self.register_buffer('action_scale', scale.clone())

    def raw(self, ctx, past, goal):
        """Pre-squash output ``(B, A)``; PPO's Gaussian mean."""
        return self.net(_features(ctx, past, goal))

    def squash(self, raw):
        """``tanh`` to raw [-1, 1] actions, then into normalized space."""
        raw = raw.unflatten(-1, (self.frameskip, self.action_dim))
        return (self.action_center + self.action_scale * torch.tanh(raw)).flatten(-2)

    def act(self, ctx, past, goal):
        """``(B, N, D), (B, N-1, A), (B, D) -> (B, A)`` normalized block."""
        return self.squash(self.raw(ctx, past, goal))

    def forward(self, model, ctx, past, goal):
        if getattr(self, 'direct', False):
            # deploy path: block 1 depends only on (ctx, past, goal), so skip
            # the world model entirely; no imagined distance is available
            a = self.act(ctx, past, goal).unsqueeze(1)
            nan = torch.full(a.shape[:2], float('nan'), device=a.device)
            return {'plans': [a], 'distances': [nan]}
        out = imagine(model, self, ctx, past, goal, self.horizon)
        return {'plans': [out['actions']], 'distances': [out['distances']]}


class Critic(nn.Module):
    """``V(s, g)``: discounted return from state ``s`` onward.

    ``v_max``: an upper bound on any discounted return, ``r_max / (1 - gamma)``
    (``latent_env.Reward.max_reward``). When given, ``V = v_max - softplus(raw)``
    can never exceed it. Without the bound, ``ac_charb_H5`` diverged at ~16.6k
    steps: the actor's gradient through ``V(s_H)`` steered into states where the
    critic over-extrapolated, the lambda-return targets bootstrapped from those
    values, and V grew past +1e5 although every reward was <= 0.
    """

    def __init__(self, latent_dim=192, block_dim=10, num_context=3, hidden=512,
                 v_max=None):
        super().__init__()
        in_dim = (num_context + 1) * latent_dim + (num_context - 1) * block_dim
        self.net = _mlp(in_dim, hidden, 1)
        self.v_max = v_max

    def forward(self, ctx, past, goal):
        raw = self.net(_features(ctx, past, goal)).squeeze(-1)
        if self.v_max is None:
            return raw
        return self.v_max - nn.functional.softplus(raw)


def imagine(model, actor, ctx, past, goal, horizon, reward=None):
    """Roll the policy through the frozen predictor, keeping the graph.

    A thin loop over :class:`LatentEnv` (the same env PPO steps), so
    alignment follows ``rollout.rollout_plan`` exactly and a policy that
    emits a fixed plan reproduces it.

    Returns a dict with ``actions`` ``(B, H, A)``, ``distances`` ``(B, H)``
    (``d`` of each imagined next latent to the goal), ``rewards`` ``(B, H)``
    (``reward`` applied per step; default ``-d``), ``info``: per-step reward
    terms stacked to ``(B, H)``, and ``states``: the ``H+1`` policy inputs
    ``(ctx, past)`` seen at steps ``0..H``.
    """
    env = LatentEnv(model, reward)
    states = [env.reset(ctx, past, goal)]
    actions, rewards, infos = [], [], []
    for _ in range(horizon):
        a = actor.act(*states[-1], goal)
        obs, r, info = env.step(a)
        states.append(obs)
        actions.append(a)
        rewards.append(r)
        infos.append(info)
    info = {k: torch.stack([i[k] for i in infos], dim=1) for k in infos[0]}
    return {
        'actions': torch.stack(actions, dim=1),
        'distances': goal_distance(env.predicted(), goal),
        'rewards': torch.stack(rewards, dim=1),
        'info': info,
        'states': states,
    }


def lambda_returns(rewards, values, gamma, lam):
    """SuperMimic Eq. 3 with no termination: targets for ``V(s_0..s_{H-1})``.

    Args:
        rewards: ``(B, H)``, ``rewards[:, t] = r_{t+1}``.
        values: ``(B, H+1)``, ``V(s_0..s_H)``, already detached.
    """
    R = values[:, -1]
    out = []
    for t in reversed(range(rewards.size(1))):
        R = rewards[:, t] + gamma * ((1 - lam) * values[:, t + 1] + lam * R)
        out.append(R)
    return torch.stack(out[::-1], dim=1)


def load_actor(path, device='cuda', horizon=5):
    """Rebuild the actor from a ``train_actor_critic.py`` or ``train_ppo.py``
    checkpoint (PPO saves the deterministic mean policy under ``actor``)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    saved = ckpt['args']
    a_mean = torch.tensor(ckpt['action_mean'])
    a_std = torch.tensor(ckpt['action_std'])
    actor = Actor(
        latent_dim=ckpt['latent_dim'],
        action_dim=len(a_mean),
        hidden=saved['hidden'],
        horizon=horizon,
        action_center=(-a_mean / a_std),
        action_scale=(1.0 / a_std),
    )
    actor.load_state_dict(ckpt['actor'])
    return actor.to(device).eval(), ckpt
