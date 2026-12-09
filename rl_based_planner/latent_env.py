"""Vectorized latent environment over a frozen LeWM, and the shared reward.

Both learners step the *same* object: SHAC (``train_actor_critic.py``) keeps
the autograd graph through ``LatentEnv.step`` and backpropagates through it;
PPO (``train_ppo.py``) calls it under ``torch.no_grad`` and treats it as a
black-box simulator. Only the gradient path differs, so a SHAC-vs-PPO
comparison is a comparison of learners, not of environments or rewards.

Reward, per transition ``t -> t+1`` (block ``a_t`` proposed at window
``ctx_t``)::

    r_{t+1} = r_dist(d_{t+1}) - lambda_support * max(0, nll(ctx_t, a_t) - c95)^2

with ``d = ||z - z_G||^2 / D`` and ``r_dist`` one of

* ``mse``:          ``-d``                               (E1)
* ``charbonnier``:  ``-(sqrt(d + delta^2) - delta)``     (~ -d/2delta near 0, ~ -sqrt(d) far)
* ``log``:          ``-log(d + eps)``

The support hinge is *inside* the scalar reward, so staying in-distribution is
part of the return the critic predicts, not a side loss on the actor.
"""

import torch

from lejepa_control.losses import BehaviorDensity
from lejepa_control.rollout import goal_distance

REWARDS = ('mse', 'charbonnier', 'log')


def distance_reward(d, kind='mse', charb_delta=0.05, log_eps=0.02):
    """Elementwise ``r_dist(d)``; ``d`` is the per-dim squared latent distance."""
    if kind == 'mse':
        return -d
    if kind == 'charbonnier':
        return -(torch.sqrt(d + charb_delta**2) - charb_delta)
    if kind == 'log':
        return -torch.log(d + log_eps)
    raise ValueError(f'unknown reward {kind!r}, expected one of {REWARDS}')


class Reward:
    """``r(d_{t+1}, ctx_t, a_t)``, shared by SHAC and PPO.

    ``density`` may be given with ``lambda_support == 0``: the violation rate
    is then still measured (and logged), it just costs nothing. A violation
    rate reading exactly 0.000 therefore means "no density loaded", never
    "constraint satisfied".
    """

    def __init__(self, kind='mse', charb_delta=0.05, log_eps=0.02,
                 density=None, c95=None, lambda_support=0.0):
        if kind not in REWARDS:
            raise ValueError(f'unknown reward {kind!r}, expected one of {REWARDS}')
        if lambda_support > 0 and density is None:
            raise ValueError('lambda_support > 0 needs a density model')
        self.kind = kind
        self.charb_delta = charb_delta
        self.log_eps = log_eps
        self.density = density
        self.c95 = c95
        self.lambda_support = lambda_support

    def max_reward(self):
        """Upper bound on any single ``r``: the support penalty is <= 0 and
        ``r_dist`` is maximal at ``d = 0``."""
        return float(distance_reward(torch.zeros(()), self.kind,
                                     self.charb_delta, self.log_eps))

    def config(self):
        return {'reward': self.kind, 'charb_delta': self.charb_delta,
                'log_eps': self.log_eps, 'lambda_support': self.lambda_support,
                'c95': self.c95}

    def __call__(self, d_next, ctx, action):
        """Returns ``(r, info)``; ``r`` and every info entry are ``(B,)``."""
        r_dist = distance_reward(d_next, self.kind, self.charb_delta, self.log_eps)
        info = {'d': d_next, 'r_dist': r_dist}
        if self.density is None:
            return r_dist, info
        if self.lambda_support > 0:
            score = self.density.nll_per_dim(ctx, action)
            pen = self.lambda_support * (score - self.c95).clamp(min=0).pow(2)
            r = r_dist - pen
        else:
            with torch.no_grad():  # measured, not optimized
                score = self.density.nll_per_dim(ctx, action)
            pen = torch.zeros_like(score)
            r = r_dist
        info['penalty'] = pen
        info['violation'] = (score > self.c95).float()
        return r, info


def load_density(path, latent_dim, device):
    """Frozen ``BehaviorDensity`` and its calibrated ``c95``."""
    ckpt = torch.load(path, map_location=device)
    density = BehaviorDensity(
        latent_dim=latent_dim,
        block_dim=ckpt.get('block_dim', 10),
        components=ckpt['components'],
    ).to(device)
    density.load_state_dict(ckpt['state_dict'])
    density.eval().requires_grad_(False)
    return density, float(ckpt['c95'])


def pad_like_eval(ctx, past, prob, generator=None):
    """Randomly reproduce the deploy-time warm-up padding.

    At the ``k``-th replan of an episode (``k < N-1``) ``ControllerSolver``
    sees only ``k+1`` real frames: the oldest is repeated to fill the window
    and the missing past blocks are zero (in normalized space). With
    probability ``prob`` per sample, pick ``m`` uniformly in ``1..N-1``
    missing frames and overwrite the first ``m`` frames with frame ``m`` and
    the first ``m`` blocks with zeros. ``m = N-1`` is exactly the t=0 state.
    """
    if prob <= 0:
        return ctx, past
    B, N = ctx.shape[:2]
    dev = ctx.device
    hit = torch.rand(B, device=dev, generator=generator) < prob
    m = torch.randint(1, N, (B,), device=dev, generator=generator)
    m = torch.where(hit, m, torch.zeros_like(m))  # 0 = untouched
    idx = torch.arange(N, device=dev)
    # frame j <- frame max(j, m)
    src = torch.maximum(idx.unsqueeze(0), m.unsqueeze(1))  # (B, N)
    ctx = ctx.gather(1, src.unsqueeze(-1).expand(-1, -1, ctx.size(-1)))
    keep = (idx[: N - 1].unsqueeze(0) >= m.unsqueeze(1)).to(past.dtype)
    past = past * keep.unsqueeze(-1)
    return ctx, past


def pad_full(ctx, past):
    """The t=0 deploy state: newest frame repeated, all past blocks zero."""
    N = ctx.size(1)
    return ctx[:, -1:].expand(-1, N, -1).contiguous(), torch.zeros_like(past)


class LatentEnv:
    """Batched goal-reaching env whose dynamics are the frozen LeWM predictor.

    Observation ``(ctx, past)``: the last ``N`` latents and the ``N-1`` blocks
    between them (the goal is fixed per episode and passed alongside). One
    ``step`` = one action block = one predictor call = 5 env steps.

    Alignment follows ``rollout.rollout_plan`` exactly (block ``k`` leaves
    frame ``k``, the action encoder runs over the whole block sequence each
    step), so a fixed plan stepped through here reproduces it. No graph is
    cut: wrap calls in ``torch.no_grad`` for PPO.
    """

    def __init__(self, model, reward=None):
        self.model = model
        self.reward = reward if reward is not None else Reward('mse')
        self.window = model.predictor.num_frames

    def reset(self, ctx, past, goal):
        self.N = ctx.size(1)
        self.frames = list(ctx.unbind(dim=1))
        self.blocks = list(past.unbind(dim=1))
        self.goal = goal
        return self.obs()

    def obs(self):
        N = self.N
        return (torch.stack(self.frames[-N:], dim=1),
                torch.stack(self.blocks[-(N - 1):], dim=1))

    def step(self, action):
        """``(B, A)`` normalized block -> ``(obs, reward (B,), info)``."""
        ctx, _ = self.obs()
        self.blocks.append(action)
        act_emb = self.model.action_encoder(torch.stack(self.blocks, dim=1))
        emb_win = torch.stack(self.frames[-self.window:], dim=1)
        z = self.model.predict(emb_win, act_emb[:, -emb_win.size(1):])[:, -1]
        self.frames.append(z)
        d = goal_distance(z.unsqueeze(1), self.goal)[:, 0]
        r, info = self.reward(d, ctx, action)
        return self.obs(), r, info

    def predicted(self):
        """``(B, T, D)`` latents produced so far (excludes the reset context)."""
        return torch.stack(self.frames[self.N:], dim=1)
