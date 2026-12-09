"""Checks on the SuperMimic-style actor-critic, on a tiny stand-in for LeWM.

No checkpoint, no GPU. Covers the things that would silently corrupt training:
rollout alignment, where gradients go, the lambda-return recursion, and the
contract ``ControllerSolver`` relies on.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lejepa_control_2' / 'scripts'))

from rl_based_planner.actor_critic import (  # noqa: E402
    Actor, Critic, imagine, lambda_returns, load_actor,
)
from lejepa_control.rollout import goal_distance, rollout_plan  # noqa: E402
from test_planner import ToyWorldModel  # noqa: E402

D, N, A, B, H = 192, 3, 10, 4, 5
A_MEAN = torch.tensor([-0.00781276, 0.00686056])
A_STD = torch.tensor([0.20824118, 0.20649128])


def frozen_model():
    return ToyWorldModel().requires_grad_(False)


def make_actor(**kw):
    torch.manual_seed(0)
    return Actor(latent_dim=D, hidden=64, action_center=-A_MEAN / A_STD,
                 action_scale=1.0 / A_STD, **kw)


def make_batch(seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, N, D, generator=g),
            torch.randn(B, N - 1, A, generator=g) * 0.3,
            torch.randn(B, D, generator=g))


class FixedPlanActor(Actor):
    """Emits a preset plan block by block, ignoring its inputs."""

    def __init__(self, plan):
        super().__init__(latent_dim=D, hidden=8)
        self.plan, self.t = plan, 0

    def act(self, ctx, past, goal):
        a = self.plan[:, self.t]
        self.t += 1
        return a


def test_imagine_matches_rollout_plan():
    """A policy that emits a fixed plan must reproduce ``rollout_plan``."""
    model = frozen_model()
    ctx, past, goal = make_batch()
    plan = torch.randn(B, H, A)
    out = imagine(model, FixedPlanActor(plan), ctx, past, goal, H)
    ref = rollout_plan(model, ctx, past, plan)
    assert torch.allclose(out['distances'], goal_distance(ref, goal), atol=1e-6)
    assert torch.equal(out['actions'], plan)
    # states[t] is the window *before* block t; the last one follows block H
    assert len(out['states']) == H + 1
    assert torch.equal(out['states'][0][0], ctx)
    assert torch.allclose(out['states'][-1][0][:, -1], ref[:, -1], atol=1e-6)


def test_gradients_reach_actor_not_world_model_or_frozen_critic():
    model, actor = frozen_model(), make_actor()
    critic = Critic(latent_dim=D, block_dim=A, hidden=64)
    ctx, past, goal = make_batch()
    out = imagine(model, actor, ctx, past, goal, H)
    critic.requires_grad_(False)
    c_H, p_H = out['states'][-1]
    ret = -out['distances'].sum(1) + critic(c_H, p_H, goal)
    ret.mean().backward()
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in critic.parameters())
    assert all(p.grad is not None and p.grad.abs().sum() > 0
               for p in actor.parameters() if p.requires_grad)


def test_critic_bootstrap_gradient_reaches_first_action():
    """V(s_H) alone must send gradient back to block 0 through the predictor;
    a stray detach would make the bootstrap a constant to the actor."""
    model = frozen_model()
    critic = Critic(latent_dim=D, block_dim=A, hidden=64).requires_grad_(False)
    ctx, past, goal = make_batch()
    plan = torch.randn(B, H, A, requires_grad=True)
    out = imagine(model, FixedPlanActor(plan), ctx, past, goal, H)
    c_H, p_H = out['states'][-1]
    critic(c_H, p_H, goal).sum().backward()
    assert plan.grad[:, 0].abs().sum() > 0


def test_lambda_returns_hand_computed():
    r = torch.tensor([[1.0, 2.0]])
    v = torch.tensor([[0.0, 10.0, 100.0]])
    g = 0.5
    # lam=0: one-step TD targets
    assert torch.allclose(lambda_returns(r, v, g, 0.0),
                          torch.tensor([[1 + g * 10, 2 + g * 100]]))
    # lam=1: discounted reward sum bootstrapped only at H
    assert torch.allclose(lambda_returns(r, v, g, 1.0),
                          torch.tensor([[1 + g * 2 + g * g * 100, 2 + g * 100]]))


def test_solver_contract_and_action_bounds():
    model, actor = frozen_model(), make_actor()
    ctx, past, goal = make_batch()
    out = actor(model, ctx, past, goal)
    assert out['plans'][-1].shape == (B, actor.horizon, A)
    assert out['distances'][-1].shape == (B, actor.horizon)
    raw = out['plans'][-1].unflatten(-1, (5, 2)) * A_STD + A_MEAN
    assert raw.abs().max() <= 1.0 + 1e-5
    for attr in ('num_context', 'frameskip', 'action_dim', 'refinements'):
        assert hasattr(actor, attr)


def test_checkpoint_roundtrip(tmp_path):
    actor = make_actor()
    path = tmp_path / 'actor_critic.pt'
    torch.save({'actor': actor.state_dict(), 'args': {'hidden': 64},
                'latent_dim': D, 'action_mean': A_MEAN.tolist(),
                'action_std': A_STD.tolist()}, path)
    loaded, _ = load_actor(path, device='cpu', horizon=3)
    ctx, past, goal = make_batch()
    assert loaded.horizon == 3
    assert torch.allclose(loaded.act(ctx, past, goal), actor.act(ctx, past, goal))
