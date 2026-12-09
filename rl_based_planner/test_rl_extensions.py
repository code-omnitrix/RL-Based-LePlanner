"""Checks on the reward, support-in-reward, padding, latent env, validation
and PPO pieces, on the tiny LeWM stand-in. No checkpoint, no GPU.
"""

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'lejepa_control_2' / 'scripts'))

from rl_based_planner.actor_critic import Actor, Critic, imagine, load_actor  # noqa: E402
from rl_based_planner.common import evaluate, q_buckets, save_checkpoint  # noqa: E402
from rl_based_planner.latent_env import (  # noqa: E402
    LatentEnv, Reward, distance_reward, pad_full, pad_like_eval,
)
from rl_based_planner import train_actor_critic, train_ppo  # noqa: E402
from lejepa_control.losses import BehaviorDensity  # noqa: E402
from lejepa_control.rollout import goal_distance, rollout_plan  # noqa: E402
from test_planner import ToyWorldModel  # noqa: E402

D, N, A, B, H = 192, 3, 10, 6, 5
A_MEAN = torch.tensor([-0.00781276, 0.00686056])
A_STD = torch.tensor([0.20824118, 0.20649128])


def frozen_model():
    return ToyWorldModel().requires_grad_(False)


def make_actor():
    torch.manual_seed(0)
    return Actor(latent_dim=D, hidden=64, action_center=-A_MEAN / A_STD,
                 action_scale=1.0 / A_STD)


def make_batch(seed=1, b=B):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(b, N, D, generator=g),
            torch.randn(b, N - 1, A, generator=g) * 0.3,
            torch.randn(b, D, generator=g))


def make_density_reward(lam, ctx, kind='mse', actions=None, c95=None):
    torch.manual_seed(3)
    density = BehaviorDensity(latent_dim=D, block_dim=A, components=4)
    density.eval().requires_grad_(False)
    if c95 is None:
        # threshold at the median score of the blocks the test will score:
        # about half violate
        if actions is None:
            actions = torch.randn(ctx.size(0), A)
        with torch.no_grad():
            c95 = density.nll_per_dim(ctx, actions).median().item()
    return Reward(kind, density=density, c95=c95, lambda_support=lam), density, c95


# --- reward -------------------------------------------------------------

def test_distance_rewards_hand_values():
    d = torch.tensor([0.0, 0.0075, 1.0])
    assert torch.allclose(distance_reward(d, 'mse'), -d)
    # sqrt(0.0075 + 0.0025) = 0.1 -> -(0.1 - 0.05)
    assert torch.allclose(distance_reward(d, 'charbonnier', charb_delta=0.05),
                          torch.tensor([0.0, -0.05, -(math.sqrt(1.0025) - 0.05)]))
    assert torch.allclose(distance_reward(d, 'log', log_eps=0.02),
                          -torch.log(d + 0.02))
    with pytest.raises(ValueError):
        distance_reward(d, 'huber')


@pytest.mark.parametrize('kind', ['mse', 'charbonnier', 'log'])
def test_distance_rewards_decrease_in_d(kind):
    d = torch.linspace(0, 2, 50)
    r = distance_reward(d, kind)
    assert (r[1:] < r[:-1]).all()


def test_concave_rewards_value_landing_more_than_mse():
    """The E1 diagnosis: going 0.063 -> 0.024 at the end must be worth more,
    relative to an early detour 0.54 -> 0.97, under the concave rewards."""
    def gain(kind):
        land = distance_reward(torch.tensor(0.024), kind) - distance_reward(torch.tensor(0.063), kind)
        detour = distance_reward(torch.tensor(0.54), kind) - distance_reward(torch.tensor(0.97), kind)
        return (land / detour).item()
    assert gain('charbonnier') > 2 * gain('mse')
    assert gain('log') > 2 * gain('mse')


def test_support_hinge_is_inside_reward():
    ctx, _, _ = make_batch()
    lam = 0.5
    a = torch.randn(B, A, requires_grad=True)
    reward, density, c95 = make_density_reward(lam, ctx, actions=a.detach())
    d = torch.rand(B)
    r, info = reward(d, ctx, a)
    score = density.nll_per_dim(ctx, a)
    expected = -d - lam * (score - c95).clamp(min=0).pow(2)
    assert torch.allclose(r, expected)
    assert torch.equal(info['violation'], (score > c95).float())
    assert 0 < info['violation'].mean() < 1
    # the hinge sends gradient to violating actions only
    r.sum().backward()
    viol = info['violation'].bool()
    assert a.grad[viol].abs().sum() > 0
    assert a.grad[~viol].abs().sum() == 0


def test_zero_lambda_still_measures_violations_without_cost():
    ctx, _, _ = make_batch()
    a = torch.randn(B, A)
    reward, _, _ = make_density_reward(0.0, ctx, actions=a)
    d = torch.rand(B)
    r, info = reward(d, ctx, a)
    assert torch.equal(r, -d)
    assert 'violation' in info and info['violation'].sum() > 0
    assert info['penalty'].abs().sum() == 0


def test_lambda_without_density_fails_loudly():
    with pytest.raises(ValueError):
        Reward('mse', lambda_support=0.1)


# --- padding --------------------------------------------------------------

def solver_padding(ctx, past, real_frames):
    """What ``ControllerSolver.solve`` builds from ``real_frames`` frames."""
    c = ctx[:, -real_frames:]
    c = torch.cat([c[:, :1].expand(-1, N - real_frames, -1), c], dim=1)
    p = past[:, N - real_frames:]
    p = torch.cat([p.new_zeros(p.size(0), N - real_frames, A), p], dim=1)
    return c, p


def test_pad_full_is_the_t0_deploy_state():
    ctx, past, _ = make_batch()
    c, p = pad_full(ctx, past)
    c_ref, p_ref = solver_padding(ctx, past, 1)
    assert torch.equal(c, c_ref) and torch.equal(p, p_ref)


def test_pad_like_eval_only_produces_deploy_states():
    ctx, past, _ = make_batch(b=400)
    g = torch.Generator().manual_seed(0)
    c, p = pad_like_eval(ctx, past, 0.5, generator=g)
    seen = {0: 0, 1: 0, 2: 0}
    for i in range(ctx.size(0)):
        for missing in (0, 1, 2):
            cr, pr = solver_padding(ctx[i:i + 1], past[i:i + 1], N - missing)
            if torch.equal(c[i:i + 1], cr) and torch.equal(p[i:i + 1], pr):
                seen[missing] += 1
                break
        else:
            raise AssertionError(f'sample {i} is not a deploy-time state')
    assert 150 < seen[0] < 250 and seen[1] > 50 and seen[2] > 50
    c0, p0 = pad_like_eval(ctx, past, 0.0)
    assert c0 is ctx and p0 is past


# --- env / imagine ----------------------------------------------------------

def test_env_matches_rollout_plan_and_reports_reward():
    model = frozen_model()
    ctx, past, goal = make_batch()
    reward, _, _ = make_density_reward(0.2, ctx, kind='charbonnier')
    plan = torch.randn(B, H, A)
    env = LatentEnv(model, reward)
    obs = env.reset(ctx, past, goal)
    rs = []
    for t in range(H):
        c_t = obs[0]
        obs, r, info = env.step(plan[:, t])
        r_ref, _ = reward(info['d'], c_t, plan[:, t])
        assert torch.allclose(r, r_ref)
        rs.append(r)
    ref = rollout_plan(model, ctx, past, plan)
    assert torch.allclose(env.predicted(), ref, atol=1e-6)
    assert torch.allclose(goal_distance(ref, goal)[:, -1], info['d'], atol=1e-6)


def test_imagine_default_reward_is_e1():
    model, actor = frozen_model(), make_actor()
    ctx, past, goal = make_batch()
    out = imagine(model, actor, ctx, past, goal, H)
    assert torch.allclose(out['rewards'], -out['distances'])


def test_support_reward_gradient_reaches_actor_through_bptt():
    model, actor = frozen_model(), make_actor()
    ctx, past, goal = make_batch()
    # threshold below every score: every block violates
    reward, _, _ = make_density_reward(1.0, ctx, c95=-1e3)
    out = imagine(model, actor, ctx, past, goal, H, reward)
    # only the support term: zero the distance part
    pen = (out['rewards'] - out['info']['r_dist']).sum()
    assert pen < 0
    pen.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0
               for p in actor.parameters() if p.requires_grad)
    assert all(p.grad is None for p in model.parameters())


# --- validation -------------------------------------------------------------

def test_evaluate_breaks_out_q_and_violation():
    model, actor = frozen_model(), make_actor()
    ctx, past, goal = make_batch(b=60)
    reward, _, _ = make_density_reward(0.0, ctx)
    qmax = 8
    q = torch.arange(60) % qmax + 1
    loader = [{'context': ctx, 'past_actions': past, 'goal': goal, 'goal_offset': q}]
    val = evaluate(actor, model, loader, 'cpu', reward, qmax, H)
    assert q_buckets(qmax) == [1, 5, 8]
    for k in ('d1', 'dH', 'arr', 'arr_q1', 'arr_q5', 'arr_q8', 'arr_qmax_pad',
              'viol1', 'viol', 'viol1_pad'):
        assert k in val and math.isfinite(val[k]), k
    # arr_q1 is d after block 1 over the q=1 samples, rolled max(H, qmax) blocks
    d = imagine(model, actor, ctx, past, goal, qmax)['distances']
    assert math.isclose(val['arr_q1'], d[q == 1, 0].mean().item(), rel_tol=1e-5)
    assert math.isclose(val['arr_q8'], d[q == 8, 7].mean().item(), rel_tol=1e-5)
    assert actor.training


def test_evaluate_without_density_reports_nan_not_zero():
    model, actor = frozen_model(), make_actor()
    ctx, past, goal = make_batch()
    loader = [{'context': ctx, 'past_actions': past, 'goal': goal,
               'goal_offset': torch.full((B,), 5)}]
    val = evaluate(actor, model, loader, 'cpu', Reward('mse'), 5, H)
    assert math.isnan(val['viol1'])


# --- trainer defaults ------------------------------------------------------

def test_shac_defaults():
    args = train_actor_critic.parse_args([])
    assert args.chain == 1 and args.target_alpha == 0.2
    assert args.reward == 'mse' and args.pad_prob == 0.1
    assert args.charb_delta == 0.05 and args.log_eps == 0.02


# --- PPO -------------------------------------------------------------------

def test_gae_hand_computed():
    r = torch.tensor([[1.0], [2.0]])
    v = torch.tensor([[0.5], [10.0], [100.0]])
    g = 0.5
    adv, ret = train_ppo.gae(r, v, g, 1.0)
    # lam=1: discounted return bootstrapped at T, minus V
    assert torch.allclose(ret, torch.tensor([[1 + g * 2 + g * g * 100], [2 + g * 100]]))
    adv0, _ = train_ppo.gae(r, v, g, 0.0)
    assert torch.allclose(adv0, torch.tensor([[1 + g * 10 - 0.5], [2 + g * 100 - 10]]))


def test_ppo_iteration_and_checkpoint_roundtrip(tmp_path):
    model, actor = frozen_model(), make_actor()
    policy = train_ppo.GaussianPolicy(actor, -1.0)
    critic = Critic(latent_dim=D, block_dim=A, hidden=64)
    ctx, past, goal = make_batch(b=32)
    reward, _, _ = make_density_reward(0.05, ctx, kind='log')
    env = LatentEnv(model, reward)
    args = train_ppo.parse_args([])
    args.minibatches = 2
    roll = train_ppo.collect(env, policy, critic, ctx, past, goal, 4)
    assert roll['reward'].shape == (4, 32) and roll['value'].shape == (5, 32)
    assert 'violation' in roll
    # sampled actions respect the actor's tanh bound
    raw = actor.squash(roll['u']).unflatten(-1, (5, 2)) * A_STD + A_MEAN
    assert raw.abs().max() <= 1 + 1e-5
    before = [p.detach().clone() for p in policy.parameters()]
    opt = torch.optim.Adam(list(policy.parameters()) + list(critic.parameters()), 1e-3)
    stats = train_ppo.ppo_update(policy, critic, opt, roll, args)
    assert all(math.isfinite(v) for v in stats.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters()))
    # a single on-policy minibatch is scored before its step: ratio is 1
    args.epochs = args.minibatches = 1
    roll = train_ppo.collect(env, policy, critic, ctx, past, goal, 4)
    stats = train_ppo.ppo_update(policy, critic, opt, roll, args)
    assert abs(stats['kl']) < 1e-5 and stats['clipfrac'] == 0

    stats_json = {'latent_dim': D, 'action_mean': A_MEAN.tolist(),
                  'action_std': A_STD.tolist()}
    args.hidden = 64
    path = tmp_path / 'actor_critic.pt'
    save_checkpoint(path, actor, stats_json, args, 1, {}, algo='ppo',
                    log_std=policy.log_std.detach())
    loaded, ckpt = load_actor(path, device='cpu', horizon=5)
    assert ckpt['algo'] == 'ppo'
    assert torch.allclose(loaded.act(ctx, past, goal),
                          actor.squash(actor.raw(ctx, past, goal)), atol=1e-6)



def test_ppo_min_std_floor_and_kl_early_stop():
    model, actor = frozen_model(), make_actor()
    # std floor: log_std far below log(0.1) is clamped, above it untouched
    policy = train_ppo.GaussianPolicy(actor, -5.0, min_std=0.1)
    assert torch.allclose(policy.std(), torch.full((actor.block_dim,), 0.1))
    ctx, past, goal = make_batch(b=32)
    assert torch.allclose(policy.dist(ctx, past, goal).stddev,
                          torch.full((32, actor.block_dim), 0.1))
    assert torch.allclose(train_ppo.GaussianPolicy(actor, -1.0, min_std=0.1).std(),
                          torch.full((actor.block_dim,), math.exp(-1.0)))
    assert train_ppo.GaussianPolicy(actor, -5.0).std().max() < 0.01  # off by default

    critic = Critic(latent_dim=D, block_dim=A, hidden=64)
    reward, _, _ = make_density_reward(0.05, ctx, kind='log')
    env = LatentEnv(model, reward)
    args = train_ppo.parse_args(['--min-std', '0.1'])
    assert args.target_kl == 0.0 and args.min_std == 0.1
    args.epochs, args.minibatches = 4, 2
    opt = torch.optim.Adam(list(policy.parameters()) + list(critic.parameters()), 5e-2)
    # no KL target: every scheduled minibatch steps
    roll = train_ppo.collect(env, policy, critic, ctx, past, goal, 4)
    assert train_ppo.ppo_update(policy, critic, opt, roll, args)['updates'] == 1.0
    # fresh policy: the first minibatch is on-policy (KL ~ 0, float noise
    # only) and steps; an lr of 1.0 then moves the policy far past
    # 1.5 * target_kl, so the second minibatch is refused and epochs stop
    policy = train_ppo.GaussianPolicy(make_actor(), -1.0, min_std=0.1)
    opt = torch.optim.Adam(policy.parameters(), 1.0)
    args.target_kl = 0.01
    roll = train_ppo.collect(env, policy, critic, ctx, past, goal, 4)
    stats = train_ppo.ppo_update(policy, critic, opt, roll, args)
    assert stats['updates'] == 1 / 8
    assert all(math.isfinite(v) for v in stats.values())


E1 = ROOT / 'data' / 'runs' / 'ac_plain_H5' / 'actor_critic.pt'


@pytest.mark.skipif(not E1.exists(), reason='E1 checkpoint not fetched')
def test_e1_checkpoint_still_loads():
    actor, ckpt = load_actor(E1, device='cpu', horizon=5)
    assert ckpt['step'] == 20000
    ctx = torch.randn(2, N, D)
    out = actor.act(ctx, torch.zeros(2, N - 1, A), torch.randn(2, D))
    assert out.shape == (2, A) and torch.isfinite(out).all()


# --- critic bound / checkpointing (added after ac_charb_H5 diverged) --------

def test_max_reward_bounds_every_reward():
    ctx, _, _ = make_batch()
    d = torch.cat([torch.zeros(1), torch.rand(B - 1)])
    for kind in ('mse', 'charbonnier', 'log'):
        reward, _, _ = make_density_reward(1.0, ctx, kind=kind)
        r, _ = reward(d, ctx, torch.randn(B, A) * 3)
        assert (r <= reward.max_reward() + 1e-6).all()
    assert Reward('charbonnier').max_reward() == 0.0
    assert math.isclose(Reward('log', log_eps=0.02).max_reward(), -math.log(0.02), rel_tol=1e-6)


def test_bounded_critic_cannot_exceed_vmax():
    critic = Critic(latent_dim=D, block_dim=A, hidden=64, v_max=0.0)
    with torch.no_grad():
        critic.net[-1].bias.fill_(-1e4)  # raw -> -inf: V -> v_max from below
    ctx, past, goal = make_batch()
    v = critic(ctx, past, goal)
    assert (v <= 0).all() and torch.allclose(v, torch.zeros_like(v), atol=1e-4)
    # unbounded (E1-era) critic is unchanged and shares the state_dict layout
    plain = Critic(latent_dim=D, block_dim=A, hidden=64)
    plain.load_state_dict(critic.state_dict())
    assert (plain(ctx, past, goal) < -1e3).all()


def test_checkpointer_keeps_best_and_snapshots(tmp_path):
    from rl_based_planner.common import Checkpointer
    actor = make_actor()
    stats = {'latent_dim': D, 'action_mean': A_MEAN.tolist(), 'action_std': A_STD.tolist()}
    args = train_actor_critic.parse_args([])
    ck = Checkpointer(tmp_path, max_goal_offset=5, snapshot_every=2)
    for step, score in [(1, 0.5), (2, 0.2), (3, 0.9)]:
        ck(actor, stats, args, step, {'arr_q5': score})
    assert torch.load(tmp_path / 'actor_critic.pt', weights_only=False)['step'] == 3
    assert torch.load(tmp_path / 'actor_critic_best.pt', weights_only=False)['step'] == 2
    assert (tmp_path / 'actor_critic_step2.pt').exists()
    assert not (tmp_path / 'actor_critic_step3.pt').exists()


def test_actor_direct_matches_first_imagined_block():
    model, actor = frozen_model(), make_actor()
    ctx, past, goal = make_batch(b=8)
    with torch.no_grad():
        planned = actor(model, ctx, past, goal)['plans'][-1]
        actor.direct = True
        direct = actor(model, ctx, past, goal)
    assert direct['plans'][-1].shape == (8, 1, actor.block_dim)
    assert torch.equal(direct['plans'][-1][:, 0], planned[:, 0])
    assert torch.isnan(direct['distances'][-1]).all()
