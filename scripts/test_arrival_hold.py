"""``arrival_hold_loss`` for goal offsets inside and beyond the plan horizon.

The piecewise LePlanner run (goals up to 20 blocks, H=5) relies on
``q < H`` -> ``d_q + w * mean(d_{q+1..H})`` and ``q >= H`` -> ``d_H``.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lejepa_control.losses import arrival_hold_loss, refinement_loss  # noqa: E402


def reference(d, q, w):
    """Literal per-sample definition of the piecewise objective."""
    H = d.shape[1]
    out = []
    for i in range(d.shape[0]):
        qi = int(q[i])
        if qi < H:
            out.append(d[i, qi - 1] + w * d[i, qi:].mean())
        else:
            out.append(d[i, H - 1])
    return torch.stack(out)


def test_inside_horizon_matches_definition():
    torch.manual_seed(0)
    H = 5
    d = torch.rand(64, H, dtype=torch.float64)
    q = torch.randint(1, H + 1, (64,))
    torch.testing.assert_close(arrival_hold_loss(d, q, 0.5), reference(d, q, 0.5),
                               rtol=0, atol=1e-12)


def test_beyond_horizon_is_pure_terminal():
    torch.manual_seed(1)
    H = 5
    d = torch.rand(64, H, dtype=torch.float64)
    q = torch.randint(H + 1, 21, (64,))  # 6..20, as in --curriculum 0:20
    got = arrival_hold_loss(d, q, 0.5)
    torch.testing.assert_close(got, d[:, -1], rtol=0, atol=0)
    # q == H is the boundary: also pure d_H (no blocks left to hold over)
    qH = torch.full((64,), H)
    torch.testing.assert_close(arrival_hold_loss(d, qH, 0.5), d[:, -1],
                               rtol=0, atol=0)


def test_mixed_batch_and_gradients():
    torch.manual_seed(2)
    H = 5
    d = torch.rand(128, H, dtype=torch.float64, requires_grad=True)
    q = torch.randint(1, 21, (128,))
    got = arrival_hold_loss(d, q, 0.5)
    torch.testing.assert_close(got, reference(d.detach(), q, 0.5),
                               rtol=0, atol=1e-12)
    got.sum().backward()
    far = q >= H
    # far samples put all gradient on d_H and none on earlier blocks
    assert torch.all(d.grad[far, :-1] == 0)
    assert torch.all(d.grad[far, -1] == 1)


def test_refinement_loss_routes_far_offsets():
    torch.manual_seed(3)
    H = 5
    ds = [torch.rand(32, H, dtype=torch.float64) for _ in range(3)]
    q = torch.randint(1, 21, (32,))
    got = refinement_loss(ds, goal_offset=q, hold_weight=0.5)
    w = torch.tensor([2.0 ** k for k in range(3)], dtype=torch.float64)
    per_iter = torch.stack([reference(d, q, 0.5).mean() for d in ds])
    # same weighting refinement_loss applies, recomputed independently
    want = (w * per_iter).sum() / w.sum()
    torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-12)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
