# rl_based_planner — progress log (append-only)

Model-based RL (SuperMimic arXiv:2610.28480 §3.3 / SHAC) through the **frozen** PushT LeWM.
Code: `actor_critic.py` (Actor, Critic, `imagine`, `lambda_returns`), `train_actor_critic.py`.
Eval: `scripts/eval_controller.py --planner actor --controller <run>/actor_critic.pt`.

## Setup (2026-12-07)

- State: last 3 latents + last 2 action blocks + goal latent (788 dims). Actor and critic are
  LayerNorm → 512 → 512 MLPs (ELU), 0.67M each. Actor is deterministic, one 10-dim block per step,
  tanh-bounded to raw [-1, 1].
- Reward `r_{t+1} = -||z_{t+1} - z_G||^2 / 192`. No termination (LeWM has no head).
- Actor: maximize `sum_{t<H} γ^t r + γ^H V(s_H)` by BPTT through the frozen predictor.
  Critic: MSE to fixed λ-returns (λ=0.95), 5 iters/update. Adam, lr 3e-4, cosine → 0.03×, clip 1.0.
- Starts: (context, past, goal) from the cached expert latents. **Main gap vs SuperMimic: no
  model refit on policy data**, so the actor can exploit LeWM. Watch imagined-vs-real divergence.
- Flags: `--lambda-support` (density hinge), `--chain T --target-alpha 0.2` (SHAC),
  `--no-critic`, `--imagine-horizon`, `--max-goal-offset`, `--gamma`.

## Plan

| run | task (eval goal / budget, sim steps) | train flags |
|---|---|---|
| E1 plain | 25 / 50 | defaults (H=5, γ=0.9, goals ≤5 blocks) |
| E2 +support | 25 / 50 | `--lambda-support 0.01` |
| E3 no-critic | 25 / 50 | `--no-critic` |
| E4 SHAC | 25 / 50 | `--chain 4 --target-alpha 0.2` |
| L-H{5,10,20}[-nc] | 100 / 200 | `--max-goal-offset 20 --gamma 0.97 --imagine-horizon {5,10,20}` ± `--no-critic` |

Baseline: `ah_hold0.5` at the same goal offset / budget; compare with `scripts/paired_stats.py`.
All evals: 50 episodes, seed 42, rh=1.

## Smoke checks (2026-12-07)

- Plain, 200 steps: imagined return -5.2 → -2.2, dH 0.79 → 0.22, val arrival 0.216. ~3 it/s.
- 40-step smoke of each other path ran: support (violations 63–87% at init vs ~5% calibrated;
  c95 = 1.5306), SHAC chain 4, H=20 ± critic (pre-clip grad norm 35–140 vs ~6 at H=5; fits in
  16 GB at batch 512).

## E1 plain (H=5, γ=0.9, goals ≤5 blocks) — 2026-12-07

- 20k steps, 48 min at 7 it/s. Val (imagined, q averaged over 1..5): arrival 0.116 → 0.033,
  terminal 0.038. Critic loss ~0.01 at the end.
- **Real env (50 eps, seed 42, rh=1, goal 25 / budget 50): 56%** vs `ah_hold0.5` 94%.
  Paired: +38.0 pts for the controller, 95% CI [+24, +52], McNemar p < 0.0001.
  Results row: `data/runs/eval_rl/results.jsonl`.
- `first_terminal_distance` (imagined, first plan): actor 0.202 vs controller 0.042. So the actor
  is already worse **inside imagination**; this is not (only) imagined-good / real-bad exploitation.
- Imagined d at block 5 by goal offset q, cached val latents (~10k samples):

  | q | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | actor | 0.027 | 0.030 | 0.035 | 0.046 | 0.064 |
  | controller | 0.024 | 0.021 | 0.021 | 0.020 | 0.024 |

  The actor degrades with goal distance and the controller doesn't. The q-averaged val metric hid
  this; eval always starts at q=5. Eval states are harder for both (controller 0.024 → 0.042) but
  much harder for the actor (0.064 → 0.20).
- Hypotheses (untested): (1) the per-step reward `-d_t` penalizes intermediate distance, so
  detours that pushing needs are discouraged; arrival+hold puts no loss before block q.
  (2) Reactive 0.67M MLP vs the jointly-refined transformer plan. (3) γ=0.9 under-weights the
  arrival at q=5 relative to near-term distance.

## E1 failure audit — 2026-12-07

Diagnostic script (scratch, not committed) on ~10k cached val samples with the real LeWM. ah_hold0.5
= controller.

**A. Rollout alignment: no bug.** `imagine` (prefix action encoding) vs `rollout_plan`
(full-sequence encoding) on the real checkpoint: max |Δd| = 0.0.

**B. Root cause: objective mismatch, not optimization failure.** At q=5:

| | d_1 | d_2 | d_3 | d_4 | d_5 | RL return Σ0.9^t(-d) |
|---|---|---|---|---|---|---|
| actor | 0.541 | 0.136 | 0.073 | 0.065 | **0.063** | **-0.81** |
| controller | 0.966 | 0.442 | 0.101 | 0.026 | **0.024** | -1.48 |

The actor beats the controller on its own objective in 90% of samples. The controller *moves away
first* (d_1 0.97) and lands 2.7× closer. The actor closes distance greedily and plateaus. With
reward −d and γ=0.9 the plateau really is optimal: assuming each holds its final d, the ranking
flips to the controller's behaviour at γ ≥ 0.97 for −d, and at every γ ∈ {0.9…0.99} for −√d or
−log(d+0.01) (mean-profile approximation). Success needs the precise landing, which linear −d at
γ=0.9 values at only ~0.04 per step against ~0.4 for the detour.

**C. The actor is far off the expert action support.** First-block violations > c95: actor 0.978,
controller 0.284, expert 0.052. Mean |raw action| per step: actor 0.60, controller 0.32,
expert 0.23. Not saturated (0.9% at |a| > 0.95). So the actor plans with ~2.6× expert-size
actions, which the frozen model never saw. This is a likely source of the imagined → real gap.
E1 had no support penalty; ah_hold0.5 had λ=0.01.

**D. Early-episode padding (train/eval mismatch).** The first replan sees the oldest frame
repeated plus zero blocks, which training never shows. Relative action shift: actor 0.23,
controller 0.11. q=5 arrival: actor 0.063 → 0.092, controller 0.024 → 0.034. Similar relative
hit; secondary. Note `first_terminal_distance` (0.20 vs 0.042) is measured at exactly this
padded first replan. Even so, 0.09 (padded val) → 0.20 (eval) is still unexplained.

**Code audit, other findings (no correctness bugs found):**
- `evaluate()` averages over q = 1..5, which hid the q-dependence. Log per-q, at least q = max.
- E1 vs baseline is confounded beyond the objective: support (0 vs 0.01), architecture,
  batch 512 vs 128.
- Gradient-norm clip at 1.0 is always active (pre-clip 1.6–7), i.e. normalized-gradient steps.
  Not a bug.
- `--chain` discards the loaded batch on continuation steps (wasted I/O only). The checkpoint
  omits the target critic and optimizers (no resume).

## Phase 1 — data check + LePlanner baselines at near/far goals — 2026-12-07

**Episode lengths** (`ep_len.npy`, raw env steps; `n_frames / n_episodes` = mean):

| cache | n | min | p10 | p25 | p50 | p75 | p90 | max | eps > 50 | > 75 | > 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PushT `data/latents` | 18685 | 49 | 78 | 99 | 123 | 148 | 171 | 246 | 99.5% | 90.3% | 74.1% |
| TwoRoom `data/latents_tworoom` | 10000 | 31 | 68 | 86 | 101 | 101 | 101 | 101 | 98.1% | 84.4% | 60.6% |

TwoRoom episodes are capped at 101 steps, so offset 100 only exists from step 0 of the 61% of
episodes that hit the cap. Far offsets used: PushT 50 / 100, TwoRoom 50 / 75 (budget = 2x).
Training-side: `--max-goal-offset` is in blocks (5 env steps); 20 blocks = 100 env steps.

**TwoRoom h5**: `data/swm_home/datasets/tworoom.h5` was missing (only an empty
`data--swm_home--datasets--tworoom.h5/` dir); re-extracted from `lewm-tworooms_data/tworoom.tar.zst`
(12.8 GB). Layout is fixed across the dataset: vertical wall at x=112, one door centred at y=49
(`observation[:, 4:6]`), so room = `x < 112`.

**Harness change**: `scripts/eval_controller.py` rows now also carry `episodes_idx` / `start_steps`
(row-aligned with `episode_successes`) for after-the-fact splits (`room_split.py`).
`scripts/paired_stats.py` pools rows by planner+checkpoint only, so rows at different goal offsets
(all seed 42) would be treated as extra seeds; use `rl_based_planner/paired.py`, which only pairs
rows with the same env / offset / budget / seed.

**LePlanner baselines** (50 eps, seed 42, rh=1; PushT `ah_hold0.5`, TwoRoom `controller_tworoom`):

| env | offset / budget | success | first_terminal_d | same-room | cross-room |
|---|---|---|---|---|---|
| PushT | 25 / 50 | 96% | 0.042 | | |
| PushT | 50 / 100 | 68% | 0.482 | | |
| PushT | 100 / 200 | 24% | 1.282 | | |
| TwoRoom | 25 / 50 | 98% | 0.105 | 39/39 | 10/11 (91%) |
| TwoRoom | 50 / 100 | 88% | 0.390 | 27/27 | 17/23 (74%) |
| TwoRoom | 75 / 150 | 78% | 1.155 | 13/13 | 26/37 (70%) |

Rows: `data/runs/eval_rl/results.jsonl`, `data/runs/eval_rl_tworoom/results.jsonl`.
PushT 25/50 re-ran at 96% vs the 94% quoted for E1's comparison (same seed/episodes: the harness
is nondeterministic at the ~1-episode level). E1 vs this row: -40 pts, CI [-54, -26], p < 1e-4.
LePlanner degrades with goal distance on both envs; on TwoRoom every failure is a cross-room goal.

## Phase 2 — code — 2026-12-07

- `latent_env.py`: `Reward` (`mse` / `charbonnier` / `log` distance term, support hinge
  `lambda * max(0, nll(ctx_t, a_t) - c95)^2` **inside r_t**; violation rate measured whenever a
  density model exists, even at lambda=0), `LatentEnv` (batched frozen-LeWM env), `pad_like_eval`
  / `pad_full` (exactly `ControllerSolver`'s warm-up padding, checked against it in tests).
- `actor_critic.imagine` is now a loop over `LatentEnv`, so SHAC and PPO step identical
  dynamics + reward. `Actor.act = squash(raw)` split for PPO; E1 checkpoint still loads.
- `train_actor_critic.py`: `--reward --charb-delta --log-eps --pad-prob` (default 0.1),
  `--target-alpha` default 0.2 (0 = off), `--chain` default 1. Val rolls
  `max(H, max_goal_offset)` blocks and logs `arr_q1 / arr_q5 / arr_q{max}`, `arr_qmax_pad`
  (t=0 padded state), `viol1 / viol / viol1_pad`. Val samples and q draws are fixed across
  validations (forked RNG). Checkpoint adds critic, target, reward config, wall-clock, transitions.
- `train_ppo.py`: batched PPO in the same env (Gaussian over the actor's pre-tanh output, ratio
  on the pre-tanh sample, GAE, truncation bootstrap). Saves the deterministic mean actor in the
  same format, so `eval_controller.py --planner actor` evaluates both.
- `common.py` (shared CLI / data / reward / validation / checkpoint), `room_split.py`,
  `paired.py`, `run_baselines.sh`, `run_probe.sh`.
- Tests: `test_rl_extensions.py` (19 new) + `test_actor_critic.py` (6): 25 passed.

## Phase 3 — support-weight calibration probe (PushT, 500 steps) — 2026-12-07

`run_probe.sh` (extended with `LAMBDAS="0.3 1.0"` after {0.01, .05, .1} all missed the target).
SHAC, H=5, gamma 0.97, target-alpha 0.2, pad 0.1, goals <= 5 blocks, batch 512; ~3.1 min/run
with two runs sharing the GPU. Final val (10 batches, fixed samples). Logs: `data/runs/probe/*.log`,
table: `py rl_based_planner/summarize_logs.py data/runs/probe/*.log`.

| reward | lambda | arr_q5 | arr_qmax_pad | viol1 (executed block) | viol (all H) | viol1_pad (t=0) |
|---|---|---|---|---|---|---|
| charbonnier .05 | 0 | 0.490 | 0.589 | 0.999 | 0.999 | 1.000 |
| | 0.01 | 0.437 | 0.534 | 0.976 | 0.975 | 0.989 |
| | 0.05 | 0.414 | 0.524 | 0.853 | 0.877 | 0.899 |
| | 0.1 | 0.406 | 0.516 | 0.739 | 0.720 | 0.812 |
| | 0.3 | 0.396 | 0.507 | 0.481 | 0.367 | 0.616 |
| | 1.0 | 0.390 | 0.510 | 0.288 | 0.153 | 0.385 |
| log .02 | 0 | 0.436 | 0.537 | 0.880 | 0.591 | 0.928 |
| | 0.01 | 0.443 | 0.551 | 0.827 | 0.467 | 0.883 |
| | 0.05 | 0.441 | 0.553 | 0.689 | 0.290 | 0.794 |
| | 0.1 | 0.425 | 0.544 | 0.575 | 0.205 | 0.722 |
| | 0.3 | 0.422 | 0.539 | 0.472 | 0.175 | 0.628 |
| | 1.0 | 0.414 | 0.533 | 0.341 | 0.117 | 0.453 |

References (E1 audit, q=5 val): E1 actor arr 0.063 / viol1 0.978; LePlanner 0.024 / 0.284; expert viol 0.052.

- None of {0.01, 0.05, 0.1} reaches 10-25% on the executed first block. At lambda = 1.0 the
  all-block rate is in range (0.15 / 0.12) and the first block is at LePlanner's level (0.29 / 0.34).
- The support term does not hurt distance at 500 steps: arr_q5 improves monotonically with lambda
  for charbonnier (0.49 -> 0.39) and weakly for log. In-distribution actions are ones LeWM models
  well, so this is plausibly a real help rather than noise; not tested beyond 500 steps.
- Per-step penalty stays small (0.008-0.02) even at lambda = 1: once actions are pushed inside the
  hinge the hinge is mostly inactive, so lambda trades off little.
- Data-start first blocks violate more than imagined-state later blocks, and the padded t=0 block
  most (0.39-0.45 at lambda 1). pad_prob 0.1 shows the padded state rarely; 0.25 may be worth it.
- log's pre-clip grad norm is ~33 vs ~8 for charbonnier: both are always clipped at 1.0.
- Caveat: 500 steps is far from convergence (arr_q5 ~0.4 vs E1's 0.063 at 20k); violation rates
  were still falling, and could rebound as the distance term sharpens.

## Phase 4A.1 — TwoRoom support probe (500 steps) — 2026-12-07

`run_phase4a.sh probe_tworoom`: charbonnier(0.05), gamma 0.97, target-alpha 0.2, pad 0.25,
goals <= 5 blocks, TwoRoom density (c95 = 1.5294). lambda = 2.0 added because 1.0 left 27.6%
all-block violations; lambda = 0 added as a reference.

| lambda | d1 | arr_q1 | arr_q5 | viol1 | viol (all H) | viol1_pad |
|---|---|---|---|---|---|---|
| 0 | 1.821 | 1.702 | 1.897 | 0.116 | 0.117 | 0.129 |
| 0.3 | 1.860 | 1.778 | 1.915 | 0.202 | 0.217 | 0.205 |
| 1.0 | 1.914 | 1.862 | 1.972 | 0.321 | 0.276 | 0.310 |
| 2.0 | 1.857 | 1.758 | 1.916 | 0.186 | 0.128 | 0.201 |

**Support is not binding on TwoRoom**: lambda = 0 has the lowest violation rate, and 12-32%
varies with no trend in lambda (run noise). TwoRoom expert actions are broad (std 0.87 of a
[-1, 1] range) so a tanh-bounded actor is mostly in support for free.

**Distance does not learn in 500 steps at any lambda.** Scale check on 1024 val clips
(scratch `scale_check.py`, real LeWM):

| | PushT | TwoRoom |
|---|---|---|
| d(current frame, goal 1 block ahead) | 0.208 | **1.478** |
| d(LeWM(ctx, expert block), that goal) | 0.008 | 0.064 |
| d(LeWM(ctx, mean action), that goal) | 0.173 | 1.526 |
| d(random pair) | 1.999 | 1.926 |

On TwoRoom a 1-block goal is almost as far as a random frame and only the right block lands near
it: the distance landscape is flat (saturated) away from the goal, so the BPTT gradient through
d carries little direction. The actor at 500 steps (d1 1.82-1.91) is worse than the mean action
(1.53). The TwoRoom LePlanner controller also sat at terminal ~1.5 for its first ~1k steps and
used a goal curriculum (q <= 2 for 5k steps, then 3, then 5). Open: whether SHAC finds the basin
with more steps, a q-curriculum, or a reward that is not flat at d ~ 1.5-1.9.

## Phase 4A.2 — PushT 20k SHAC: first charbonnier run diverged — 2026-12-07

Flags (both runs): `--max-goal-offset 5 --gamma 0.97 --lambda-support 1.0 --pad-prob 0.25
--target-alpha 0.2 --chain 1`, 20k steps, batch 512, H=5. Peak VRAM 2.1 GB/run, but two runs in
parallel give ~8k transitions/s each (16k total) vs ~16.5-18k/s alone, so they run
**sequentially**: same total time, clean per-run wall-clock (needed to budget-match PPO).

**`ac_charb_H5` (unbounded critic, now `data/runs/ac_charb_H5_unbounded`) diverged at ~16.6k steps.**
Up to 16k it was the best actor so far: val arr_q5 0.049, arr_qmax_pad 0.055, viol1 0.25,
viol 0.22 (E1 at 20k: 0.063 / viol1 0.978). Then critic loss 0.05 (16.3k) -> 0.10 -> 2.4e3
(16.9k) -> 1.6e9 (20k), imagined return went *positive* (+4.7e5) although every reward is <= 0,
violations -> 1.00, arr_q5 -> 1.61. The actor's gradient through V(s_H) steered into states where
the critic over-extrapolated, the lambda-return targets bootstrapped from those values (EMA target
only delays this), and the loop ran away. The only checkpoint was overwritten every 1000 steps, so
the pre-divergence policy was lost. The log-reward run was stopped at step 100 (`ac_log_H5_killed`).

**Fixes** (28 tests pass):
- `Critic(v_max=...)`: `V = v_max - softplus(raw)` with `v_max = r_max / (1 - gamma)`
  (`Reward.max_reward()`; 0 for mse/charbonnier, -log(eps)/(1-gamma) = 130 for log at eps .02,
  gamma .97). Exact by construction (no discounted return can exceed it), so it removes only the
  runaway direction. On by default for SHAC and PPO; `--no-critic-bound` restores the E1 critic.
- `Checkpointer`: `actor_critic.pt` (latest), `actor_critic_best.pt` (lowest val `arr_q{max}`),
  `actor_critic_step{N}.pt` every `--snapshot-every` (5000).
- Eval protocol fixed in advance: real-sim eval uses the final `actor_critic.pt`; `_best` only if
  the run diverged.

### Phase 4A.2 (cont.) — crash, resume support, and the final runs — 2026-12-07/08

- Bounded-critic `ac_charb_H5` crashed at ~13.9k steps: `RuntimeError: CUDA error:
  CUBLAS_STATUS_INTERNAL_ERROR` (cublasSgemm) in `loss_actor.backward()`; NVIDIA driver logged
  nvlddmkm event 153 at 22:29 during the run. Same code path had run 13.9k times: treated as a
  transient driver/hardware fault, not a code bug.
- Added **full-state resume** to SHAC (`--resume`: actor, critic, target, both Adams, both
  schedulers, step, transitions, wall-clock; reseeds with `seed + step`; `resumes` list kept in the
  checkpoint). `run_phase4a.sh` now always passes `--resume`, appends to logs, retries up to 3x.
- **Process slip (mine):** the first relaunch used the old launcher stage (a failed in-place edit
  was not caught before launching), which truncated `ac_charb_H5.log`; stopped before its first
  save, so checkpoints were intact, but the log lines for steps 0-13.9k are lost. Surviving record
  (val stored in checkpoints) is appended to the log header.
- `ac_charb_H5` resumed from the step-13000 checkpoint, which predates resume support: **weights
  only, fresh Adam moments, LR schedule fast-forwarded (8.8e-5)**. No jump at resume (val arr_q5
  0.0488 at 13k -> 0.0512 at 14k -> 0.0475 at 20k). This deviation applies to this run only.
- `ac_log_H5` ran uninterrupted with the bounded critic.

| run | wall-clock (train) | imagined transitions | val arr_q1 | arr_q5 | arr_qmax_pad | viol1 | viol | viol1_pad |
|---|---|---|---|---|---|---|---|---|
| E1 `ac_plain_H5` (mse, gamma .9, no support) | 48 min | 51.2M | 0.027 | 0.064 | 0.092* | 0.978* | | |
| `ac_charb_H5` (charb .05, lambda 1) | 52.7 min** | 51.2M | 0.021 | 0.048 | 0.054 | 0.256 | 0.231 | 0.528 |
| `ac_log_H5` (log .02, lambda 1) | 50.9 min | 51.2M | 0.019 | 0.044 | 0.051 | 0.403 | 0.461 | 0.697 |

\* from the E1 failure audit (different sample, same metric). \** 34.5 + 18.2 min; excludes the
crashed ~0.9k steps. Final-checkpoint val; best-on-val was within 0.002 of final for both.
Peak VRAM 2.1 GB/run. ~6.4 it/s, ~16.5k transitions/s alone.

Charbonnier keeps violations near the 500-step probe level; log's rose steadily from 0.34 (probe)
to 0.40 / 0.46: log's distance gradients (pre-clip grad norm ~35 vs ~6) out-weigh a fixed lambda.
Both are lower than E1 on every distance metric.

## Phase 4A.3 — real-sim evals (50 eps, seed 42, rh=1) — 2026-12-08

Final checkpoints (`actor_critic.pt`), as pre-registered. `rl_based_planner/paired.py`:

| goal offset / budget | LePlanner ah_hold0.5 | E1 | SHAC charb | SHAC log |
|---|---|---|---|---|
| 25 / 50 | 96% | 56% | **80%** | **84%** |
| 50 / 100 (zero-shot) | 68% | | 44% | 44% |
| 100 / 200 (zero-shot) | 24% | | 12% | 14% |

Paired, offset 25: charb vs E1 +24 [+10, +38] p=0.004; log vs E1 +28 [+14, +42] p=0.0005;
LePlanner vs charb +16 [+4, +28] p=0.02; LePlanner vs log +12 [+2, +22] p=0.07 (n.s. by McNemar,
7 vs 1 discordant); log vs charb +4 [-4, +12] p=0.63 (1 vs 3 discordant): **tied**.
first_terminal_distance (imagined, padded t=0): E1 0.202, charb 0.078, log 0.071, LePlanner 0.042.
Offset 50: LePlanner beats both by +24 (p < 0.005). Offset 100: +10 / +12, n.s.

- The objective/support fixes recover 24-28 of E1's 40-point gap. Remaining gap to LePlanner is
  12-16 points at offset 25.
- Near-goal actors (trained on q <= 5 blocks = 25 env steps) do not extrapolate: they drop to 44%
  at 50 and 12-14% at 100, below LePlanner, which degrades too (68 / 24). Far-goal training
  (Phase 4B) is needed before any beyond-horizon claim.

## Phase 4A.4 — PPO readiness (500 iters, PushT, same reward) — 2026-12-08

`run_phase4a.sh ppo_probe`: charbonnier(0.05) + lambda 1.0, gamma 0.97, pad 0.25, n_envs 1024,
T=5, 4 epochs x 4 minibatches, lr 3e-4, init log-std -1, bounded critic. Log:
`data/runs/probe/ppo_charb_l1.0.log`.

- Throughput: 5.1 it/s = **~26k latent transitions/s** (forward-only), peak VRAM 0.23 GB;
  SHAC: 6.4 it/s = ~16.5k transitions/s, each also backpropagated.
- Curve: 5-step return -12.5 -> -2.4 (no bootstrap term, so not comparable to SHAC's `return`),
  sampled d after 5 blocks 1.17 -> 0.29, policy std 0.37 -> 0.14.
- Val (deterministic mean policy) at 500 iters: arr_q5 0.443, arr_q1 0.104, viol1 0.136,
  viol 0.035 (sampled actions violate 0.49: exploration noise). SHAC at 500 steps, same reward:
  arr_q5 0.390, viol1 0.288.
- Early updates are aggressive: clipfrac 0.49-0.51 and approx-KL 0.10-0.12 over the first 100
  iters, settling to 0.02 / 0.002 by 500. Std collapses fast with ent_coef 0.
- Budget: SHAC took ~51 min for 20k steps (51.2M transitions). A wall-clock-matched PPO run is
  ~15.5k iters (~80M transitions) at 51 min, or ~13.8k iters (~70M) at 45 min.

## Phase 4B–4D setup — locked flags, critic-cap check, `--stop-at` — 2026-12-08

Locked (user): charbonnier(delta 0.05), gamma 0.97, pad-prob 0.25, capped critic; SHAC adds
chain 1 + target-alpha 0.2. lambda-support 1.0 on PushT, 0.3 on TwoRoom.

- Critic cap check: `Critic.forward` is `v_max - softplus(raw)` (= `-softplus(raw)` for
  charbonnier, v_max 0). Smooth everywhere, no hard clamp, so no dead gradient. No change.
- New `--stop-at N` (both trainers): stop with a val + checkpoint at step/iter N while the cosine LR
  schedule still spans the full `--steps`/`--iters`. The Phase 4A.4 PPO probe ran `--iters 500`, so
  its LR had decayed to ~0.03x by iter 500 and its late clipfrac drop was partly the schedule.
  Gates now see the full run's early dynamics; a SHAC gate run can be `--resume`d into the full run.
  Script: `rl_based_planner/run_phase4.sh`. Tests 28/28.

## Gate B — PPO stability (PushT, q<=5, lambda 1.0, 500 of 15.5k iters) — 2026-12-08

`run_phase4.sh gate_b`, four probes run in parallel (their it/s are not comparable). Logs:
`data/runs/gate_b/*.log`. clipfrac / approx-KL / policy std at iters 25 -> 100 -> 250 -> 500, then
val arr_q5 and viol1 at 500:

| lr | ent | epochs | clipfrac | KL | std | arr_q5 @500 | viol1 @500 |
|---|---|---|---|---|---|---|---|
| 3e-4 | 0 | 4 | 0.49 0.53 0.53 0.60 | 0.12 0.10 0.11 0.17 | 0.35 0.24 0.16 **0.10** | 0.473 | 0.430 |
| 1e-4 | 1e-3 | 4 | 0.25 0.36 0.33 0.38 | 0.02 0.04 0.03 0.04 | 0.36 0.32 0.25 0.19 | 0.619 | 0.223 |
| 1e-4 | 3e-3 | 4 | 0.25 0.35 0.33 0.37 | 0.02 0.04 0.03 0.04 | 0.36 0.32 0.25 0.19 | 0.607 | 0.235 |
| **1e-4** | **1e-3** | **2** | **0.07 0.16 0.15 0.13** | 0.01 0.01 0.01 0.01 | 0.37 0.34 0.29 0.24 | 0.722 | 0.145 |

- With the full-length schedule, lr 3e-4 never settles: clipfrac rises to 0.60, KL 0.17, std
  collapses to 0.10 by iter 500. The 4A.4 "settling" was the decayed LR.
- lr 1e-4 at 4 epochs still clips 33-38% of samples. Only 2 epochs lands in the 0.05-0.20 band.
- The entropy bonus is inert at this scale: 1e-3 and 3e-3 give the same curves to 2 decimals
  (advantage-normalized pg dominates the log-std gradient). Kept 1e-3 as the standard small value.
- **Chosen PPO config: lr 1e-4, epochs 2 x 4 minibatches, ent 1e-3, clip 0.2.** It learns slower
  per iter (arr_q5 0.72 vs 0.47 at 500) but is the stable one; 15.5k+ iters remain.
- Solo timing, this config, PushT q<=20 (`data/runs/gate_b/timing_pusht_H20.log`): steady-state
  ~6.7 it/s (~34k transitions/s); 2 epochs halve the update cost vs 4A.4's 5.1 it/s. A
  wall-clock-matched run is therefore set from the measured wall-clock of the matching 4B SHAC run
  (not a fixed 15.5k): ~20k iters for 51 min.

## Gate A — TwoRoom far-goal SHAC convergence (q<=15, lambda 0.3, lr 1e-4) — 2026-12-08

Run as the first 4k of the 20k 4B schedule (`--steps 20000 --stop-at 4000`); stopped at 2.8k on the
protocol below. Logs: `data/runs/gate_a/` (`critic.log` = Gate A proper, moved out of the 4B run dir
so 4B starts fresh). Val = imagined, deterministic actor, fixed batches; "no-op" reference: d between
the current frame and a goal 1 block ahead is 1.48 (4A.1), the expert's block takes it to 0.064.

| run (500-2.8k steps of the 20k schedule) | val step | arr_q1 | arr_q5 | arr_q15 | viol1 |
|---|---|---|---|---|---|
| critic from step 0 (Gate A) | 1000 | 1.733 | 1.784 | 1.673 | 0.20 |
| | 2000 | 1.745 | 1.808 | 1.612 | 0.20 |
| `--no-critic`, 500 steps | 250 | 1.167 | 1.281 | 1.684 | 0.01 |
| | 500 | 1.029 | 1.024 | 1.409 | 0.07 |
| `--critic-warmup 500` (reward-only actor for 500 steps, critic fits; V on at 500) | 500 | 1.029 | 1.024 | 1.409 | 0.07 |
| | 1000 | 0.962 | 0.712 | 0.972 | 0.12 |
| | 1500 | **0.663** | **0.260** | **0.510** | 0.16 |
| `--freeze-actor-steps 500` (no actor update for 500 steps) | 1000 | 1.568 | 1.663 | 1.690 | 0.10 |
| | 1500 | 1.452 | 1.404 | 1.564 | 0.08 |

- **Gate A failed as specified**: with the critic on from step 0, q1/q5 do not drop by 2k. The
  actor ends *further* from the goal (1.74) than the no-op distance (1.48); the train-time return
  sits at ~ -41 (= the bounded critic's value scale) and the actor's pre-clip grad norm climbs
  10 -> 65 while d does not move.
- **`--no-critic` moves** (q1 1.74 -> 1.03, q5 1.81 -> 1.02 in 500 steps): the reward signal is
  usable; the untrained critic's gradient through V(s_H) swamps it.
- So per the protocol: **critic warmup**. Two readings were tested in parallel (1.5k of the 20k
  schedule each; their val lines up to step 500 match the no-critic run exactly, as they should:
  same seed, same updates). Reward-only warmup keeps improving *after* V is switched on (q5 0.26 at
  1.5k vs the 4A PushT SHAC's 0.39 at 500); freezing the actor while the critic fits barely helps,
  because a critic fit to a random policy's rollouts still swamps the actor once switched on.
- **Chosen: `--critic-warmup 500`** (new flag in `train_actor_critic.py`; `--freeze-actor-steps` is
  also kept). The goal-offset curriculum was implemented (`--curriculum-q/--curriculum-steps`,
  default off) but is **not needed and not used**.
- Applied to TwoRoom SHAC only (4B TwoRoom). PushT keeps the exact 4A recipe (critic from step 0),
  which trained fine. The TwoRoom no-critic ablation (4D) is unaffected (it never bootstraps). PPO has no
  analogue (its critic never feeds the actor gradient).
- Also new: `train_ppo.py --time-budget-min` (cosine LR over elapsed wall-clock, stops at the
  budget; GPU smoke test stopped at 24.2 s on a 24 s budget). 4C uses it with the measured
  `wall_clock_s` of the matching 4B SHAC run. `paired.py` / `room_split.py` now label rows by
  checkpoint file (`actor[run]:best`), so best and final evals of one run no longer collide.

## Phase 4B.1 — PushT far-goal SHAC (`ac_charb_pusht_H20`) — 2026-12-08

`run_phase4.sh 4b_pusht`: charbonnier(0.05), lambda 1.0, gamma 0.97, pad 0.25, chain 1, target 0.2,
lr 3e-4, H=5 imagination, **goals q <= 20 blocks (100 env steps)**, 20k steps, capped critic (the 4A
recipe; only `--max-goal-offset` changed). **51.0 GPU-min**, 51.2M imagined transitions, no crash.
Best ckpt (imagined arr_q20) = the final step-20000 ckpt, so only one checkpoint was evaluated.

Val (imagined) at 20k: arr_q1 0.028, arr_q5 0.052, arr_q20 0.216 (padded t=0: 0.236);
viol1 0.378, viol 0.296, viol1_pad 0.429. Violations are higher than the near-goal 4A run
(0.26 / 0.23): far goals pull harder against the support hinge at the same lambda.

Real sim (50 eps, seed 42, rh=1, budget 2x offset); paired vs LePlanner (`ah_hold0.5`) and vs the
near-goal 4A actor (`ac_charb_H5`, same recipe with q <= 5):

| offset | LePlanner | 4A charb q<=5 | **4B charb q<=20** | LePlanner - 4B | 4B - 4A |
|---|---|---|---|---|---|
| 25  | 96% | 80% | **84%** | +12 [+2, +22] p=0.07 | +4, p=0.69 |
| 50  | 68% | 44% | **64%** | +4 [-6, +14] p=0.69 | +20 [+6, +34] p=0.02 |
| 100 | 24% | 12% | **58%** | **-34 [-50, -16] p=0.0009** | **+46 [+30, +62] p<0.0001** |

first_terminal_distance (imagined): 0.088 / 0.272 / 1.120 at offsets 25 / 50 / 100.

- **Beyond LePlanner's horizon the RL actor wins**: at offset 100 (4x LePlanner's 25-step
  training horizon) the far-goal SHAC actor solves 58% vs LePlanner's 24%, significant (21 vs 4
  discordant episodes). At offset 50 they are tied; at 25 LePlanner is still ahead by 12 (n.s.).
- Far-goal training costs nothing at near goals (84 vs 80 at offset 25, n.s.) and is what makes
  far goals work (+20 at 50, +46 at 100 over the near-goal actor). Zero-shot extrapolation (4A)
  was not enough.

## Phase 4B.2 — TwoRoom far-goal SHAC (`ac_charb_tworoom_H15`) — 2026-12-08

`run_phase4.sh 4b_tworoom`: charbonnier(0.05), **lambda 0.3**, gamma 0.97, pad 0.25, chain 1,
target 0.2, **lr 1e-4**, H=5, goals q <= 15 blocks (75 env steps), 20k steps, capped critic,
**`--critic-warmup 500`** (Gate A). Fresh run (Gate A's dir was moved aside). **50.4 GPU-min**,
51.2M imagined transitions, no crash. Best ckpt (imagined arr_q15 0.076) at step 15000; final at
20000 (arr_q15 0.080). Both were evaluated.

Val (imagined, final): arr_q1 0.092, arr_q5 0.059, arr_q15 0.080 (padded t=0: 0.077);
viol1 0.199, **viol 0.422**, viol1_pad 0.020. The first block mostly stays in support, but 42% of all
imagined blocks violate at lambda 0.3. In TwoRoom the support hinge was never binding for success
(4A.1), and the real-sim numbers below show no harm, but the violation rate is high.

Real sim (50 eps, seed 42, rh=1, budget 2x offset), paired vs LePlanner (`controller_tworoom`),
with the same-room / cross-room split (`room_split.py`):

| offset | LePlanner | **SHAC final** | SHAC best (15k) | LePlanner - final | cross-room: LePlanner / SHAC final |
|---|---|---|---|---|---|
| 25 | 98% | **100%** | 100% | -2, p=1.0 | 10/11 / 11/11 |
| 50 | 88% | **98%** | 98% | -10 [-18, -2] p=0.06 (0 vs 5) | 17/23 / 22/23 |
| 75 | 78% | **98%** | 96% | **-20 [-32, -10] p=0.002** (0 vs 10) | 26/37 / **36/37** |

Same-room goals: 100% for both planners at every offset. first_terminal_distance (imagined, final):
0.055 / 0.055 / 0.321.

- With the critic warmup, the TwoRoom actor that could not learn in Gate A beats LePlanner. At
  offset 75 (3x LePlanner's horizon) it solves 98% vs 78%, significant. Every gained episode is a
  cross-room goal (through the door): 36/37 vs 26/37. LePlanner never wins an episode SHAC loses
  (0 discordant the other way at any offset).
- Best vs final: identical except one offset-75 episode. No late-training degradation.

## Phase 4C.1 — PushT far-goal PPO, wall-clock matched (`ppo_charb_pusht_H20`) — 2026-12-08

`run_phase4.sh 4c_pusht`: same env, reward, starts and goals as 4B.1 (charbonnier 0.05, lambda 1.0,
gamma 0.97, pad 0.25, q <= 20, capped critic). Gate B config: lr 1e-4, 2 epochs x 4 minibatches,
ent 1e-3, clip 0.2, n_envs 1024, T=5. **`--time-budget-min 51.0`** (= 4B.1's wall_clock_s); stopped
at 51.1 min after **17,153 iters = 87.8M latent transitions** (SHAC: 51.2M, each also
backpropagated). No crash. Best ckpt at iter 17000 (imagined arr_q20 0.381); final at 17153.

Training: clipfrac 0.16 (iter 100) -> 0.19 (1k) -> **0.31 (5k)** -> 0.24 (10k) -> 0.02 (15k, LR
decayed). **Policy std still collapsed: 0.34 -> 0.20 (1k) -> 0.07 (5k) -> 0.04 (15k)**. The
ent 1e-3 bonus does not hold it up over 17k iters (entropy -18), and clipfrac rose back above the 0.20
band mid-run as the std shrank. Val (imagined, final): arr_q1 0.049, arr_q5 0.106, arr_q20 0.404
(SHAC 0.028 / 0.052 / 0.216); viol1 0.324, viol 0.193, viol1_pad 0.420.

Real sim (50 eps, seed 42, rh=1, budget 2x offset):

| offset | LePlanner | SHAC 4B.1 | **PPO final** | PPO best | LePlanner - PPO final | SHAC - PPO final |
|---|---|---|---|---|---|---|
| 25  | 96% | 84% | **70%** | 70% | **+26 [+12, +40] p=0.001** | +14 [+2, +26] p=0.07 |
| 50  | 68% | 64% | **58%** | 64% | +10, p=0.30 | +6, p=0.55 |
| 100 | 24% | 58% | **42%** | 46% | -18 [-36, 0] p=0.08 | +16 [0, +32] p=0.12 |

(PPO best vs final: -0 / +6 / +4, all n.s.; best at 100 beats LePlanner by 22, p=0.03.)

- At equal wall-clock and 1.7x the transitions, PPO trails SHAC everywhere, by 6-16 points. No
  single offset is significant on its own (p=0.07 / 0.55 / 0.12), but the direction is consistent
  and PPO's imagined distances are ~2x worse at every q.
- PPO also beats LePlanner beyond its horizon (offset 100: +18 final, n.s.; +22 best, p=0.03), so
  far-goal training, not the gradient path alone, is what buys the long-horizon gain. SHAC
  gets there more reliably and keeps near-goal performance (84 vs 70 at offset 25).

## Phase 4C.2 — TwoRoom far-goal PPO, wall-clock matched (`ppo_charb_tworoom_H15`) — 2026-12-08

`run_phase4.sh 4c_tworoom`: TwoRoom, charbonnier 0.05, lambda 0.3, gamma 0.97, pad 0.25, q <= 15,
capped critic; Gate B PPO config (lr 1e-4, 2 epochs, ent 1e-3). **`--time-budget-min 50.35`** (=
4B.2's wall_clock_s): stopped at 50.4 min after **17,501 iters = 89.6M transitions** (SHAC 51.2M).
No critic warmup: PPO's critic never feeds the actor a gradient, so Gate A's failure mode does not
apply. Best ckpt iter 17000, final 17501 (imagined arr_q15 0.101 / 0.102).

Training: clipfrac 0.19 (100) -> 0.24 (1k) -> **0.42 (5k)** -> 0.37 (10k) -> 0.09 (15k); std 0.37 ->
0.33 -> 0.13 -> 0.07 -> 0.06. Same pattern as PushT PPO: above the band mid-run, std collapsing.
Val (imagined, final): arr_q1 0.125, arr_q5 0.057, arr_q15 0.102 (SHAC 0.092 / 0.059 / 0.080);
viol1 0.155, viol 0.304, viol1_pad 0.020 (SHAC 0.199 / 0.422 / 0.020).

Real sim (50 eps, seed 42, rh=1, budget 2x offset); best = final in outcome at every offset:

| offset | LePlanner | SHAC 4B.2 | **PPO** | LePlanner - PPO | SHAC - PPO | cross-room LePlanner / SHAC / PPO |
|---|---|---|---|---|---|---|
| 25 | 98% | 100% | **100%** | -2, p=1.0 | 0 | 10/11 / 11/11 / 11/11 |
| 50 | 88% | 98% | **100%** | **-12 [-22, -4] p=0.03** | -2, p=1.0 | 17/23 / 22/23 / 23/23 |
| 75 | 78% | 98% | **98%** | **-20 [-32, -10] p=0.002** | 0 (1 vs 1) | 26/37 / 36/37 / 36/37 |

first_terminal_distance (imagined): 0.055 / 0.061 / 0.350.

- On TwoRoom both learners saturate the benchmark (98-100%) and tie each other. Both beat
  LePlanner on far, cross-room goals (significant at offsets 50 and 75 for PPO, 75 for SHAC).
- So the SHAC-vs-PPO gap is environment dependent: on PushT (contact-rich, harder) SHAC leads by
  6-16 at equal wall-clock; on TwoRoom (point-mass navigation) the gap vanishes at the ceiling. PPO
  needed no warmup trick, while SHAC did.

## Phase 4D.1 — no-support ablation, PushT near goals (`ac_charb_H5_nosupport`) — 2026-12-08

`run_phase4.sh 4d_nosupport`: exactly the 4A `ac_charb_H5` recipe (charbonnier 0.05, gamma 0.97,
pad 0.25, chain 1, target 0.2, lr 3e-4, q <= 5, capped critic, 20k steps) with **lambda-support 0**.
The density model is still loaded, so violations are measured, not optimized. **49.1 GPU-min**, no
crash. Best ckpt step 19000, final 20000: same outcome on all 50 episodes.

| PushT q<=5, 20k | lambda 1.0 (4A `ac_charb_H5`) | **lambda 0 (4D.1)** |
|---|---|---|
| val arr_q1 / arr_q5 / padded q5 | 0.021 / 0.047 / 0.054 | 0.016 / 0.050 / 0.059 |
| viol1 / viol / viol1_pad | 0.256 / 0.231 / 0.528 | **1.000 / 0.972 / 1.000** |
| real sim, offset 25 | 80% | **78%** |
| first_terminal_distance (imagined) | 0.078 | 0.106 |

Paired at offset 25: lambda 1.0 - lambda 0 = **+2 [-6, +10] p=1.0** (3 vs 2 discordant).
LePlanner - lambda 0 = +18 [+6, +30] p=0.01; lambda 0 - E1 = **+22 [+12, +34] p=0.001** (11 vs 0).

- **The support constraint does not change real-sim success.** Without it, essentially every
  imagined block is out of the expert-action support (viol1 1.00 vs 0.26), yet success is unchanged
  (78 vs 80, tied). The imagined q1 distance is slightly *better* without support (0.016 vs 0.021);
  the realized first terminal distance is slightly *worse* (0.106 vs 0.078). That is the mild
  model-exploitation signature the constraint is meant to prevent, but at offset 25 it costs no
  episodes.
- So E1's 56% -> 78-80% came from the other changes (charbonnier vs MSE, gamma 0.97 vs 0.9,
  deploy padding 0.25, critic cap / EMA target), not from BehaviorDensity: lambda 0 alone already
  beats E1 by 22 (p=0.001). Which of those four matters most is not isolated here.
- Caveat: one recipe, one seed, near goals only. The constraint may matter more for far goals, where
  4B.1's violations were higher (0.38) at the same lambda. Not tested.

## Phase 4D.2 — no-critic ablation, PushT far goals (`ac_charb_pusht_H20_nocritic`) — 2026-12-08

`run_phase4.sh 4d_nocritic_pusht`: the 4B.1 recipe (charbonnier 0.05, lambda 1.0, gamma 0.97, pad
0.25, lr 3e-4, q <= 20, 20k steps) with **`--no-critic`**: the actor maximizes the 5-block imagined
reward sum only, with no V(s_H) bootstrap. **49.1 GPU-min**, no crash. Best = final (step 20000).

| PushT q<=20 | SHAC with critic (4B.1) | **no critic (4D.2)** |
|---|---|---|
| val arr_q1 / arr_q5 / arr_q20 | 0.028 / 0.052 / 0.216 | 0.014 / 0.046 / **0.775** |
| viol1 / viol / viol1_pad | 0.378 / 0.296 / 0.429 | 0.395 / 0.187 / 0.473 |
| real sim offset 25 | 84% | **82%** |
| offset 50 | 64% | **62%** |
| offset 100 | 58% | **18%** |
| first_terminal_distance 25 / 50 / 100 | 0.088 / 0.272 / 1.120 | 0.076 / 0.304 / 1.084 |

Paired: critic - no-critic = +2 (p=1.0) / +2 (p=1.0) / **+40 [+26, +54] p<0.0001 (21 vs 1)** at
offsets 25 / 50 / 100. LePlanner - no-critic = +14 (p=0.04) / +6 (n.s.) / +6 (n.s.).

- **The critic is what makes far goals work.** Within the 5-block imagination window (q <= 5,
  i.e. offset-25-sized subgoals) the reward-only actor is as good as SHAC, even slightly better in
  imagination (arr_q1 0.014). Beyond it, the actor has no signal about goals it cannot reach within
  5 blocks (arr_q20 0.775 vs 0.216). At offset 100 it falls back to LePlanner's level (18 vs 24,
  n.s.), and SHAC beats it by 40 points.
- With the 4A no-support result: on PushT the bounded, EMA-targeted critic is load-bearing for
  long horizons; the support constraint is not load-bearing for success at near goals.

## Phase 4D.3 — no-critic ablation, TwoRoom far goals (`ac_charb_tworoom_H15_nocritic`) — 2026-12-08

`run_phase4.sh 4d_nocritic_tworoom`: the 4B.2 recipe (lambda 0.3, lr 1e-4, q <= 15, 20k steps) with
`--no-critic` (so the warmup flag is moot). **51.2 GPU-min**, no crash. Best = final (step 20000).
Val (imagined): arr_q1 0.082, arr_q5 0.057, arr_q15 0.121 (SHAC 0.092 / 0.059 / 0.080); viol1 0.226,
viol 0.420, viol1_pad 0.040.

| offset | LePlanner | SHAC 4B.2 | **no critic** | LePlanner - no critic | SHAC - no critic | cross-room (no critic) |
|---|---|---|---|---|---|---|
| 25 | 98% | 100% | **100%** | -2, p=1.0 | 0 (0 vs 0) | 11/11 |
| 50 | 88% | 98% | **98%** | -10, p=0.06 | 0 (0 vs 0) | 22/23 |
| 75 | 78% | 98% | **98%** | **-20 [-32, -10] p=0.002** | 0 (1 vs 1) | 36/37 |

first_terminal_distance: 0.054 / 0.052 / 0.322 (SHAC 0.055 / 0.055 / 0.321).

- **On TwoRoom the critic is not needed**: the reward-only actor matches SHAC episode for episode
  (49/50 identical at offset 75), although its imagined q15 distance is worse (0.121 vs 0.080).
  Under rh=1 replanning, greedily shrinking a 5-block latent distance is enough to route through the
  door; the TwoRoom latent distance apparently already points the way (Gate A's 2k-step failure
  was the untrained critic *hurting*, not a missing long-horizon signal). Contrast PushT, where the
  critic is worth +40 at offset 100 (4D.2).

## Phase 4B–4D summary — 2026-12-08

All runs: charbonnier(0.05), gamma 0.97, pad 0.25, capped critic, 20k SHAC steps or
wall-clock-matched PPO; real sim 50 eps, seed 42, rh=1, budget 2x offset; p = paired McNemar vs
LePlanner. **Training GPU-min: 352** (51.0 + 50.4 + 51.1 + 50.4 + 49.1 + 49.1 + 51.2), plus ~25 min
of gates; queue 01:02 -> 07:21, zero crashes, zero failed evals. Final checkpoints shown (best ckpts
within one or two episodes, never significantly different).

PushT (LePlanner horizon = 25 steps):

| offset | LePlanner | SHAC q<=20 | PPO q<=20 (= wall-clock) | SHAC no-critic | SHAC q<=5 (4A) | SHAC q<=5 lambda 0 |
|---|---|---|---|---|---|---|
| 25 | **96** | 84 (p=.07) | 70 (p=.001) | 82 (p=.04) | 80 (p=.02) | 78 (p=.01) |
| 50 | **68** | 64 (p=.69) | 58 (p=.30) | 62 (p=.51) | 44 (p=.002) | — |
| 100 | 24 | **58 (p=.0009)** | 42 (p=.08) | 18 (p=.58) | 12 (p=.15) | — |

TwoRoom (LePlanner horizon = 25 steps):

| offset | LePlanner | SHAC q<=15 (+warmup) | PPO q<=15 | SHAC no-critic |
|---|---|---|---|---|
| 25 | 98 | 100 (p=1) | 100 (p=1) | 100 (p=1) |
| 50 | 88 | 98 (p=.06) | **100 (p=.03)** | 98 (p=.06) |
| 75 | 78 | **98 (p=.002)** | **98 (p=.002)** | **98 (p=.002)** |

Every TwoRoom gain over LePlanner is a cross-room goal; same-room is 100% for all planners.

Findings:
1. **Beyond-horizon goals: reward-only RL beats LePlanner on both envs**, given far-goal training:
   PushT offset 100 58% vs 24%; TwoRoom offset 75 98% vs 78%, both significant. Within LePlanner's
   horizon it stays ahead on PushT (96 vs 84 at 25, n.s.) and ties on TwoRoom.
2. **SHAC vs PPO at equal wall-clock**: SHAC >= PPO everywhere. PushT +14 / +6 / +16 (each n.s.,
   consistent sign, PPO's imagined distances ~2x worse with 1.7x the transitions); TwoRoom tied at
   the ceiling. PPO's std collapsed (0.37 -> 0.04-0.06) despite ent 1e-3, and clipfrac rose to
   0.31-0.42 mid-run, above the Gate B band; a stronger entropy term or a std floor is the obvious
   next PPO knob. SHAC needed a critic warmup on TwoRoom; PPO did not.
3. **Critic**: load-bearing for PushT far goals (+40 at offset 100), irrelevant on TwoRoom, and
   *harmful* on TwoRoom until warmed up (Gate A).
4. **Support constraint**: not load-bearing for real-sim success on PushT near goals (80 vs 78), even
   though without it ~100% of imagined blocks leave the expert support. E1's gap was closed by the
   reward / gamma / padding / critic changes. Untested: support at far goals, and which of those
   four changes matters.
5. Caveats: one training seed per cell; all comparisons are 50 paired episodes (2 pts each).
   TwoRoom is at the ceiling for every RL variant, so it cannot rank them.

## Final pass — setup (2026-12-08)

Scope: Tier 0 zero-training evals, then Run 1 (piecewise LePlanner q<=20), Run 2 (stabilized PPO
q<=20), Run 3 (PushT far SHAC, lambda 0). All on the local RTX 5080 Laptop GPU: the remote A6000
was already ~84% busy with another user's job and has 27 GB free disk (the 44 GB PushT eval h5
cannot live there), so nothing ran remotely. `rl_based_planner/run_final.sh` (stages `tier0`,
`run1`, `run2_sanity`, `run2`, `run3`); queue log `data/runs/final_queue.log`.

Code changes (all 34 tests pass: `rl_based_planner/` 30 + `scripts/test_arrival_hold.py` 4):
- `scripts/eval_controller.py`:
  - `--actor-direct` (with `--horizon 1`): the actor emits block 1 from `act(ctx, past, goal)`
    with 0 world-model calls. Its actions are identical to the imagine path at rh=1: 84% on the
    same 50 episodes, per-episode equal.
  - `--full-budget`: episodes run the whole budget instead of freezing at first success, and
    success is recorded every step. Outputs `first_arrival_steps`, `median_first_arrival`,
    `held_to_end` / `hold_rate` (of episodes that reached the goal, the fraction inside tolerance
    at every step from first arrival to the end) and `final_success_rate`. Success (ever reached)
    is the harness rule.
    - Gotcha fixed: `WorldModelPolicy` treats envs with `info['terminated']` as dead and feeds
      them NaN actions (policy.py ~l.443/525). The default harness never steps them again, but a
      full-budget run must clear the flag, or the physics goes NaN and hold reads 0.
  - Solver timing: CUDA-synchronized wall-clock per solver call (`solver_ms_median`,
    `solver_seconds_per_episode`) and `predictor_calls_per_solve`.
- `rl_based_planner/paired.py`: `@rh{N}`, `+direct`, `+fb` label suffixes, so execution modes
  don't overwrite each other.
- `rl_based_planner/tier0_table.py`: the promptness / hold / latency table.
- `lejepa_control/losses.py`: docstring only. `arrival_hold_loss` already clamps q to [1, H], so
  q >= H is already plain d_H with hold 0; that is the piecewise rule.
  `scripts/test_arrival_hold.py` checks exact equality with the literal definition for q <= H,
  pure d_H (gradient on block H only) for q > H, and the routing in `refinement_loss`.
- `rl_based_planner/train_ppo.py`:
  - `--min-std` clamps `log_std >= log(min_std)`, in sampling, the loss and the logged std.
  - `--target-kl`: before each minibatch step, if mean((r-1) - log r) > 1.5 * target_kl, the
    rest of that update's epochs are abandoned.
  - New log column `updates` = fraction of scheduled minibatch steps taken.

## Final pass — Tier 0: zero-training evals (14 min, 10:12 -> 10:26)

### 1. True extrapolation: PushT offset 125, budget 250 (rh=1)

8,888 episodes / 276,639 start states are valid at offset 125, so 50 is fine. Offset 125 is past
every training offset: 4B trained on goals up to 20 blocks = 100 steps, LePlanner up to 25.

| planner | success | vs LePlanner |
|---|---|---|
| LePlanner `ah_hold0.5` | 20 | — |
| **4B SHAC q<=20** | **52** | +32 [+16, +48], p=0.0009 (19 vs 3 discordant) |
| 4D SHAC q<=20 no-critic | 24 | +4, p=0.79 |

SHAC minus no-critic: +28, p=0.0013. Going from offset 100 to 125, SHAC only drops 58 -> 52, and
LePlanner 24 -> 20. **The far-goal advantage holds 25 steps past anything the actor was trained
on**, and it is again the critic that carries it.

### 2. Closed-loop flatness: PushT offset 25, budget 50, rh=5 vs rh=1

| planner | rh=1 | rh=5 (whole 5-block plan open-loop) | rh1 - rh5 |
|---|---|---|---|
| LePlanner `ah_hold0.5` | 96 | 88 | +8, p=0.125 (4 vs 0) |
| 4B SHAC (imagine path, H=5) | 84 | 82 | +2, p=1.0 (3 vs 2) |

The SHAC actor is flat under open-loop execution. Its imagined 5-block rollout executes as well as
replanning every block. LePlanner loses 8 (n.s.); the 88% matches its phase-1 open-loop number.
At rh=5 the two are within 6 points (p=0.51).

### 3. Promptness, hold and inference latency (`--full-budget`, rh=1)

Actors run `--actor-direct`; 4B SHAC is also shown through the 5-call imagine path.

| env | offset / budget | planner | success | median steps to first arrival | hold rate (of reached) | in tolerance at end | WM predictor calls / decision | solver ms / decision (median, 50-env batch) | solver s / episode |
|---|---|---|---|---|---|---|---|---|---|
| PushT | 25 / 50 | LePlanner | 94 | 15 | 32/47 = 68% | 88% | 20 | 171.4 | 0.056 |
| PushT | 25 / 50 | 4B SHAC direct | 84 | 14 | 18/42 = 43% | 72% | 0 | 94.6 | 0.043 |
| PushT | 25 / 50 | 4B SHAC imagine | 84 | 14 | 18/42 = 43% | 72% | 5 | 113.5 | 0.048 |
| PushT | 25 / 50 | 4C PPO direct | 70 | 16 | 12/35 = 34% | 44% | 0 | 92.4 | 0.035 |
| TwoRoom | 25 / 50 | LePlanner | 98 | 7 | 45/49 = 92% | 98% | 20 | 173.2 | 0.054 |
| TwoRoom | 25 / 50 | 4B SHAC direct | 100 | 4 | 50/50 = 100% | 100% | 0 | 90.9 | 0.031 |
| TwoRoom | 25 / 50 | 4C PPO direct | 100 | 4.5 | 50/50 = 100% | 100% | 0 | 93.0 | 0.032 |
| TwoRoom | 75 / 150 | LePlanner | 78 | 21 | 27/39 = 69% | 78% | 20 | 170.5 | 0.129 |
| TwoRoom | 75 / 150 | 4B SHAC direct | 98 | 18 | 49/49 = 100% | 98% | 0 | 92.2 | 0.070 |
| TwoRoom | 75 / 150 | 4C PPO direct | 98 | 18 | 47/49 = 96% | 98% | 0 | 93.5 | 0.069 |

Reading the table:
- **Latency.** The solver time includes encoding the 50 observation frames. The direct actor
  (MLP only, 0 WM calls) is about 92 ms per 50-env decision, so that is essentially the encoder
  cost.
  - Planning on top of encoding: LePlanner ~78 ms (20 predictor calls); SHAC's 5-call imagine path
    ~19 ms; the direct actor ~0.
  - Per decision, the RL actor is **1.8x faster end-to-end** and has **no planning cost** beyond
    the encoder.
- **Promptness.** The RL actors reach the goal as fast or faster: PushT 14 vs 15 steps; TwoRoom
  4 vs 7 at offset 25 and 18 vs 21 at 75.
- **Hold.** On PushT the RL actors hold worse than LePlanner: 43% (SHAC) and 34% (PPO) vs 68%
  stay in tolerance from first arrival to the end; 72% / 44% vs 88% are in tolerance at the last
  step. LePlanner's arrival+hold objective has an explicit hold term. The RL reward only rewards
  being close, and with gamma 0.97 and an H=5 window it doesn't strongly penalize pushing through
  the T after touching tolerance. On TwoRoom (point agent, no object) all hold >= 92%. This
  matters only for evaluations that score the final state; the harness scores first arrival.
- Full-budget success equals the default harness on 8 of 9 rows, per episode. The exception,
  LePlanner PushT q25 (94 vs 96, episode 15), is LePlanner run-to-run noise; see the next
  section.

### LePlanner is not run-to-run deterministic (found during Tier 0)

Same checkpoint, seed, episodes and harness:

| offset | runs | flipped episodes |
|---|---|---|
| 25 | 96 / 92 / 94 (full-budget) | {14, 15} |
| 100 | 24 / 26 | {4} |
| 125 | 20 / 18 | {46} |

- Dropout is off (`.eval()`) and nothing is sampled, so this is GPU kernel nondeterminism (most
  likely the attention fast path, or reductions in the 20-call refinement) amplified on borderline
  episodes.
- Every actor row reproduced per episode exactly: 9/9 direct and full-budget comparisons, plus
  imagine == direct.
- **Effect:** LePlanner numbers carry about ±1 episode (±2 points) of execution noise on top of the
  50-episode sampling noise. No conclusion changes (offset 100: 24-26 vs SHAC 58; offset 125: 18-20
  vs 52). Reported LePlanner numbers stay the original rows.

## Final pass — Run 1: piecewise LePlanner, PushT, goals <= 20 blocks, H=5 (`leplanner_piecewise_q20`)

Recipe: `ah_hold0.5` exactly (IterativeController K=3, batch 128, lr 3e-4, lambda_support 0.01,
arrival+hold w=0.5, 20k steps), except `--curriculum 0:20`: goals 1..20 blocks from step 0
instead of the 2 -> 3 -> 5 curriculum. That is SHAC 4B's goal distribution. q >= H is scored as
plain d_H (piecewise rule, test above).

**108.4 GPU-min** (10:31 -> 12:20, solo, 3.1 it/s). Final train viol 0.36 (fraction of refined
imagined blocks over c95). Validation is on goals <= 5, the same as `ah_hold0.5`:

| | val terminal | val arrival |
|---|---|---|
| `ah_hold0.5` | 0.0226 | 0.0156 |
| piecewise q<=20 | 0.0239 | 0.0159 |

Training on 4x farther goals cost nothing within the horizon. No loss anomaly: arrival < terminal
throughout, monotone.

Real sim (50 eps, seed 42, rh=1, budget 2x offset):

| offset | LePlanner `ah_hold0.5` | **LePlanner piecewise q<=20** | 4B SHAC q<=20 | piecewise - original | piecewise - SHAC |
|---|---|---|---|---|---|
| 25 | 96 | 90 | 84 | -6, p=0.45 (2 vs 5) | +6, p=0.51 |
| 50 | 68 | 78 | 64 | +10, p=0.23 (8 vs 3) | +14, p=0.12 |
| 100 | 24 | **68** | 58 | **+44 [+26, +60], p=2.7e-5** (25 vs 3) | +10, p=0.36 |
| 125 | 20 | **66** | 52 | **+46 [+30, +62], p=5.6e-6** (25 vs 2) | +14, p=0.14 |

first_terminal_distance (imagined, at the H=5 plan end): 0.019 / 0.085 / 0.458 / 0.611.

**This changes the headline.** Given the same far-goal training distribution, the supervised
LePlanner objective is at least as good as reward-only SHAC at every offset. It is numerically
ahead by 6-14 points, none significant. So the Phase-4B "RL beats LePlanner beyond its horizon"
result was a **training-distribution confound, not an RL advantage**: original LePlanner never
saw goals past 5 blocks. Training on them with nothing more than the q >= H -> d_H rule lifts it
+44 / +46 at offsets 100 / 125. What survives for RL is the per-decision cost (no world-model
calls at deploy, Tier 0.3) and flatness under open-loop execution (Tier 0.2); the success claim
does not. Cost: 108 GPU-min for LePlanner vs 51 for SHAC.

## Final pass — Run 2: stabilized PPO, PushT q<=20 (`ppo_pusht_q20_fixed`)

New flags: `--min-std 0.1` (log_std clamped at log 0.1) and `--target-kl 0.02` (abandon the
update's remaining epochs when a minibatch's approx KL > 0.03, checked before its step).
Everything else is 4C: charbonnier, lambda 1.0, lr 1e-4, 2 epochs x 4 minibatches, ent 1e-3,
1024 envs x 5 blocks, `--time-budget-min 51.0`.

Sanity check (`gate_ppo_fixed`, 500 iters, 1.7 min):
- clipfrac 0.04 -> 0.13 -> 0.11, inside the 0.05-0.20 band.
- KL 0.004-0.010; the gate trimmed some updates before iter 250 (79-100% of minibatch steps
  taken).
- std 0.25: the floor is not binding yet at 500 iters, as expected, since 4C's std collapse came
  later.

Full run: **51.1 GPU-min, 17,351 iters (4C: 17,153), 88.8M transitions**, no crash.
- std reached the 0.1 floor at ~iter 6k and stayed there; 4C fell to 0.04.
- clipfrac max 0.157 (4C peaked at 0.31).
- The KL gate was active mid-run (55-75% of minibatch steps taken around iters 4k-8k), mean
  84% over the run.
- **The diagnostics Gate B asked for are now healthy for the whole run.**

| | arr_q1 | arr_q5 | arr_q20 | dH | viol1 | viol |
|---|---|---|---|---|---|---|
| 4C PPO | 0.049 | 0.106 | 0.404 | 0.280 | 0.324 | 0.193 |
| **Run 2 PPO** | 0.080 | 0.126 | 0.395 | 0.305 | 0.220 | 0.103 |
| 4B SHAC | 0.028 | 0.052 | 0.216 | 0.164 | 0.378 | 0.296 |

(Imagined validation, final checkpoints.)

Real sim (50 eps, seed 42, rh=1, budget 2x offset). Best = iter 14,000 (by arr_q20).

| offset | 4B SHAC | 4C PPO | **Run 2 final** | Run 2 best | Run 2 final - 4C | Run 2 final - SHAC |
|---|---|---|---|---|---|---|
| 25 | 84 | 70 | 62 | 60 | -8, p=0.34 | **-22, p=0.013** |
| 50 | 64 | 58 | 52 | 42 | -6, p=0.61 | -12, p=0.21 |
| 100 | 58 | 42 | 30 | 40 | -12, p=0.18 | **-28, p=0.0005** |

Run 2 final vs LePlanner `ah_hold0.5`: -34 (p<1e-4) / -16 (p=0.08) / +6 (p=0.61).

**Stabilizing PPO did not help; if anything it hurt (-6 to -12, n.s.).** The 4C std collapse was
not what held PPO back. Keeping exploration noise at std >= 0.1 cost near-goal precision: imagined
arrival at q=1 is 0.080 vs 0.049, and success at offset 25 is 62 vs 70. Far goals (arr_q20) are
unchanged, and the policy stays closer to the expert support (viol1 0.22 vs 0.32).
- **SHAC > PPO is now firmer**: SHAC beats the best-behaved PPO by 22 / 12 / 28, two of three
  significant, at equal wall-clock.
- The gap is the estimator (BPTT through the world model vs likelihood-ratio over a 10-dim
  action), not PPO hyperparameter pathology.

## Final pass — Run 3: PushT far SHAC without support (`ac_charb_pusht_q20_nosup`)

4B's exact recipe (charbonnier 0.05, gamma 0.97, target-alpha 0.2, pad 0.25, chain 1, capped
critic, goals <= 20 blocks, 20k steps) with `--lambda-support 0.0`. The density model is still
loaded, so violations are measured. **51.7 GPU-min**, 51.2M imagined transitions, no crash. Its
evals overlapped nothing; the queue was sequential.

| | arr_q1 | arr_q5 | arr_q20 | dH | viol1 | viol |
|---|---|---|---|---|---|---|
| 4B SHAC lambda 1.0 | 0.028 | 0.052 | 0.216 | 0.164 | 0.378 | 0.296 |
| **Run 3 lambda 0** | 0.027 | 0.057 | **0.196** | **0.124** | 0.993 | 0.985 |

(Imagined validation, final checkpoints.)

Real sim (50 eps, seed 42, rh=1, budget 2x offset). Best = step 16,000.

| offset | 4B lambda 1.0 | **Run 3 lambda 0 final** | Run 3 best | Run 3 final - 4B | Run 3 final - LePlanner `ah_hold0.5` |
|---|---|---|---|---|---|
| 25 | 84 | 80 | 78 | -4, p=0.73 | -16, p=0.02 |
| 50 | 64 | 56 | 54 | -8, p=0.48 | -12, p=0.18 |
| 100 | 58 | 40 | 32 | **-18 [-32, -4], p=0.035** (3 vs 12) | +16, p=0.08 |

**The support constraint is load-bearing at far goals, and this is model exploitation.**
- Without it, the actor's imagined far-goal distances get *better* (dH 0.124 vs 0.164, arr_q20
  0.196 vs 0.216) while real success at offset 100 drops 18 points (26 for best).
- 99% of imagined blocks leave the expert support, so the far-goal gains are in regions where
  the world model is wrong.
- Near goals it is not load-bearing (-4 at offset 25, matching 4D's 80 vs 78 at q<=5).
- This closes 4D's open question: support matters exactly where rollouts are long enough to
  compound model error.

## Final pass — summary (2026-12-08)

Training GPU-min this pass: **211.2** (Run 1 108.4 + Run 2 51.1 + Run 3 51.7), plus 1.7 for the PPO
sanity check. Evals: Tier 0 14 min plus ~3 min of LePlanner reruns. Queue 10:12 -> 14:27; zero
crashes, zero failed evals. All on the local RTX 5080 Laptop. Tests: 34 pass.

PushT, rh=1, budget 2x offset, 50 paired episodes, final checkpoints:

| offset | LePlanner (q<=5) | **LePlanner piecewise q<=20** | SHAC q<=20 | SHAC q<=20 lambda 0 | SHAC q<=20 no-critic | PPO q<=20 (4C) | PPO q<=20 stabilized |
|---|---|---|---|---|---|---|---|
| 25 | **96** | 90 | 84 | 80 | 82 | 70 | 62 |
| 50 | 68 | **78** | 64 | 56 | 62 | 58 | 52 |
| 100 | 24 | **68** | 58 | 40 | 18 | 42 | 30 |
| 125 | 20 | **66** | 52 | — | 24 | — | — |

Revised conclusions (supersede Phase 4B-4D finding 1):
1. **The beyond-horizon advantage is a training-distribution effect, not an RL effect.**
   - Trained on the same goals (<= 20 blocks), LePlanner with the piecewise arrival / d_H loss
     matches or beats reward-only SHAC at every PushT offset: +6 / +14 / +10 / +14, all n.s.
   - It beats original LePlanner by +44 / +46 at offsets 100 / 125 (p < 1e-4).
   - Not run here: the TwoRoom piecewise LePlanner. TwoRoom's RL gain over LePlanner (98 vs 78 at
     offset 75) should be presumed the same confound until checked.
2. **What remains distinctively RL:**
   - (a) A reactive policy with 0 world-model calls at deploy: ~92 ms vs ~171 ms per 50-env
     decision, i.e. no planning cost beyond the encoder.
   - (b) Flat under open-loop execution: rh=5 costs SHAC 2 points vs LePlanner's 8.
   - (c) It learns from reward alone, with no relabeled-goal supervision.
3. **SHAC > PPO is robust.** SHAC beats both the original and the stabilized PPO at equal
   wall-clock. Stabilizing PPO (std floor 0.1, KL early stop) fixed every diagnostic but lowered
   success by 6-12 points, so PPO's deficit is the estimator, not a tuning pathology.
4. **Critic and support are both load-bearing for far goals on PushT**: -40 and -18 at offset 100
   without them. Neither matters near the goal, and the critic does not matter on TwoRoom.
   Without support, the far-goal actor exploits world-model error: imagined distance improves
   while real success drops.
5. **Weaknesses of the RL actors:**
   - Worse hold on PushT: 43% (SHAC) / 34% (PPO) vs 68% (LePlanner) stay in tolerance after
     first arrival.
   - Worse within-horizon success on PushT: 84 vs 96, n.s.
6. Caveats:
   - One training seed per cell; 50 paired episodes (2 points each).
   - LePlanner evals vary by about ±1 episode run-to-run (GPU nondeterminism); actor evals
     reproduce exactly.
   - Run 1 took 2.1x SHAC's GPU time (108 vs 51 min). It was not wall-clock-matched; the spec
     fixed 20k steps for both.

## PushT train/val split leaks every base demo — 2026-12-08

`split_episodes` (lejepa_control/data.py) takes a random 5% of episode indices. PushT stores the
101 replays of each demo contiguously (all 185 blocks of 101 have one constant length), so with
demo = ep_idx // 101: 934 val episodes cover **185/185 demos, and all 185 also appear in train**.
Cached validation distances (controller val, actor `arr_q*`) are therefore optimistic for every
planner. No conclusion here uses them for selection; all comparisons are real-sim success. Not
tested: whether this explains any specific val-vs-sim gap.

## Final pass — Run 4: far-goal LePlanner, TwoRoom, goals <= 15 blocks, H=5 (`leplanner_tworoom_q15`)

Recipe: `controller_tworoom`'s exact settings, read from its checkpoint (IterativeController K=3,
batch 32, lr 1e-4, lambda_support 0.01, 20k steps, **terminal-only loss: `arrival_hold` False**),
except `--curriculum 0:15`: goals 1..15 blocks from step 0 instead of its 2 -> 3 -> 5 curriculum.
That is SHAC 4B TwoRoom's goal distribution. `run_final.sh run4`.

Note: the original TwoRoom LePlanner was never trained with arrival+hold. Every earlier TwoRoom
"LePlanner" number is the terminal-only objective.

**81.6 GPU-min** (15:04 -> 16:26, solo, 4.1 it/s). It learned from step 0 without a curriculum
(train terminal 1.79 at 500 -> 0.10 at 20k). Validation (goals <= 5): terminal 0.070 vs
`controller_tworoom` 0.060; arrival 0.77 vs 0.24.

Real sim (50 eps, seed 42, rh=1, budget 2x offset):

| offset | LePlanner original (q<=5) | **LePlanner q<=15** | 4B SHAC q<=15 | q15 - original | SHAC - q15 |
|---|---|---|---|---|---|
| 25 | 98 | **64** | 100 | **-34 [-48, -22], p<1e-4** (0 vs 17) | +36, p<1e-4 |
| 50 | 88 | **58** | 98 | **-30 [-44, -18], p=1e-4** (0 vs 15) | +40, p<1e-4 |
| 75 | 78 | **48** | 98 | **-30 [-42, -18], p=1e-4** (0 vs 15) | +50, p<1e-4 |

Room split (same-room / cross-room):

| offset | original | q<=15 | SHAC 4B |
|---|---|---|---|
| 25 | 39/39, 10/11 | **26/39**, 6/11 | 39/39, 11/11 |
| 50 | 27/27, 17/23 | **17/27**, 12/23 | 27/27, 22/23 |
| 75 | 13/13, 26/37 | **8/13**, 16/37 | 13/13, 36/37 |

**Far-goal training hurts LePlanner on TwoRoom, the opposite of PushT.** It never succeeds where
the original fails (0 discordant pairs that way at any offset), and it now fails *same-room* goals
(62-67%), which every other planner solves 100%.

Failure mode (from `terminal_distance_trace`, which after the first replans is dominated by the
episodes still running, i.e. failures — survivorship-weighted, read as a description of failures,
not a comparison of means): the q<=15 planner starts closer than the original
(first_terminal_distance 0.080 vs 0.105 at offset 25; 0.505 vs 1.155 at 75), then its failing
episodes sit at a flat imagined plan-end distance of ~0.13 (offset 25) / ~0.52 (offset 75) for the
rest of the budget. The original's failures sit at ~1.33 / ~1.9 (wrong room). So the new failures
are stalls near the goal, not navigation failures. That matches the terminal-only-loss stall
diagnosed in phase 1 (lejepa_control/progress.md Exp. 1b: asymptotic approach that never lands in
tolerance at rh=1). Hypothesis, not tested: with 2/3 of training goals out of reach, the
terminal-only d_H objective dominates and the planner never learns to close the last gap.

**What this changes:**
- TwoRoom's RL advantage (98 vs 78 at offset 75) is **not** explained by goal distribution for this
  LePlanner recipe: training it on SHAC's goals made it worse, not better. SHAC beats both TwoRoom
  LePlanner variants we trained.
- The PushT conclusion (matched-goal LePlanner >= SHAC) used **arrival+hold**; this TwoRoom control
  used **terminal-only**. The two controls are not the same objective, so this does not show
  RL > LePlanner on TwoRoom in general.
- Untested and the clean next control: TwoRoom LePlanner with arrival+hold (hold 0.5), goals <= 15.

## Final pass — Run 5: evals only, filling Table 2's blank PushT cells (2026-12-08)

`bash rl_based_planner/run_final.sh run5`: final checkpoints (`actor_critic.pt`), 50 eps, seed 42,
rh=1, budget 2q, out `data/runs/eval_rl`. No training. Paired exact McNemar via
`rl_based_planner/paired.py` against original LePlanner (`ah_hold0.5`) and SHAC far (`ac_charb_pusht_H20`).

| run | @50 | @100 | @125 |
|---|---|---|---|
| Naive SHAC near (`ac_plain_H5`) | 42 (vs orig p=.004, vs SHAC-far p=.027) | 6 (p=.012 / <1e-4) | 0 (p=.002 / <1e-4) |
| SHAC near (`ac_charb_H5`) | (44, existing) | (12, existing) | 6 (p=.092 / <1e-4) |
| SHAC no support near (`ac_charb_H5_nosupport`) | 46 (p=.013 / .064) | 12 (p=.109 / <1e-4) | 4 (p=.039 / <1e-4) |
| SHAC no support far (`ac_charb_pusht_q20_nosup`) | | | 36 (p=.077 / .057) |
| PPO far (`ppo_charb_pusht_H20`) | | | 30 (p=.36 / .019) |
| PPO stabilized far (`ppo_pusht_q20_fixed`) | | | 30 (p=.33 / .0074) |

- Near-goal-trained actors collapse past the training horizon (0–6% at @125), with or without support.
- Support at far goals: 52 -> 36 at @125 (p=.057), same direction as @100 (58 -> 40, p=.035).
- Write-up Table 2: dagger (p<.05 vs SHAC far) now applied to near-goal rows too; it had been
  left off them before (e.g. SHAC near @100 12 vs 58, p<1e-4).

## Reward audit on real-simulator trajectories (2026-12-09)

`py rl_based_planner/reward_audit.py --groups 1500 --out data/runs/reward_audit` (~25 min).
Replaces Table 1's single mean imagined profile with ground truth. 1,498 PushT (start, goal = expert
state 25 steps later) pairs, t >= 10 so policies get real history; 22 candidates each: expert,
expert + smooth noise (6 scales), expert stopped after k actions, 0.7x/1.3x speed, and the
closed-loop naive SHAC (`ac_plain_H5`), final near-goal SHAC (`ac_charb_H5`) and LePlanner
(`ah_hold0.5`), all replanning from encoded real frames. Every candidate is replayed from the
identical state (block velocity zeroed: `_set_state` does not reset it), then holds still 25
steps. Label = real success (harness rule). d = latent distance of encoded *real* frames to the
goal latent, so no world-model error enters. Return J = sum_{b<=10} g^(b-1) r(d_b) + tail.
Sanity: expert replay 20/20 success; encoded sim render vs cached dataset latent d = 0.004.

Success in this protocol: expert 100, LePlanner 92, final SHAC 86, naive SHAC 69, stop23 71,
random candidate 27.

**Expert succeeds, naive SHAC fails (459 pairs): how often does the reward score the failure higher?**

| | gamma 0.9 | gamma 0.97 |
|---|---|---|
| squared -d | 75 (16.3%) | 16 (3.5%) |
| Charbonnier | 17 (3.7%) | 2 (0.4%) |
| -log(d+0.02) | 7 (1.5%) | 1 (0.2%) |

Top pick (highest-return candidate) fails: squared/0.9 3.5%, Charbonnier/0.97 0.3%
(log/0.9 0.6%). Pairwise AUC over all success/failure pairs is ~0.93 for every reward — dominated
by easy pairs (noise, early stops), not informative.

- **The confound is separable here:** at gamma 0.9 the shape change alone cuts wrong preferences
  75 -> 17; with -d the gamma change alone cuts 75 -> 16; together 2. Both changes matter about
  equally, and they compound.
- **The 75 wrong pairs are rush-and-stall in real frames:** naive d 1.50 -> 0.62 -> 0.24, then
  flat at 0.16; expert 1.37, 1.06, 0.66, 0.24, lands at 0.005. Mostly late arrival, not a literal
  detour (only 27% of these expert profiles rise above the start distance). Squared distance at
  gamma 0.9 pays more for the early lead than for the final precision.
- **But this explains only a minority of naive SHAC's real failures.** In the other 384 pairs
  every reward prefers the expert; naive SHAC's failures there end far from the goal (median final
  d 0.83, vs 0.16 in the wrong pairs). Imagination said naive SHAC stalls at 0.063; reality is
  mostly worse than that, which points to world-model exploitation (no support penalty, actions
  ~2.6x expert size; E1 audit C) rather than reward ranking. Not tested directly here.

## Model-error audit: imagined vs real for the same actions (2026-12-09)

`rl_based_planner/model_error_audit.py`, output in `data/runs/model_error_audit/` (npz, summary
json, figure), log `data/runs/model_error_audit.log`. 800 PushT start/goal pairs (q = 5 blocks,
seed 1), 17 action sequences each (expert, expert + noise 0.05-0.4, stopped at 8-23 actions,
0.7x/1.3x speed, and the real executed actions of closed-loop naive SHAC, final SHAC and LePlanner).
Each sequence is run twice from the same state: in the simulator (frames encoded at every
block boundary) and in the frozen predictor (autoregressive from the same 3 cached latents + 2 past
blocks, as `LatentEnv` does in SHAC training). Policy actions are replayed *open loop* in
imagination, so this isolates model error from policy reaction. 13,600 rollouts, 16 min.
Encoder floor (sim render vs cached latent): 0.0027.

**Prediction error after b blocks, ||z_hat_b - z_b||^2 / D (mean):**

| actions | b=1 | b=5 | real success | blocks off support (> c95) |
|---|---|---|---|---|
| expert | 0.009 | 0.077 | 100% | 5% |
| expert + noise 0.05 / 0.4 | 0.012 / 0.142 | 0.144 / 0.516 | 40 / 3% | 8 / 99% |
| LePlanner | 0.035 | 0.155 | 93% | 41% |
| final SHAC | 0.051 | 0.197 | 88% | 30% |
| naive SHAC | 0.306 | 0.601 | 72% | 97% |

For scale: typical start-goal d is ~1.5 and the expert ends at real d 0.009.

1. **Error compounds** (expert 0.009 -> 0.077 over 5 blocks, ~9x) and **grows with the support
   score**: mean 5-block error rises monotonically from 0.076 (lowest NLL decile) to 0.62 (highest),
   0.10 for sequences entirely inside c95 vs 0.31 for those with any block outside. This directly
   supports the support penalty: off-support actions are 3x less predictable.
2. **Off-support error is NOT directionally optimistic.** At fixed real final distance, sequences
   with off-support blocks have about the same or a *less* optimistic goal-distance gap than
   in-support ones (e.g. real d in [0.3, 0.8): -0.026 vs -0.087). The smoke-test reading
   (25 pairs, "off support -> optimistic") was a confound: off-support sequences end farther away,
   and the model is optimistic about every far outcome (next point).
3. **The model compresses goal distance toward the middle.** Imagined d at block 5 vs real:
   real < 0.03 -> imagined 0.069 (pessimistic: the model never predicts the last bit of precision;
   expert real 0.009, imagined 0.072); real > 0.8 -> imagined 1.42 vs 1.62 (optimistic). Overall
   slope 0.86, correlation 0.93.
4. **Policy failures are where the model is fooled — the exploitation signature.** Compared with
   scripted sequences that end equally far, policy-chosen actions look much better in imagination
   when they fail. Median imagined - real gap for real d in [0.8, 3): scripted -0.13 (n=7760),
   LePlanner -0.22 (n=15), final SHAC -0.57 (n=18), naive SHAC -0.75 (n=157). Naive SHAC real
   failures: median real d 0.98, imagined 0.36. Every planner optimizes against the model, so its
   failures are selected for model error (winner's curse); naive SHAC, with no support penalty,
   has ~10x as many such far failures as either support-constrained planner. Near the goal
   (real d < 0.1) all sources agree with the scripted curve.
5. **Ranking survives, top choice does not.** Per pair, Spearman between imagined and real
   returns over the 17 candidates is 0.91 (charbonnier/0.97). But the imagined top-1 matches the
   real top-1 in only 33% of pairs; on pairs with mixed outcomes, picking by imagination succeeds
   94% vs 99.75% picking by reality. (Imagined top-1 is LePlanner 31%, expert 30%, final SHAC 18%.)

**Takeaways for the write-up:** (a) the "world-model exploitation" explanation for naive SHAC's
far failures is now measured, not inferred (point 4), (b) the support penalty is justified by
error magnitude, not by an optimism bias (points 1-2), (c) the pessimistic floor at small d
(point 3) means imagination cannot reward the final precision PushT's success test needs — one
plausible reason all latent planners stall a little short of the goal.

Caveats: real latents come from the same encoder (floor 0.0027); open-loop replay of closed-loop
policy actions understates the compounding a policy would add when reacting to its own imagined
states; 5-block horizon only; PushT only. Policy-failure bins for final SHAC / LePlanner are small
(n=15-18) because those policies rarely end far away.
