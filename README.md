# RL-Based LePlanner

Reward-only, model-based RL controllers trained entirely inside a **frozen**
[LeWorldModel](https://arxiv.org/abs/2603.19312) (LeWM) latent predictor, evaluated in the real
PushT and TwoRooms simulators against LePlanner (an amortized latent planner trained with an
arrival-hold loss).

**Write-up:** [`rl_based_planner/writeup/writeup.pdf`](rl_based_planner/writeup/writeup.pdf)
(2 pages). An extended 3-page version is in
[`writeup_long.pdf`](rl_based_planner/writeup/writeup_long.pdf).

## Headline results (50 paired episodes, seed 42, replanning every block)

| Method (trained on far goals) | PushT @25 | @50 | @100 | @125 | TwoRooms @75 | Train | Inference |
|---|---|---|---|---|---|---|---|
| LePlanner | 90 | 78 | 68 | 66 | 48 | 108 min | 171 ms |
| **SHAC** (this repo) | 84 | 64 | 58 | 52 | **98** | **51 min** | **92 ms** |
| PPO (same wall-clock) | 70 | 58 | 42 | 30 | 98 | 51 min | 92 ms |

The goal distance is in environment actions (`@100` means a goal 100 actions away).
- On PushT, LePlanner trained on the same far goals is ahead at every distance, but not significantly at any.
- On TwoRooms, SHAC's lead holds.

The RL policy makes zero world-model calls at test time. The full scoreboard, ablations and
significance tests are in the write-up.

## What's here

```
rl_based_planner/          the RL controllers (this project)
  latent_env.py            batched goal-reaching env whose dynamics are the frozen LeWM predictor;
                           reward = Charbonnier latent distance - support hinge
  actor_critic.py          actor, value-capped critic, imagination rollout, lambda-returns
  train_actor_critic.py    SHAC: BPTT through the frozen predictor + TD(lambda) critic
  train_ppo.py             PPO in the same latent env (wall-clock matched to SHAC)
  reward_audit.py          Audit 1: does the reward rank *real* simulator outcomes correctly?
  model_error_audit.py     Audit 2: same actions, imagined vs. real (world-model error)
  paired.py, tier0_table.py, summarize_logs.py   paired McNemar stats and result tables
  run_*.sh                 the exact command sequences behind every reported number
  test_*.py                unit tests (tiny random stand-in world model, no assets needed)
  progress.md              append-only experiment log: every run, failure and fix
  writeup/                 LaTeX source, PDFs, figure script
lejepa_control/            LePlanner baseline + shared code (world-model loading, rollout,
                           behavior-density support model, data loading)
scripts/                   LePlanner training/eval harness, latent encoding, density training,
                           paired statistics
results/                   raw per-episode eval results (results.jsonl) and audit outputs
```

## Running it

**Requirements:**
- Python 3.12 and PyTorch with CUDA. Everything reported was measured on one RTX 5080.
- [`stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel), which provides the PushT/TwoRooms environments and the eval harness, plus `stable-pretraining`, `h5py` and `hdf5plugin`.
- The frozen LeWM checkpoints from Hugging Face: `quentinll/lewm-pusht` and `quentinll/lewm-tworooms`. Set `STABLEWM_HOME` to your cache directory; it defaults to `data/swm_home`.

Large artifacts are not in the repo: datasets, cached latents and trained checkpoints. To rebuild
them:

```bash
export PYTHONPATH=. PYTHONUTF8=1
python scripts/encode_latents.py --out data/latents            # cache (latent, action) pairs
python scripts/train_density.py --latents data/latents         # frozen action-support model
bash rl_based_planner/run_phase4.sh 4b_pusht                    # far-goal SHAC on PushT + evals
bash rl_based_planner/run_phase4.sh 4b_tworoom                  # far-goal SHAC on TwoRooms + evals
bash rl_based_planner/run_final.sh run1                         # far-goal LePlanner control
python -m pytest rl_based_planner/test_actor_critic.py rl_based_planner/test_rl_extensions.py
```

The header of each `run_*.sh` lists its stages, and `progress.md` records which stage produced
which number.

## Key findings

1. **Far-goal training, not RL, explains the PushT horizon gains.** Trained on the same goals, LePlanner matches or beats SHAC on PushT. On TwoRooms it does not.
2. **The naive recipe fails for two reasons, measured in the real simulator:**
   - the squared-distance reward sometimes prefers rush-and-stall failures (Audit 1);
   - more often, the policy exploits world-model noise. Optimizing against an unbiased but noisy model selects its optimistic errors, a winner's curse (Audit 2).
3. **The value cap is essential.** An uncapped critic diverged to +5×10⁵ in a task where every reward is ≤ 0. The fix is to parameterize V = −softplus(·).
4. **The support penalty is unneeded near the goal but load-bearing at long horizons:** PushT @100 drops from 58% to 40% without it.
