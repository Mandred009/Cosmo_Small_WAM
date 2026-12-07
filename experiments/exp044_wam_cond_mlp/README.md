# exp044: residual conditioning MLP (PR #21)

**Status:** done (no effect: 83.1% vs 83.8% at the same epoch)
**Date:** 2026-12-05
**Builds on:** exp025 (LIBERO 81.4%); same data, split, VAE, seed and 91 epochs

## Goal

Evidence for PR #21 (issue #12, by `hhshah2809`). The six global conditioning embeddings
(observation timestep, action timestep, instruction, past actions, state, history-noise level)
are summed into one adaLN vector. The PR adds an optional MLP that mixes them before adaLN.
Does that improve the closed-loop LIBERO policy over exp025?
exp034 (condition tokens) lowered the losses but cost 11 points in closed loop, so the
benchmark is the deciding metric, not the validation loss. The PR is merged only if it helps.

## Changes from the base config (= exp025 recipe)

- `wam.model.cond_mlp`: false -> true. Each embedding gets its own LayerNorm. The six are
  concatenated (6 × 512) and passed through the MLP (2 layers, hidden width 512, SiLU). The
  MLP output is added to the plain sum as a zero-initialized residual, so training starts
  from exactly the exp025 conditioning.
- Code: PR #21 head `45a66a1`, run from a separate worktree
  (`/home/mandy/Cosmo_Small_WAM_pr21`). `main` itself is unchanged.
- Everything else as exp034: exp008 VAE, `config.yaml` defaults (exp025 recipe), trained from scratch.

## Commands

Training from the main repo (data and runs are relative to it), using the PR's code. The
benchmark must run from the PR worktree: `benchmark_sim.py` starts `eval_sim.py` relative to the
working directory, so from the main repo it would run `main`'s code, which cannot load the MLP
(`runs` and `data` are symlinked into the worktree).

```bash
set -o pipefail
mkdir -p runs/exp044_wam_cond_mlp
.venv/bin/python ../Cosmo_Small_WAM_pr21/train_wam.py --config ../Cosmo_Small_WAM_exp/experiments/exp044_wam_cond_mlp/config.yaml 2>&1 | tee runs/exp044_wam_cond_mlp/wam.log
.venv/bin/python ../Cosmo_Small_WAM_pr21/eval_wam.py runs/exp044_wam_cond_mlp
cd ../Cosmo_Small_WAM_pr21 && export LIBERO_CONFIG_PATH=../Cosmo_Small_WAM/.libero NUMBA_CACHE_DIR=../Cosmo_Small_WAM/.cache/numba
../Cosmo_Small_WAM/.venv/bin/python benchmark_sim.py runs/exp044_wam_cond_mlp --checkpoint best.pt --mode policy
../Cosmo_Small_WAM/.venv/bin/python benchmark_sim.py runs/exp044_wam_cond_mlp --checkpoint last.pt --mode policy
# like-for-like baseline: exp025's final checkpoint (main's code, from the main repo)
cd ../Cosmo_Small_WAM && .venv/bin/python benchmark_sim.py runs/exp025_wam_chunk8_dropout --checkpoint last.pt --mode policy
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| WAM | 53,967,694 | 53,967,694 | exp025: 52,125,518; + 6 LayerNorms (6,144) and the MLP (1,836,032) |

## Results

**Training.** Losses track exp025 closely at every epoch (epoch 52: val total 0.551 vs 0.557,
val policy MSE 0.0223 vs 0.0221). Final (epoch 91) val total 0.570 vs 0.576. `best.pt` (lowest
sampled val policy MSE on 256 windows) = **epoch 13** (0.0197), an early noisy dip.

**LIBERO benchmark** (36 training tasks × 50 episodes, policy mode):

| model | spatial | goal | long | object | **all** |
| --- | ---: | ---: | ---: | ---: | ---: |
| exp025 `best.pt` (epoch 77) | 84.2% | 89.3% | 57.8% | 94.4% | 81.4% |
| exp025 `last.pt` (epoch 91) | 84.4% | 90.2% | 64.2% | 96.2% | **83.8%** |
| exp044 `best.pt` (epoch 13) | 70.4% | 67.1% | 30.9% | 84.7% | 63.3% |
| exp044 `last.pt` (epoch 91) | 90.4% | 89.8% | 55.6% | 96.7% | **83.1%** |

Paired over the 36 tasks (`last.pt` vs `last.pt`): mean −0.7 points, t = −0.44; the MLP is
better on 18 tasks, worse on 14, tied on 4. Spatial +6.0, long-horizon −8.6.

**Offline** (`eval_wam.py`, `last.pt`): policy chunk MSE 0.0314 (exp025: 0.0304, older eval version);
world-model rollout pixel error 0.0008 / 0.0033 / 0.0081 at steps 1 / 10 / 50 (copy-last 0.0017 / 0.0080 / 0.0120).

## Conclusion and next steps

The conditioning MLP has no measurable effect on the closed-loop policy: 83.1% vs 83.8% for exp025
at the same epoch, within noise. An earlier +1.7-point reading came from comparing against exp025's
epoch-77 `best.pt` instead of its final checkpoint. A larger MLP was tested in exp045.

**Checkpoint selection is unreliable.** `best.pt` picked epoch 13 here (63.3%), and exp025's
`best.pt` (81.4%) scores below its own `last.pt` (83.8%). The 256-window sampled val policy MSE
is too noisy to choose checkpoints. Compare models at a fixed epoch (`last.pt`) from now on.
The published headline stays exp025 `best.pt` (81.4%).
