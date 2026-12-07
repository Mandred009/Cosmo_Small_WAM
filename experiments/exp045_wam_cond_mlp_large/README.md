# exp045: larger residual conditioning MLP (PR #21)

**Status:** done (worse: 80.3% vs 83.8% at the same epoch)
**Date:** 2026-12-06
**Builds on:** exp044 (default MLP: no effect, 83.1% vs exp025's 83.8% at the same epoch)

## Goal

exp044 found no effect from PR #21's conditioning MLP at its default size (2 layers, width 512).
Does more mixing capacity help? If a larger MLP also shows no gain over the exp025 baseline
(final checkpoint, 83.8%), the PR is closed without further size ablations.

## Changes from exp044

- `wam.model.cond_mlp_hidden_dim`: 512 -> 1024
- `wam.model.cond_mlp_layers`: 2 -> 3
- MLP parameters: 4,721,152 (exp044: 1,836,032). Everything else as exp044 (exp025 recipe,
  PR #21 code at `45a66a1`, trained from scratch, 91 epochs).

## Evaluation

Benchmark `last.pt` (epoch 91), compared with exp025 and exp044 `last.pt` at the same epoch. exp044
showed that `best.pt` selection (lowest sampled val policy MSE on 256 windows) is unreliable: it
picked epoch 13 (63.3%), and exp025's `best.pt` (epoch 77, 81.4%) scored below its `last.pt` (83.8%).

## Commands

Training from the main repo; the benchmark from the PR worktree, because `benchmark_sim.py`
starts `eval_sim.py` relative to the working directory (`runs` and `data` are symlinked there):

```bash
.venv/bin/python ../Cosmo_Small_WAM_pr21/train_wam.py --config ../Cosmo_Small_WAM_exp/experiments/exp045_wam_cond_mlp_large/config.yaml 2>&1 | tee runs/exp045_wam_cond_mlp_large/wam.log
cd ../Cosmo_Small_WAM_pr21 && LIBERO_CONFIG_PATH=../Cosmo_Small_WAM/.libero NUMBA_CACHE_DIR=../Cosmo_Small_WAM/.cache/numba \
  ../Cosmo_Small_WAM/.venv/bin/python benchmark_sim.py runs/exp045_wam_cond_mlp_large --checkpoint last.pt --mode policy
.venv/bin/python ../Cosmo_Small_WAM_pr21/eval_wam.py runs/exp045_wam_cond_mlp_large
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| WAM | 56,852,814 | 56,852,814 | exp025: 52,125,518; exp044: 53,967,694 |

## Results

**Training.** Lowest val total of the three runs (0.531 at epoch 20; exp044 0.538). Final (epoch 91)
val total 0.574, val policy MSE 0.0208. `best.pt` = epoch 69 (not benchmarked).

**LIBERO benchmark** (36 training tasks × 50 episodes, policy mode, `last.pt`, epoch 91):

| model | spatial | goal | long | object | **all** | paired vs exp025 (36 tasks) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| exp025 (no MLP) | 84.4% | 90.2% | 64.2% | 96.2% | **83.8%** | |
| exp044 (MLP 2 × 512) | 90.4% | 89.8% | 55.6% | 96.7% | **83.1%** | −0.7, t = −0.44; better 18 / worse 14 |
| exp045 (MLP 3 × 1024) | 89.3% | 87.1% | 50.7% | 94.0% | **80.3%** | −3.5, t = −2.06; better 13 / worse 21 |

**Offline** (`eval_wam.py`, `last.pt`, same eval version as exp044):

| | exp044 | exp045 |
| --- | ---: | ---: |
| rollout pixel error, step 1 / 10 / 50 | 0.0008 / 0.0033 / 0.0081 | **0.0007 / 0.0020 / 0.0053** |
| policy chunk MSE | 0.0314 | 0.0327 |

## Conclusion and next steps

More mixing capacity makes the policy worse: no MLP 83.8%, small MLP 83.1%, large MLP 80.3%,
with the loss concentrated in long-horizon tasks (64.2% → 55.6% → 50.7%). At the same time the
larger MLP gives the best world model of the three (imagined-frame error at step 10 ~40% below
exp044) and the lowest validation loss. This is exp034's pattern again: richer interaction
between the conditioning inputs (state, past actions, timesteps) helps prediction but hurts the
closed loop, plausibly because the policy leans more on past actions (copycat). PR #21 is closed
without merging; summed adaLN conditioning stays the default. If revisited: past-action dropout,
or mixing only the timestep and instruction embeddings.
