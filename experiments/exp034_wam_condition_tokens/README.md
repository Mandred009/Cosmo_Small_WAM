# exp034: condition tokens (instruction, state, past actions in the sequence)

**Status:** done (worse in closed loop: 70.6% vs 81.4%)
**Date:** 2026-11-27
**Builds on:** exp025 (LIBERO 81.4%); same data, split, VAE, seed and 91 epochs

## Goal

So far every condition is summed into one adaLN vector: both diffusion timesteps, the instruction
embedding, the K-1 past actions (flattened) and the current state. The DiT paper found adaLN-Zero
best for timestep + class label, which are global; observations may be used better as tokens the
action/frame/state tokens attend to (as in Octo and VLA-style policies). Test on LIBERO first; port
to SO-101 if it helps.

## Change (new `wam.model.condition_tokens`, default false)

- adaLN keeps the global signals: observation and action timesteps, history-noise level.
- 9 new tokens appended to the sequence: instruction (linear projection of the 896-d embedding),
  current state, and each of the 7 past actions (one token per step), plus learned positions.
- The adaLN MLPs for instruction, past actions and state are not built: 51.3M parameters (exp025: 52.1M).
- Old checkpoints load unchanged (same module names; option off).

Everything else is the exp025 recipe (`config.yaml` template = exp025's run config).

## Evaluation

As exp025: `eval_wam.py` (rollouts, offline policy), then the full LIBERO benchmark
(36 training tasks × 50 episodes, policy mode, best.pt). Runs in parallel with exp033 (SO-101).

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp034_wam_condition_tokens/config.yaml 2>&1 | tee runs/exp034_wam_condition_tokens/wam.log
.venv/bin/python eval_wam.py runs/exp034_wam_condition_tokens
.venv/bin/python benchmark_sim.py runs/exp034_wam_condition_tokens --checkpoint best.pt --mode policy
```

## Results

**Training.** Validation losses lower than exp025 at every epoch from 10 on (total 0.518 vs 0.543 at
epoch 24; policy MSE 0.0208 vs best 0.0213 over exp025's run). Held-out-instruction policy error
unchanged (~0.043). `best.pt` (by sampled val policy MSE) = epoch 41 (exp025: 77).

**LIBERO benchmark** (36 training tasks × 50 episodes, policy mode, best.pt):

| suite | exp025 | exp034 |
| --- | ---: | ---: |
| spatial | 84.2% | 77.3% |
| goal | 89.3% | 76.2% |
| long (libero_10) | 57.8% | 39.6% |
| object | 94.4% | 89.3% |
| **all** | **81.4%** | **70.6%** |

Offline (`eval_wam.py`): policy chunk MSE equal to exp025 (0.0304 vs 0.0304); rollout pixel error
higher (step 10: 0.0024 vs 0.0012, but exp025's numbers come from an older eval version).

## Conclusion and next steps

Condition tokens lower the training and validation losses but make the closed-loop policy clearly
worse on every suite, most on goal and long-horizon tasks. Likely the copycat problem: with past
actions and state as tokens every action token can attend to, the model leans on recent motion
(which in demonstrations predicts the next action well) instead of the scene; in closed loop the past
actions are its own, so errors persist. Confound: best.pt is epoch 41 vs 77 (the epoch-80 snapshot
could be benchmarked). Not ported to SO-101; summed adaLN conditioning stays the default. If
revisited: past-action dropout during training.
