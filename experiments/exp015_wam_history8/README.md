# exp015: WAM with a 8-frame history (exp013 recipe)

**Status:** done (confounded: out-of-distribution episode start; much worse dreams and closed loop)
**Date:** 2026-11-13
**Builds on:** exp013 (history 4); run in parallel with exp016 (history 16)

## Goal

The exp013 re-anchoring diagnostic showed that dream drift is compounding error: error
resets to ~0.0007 after a real frame and regrows (0.0035 after 10 steps, 0.0055 after 20
for the bowl task). With only 4 history frames (~0.2 s) the model has no memory of
anything older, so a smeared arm cannot be recovered from earlier frames. Test whether
a longer history (8 frames, ~0.4 s) slows the drift. Check against exp013:

- Dream fidelity and validity (`eval_dream.py`, same 4 tasks, 20 dreams) and error by steps
  since the last anchor (`--anchor-every 20`).
- Sampled val/test policy action MSE; simulator success on task 10.

## Changes from exp013

- `wam.model.history_size`: 4 -> 8. The history encoder still compresses all frames with
  1×1 convolutions into one 64-channel map (input 8×64 channels); the past-action
  conditioning grows to 7 actions. Everything else is unchanged.
- Fixed 91 epochs (exp013's actual length, ~275k steps of 64) instead of the 8 h budget,
  so both runs get the same number of steps despite sharing the GPU.
- `save_every: 10`: EMA-only snapshots every 10 epochs (`epoch_NNN.pt`).
- Simulator evals settle for max(10, K) steps so that the first history is real frames
  (openpi uses 10).

## Commands

```bash
C=experiments/exp015_wam_history8/config.yaml
R=runs/exp015_wam_history8
mkdir -p $R
set -o pipefail
.venv/bin/python train_wam.py --config $C 2>&1 | tee $R/wam.log
```

## Model parameters

See `runs/exp015_wam_history8/wam/run_info.json`; only the history encoder and past-action encoder grow vs exp013.

## Results

**Training** (91 epochs, sharing the GPU with the other history run, ~10.5 min/epoch):
sampled val policy action MSE 0.0340 at epoch 70 (exp013: 0.0369 at the same epoch;
validation windows differ slightly because longer histories drop each episode's first
windows). Val frame and state losses are within ~5% of exp013.

**Dreams** (`eval_dream.py`, 20 dreams per task; tasks: bowl on plate / milk / black bowl
table center / bowl in drawer):

| | exp013 (K=4) | **exp015 (K=8)** |
| --- | --- | --- |
| dreamed plans that succeed when replayed | 65% / 75% / 65% / 10% | **0% / 5% / 0% / 0%** |
| pixel MSE at step 30 | 0.0065 / 0.0029 / 0.0050 / 0.0138 | 0.0061 / 0.0050 / 0.0063 / 0.0140 |
| state MSE at step 30 | 0.0011 / 0.0008 / 0.0005 / 0.0013 | 0.0065 / 0.0029 / 0.0060 / 0.0059 |
| re-anchored every 20, success (bowl / milk, 10 eps) | 90% / 90% | 20% / 50% |
| pixel MSE 10 steps after an anchor (bowl / milk) | 0.0035 / 0.0020 | 0.0065 / 0.0039 |

**Closed-loop simulator, put the bowl on the plate (20 episodes):** 14/20 = 70%
(exp013: 96-98%).

## Conclusion and next steps

Dreams and closed-loop control are much worse than exp013, although offline val action
error is slightly better. The cause is the **episode start**, not memory:

- The dataset had its no-op actions removed during conversion: only 0.4% of demo actions
  are near zero, and actions ramp up from the very first step.
- Every simulator evaluation starts with max(10, K) settle steps: identical frames and
  zero-motion actions. With K=8 the model sees 7 zero past actions and 8 identical
  frames, far outside training (K=4 sees only 3, which it tolerates). Closed-loop success
  falls with K (98% → 70% → 15% for K = 4 / 8 / 16), as this predicts.

So this run does not yet answer whether longer memory slows dream drift. Fix: train with
**start-padded windows**, as Diffusion Policy does at episode boundaries. Also make windows
at the start of each episode whose history repeats the first frame, with zero (no-op) past
actions, so a stationary start is in distribution. Then rerun K=8/16 (and K=4 as a control).
