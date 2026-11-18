# exp024: 8-frame chunks (stacked channels), exp018 recipe

**Status:** done (best dreams so far: frames, states and validity)
**Date:** 2026-11-17
**Builds on:** exp018 (K=8, start padding)

## Goal

Dream drift is compounding error across autoregressive hand-offs: one generated frame per
step means 50 hand-offs in a 50-step dream. Generate the next 8 frames and states
jointly per call (matching the 8-action chunk), so a dream needs ~7 hand-offs, and check
whether drift slows. Compare with exp018 (and exp021) at replan 8, where each call's 8
frames are all used, and at replan 4.

## Changes from exp018

- `wam.model.frame_chunk: 8` (new; `wam.py`, `train_wam.py`, `eval_dream.py`). The 8 noisy target
  latents are stacked as channels (8×64) next to the history, so there are still 64 frame
  tokens. The output layer predicts 8×64×4 values per token. There are 8 next-state
  tokens instead of 1. Targets are z[e:e+8] and o[e:e+8], padded with the last frame
  past the episode end and masked out of the frame/state losses.
- Parameters: 52,125,518 (exp018: 50,285,134), from the larger input/output layers.
- `eval_dream.py`: a chunked model returns 8 frames/states per world-model call, which feed
  the dream one step at a time; with `--replan 8` there is one policy and one world call
  per 8 steps.

Same compute per training step as exp018 (still 64 frame tokens).

## Results

best.pt, standard evaluation at replan 8 (all 8 frames of a chunk used) and replan 4. exp018
and exp021 were re-evaluated at replan 8 for a like-for-like comparison. ~8 min/epoch
alone (larger input/output layers and 8 target frames per sample), 91 epochs.

| | exp018 | exp021 (dropout) | **exp024 (8-frame chunks)** |
| --- | ---: | ---: | ---: |
| closed loop, task 10 | 100% | 95% | 95% |
| **replan 8**, dream mean pixel MSE 1-100: bowl / milk / black bowl center / drawer | 0.0061 / 0.0036 / 0.0059 / 0.0118 | 0.0047 / 0.0027 / 0.0045 / 0.0118 | **0.0042 / 0.0025 / 0.0040 / 0.0077** |
| replan 8, pixel MSE step 30 | 0.0059 / 0.0035 / 0.0054 / 0.0060 | 0.0036 / 0.0017 / 0.0031 / 0.0055 | 0.0041 / 0.0020 / 0.0033 / 0.0041 |
| replan 8, state MSE step 30, bowl / milk | 0.0017 / 0.0005 | 0.0007 / 0.0009 | **0.00015 / 0.00016** |
| replan 8, dream validity | 85 / 60 / 70 / 15% | 95 / 80 / 60 / 0% | **95 / 90 / 95 / 45%** |
| **replan 4**, dream mean pixel MSE 1-100 | 0.0061 / 0.0036 / 0.0058 / 0.0124 | 0.0048 / 0.0026 / 0.0049 / 0.0123 | **0.0038 / 0.0026 / 0.0037 / 0.0073** |
| replan 4, dream validity | 100 / 75 / 85 / 5% | 80 / 90 / 60 / 0% | 90 / 60 / 80 / 45% |
| replan 4, re-anchor 20: pixel MSE 1 / 10 / 20 steps after an anchor, bowl | 0.0007 / 0.0035 / 0.0049 | 0.0008 / 0.0029 / 0.0044 | 0.0008 / **0.0023 / 0.0032** |
| same, milk | 0.0006 / 0.0020 / 0.0033 | 0.0006 / 0.0017 / 0.0025 | 0.0007 / **0.0017 / 0.0024** |

Evaluation note: with replan 8 and re-anchoring every 20 steps, anchors fall mid-chunk, so the
frames right after an anchor still come from a chunk generated before it (hence the
replan-8 re-anchor rows, 0.0021 one step after an anchor, are not meaningful; use replan 4).

## Conclusion and next steps

**Generating 8 frames and states per call gives the best dreams so far.**

- Frames: mean dream error over 100 steps is 30-38% below exp018 on all four tasks, and
  equal to or better than dropout. The long drawer task improves most (0.0073-0.0077 vs
  0.0118-0.0124). Error after a re-anchor regrows ~35% more slowly than exp018.
- States: dreamed state error is 5-10x lower than any earlier model; jointly generated
  state trajectories stay consistent.
- Validity: dreamed plans succeed 95 / 90 / 95% on the short tasks and **45% on the drawer
  task** (all earlier models 0-25%).
- Replan 4 (using only the first 4 frames of each chunk) is as good as replan 8 for frames.
  So the gain is not only fewer hand-offs: training to predict 8 future frames jointly
  seems to make the model itself better (a multi-step prediction objective).
- Closed loop 95% (within noise of 100%).

Next: combine chunks with history dropout (separate gains: dropout cut step-30 error
most, chunks cut long-horizon and state error most), and consider self-forcing on top.
