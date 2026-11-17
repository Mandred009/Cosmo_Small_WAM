# exp024: 8-frame chunks (stacked channels), exp018 recipe

**Status:** running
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

Pending.

## Conclusion and next steps

Pending.
