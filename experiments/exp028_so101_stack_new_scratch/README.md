# exp028: VAE + WAM from scratch on a new SO-101 stacking dataset (31 episodes)

**Status:** running
**Date:** 2026-11-25
**Builds on:** exp027 recipe, trained from scratch

## Goal

Train a fresh model on `Mandred009/so101_stack_cosmo_wam_20261125_120238`, a new scene
(dark table, blue tray, colored cubes) with one task. It also tests data efficiency: exp027 had
500 episodes; this set has 31 (6% of the frames).

## Data

Teleoperated demonstrations. LeRobot v3.0, SO-101 (`so_follower`), wrist camera only (480×640, 30 fps, AV1), 6-D joint
state and actions. 31 episodes, 60,606 frames (median 1,844 = 61 s), one instruction:
"Pick up one cube and stack it on top of the other cube". Converted to 256×256 at 15 Hz:
30,310 frames, 2.6 GB. Validation: 20% of episodes (6), seed 42.

## Changes from exp027

- Data: `data/so101_stack_new` (one instruction: the text input is a constant).
- VAE: `frame_stride` 1 (~24k frames per epoch), 40 epochs (~1M frame updates, as exp027).
- WAM: 500 epochs of ~380 steps (~190k steps), sampled metrics every 10 epochs,
  `best.pt` by sampled val policy action MSE (guards against overfitting), snapshots every 50.

## Commands

```bash
.venv/bin/python convert_lerobot.py data/raw/hrl/so101_stack_cosmo_wam_20261125_120238 --camera observation.images.wrist --out data/so101_stack_new
HF_HUB_OFFLINE=1 .venv/bin/python embed_instructions.py data/so101_stack_new
C=experiments/exp028_so101_stack_new_scratch/config.yaml
.venv/bin/python train_vae.py --config $C 2>&1 | tee runs/exp028_so101_stack_new_scratch/vae.log &&
.venv/bin/python train_wam.py --config $C 2>&1 | tee runs/exp028_so101_stack_new_scratch/wam.log
.venv/bin/python eval_wam.py runs/exp028_so101_stack_new_scratch --horizon 30 --starts 0 100 300
```

## Results

Pending.

## Conclusion and next steps

Pending.
