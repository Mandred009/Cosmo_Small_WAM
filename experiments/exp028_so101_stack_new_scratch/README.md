# exp028: VAE + WAM from scratch on a new SO-101 stacking dataset (31 episodes)

**Status:** done (overfits: 31 demonstrations are too few from scratch)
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

**VAE** (40 epochs): val MSE **0.00051** (exp027, 500 episodes: 0.00035).

**WAM** (500 epochs, ~190k steps). Val loss is lowest at epoch ~80 (0.83) and rises after (1.07 at
epoch 500) while the train loss keeps falling: overfitting. The sampled val policy MSE kept improving
very slowly, so `best.pt` = epoch 500 (1.95; repeat-last 3.98).

| epoch | 10 | 50 | 80 | 200 | 500 |
| --- | ---: | ---: | ---: | ---: | ---: |
| val total loss | 2.70 | 0.99 | **0.83** | 0.93 | 1.07 |
| val policy action MSE (raw) | 6.94 | 2.18 | 2.08 | 1.99 | **1.95** |

**Offline evaluation** (best.pt, 18 rollouts from steps 0/100/300 of the 6 val episodes):

| step | pixel MSE WAM | copy last real frame | state MSE WAM | keep start state |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0019 | 0.0017 | 0.37 | 0.46 |
| 10 | 0.0083 | 0.0109 | 1.05 | 30.3 |
| 30 | 0.0108 | 0.0263 | 2.54 | 220 |

| policy (raw) | first action MSE | chunk MSE | gripper sign |
| --- | ---: | ---: | ---: |
| policy mode | 0.382 | 1.997 | 0.959 |
| joint mode | 0.362 | 1.989 | 0.963 |
| repeat last action | 0.454 | 4.058 | 0.987 |

Rollout example: the held cube, gripper and tray are kept and follow the camera, but the second
(purple) cube blurs out within ~5 steps: the model has not learned the scene's object layout.

## Conclusion and next steps

With 25 training demonstrations the from-scratch model overfits. Arm dynamics are learned well
(state 87× better than holding still at 30 steps), but the policy is barely better than repeating
the last action for the next step (0.38 vs 0.45; chunk 2×, exp027: 27×), and the world model loses
objects other than the held one. Compare: exp029 (same demonstrations + 5 cube-recolored copies,
same validation episodes) and fine-tuning the community-pretrained exp026 model.
