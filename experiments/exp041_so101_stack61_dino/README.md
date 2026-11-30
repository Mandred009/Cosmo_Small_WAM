# exp041: exp031 + DINOv2 features of the current frame

**Status:** done offline (robot test pending; final checkpoint uploaded privately as Mandred009/cosmo-wam-so101-stack61-dino)
**Date:** 2026-11-29
**Builds on:** exp031 (fine-tune exp026 on 61 demos; stacks 2/3 and 2/4 on the robot)
**Code:** main @ f76ab39

## Goal

The fine-tuned models plan unstably (consecutive plans disagree about as much as they disagree with
the demos, exp039) and grasp unreliably. The current frame reaches the network only weakly: per
image location the patch embedding sees 256 channels of noisy future frames and 32 channels that
compress all 8 history frames (8 x 32 channels) with two 1x1 convolutions. A policy that has to place
the gripper precisely needs a sharp view of the scene now.

## Change from exp031

`model.dino_model: facebook/dinov2-small`: frozen DINOv2-small features of the current frame (16x16 patches, 384-d, pooled to the 8x8 frame-token grid; dino.py) pass a LayerNorm and a zero-initialized linear layer and are added to the frame tokens. Pretrained, lighting-robust features for where the cubes and gripper are; frames are still generated in VAE space.

Everything else identical to exp031: exp026 init and VAE, `keep_init_stats`, 61 demos
(`data/so101_stack_v2_orig`, same split: 49 train, 12 val), 160 epochs (~115k steps), 8-action
chunks. Runs next to exp038 and the other observation-input experiment (exp040/exp041); compared with
exp031 on the robot, final checkpoint (`last.pt`) as exp031.

## Commands

```bash
.venv/bin/python train_wam.py --config runs/exp041_so101_stack61_dino/config.yaml 2>&1 | tee runs/exp041_so101_stack61_dino/wam.log
.venv/bin/python eval_wam.py runs/exp041_so101_stack61_dino --checkpoint last.pt --horizon 30 --starts 0 100 300
```

## Results

Offline (final checkpoint, `eval_wam.py`, 36 rollouts / 2,000 windows from the 12 val demos; exp031 in brackets):

| | this run | exp031 |
| --- | ---: | ---: |
| val total loss, epoch 160 | 0.628 | 0.626 |
| rollout pixel MSE, steps 1 / 10 / 30 | 0.0025 / 0.0059 / 0.0113 | 0.0026 / 0.0055 / 0.0091 |
| policy mode, first action / chunk | 0.260 / 2.082 | 0.262 / 2.113 |
| joint mode, first action / chunk | 0.251 / 2.180 | 0.250 / 2.159 |
| repeat last action | 0.523 / 4.926 | |

Offline the change is neutral, as expected: the new input starts at zero and these metrics barely see how
well the current scene is read; rollouts are slightly worse at 30 steps because in rollouts the DINO input comes from the model's own blurry predicted frames (on the robot it always sees real frames).

## Conclusion and next steps

**Robot (user, 2026-11-30):** works with **2 DDIM steps** (not with more), the first model that works in the
current setup (exp031 went 0/10 there, exp040 was bad); success still low, ~20% or less. Offline at 2 vs 10
steps: plan-to-plan disagreement 1.42 vs 1.76 (exp040 1.49 / 1.75, exp031 1.49 / 1.80), chunk 1.96 vs 2.11.
Likely: DINO features read the scene robustly on test day, and with a confident model the few-step
near-mean action is right while more steps add plan-to-plan sampling noise. Next: exp042 (91 demos).
