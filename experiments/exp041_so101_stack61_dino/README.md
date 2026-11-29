# exp041: exp031 + DINOv2 features of the current frame

**Status:** running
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

Pending.

## Conclusion and next steps

Pending.
