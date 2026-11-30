# exp040: exp031 + uncompressed current frame

**Status:** done offline (robot test pending; final checkpoint uploaded privately as Mandred009/cosmo-wam-so101-stack61-currentframe)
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

`model.current_frame: true`: the latest history frame's latent also goes straight into the patch embedding (32 extra input channels) instead of only through the 1x1-conv compression of all 8 history frames into 32 channels. The new weights start at zero, so training starts exactly at exp026.

Everything else identical to exp031: exp026 init and VAE, `keep_init_stats`, 61 demos
(`data/so101_stack_v2_orig`, same split: 49 train, 12 val), 160 epochs (~115k steps), 8-action
chunks. Runs next to exp038 and the other observation-input experiment (exp040/exp041); compared with
exp031 on the robot, final checkpoint (`last.pt`) as exp031.

## Commands

```bash
.venv/bin/python train_wam.py --config runs/exp040_so101_stack61_currentframe/config.yaml 2>&1 | tee runs/exp040_so101_stack61_currentframe/wam.log
.venv/bin/python eval_wam.py runs/exp040_so101_stack61_currentframe --checkpoint last.pt --horizon 30 --starts 0 100 300
```

## Results

Offline (final checkpoint, `eval_wam.py`, 36 rollouts / 2,000 windows from the 12 val demos; exp031 in brackets):

| | this run | exp031 |
| --- | ---: | ---: |
| val total loss, epoch 160 | 0.627 | 0.626 |
| rollout pixel MSE, steps 1 / 10 / 30 | 0.0026 / 0.0056 / 0.0093 | 0.0026 / 0.0055 / 0.0091 |
| policy mode, first action / chunk | 0.263 / 2.135 | 0.262 / 2.113 |
| joint mode, first action / chunk | 0.255 / 2.193 | 0.250 / 2.159 |
| repeat last action | 0.523 / 4.926 | |

Offline the change is neutral, as expected: the new input starts at zero and these metrics barely see how
well the current scene is read.

## Conclusion and next steps

**Robot (user, 2026-11-30):** bad, like exp031 in the same session. Feeding the current frame's VAE latent
directly does not help; DINOv2 features (exp041) do, so the limit is the quality of the visual
features, not the history compression.
