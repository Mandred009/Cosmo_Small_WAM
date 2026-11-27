# exp032: fine-tune exp026 on 61 demonstrations × 6 cube colors

**Status:** done (best so far, marginally)
**Date:** 2026-11-27
**Builds on:** exp030 (same recipe on 31 demonstrations)

## Goal

Does cube recoloring help once there are more demonstrations, and with a pretrained model? Same demonstrations and validation as exp031, plus 5 recolored copies of each.

## Data

`Mandred009/so101_stack_cosmo_wam_coloraug` (updated 2026-11-27): 61 teleoperated demonstrations
(the 31 of exp028-030, unchanged, + 30 new, same scene, varied cube positions) × 6 color variants
(original + 5 cube recolorings, identical actions). Converted once (366 episodes, 26 GB) and arranged
as `data/so101_stack_v2/<variant>__b1` (source episodes 0-30) and `__b2` (31-60), files named by
source episode. `data/so101_stack_v2_orig` hard-links the original-color folders (no extra disk).
Each folder is split with seed 42: b1 holds out exactly exp028-030's 6 validation demonstrations,
b2 holds out 6 new ones (37, 41, 45, 50, 53, 57), in every color; no copy of a validation
demonstration is in training.

## Method

As exp030: fine-tune exp026's community-pretrained WAM with its VAE and normalization
(`keep_init_stats`), ~115k steps, `best.pt` by sampled val policy action MSE.

Data: `data/so101_stack_v2` (366 episodes: 294 train, 72 val). 28 epochs (~4.2k steps each). Runs in parallel with exp031.

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp032_so101_stack61_coloraug_finetune/config.yaml 2>&1 | tee runs/exp032_so101_stack61_coloraug_finetune/wam.log
.venv/bin/python eval_wam.py runs/exp032_so101_stack61_coloraug_finetune --horizon 30 --starts 0 100 300
```

## Results

**WAM** (28 epochs): `best.pt` = epoch 21 (sampled val policy MSE 1.45 over 72 val episodes; not
comparable with exp031's 2.36, different windows).

**Offline evaluation** (best.pt, 216 rollouts from the 72 val episodes):

| step | pixel MSE WAM | copy last | state MSE WAM | keep start state |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0026 | 0.0015 | 0.38 | 1.03 |
| 10 | 0.0059 | 0.0095 | 1.21 | 38.0 |
| 30 | 0.0100 | 0.0236 | 3.29 | 490 |

Policy (72 val episodes): first action 0.248, chunk 2.115 (repeat-last 0.538 / 4.899).

Policy on fixed demonstration subsets (original colors, 1,024 windows each, raw units; repeat-last in brackets):

| model | old val 6: first / chunk | new val 6: first / chunk | old train 6: chunk |
| --- | ---: | ---: | ---: |
| repeat last action | 0.466 / 3.998 | 0.626 / 5.957 | 3.277 |
| exp030 (31 demos) | 0.308 / 1.881 | 0.384 / 2.785 | 0.071 |
| exp031 (61 demos) | 0.252 / 1.881 | 0.251 / 2.207 | 0.109 |
| exp032 (61 demos × 6 colors) | **0.230 / 1.851** | 0.247 / 2.303 | 0.138 |

"old val" = exp028-030's 6 held-out demonstrations (never trained on by any run); "new val" = 6 held-out
new-batch demonstrations (exp030 saw no new-batch demonstrations at all, exp031/032 saw 24 others).

## Robot test (2026-11-27, user)

**First real closed-loop success:** on the SO-101 (`run_so101.py`, joint mode, 10 DDIM steps,
replan every 4) exp031 (same demonstrations, no recoloring) picked up and placed at least 3 cubes;
**this model failed to grasp** in the same session.

Offline the two are nearly identical even at the grasp (12 held-out demonstrations, real colors,
chunk MSE in windows where the gripper closes: gripper 4.83 vs 5.02, arm joints ~5% lower). The
robot difference most likely comes from closed-loop compounding of small biases at the grasp, and
from recoloring: exp032 saw real-colored close-ups 6× less often, and mask artifacts are largest when
the cube fills the wrist view. Number of trials not yet recorded.

## Conclusion and next steps

Recoloring on top of 61 demonstrations and pretraining gives the best numbers so far, but only
marginally (old val chunk 1.85 vs 1.88). The world model is the same as exp031's.

**Correction to earlier conclusions (found here):** exp027's "generalization" was validation leakage.
`HRL-Group/stack_combined_cubes_c4c517c` is 100 demonstrations × 5 cube-color variants, and all 100
of exp027's validation episodes had the same demonstration (other colors, identical actions) in
training. On genuinely held-out demonstrations, every model so far (exp028-032) predicts 8-action
chunks ~2× better than repeating the last action; none generalizes strongly. More demonstrations
(31 -> 61) gave only a small gain, so a clear improvement likely needs many more, or a different
policy design (e.g. predicting fewer steps, or conditioning on a goal image).
