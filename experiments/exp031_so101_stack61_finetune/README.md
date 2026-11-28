# exp031: fine-tune exp026 on 61 stacking demonstrations

**Status:** done (small gain from doubling demonstrations)
**Date:** 2026-11-27
**Builds on:** exp030 (same recipe on 31 demonstrations)

## Goal

exp028-030 memorized their 25 training demonstrations. Does doubling the real demonstrations (31 -> 61, 49 for training) improve generalization? Compare with exp030 on the same 6 old validation demonstrations, plus 6 new ones.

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

Data: `data/so101_stack_v2_orig` (61 demonstrations: 49 train, 12 val). 160 epochs (~700 steps each).

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp031_so101_stack61_finetune/config.yaml 2>&1 | tee runs/exp031_so101_stack61_finetune/wam.log
.venv/bin/python eval_wam.py runs/exp031_so101_stack61_finetune --horizon 30 --starts 0 100 300
```

## Results

**WAM** (160 epochs): val loss lowest at epoch ~35 (0.50), then rising (0.63); `best.pt` = epoch 160
(sampled val policy MSE 2.36 on the 12 val demonstrations).

**Offline evaluation** (best.pt, 36 rollouts from the 12 val demonstrations):

| step | pixel MSE WAM | copy last | state MSE WAM | keep start state |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0026 | 0.0015 | 0.38 | 1.01 |
| 10 | 0.0055 | 0.0102 | 1.22 | 37.2 |
| 30 | 0.0091 | 0.0242 | 2.84 | 484 |

Policy (12 val demonstrations): first action 0.262, chunk 2.113 (repeat-last 0.523 / 4.926).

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
replan every 4) this model picked up and placed at least 3 cubes. exp032 (same demonstrations +
recolored copies) failed to grasp in the same session.

Offline the two are nearly identical even at the grasp (12 held-out demonstrations, real colors,
chunk MSE in windows where the gripper closes: gripper 4.83 vs 5.02, arm joints ~5% lower). The
robot difference most likely comes from closed-loop compounding of small biases at the grasp, and
from recoloring: exp032 saw real-colored close-ups 6× less often, and mask artifacts are largest when
the cube fills the wrist view. Number of trials not yet recorded.

**With temporal ensembling** (ACT-style: overlapping chunks averaged per executed step; run by the
user with their own inference changes, not yet in `run_so101.py`), this model **stacks the cubes
properly**. Averaging consecutive chunks smooths the chunk-to-chunk inconsistency (approach point,
gripper timing) that compounds at the grasp. Relative actions average consistently: every chunk's
action for a step is relative to the state measured right before that step.

Recorded settings: `run_so101.py --temporal-ensemble-coeff 0.01 --replan 4` (joint mode, 10 DDIM
steps): **2 of 3 stacking attempts succeed**. With replan 4 and 8-action chunks each step averages at
most 2 predictions (weights ~1.00 / 0.99), i.e. two consecutive plans. More overlap (`--replan 2`,
~110 ms planning per 133 ms of motion at 15 Hz) is the next setting to try.

## Conclusion and next steps

Doubling the real demonstrations helps the next action (old val 0.31 -> 0.25) but not the 8-action
chunk (1.88 -> 1.88); training demonstrations are still fit ~17× better than held-out ones.

**Correction to earlier conclusions (found here):** exp027's "generalization" was validation leakage.
`HRL-Group/stack_combined_cubes_c4c517c` is 100 demonstrations × 5 cube-color variants, and all 100
of exp027's validation episodes had the same demonstration (other colors, identical actions) in
training. On genuinely held-out demonstrations, every model so far (exp028-032) predicts 8-action
chunks ~2× better than repeating the last action; none generalizes strongly. More demonstrations
(31 -> 61) gave only a small gain, so a clear improvement likely needs many more, or a different
policy design (e.g. predicting fewer steps, or conditioning on a goal image).
