# exp032: fine-tune exp026 on 61 demonstrations × 6 cube colors

**Status:** running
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

Pending.

## Conclusion and next steps

Pending.
