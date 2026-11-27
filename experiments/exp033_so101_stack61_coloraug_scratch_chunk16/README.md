# exp033: VAE + WAM from scratch on the final augmented stacking data, 16-action chunks

**Status:** running
**Date:** 2026-11-27
**Builds on:** exp029 (from scratch, augmented, 31 demonstrations, A=8), exp032 (fine-tuned, same data, A=8)

## Goal

Train from scratch on the final augmented dataset (61 teleoperated demonstrations × 6 cube colors)
with 16-action chunks (~1.07 s at 15 Hz) instead of 8. Longer chunks make the policy commit to one
way of doing a motion for longer, which may help with demonstrations that differ in timing and path.

## Data

`data/so101_stack_v2` (as exp032): 366 episodes, folders `<variant>__b1` (demos 0-30) and `__b2`
(31-60), files named by source demo. Every folder is split with seed 42: 294 training, 72 validation
episodes = 12 held-out demonstrations (exp028-032's 6 + 6 new) in every color.

## Changes from exp029

- Data: 61 demonstrations instead of 31 (`data/so101_stack_v2`).
- `action_chunk` 16 (was 8). Frame chunk (8), history (8) and everything else unchanged.
- VAE: `frame_stride` 4 (~69k frames per epoch), 14 epochs (~1M frame updates, as exp027-029).
- WAM: 44 epochs of ~4.3k steps (~190k steps, as exp028/029).

Two things change at once compared with exp029 (more demonstrations, longer chunks); the 8-action
from-scratch control on this data would be exp029's recipe on `data/so101_stack_v2`. For comparison
with A=8 models, the policy is also scored on its first 8 actions.

## Commands

```bash
C=experiments/exp033_so101_stack61_coloraug_scratch_chunk16/config.yaml
.venv/bin/python train_vae.py --config $C 2>&1 | tee runs/exp033_so101_stack61_coloraug_scratch_chunk16/vae.log &&
.venv/bin/python train_wam.py --config $C 2>&1 | tee runs/exp033_so101_stack61_coloraug_scratch_chunk16/wam.log
.venv/bin/python eval_wam.py runs/exp033_so101_stack61_coloraug_scratch_chunk16 --horizon 30 --starts 0 100 300
```

## Results

Pending.

## Conclusion and next steps

Pending.
