# exp035: VAE + WAM from scratch on 91 real stacking demonstrations, 16-action chunks

**Status:** running
**Date:** 2026-11-28
**Builds on:** exp033 (same recipe on 61 demos + recolored copies)

## Goal

Train a fresh model on the user's 91 teleoperated demonstrations (30 more collected since exp031-033),
real colors only, from scratch (no community pretraining), predicting 16-action chunks. exp033
showed that a from-scratch VAE and WAM give the sharpest world model; this run removes recoloring
(which hurt the grasp on the robot in exp032) and adds 30 demonstrations.

## Data

`Mandred009/so101_stack_cosmo_wam_20261125_120238`, updated to 91 episodes (demos 0-60 verified
unchanged). Converted to `data/so101_stack_v3/<dataset>__b1` (demos 0-30), `__b2` (31-60), `__b3`
(61-90); demos 0-60 hard-linked from the earlier conversion (no extra disk), only 61-90 converted.
Split per folder with seed 42: 73 training, 18 validation demos (exp028-033's 12 + 67, 71, 75, 80, 83, 87).

## Changes from exp033

- Data: 91 real demos, no recolored copies.
- VAE: `frame_stride` 1 (~67k frames per epoch), 15 epochs (~1M frame updates).
- WAM: 180 epochs of ~1.05k steps (~190k steps), metrics every 5 epochs, snapshots every 20.
- Still from scratch, `action_chunk` 16, `split_like_wam`.

## Commands

```bash
C=experiments/exp035_so101_stack91_scratch_chunk16/config.yaml
.venv/bin/python train_vae.py --config $C 2>&1 | tee runs/exp035_so101_stack91_scratch_chunk16/vae.log &&
.venv/bin/python train_wam.py --config $C 2>&1 | tee runs/exp035_so101_stack91_scratch_chunk16/wam.log
.venv/bin/python eval_wam.py runs/exp035_so101_stack91_scratch_chunk16 --horizon 30 --starts 0 100 300
```

## Results

Pending.

## Conclusion and next steps

Pending.
