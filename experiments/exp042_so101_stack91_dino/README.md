# exp042: exp041 (DINOv2 input) on all 91 demonstrations, ~175k steps

**Status:** running
**Date:** 2026-11-30
**Builds on:** exp041 (DINOv2 input, 61 demos), exp037 (91 demos, ~175k steps)
**Code:** main @ 1634e0f

## Goal

On the robot (user, 2026-11-30), exp041 with 2 DDIM steps is the first model that works in the current
setup, where exp031 went 0/10 and exp040 (uncompressed current frame) was bad; success is still low
(~20% or less). DINOv2 features seem to fix how the scene is read, and 2 steps keeps consecutive plans
consistent (offline: plan-to-plan disagreement 1.42 vs 1.76 at 10 steps). With perception improved,
more demonstrations should now help: train the exp041 recipe on all 91 demos.

## Changes from exp041

- Data: `data/so101_stack_v3`, **all 91 demos train** (`val_fraction: 0`, new in train_wam.py; the user's call:
  the dataset is small). The per-epoch "val" metrics and `eval_wam.py` use training episodes, so they are
  not held-out numbers; the robot is the test.
- 165 epochs (~1.3k steps each, ~214k steps: the same ~2,350 steps per training demo as exp031/exp041;
  exp036 showed that more demos at a fixed step budget is under-trained).
- Robot: final checkpoint (`last.pt`), `--sample-steps 2 --temporal-ensemble-coeff 0.01 --replan 4`.

## Commands

```bash
.venv/bin/python train_wam.py --config runs/exp042_so101_stack91_dino/config.yaml 2>&1 | tee runs/exp042_so101_stack91_dino/wam.log
.venv/bin/python eval_wam.py runs/exp042_so101_stack91_dino --checkpoint last.pt --horizon 30 --starts 0 100 300
```

## Results

Pending.

## Conclusion and next steps

Pending.
