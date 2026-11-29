# exp037: continue exp036 to ~175k steps (same steps per demo as exp031)

**Status:** running
**Date:** 2026-11-28
**Builds on:** exp036 (fine-tune exp026 on 91 demos, ~115k steps; bad on the robot)

## Goal

exp036 had the same step budget as exp031 (~115k) but 73 instead of 49 training demos, so each demo
got ~1,580 steps instead of ~2,350. It fits its training demos 2× worse (chunk 0.22 vs 0.11), and on
the robot it grasps poorly: best.pt (epoch 75) never, the final epoch sometimes, more DDIM steps do
not help. On the robot the cubes are placed like in the demos, so reproducing demonstrated grasps
precisely matters. Hypothesis: exp036 is under-trained for its data. Continue it to ~175k steps
(~2,350 per training demo, as exp031) and use the final weights.

## Changes from exp036

- `init_checkpoint`: exp036 `last.pt` (raw weights continue training, the EMA continues from its EMA
  weights; constant lr, so no schedule restarts; AdamW moments start fresh).
- 58 epochs (~60k steps); snapshots every 10 epochs. **Use `last.pt` for the robot**, not `best.pt`.

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp037_so101_stack91_finetune_long/config.yaml 2>&1 | tee runs/exp037_so101_stack91_finetune_long/wam.log
.venv/bin/python eval_wam.py runs/exp037_so101_stack91_finetune_long --checkpoint last.pt --horizon 30 --starts 0 100 300
```

## Results

Pending.

## Conclusion and next steps

Pending.
