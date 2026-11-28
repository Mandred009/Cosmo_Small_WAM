# exp036: fine-tune the community WAM (exp026) on 91 real stacking demonstrations

**Status:** running
**Date:** 2026-11-28
**Builds on:** exp031 (same recipe on 61 demos: picked and placed 3+ cubes; stacked 2/3 with temporal ensembling)

## Goal

exp031's recipe is the only one that worked on the robot; the from-scratch exp033, despite the best
offline world model, was much worse on the robot, dreams included (likely: a VAE/WAM trained only on
one setup's sessions is fragile to test-day conditions, while community pretraining is robust).
Same recipe, 30 more demonstrations (91), to see how far more data takes it. Runs next to exp035
(same 91 demos from scratch, 16-action chunks), so the two compare directly.

## Data

`data/so101_stack_v3` (as exp035): 91 real demos in folders __b1 / __b2 / __b3; 73 training,
18 validation (exp028-033's 12 + 67, 71, 75, 80, 83, 87).

## Changes from exp031

- Data: 91 demos instead of 61. 110 epochs (~1.05k steps each, ~115k steps as exp030/031).
- Everything else identical: exp026 init, exp026 VAE, `keep_init_stats`, 8-action chunks.

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp036_so101_stack91_finetune/config.yaml 2>&1 | tee runs/exp036_so101_stack91_finetune/wam.log
.venv/bin/python eval_wam.py runs/exp036_so101_stack91_finetune --horizon 30 --starts 0 100 300
```

## Results

Pending.

## Conclusion and next steps

Pending.
