# exp036: fine-tune the community WAM (exp026) on 91 real stacking demonstrations

**Status:** done; **robot: best.pt fails to grasp the first cube** (final checkpoint uploaded for a test)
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

**WAM** (110 epochs): val loss lowest at epoch ~20 (0.494), rising after; sampled val policy MSE kept
improving: `best.pt` = epoch 75 (1.93 over the 18 val demos).

**Offline evaluation** (best.pt, 54 rollouts from the 18 val demos):

| step | pixel MSE WAM | copy last | state MSE WAM | keep start state |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0024 | 0.0014 | 0.41 | 0.80 |
| 10 | 0.0056 | 0.0103 | 1.15 | 35.9 |
| 30 | 0.0096 | 0.0254 | 4.11 | 491 |

Policy on fixed demo subsets (raw units; first action / 8-action chunk; repeat-last in brackets):

| subset | exp031 (61 demos) | exp036 (91 demos) | repeat last |
| --- | ---: | ---: | ---: |
| old val 6 (never trained on by either) | 0.252 / **1.881** | **0.210** / 2.003 | 0.466 / 3.998 |
| b2 val 6 (never trained on by either) | 0.251 / 2.207 | **0.227** / 2.246 | 0.626 / 5.957 |
| b3 val 6 (exp036 saw 24 other b3 demos) | 0.310 / 2.349 | **0.230 / 2.094** | 0.584 / 5.281 |
| old train 6 (trained on by both) | 0.045 / 0.109 | 0.077 / 0.224 | 0.375 / 3.277 |

## Conclusion and next steps

More demonstrations (61 -> 91) improve the next action on every held-out subset (0.25 -> 0.21-0.23)
and the chunk on the newest batch, while the chunk on the oldest held-out demos is slightly worse
(1.88 -> 2.00). It memorizes less: training-demo chunk error doubles (0.11 -> 0.22), so the gap to
held-out demos shrinks. The world model is unchanged. Offline numbers have predicted the robot poorly,
so the robot test (same settings as exp031: `--temporal-ensemble-coeff 0.01 --replan 4`) decides.

## Robot test (2026-11-28, user)

`best.pt` (epoch 75, `Mandred009/cosmo-wam-so101-stack91-finetune`) is worse than exp031 on the
robot: it does not grasp the first cube properly. Checks:

- Demo batches are consistent (median length 58-61 s, arm speed 6.8 / 8.3 / 8.0 deg/s, first gripper
  close at ~8 s; the newest batches grasp at a somewhat different arm pose, but exp031 already trained
  on batch 2). No style change that would explain it.
- Checkpoint: exp031's `best.pt` was its final epoch (~115k steps); exp036's is epoch 75 of 110
  (~78k steps), picked by sampled val policy MSE. On LIBERO, exp034's early-picked checkpoint was
  also poor in closed loop. The final checkpoint (epoch 110, ~115k steps) is uploaded as
  `Mandred009/cosmo-wam-so101-stack91-finetune-last` for a robot test.

If the final checkpoint grasps, checkpoint selection by offline policy error should be replaced
(e.g. by the final EMA weights at a fixed step budget).

**Final checkpoint on the robot (user):** grasps sometimes but is still bad, also with temporal
ensembling and with more DDIM steps. Likely under-trained for 73 demos (see exp037).
