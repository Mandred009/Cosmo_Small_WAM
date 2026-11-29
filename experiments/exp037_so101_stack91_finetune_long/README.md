# exp037: continue exp036 to ~175k steps (same steps per demo as exp031)

**Status:** done (fits training demos as tightly as exp031; robot test pending: Mandred009/cosmo-wam-so101-stack91-finetune-long)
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

Final checkpoint (`last.pt`, epoch 58 of the continuation, ~175k steps in total).

**Offline evaluation** (54 rollouts from the 18 val demos; exp036 best.pt in brackets):

| step | pixel MSE | copy last | state MSE | keep start state |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0024 (0.0024) | 0.0014 | 0.41 (0.41) | 0.80 |
| 10 | 0.0052 (0.0056) | 0.0103 | 1.12 (1.15) | 35.9 |
| 30 | 0.0087 (0.0096) | 0.0254 | 3.66 (4.11) | 491 |

Policy on fixed demo subsets (raw units; first action / 8-action chunk; final checkpoints):

| subset | exp031 (61 demos, ~115k) | exp036 final (91, ~115k) | exp037 final (91, ~175k) |
| --- | ---: | ---: | ---: |
| old val 6 | 0.252 / 1.881 | 0.231 / 2.006 | 0.242 / 1.975 |
| b2 val 6 | 0.251 / 2.207 | 0.237 / 2.218 | 0.251 / 2.218 |
| b3 val 6 | 0.310 / 2.349 | 0.241 / 2.088 | 0.265 / 2.066 |
| **old train 6** | 0.045 / **0.109** | 0.060 / 0.161 | 0.042 / **0.110** |

## Conclusion and next steps

As intended, the longer training fits the training demonstrations as tightly as exp031 (chunk 0.110
vs 0.109; exp036 final 0.161), with held-out errors unchanged and slightly better rollouts. Whether
that restores robot performance is the test: if it matches or beats exp031, more demos need
proportionally more steps (fixed steps per demo), and the final weights should be used.
