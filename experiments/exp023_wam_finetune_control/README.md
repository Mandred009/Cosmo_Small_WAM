# exp023: fine-tune control (no self-forcing)

**Status:** done (control: 20 more epochs change nothing)
**Date:** 2026-11-16
**Builds on:** exp018 (K=8, start padding), fine-tuned

## Goal

Control for exp022: the same 20 extra epochs from exp018's final checkpoint, without
self-forcing, so any exp022 gain is not just from training longer.

## Changes from exp018

- `wam.train.init_checkpoint`: exp018 `last.pt` (epoch 91); 20 more epochs; nothing else changed.

Everything else as exp018 (20-epoch fine-tune from exp018).

Evaluation (same as exp017-020): `eval_sim.py` task 10 × 20, `eval_dream.py` 4 tasks × 20 dreams, re-anchoring every 20 on bowl/milk × 10.

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp023_wam_finetune_control/config.yaml 2>&1 | tee runs/exp023_wam_finetune_control/wam.log
```

## Results

best.pt of each run, same evaluations as exp017-020:

| | exp018 (start point, epoch 91) | exp023: +20 epochs (control) | **exp022: +20 epochs self-forcing** |
| --- | ---: | ---: | ---: |
| closed loop, put the bowl on the plate (20 eps) | 100% | 100% | 100% |
| dream validity: bowl / milk / black bowl center / bowl in drawer | 100 / 75 / 85 / 5% | 85 / 75 / 80 / 5% | 90 / 70 / 90 / **25%** |
| dream pixel MSE step 10 (same 4 tasks) | 0.0011 / 0.0014 / 0.0012 / 0.0022 | 0.0011 / 0.0014 / 0.0011 / 0.0021 | **0.0009 / 0.0008 / 0.0009 / 0.0017** |
| dream pixel MSE step 30 | 0.0061 / 0.0033 / 0.0052 / 0.0061 | 0.0062 / 0.0034 / 0.0053 / 0.0061 | **0.0050 / 0.0020 / 0.0044 / 0.0052** |
| dream mean pixel MSE, steps 1-100 | 0.0061 / 0.0036 / 0.0058 / 0.0124 | 0.0063 / 0.0037 / 0.0056 / 0.0123 | **0.0053 / 0.0030 / 0.0051 / 0.0115** |
| re-anchor 20: pixel MSE 1 / 10 / 20 steps after an anchor, bowl | 0.0007 / 0.0035 / 0.0049 | 0.0007 / 0.0033 / 0.0049 | 0.0007 / **0.0027 / 0.0040** |
| same, milk | 0.0006 / 0.0020 / 0.0033 | 0.0006 / 0.0020 / 0.0033 | 0.0006 / **0.0017 / 0.0027** |
| dream state MSE step 30, bowl / milk | 0.0014 / 0.0005 | 0.0008 / 0.0005 | 0.0007 / 0.0013 |
| dream state MSE step 100, bowl | — | 0.0056 | 0.0181 |

20-dream validity rates are uncertain by about ±10 points.

## Conclusion and next steps

20 more epochs on top of exp018 leave everything within noise of exp018: closed loop 100%,
same dream drift and validity. So exp022's gains come from self-forcing, not extra training.
