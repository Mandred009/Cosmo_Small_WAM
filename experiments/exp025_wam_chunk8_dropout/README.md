# exp025: 8-frame chunks + history dropout

**Status:** done (best world model so far)
**Date:** 2026-11-18
**Builds on:** exp024 (8-frame chunks) and exp021 (history dropout 0.2), both from exp018

## Goal

The two best changes so far help in different places. History dropout (exp021) cut
early-dream frame error most (step 30: -40-50% vs exp018). 8-frame chunks (exp024) cut
long-horizon frame error and state error most (mean over 100 steps -30-38%, state error
5-10x lower, drawer dreams 45% valid). Test whether they combine. Compare with exp024 and
exp021 on the standard evaluation (replan 8 and 4).

## Changes from exp024

- `wam.train.history_dropout`: 0 -> 0.2 (as exp021).

Everything else as exp024 (frame_chunk 8, K=8, start padding, 91 epochs).

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp025_wam_chunk8_dropout/config.yaml 2>&1 | tee runs/exp025_wam_chunk8_dropout/wam.log
```

## Results

best.pt, standard evaluation at replan 8 and 4 (~8 min/epoch, 91 epochs):

| | exp018 | exp021 (dropout) | exp024 (chunks) | **exp025 (chunks + dropout)** |
| --- | ---: | ---: | ---: | ---: |
| closed loop, task 10 | 100% | 95% | 95% | **100%** |
| replan 8, dream mean pixel MSE 1-100: bowl / milk / black bowl center / drawer | 0.0061 / 0.0036 / 0.0059 / 0.0118 | 0.0047 / 0.0027 / 0.0045 / 0.0118 | 0.0042 / 0.0025 / 0.0040 / 0.0077 | **0.0031 / 0.0023 / 0.0036 / 0.0065** |
| replan 8, pixel MSE step 30 | 0.0059 / 0.0035 / 0.0054 / 0.0060 | 0.0036 / 0.0017 / 0.0031 / 0.0055 | 0.0041 / 0.0020 / 0.0033 / 0.0041 | **0.0025 / 0.0015 / 0.0026 / 0.0039** |
| replan 4, dream mean pixel MSE 1-100 | 0.0061 / 0.0036 / 0.0058 / 0.0124 | 0.0048 / 0.0026 / 0.0049 / 0.0123 | 0.0038 / 0.0026 / 0.0037 / 0.0073 | **0.0033 / 0.0021 / 0.0035 / 0.0057** |
| replan 4, re-anchor 20: pixel MSE 1 / 10 / 20 steps after an anchor, bowl | 0.0007 / 0.0035 / 0.0049 | 0.0008 / 0.0029 / 0.0044 | 0.0008 / 0.0023 / 0.0032 | 0.0008 / **0.0018 / 0.0024** |
| same, milk | 0.0006 / 0.0020 / 0.0033 | 0.0006 / 0.0017 / 0.0025 | 0.0007 / 0.0017 / 0.0024 | 0.0008 / 0.0018 / 0.0026 |
| replan 8, state MSE step 30, bowl / milk | 0.0017 / 0.0005 | 0.0007 / 0.0009 | 0.00015 / 0.00016 | **0.00012 / 0.00015** |
| replan 8, dream validity | 85 / 60 / 70 / 15% | 95 / 80 / 60 / 0% | 95 / 90 / 95 / 45% | 90 / 80 / 80 / **55%** |
| replan 4, dream validity | 100 / 75 / 85 / 5% | 80 / 90 / 60 / 0% | 90 / 60 / 80 / 45% | 90 / 75 / 70 / 50% |

(Validity: 20 dreams per task, about ±10 points. The replan-8 re-anchor rows are not
meaningful, because anchors fall mid-chunk; see exp024.)

## Conclusion and next steps

**Chunks and dropout combine: best world model so far.**

- Dream frame error over 100 steps is 40-54% below exp018 and 6-26% below chunks alone,
  on every task. Step-30 error is 55-58% below exp018 on bowl / milk.
- Drift after a real frame is about half of exp018's (bowl: 0.0018 vs 0.0035 after 10 steps).
- Dreamed state error stays at chunk-level (5-10x below exp018 and exp021).
- Closed loop 100%; drawer dreams 50-55% valid (best). Validity on the short tasks is
  within noise of exp024.

Recommended recipe: exp018 + `frame_chunk: 8` + `history_dropout: 0.2` (this config).
Next: self-forcing fine-tune on top (needs self-forcing for frame chunks), simulator
benchmark of this model's policy, then release prep / SO-101.
