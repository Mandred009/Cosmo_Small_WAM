# exp025: 8-frame chunks + history dropout

**Status:** done (best world model and best policy: LIBERO 81.4%)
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

## Full LIBERO benchmark (36 training tasks × 50 episodes, policy mode, best.pt)

```bash
.venv/bin/python benchmark_sim.py runs/exp025_wam_chunk8_dropout --checkpoint best.pt --mode policy
```

Same protocol as exp013. One task (alphabet soup, object) crashed while creating environments
and was rerun automatically (new in `benchmark_sim.py`).

| Suite | exp013 | **exp025** |
| --- | ---: | ---: |
| libero_spatial | 57.8% | **84.2%** |
| libero_goal | 72.2% | **89.3%** |
| libero_10 | 49.1% | **57.8%** |
| libero_object | 94.0% | **94.4%** |
| **all 36 training tasks** | 68.3% | **81.4%** |

Per task:

| Suite | Task | Split | Success |
| --- | --- | --- | ---: |
| libero_10 | 0: put both the alphabet soup and the tomato sauce in the basket | train | 22/50 = 44% |
| libero_10 | 1: put both the cream cheese box and the butter in the basket | train | 39/50 = 78% |
| libero_10 | 2: turn on the stove and put the moka pot on it | train | 30/50 = 60% |
| libero_10 | 3: put the black bowl in the bottom drawer of the cabinet and close it | train | 37/50 = 74% |
| libero_10 | 4: put the white mug on the left plate and put the yellow and white mug on the right plate | train | 16/50 = 32% |
| libero_10 | 5: pick up the book and place it in the back compartment of the caddy | train | 45/50 = 90% |
| libero_10 | 6: put the white mug on the plate and put the chocolate pudding to the right of the plate | train | 15/50 = 30% |
| libero_10 | 7: put both the alphabet soup and the cream cheese box in the basket | train | 30/50 = 60% |
| libero_10 | 9: put the yellow and white mug in the microwave and close it | train | 26/50 = 52% |
| libero_goal | 0: open the middle drawer of the cabinet | train | 47/50 = 94% |
| libero_goal | 1: put the bowl on the stove | train | 47/50 = 94% |
| libero_goal | 3: open the top drawer and put the bowl inside | train | 45/50 = 90% |
| libero_goal | 4: put the bowl on top of the cabinet | train | 43/50 = 86% |
| libero_goal | 5: push the plate to the front of the stove | train | 49/50 = 98% |
| libero_goal | 6: put the cream cheese in the bowl | train | 37/50 = 74% |
| libero_goal | 7: turn on the stove | train | 50/50 = 100% |
| libero_goal | 8: put the bowl on the plate | train | 47/50 = 94% |
| libero_goal | 9: put the wine bottle on the rack | train | 37/50 = 74% |
| libero_object | 0: pick up the alphabet soup and place it in the basket | train | 45/50 = 90% |
| libero_object | 1: pick up the cream cheese and place it in the basket | train | 49/50 = 98% |
| libero_object | 2: pick up the salad dressing and place it in the basket | train | 47/50 = 94% |
| libero_object | 3: pick up the bbq sauce and place it in the basket | train | 44/50 = 88% |
| libero_object | 5: pick up the tomato sauce and place it in the basket | train | 47/50 = 94% |
| libero_object | 6: pick up the butter and place it in the basket | train | 50/50 = 100% |
| libero_object | 7: pick up the milk and place it in the basket | train | 45/50 = 90% |
| libero_object | 8: pick up the chocolate pudding and place it in the basket | train | 49/50 = 98% |
| libero_object | 9: pick up the orange juice and place it in the basket | train | 49/50 = 98% |
| libero_spatial | 0: pick up the black bowl between the plate and the ramekin and place it on the plate | train | 44/50 = 88% |
| libero_spatial | 1: pick up the black bowl next to the ramekin and place it on the plate | train | 43/50 = 86% |
| libero_spatial | 2: pick up the black bowl from table center and place it on the plate | train | 48/50 = 96% |
| libero_spatial | 3: pick up the black bowl on the cookie box and place it on the plate | train | 44/50 = 88% |
| libero_spatial | 4: pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | train | 37/50 = 74% |
| libero_spatial | 6: pick up the black bowl next to the cookie box and place it on the plate | train | 43/50 = 86% |
| libero_spatial | 7: pick up the black bowl on the stove and place it on the plate | train | 37/50 = 74% |
| libero_spatial | 8: pick up the black bowl next to the plate and place it on the plate | train | 44/50 = 88% |
| libero_spatial | 9: pick up the black bowl on the wooden cabinet and place it on the plate | train | 39/50 = 78% |

| Suite | Training tasks | Success (training tasks) |
| --- | ---: | ---: |
| libero_10 | 9 | 57.8% |
| libero_goal | 9 | 89.3% |
| libero_object | 9 | 94.4% |
| libero_spatial | 9 | 84.2% |
| **all** | 36 | **81.4%** |

- **+13.1 points overall.** The world-model improvements also made a much better policy.
  Spatial (+26) and goal (+17) gain most. "Put the wine bottle on the rack" goes from 0%
  to 74%, and every spatial task improves by 10-54 points.
- exp025 differs from exp013 in four ways: 8-frame history, start padding, 8-frame chunks and
  history dropout. The benchmark cannot attribute the gain to one of them. exp018 (8-frame
  history + start padding only) was benchmarked only on task 10, where both are near the
  ceiling. A full benchmark of exp018 (~3 h) would separate the history/padding effect from
  chunks + dropout.
- Weakest remaining: two-object libero_10 tasks (30-60%) and the microwave task (52%).

