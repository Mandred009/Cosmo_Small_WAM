# exp022: one-step self-forcing fine-tune from exp018

**Status:** done (first change that slows frame drift)
**Date:** 2026-11-16
**Builds on:** exp018 (K=8, start padding), fine-tuned

## Goal

Re-anchoring (exp013) showed that dream drift is compounding error, and neither more
nor uncompressed history slowed it (exp017-020). Train on the model's own output: for half
of the training samples, the most recent history frame and the current state are replaced
by the model's prediction of them from the window one step earlier. That prediction is
generated with 4 DDIM steps, without gradient, using the training weights. The model learns
to continue from its own imperfect frames instead of perfect encoded ones.

## Changes from exp018

- `wam.train.self_forcing_prob: 0.5`, `self_forcing_steps: 4` (new, `train_wam.py`). The dataset also
  returns the window one step earlier; samples whose earlier window would start before the
  padding are excluded. History noise is applied after the replacement, as usual.
- `wam.train.init_checkpoint`: exp018 `last.pt` (epoch 91); 20 more epochs. Compare with exp023 (same fine-tune without self-forcing).

Everything else as exp018 (20-epoch fine-tune from exp018).

Evaluation (same as exp017-020): `eval_sim.py` task 10 × 20, `eval_dream.py` 4 tasks × 20 dreams, re-anchoring every 20 on bowl/milk × 10.

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp022_wam_self_forcing/config.yaml 2>&1 | tee runs/exp022_wam_self_forcing/wam.log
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

**Self-forcing slows frame drift**, the first intervention to do so. Against the equal-length
control (exp023), dream frame error is 20-40% lower at step 10 and 15-41% lower at step 30
on all four tasks, mean error over 100 steps is 7-20% lower, and error after a re-anchor
grows ~18% more slowly. The long drawer task gets 25% valid dreamed plans (every earlier
model: 0-10%). Closed loop is unchanged (100%), and error right after a real frame is about
the same.

Caveat: dreamed robot-state error got worse on some tasks at long horizons (bowl, step 100:
0.018 vs 0.006). Self-forcing also replaces the input state with the model's own
prediction, and that part may need tuning (e.g. self-force frames only, or a lower probability).

This was the cheapest version: one generated frame per sample, 20 epochs, p=0.5. Next:
multi-step self-forcing (2-4 generated frames, so the model practises chains of its own
errors) and/or a longer run; consider self-forcing frames but not state.
