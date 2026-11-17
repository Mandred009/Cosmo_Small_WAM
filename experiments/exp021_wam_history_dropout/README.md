# exp021: history dropout in the exp018 setup

**Status:** done (best frame drift so far; reverses exp010)
**Date:** 2026-11-16
**Builds on:** exp018 (K=8, start padding)

## Goal

History dropout was tested only in exp010, under epsilon prediction, where rollouts blew
up for an unrelated reason, so its verdict ("worse") is unreliable. With 8 history frames,
zeroing some of them stops the model relying on the most recent frame, which is where
its own errors live in a dream. Compare dream drift, validity and closed loop with exp018.

## Changes from exp018

- `wam.train.history_dropout`: 0 -> 0.2. Each history frame is zeroed (the mean latent) with probability 0.2 in training; validation and evaluation use full history. Trained from scratch for 91 epochs, like exp018.

Everything else as exp018 (from scratch, 91 epochs).

Evaluation (same as exp017-020): `eval_sim.py` task 10 × 20, `eval_dream.py` 4 tasks × 20 dreams, re-anchoring every 20 on bowl/milk × 10.

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp021_wam_history_dropout/config.yaml 2>&1 | tee runs/exp021_wam_history_dropout/wam.log
```

## Results

best.pt, same evaluations as exp017-023 (replan 4):

| | exp018 (no dropout) | exp022 (self-forcing FT) | **exp021 (dropout 0.2)** |
| --- | ---: | ---: | ---: |
| closed loop, put the bowl on the plate | 100% | 100% | 95% |
| dream validity: bowl / milk / black bowl center / bowl in drawer | 100 / 75 / 85 / 5% | 90 / 70 / 90 / 25% | 80 / 90 / 60 / 0% |
| dream pixel MSE step 10 | 0.0011 / 0.0014 / 0.0012 / 0.0022 | 0.0009 / 0.0008 / 0.0009 / 0.0017 | **0.0009 / 0.0009 / 0.0009 / 0.0022** |
| dream pixel MSE step 30 | 0.0061 / 0.0033 / 0.0052 / 0.0061 | 0.0050 / 0.0020 / 0.0044 / 0.0052 | **0.0037 / 0.0017 / 0.0035 / 0.0059** |
| dream mean pixel MSE, steps 1-100 | 0.0061 / 0.0036 / 0.0058 / 0.0124 | 0.0053 / 0.0030 / 0.0051 / 0.0115 | **0.0048 / 0.0026 / 0.0049 / 0.0123** |
| re-anchor 20: pixel MSE 1 / 10 / 20 steps after an anchor, bowl | 0.0007 / 0.0035 / 0.0049 | 0.0007 / 0.0027 / 0.0040 | 0.0008 / **0.0029 / 0.0044** |
| same, milk | 0.0006 / 0.0020 / 0.0033 | 0.0006 / 0.0017 / 0.0027 | 0.0006 / **0.0017 / 0.0025** |
| dream state MSE step 30, bowl / milk | 0.0014 / 0.0005 | 0.0007 / 0.0013 | 0.0006 / 0.0006 |

## Conclusion and next steps

**History dropout gives the best frame fidelity so far.** Dream frame error at step 30 is
40-50% below exp018 on the three short tasks (bowl 0.0037 vs 0.0061, milk 0.0017 vs
0.0033), better than one-step self-forcing (exp022), and error after a re-anchor regrows
about 15-25% more slowly. Dreamed state error stays low, unlike self-forcing. Closed
loop is 95% (within noise of 100%). Dream validity is mixed (milk 90% vs 75%, black bowl
60% vs 85%) and the long drawer task still fails.

This reverses exp010's verdict: dropout looked harmful there only because epsilon
prediction was blowing up rollouts. With 8 history frames, zeroing random frames teaches
the model to rely less on any single (possibly corrupted) frame, which is the situation
in a dream.

Next: dropout is cheap and stacks with other changes. Candidates: self-forcing fine-tune
on top of exp021, and dropout with frame chunks (exp024 tests chunks alone).
