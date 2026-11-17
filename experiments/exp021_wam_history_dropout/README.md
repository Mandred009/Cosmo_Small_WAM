# exp021: history dropout in the exp018 setup

**Status:** running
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

Pending.

## Conclusion and next steps

Pending.
