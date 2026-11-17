# exp018: start-padded windows, 8-frame history

**Status:** done
**Date:** 2026-11-14
**Builds on:** exp015; part of a 3-run comparison (exp017 K=4 control, exp018 K=8, exp019 K=16), run in parallel

## Goal

exp015/exp016 (K=8/16) collapsed in closed loop (task 10: 70% / 15% vs 96-98% for K=4)
and in dreams. The cause: the demos have their no-op actions filtered out (0.4% near
zero, motion from the first step), while every simulator evaluation starts with
stationary settle frames and zero actions, out of distribution with K-1 zero past
actions. Start padding makes that start in distribution. Questions:

1. Does padding restore closed-loop success for K=8/16 (and change K=4)?
2. With the start fixed, does a longer history slow dream drift?

## Changes from exp015

- `wam.train.start_padding: true` (new, `train_wam.py`): each episode gets K-1 extra windows
  whose history starts before frame 0. Missing frames are copies of the first frame;
  missing past actions are the normalized settle action (no motion, gripper open), as
  used by `eval_sim.py` / `eval_dream.py`. Targets are the real frames 1..K-1, states and
  action chunks. Applied to train, val and test splits.


Everything else as exp015 (history 8, 48.6M DiT, 91 epochs, best.pt by val policy action MSE).

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp018_wam_pad_history8/config.yaml 2>&1 | tee runs/exp018_wam_pad_history8/wam.log
```

## Model parameters

As exp015.

## Results

Evaluated with best.pt (`eval_sim.py`, `eval_dream.py` incl. `--anchor-every 20`), next to the other runs of the comparison:

| | exp013 (K=4, no pad) | exp017 (K=4, pad) | exp018 (K=8, pad) | exp019 (K=16, pad) |
| --- | ---: | ---: | ---: | ---: |
| closed loop, put the bowl on the plate (20 eps) | 96-98% | 95% | **100%** | **100%** |
| unpadded K=8 / K=16 (exp015 / exp016), same task | — | — | 70% | 15% |
| dream validity: bowl / milk / black bowl center / bowl in drawer (20 dreams) | 65 / 75 / 65 / 10% | 50 / 70 / 25 / 0% | **100 / 75 / 85 / 5%** | 75 / 50 / 35 / 0% |
| dream pixel MSE step 30, bowl / milk | 0.0065 / 0.0029 | 0.0065 / 0.0031 | 0.0061 / 0.0033 | 0.0068 / 0.0043 |
| dream pixel MSE step 10, bowl | 0.0016 | 0.0012 | 0.0011 | 0.0020 |
| re-anchor every 20, pixel MSE 1 / 10 / 20 steps after an anchor, bowl | 0.0007 / 0.0035 / 0.0055 | 0.0007 / 0.0038 / 0.0059 | 0.0007 / 0.0035 / 0.0049 | 0.0008 / 0.0046 / 0.0071 |
| re-anchor every 20, success bowl / milk (10 eps) | 90 / 90% | 90 / 100% | 90 / 90% | 80 / 100% |
| final val policy action MSE (val includes padded windows from exp017 on) | 0.033 | 0.0235 | 0.0169 | 0.0391 |

20-episode rates are uncertain by about ±10 points, 10-episode rates by about ±15.

- **Start padding fixes the collapse.** K=8/16 closed loop goes from 70% / 15% to 100% / 100%.
  For K=4 it changes little (95% vs 96-98%).
- **A longer history does not slow frame drift.** Dream pixel error and its regrowth after
  an anchor are about the same for K=4 and K=8, and slightly worse for K=16. With the
  1×1-conv history encoder, all frames are squashed into one 64-channel map, so extra
  frames add little usable memory for the image.
- **K=8 gives the most reliable dreamed actions**: 100 / 75 / 85% on the short tasks, vs
  65 / 75 / 65% for exp013, with the same frame quality. The longer action/state history
  seems to help the policy and the state rollout more than the image. K=16 is worse at both.
- The long drawer task remains unsolved in dreams (0-10%) for every variant.

## Conclusion and next steps

Best variant so far: 100% closed loop on task 10 and the most valid dreamed plans. Frame drift is unchanged, so self-forcing (training on own rollouts) remains the next step for image fidelity; start padding and K=8 should be the base recipe for it.

## Inference history-noise sweep (`eval_dream.py --history-noise`, best.pt)

The model is trained with history noise U(0, 0.7) and its level as conditioning; evaluations
used noise 0. Does adding noise at sampling time help dreams? 20 dreams per task, plus
re-anchoring every 20 on 10 dreams per task.

| Inference noise | bowl: pixel MSE step 30 | bowl: dream validity | milk: pixel MSE step 30 | milk: dream validity | pixel MSE 10 steps after an anchor, bowl / milk |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.0061 | 100% | 0.0033 | 75% | 0.0035 / 0.0020 |
| 0.05 | 0.0062 | 90% | 0.0033 | 30% | 0.0035 / 0.0020 |
| 0.1 | 0.0062 | 85% | 0.0033 | 35% | 0.0034 / 0.0020 |
| 0.2 | 0.0061 | 95% | 0.0033 | 35% | 0.0035 / 0.0020 |

Frame error is identical at every level: the model is conditioned on the noise level and
absorbs it, so inference noise gives no robustness. It lowers the validity of dreamed
milk plans (75% → 30-35%; bowl unchanged within noise). Keep inference noise at 0.

