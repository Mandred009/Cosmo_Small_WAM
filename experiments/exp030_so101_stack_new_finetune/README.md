# exp030: fine-tune the community-pretrained WAM (exp026) on the 31 stacking demonstrations

**Status:** done (best of the three on policy and layout, but still memorizes)
**Date:** 2026-11-26
**Builds on:** exp026 (pretrained on 12.6k community SO-100/101 wrist episodes), exp028 (same data from scratch)

## Goal

exp028 trained from scratch on 31 teleoperated demonstrations and overfit. Does starting from the
community-pretrained exp026 model, which already knows SO-101 arm dynamics and wrist-camera views,
give a better policy and world model from the same demonstrations? Same data and validation
episodes as exp028 and exp029.

## Changes from exp028

- No VAE training: exp026's community VAE (reconstruction MSE 0.00087 on this scene; exp028's own VAE: 0.00046).
- `init_checkpoint`: exp026 `best.pt` (raw weights train, the EMA continues from its sampling weights).
- New `keep_init_stats: true` (train_wam.py): normalize latents, actions and states with exp026's
  statistics, as the pretrained network expects (its state std is ~10× this data's), instead of
  recomputing them from the 25 training demonstrations.
- 300 epochs (~115k steps), same lr (1e-4).

Smoke test (5 batches): val total loss 0.66 before real training (exp028's best: 0.83).

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp030_so101_stack_new_finetune/config.yaml 2>&1 | tee runs/exp030_so101_stack_new_finetune/wam.log
.venv/bin/python eval_wam.py runs/exp030_so101_stack_new_finetune --horizon 30 --starts 0 100 300
```

## Results

**WAM** (300 epochs, ~115k steps). Val loss lowest at epoch ~70 (0.54) and rises after (0.76; not
comparable with exp028/029 losses: different VAE and normalization). The sampled val policy MSE kept
improving slowly: `best.pt` = epoch 300 (1.86; exp028 1.95, exp029 1.93).

**Offline evaluation** (best.pt, 18 rollouts from the same 6 val demonstrations as exp028):

| step | pixel MSE WAM | copy last | exp028 | exp029 | state MSE WAM | keep start state |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0029 | 0.0017 | 0.0019 | 0.0017 | 0.37 | 0.46 |
| 10 | **0.0058** | 0.0109 | 0.0083 | 0.0074 | 0.99 | 30.3 |
| 30 | **0.0092** | 0.0263 | 0.0108 | 0.0103 | 3.26 | 220 |

| policy (raw) | first action MSE | chunk MSE | exp028 first / chunk |
| --- | ---: | ---: | ---: |
| policy mode | **0.282** | **1.896** | 0.382 / 1.997 |
| joint mode | 0.275 | 1.991 | 0.362 / 1.989 |
| repeat last action | 0.454 | 4.058 | |

Train vs val policy chunk MSE (6 demonstrations each, raw): train 0.080, val 1.846 (exp028: 0.069 / 1.971).

Rollout example: frames are blurrier than exp028's (the community VAE and WAM blur, as in exp026),
which costs at step 1, but the scene layout holds: the second cube and the tray stay in place
(blurred) through step 20 instead of disappearing, so pixel error from step 5 on is the lowest of the three.

## Conclusion and next steps

Pretraining helps somewhat: the best next-action error of the three (0.28 vs 0.38; 1.6× better than
repeating the last action) and a world model that keeps the scene layout, at the price of blurrier
frames. It does not fix the core problem: on 25 demonstrations every variant memorizes (train 0.08 vs
val 1.85). More real demonstrations remain the main lever; when they exist, fine-tuning from exp026
(with `keep_init_stats`) is the better starting point for the world model.
