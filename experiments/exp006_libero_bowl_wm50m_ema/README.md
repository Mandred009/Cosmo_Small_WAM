# exp006: exp005 with EMA weights

**Status:** done (EMA stabilises and improves samples; still behind copy-last)
**Date:** 2026-11-11
**Builds on:** exp005 (reuses exp004's VAE)

## Goal

exp005's raw weights fluctuated: val noise MSE jumped from 0.0198 (epoch 40) to 0.0263
(epoch 50), and 256-window sampled pixel MSE was 0.00196 at epoch 44 but 0.01247 at
epoch 50. Test whether sampling from an exponential moving average of the weights (as
DiT does) gives stable, better samples. Check:

- `noise_mse/val` (EMA) vs `noise_mse/val_raw` (same run, raw weights).
- 256-window sampled pixel/latent MSE vs copy-last for best.pt and last.pt, compared
  with exp005 (0.00196 / 0.01247 vs copy-last 0.00070).

## Data

Same as exp001-005: task 10 "put the bowl on the plate" only, 40 train / 9 val episodes,
3,587 / 780 windows.

## Changes from exp005

- `wam.train.ema_decay`: none -> 0.999 (new option in `train_wm.py`). The average
  covers roughly the last 1,000 optimizer steps (~4.4 epochs of 225 steps); DiT's 0.9999
  would span this entire 11,250-step run.
- EMA weights are used for validation, previews and `model_state_dict` in checkpoints;
  raw weights are saved as `raw_model_state_dict` and logged as `noise_mse/val_raw`.
- Outputs in `runs/exp006_libero_bowl_wm50m_ema/wm`

Everything else as exp005: 48.6M parameters, sinusoidal timestep embedding, 50 epochs,
batch 16, lr 1e-4, epsilon prediction, same seed.

## Commands

```bash
C=experiments/exp006_libero_bowl_wm50m_ema/config.yaml
R=runs/exp006_libero_bowl_wm50m_ema
mkdir -p $R
set -o pipefail
.venv/bin/python train_wm.py --config $C 2>&1 | tee $R/wm.log
.venv/bin/tensorboard --logdir $R
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| World model | 48,637,888 | 48,637,888 | as exp005; the EMA copy adds 48.6M non-trained parameters in memory |
| VAE (frozen, from exp004) | 395,715 | 0 | |

## Results

**Validation noise MSE.** EMA lagged early (0.563 at epoch 5, 0.092 at 10) while it still
averaged in the first weights, matched raw at about epoch 20, and was better from epoch 25.

| Epoch | 40 | 44 | 47 | 50 |
| --- | ---: | ---: | ---: | ---: |
| EMA (`noise_mse/val`) | 0.0188 | 0.0181 | 0.0175 | **0.0172** |
| raw (`noise_mse/val_raw`) | 0.0202 | 0.0196 | 0.0268 | 0.0250 |
| exp005 raw | 0.0198 | 0.0197 | — | 0.0263 |

EMA falls steadily every epoch and was still falling at epoch 50. Raw weights swing
between 0.0196 and 0.0268, as in exp005, so the raw-weight training reproduced exp005.

**Sampled one-step predictions, 256 val windows** (best.pt = last.pt = epoch 50):

| Run | latent MSE pred | latent MSE copy-last | pixel MSE pred | pixel MSE copy-last |
| --- | ---: | ---: | ---: | ---: |
| exp005 best (epoch 44) | 0.381 | 0.095 | 0.00196 | 0.00070 |
| exp005 last (epoch 50) | 2.337 | 0.095 | 0.01247 | 0.00070 |
| **exp006 (epoch 50, EMA)** | **0.254** | 0.095 | **0.00127** | 0.00070 |

The 4-window preview is now smooth too: 0.0008 at epoch 40 falling to 0.00058 at 50.

Visually (`predictions_val.png`): exp005's blotchy artifacts are gone; predictions are
clean and hard to tell apart from the targets by eye at this size.

## Conclusion and next steps

EMA works: samples are stable between epochs, 35% better in pixels than exp005's best
checkpoint, and clean. They are still 1.8× worse than copy-last in pixels (2.7× in
latents). Consecutive frames differ very little, so copy-last is a strong baseline for
one step. Next candidates:

- Train longer: EMA val loss was still falling at epoch 50.
- v-prediction for the remaining poorly conditioned first DDIM step.
- Measure where errors are (static background vs moving arm/bowl), and evaluate
  multi-step rollouts, where copying the last frame stops being competitive.
