# exp005: 48.6M world model with sinusoidal timestep embedding

**Status:** done (samples are now scenes; still worse than copy-last)
**Date:** 2026-11-11
**Builds on:** exp004 (reuses its VAE)

## Goal

In exp003/exp004, noise prediction levelled off at about 0.06 for high t, so DDIM
samples diverge. Test whether a DiT-style sinusoidal timestep embedding plus a 9× larger
model learns high-noise steps precisely enough for epsilon-prediction sampling to work.
Both changes are made together, so a success will not say which one mattered.

Check:

- Per-timestep probe: does noise MSE at t ≥ 600 fall well below exp004's ~0.06?
- Samples: `preview_pixel_mse` vs `preview_pixel_mse_copy_last` on validation.
- Overfitting: 48.6M parameters against 3,587 highly correlated windows (40 demos);
  watch train vs val noise MSE.

## Data

Same as exp001-004: task 10 "put the bowl on the plate" only, 49 demos, 40 train / 9 val
episodes, 3,587 / 780 world-model windows.

## Changes from exp004

- `wam.model.time_embedding`: `learned` (nn.Embedding(1000, d)) -> `sinusoidal` (sin/cos features + 2-layer MLP, as in DiT; new option in `wm_model.py`)
- `dit.model.d_model`: 256 -> 512; `heads`: 4 -> 8 (head size 64); `no_dit_blocks`: 4 -> 10
- VAE not retrained: `dit.train.vae_checkpoint` = `runs/exp004_libero_bowl_vae50_wm50/vae/best.pt`
- Outputs in `runs/exp005_libero_bowl_wm50m_sintime/wm`

Unchanged: 50 epochs, batch 16, lr 1e-4, epsilon prediction, linear schedule, mean latents.

## Commands

```bash
C=experiments/exp005_libero_bowl_wm50m_sintime/config.yaml
R=runs/exp005_libero_bowl_wm50m_sintime
mkdir -p $R
set -o pipefail
.venv/bin/python train_wm.py --config $C 2>&1 | tee $R/wm.log
.venv/bin/tensorboard --logdir $R
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| World model | 48,637,888 | 48,637,888 | DiT blocks 47,262,720 (10 × 4,726,272); timestep embedding 394,240; action encoder 277,504; proprio encoder 266,752; patch embedding 262,656; output layer 131,328; history encoder 41,152 |
| VAE (frozen, from exp004) | 395,715 | 0 | |

exp004's world model had 5,370,048 parameters (9.1× smaller).

## Results

Training is much faster and lower: val noise MSE 0.110 at epoch 2 (exp004 needed 10
epochs for 0.161) and best 0.0197 at epoch 44 (exp004: 0.085). Train 0.0216 vs val
0.0263 at epoch 50, so no clear overfitting despite 48.6M parameters. Val loss jumped
at epoch 50 (0.0198 at 40 -> 0.0263 at 50): the raw weights fluctuate.

Per-timestep probe on `best.pt` (epoch 44), 8 val windows (copy-last latent MSE = 0.111):

| t | noise MSE (exp004) | noise MSE (exp005) | implied x0 MSE (exp005) |
| ---: | ---: | ---: | ---: |
| 50 | 0.185 | 0.083 | 0.0026 |
| 200 | 0.091 | 0.023 | 0.012 |
| 400 | 0.066 | 0.0089 | 0.037 |
| 600 | 0.054 | 0.0031 | 0.117 |
| 999 | 0.060 | 0.0024 | 59.4 |

Sampling no longer diverges: full 50-step DDIM ends at latent MSE 0.57 (exp004: 1143).

Sampled one-step predictions, 256 evenly spaced val windows:

| Checkpoint | latent MSE pred | latent MSE copy-last | pixel MSE pred | pixel MSE copy-last |
| --- | ---: | ---: | ---: | ---: |
| best.pt (epoch 44) | 0.381 | 0.095 | 0.00196 | 0.00070 |
| last.pt (epoch 50) | 2.337 | 0.095 | 0.01247 | 0.00070 |

The TensorBoard 4-window preview beat copy-last once (epoch 46: 0.00042 vs 0.00062),
but that was a lucky sample. The preview metric varies a lot between epochs (0.0049 at
40, 0.0104 at 50), so it is too noisy to judge a run by.

Visually (`predictions_val.png`, epoch 50): predictions are recognisable scenes with
the right layout and roughly the right arm pose, with blotchy artifacts on the table
and the arm.

## Conclusion and next steps

The sinusoidal embedding plus the larger model fixed the divergence; the changes were
made together, so which one mattered is unknown. Samples are still about 3× worse than
copy-last in pixels and vary strongly between checkpoints. Remaining issues and candidates:

- Weight fluctuation: DiT samples from an EMA of the weights (decay 0.9999). Cheap, and
  should stabilise checkpoints and samples.
- The first DDIM step is still poorly conditioned (x0 MSE 59 at t=999). v-prediction
  would remove that.
- Evaluation: score with many windows (the 256-window evaluation above) instead of the
  4-window preview; worth adding to `train_wm.py` as a per-epoch metric.
