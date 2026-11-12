# exp004: VAE 50 epochs, then world model 50 epochs

**Status:** done (better VAE; world-model samples still fail)
**Date:** 2026-11-11
**Builds on:** exp003

## Goal

exp002's VAE was still improving at epoch 30 (val loss falling every epoch). Train it
longer (50 epochs), then train the world model for 50 epochs on its mean latents. Check:

- VAE: lower val MSE than exp002's 0.00436, sharper arm in reconstructions, more
  active latent channels than exp002's 3 of 64?
- World model: val noise MSE vs exp003 (0.063 after 100 epochs, 0.074 at epoch 60), and
  whether samples still diverge (`preview_pixel_mse` vs `preview_pixel_mse_copy_last`).
  Noise prediction is unchanged, so samples are expected to still fail at high t.

## Data

Same as exp001-003: task 10 "put the bowl on the plate" only, 49 demos, 40 train / 9 val
episodes, 3,587 / 780 world-model windows.

## Changes from exp003

- `vae.train.epochs`: 30 -> 50, and the VAE is retrained (`runs/exp004_libero_bowl_vae50_wm50/vae`)
- `dit.train.epochs` (world model): 100 -> 50
- `dit.train.vae_checkpoint`: this experiment's VAE
- All outputs in `runs/exp004_libero_bowl_vae50_wm50/`

Unchanged: VAE beta 1e-6, `latent_source: mean`, epsilon prediction, linear schedule,
batch size 16, lr 1e-4.

## Commands

```bash
C=experiments/exp004_libero_bowl_vae50_wm50/config.yaml
R=runs/exp004_libero_bowl_vae50_wm50
mkdir -p $R
set -o pipefail
.venv/bin/python train_vae.py --config $C 2>&1 | tee $R/vae.log &&
.venv/bin/python train_wm.py  --config $C 2>&1 | tee $R/wm.log
.venv/bin/tensorboard --logdir $R
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| VAE | 395,715 | 395,715 | encoder 202,016; decoder 193,699 |
| World model | 5,370,048 | 5,370,048 | unchanged from exp001-003 |

## Results

**VAE** (50 epochs, best = last): val loss 0.00384, val MSE 0.00240 (exp002: 0.00436 at
epoch 30), KL 1443. Val loss was still falling at epoch 50. The arm is now visible in
reconstructions, though blurry. Still only 3 of 64 channels active (mean σ² < 0.5);
consecutive-frame MSE of normalized μ latents is 0.054.

**World model** (50 epochs): val noise MSE 0.0866 (best 0.0850 at epoch 48), train
0.0856. That is about where exp003 was at the same epoch (0.088 at 40, 0.074 at 60), so
the better VAE did not change world-model training. Samples are still noise: val
`preview_pixel_mse` 0.273 vs `preview_pixel_mse_copy_last` 0.00062.

Per-timestep probe on `best.pt`, 8 validation windows (copy-last latent MSE = 0.111):

| t | noise MSE | implied x0 MSE |
| ---: | ---: | ---: |
| 0 | 0.952 | 0.0001 |
| 50 | 0.185 | 0.0057 |
| 100 | 0.121 | 0.0142 |
| 200 | 0.091 | 0.048 |
| 400 | 0.066 | 0.276 |
| 600 | 0.054 | 2.07 |
| 999 | 0.060 | 1480 |

Same failure as exp003: noise error levels off near 0.06 at high t, and the first DDIM
step amplifies it about 156×. Full DDIM from noise ends at latent MSE 1143; from the last
history frame noised to t=300 it ends at 0.210, still worse than copy-last.

## Conclusion and next steps

More VAE training helps reconstructions, and the VAE was still improving, so it is
worth training longer. More world-model epochs keep lowering noise MSE, but cannot fix
sampling while the model predicts noise. The next step is still the parameterization:
v-prediction plus a sinusoidal timestep embedding (see exp003).
