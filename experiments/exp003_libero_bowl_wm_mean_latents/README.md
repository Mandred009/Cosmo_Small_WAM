# exp003: world model on posterior-mean latents (exp002 VAE)

**Status:** done (training improved; sampling still fails)
**Date:** 2026-11-11
**Builds on:** exp002

## Goal

exp002's world model failed because posterior-sampled latents are mostly noise (61 of 64
channels inactive). Train the same world model on deterministic posterior means μ and
check whether one-step predictions beat the copy-last-frame baseline
(`preview_pixel_mse` vs `preview_pixel_mse_copy_last` on validation).

## Data

Same as exp001/exp002: task 10 "put the bowl on the plate", 49 demos, 40 train / 9 val episodes.

## Changes from exp002

- `wam.train.latent_source`: `sample` -> `mean` (new option in `train_wm.py`)
- `dit.train.vae_checkpoint`: reuse `runs/exp002_libero_bowl_vae_beta1e-6/vae/best.pt`; the VAE is not retrained
- World-model output in `runs/exp003_libero_bowl_wm_mean_latents/wm`

## Commands

```bash
C=experiments/exp003_libero_bowl_wm_mean_latents/config.yaml
R=runs/exp003_libero_bowl_wm_mean_latents
mkdir -p $R
set -o pipefail
.venv/bin/python train_wm.py --config $C 2>&1 | tee $R/wm.log
.venv/bin/tensorboard --logdir $R
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| World model | 5,370,048 | 5,370,048 | unchanged from exp001/exp002 |
| VAE (frozen, from exp002) | 395,715 | 0 | |

## Results

100 epochs. Val noise MSE 0.0635 (best 0.0619 at epoch 99), down from 0.272 in exp002.
Sampled previews are still noise: val `preview_pixel_mse` 0.295 (best 0.292 at epoch
64) vs `preview_pixel_mse_copy_last` 0.00053.

Diagnosis on `best.pt`, 8 validation windows (normalized latents; copy-last latent MSE = 0.094):

| t | noise MSE | x0 MSE implied by the noise prediction |
| ---: | ---: | ---: |
| 0 | 0.752 | 0.0001 |
| 50 | 0.129 | 0.0040 |
| 100 | 0.089 | 0.0105 |
| 200 | 0.067 | 0.035 |
| 400 | 0.049 | 0.204 |
| 600 | 0.042 | 1.60 |
| 800 | 0.043 | 28.6 |
| 999 | 0.045 | 1118 |

- The DDIM sampler is correct: with an oracle noise predictor it returns the target
  (MSE 3e-20).
- Up to t≈200 the model beats copy-last, so it uses history and actions.
- Noise error levels off at about 0.045 for t ≥ 400. With the linear schedule,
  sqrt(ᾱ_999) ≈ 0.0064, so x0 = (z_t − sqrt(1−ᾱ)·ε̂)/sqrt(ᾱ) multiplies that error by
  ~156. The first DDIM step lands at std ~34 and later steps never recover (final latent
  MSE 887).
- Clamping x0 to the data range (±15.3) gives final MSE 13.4. Starting from the last
  history frame noised to t=300 (SDEdit-style) gives 0.177. Both are still worse than copy-last.

## Conclusion and next steps

The latent fix worked for training, but epsilon prediction is ill-conditioned at high
noise for this schedule. Generating a frame needs a parameterization that predicts the
frame directly where noise dominates. Candidates for exp004:

- v-prediction (`prediction_type: v`): well-conditioned at every t; small code change
  in the trainer and sampler.
- x0-prediction: natural for a world model, since the target is close to the last history frame.
- A schedule with less extreme ᾱ_T (e.g. cosine, or SD's scaled-linear, ᾱ_T ≈ 0.005).
- Replace the learned per-timestep `nn.Embedding(1000)` with the standard sinusoidal
  embedding + MLP; each timestep row currently sees only ~360 updates in 100 epochs.
