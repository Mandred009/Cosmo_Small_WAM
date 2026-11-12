# exp002: VAE (beta 1e-6) then world model on one LIBERO task

**Status:** done (VAE usable; world model failed, continued in exp003)
**Date:** 2026-11-11
**Builds on:** exp001 (abandoned after VAE posterior collapse)

## Goal

Repeat exp001 with a KL weight that does not collapse the VAE. Train the spatial VAE on one LIBERO task,
then train the action-conditioned world model on its latents. Questions:

- Does the VAE reconstruct the scene well enough (bowl, plate, gripper visible)?
- Does the world model's one-step prediction beat the copy-last-frame baseline
  (`preview_pixel_mse` vs `preview_pixel_mse_copy_last` on validation)?

## Data

Task 10 of `physical-intelligence/libero`, "put the bowl on the plate": 49 demos,
91–111 transitions each, 256×256 `agentview_rgb`. Converted with:

```bash
.venv/bin/python convert_libero.py --task 10
```

Episodes are split 80/20 by episode (seed 42): 40 train, 9 validation.

## Changes from exp001

- `vae.train.beta`: 0.001 -> 1e-6 (effective β ≈ 0.2 against summed MSE instead of ≈ 197)
- All `output_dir`s and `vae_checkpoint` point to `runs/exp002_libero_bowl_vae_beta1e-6/`

## exp001's changes from the base config (kept)

- `vae.train.data_dir`, `dit.train.data_dir`: `data/random_play` -> `data/libero_demos/put_the_bowl_on_the_plate`
- `vae.train.batch_size`: 4 -> 16; `vae.train.epochs`: 10 -> 30
- `dit.train.batch_size` (inherited by the world model): 4 -> 16; `dit.train.epochs`: 10 -> 100
- `dit.train.vae_checkpoint`: this experiment's VAE (`runs/exp002_libero_bowl_vae_beta1e-6/vae/best.pt`)
- `wam.model.proprio_source`: `joint_pos` -> `eef_pose`; `proprio_obs_len`: 8 -> 7 (the demos have no joint positions)

## Commands

```bash
C=experiments/exp002_libero_bowl_vae_beta1e-6/config.yaml
R=runs/exp002_libero_bowl_vae_beta1e-6
mkdir -p $R
set -o pipefail  # so a failed VAE run stops the chain despite tee
.venv/bin/python train_vae.py --config $C 2>&1 | tee $R/vae.log &&
.venv/bin/python train_wm.py  --config $C 2>&1 | tee $R/wm.log
.venv/bin/tensorboard --logdir $R
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| VAE | 395,715 | 395,715 | encoder 202,016; decoder 193,699 |
| World model | 5,370,048 | 5,370,048 | DiT blocks 4,733,952; timestep embedding 256,000; patch embedding 131,328; action encoder 73,216; proprio encoder 67,840; history encoder 41,152 |
| VAE (frozen in WM run) | 395,715 | 0 | |

## Results

**VAE** (30 epochs, best = last): val loss 0.00583 (MSE 0.00436, KL 1471); train MSE
0.00354. Validation loss was still falling. Reconstructions (decoded from μ) show the
cabinet, bottle, stove, bowl and plate clearly; the arm is blurry and faint.

**World model** (100 epochs, best = last): val noise MSE 0.2722 (train 0.2994). The
samples failed: decoded predictions are saturated noise. On validation previews,
`preview_pixel_mse` = 0.286 (best 0.274 at epoch 46) vs `preview_pixel_mse_copy_last` = 0.0019.

Diagnosis (on the best checkpoints):

- Only 3 of 64 VAE latent channels are active (mean σ² < 0.5). The other 61 sit at the
  prior, so a posterior *sample* is mostly fresh N(0, 1) noise in those channels.
- With sampled latents (`latent_source: posterior_sample`), consecutive frames differ
  by normalized MSE 1.82, about twice the variance: frames look independent, so the
  history cannot predict the target. With the posterior mean, the same MSE is 0.043.
- The world model's x0 estimate at t=500 has MSE 1.11 (no information about the
  target), and at t=999 its noise error is 0.026 against an ideal of ~4e-5. DDIM divides
  that error by sqrt(ᾱ_T) ≈ 0.006 in the first step and the samples blow up.

## Conclusion and next steps

The VAE is good enough to keep. The world model must be trained on deterministic μ
latents instead of posterior samples: exp003 reuses this VAE with
`wam.train.latent_source: mean`. Separately, a VAE with more active channels (lower
beta, or fewer latent channels) is worth trying later.
