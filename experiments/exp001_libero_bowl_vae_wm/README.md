# exp001: VAE then world model on one LIBERO task

**Status:** abandoned (VAE posterior collapse; continued in exp002)
**Date:** 2026-11-11
**Builds on:** base config

## Goal

First end-to-end run on real demonstrations. Train the spatial VAE on one LIBERO task,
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

## Changes from the base config

- `vae.train.data_dir`, `dit.train.data_dir`: `data/random_play` -> `data/libero_demos/put_the_bowl_on_the_plate`
- `vae.train.batch_size`: 4 -> 16; `vae.train.epochs`: 10 -> 30
- `dit.train.batch_size` (inherited by the world model): 4 -> 16; `dit.train.epochs`: 10 -> 100
- `dit.train.vae_checkpoint`: this experiment's VAE (`runs/exp001_libero_bowl_vae_wm/vae/best.pt`)
- `wam.model.proprio_source`: `joint_pos` -> `eef_pose`; `proprio_obs_len`: 8 -> 7 (the demos have no joint positions)
- All `output_dir`s point to `runs/exp001_libero_bowl_vae_wm/`

## Commands

```bash
C=experiments/exp001_libero_bowl_vae_wm/config.yaml
R=runs/exp001_libero_bowl_vae_wm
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

Stopped during VAE epoch 24 of 30; the world model was not trained.

- The VAE collapsed to the prior. On 16 frames from epoch 21: mean |μ| = 0.0006 and
  mean σ² = 1.0002, so every image encodes to N(0, I). KL fell to 0.04 nats in total.
- Reconstructions are one flat dark-teal image. Decoding an unrelated N(0, I) sample
  gives the same MSE (0.0390) as decoding the image's own sample (0.0389); decoding μ
  gives 0.0553.
- Logged MSE (train 0.040, val 0.051) looked plausible. Only the preview images and KL
  showed the problem.

## Conclusion and next steps

`beta = 0.001` is far too strong for this loss. Reconstruction MSE is averaged over
196,608 pixel values, while KL is summed over 16,384 latent values. Against a summed
reconstruction loss, the effective β is 0.001 × 196,608 ≈ 197. Rerun with
`vae.train.beta = 1e-6` (effective β ≈ 0.2) in exp002.
