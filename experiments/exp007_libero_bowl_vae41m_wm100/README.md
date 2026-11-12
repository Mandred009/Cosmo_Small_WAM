# exp007: 41.4M VAE for 100 epochs, then world model for 100 epochs

**Status:** done (VAE overfits; WM beats copy-last in latent space only)
**Date:** 2026-11-11
**Builds on:** exp006

## Goal

The exp004 VAE (396k parameters) reconstructs the scene but blurs the arm, and every
world-model prediction is decoded through it. Test whether a ~100× larger VAE trained
for 100 epochs gives sharper reconstructions, and how the exp006 world model does on its
latents when trained for 100 epochs. Check:

- VAE: val MSE vs exp004 (0.00240), arm sharpness, number of active latent channels
  (exp002/exp004: 3 of 64).
- World model: EMA val noise MSE and 256-window sampled pixel/latent MSE vs copy-last
  (exp006: pixel 0.00127 vs 0.00070). Latent MSE is not comparable across VAEs; pixel
  MSE is.

The VAE is still trained with pixel MSE + KL only. MSE alone tends to blur fine detail
however large the network; sharper decoders usually add a perceptual (LPIPS) or
adversarial loss. This run tests capacity and training length only.

## Data

Same as exp001-006: task 10 "put the bowl on the plate" only, 40 train / 9 val episodes
(3,747 / 816 frames), 3,587 / 780 world-model windows.

## Changes from exp006

- `vae.model.width`: 32 -> 128 and `vae.model.res_blocks`: 0 -> 2 (new options in
  `vae_model.py`): channels 128/256/384/512 per level, with two residual 3×3 conv blocks
  at every resolution in encoder and decoder. Latent shape unchanged: 64 × 16 × 16.
- `vae.train.epochs`: 50 -> 100; the VAE is retrained (`runs/exp007_libero_bowl_vae41m_wm100/vae`)
- `dit.train.epochs` (world model): 50 -> 100
- `dit.train.vae_checkpoint`: this experiment's VAE

Unchanged: VAE beta 1e-6, batch 16, lr 1e-4 (VAE with ReduceLROnPlateau); world model
48.6M parameters, sinusoidal timestep embedding, EMA 0.999, mean latents, epsilon prediction.

## Commands

```bash
C=experiments/exp007_libero_bowl_vae41m_wm100/config.yaml
R=runs/exp007_libero_bowl_vae41m_wm100
mkdir -p $R
set -o pipefail
.venv/bin/python train_vae.py --config $C 2>&1 | tee $R/vae.log &&
.venv/bin/python train_wm.py  --config $C 2>&1 | tee $R/wm.log
.venv/bin/tensorboard --logdir $R
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| VAE | 41,405,827 | 41,405,827 | encoder 20,719,360; decoder 20,686,467 (exp004: 395,715) |
| World model | 48,637,888 | 48,637,888 | as exp005/exp006 |
| VAE (frozen in WM run) | 41,405,827 | 0 | |

## Results

### VAE

| Epoch | 20 | 40 | 47 (best) | 60 | 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train MSE | 0.00097 | 0.00054 | — | 0.00034 | 0.00031 |
| val MSE | 0.01016 | 0.00565 | 0.0043 (val loss 0.00459) | 0.00485 | 0.00489 |

- The VAE overfits. Train MSE ends 16× lower than val, and val is worse than the 396k
  exp004 VAE (0.00240). `ReduceLROnPlateau` cut the learning rate from epoch ~50 (1.2e-8
  by epoch 100), so the last ~50 epochs changed nothing; best.pt is epoch 47.
- Reconstructions (epoch 100): on training frames the arm is much sharper than in
  exp004. On validation frames the arm in its start pose is faint or missing, and the
  cabinet is blotchy in both.
- Latent use dropped: 1 of 64 channels active (exp004: 3); KL 253 (exp004: 1443).

### World model (100 epochs, EMA)

EMA val noise MSE 0.0140 (raw 0.0161), still falling at epoch 100 (exp006: 0.0172 at 50).

256 val windows, `best.pt` (epoch 100). The first two columns compare with the *decoded*
target; the rest compare with the real camera frame:

| Run | pixel pred vs decoded | copy-last vs decoded | **pred vs real** | VAE recon vs real | decoded last frame vs real | real copy-last |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exp006 | 0.00127 | 0.00070 | **0.00365** | 0.00241 | 0.00314 | 0.00209 |
| exp007 | 0.00046 | 0.00149 | **0.00477** | 0.00432 | 0.00574 | 0.00209 |

Latent MSE: exp007 prediction 0.104 vs copy-last 0.122. This is the first run to beat
copy-last in latent space (exp006: 0.254 vs 0.095).

## Conclusion and next steps

- The world model works in latent space: it beats copying the last frame, and its
  prediction (0.00477 vs real) is close to the VAE's own reconstruction limit (0.00432).
- Against real frames, exp007 is worse than exp006 because its VAE generalises worse.
  Comparing against decoded targets hid this, so earlier comparisons across runs with
  different VAEs were misleading. From now on, compare runs with pixel MSE against real frames.
- With either VAE, reconstructing the target alone (0.0024 / 0.0043) has higher error than
  copying the real last frame (0.0021). No one-step prediction can beat real copy-last
  until the VAE improves; the VAE is now the bottleneck.
- The VAE needs more data more than more parameters. It needs only frames, not actions,
  so it can train on all 40 LIBERO tasks (273,465 frames vs 3,747), or at least on frames
  from many tasks. Alternatives: augmentation, weight decay, or keeping the smaller VAE.
- The 4-window TensorBoard preview and the eval should also report MSE against real
  frames; the current `preview_pixel_mse` uses decoded targets.
