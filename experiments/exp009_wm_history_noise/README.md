# exp009: history noise augmentation

**Status:** done (helps only with x0 clamping; rollouts still lose the arm)
**Date:** 2026-11-12
**Builds on:** exp008 (reuses its VAE)

## Goal

exp008's world model beats copy-last one step ahead, but closed-loop rollouts diverge
after ~3 steps (pixel MSE 0.142 vs copy-last 0.009 at step 20). It trained only on clean
history, so its own imperfect predictions put the history out of distribution. Train it
to handle corrupted history, as in GameNGen. Compare with exp008 and exp010:

- Closed-loop rollout error at steps 5/10/20/50 vs exp008 and copy-last.
- One-step quality (val noise MSE, 256-window pixel MSE vs real frames) should not get much worse.

## Changes from exp008

- `wam.train.history_noise_max`: 0 -> 0.7. Each training sample adds Gaussian noise
  with std ~ U(0, 0.7) to all history latents (normalized, std ~1).
- The model gets the noise level as conditioning: a second sinusoidal embedding + MLP
  (`history_noise_embedding`, level × 1000 as the "timestep"), added to the other conditioning.
- `wam.train.history_noise_infer`: 0.1, the noise added to the history when sampling
  (previews and `eval_rollout.py`). Rollouts are also evaluated with no noise.
- Validation loss uses clean history (level 0).
- VAE not retrained: `dit.train.vae_checkpoint` = `runs/exp008_vae_all_tasks_wm_bowl/vae/best.pt`
- Outputs in `runs/exp009_wm_history_noise/wm`

Unchanged: 48.6M-parameter DiT, sinusoidal timestep embedding, EMA 0.999, 100 epochs,
batch 16, lr 1e-4, epsilon prediction, mean latents.

## Data

Same as exp008: world model on task 10 only (40 train / 9 val episodes, 3,587 / 780
windows); frozen VAE from exp008 (trained on all 40 tasks).

## Commands

```bash
C=experiments/exp009_wm_history_noise/config.yaml
R=runs/exp009_wm_history_noise
mkdir -p $R
set -o pipefail
.venv/bin/python train_wm.py --config $C 2>&1 | tee $R/wm.log
.venv/bin/python eval_rollout.py $R
.venv/bin/python eval_rollout.py $R --history-noise 0 --tag noise0
.venv/bin/tensorboard --logdir $R
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| World model | 49,032,128 | 49,032,128 | exp008 + history noise embedding (394,240) |
| VAE (frozen, from exp008) | 41,405,827 | 0 | |

## Results

Training: EMA val noise MSE 0.0102 at epoch 100 (exp008: 0.0080; validation uses clean history).

### Closed-loop rollouts

| Step | exp008 | exp008 clip | exp009 (infer 0.1) | exp009 clip (infer 0.1) | **exp009 clip (infer 0)** | exp010 | exp010 clip | copy-last |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.00090 | 0.00090 | 0.00110 | 0.00109 | 0.00126 | 0.00221 | 0.00180 | 0.00193 |
| 5 | 0.0119 | 0.0085 | 0.0407 | 0.0082 | **0.0066** | 0.0322 | 0.0125 | 0.0061 |
| 10 | 0.0549 | 0.0336 | 0.0963 | 0.0300 | **0.0182** | 0.1446 | 0.0843 | 0.0081 |
| 20 | 0.142 | 0.114 | 0.209 | 0.092 | **0.072** | 0.195 | 0.143 | 0.0087 |
| 50 | 0.209 | 0.171 | 0.242 | 0.160 | **0.143** | 0.198 | 0.157 | 0.0117 |

Pixel MSE vs real frames, 27 rollouts, robot state frozen. "clip" = `eval_rollout.py --clip-x0`
(DDIM clean-sample estimates clamped to ±35.7, the training latents' range).

Latent diagnosis (`runs/*/rollout*` and a scratch script; 9 rollouts from start 0):
predicted latent std stays ~0.83 (real: 0.93) for the first steps, then explodes:

| | step 1 | 5 | 10 | 20 | 30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| exp008, plain DDIM | 0.83 | 0.85 | 28.3 | 110 | 160 |
| exp008, x0 clamped | 0.82 | 0.83 | 1.87 | 15.1 | 24.7 |
| exp009, plain DDIM | 0.83 | 6.99 | 17.2 | 98.8 | 120 |
| exp009, x0 clamped | 0.82 | 0.81 | 0.85 | 1.20 | 5.79 |

The saturated "blob" frames are this sampler blow-up. Epsilon prediction amplifies
noise-prediction errors by 1/sqrt(ᾱ) (~156 at t=999). Clean history lets later DDIM
steps recover, but the model's own predictions as history do not.

- Without clamping, history noise looks *worse* than exp008: its latents blow up earlier.
- With clamping, it is the best variant: about half of exp008's error at steps 10-20
  (0.018 vs 0.034 at step 10, 0.072 vs 0.114 at step 20). Its latents stay in range up
  to ~step 20.
- Inference noise 0.1 is worse than 0 (step 10: 0.030 vs 0.018).
- Still far worse than copy-last after ~5 steps. Visually (`wm/rollout_clip_noise0/`):
  the scene stays coherent, but the moving arm fades out within ~5 steps while static
  objects stay; it reappears as fragments near step 50.

## Conclusion and next steps

History noise makes the model more robust to its own predictions, but this only shows
once the sampler is stopped from blowing up. Two problems remain: (1) epsilon-prediction
DDIM is unstable on imperfect history, and clamping is a stopgap; (2) the moving arm
fades. Next: v-prediction (removes the 1/sqrt(ᾱ) amplification) with history noise kept,
then check whether the arm still fades.
