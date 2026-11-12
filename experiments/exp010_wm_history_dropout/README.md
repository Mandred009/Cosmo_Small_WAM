# exp010: history frame dropout

**Status:** done (no improvement; worse than exp008)
**Date:** 2026-11-12
**Builds on:** exp008 (reuses its VAE)

## Goal

Same problem as exp009 (exp008's rollouts diverge after ~3 steps), with a different
remedy. Randomly dropping history frames in training stops the model from relying on
copying the most recent frame, so it must use older frames and the actions. Compare with
exp008 and exp009:

- Closed-loop rollout error at steps 5/10/20/50 vs exp008 and copy-last.
- One-step quality (val noise MSE, 256-window pixel MSE vs real frames).

## Changes from exp008

- `wam.train.history_dropout`: 0 -> 0.2. In training, each of the 4 history frames is
  replaced with zeros (the mean of the normalized latents) independently with
  probability 0.2. Inference and validation use full, clean history.
- VAE not retrained: `dit.train.vae_checkpoint` = `runs/exp008_vae_all_tasks_wm_bowl/vae/best.pt`
- Outputs in `runs/exp010_wm_history_dropout/wm`

Unchanged: 48.6M-parameter DiT, sinusoidal timestep embedding, EMA 0.999, 100 epochs,
batch 16, lr 1e-4, epsilon prediction, mean latents.

## Data

Same as exp008: world model on task 10 only (40 train / 9 val episodes, 3,587 / 780
windows); frozen VAE from exp008 (trained on all 40 tasks).

## Commands

```bash
C=experiments/exp010_wm_history_dropout/config.yaml
R=runs/exp010_wm_history_dropout
mkdir -p $R
set -o pipefail
.venv/bin/python train_wm.py --config $C 2>&1 | tee $R/wm.log
.venv/bin/python eval_rollout.py $R
.venv/bin/tensorboard --logdir $R
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| World model | 48,637,888 | 48,637,888 | as exp008 |
| VAE (frozen, from exp008) | 41,405,827 | 0 | |

## Results

Training: EMA val noise MSE 0.0093 at epoch 100 (exp008: 0.0080).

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

- Dropout is worse than exp008 one step ahead (0.00180-0.00221 vs 0.00090) and in
  rollouts, with or without clamping (step 10: 0.084 vs 0.034 clamped).
- With frames dropped in training, the model relies less on the most recent frame. Here
  the most recent frame is the most useful input, so the model got worse at the one
  thing it did well, without becoming more robust.

## Conclusion and next steps

Drop history dropout. Continue from exp009 (history noise) with v-prediction.
