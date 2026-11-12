# exp008: VAE on all 40 LIBERO tasks, world model on task 10

**Status:** done (beats copy-last for one step; closed-loop rollouts diverge)
**Date:** 2026-11-11
**Builds on:** exp007

## Goal

exp007's 41.4M VAE overfit its 3,747 task-10 frames (train MSE 0.00031, val 0.0043; worse
than the 396k exp004 VAE at 0.0024). The VAE needs only frames, not actions, so train
the same architecture on all 40 tasks. The world model stays on task 10. Check:

- VAE val MSE on the same 9 held-out task-10 episodes as exp004/exp007, and train vs val gap.
- World model, 256 val windows, pixel MSE **against real frames** (exp006 0.00365,
  exp007 0.00477), next to the VAE's own reconstruction error (exp006 0.00241, exp007
  0.00432) and real copy-last (0.00209).

## Data

- **VAE train:** every episode of all 40 tasks except the 9 held-out task-10 episodes:
  1,684 episodes, every 4th frame (`frame_stride: 4`), about 68k frames.
- **VAE val:** the world model's 9 held-out task-10 episodes (816 frames, all frames),
  the same 9 episodes as exp004/exp007's VAE validation. The VAE never trains on them.
- **World model:** unchanged, task 10 only, 40 train / 9 val episodes, 3,587 / 780 windows.

Converted with `seq 0 39 | xargs -P 10 -I{} .venv/bin/python convert_libero.py --task {}`.

## Changes from exp007

- `vae.train.data_dir`: task 10 -> `data/libero_demos` (all tasks)
- `vae.train.val_dir`: task-10 directory (new option: validate on its held-out split,
  train on everything else)
- `vae.train.frame_stride`: 1 -> 4 (new option)
- `vae.train.epochs`: 100 -> 12. Each epoch is ~68k frames instead of 3,747; total
  ~820k frame updates vs exp007's 375k, about 3.3 hours.
- `dit.train.vae_checkpoint`: this experiment's VAE; outputs in `runs/exp008_vae_all_tasks_wm_bowl/`

Unchanged: VAE architecture (width 128, 2 res blocks, 41.4M), beta 1e-6, batch 16, lr
1e-4 with ReduceLROnPlateau; world model as exp007 (48.6M, sinusoidal time, EMA 0.999,
100 epochs).

## Commands

```bash
C=experiments/exp008_vae_all_tasks_wm_bowl/config.yaml
R=runs/exp008_vae_all_tasks_wm_bowl
mkdir -p $R
set -o pipefail
.venv/bin/python train_vae.py --config $C 2>&1 | tee $R/vae.log &&
.venv/bin/python train_wm.py  --config $C 2>&1 | tee $R/wm.log
.venv/bin/tensorboard --logdir $R
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| VAE | 41,405,827 | 41,405,827 | as exp007 |
| World model | 48,637,888 | 48,637,888 | as exp005-007 |

## Results

### VAE (12 epochs on all tasks, ~17 min/epoch)

| Epoch | 1 | 4 | 8 | 10 | 12 (best) |
| --- | ---: | ---: | ---: | ---: | ---: |
| train MSE | 0.00426 | 0.00115 | 0.00077 | 0.00070 | 0.00065 |
| val MSE (9 held-out task-10 episodes) | 0.00865 | 0.00261 | 0.00092 | 0.00074 | **0.00056** |

- Val MSE 0.00056 vs exp004 0.00240 and exp007 0.0043, on the same 9 episodes. No
  overfitting: val ended *below* train (train frames come from all 40 tasks, many more
  cluttered than task 10). Val was still falling at epoch 12, and the learning rate
  was never reduced.
- Reconstructions are sharp: arm, gripper, bowl, plate rim and cabinet handles are all
  clear on held-out frames.
- 1 of 64 latent channels active by the σ² < 0.5 test; KL 415.

### World model (100 epochs, EMA)

EMA val noise MSE 0.00804 (raw 0.01028), still falling (exp007: 0.0140).

256 val windows, `best.pt` (epoch 100):

| Run | **pred vs real** | VAE recon vs real | decoded last frame vs real | real copy-last | latent pred / copy-last |
| --- | ---: | ---: | ---: | ---: | ---: |
| exp006 | 0.00365 | 0.00241 | 0.00314 | 0.00209 | 0.254 / 0.095 |
| exp007 | 0.00477 | 0.00432 | 0.00574 | 0.00209 | 0.104 / 0.122 |
| **exp008** | **0.00124** | 0.00057 | 0.00232 | 0.00209 | 0.111 / 0.121 |

The prediction beats copying the real last frame by 41% (0.00124 vs 0.00209). Against
decoded targets: 0.00072 vs 0.00184.

Visually (`predictions_val.png`): sharp predictions; arm pose and gripper position follow
the targets, with slight blur on the moving gripper.

## Closed-loop rollout evaluation

```bash
.venv/bin/python eval_rollout.py runs/exp008_vae_all_tasks_wm_bowl   # 50 steps, starts 0/10/20
```

Each rollout starts from 4 real frames. Every predicted frame then replaces the oldest
history frame, and the demo's recorded actions drive every step. That gives 27 rollouts
(9 val episodes × starts 0, 10, 20) of 50 steps, scored as pixel MSE against the real
frame. Robot state: "true" feeds the real current state at each step (leaks future
information); "frozen" keeps the last state before the rollout. Outputs:
`runs/exp008_vae_all_tasks_wm_bowl/wm/rollout/` (metrics JSON, `rollout_mse.png`,
example grids, GIF).

| Step | WM, true state | WM, state frozen | copy last real frame | VAE floor |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.00090 | 0.00090 | 0.00193 | 0.00039 |
| 5 | 0.0119 | 0.0120 | 0.0061 | 0.00042 |
| 10 | 0.0549 | 0.0570 | 0.0081 | 0.00046 |
| 20 | 0.142 | 0.157 | 0.0087 | 0.00050 |
| 50 | 0.209 | 0.227 | 0.0117 | 0.00068 |

- The rollout beats copy-last only for the first ~3 steps, and is 2× worse by step 5
  and 16× worse by step 20.
- Visually (`rollout_example_0.png`): the arm ghosts and fades by step 5 instead of
  moving; by step 10 it smears; by step 20 the frame collapses into saturated noise.
- The real robot state barely helps (0.142 vs 0.157 at step 20), so the drift comes
  from the image history, not from the missing state.
- Diagnosis: exposure bias. The model trained only on clean, VAE-encoded history, and
  its own small errors put the history out of distribution, so the errors compound.

## Conclusion and next steps

Training the VAE on all tasks fixed the bottleneck found in exp007. The world model now
predicts the next frame better than copying the last real frame. Remaining error is
about half prediction and half VAE (0.00124 total vs 0.00057 reconstruction).

The closed-loop rollout shows the one-step model is not yet a usable world model:
predictions drift within ~5 steps. Next candidates:

- History noise augmentation (as in GameNGen / Diffusion Forcing): during training, add
  Gaussian noise of a random level to the history latents and give the model that
  level as conditioning; at rollout, add a small fixed noise to the history. This
  teaches the model to correct imperfect history, and is the standard fix for this drift.
- Training on the model's own rollouts (scheduled sampling): more direct, much more expensive.
- v-prediction, to reduce the first-step error that starts the drift.
- Train both longer: VAE val and WM EMA val loss were both still falling.
- Move the evaluation (`pixel MSE vs real frames`, many windows) into `train_wm.py` /
  the repo instead of a scratch script.
