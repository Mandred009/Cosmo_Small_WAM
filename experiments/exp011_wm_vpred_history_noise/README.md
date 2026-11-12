# exp011: v-prediction with history noise

**Status:** done (rollouts beat copy-last at every step to 50)
**Date:** 2026-11-12
**Builds on:** exp009 (reuses exp008's VAE)

## Goal

In exp008-010, epsilon-prediction DDIM blows up during closed-loop rollouts. The latent
std jumps from ~0.8 to over 100 because the clean-sample estimate divides noise errors
by sqrt(ᾱ) (~156× at t=999). x0 clamping hid this; with it, exp009's history noise
halved exp008's rollout error, but the arm still fades within ~5 steps. v-prediction
removes the amplification itself (GameNGen uses it; Cosmos-1 and DIAMOND use EDM,
which also avoids it). Check:

- Closed-loop rollout error at steps 5/10/20/50 *without* clamping, vs exp009 clamped
  (0.0066 / 0.0182 / 0.072 / 0.143) and copy-last (0.0061 / 0.0081 / 0.0087 / 0.0117).
- Whether clamping still changes anything (it should not, if the blow-up is gone).
- Whether the moving arm still fades.
- One-step quality: 256-window pixel MSE vs real frames (exp008: 0.00124).

## Data

Same as exp008-010: world model on task 10 only (40 train / 9 val episodes); frozen
exp008 VAE (trained on all 40 tasks).

## Changes from exp009

- `dit.diffusion.prediction_type`: `epsilon` -> `v`. Target v = sqrt(ᾱ)·ε − sqrt(1−ᾱ)·z0; the
  sampler recovers z0 = sqrt(ᾱ)·z_t − sqrt(1−ᾱ)·v and ε = sqrt(1−ᾱ)·z_t + sqrt(ᾱ)·v (new option in
  `train_wm.py`, `diffusion.py`; checked with an oracle: DDIM returns the target to 8e-15).
- `wam.train.history_noise_infer`: 0.1 -> 0 (better in exp009).
- The training loss is logged as `v_mse/*` instead of `noise_mse/*`; the two are not comparable.
- Outputs in `runs/exp011_wm_vpred_history_noise/wm`

Unchanged from exp009: history noise U(0, 0.7) in training with noise-level conditioning,
48.6M DiT (+ noise embedding), sinusoidal timestep embedding, EMA 0.999, 100 epochs, linear schedule.

## Commands

```bash
C=experiments/exp011_wm_vpred_history_noise/config.yaml
R=runs/exp011_wm_vpred_history_noise
mkdir -p $R
set -o pipefail
.venv/bin/python train_wm.py --config $C 2>&1 | tee $R/wm.log
.venv/bin/python eval_rollout.py $R --proprio frozen 2>&1 | tee $R/rollout.log
.venv/bin/python eval_rollout.py $R --proprio frozen --clip-x0 --tag clip 2>&1 | tee $R/rollout_clip.log
```

## Model parameters

| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| World model | 49,032,128 | 49,032,128 | as exp009 |
| VAE (frozen, from exp008) | 41,405,827 | 0 | |

## Results

**Training** (v MSE, not comparable with earlier noise MSE): EMA val 0.0258 at epoch 100
(best 0.0257 at epoch 97); train 0.0169. The train/val gap opened after ~epoch 50
(val 0.0285 at 50, 0.0262 at 75), so it is starting to overfit the 40 training demos.

**One step**, 256 val windows, `best.pt`: pixel MSE vs real frames **0.00076** (exp008:
0.00124; VAE reconstruction floor 0.00057; real copy-last 0.00209). Latent MSE 0.030 vs
copy-last 0.121.

**Closed-loop rollouts**, 27 rollouts, robot state frozen (actions only), pixel MSE vs real frames:

| Step | **exp011** | exp009 (clamped) | exp008 (clamped) | copy-last | VAE floor |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **0.00052** | 0.00126 | 0.00090 | 0.00193 | 0.00039 |
| 5 | **0.00115** | 0.0066 | 0.0085 | 0.0061 | 0.00042 |
| 10 | **0.00204** | 0.0182 | 0.0336 | 0.0081 | 0.00046 |
| 20 | **0.00342** | 0.072 | 0.114 | 0.0087 | 0.00050 |
| 30 | **0.00415** | 0.105 | 0.139 | 0.0083 | 0.00052 |
| 50 | **0.00670** | 0.143 | 0.171 | 0.0117 | 0.00068 |

- Better than copy-last at every step: 3.7× at step 1, 4× at step 10, 1.7× at step 50.
  Error grows smoothly and roughly linearly, with no blow-up.
- `--clip-x0` gives identical numbers: the sampler no longer leaves the data range.
- Visually (`wm/rollout/rollout_example_1.png`, `rollout_example_0.gif`): with only the
  recorded actions, the predicted arm descends to the bowl, grasps it and carries it
  toward the plate in step with the real frames. By step 50 the gripper is slightly
  offset and softer.

Note: the 256-window one-step evaluation script initially ignored `prediction_type`;
the 0.00076 above is after fixing that. `eval_rollout.py` was correct from the start.

## Conclusion and next steps

v-prediction was the missing piece. With epsilon prediction, DDIM's 1/sqrt(ᾱ) amplification
blew up on the model's own predictions, which made history noise look useless (exp009)
and the arm look like it faded. With v-prediction plus history noise, the world model
rolls out 50 steps from actions alone and beats copy-last throughout.

Next candidates:

- Overfitting: val loss flattened while train kept falling. More world-model data
  (other tasks, with task labels) or regularization.
- Longer horizons (full episodes, ~80-100 steps) and fewer DDIM steps (speed).
- Ablation: v-prediction without history noise, to see how much each contributes.
- Move the 256-window one-step evaluation into the repo.
