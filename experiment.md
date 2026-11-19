# Experiments

How we run, record and compare experiments. `config.yaml` is the base template and is
never edited for an experiment; each experiment gets its own copy.

## Layout

```text
experiments/expNNN_<short_name>/
    config.yaml   # copy of config.yaml with this experiment's changes (committed)
    README.md     # goal, changes, commands, parameter counts, results, conclusion (committed)
runs/expNNN_<short_name>/
    vae/, wm/, ...  # checkpoints, TensorBoard logs, preview images, run_info.json (gitignored)
    vae.log, wm.log # console output
```

## Starting a new experiment

1. Pick the next number and a short name, e.g. `exp002_wm_history8`.
2. Copy the base config (or a previous experiment's config when building on it):
   ```bash
   mkdir -p experiments/exp002_wm_history8
   cp config.yaml experiments/exp002_wm_history8/config.yaml
   ```
3. Edit only the copy. Mark every changed line with `# EXP: <reason or old value>` and
   point every `output_dir` (and `vae_checkpoint`, if the VAE is trained in this
   experiment) at `runs/expNNN_<short_name>/...`, so no run overwrites another.
4. Write `README.md` from the template below before training: the goal and the
   changes should be fixed before the results are known.
5. Train with `--config experiments/expNNN_<short_name>/config.yaml`, saving console
   output into the run folder (see exp001 for the commands). Use `set -o pipefail`
   when piping through `tee`, so a failed stage stops the stages after it.
   Look at the first epochs' preview images before leaving a long run unattended.
6. Fill in parameter counts, results and the conclusion. Add a row to the index below.
7. Commit the experiment folder together with any code changes it needed.

Use `--max-batches` with an output directory outside `runs/expNNN_*` for smoke tests;
only full runs belong in an experiment's run folder.

## What every run records automatically

- `run_info.json` in each output directory: start time, exact command, config path, git
  commit, whether the working tree had uncommitted changes, and parameter counts per
  top-level module (total and trainable). The same information and the full config are
  in TensorBoard under the **Text** tab.
- Checkpoints (`best.pt`, `last.pt`) contain the config and the parameter counts.
- TensorBoard scalars and images:
  - VAE: loss, MSE and KL for train/val; learning rate; reconstructions of four fixed
    train frames and four validation frames (original left, reconstruction right).
  - World model: noise-prediction MSE for train/val; every `preview_every` epochs, DDIM
    samples for fixed train and validation windows (rows: four decoded history frames,
    decoded target, prediction). `preview_pixel_mse` compares prediction to target;
    `preview_pixel_mse_copy_last` is the no-motion baseline (repeat the last history
    frame). A useful world model must get below that baseline.
  - With `ema_decay > 0`, validation, previews and `model_state_dict` use the EMA
    weights; `noise_mse/val_raw` is the raw weights' validation loss.

Closed-loop rollouts are evaluated separately, after training:

```bash
.venv/bin/python eval_rollout.py runs/expNNN_<short_name>   # writes wm/rollout/
```

It rolls the world model forward 50 steps from real history on the validation episodes,
using the recorded actions, and reports pixel MSE against real frames per step, next to
copy-last and the VAE floor. Report its step 1/5/10/20/50 table in the experiment README.

View one experiment, or compare several, with:

```bash
.venv/bin/tensorboard --logdir runs/exp001_libero_bowl_vae_wm
.venv/bin/tensorboard --logdir runs   # all experiments side by side
```

If `git_dirty` is true in `run_info.json`, the run used uncommitted code; note what in
the experiment README, or commit first.

## Experiment README template

```markdown
# expNNN: <title>

**Status:** planned | running | done | abandoned
**Date:** YYYY-MM-DD
**Builds on:** expMMM (or the base config)

## Goal
What question does this answer? What result do you expect?

## Changes from <base config | expMMM>
- `section.key`: old -> new (why)

## Commands
(exact commands, in order)

## Model parameters
| Model | Total | Trainable | Notes |

## Results
Final and best metrics, with the epoch. Note what the preview images show.

## Conclusion and next steps
```

## Index

| ID | Name | Status | Goal | Key result |
| --- | --- | --- | --- | --- |
| exp001 | [libero_bowl_vae_wm](experiments/exp001_libero_bowl_vae_wm/README.md) | abandoned | VAE then world model on one LIBERO task | VAE collapsed to the prior at beta 0.001 (effective β≈197) |
| exp002 | [libero_bowl_vae_beta1e-6](experiments/exp002_libero_bowl_vae_beta1e-6/README.md) | done | exp001 with VAE beta 1e-6 | VAE OK (val MSE 0.0044); WM samples are noise: sampled latents are ~pure noise (3/64 channels active) |
| exp003 | [libero_bowl_wm_mean_latents](experiments/exp003_libero_bowl_wm_mean_latents/README.md) | done | WM on posterior-mean latents, exp002 VAE | Val noise MSE 0.063; beats copy-last up to t≈200, but epsilon prediction diverges at high t, so samples are noise |
| exp004 | [libero_bowl_vae50_wm50](experiments/exp004_libero_bowl_vae50_wm50/README.md) | done | VAE 50 epochs, then WM 50 epochs | VAE val MSE 0.0024 (arm visible); WM val noise MSE 0.087, samples still diverge at high t |
| exp005 | [libero_bowl_wm50m_sintime](experiments/exp005_libero_bowl_wm50m_sintime/README.md) | done | 48.6M WM + sinusoidal timestep embedding, exp004 VAE | Sampling no longer diverges; scenes recognisable. 256-window pixel MSE 0.0020 vs copy-last 0.0007 (best.pt) |
| exp006 | [libero_bowl_wm50m_ema](experiments/exp006_libero_bowl_wm50m_ema/README.md) | done | exp005 + EMA weights (decay 0.999) | Stable, clean samples; val noise MSE 0.0172; 256-window pixel MSE 0.00127 vs copy-last 0.00070 |
| exp007 | [libero_bowl_vae41m_wm100](experiments/exp007_libero_bowl_vae41m_wm100/README.md) | done | 41.4M VAE × 100 epochs, then exp006 WM × 100 epochs | VAE overfits (val MSE 0.0043 vs exp004 0.0024). WM beats copy-last in latents (0.104 vs 0.122); vs real frames 0.00477, worse than exp006's 0.00365 |
| exp008 | [vae_all_tasks_wm_bowl](experiments/exp008_vae_all_tasks_wm_bowl/README.md) | done | exp007 with the VAE trained on all 40 tasks; WM still task 10 | VAE val MSE 0.00056 (sharp); WM beats real copy-last one step ahead (0.00124 vs 0.00209), but closed-loop rollouts diverge after ~3 steps (0.142 vs 0.009 at step 20) |
| exp009 | [wm_history_noise](experiments/exp009_wm_history_noise/README.md) | done | exp008 WM + history noise augmentation (max 0.7, infer 0.1) | Needs x0 clamping to show; then best rollouts so far (step 10: 0.018 vs exp008 0.034), still far behind copy-last (0.008); arm fades |
| exp010 | [wm_history_dropout](experiments/exp010_wm_history_dropout/README.md) | done | exp008 WM + history frame dropout (p 0.2) | Worse than exp008 one-step and in rollouts; drop it |
| exp011 | [wm_vpred_history_noise](experiments/exp011_wm_vpred_history_noise/README.md) | done | exp009 + v-prediction (history noise at inference 0) | **Rollouts beat copy-last at every step to 50** (step 10: 0.0020 vs 0.0081); one-step 0.00076 vs real; no blow-up |
| exp012 | [wam_joint_diffusion](experiments/exp012_wam_joint_diffusion/README.md) | done | World-action model: joint diffusion of next frame, next state and 8-action chunk | **LIBERO sim success 94% (policy) / 98% (joint) over 50 episodes**; rollouts (own state fed back) beat copy-last, ~1.4× worse than exp011; state head 6× better than keeping state; policy chunk MSE 0.036 vs repeat-last 0.106 |
| exp013 | [wam_all_tasks_language](experiments/exp013_wam_all_tasks_language/README.md) | done | WAM on 36 LIBERO tasks with language conditioning; 4 held-out tasks + held-out episodes | **LIBERO benchmark 68.3% on 36 training tasks** (object 94 / goal 72 / spatial 58 / long 49); task 10 98%; **held-out tasks 0%** (does a related training task on the wrong object) |
| exp014 | [wam_play_data](experiments/exp014_wam_play_data/README.md) | done | exp013 + goal-directed play in 36 training scenes (world-model mode only) | No dream improvement (replay success 65/50/40/0% vs 65/75/65/10%); arm still fades by ~step 20; points to compounding error, not coverage |
| exp015 | [wam_history8](experiments/exp015_wam_history8/README.md) | done | exp013 with a 8-frame history | Confounded by out-of-distribution start (7 zero past actions): dreams 0-5% valid, task 10 closed loop 70% |
| exp016 | [wam_history16](experiments/exp016_wam_history16/README.md) | done | exp013 with a 16-frame history | Confounded by out-of-distribution start (15 zero past actions): dreams 0-25% valid, task 10 closed loop 15% |
| exp017 | [wam_pad_history4](experiments/exp017_wam_pad_history4/README.md) | done | Start-padded windows, history 4 | Control: closed loop 95%; dreams and drift as exp013 |
| exp018 | [wam_pad_history8](experiments/exp018_wam_pad_history8/README.md) | done | Start-padded windows, history 8 | **Best: task 10 closed loop 100%; dream validity 100/75/85/5%**; frame drift unchanged |
| exp019 | [wam_pad_history16](experiments/exp019_wam_pad_history16/README.md) | done | Start-padded windows, history 16 | Padding fixes closed loop (100%, was 15%); dreams worse than K=8 |
| exp020 | [wam_stack_history8](experiments/exp020_wam_stack_history8/README.md) | done | exp018 with stacked history channels instead of the 1x1-conv encoder | No gain: closed loop 90%, dream validity 70/60/40/5%, drift slightly faster; the bottleneck was not the limit |
| exp021 | [wam_history_dropout](experiments/exp021_wam_history_dropout/README.md) | done | exp018 + history dropout 0.2 (from scratch) | **Best frame drift so far**: dream error at step 30 down 40-50% vs exp018 (beats self-forcing); state rollouts fine; closed loop 95% |
| exp022 | [wam_self_forcing](experiments/exp022_wam_self_forcing/README.md) | done | exp018 fine-tuned 20 epochs with one-step self-forcing (p 0.5) | **Slows frame drift**: dream error 20-40% lower at step 10, re-anchor drift ~18% slower; drawer dreams 25% valid; long-horizon state error worse |
| exp023 | [wam_finetune_control](experiments/exp023_wam_finetune_control/README.md) | done | exp018 fine-tuned 20 epochs, no change (control for exp022) | Within noise of exp018: extra training alone changes nothing |
| exp024 | [wam_frame_chunk8](experiments/exp024_wam_frame_chunk8/README.md) | done | exp018 generating 8 frames + 8 states jointly per step (stacked channels) | **Best dreams so far**: mean frame error 30-38% below exp018, state error 5-10x lower, drawer dreams 45% valid; closed loop 95% |
| exp025 | [wam_chunk8_dropout](experiments/exp025_wam_chunk8_dropout/README.md) | done | exp024 (8-frame chunks) + history dropout 0.2 | **Best world model**: dream frame error 40-54% below exp018, drift halved, state error 5-10x lower, closed loop 100%, drawer dreams 55% valid |
