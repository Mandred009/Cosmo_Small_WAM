# exp027: VAE + WAM from scratch on one real wrist-camera scene (HRL-Group stacking data)

**Status:** done. **Correction (2026-11-27): validation leaked; see below.**
**Date:** 2026-11-23
**Builds on:** exp026 recipe (SO-101 settings), trained from scratch

## Goal

exp026 (236 community scenes) learned the arm dynamics and a policy, but its frame
predictions were blurry and the frame loss plateaued, with train and val equal
(underfitting). On LIBERO the same model predicted sharp frames. Is the problem the
diversity of 236 real scenes, or the moving wrist camera itself? Train VAE and WAM from
scratch on **one** real wrist-camera setup with LIBERO-like data volume:

- Sharp one-step frames and slower drift than exp026 -> scene diversity was the limit, and
  fine-tuning on the user's single setup should work.
- Still blurry -> the moving wrist camera is the problem (needs a temporal-attention model
  or more capacity).

## Data

`HRL-Group/stack_combined_cubes_c4c517c` (the lab's own SO-101 recordings, private): wrist
camera only (480×640, 30 fps), 6-D joint state and actions. 500 episodes, median 2,322
frames (77 s), two tasks in one scene: "Pick up the cube and place it in the tray" and
"Pick up one cube and stack it on top of the other cube". Converted with
`convert_lerobot.py` (new LeRobot v3.0 support) to 256×256 at 15 Hz: 500 episodes, ~506k
frames, 36 GB. Validation: 20% of episodes (seed 42).

## Changes from exp026

- Data: `data/hrl_stack` for VAE and WAM; no held-out task folders (single scene).
- VAE trained from scratch: `frame_stride` 4 (~100k frames per epoch), 10 epochs.
- WAM from scratch: 50 epochs (~6.3k steps each, ~315k steps; exp025: 280k), no time budget.
- Same architecture and SO-101 settings: latent 32, relative joint actions, `state` input,
  K=8, F=8, A=8, history dropout 0.2, history noise, start padding, EMA 0.9999.

## Commands

```bash
.venv/bin/python convert_lerobot.py data/raw/hrl/stack_combined_cubes_c4c517c --camera observation.images.wrist --out data/hrl_stack
HF_HUB_OFFLINE=1 .venv/bin/python embed_instructions.py data/hrl_stack
C=experiments/exp027_hrl_stack_scratch/config.yaml
.venv/bin/python train_vae.py --config $C 2>&1 | tee runs/exp027_hrl_stack_scratch/vae.log &&
.venv/bin/python train_wam.py --config $C 2>&1 | tee runs/exp027_hrl_stack_scratch/wam.log
.venv/bin/python eval_wam.py runs/exp027_hrl_stack_scratch
```

## Correction (found in exp031/exp032)

The dataset is 100 teleoperated demonstrations × 5 cube-color variants (\`source_episode_groups.json\`:
stack, stack_colors_a/b/c, stack_all_green; identical actions per source demonstration). The random
episode split put a copy of every validation demonstration's trajectory in training (100 of 100). The
policy and rollout numbers below therefore measure reproducing seen trajectories in another color,
not generalization to new demonstrations; the "27× better than repeat-last" policy claim is not valid.
On genuinely held-out demonstrations of a similar task (exp028-032) the policy is ~2× better than
repeat-last. A clean rerun would split by source demonstration (as exp029 does).

## Results

**VAE** (10 epochs, ~25 min/epoch): val MSE **0.00035** (exp026 community VAE: 0.00099).
Epoch 1 had a color shift (yellow cube decoded green) and a purple smudge; both gone by the end.

**WAM** (50 epochs, ~20 min/epoch, from scratch). `best.pt` = epoch 41.

| epoch | 1 | 10 | 20 | 30 | 41 (best) | 50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val frame v-loss | 0.783 | 0.232 | 0.205 | 0.192 | — | 0.185 |
| val policy action MSE (raw) | 2.74 | 0.62 | 0.25 | 0.14 | **0.105** | 0.131 |

(exp026 on 236 scenes plateaued at frame v-loss 0.40.)

**Offline evaluation** (`eval_wam.py`, best.pt, 186 rollouts from steps 0/100/300 of held-out
episodes, own state fed back; policy on 2,000 val windows):

| step | pixel MSE WAM | copy last real frame | state MSE WAM | keep start state |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0012 | 0.0016 | 0.28 | 1.33 |
| 5 | 0.0018 | 0.0078 | 0.40 | 26.8 |
| 10 | **0.0029** | 0.0125 | 0.84 | 65.5 |
| 20 | 0.0044 | 0.0180 | 1.33 | 142 |
| 30 | **0.0061** | 0.0224 | 2.20 | 223 |

| policy (raw) | first action MSE | chunk MSE | gripper sign |
| --- | ---: | ---: | ---: |
| policy mode | **0.040** | **0.080** | 0.975 |
| joint mode | 0.055 | 0.107 | 0.970 |
| repeat last action | 0.288 | 2.133 | 0.993 |

Visually (`wam/eval/world_rollout_example_*.png`): **sharp, accurate 30-step rollouts**. The
predicted wrist view pans across the tray with the real one, keeps all three cubes and
the tray outline, and follows a held cube while the tray slides out of view. Small
defects: the gripper fingers fade slightly by ~step 20, and occasional color tints.

## Conclusion and next steps

**On one real wrist-camera scene the model learns both a good world model and a strong
policy.** Frames are 4× better than copy-last at 10 steps and stay sharp to 30. The
rolled-out state is ~100× better than holding still. Action chunks are 27× better than
repeating the last action, and the first action is 7× better. So exp026's blurry frames
came from the diversity of 236 real scenes (underfitting), not from the moving wrist
camera.

Next candidates:

- Closed-loop test on the real SO-101 (needs an inference loop: wrist camera + joint state
  in, 8-action chunk out, through LeRobot's robot API).
- Fine-tune exp026 (community pretraining) on the same data and compare with this
  from-scratch run (does pretraining help, especially with fewer demos?).
- Data-efficiency curve: train on 50 / 100 / 200 episodes to see how many demos a new task needs.
