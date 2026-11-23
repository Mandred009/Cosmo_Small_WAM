# exp027: VAE + WAM from scratch on one real wrist-camera scene (HRL-Group stacking data)

**Status:** running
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

## Results

Pending.

## Conclusion and next steps

Pending.
