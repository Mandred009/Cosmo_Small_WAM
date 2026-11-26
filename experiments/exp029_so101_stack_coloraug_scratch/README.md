# exp029: VAE + WAM from scratch on the color-augmented stacking dataset

**Status:** running
**Date:** 2026-11-25
**Builds on:** exp028 (same 31 teleoperated demonstrations, same validation episodes)

## Goal

exp028 overfits its 25 training demonstrations: val loss is lowest at epoch 80 and rises after, and the policy is only
~2× better than repeating the last action. Does recoloring the cubes (5 extra copies of every demonstration, same
actions) reduce overfitting and give a better policy and world model? Same recipe and step budget as exp028; the
only difference is the data.

## Data

`Mandred009/so101_stack_cosmo_wam_coloraug`: 186 episodes = the 31 teleoperated demonstrations of exp028 +
5 recolored copies of each (per-frame HSV masks; actions, states and timing identical). Converted to 256×256 at
15 Hz, then arranged as `data/so101_stack_coloraug/<variant>/episode_<source episode>.npz` from
`source_episode_groups.json`. Every folder is split with the same seed, so all trainers hold out the same 6 source
episodes in every variant (36 validation episodes, 150 training), exactly exp028's validation episodes, with no
copy of a validation demonstration in training.

## Changes from exp028

- Data: `data/so101_stack_coloraug` (one folder per color variant).
- VAE: new `split_like_wam: true` (train_vae.py uses the WAM's per-folder split); `frame_stride` 2, 14 epochs
  (~1M frame updates, as exp028).
- WAM: 84 epochs of ~2.3k steps (~190k steps, as exp028), sampled metrics every 2 epochs, snapshots every 10.
- Runs in parallel with exp028's last epochs on one RTX 3090.

## Commands

```bash
.venv/bin/python convert_lerobot.py data/raw/hrl/so101_stack_cosmo_wam_coloraug --camera observation.images.wrist --out data/tmp_coloraug
# move data/tmp_coloraug/*/episode_<merged>.npz -> data/so101_stack_coloraug/<variant>/episode_<source>.npz (source_episode_groups.json)
HF_HUB_OFFLINE=1 .venv/bin/python embed_instructions.py data/so101_stack_coloraug
C=experiments/exp029_so101_stack_coloraug_scratch/config.yaml
.venv/bin/python train_vae.py --config $C 2>&1 | tee runs/exp029_so101_stack_coloraug_scratch/vae.log &&
.venv/bin/python train_wam.py --config $C 2>&1 | tee runs/exp029_so101_stack_coloraug_scratch/wam.log
.venv/bin/python eval_wam.py runs/exp029_so101_stack_coloraug_scratch --horizon 30 --starts 0 100 300
```

## Results

Pending.

## Conclusion and next steps

Pending.
