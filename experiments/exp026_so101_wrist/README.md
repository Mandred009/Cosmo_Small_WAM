# exp026: SO-100/101 wrist-camera pretraining (VAE + WAM)

**Status:** running
**Date:** 2026-11-21
**Builds on:** the current recipe (`config.yaml`, = exp025) on new data

## Goal

Pretrain the world-action model on public SO-100/SO-101 data with a **wrist camera only**,
as a base to fine-tune on a few demos of the user's own SO-101. Questions:

- Does the wrist-camera VAE reconstruct real wrist views well?
- Does the WAM learn the shared arm/camera dynamics: rollouts vs copy-last, policy vs
  repeat-last, on held-out episodes of training datasets **and on 10 held-out datasets**?
- Later: is the data enough (learning curve on 10% / 30% / 100% of the datasets)?

## Data

`HuggingFaceVLA/community_dataset_v3` (Apache-2.0): single-arm SO-100/101 datasets whose
original repository names a wrist camera (`download_wrist_data.py`). That is 236 datasets
and 12,754 episodes, 48 GB of raw downloads. Converted with `convert_lerobot.py` to
256×256 center-cropped wrist frames at 15 Hz (stride 2 from 30 Hz), with 6-D joint state
and absolute joint-target actions: 12,656 episodes and 3,114,845 frames (57.7 h), 268 GB.
One dataset (`near0248/woogoo_20250615_011444`) has a corrupt video and is only partly
converted. 167 distinct instructions are embedded with `embed_instructions.py`.

Held-out test datasets (10 contributors, 747 episodes; unseen by both VAE and WAM):

- `Ninkofu__sushi_put`
- `Yanis7777__so100_duck`
- `shawntan72__pick_and_place_pill_bottle_2`
- `kaiserbuffle__hanoi`
- `bap13__so101_test`
- `EverNorif__so101-table-cleanup`
- `apayan__so100_ball8`
- `LeRobot-worldwide-hackathon__292-AlorsCent-cube_and_arc_put_into_respective_shaped_holes`
- `psg777__combinedtape`
- `lerobot__svla_so100_stacking`

Validation: 20% of the episodes of every other dataset.

## Changes from the template

- VAE: `latent_dim` 64 -> 32 (float16 latents of 3.1M frames: 51 GB, fit in RAM); wrist
  camera; validation on held-out episodes of all datasets; `frame_stride` 16 (~144k frames
  per epoch); 8 epochs; test datasets excluded (new `vae.train.test_tasks`).
- WAM: `in_channels_z` 32, `no_actions` 6, `obs_len` 6; `proprio_source: state`;
  `relative_actions: true` (joint deltas, robust to calibration differences between arms);
  `pad_action` zeros (hold still); `latent_cache: data/latent_cache` (encode once, ~51 GB
  on disk); 24 h budget; snapshots every 2 epochs.
- Code (new for this data): parallel episode loading; float16 latents cached on disk per
  VAE; preallocated VAE frame array, with validation frames strided too.

Unchanged recipe: K=8 history, F=8 frame chunks, A=8 action chunks, history dropout 0.2,
history noise, start padding, language conditioning, EMA 0.9999, 48.6M-class DiT.

## Commands

```bash
C=experiments/exp026_so101_wrist/config.yaml
mkdir -p runs/exp026_so101_wrist
.venv/bin/python train_vae.py --config $C 2>&1 | tee runs/exp026_so101_wrist/vae.log &&
.venv/bin/python train_wam.py --config $C 2>&1 | tee runs/exp026_so101_wrist/wam.log
.venv/bin/python eval_wam.py runs/exp026_so101_wrist
```

## Model parameters

| Model | Total | Trainable |
| --- | ---: | ---: |
| VAE (wrist, latent 32) | 41,356,611 | 41,356,611 |
| WAM | 50,893,484 | 50,893,484 |

## Results

Pending.

## Conclusion and next steps

Pending.
