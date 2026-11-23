# exp026: SO-100/101 wrist-camera pretraining (VAE + WAM)

**Status:** done (arm dynamics and policy learned; frame predictions blurry)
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

**VAE** (8 epochs, ~40 min/epoch): val MSE 0.00099 on held-out real wrist frames (epoch 1:
0.0020), still slowly improving. Reconstructions keep the gripper, objects and layout;
fine textures are blurred.

**WAM** (stopped by the 24 h budget after 21 epochs, ~70 min/epoch, including one-time
encoding of 12,656 episodes into a 48 GB float16 latent cache). `best.pt` = epoch 17 (val
policy action MSE 7.89).

Per-epoch sampled metrics (raw units: joint degrees²; relative actions):

| | epoch 1 | epoch 9 | epoch 20 | baseline |
| --- | ---: | ---: | ---: | --- |
| val next-state MSE (world mode) | 28.3 | 4.22 | **2.92** | keep current: 65.5 |
| **test** next-state MSE (10 unseen datasets) | 30.4 | 5.66 | **4.77** | keep current: 50.0 |
| val policy action-chunk MSE | 12.5 | 8.95 | 8.62 (best 7.89 at 17) | repeat last: 17.5 |
| **test** policy action-chunk MSE | 12.2 | 10.65 | **9.50** | repeat last: 9.96 |
| val frame v-loss | 0.495 | 0.414 | 0.401 | — |

Offline evaluation of `best.pt` (`eval_wam.py`, 128 rollouts on 64 held-out episodes of training
datasets, own state fed back; policy on 2,000 val windows):

| step | pixel MSE WAM | copy last real frame | state MSE WAM | keep start state |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0061 | 0.0086 | 1.72 | 2.69 |
| 10 | 0.0226 | 0.0476 | 5.83 | 319 |
| 30 | 0.0315 | 0.0642 | 16.3 | 1,524 |

| policy (raw) | first action MSE | chunk MSE | gripper sign |
| --- | ---: | ---: | ---: |
| policy mode | 1.78 | **8.73** | 0.937 |
| joint mode | 1.88 | 8.89 | 0.925 |
| repeat last action | 1.91 | 18.36 | 0.970 |

- **Arm dynamics are learned and transfer.** The predicted robot state, rolled out on its
  own, is 50-90× more accurate than holding still over 10-30 steps. On 10 datasets never
  seen in training, the one-step state error is 10× below holding still.
- **Policy:** action chunks are 2× better than repeating the last action on seen datasets;
  on unseen datasets it is slightly better than repeat-last only after ~20 epochs.
- **Frames are poor.** Predictions are blurry from the first step (colored blobs of the
  scene), and grey mush by step 10 (`wam/eval/world_rollout_example_*.png`). Pixel MSE beats
  copy-last only because, with a moving wrist camera, a blurry average scores better than
  a sharp but misaligned frame. The frame loss plateaued (0.414 -> 0.401 over epochs 9-20).

## Conclusion and next steps

The pretraining gives what fine-tuning most needs, shared SO-101 arm dynamics and a
reasonable policy prior, but not a usable image world model for wrist views. A moving
camera makes every pixel change every step, across 236 different real scenes, and the 51M
model underfits it (frame v-loss 0.40 vs ~0.25 on LIBERO).

Next candidates:

- Fine-tune on the user's own SO-101 demos (one scene, one camera mount): the most
  direct test, and frames should be much easier in a single scene.
- For better pretrained frames: a larger model and/or attention across time between the 8
  generated frames (frame tokens per step), since camera motion dominates the image.
- Learning curve (10% / 30% of datasets, from the latent cache) to see whether more data or
  more capacity is the limit.
