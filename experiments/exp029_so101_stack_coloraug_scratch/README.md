# exp029: VAE + WAM from scratch on the color-augmented stacking dataset

**Status:** done (recoloring does not reduce overfitting)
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

**VAE** (14 epochs): val MSE **0.00048** (exp028: 0.00051).

**WAM** (84 epochs, ~190k steps): the same overfitting as exp028. Val loss is lowest at epoch ~18
(0.83, the same minimum as exp028) and rises to 1.08; `best.pt` = epoch 76 (val policy MSE 1.93 at epochs 76-84; exp028: 1.95).

**Offline evaluation** (best.pt; 108 rollouts from the 36 val episodes = 6 demonstrations × 6 colors):

| step | pixel MSE WAM | copy last | exp028 WAM | state MSE WAM | keep start state |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0017 | 0.0016 | 0.0019 | 0.31 | 0.46 |
| 10 | 0.0074 | 0.0102 | 0.0083 | 1.00 | 30.3 |
| 30 | 0.0103 | 0.0252 | 0.0108 | 2.78 | 220 |

| policy (raw) | first action MSE | chunk MSE |
| --- | ---: | ---: |
| policy mode | 0.411 | 1.972 |
| joint mode | 0.407 | 2.001 |
| repeat last action | 0.458 | 4.076 |

Rollouts keep the second cube a few steps longer than exp028 but it still fades by ~step 20.

**Diagnosis: memorization.** Policy chunk MSE of exp028 on 6 training vs 6 validation demonstrations
(raw units; repeat-last in brackets): train **0.07** (3.7), val **1.97** (4.2). exp027 (395 demos):
train 0.07 (2.2), val 0.07 (1.8). The models reproduce training demonstrations as precisely as exp027
but do not generalize to new ones.

## Conclusion and next steps

Recoloring the cubes does not help: policy and world model are within noise of exp028. The
augmentation changes appearance only, while the overfitting is in behavior: with 25 trajectories the
model memorizes them, and recolored copies add no new trajectories. More real demonstrations (exp027
generalized with ~400), or pretraining (exp030), are the levers.
