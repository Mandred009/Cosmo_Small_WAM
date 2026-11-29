# exp035: VAE + WAM from scratch on 91 real stacking demonstrations, 16-action chunks

**Status:** done (sharpest world model offline; **robot: does not work well**)
**Date:** 2026-11-28
**Builds on:** exp033 (same recipe on 61 demos + recolored copies)

## Goal

Train a fresh model on the user's 91 teleoperated demonstrations (30 more collected since exp031-033),
real colors only, from scratch (no community pretraining), predicting 16-action chunks. exp033
showed that a from-scratch VAE and WAM give the sharpest world model; this run removes recoloring
(which hurt the grasp on the robot in exp032) and adds 30 demonstrations.

## Data

`Mandred009/so101_stack_cosmo_wam_20261125_120238`, updated to 91 episodes (demos 0-60 verified
unchanged). Converted to `data/so101_stack_v3/<dataset>__b1` (demos 0-30), `__b2` (31-60), `__b3`
(61-90); demos 0-60 hard-linked from the earlier conversion (no extra disk), only 61-90 converted.
Split per folder with seed 42: 73 training, 18 validation demos (exp028-033's 12 + 67, 71, 75, 80, 83, 87).

## Changes from exp033

- Data: 91 real demos, no recolored copies.
- VAE: `frame_stride` 1 (~67k frames per epoch), 15 epochs (~1M frame updates).
- WAM: 180 epochs of ~1.05k steps (~190k steps), metrics every 5 epochs, snapshots every 20.
- Still from scratch, `action_chunk` 16, `split_like_wam`.

## Commands

```bash
C=experiments/exp035_so101_stack91_scratch_chunk16/config.yaml
.venv/bin/python train_vae.py --config $C 2>&1 | tee runs/exp035_so101_stack91_scratch_chunk16/vae.log &&
.venv/bin/python train_wam.py --config $C 2>&1 | tee runs/exp035_so101_stack91_scratch_chunk16/wam.log
.venv/bin/python eval_wam.py runs/exp035_so101_stack91_scratch_chunk16 --horizon 30 --starts 0 100 300
```

## Results

**VAE** (15 epochs): val MSE **0.00041** (best of all SO-101 VAEs; exp033: 0.00048).

**WAM** (180 epochs, ~190k steps): `best.pt` = epoch 175 (sampled val policy MSE 3.25 over 16-action chunks).

**Offline evaluation** (best.pt, 54 rollouts from the 18 val demos; exp037 final in brackets):

| step | pixel MSE | copy last | state MSE | keep start state |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **0.0011** (0.0024) | 0.0014 | **0.27** (0.41) | 0.80 |
| 10 | **0.0047** (0.0052) | 0.0103 | **0.77** (1.12) | 35.9 |
| 30 | **0.0081** (0.0087) | 0.0254 | **2.70** (3.66) | 491 |

Policy on fixed demo subsets (first 8 of the 16 actions; raw units; first / chunk-8):

| subset | exp035 best (= last) | exp037 final | repeat last |
| --- | ---: | ---: | ---: |
| old val 6 | 0.378 / 2.046 | **0.242 / 1.975** | 0.466 / 3.998 |
| b2 val 6 | 0.407 / 2.550 | **0.251 / 2.218** | 0.626 / 5.957 |
| b3 val 6 | 0.422 / 2.379 | **0.265 / 2.066** | 0.584 / 5.281 |
| old train 6 | 0.052 / 0.148 | 0.042 / 0.110 | 0.375 / 3.277 |

## Conclusion and next steps

The sharpest world model on SO-101 so far: the only model whose one-step dream beats copying the last
frame (0.0011 vs 0.0014), and the lowest pixel and state error at every horizon. Removing recoloring
and adding 30 demos improved on exp033. The policy is clearly weaker than the fine-tuned models
(next action 0.38-0.42 vs 0.24-0.27). Given exp033's robot result (from-scratch models fragile to
test-day conditions), not the first robot candidate; its VAE is the natural decoder if dreams are to
be sharpened (a decoder fine-tuned on this scene, or this VAE in a hybrid recipe).

## Robot test (2026-11-29, user)

Does not work well on the real robot, like the other from-scratch model (exp033): sharp offline
dreams do not carry over to robust closed-loop control on test day.

**Plan stability check** (exp031, 6 held-out demos, plans 4 steps apart, 10 DDIM steps, raw action
units): consecutive plans disagree about the same future actions almost as much as they disagree
with the demonstration (joint mode 1.66 vs 1.84), and dreams of the same future frames differ by
~1 latent std between plans. Starting every plan from the same noise does not help (1.69), so the
instability comes from the model, not the sampler's seed. Policy mode (actions do not attend to
denoising frames) is more consistent and more accurate (1.47 / 1.75) than joint mode (1.66 / 1.84):
worth testing on the robot (`--mode policy`).

