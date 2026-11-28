# exp033: VAE + WAM from scratch on the final augmented stacking data, 16-action chunks

**Status:** done (best world model on SO-101 so far, weakest policy)
**Date:** 2026-11-27
**Builds on:** exp029 (from scratch, augmented, 31 demonstrations, A=8), exp032 (fine-tuned, same data, A=8)

## Goal

Train from scratch on the final augmented dataset (61 teleoperated demonstrations × 6 cube colors)
with 16-action chunks (~1.07 s at 15 Hz) instead of 8. Longer chunks make the policy commit to one
way of doing a motion for longer, which may help with demonstrations that differ in timing and path.

## Data

`data/so101_stack_v2` (as exp032): 366 episodes, folders `<variant>__b1` (demos 0-30) and `__b2`
(31-60), files named by source demo. Every folder is split with seed 42: 294 training, 72 validation
episodes = 12 held-out demonstrations (exp028-032's 6 + 6 new) in every color.

## Changes from exp029

- Data: 61 demonstrations instead of 31 (`data/so101_stack_v2`).
- `action_chunk` 16 (was 8). Frame chunk (8), history (8) and everything else unchanged.
- VAE: `frame_stride` 4 (~69k frames per epoch), 14 epochs (~1M frame updates, as exp027-029).
- WAM: 44 epochs of ~4.3k steps (~190k steps, as exp028/029).

Two things change at once compared with exp029 (more demonstrations, longer chunks); the 8-action
from-scratch control on this data would be exp029's recipe on `data/so101_stack_v2`. For comparison
with A=8 models, the policy is also scored on its first 8 actions.

## Commands

```bash
C=experiments/exp033_so101_stack61_coloraug_scratch_chunk16/config.yaml
.venv/bin/python train_vae.py --config $C 2>&1 | tee runs/exp033_so101_stack61_coloraug_scratch_chunk16/vae.log &&
.venv/bin/python train_wam.py --config $C 2>&1 | tee runs/exp033_so101_stack61_coloraug_scratch_chunk16/wam.log
.venv/bin/python eval_wam.py runs/exp033_so101_stack61_coloraug_scratch_chunk16 --horizon 30 --starts 0 100 300
```

## Results

**VAE** (14 epochs): val MSE 0.00048 (exp029: 0.00048).

**WAM** (44 epochs, ~190k steps): val loss lowest at epoch ~10 (0.84), rising after (overfitting, as
exp028/029). `best.pt` = epoch 44 (sampled val policy MSE 2.76 over 16-action chunks).

**Offline evaluation** (best.pt, 216 rollouts from the 72 val episodes = 12 held-out demos × 6 colors):

| step | pixel MSE WAM | copy last | exp032 (fine-tuned) | state MSE WAM | exp032 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **0.0014** | 0.0015 | 0.0026 | **0.26** | 0.38 |
| 10 | **0.0054** | 0.0095 | 0.0059 | **0.90** | 1.21 |
| 30 | **0.0087** | 0.0236 | 0.0100 | **2.63** | 3.29 |

Policy on the fixed held-out subsets (original colors; first 8 of the 16 actions, for comparison with A=8):

| model | old val 6: first / chunk-8 | new val 6: first / chunk-8 | old train 6: chunk-8 |
| --- | ---: | ---: | ---: |
| repeat last action | 0.466 / 3.998 | 0.626 / 5.957 | 3.277 |
| exp031 (fine-tuned, real demos, A=8) | **0.252 / 1.881** | **0.251 / 2.207** | 0.109 |
| exp033 (from scratch, recolored, A=16) | 0.457 / 2.074 | 0.494 / 2.570 | 0.091 |

Rollout example: sharp frames (own VAE), the second cube kept longer than in any earlier run; it
fades by ~step 30.

## Robot test (2026-11-28, user)

Much worse than exp031 on the real robot, **including the dreamed frames**, despite the best offline
world model. Likely: the held-out demos come from the same recording sessions (same lighting,
exposure, layout), so a VAE and WAM trained from scratch on one setup look sharp offline but are
fragile to test-day conditions; the community-pretrained VAE (12.6k episodes, hundreds of setups) is
robust. The weak policy also drives the arm into unusual states, where the dream breaks down.
To confirm: VAE reconstruction of live frames from the robot MP4s, this VAE vs the community one.

## Conclusion and next steps

From scratch on the full augmented data gives the **best world model** on SO-101 so far: sharpest
frames (own VAE), lowest pixel and state error at every horizon. But the **policy is the weakest**: the
next action is no better than repeating the last one (0.46 vs 0.47), and the first 8 actions are
worse than exp031's. Two changes at once (from scratch + recoloring, and A=16), so the policy loss
cannot be attributed to the chunk length; from scratch and recoloring were already the weaker
choices for the policy (exp028/029, exp032 on the robot). The 16-action chunk itself would need
testing on the exp031 recipe (fine-tuned, real demos only). Not a candidate for the robot test.
