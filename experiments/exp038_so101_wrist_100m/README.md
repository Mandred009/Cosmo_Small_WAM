# exp038: 100M community pretraining (SO-100/101 wrist camera)

**Status:** done (19 epochs, 48 h budget; base for exp043)
**Date:** 2026-11-29
**Builds on:** exp026 (50.9M, same data)

## Goal

exp026 pretrained the 51M WAM on 236 community SO-100/101 wrist-camera datasets (12.6k episodes)
and underfit: frame v-loss plateaued at 0.40 with train ≈ val, and frames across scenes stayed
blurry. That base is the starting point for every fine-tuned robot model (exp031: stacks 2/3), and
its blur and the fine-tuned models' unstable plans (consecutive plans disagree almost as much as
they disagree with the demos) point at the base model. Double the model to ~100M.

## Changes from exp026

- `d_model` 768, `heads` 12, `no_dit_blocks` 9: **102.3M parameters** (exp026: 50.9M).
- `max_hours` 48 (~2× compute per step; exp026 ran 24 h).
- Same data, held-out datasets, VAE (exp026's, latent 32) and latent cache; everything else as exp026.

## Next

Compare with exp026 at equal epochs (frame loss, held-out datasets), then fine-tune on the 61/91
stacking demos with the exp031 recipe and test on the robot.

## Commands

```bash
# run from a copy of the config in the run folder (a branch switch removed the original mid-run once)
.venv/bin/python train_wam.py --config runs/exp038_so101_wrist_100m/config.yaml 2>&1 | tee runs/exp038_so101_wrist_100m/wam.log
.venv/bin/python eval_wam.py runs/exp038_so101_wrist_100m
```

## Results

19 epochs in the 48 h budget (shared with other runs for most of it). `best.pt` = epoch 19.

| | exp026 (51M), epoch 19 | **exp038 (100M), epoch 19** |
| --- | ---: | ---: |
| val frame v-loss (held-out episodes) | 0.402 | **0.345** |
| val total loss | 0.824 | **0.787** |
| test frame v-loss (10 unseen datasets) | 0.491 | **0.440** |
| test total loss | 0.797 | **0.756** |
| val policy action MSE (raw) | 8.75 (best 7.89) | 8.00 |
| test policy action MSE (raw) | 9.83 | 9.80 |

exp038 passed exp026's best frame loss after 2 epochs. On the unseen datasets the frame loss levels off at
~0.44 from epoch 3 on (exp026: ~0.49).

## Conclusion and next steps

Doubling the model improves the world model ~10-14% on held-out episodes and on unseen datasets: exp026 was
capacity-limited, as its train ≈ val plateau suggested. The policy error barely changes (it is dominated by
dataset-level differences in how the community data was teleoperated). Used as the base for exp043 (exp042's
DINOv2 recipe on 91 demos).
