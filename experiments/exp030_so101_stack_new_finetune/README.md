# exp030: fine-tune the community-pretrained WAM (exp026) on the 31 stacking demonstrations

**Status:** running
**Date:** 2026-11-26
**Builds on:** exp026 (pretrained on 12.6k community SO-100/101 wrist episodes), exp028 (same data from scratch)

## Goal

exp028 trained from scratch on 31 teleoperated demonstrations and overfit. Does starting from the
community-pretrained exp026 model, which already knows SO-101 arm dynamics and wrist-camera views,
give a better policy and world model from the same demonstrations? Same data and validation
episodes as exp028 and exp029.

## Changes from exp028

- No VAE training: exp026's community VAE (reconstruction MSE 0.00087 on this scene; exp028's own VAE: 0.00046).
- `init_checkpoint`: exp026 `best.pt` (raw weights train, the EMA continues from its sampling weights).
- New `keep_init_stats: true` (train_wam.py): normalize latents, actions and states with exp026's
  statistics, as the pretrained network expects (its state std is ~10× this data's), instead of
  recomputing them from the 25 training demonstrations.
- 300 epochs (~115k steps), same lr (1e-4).

Smoke test (5 batches): val total loss 0.66 before real training (exp028's best: 0.83).

## Commands

```bash
.venv/bin/python train_wam.py --config experiments/exp030_so101_stack_new_finetune/config.yaml 2>&1 | tee runs/exp030_so101_stack_new_finetune/wam.log
.venv/bin/python eval_wam.py runs/exp030_so101_stack_new_finetune --horizon 30 --starts 0 100 300
```

## Results

Pending.

## Conclusion and next steps

Pending.
