# exp043: exp042 (DINOv2, all 91 demos) on the 100M community model (exp038)

**Status:** done; robot test pending (uploaded privately as Mandred009/cosmo-wam-so101-stack91-dino-100m)
**Date:** 2026-12-01
**Builds on:** exp042 (robot ~50%, the final public model), exp038 (100M pretraining)

## Goal

exp042 works in about half of the attempts. Its improvements came from reading the scene better (DINOv2) and more
data (91 demos). exp038's 100M pretraining generalizes ~10% better than exp026's 51M model on the 10 unseen community
datasets (frame loss ~0.44 vs ~0.49). Does the bigger base help on the robot?

## Changes from exp042

- Model 768 wide, 12 heads, 9 blocks (102M + DINOv2 projection), initialized from exp038 `best.pt`.
- Everything else as exp042: DINOv2-small input, all 91 demos, keep_init_stats, 165 epochs (~214k steps), final checkpoint;
  robot with 10 DDIM steps, replan 4, no temporal ensembling (exp042's working setting).

## Results

Trained on all 91 demos, so the offline numbers are on training episodes (fit, not generalization); exp042 in brackets:

| | exp043 (100M) | exp042 (51M) |
| --- | ---: | ---: |
| rollout pixel MSE, steps 1 / 10 / 30 | 0.0026 / 0.0047 / 0.0088 | 0.0026 / 0.0053 / 0.0098 |
| rollout state MSE at 30 steps | 2.81 | 2.98 |
| policy mode, first action / chunk | 0.033 / 0.080 | 0.046 / 0.111 |
| repeat last action | 0.533 / 4.835 | |

Fits the demonstrations ~30% more tightly and imagines them ~10% better. The robot comparison with exp042 decides.
