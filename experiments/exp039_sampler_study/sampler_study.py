"""Samplers x DDIM steps on held-out demos: action error, grasp gripper error, plan-to-plan consistency.
Usage: sampler_study.py <run> <checkpoint> [modes] [steps]"""
import sys, time, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_wam import load, checkpoint_dataset
from wam import wam_sample, ddim_step

@torch.no_grad()
def imagine_then_act(model, frame_shape, action_shape, proprio_dim, ab, steps, text, hist, past, state, generator):
    """Joint sampling for the future frames and states, then actions re-sampled given them (clean, t_obs = 0)."""
    frames, _, states = wam_sample(model, frame_shape, action_shape, proprio_dim, ab, steps, 'joint', text, hist, past, state, generator=generator)
    B, T = frame_shape[0], len(ab); dev = ab.device
    acts = torch.randn(action_shape, device=dev, generator=generator)
    ts = torch.linspace(T - 1, 0, steps, device=dev).round().long(); t0 = torch.zeros(B, device=dev, dtype=torch.long)
    for i, t in enumerate(ts):
        _, v, _ = model(frames, acts, states, t0, t.expand(B), text, hist, past, state)
        acts = ddim_step(acts, v, ab[t], ab[ts[i + 1]] if i + 1 < steps else torch.ones((), device=dev))
    return acts

O = 'so101_stack_cosmo_wam_20261125_120238'; V3 = Path('data/so101_stack_v3')
files = [V3 / f'{O}__b1/episode_{i:06d}.npz' for i in (6, 10, 14, 19, 24, 27)] + [V3 / f'{O}__b2/episode_{i:06d}.npz' for i in (37, 41, 45, 50, 53, 57)]
run, ck = Path(sys.argv[1]), sys.argv[2]
modes = sys.argv[3].split(',') if len(sys.argv) > 3 else ['joint', 'policy', 'imagine']
step_list = [int(s) for s in sys.argv[4].split(',')] if len(sys.argv) > 4 else [10, 20, 50]
dev = torch.device('cuda')
c, model, vae = load(run, dev, ck)
c = {**c, 'config': {**c['config'], 'train': {**c['config']['train'], 'latent_cache': None}}}
data, stats, _ = checkpoint_dataset(c, files, vae, dev)
a_mean, a_std = stats['action_mean'].to(dev), stats['action_std'].to(dev)
ab = torch.cumprod(1 - c['betas'].to(dev), 0)
pairs = [(i, i + 4) for i in range(0, len(data) - 4, 10) if data.windows[i][0] == data.windows[i + 4][0]]
for mode in modes:
    for steps in step_list:
        g = torch.Generator(device=dev).manual_seed(0); t_start = time.time()
        first = chunk = dis = grip = 0.0; n = m = ng = 0
        for b in range(0, len(pairs), 32):
            P = pairs[b:b + 32]; outs = []
            for j in (0, 1):
                items = [data[p[j]] for p in P]
                B = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
                args = (model, B['history'].shape[:1] + B['history'].shape[2:], B['actions'].shape, B['proprio'].shape[-1], ab, steps)
                cond = (B['text'], B['history'], B['past_actions'], B['proprio'])
                base, _, avg = mode.partition('_avg')
                if base == 'imagine':
                    a = imagine_then_act(*args, *cond, g)
                else:  # optionally the mean of several samples (different noise) per plan
                    a = torch.stack([wam_sample(*args, base, *cond, generator=g)[1] for _ in range(int(avg or 1))]).mean(0)
                outs.append((a * a_std + a_mean, B['actions'] * a_std + a_mean, B['action_mask'][..., None]))
            (a0, t0, m0), (a1, _, _) = outs
            e = (a0 - t0) ** 2
            first += e[:, 0].mean(1).sum().item(); chunk += (e * m0).sum().item() / 6; n += len(P); m += m0.sum().item()
            dis += ((a0[:, 4:8] - a1[:, 0:4]) ** 2).mean().item() * len(P)
            gm = (t0[:, :, -1] < -3).any(1)
            grip += (e[gm][..., -1] * m0[gm][..., 0]).sum().item(); ng += m0[gm].sum().item()
        print(f'{run.name[:6]} {ck:12s} {mode:7s} {steps:2d} steps | first {first/n:.3f} chunk {chunk/m:.3f} | '
              f'grasp gripper {grip/max(ng,1):.2f} | plan-to-plan {dis/n:.3f} | {time.time()-t_start:.0f}s', flush=True)
