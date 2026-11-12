"""Reverse diffusion for epsilon-prediction models trained with a discrete beta schedule."""

import torch


@torch.no_grad()
def ddim_sample(model, shape, alpha_bars, steps, generator=None, clip_x0=None, **cond):
    """Deterministic DDIM (eta=0). `cond` is passed to model(z, t, **cond) unchanged.
    clip_x0 clamps each step's clean-sample estimate to [-clip_x0, clip_x0]; epsilon
    prediction amplifies errors by 1/sqrt(alpha_bar) at high noise, which can blow up."""
    device = alpha_bars.device
    timesteps = torch.linspace(len(alpha_bars) - 1, 0, steps, device=device).round().long()
    z = torch.randn(shape, device=device, generator=generator)
    for i, t in enumerate(timesteps):
        alpha_bar = alpha_bars[t]
        alpha_bar_prev = alpha_bars[timesteps[i + 1]] if i + 1 < steps else torch.ones((), device=device)
        eps = model(z, t.expand(shape[0]), **cond)
        z0 = (z - (1 - alpha_bar).sqrt() * eps) / alpha_bar.sqrt()
        if clip_x0 is not None:
            z0 = z0.clamp(-clip_x0, clip_x0)
            eps = (z - alpha_bar.sqrt() * z0) / (1 - alpha_bar).sqrt()  # stay consistent with z0
        z = alpha_bar_prev.sqrt() * z0 + (1 - alpha_bar_prev).sqrt() * eps
    return z
