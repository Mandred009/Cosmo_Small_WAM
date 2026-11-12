"""Closed-loop (autoregressive) rollout evaluation of a trained world model.

Starting from K real history frames, the model predicts the next frame, which then
replaces the oldest history frame; the demo's recorded actions drive every step.
Each predicted frame is decoded and compared with the real camera frame.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from diffusion import ddim_sample
from train_wm import WorldModelDataset, noise_history
from vae_model import build_vae
from wm_model import LatentDiT

# Reference categorical slots 1-4 (validated default palette), plus chart ink tokens.
COLORS = {'real': '#2a78d6', 'frozen': '#eb6834', 'copy_last': '#1baf7a', 'vae_floor': '#eda100',
          'wam': '#2a78d6', 'keep_state': '#1baf7a'}
INK, INK_MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def load(run_dir, device):
    checkpoint = torch.load(Path(run_dir) / 'wm' / 'best.pt', map_location=device, weights_only=False)
    config = checkpoint['config']
    model = LatentDiT(**config['model']).to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'])  # EMA weights when EMA was on
    vae_checkpoint = torch.load(checkpoint['vae_checkpoint'], map_location=device, weights_only=True)
    vae = build_vae(vae_checkpoint['config']['model']).to(device).eval()
    vae.load_state_dict(vae_checkpoint['model_state_dict'])
    return checkpoint, config, model, vae


@torch.no_grad()
def rollout(model, data, starts, horizon, history_len, alpha_bars, steps, label_id, proprio_mode, seed,
            history_noise=0.0, clip_x0=None, prediction_type='epsilon'):
    """Return predicted latents [N, horizon, C, H, W] for (episode, start) pairs."""
    device = alpha_bars.device
    episodes = [data.episodes[e] for e, _ in starts]
    history = torch.stack([ep['z'][s:s + history_len] for ep, (_, s) in zip(episodes, starts)]).to(device)
    labels = torch.full((len(starts),), label_id, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    predictions = []
    for k in range(horizon):
        # actions[s+k : s+k+K] end with the transition into frame s+K+k.
        actions = torch.stack([ep['actions'][s + k:s + k + history_len]
                               for ep, (_, s) in zip(episodes, starts)]).to(device)
        # 'real' feeds the true current state (leaks future information); 'frozen' keeps
        # the last state seen before the rollout began, so only actions drive it.
        state_index = (lambda s: s + history_len - 1 + k) if proprio_mode == 'real' else (lambda s: s + history_len - 1)
        proprio = torch.stack([ep['proprio'][state_index(s)] for ep, (_, s) in zip(episodes, starts)]).to(device)
        # Models trained with history noise see a small fixed noise level at inference.
        level = torch.full((len(starts),), history_noise, device=device)
        history_in = noise_history(history, level, generator) if history_noise > 0 else history
        z = ddim_sample(model, history.shape[:1] + history.shape[2:], alpha_bars, steps, generator,
                        clip_x0=clip_x0, prediction_type=prediction_type, l=labels, h=history_in, a=actions, o=proprio, hn=level)
        predictions.append(z)
        history = torch.cat([history[:, 1:], z[:, None]], dim=1)
    return torch.stack(predictions, dim=1)


def plot(curves, horizon, path, title, ylabel='Pixel MSE vs real frame'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {'real': 'World model (true robot state)', 'frozen': 'World model (state frozen)',
              'copy_last': 'Copy last real frame', 'vae_floor': 'VAE reconstruction (floor)',
              'wam': 'WAM (predicted state fed back)', 'keep_state': 'Keep initial state'}
    dashes = {'real': (None, None), 'frozen': (6, 2), 'copy_last': (2, 2), 'vae_floor': (1, 3),
              'wam': (None, None), 'keep_state': (2, 2)}
    steps = np.arange(1, horizon + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    for key, values in curves.items():
        line, = ax.plot(steps, values, color=COLORS[key], linewidth=2, label=labels[key])
        if dashes[key][0]:
            line.set_dashes(dashes[key])
        ax.annotate(labels[key], (steps[-1], values[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=8, color=INK_MUTED)
    ax.set_xlabel('Rollout step (frames predicted from own outputs)', color=INK_MUTED)
    ax.set_ylabel(ylabel, color=INK_MUTED)
    ax.set_title(title, color=INK, loc='left', fontsize=11)
    ax.grid(axis='y', color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    ax.set_xlim(1, horizon); ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc='upper left')
    fig.tight_layout(); fig.subplots_adjust(right=0.74)
    fig.savefig(path, facecolor=SURFACE); plt.close(fig)


def to_uint8(image):
    return (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='experiment run folder containing wm/best.pt')
    parser.add_argument('--horizon', type=int, default=50)
    parser.add_argument('--starts', type=int, nargs='+', default=[0, 10, 20],
                        help='rollout start frames in every validation episode')
    parser.add_argument('--proprio', choices=['real', 'frozen', 'both'], default='both')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--history-noise', type=float,
                        help='inference history noise level (default: the run\'s history_noise_infer, else 0)')
    parser.add_argument('--tag', default='', help='suffix for the output folder, e.g. noise0')
    parser.add_argument('--clip-x0', action='store_true',
                        help='clamp DDIM clean-sample estimates to the training latents\' range')
    args = parser.parse_args()
    device = torch.device(args.device)

    checkpoint, config, model, vae = load(args.run_dir, device)
    K, settings = config['model']['history_len'], config['train']
    data = WorldModelDataset(vae, [Path(f) for f in checkpoint['val_files']], settings, K, device)
    mean, std = checkpoint['latent_mean'].cpu(), checkpoint['latent_std'].cpu()
    for episode in data.episodes:
        episode['z'].sub_(mean).div_(std)
    frames = [np.load(path)[settings['camera']] for path in data.files]
    starts = [(e, s) for e in range(len(data.episodes)) for s in args.starts
              if s + K + args.horizon <= len(data.episodes[e]['z'])]
    if not starts:
        parser.error('No episode is long enough for these starts and horizon')
    alpha_bars = torch.cumprod(1 - checkpoint['betas'].to(device), dim=0)
    clip_x0 = None
    if args.clip_x0:
        # Range of the normalized *training* latents (encode the training episodes once).
        train = WorldModelDataset(vae, [Path(f) for f in checkpoint['train_files']], settings, K, device)
        clip_x0 = max(((ep['z'] - mean) / std).abs().max().item() for ep in train.episodes)
        del train
    decode = lambda z: vae.decoder(z * std.to(device) + mean.to(device)).clamp(0, 1)
    real = lambda e, i: torch.from_numpy(frames[e][i]).permute(2, 0, 1).float().div(255).to(device)
    modes = ['real', 'frozen'] if args.proprio == 'both' else [args.proprio]
    history_noise = args.history_noise if args.history_noise is not None else settings.get('history_noise_infer', 0.0)
    out_dir = args.run_dir / 'wm' / ('rollout' + (f'_{args.tag}' if args.tag else ''))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'{len(starts)} rollouts x {args.horizon} steps from {len(data.episodes)} val episodes; '
          f'modes: {modes}; history noise {history_noise}; clip_x0 {clip_x0}', flush=True)

    totals = {key: torch.zeros(args.horizon) for key in modes + ['copy_last', 'vae_floor']}
    examples = {}
    with torch.no_grad():
        for b in range(0, len(starts), args.batch_size):
            batch = starts[b:b + args.batch_size]
            targets = torch.stack([torch.stack([real(e, s + K + k) for k in range(args.horizon)])
                                   for e, s in batch])  # [N, horizon, 3, H, W]
            last = torch.stack([real(e, s + K - 1) for e, s in batch])
            totals['copy_last'] += ((targets - last[:, None]) ** 2).mean(dim=(2, 3, 4)).sum(0).cpu()
            for k in range(args.horizon):
                z_true = torch.stack([data.episodes[e]['z'][s + K + k] for e, s in batch]).to(device)
                totals['vae_floor'][k] += ((decode(z_true) - targets[:, k]) ** 2).mean(dim=(1, 2, 3)).sum().cpu()
            for mode in modes:
                latents = rollout(model, data, batch, args.horizon, K, alpha_bars, settings['sample_steps'],
                                  settings['label_id'], mode, args.seed, history_noise, clip_x0,
                                  config['diffusion']['prediction_type'])
                for k in range(args.horizon):
                    decoded = decode(latents[:, k])
                    totals[mode][k] += ((decoded - targets[:, k]) ** 2).mean(dim=(1, 2, 3)).sum().cpu()
                    if b == 0:
                        examples.setdefault(mode, []).append(decoded[:4].cpu())
            if b == 0:
                example_targets = targets[:4].cpu()
            print(f'  {min(b + args.batch_size, len(starts))}/{len(starts)} rollouts done', flush=True)
    curves = {key: (value / len(starts)).tolist() for key, value in totals.items()}

    # Per-step curves, plus a summary at a few horizons.
    marks = [k for k in (1, 5, 10, 20, 30, 40, 50) if k <= args.horizon]
    summary = {key: {k: round(values[k - 1], 6) for k in marks} for key, values in curves.items()}
    (out_dir / 'rollout_metrics.json').write_text(json.dumps({
        'run_dir': str(args.run_dir), 'checkpoint_epoch': checkpoint['epoch'], 'rollouts': len(starts),
        'horizon': args.horizon, 'starts': args.starts, 'sample_steps': settings['sample_steps'],
        'seed': args.seed, 'history_noise': history_noise, 'clip_x0': clip_x0, 'pixel_mse_per_step': curves, 'summary': summary}, indent=2) + '\n')
    plot(curves, args.horizon, out_dir / 'rollout_mse.png',
         f'Closed-loop rollout error, {len(starts)} rollouts ({args.run_dir.name})')

    # Image grid: per example, a real row then one row per mode, at the marked steps.
    for i in range(min(4, len(example_targets))):
        rows = [[example_targets[i, k - 1] for k in marks]]
        rows += [[examples[mode][k - 1][i] for k in marks] for mode in modes]
        grid = np.concatenate([np.concatenate([to_uint8(img) for img in row], axis=1) for row in rows], axis=0)
        Image.fromarray(grid).save(out_dir / f'rollout_example_{i}.png')
    # Animated GIF of the first example: real | each mode, every step.
    gif = [Image.fromarray(np.concatenate([to_uint8(example_targets[0, k])] +
                                          [to_uint8(examples[mode][k][0]) for mode in modes], axis=1))
           for k in range(args.horizon)]
    gif[0].save(out_dir / 'rollout_example_0.gif', save_all=True, append_images=gif[1:], duration=100, loop=0)

    header = f"{'step':>5} " + ' '.join(f'{key:>11}' for key in curves)
    print(header)
    for k in marks:
        print(f'{k:>5} ' + ' '.join(f'{curves[key][k - 1]:>11.5f}' for key in curves))
    print(f'Saved metrics, plot and examples to {out_dir.resolve()}')


if __name__ == '__main__':
    main()
