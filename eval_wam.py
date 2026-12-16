"""Offline evaluation of a trained world-action model on held-out episodes.

1. World-model rollout: from K real frames, the recorded actions drive the model; predicted
   frames and states are fed back as history and current state (no real state after the
   start). Pixel MSE vs real frames and state MSE vs real states per step, next to
   copy-the-last-frame and keep-the-start-state baselines.
2. Policy: on every validation window, sample the action chunk (policy and joint modes) and
   compare it with the recorded actions, next to repeat-the-last-action.

    .venv/bin/python eval_wam.py runs/exp025_wam_chunk8_dropout --checkpoint best.pt
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
from tqdm import tqdm

from dino import DinoEncoder
from train_wam import WAMDataset
from vae_model import build_vae
from wam import WAMDiT, wam_sample, world_rollout

# Validated categorical palette slots and chart ink tokens (dataviz reference palette).
COLORS = {'wam': '#2a78d6', 'baseline': '#1baf7a'}
INK, INK_MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def load(run_dir, device, name='best.pt'):
    """Checkpoint, model (sampling weights) and frozen VAE of a train_wam.py run."""
    checkpoint = torch.load(Path(run_dir) / 'wam' / name, map_location=device, weights_only=False)
    model = WAMDiT.from_config(checkpoint['config']['model']).to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'])
    vae_checkpoint = torch.load(checkpoint['vae_checkpoint'], map_location=device, weights_only=True)
    vae = build_vae(vae_checkpoint['config']['model']).to(device).eval()
    vae.load_state_dict(vae_checkpoint['model_state_dict'])
    return checkpoint, model, vae


def checkpoint_dataset(checkpoint, files, vae, device):
    """Episodes normalized with a checkpoint's statistics, as the model saw them in training.
    Returns the dataset, the statistics (on CPU) and the raw robot states."""
    cpu = lambda v: tuple(x.cpu() for x in v) if isinstance(v, tuple) else (
        {k: x.cpu() for k, x in v.items()} if isinstance(v, dict) else v.cpu())
    stats = {key: cpu(value) for key, value in checkpoint['stats'].items()}
    model, settings = checkpoint['config']['model'], checkpoint['config']['train']
    dino = DinoEncoder(model['dino_model'], device) if model.get('dino_model') else None
    data = WAMDataset(vae, files, settings, model['history_len'], model.get('frame_chunk', 1), model['action_chunk'], device,
                      dino=dino)
    data.dino = dino
    data.text_table = {p: (e - stats['text_mean']) / stats['text_scale'] for p, e in stats['instructions'].items()}
    pad = torch.tensor(settings.get('pad_action', [0, 0, 0, 0, 0, 0, -1.0]), dtype=torch.float32)
    data.pad_action = (pad - stats['action_mean']) / stats['action_std']
    raw_states = [e['proprio'].clone() for e in data.episodes]
    for e in data.episodes:
        e['z'].sub_(stats['latent'][0]).div_(stats['latent'][1])
        e['actions'].sub_(stats['action_mean']).div_(stats['action_std'])
        e['proprio'].sub_(stats['proprio_mean']).div_(stats['proprio_std'])
    return data, stats, raw_states


def plot(curves, labels, horizon, path, title, ylabel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    steps = np.arange(1, horizon + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for key, values in curves.items():
        line, = ax.plot(steps, values, color=COLORS[key], linewidth=2, label=labels[key])
        if key != 'wam':
            line.set_dashes((2, 2))  # secondary encoding besides color
        ax.annotate(labels[key], (steps[-1], values[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=8, color=INK_MUTED)
    ax.set_xlabel('Rollout step (predicted from own outputs)', color=INK_MUTED)
    ax.set_ylabel(ylabel, color=INK_MUTED)
    ax.set_title(title, color=INK, loc='left', fontsize=11)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    ax.set_xlim(1, horizon)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc='upper left')
    fig.tight_layout()
    fig.subplots_adjust(right=0.74)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def write_replay(path, panels, fps):
    import av

    height, width = panels[0][1][0].shape[:2]
    with av.open(str(path), mode='w') as container:
        stream = container.add_stream('libx264', rate=fps)
        stream.width, stream.height, stream.pix_fmt = width * len(panels), height + 20, 'yuv420p'
        for images in zip(*(frames for _, frames in panels)):
            canvas = Image.new('RGB', (stream.width, stream.height), '#151515')
            draw = ImageDraw.Draw(canvas)
            for column, ((label, _), image) in enumerate(zip(panels, images)):
                draw.text((column * width + 4, 4), label, fill='white')
                canvas.paste(Image.fromarray(image), (column * width, 20))
            frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='run folder containing wam/<checkpoint>')
    parser.add_argument('--checkpoint', default='best.pt')
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--horizon', type=int, default=50)
    parser.add_argument('--starts', type=int, nargs='+', default=[0, 10, 20])
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--policy-windows', type=int, default=2000, help='evenly spaced validation windows for the policy part')
    parser.add_argument('--rollout-episodes', type=int, default=64, help='evenly spaced held-out episodes for rollouts')
    parser.add_argument('--replay-fps', type=int, help='save side-by-side replays at this playback speed')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.replay_fps is not None and args.replay_fps <= 0:
        parser.error('--replay-fps must be positive')
    device = torch.device(args.device)
    checkpoint, model, vae = load(args.run_dir, device, args.checkpoint)
    settings = checkpoint['config']['train']
    world_only = settings.get('world_only', False)
    files = [Path(f) for f in checkpoint[f'{args.split}_files']]
    if not files:
        parser.error(f'No episodes were saved for the {args.split} split')
    data, stats, raw_states = checkpoint_dataset(checkpoint, files, vae, device)
    K, steps = data.history_len, settings['sample_steps']
    a_mean, a_std = stats['action_mean'].to(device), stats['action_std'].to(device)
    o_mean, o_std = stats['proprio_mean'].to(device), stats['proprio_std'].to(device)
    latent_mean, latent_std = [x.to(device) for x in stats['latent']]
    alpha_bars = torch.cumprod(1 - checkpoint['betas'].to(device), dim=0)
    # Rollouts use a subset of episodes; only their camera frames are loaded.
    rollout_episodes = sorted(set(np.linspace(0, len(data.episodes) - 1, min(args.rollout_episodes, len(data.episodes))).astype(int).tolist()))
    frames = {e: np.load(data.files[e])[settings['camera']] for e in rollout_episodes}
    real = lambda e, i: torch.from_numpy(frames[e][i]).permute(2, 0, 1).float().div(255).to(device)
    decode = lambda z: vae.decoder(z * latent_std + latent_mean).clamp(0, 1)
    frame_dino = (lambda z: data.dino((decode(z) * 255).round().byte().permute(0, 2, 3, 1))) if data.dino else None
    to_uint8 = lambda image: (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    name = 'eval' if args.checkpoint == 'best.pt' else f'eval_{Path(args.checkpoint).stem}'
    out_dir = args.run_dir / 'wam' / (name if args.split == 'val' else f'{name}_{args.split}')
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. World-model rollout with the model's own state estimates.
    starts = [(e, s) for e in rollout_episodes for s in args.starts
              if s + K + args.horizon <= len(data.episodes[e]['z'])]
    if not starts:
        parser.error('No chosen episode and start have enough frames for this horizon')
    pixel = {key: torch.zeros(args.horizon) for key in ('wam', 'baseline')}
    state_err = {key: torch.zeros(args.horizon) for key in ('wam', 'baseline')}
    generator = torch.Generator(device=device).manual_seed(args.seed)
    for b in tqdm(range(0, len(starts), args.batch_size), desc='Rollout', unit='batch', leave=False,
                  disable=not sys.stderr.isatty()):
        batch = starts[b:b + args.batch_size]
        latents, states = world_rollout(model, data, batch, args.horizon, alpha_bars, steps, generator, frame_dino)
        last = torch.stack([real(e, s + K - 1) for e, s in batch])
        start_state = torch.stack([raw_states[e][s + K - 1] for e, s in batch]).to(device)
        for k in range(args.horizon):
            target = torch.stack([real(e, s + K + k) for e, s in batch])
            true_state = torch.stack([raw_states[e][s + K + k] for e, s in batch]).to(device)
            pixel['wam'][k] += ((decode(latents[:, k]) - target) ** 2).mean(dim=(1, 2, 3)).sum().cpu()
            pixel['baseline'][k] += ((last - target) ** 2).mean(dim=(1, 2, 3)).sum().cpu()
            state_err['wam'][k] += ((states[:, k] * o_std + o_mean - true_state) ** 2).mean(dim=1).sum().cpu()
            state_err['baseline'][k] += ((start_state - true_state) ** 2).mean(dim=1).sum().cpu()
        if b == 0:
            examples = (latents[:4], batch[:4])
    pixel = {key: (value / len(starts)).tolist() for key, value in pixel.items()}
    state_err = {key: (value / len(starts)).tolist() for key, value in state_err.items()}
    report_steps = (1, 8, 16, 32) if world_only else (1, 5, 10, 20, 30, 40, 50)
    marks = [k for k in report_steps if k <= args.horizon]
    plot(pixel, {'wam': 'WAM (own state fed back)', 'baseline': 'Copy last real frame'}, args.horizon,
         out_dir / 'world_rollout_pixel_mse.png', f'WAM rollout, {len(starts)} rollouts ({args.run_dir.name})',
         'Pixel MSE vs real frame')
    plot(state_err, {'wam': 'WAM (own state fed back)', 'baseline': 'Keep start state'}, args.horizon,
         out_dir / 'world_rollout_state_mse.png', f'WAM predicted state ({args.run_dir.name})',
         'State MSE (raw units)')
    latents, batch = examples
    for i, (e, s) in enumerate(batch):
        rows = [[to_uint8(real(e, s + K + k - 1)) for k in marks], [to_uint8(decode(latents[i, k - 1:k])[0]) for k in marks]]
        Image.fromarray(np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0)).save(
            out_dir / f'world_rollout_example_{i}.png')

    report = {'run_dir': str(args.run_dir), 'checkpoint': args.checkpoint, 'checkpoint_epoch': checkpoint['epoch'],
              'rollouts': len(starts), 'horizon': args.horizon,
              'pixel_mse': {key: {k: round(v[k - 1], 6) for k in marks} for key, v in pixel.items()},
              'state_mse': {key: {k: round(v[k - 1], 6) for k in marks} for key, v in state_err.items()}}
    if args.replay_fps:
        targets = torch.stack([torch.stack([real(e, s + K + k) for k in range(args.horizon)]) for e, s in batch])
        if world_only:
            recorded = torch.stack([data.episodes[e]['actions'][s + K - 1:s + K - 1 + args.horizon] for e, s in batch])
            # Reuse valid controls from a different window to preserve always-held buttons.
            shuffled = recorded.roll(1, 0) if len(batch) > 1 else recorded.flip(1)
            latents, _ = world_rollout(model, data, batch, args.horizon, alpha_bars, steps,
                                       torch.Generator(device=device).manual_seed(args.seed), frame_dino)
            alternate, _ = world_rollout(model, data, batch, args.horizon, alpha_bars, steps,
                                         torch.Generator(device=device).manual_seed(args.seed), frame_dino, shuffled)
            alternate_images = torch.stack([decode(example) for example in alternate])
        predictions = torch.stack([decode(example) for example in latents])
        if world_only:
            report['replay_windows'] = len(batch)
            report['replay_mse_with_recorded_controls'] = (predictions - targets).square().mean().item()
            report['replay_mse_with_shuffled_controls'] = (alternate_images - targets).square().mean().item()
        for i, (target, prediction) in enumerate(zip(targets, predictions)):
            views = [('Recorded', target), ('Predicted', prediction)]
            if world_only:
                views.append(('Shuffled controls', alternate_images[i]))
            write_replay(out_dir / f'world_rollout_{i}.mp4',
                         [(label, [to_uint8(frame) for frame in images]) for label, images in views], args.replay_fps)

    print(f'World-model rollout ({len(starts)} rollouts, own state fed back):')
    print(f"{'step':>5} {'pixel WAM':>10} {'copy-last':>10} {'state WAM':>10} {'keep-state':>10}")
    for k in marks:
        print(f"{k:>5} {pixel['wam'][k-1]:>10.5f} {pixel['baseline'][k-1]:>10.5f} "
              f"{state_err['wam'][k-1]:>10.6f} {state_err['baseline'][k-1]:>10.6f}")
    if world_only:
        (out_dir / 'eval_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'Saved metrics, plots and examples to {out_dir.resolve()}')
        return

    # 2. Policy: action chunks on every validation window (raw units).
    keys = ('policy', 'joint', 'repeat_last')
    first, whole, gripper = (dict.fromkeys(keys, 0.0) for _ in range(3))
    windows, counted = 0, 0.0
    indices = torch.linspace(0, len(data) - 1, min(args.policy_windows, len(data))).long().tolist()
    for b in tqdm(range(0, len(indices), args.batch_size), desc='Policy', unit='batch', leave=False,
                  disable=not sys.stderr.isatty()):
        items = [data[i] for i in indices[b:b + args.batch_size]]
        batch = {key: torch.stack([item[key] for item in items]).to(device) for key in items[0]}
        mask = batch['action_mask'][..., None]
        truth = batch['actions'] * a_std + a_mean
        predictions = {'repeat_last': batch['past_actions'][:, -1:].expand_as(batch['actions']) * a_std + a_mean}
        for mode in ('policy', 'joint'):
            _, actions, _ = wam_sample(model, batch['history'].shape[:1] + batch['history'].shape[2:],
                                       batch['actions'].shape, batch['proprio'].shape[-1], alpha_bars, steps, mode,
                                       batch['text'], batch['history'], batch['past_actions'], batch['proprio'],
                                       dino=batch.get('dino'), generator=torch.Generator(device=device).manual_seed(args.seed))
            predictions[mode] = actions * a_std + a_mean
        for key, prediction in predictions.items():
            error = (prediction - truth) ** 2
            first[key] += error[:, 0].mean(dim=1).sum().item()
            whole[key] += (error * mask).sum().item() / truth.shape[-1]
            gripper[key] += (torch.sign(prediction[:, 0, -1]) == torch.sign(truth[:, 0, -1])).float().sum().item()
        windows += len(items)
        counted += mask.sum().item()
    report.update({'policy_windows': windows,
              'first_action_mse': {k: round(v / windows, 6) for k, v in first.items()},
              'chunk_action_mse': {k: round(v / counted, 6) for k, v in whole.items()},
              'first_action_gripper_sign_accuracy': {k: round(v / windows, 4) for k, v in gripper.items()}})
    (out_dir / 'eval_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Policy on {windows} validation windows (raw action units):')
    for key in keys:
        print(f"  {key:>11}: first-action MSE {report['first_action_mse'][key]:.5f} | chunk MSE "
              f"{report['chunk_action_mse'][key]:.5f} | gripper sign {report['first_action_gripper_sign_accuracy'][key]:.3f}")
    print(f'Saved metrics, plots and examples to {out_dir.resolve()}')


if __name__ == '__main__':
    main()
