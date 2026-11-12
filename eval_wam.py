"""Evaluate a trained world-action model (train_wam.py) on its validation episodes.

1. Closed-loop world-model rollout: from K real frames, the demo's recorded actions drive
   the model; each predicted frame and predicted next state are fed back as history and
   current state (no real state is used after the start). Pixel MSE vs real frames and
   state MSE vs real states per step, next to copy-last / keep-initial-state baselines.
2. Policy: on every validation window, sample the 8-action chunk in policy and joint
   modes and compare with the demo actions (raw units) against simple baselines.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from eval_rollout import plot, to_uint8
from train_wam import WAMDataset
from vae_model import build_vae
from wam import WAMDiT, wam_sample


def load(run_dir, device, name='best.pt'):
    checkpoint = torch.load(Path(run_dir) / 'wam' / name, map_location=device, weights_only=False)
    model = WAMDiT(**checkpoint['config']['model']).to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'])
    vae_checkpoint = torch.load(checkpoint['vae_checkpoint'], map_location=device, weights_only=True)
    vae = build_vae(vae_checkpoint['config']['model']).to(device).eval()
    vae.load_state_dict(vae_checkpoint['model_state_dict'])
    return checkpoint, model, vae


def chunk_of(actions, first, length):
    """actions[first:first+length], padded with the last action past the end."""
    chunk = actions[first:first + length]
    if len(chunk) < length:
        chunk = torch.cat([chunk, chunk[-1:].expand(length - len(chunk), -1)])
    return chunk


@torch.no_grad()
def world_rollout(model, data, starts, horizon, K, chunk, alpha_bars, steps, label_id, generator):
    """Returns predicted latents [N, horizon, ...] and predicted states [N, horizon, obs]."""
    device = alpha_bars.device
    eps = [data.episodes[e] for e, _ in starts]
    history = torch.stack([ep['z'][s:s + K] for ep, (_, s) in zip(eps, starts)]).to(device)
    state = torch.stack([ep['proprio'][s + K - 1] for ep, (_, s) in zip(eps, starts)]).to(device)
    labels = torch.full((len(starts),), label_id, dtype=torch.long, device=device)
    frames, states = [], []
    for k in range(horizon):
        e_k = [s + K + k for _, s in starts]  # index of the frame being predicted
        past = torch.stack([ep['actions'][e - K:e - 1] for ep, e in zip(eps, e_k)]).to(device)
        actions = torch.stack([chunk_of(ep['actions'], e - 1, chunk) for ep, e in zip(eps, e_k)]).to(device)
        z, _, next_state = wam_sample(model, history.shape[:1] + history.shape[2:], actions.shape, state.shape[-1],
                                      alpha_bars, steps, 'world', labels, history, past, state,
                                      actions=actions, generator=generator)
        frames.append(z)
        states.append(next_state)
        history = torch.cat([history[:, 1:], z[:, None]], dim=1)
        state = next_state  # closed loop: the model's own state estimate
    return torch.stack(frames, dim=1), torch.stack(states, dim=1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='experiment run folder containing wam/best.pt')
    parser.add_argument('--horizon', type=int, default=50)
    parser.add_argument('--starts', type=int, nargs='+', default=[0, 10, 20])
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--checkpoint', default='best.pt', help='file in <run_dir>/wam/, e.g. last.pt')
    args = parser.parse_args()
    device = torch.device(args.device)
    checkpoint, model, vae = load(args.run_dir, device, args.checkpoint)
    config = checkpoint['config']
    # Statistics normalize the CPU-cached episodes; keep them on the CPU.
    stats = {key: tuple(v.cpu() for v in value) if isinstance(value, tuple) else value.cpu()
             for key, value in checkpoint['stats'].items()}
    settings, K, chunk = config['train'], config['model']['history_len'], config['model']['action_chunk']
    data = WAMDataset(vae, [Path(f) for f in checkpoint['val_files']], settings, K, device, action_chunk=chunk)
    latent_mean, latent_std = stats['latent']
    raw_states = [episode['proprio'].clone() for episode in data.episodes]
    for episode in data.episodes:
        episode['z'].sub_(latent_mean).div_(latent_std)
        episode['actions'].sub_(stats['action_mean']).div_(stats['action_std'])
        episode['proprio'].sub_(stats['proprio_mean']).div_(stats['proprio_std'])
    a_mean, a_std = stats['action_mean'].to(device), stats['action_std'].to(device)
    o_mean, o_std = stats['proprio_mean'].to(device), stats['proprio_std'].to(device)
    alpha_bars = torch.cumprod(1 - checkpoint['betas'].to(device), dim=0)
    steps, label_id = settings['sample_steps'], settings['label_id']
    frames = [np.load(path)[settings['camera']] for path in data.files]
    real = lambda e, i: torch.from_numpy(frames[e][i]).permute(2, 0, 1).float().div(255).to(device)
    decode = lambda z: vae.decoder(z * latent_std.to(device) + latent_mean.to(device)).clamp(0, 1)
    out_dir = args.run_dir / 'wam' / ('eval' if args.checkpoint == 'best.pt' else f'eval_{Path(args.checkpoint).stem}')
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {'run_dir': str(args.run_dir), 'checkpoint_epoch': checkpoint['epoch'], 'seed': args.seed}

    # 1. Closed-loop world-model rollout with the model's own state estimates.
    starts = [(e, s) for e in range(len(data.episodes)) for s in args.starts
              if s + K + args.horizon <= len(data.episodes[e]['z'])]
    pixel = {key: torch.zeros(args.horizon) for key in ('wam', 'copy_last')}
    state_err = {key: torch.zeros(args.horizon) for key in ('wam', 'keep_state')}
    generator = torch.Generator(device=device).manual_seed(args.seed)
    for b in range(0, len(starts), args.batch_size):
        batch = starts[b:b + args.batch_size]
        latents, states = world_rollout(model, data, batch, args.horizon, K, chunk, alpha_bars, steps, label_id, generator)
        last = torch.stack([real(e, s + K - 1) for e, s in batch])
        start_state = torch.stack([raw_states[e][s + K - 1] for e, s in batch]).to(device)
        for k in range(args.horizon):
            target = torch.stack([real(e, s + K + k) for e, s in batch])
            true_state = torch.stack([raw_states[e][s + K + k] for e, s in batch]).to(device)
            decoded = decode(latents[:, k])
            pixel['wam'][k] += ((decoded - target) ** 2).mean(dim=(1, 2, 3)).sum().cpu()
            pixel['copy_last'][k] += ((last - target) ** 2).mean(dim=(1, 2, 3)).sum().cpu()
            predicted_state = states[:, k] * o_std + o_mean
            state_err['wam'][k] += ((predicted_state - true_state) ** 2).mean(dim=1).sum().cpu()
            state_err['keep_state'][k] += ((start_state - true_state) ** 2).mean(dim=1).sum().cpu()
        if b == 0:
            examples = (latents[:4].cpu(), batch[:4])
    pixel = {key: (value / len(starts)).tolist() for key, value in pixel.items()}
    state_err = {key: (value / len(starts)).tolist() for key, value in state_err.items()}
    marks = [k for k in (1, 5, 10, 20, 30, 40, 50) if k <= args.horizon]
    report['world_rollout'] = {
        'rollouts': len(starts), 'horizon': args.horizon, 'starts': args.starts,
        'pixel_mse_per_step': pixel, 'state_mse_per_step': state_err,
        'summary': {name: {key: {k: round(curve[k - 1], 6) for k in marks} for key, curve in curves.items()}
                    for name, curves in (('pixel_mse', pixel), ('state_mse', state_err))}}
    plot(pixel, args.horizon, out_dir / 'world_rollout_pixel_mse.png',
         f'WAM closed-loop rollout, {len(starts)} rollouts ({args.run_dir.name})')
    plot(state_err, args.horizon, out_dir / 'world_rollout_state_mse.png',
         f'WAM predicted robot state, {len(starts)} rollouts ({args.run_dir.name})',
         ylabel='State MSE (raw units)')
    latents, batch = examples
    for i, (e, s) in enumerate(batch):
        rows = [[to_uint8(real(e, s + K + k - 1)) for k in marks],
                [to_uint8(decode(latents[i, k - 1:k].to(device))[0]) for k in marks]]
        Image.fromarray(np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0)).save(
            out_dir / f'world_rollout_example_{i}.png')

    # 2. Policy: action chunks on every validation window (raw units).
    totals = {key: torch.zeros(2) for key in ('policy', 'joint', 'repeat_last', 'mean_action')}
    gripper_agree = {key: 0.0 for key in ('policy', 'joint', 'repeat_last')}
    count_first, count_chunk = 0, 0.0
    labels_all = lambda n: torch.full((n,), label_id, dtype=torch.long, device=device)
    for b in range(0, len(data), args.batch_size):
        items = [data[i] for i in range(b, min(b + args.batch_size, len(data)))]
        batch = {key: torch.stack([item[key] for item in items]).to(device) for key in items[0]}
        n = len(items)
        mask = batch['action_mask'][..., None]
        truth = batch['actions'] * a_std + a_mean
        predictions = {'repeat_last': batch['past_actions'][:, -1:].expand_as(batch['actions']) * a_std + a_mean,
                       'mean_action': a_mean.expand_as(truth)}
        for mode in ('policy', 'joint'):
            generator = torch.Generator(device=device).manual_seed(args.seed)
            _, actions, _ = wam_sample(model, batch['z'].shape, batch['actions'].shape, batch['proprio'].shape[-1],
                                       alpha_bars, steps, mode, labels_all(n), batch['history'],
                                       batch['past_actions'], batch['proprio'], generator=generator)
            predictions[mode] = actions * a_std + a_mean
        for key, prediction in predictions.items():
            error = (prediction - truth) ** 2
            totals[key][0] += error[:, 0].mean(dim=1).sum().cpu()
            totals[key][1] += (error * mask).sum().cpu() / truth.shape[-1]
            if key in gripper_agree:
                gripper_agree[key] += (torch.sign(prediction[:, 0, -1]) == torch.sign(truth[:, 0, -1])).float().sum().item()
        count_first += n
        count_chunk += mask.sum().item()
    report['policy'] = {
        'windows': count_first,
        'first_action_mse': {key: round(value[0].item() / count_first, 6) for key, value in totals.items()},
        'chunk_action_mse': {key: round(value[1].item() / count_chunk, 6) for key, value in totals.items()},
        'first_action_gripper_sign_accuracy': {key: round(value / count_first, 4) for key, value in gripper_agree.items()},
    }
    (out_dir / 'eval_metrics.json').write_text(json.dumps(report, indent=2) + '\n')

    print(f'World-model rollout ({len(starts)} rollouts, predicted state fed back):')
    print(f"{'step':>5} {'pixel WAM':>10} {'copy-last':>10} {'state WAM':>10} {'keep-state':>10}")
    for k in marks:
        print(f"{k:>5} {pixel['wam'][k-1]:>10.5f} {pixel['copy_last'][k-1]:>10.5f} "
              f"{state_err['wam'][k-1]:>10.6f} {state_err['keep_state'][k-1]:>10.6f}")
    print(f'Policy on {count_first} val windows (raw action units):')
    for key in totals:
        accuracy = report['policy']['first_action_gripper_sign_accuracy'].get(key)
        print(f"  {key:>11}: first-action MSE {report['policy']['first_action_mse'][key]:.5f} | "
              f"chunk MSE {report['policy']['chunk_action_mse'][key]:.5f}"
              + (f' | gripper sign acc {accuracy:.3f}' if accuracy is not None else ''))
    print(f'Saved metrics, plots and examples to {out_dir.resolve()}')


if __name__ == '__main__':
    main()
