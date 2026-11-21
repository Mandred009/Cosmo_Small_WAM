"""Train next-frame diffusion conditioned on clean history, actions and robot state."""

import argparse
import copy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from PIL import Image

from diffusion import ddim_sample

from wm_model import LatentDiT
from utils import get_config, quat2axisangle, count_params, write_run_info, split_episodes
from vae_model import build_vae


class WorldModelDataset(Dataset):
    """Cache each episode once and index windows without copying their histories."""
    def __init__(self, vae, files, settings, history_len, device, max_windows=None):
        self.history_len = history_len
        self.episodes, self.windows = [], []
        self.files = []
        for path in files:
            remaining = None if max_windows is None else max_windows - len(self.windows)
            if remaining is not None and remaining <= 0:
                break
            with np.load(path, allow_pickle=False) as data:
                transitions = len(data['actions'])
                if transitions < history_len:
                    continue
                # N windows require N + history_len observations.
                if remaining is not None:
                    transitions = min(transitions, remaining + history_len - 1)
                frames = data[settings['camera']][:transitions + 1]
                actions = torch.from_numpy(data['actions'][:transitions].copy()).float()
                if settings['proprio_source'] == 'state':  # recorded state as is (LeRobot: joints + gripper)
                    proprio = torch.from_numpy(data['state'][:transitions + 1].copy()).float()
                else:
                    if settings['proprio_source'] == 'joint_pos':
                        arm = data['joint_pos'][:transitions + 1]
                    else:  # eef_pose: position + axis-angle, as in the openpi LIBERO state.
                        arm = np.concatenate([data['eef_pos'][:transitions + 1],
                                              quat2axisangle(data['eef_quat'][:transitions + 1])], axis=-1)
                    # Finger joints have opposite signs; their signed mean cancels.
                    gripper = np.abs(data['gripper_qpos'][:transitions + 1]).sum(axis=-1, keepdims=True)
                    proprio = torch.from_numpy(np.concatenate([arm, gripper], axis=-1)).float()
                if settings.get('relative_actions'):
                    # Joint targets relative to the current state: deltas transfer across arms
                    # whose calibrations differ.
                    actions = actions - proprio[:transitions]
                ends = data['dones'][:transitions] | data['truncated'][:transitions]
            if len(frames) != transitions + 1 or len(proprio) != len(frames):
                raise ValueError(f'{path}: need T actions and T+1 observations/states')
            # A terminal target is allowed; no boundary may occur inside history.
            starts = [s for s in range(transitions - history_len + 1)
                      if not ends[s:s + history_len - 1].any()]
            if not starts:
                continue
            latents = []
            with torch.no_grad():
                for start in range(0, len(frames), settings['batch_size']):
                    images = torch.from_numpy(frames[start:start + settings['batch_size']].copy())
                    images = images.permute(0, 3, 1, 2).float().to(device) / 255
                    mean, _, sample = vae.encoder(images)
                    # The mean is deterministic; samples add noise in every inactive latent channel.
                    latents.append((mean if settings['latent_source'] == 'mean' else sample).cpu())
            episode_index = len(self.episodes)
            self.episodes.append({'z': torch.cat(latents), 'actions': actions, 'proprio': proprio})
            self.files.append(str(path))
            self.windows.extend((episode_index, s) for s in starts)
        if not self.windows:
            raise ValueError(f'No valid windows: collect episodes with at least {history_len} transitions')

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode_index, start = self.windows[index]
        episode = self.episodes[episode_index]
        end = start + self.history_len
        # actions[end-1] is the proposed action from the current to target frame.
        return (episode['z'][end], episode['z'][start:end],
                episode['actions'][start:end], episode['proprio'][end - 1])


def noise_history(history, level, generator=None):
    """Add Gaussian noise with a per-sample std `level` [B] to normalized history latents."""
    noise = torch.randn(history.shape, device=history.device, generator=generator)
    return history + level.view(-1, 1, 1, 1, 1) * noise


def augment_history(history, settings):
    """Training-time history corruption; returns the history and its noise level."""
    batch = len(history)
    if settings.get('history_dropout', 0) > 0:
        # Replace whole history frames with zeros (the mean latent) independently.
        dropped = torch.rand(batch, history.shape[1], 1, 1, 1, device=history.device) < settings['history_dropout']
        history = history.masked_fill(dropped, 0.0)
    level = torch.zeros(batch, device=history.device)
    if settings.get('history_noise_max', 0) > 0:
        level = torch.rand(batch, device=history.device) * settings['history_noise_max']
        history = noise_history(history, level)
    return history, level


def run_epoch(model, loader, alpha_bars, device, label_id, seed, optimizer=None, ema=None, ema_decay=0.0,
              settings=None, prediction_type='epsilon'):
    training = optimizer is not None
    model.train(training)
    # Use the same validation noise/timesteps each epoch for comparable losses.
    generator = None if training else torch.Generator(device=device).manual_seed(seed)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for z0, history, actions, proprio in loader:
            z0, history, actions, proprio = [
                value.to(device) for value in (z0, history, actions, proprio)]
            batch = len(z0)
            t = torch.randint(len(alpha_bars), (batch,), device=device, generator=generator)
            noise = torch.randn(z0.shape, device=device, generator=generator)
            alpha_bar = alpha_bars[t].view(batch, 1, 1, 1)
            zt = alpha_bar.sqrt() * z0 + (1 - alpha_bar).sqrt() * noise
            labels = torch.full((batch,), label_id, dtype=torch.long, device=device)
            # Training may corrupt the history (noise/dropout); validation keeps it clean.
            level = torch.zeros(batch, device=device)
            if training and settings is not None:
                history, level = augment_history(history, settings)
            prediction = model(zt, t, labels, history, actions, proprio, level)
            # epsilon: predict the noise; v: predict sqrt(a)*noise - sqrt(1-a)*z0.
            target = noise if prediction_type == 'epsilon' else alpha_bar.sqrt() * noise - (1 - alpha_bar).sqrt() * z0
            loss = F.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite diffusion loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if ema is not None:
                    with torch.no_grad():
                        for averaged, current in zip(ema.parameters(), model.parameters()):
                            averaged.lerp_(current, 1 - ema_decay)
            total += loss.item() * batch
            count += batch
    return total / count


def log_predictions(model, vae, data, alpha_bars, settings, latent_stats, seed, writer, tag, epoch, path,
                    prediction_type='epsilon'):
    """Sample next frames for fixed windows; each row is decoded history | target | prediction."""
    device = alpha_bars.device
    indices = torch.linspace(0, len(data) - 1, min(settings['preview_samples'], len(data))).long().tolist()
    z0, history, actions, proprio = [torch.stack(v).to(device) for v in zip(*(data[i] for i in indices))]
    labels = torch.full((len(z0),), settings['label_id'], dtype=torch.long, device=device)
    model.eval()
    # A fixed seed keeps the starting noise identical across epochs.
    generator = torch.Generator(device=device).manual_seed(seed)
    # Use the inference-time history noise, as a rollout would.
    level = torch.full((len(z0),), settings.get('history_noise_infer', 0.0), device=device)
    history_in = noise_history(history, level, generator) if level.any() else history
    predicted = ddim_sample(model, z0.shape, alpha_bars, settings['sample_steps'], generator,
                            prediction_type=prediction_type, l=labels, h=history_in, a=actions, o=proprio, hn=level)
    mean, std = [value.to(device) for value in latent_stats]
    with torch.no_grad():
        frames = [vae.decoder(z * std + mean).clamp(0, 1)
                  for z in [*history.unbind(1), z0, predicted]]
    target, prediction, last = frames[-2], frames[-1], frames[-3]
    # Copying the last history frame is the no-motion baseline the model must beat.
    writer.add_scalar(f'preview_pixel_mse/{tag}', F.mse_loss(prediction, target).item(), epoch)
    writer.add_scalar(f'preview_pixel_mse_copy_last/{tag}', F.mse_loss(last, target).item(), epoch)
    grid = torch.cat([torch.cat(row, dim=2) for row in zip(*frames)], dim=1).cpu()
    writer.add_image(f'{tag}/history_target_prediction', grid, epoch)
    Image.fromarray((grid.permute(1, 2, 0) * 255).round().byte().numpy()).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', help='cpu, cuda, etc.; auto-detected by default')
    parser.add_argument('--vae-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--max-batches', type=int, help='use at most N batches of windows per split for a quick test')
    args = parser.parse_args()
    full_config = get_config(args.config)
    base, wm = full_config['dit'], full_config['wam']
    # Reuse DiT defaults; world-model settings can override diffusion/training.
    config = {
        'model': {**base['model'], 'history_len': wm['model']['history_size'],
                  'no_actions': wm['model']['no_actions'], 'obs_len': wm['model']['proprio_obs_len'],
                  'time_embedding': wm['model'].get('time_embedding', 'learned'),
                  'history_noise': wm.get('train', {}).get('history_noise_max', 0) > 0},
        'diffusion': {**base['diffusion'], **wm.get('diffusion', {})},
        'train': {**base['train'], 'output_dir': 'runs/wm', **wm.get('train', {}),
                  'proprio_source': wm['model'].get('proprio_source', 'joint_pos')},
    }
    settings, diffusion = config['train'], config['diffusion']
    prediction_type = diffusion['prediction_type']
    loss_name = 'noise_mse' if prediction_type == 'epsilon' else 'v_mse'
    epochs = args.epochs if args.epochs is not None else settings['epochs']
    if epochs <= 0 or settings['batch_size'] <= 0 or (args.max_batches is not None and args.max_batches <= 0):
        parser.error('epochs, batch_size and max-batches must be positive')
    if settings['optimizer'] != 'AdamW' or not settings['freeze_vae']:
        parser.error('This script uses AdamW and a frozen VAE')
    if diffusion['noise_schedule'] != 'linear' or diffusion['prediction_type'] not in ('epsilon', 'v'):
        parser.error('This script supports linear noise schedules and epsilon or v prediction')
    if not 0 < diffusion['beta_start'] < diffusion['beta_end'] < 1:
        parser.error('Noise schedule must satisfy 0 < beta_start < beta_end < 1')
    if not 0 <= settings['label_id'] < config['model']['num_labels']:
        parser.error('label_id must be within the model label table')
    if not 0 <= settings.get('history_dropout', 0) < 1 or settings.get('history_noise_max', 0) < 0 \
            or settings.get('history_noise_infer', 0) < 0:
        parser.error('history_dropout must be in [0, 1); history noise levels must be >= 0')
    if not 0 <= settings['ema_decay'] < 1:
        parser.error('ema_decay must be in [0, 1); 0 disables EMA')
    if settings['latent_source'] not in ('sample', 'mean'):
        parser.error('latent_source must be sample or mean')
    if settings['proprio_source'] not in ('joint_pos', 'eef_pose', 'state'):
        parser.error('proprio_source must be joint_pos or eef_pose')
    if settings['sample_steps'] <= 0 or settings['preview_samples'] <= 0 or settings['preview_every'] <= 0:
        parser.error('sample_steps, preview_samples and preview_every must be positive')
    if config['model']['history_len'] <= 0:
        parser.error('history_size must be positive')
    seed = settings['seed']
    torch.manual_seed(seed)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    vae_path = args.vae_checkpoint or Path(settings['vae_checkpoint'])
    checkpoint = torch.load(vae_path, map_location='cpu', weights_only=True)
    if checkpoint['model_state_dict']['encoder.mean.weight'].ndim != 4:
        parser.error('VAE checkpoint uses the old vector bottleneck. Train a spatial VAE first with train_vae.py.')
    vae_config = checkpoint['config']['model']
    vae = build_vae(vae_config).to(device)
    vae.load_state_dict(checkpoint['model_state_dict'])
    vae.eval().requires_grad_(False)
    del checkpoint

    # Split episodes before encoding, matching the VAE training split settings.
    files = sorted(Path(settings['data_dir']).rglob('episode_*.npz'))
    if len(files) < 2 or not 0 < settings['val_fraction'] < 1:
        parser.error('Need at least two episodes and val_fraction between 0 and 1')
    train_files, val_files = split_episodes(files, settings['val_fraction'], seed)
    print(f'Encoding episode histories on {device} with frozen VAE...', flush=True)
    max_windows = None if args.max_batches is None else args.max_batches * settings['batch_size']
    history_len = config['model']['history_len']
    train_data = WorldModelDataset(vae, train_files, settings, history_len, device, max_windows)
    val_data = WorldModelDataset(vae, val_files, settings, history_len, device, max_windows)
    channels, height, width = train_data.episodes[0]['z'].shape[1:]
    model_config = config['model']
    p = model_config['patch_size']
    if channels != model_config['in_channels_z'] or height % p or width % p:
        parser.error('VAE latent channels/grid do not match DiT settings')
    if (height // p) * (width // p) != model_config['seq_len']:
        parser.error('Latent patch count must match model.seq_len; both splits need matching image sizes')
    for episode in train_data.episodes + val_data.episodes:
        if episode['z'].shape[1:] != (channels, height, width):
            parser.error('All episodes must have the same latent grid shape')
        if episode['actions'].shape[1:] != (model_config['no_actions'],):
            parser.error('no_actions must match the saved action dimension')
        if episode['proprio'].shape[1:] != (model_config['obs_len'],):
            parser.error('proprio_obs_len must match the arm state plus gripper width '
                         '(8 for Panda joint_pos, 7 for eef_pose)')

    # Fit one global mean/std on training latents only; reuse for validation/sampling.
    latent_mean, latent_std = torch.tensor(0.0), torch.tensor(1.0)
    if settings['normalize_latents']:
        # Count each cached training frame once, even when windows overlap.
        values = torch.cat([episode['z'].flatten() for episode in train_data.episodes])
        latent_mean = values.mean()
        latent_std = values.std(unbiased=False).clamp_min(1e-6)
        del values
    for episode in train_data.episodes + val_data.episodes:
        episode['z'].sub_(latent_mean).div_(latent_std)
    train_loader = DataLoader(train_data, batch_size=settings['batch_size'], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=settings['batch_size'])
    print(f'Windows: train={len(train_data)}, val={len(val_data)}; history={history_len}; latent={(channels, height, width)}', flush=True)

    model = LatentDiT(**model_config).to(device)
    # EMA weights are used for validation, previews and saved checkpoints; raw weights train.
    ema_decay = settings['ema_decay']
    ema = copy.deepcopy(model).eval().requires_grad_(False) if ema_decay > 0 else None
    eval_model = ema if ema is not None else model
    params = {'world_model': count_params(model), 'vae_frozen': count_params(vae)}
    print(f"World model params: {params['world_model']}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    betas = torch.linspace(diffusion['beta_start'], diffusion['beta_end'],
                           model_config['num_timesteps'], device=device)
    alpha_bars = torch.cumprod(1 - betas, dim=0)
    output_dir = args.output_dir or Path(settings['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'tensorboard' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    best_loss = float('inf')
    with SummaryWriter(str(log_dir)) as writer:
        write_run_info(output_dir, args.config, params, writer)
        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(model, train_loader, alpha_bars, device, settings['label_id'], seed,
                                   optimizer, ema, ema_decay, settings, prediction_type)
            val_loss = run_epoch(eval_model, val_loader, alpha_bars, device, settings['label_id'], seed,
                                 prediction_type=prediction_type)
            message = f'Epoch {epoch}/{epochs} | train {loss_name}={train_loss:.5f} | val {loss_name}={val_loss:.5f}'
            writer.add_scalar(f'{loss_name}/train', train_loss, epoch)
            writer.add_scalar(f'{loss_name}/val', val_loss, epoch)
            if ema is not None:
                # The same validation pass on the raw weights shows what EMA adds.
                raw_val_loss = run_epoch(model, val_loader, alpha_bars, device, settings['label_id'], seed,
                                         prediction_type=prediction_type)
                writer.add_scalar(f'{loss_name}/val_raw', raw_val_loss, epoch)
                message += f' (EMA; raw {raw_val_loss:.5f})'
            print(message, flush=True)
            writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)
            checkpoint = {
                # model_state_dict holds the weights to sample with (EMA when enabled).
                'epoch': epoch, 'config': config, 'model_state_dict': eval_model.state_dict(),
                'raw_model_state_dict': model.state_dict() if ema is not None else None,
                'ema_decay': ema_decay,
                'optimizer_state_dict': optimizer.state_dict(), 'val_loss': val_loss,
                'vae_checkpoint': str(vae_path.resolve()), 'vae_config': vae_config,
                'latent_mean': latent_mean, 'latent_std': latent_std,
                'latent_source': f"posterior_{settings['latent_source']}", 'betas': betas.cpu(),
                'train_files': train_data.files, 'val_files': val_data.files,
                'proprio_fields': (['joint_pos'] if settings['proprio_source'] == 'joint_pos'
                                   else ['eef_pos', 'axisangle(eef_quat)']) + ['sum(abs(gripper_qpos))'],
                'window_alignment': 'history=z[s:s+K], target=z[s+K], actions=a[s:s+K], proprio=o[s+K-1]',
                'max_batches': args.max_batches, 'params': params,
            }
            torch.save(checkpoint, output_dir / 'last.pt')
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(checkpoint, output_dir / 'best.pt')
            if epoch % settings['preview_every'] == 0 or epoch == epochs:
                for tag, data in (('train', train_data), ('val', val_data)):
                    log_predictions(eval_model, vae, data, alpha_bars, settings, (latent_mean, latent_std),
                                    seed, writer, tag, epoch, output_dir / f'predictions_{tag}.png', prediction_type)
            writer.flush()
    print(f'Saved checkpoints and TensorBoard logs to {output_dir.resolve()}')


if __name__ == '__main__':
    main()
