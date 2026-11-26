"""Train the world-action model (wam.py): joint diffusion over the next frames, the next
robot states and a chunk of future actions, conditioned on history frames, past actions,
the current state and the task instruction. Settings: the `wam` section of the config."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from PIL import Image

from utils import count_params, get_config, quat2axisangle, split_episodes, write_run_info
from vae_model import build_vae
from wam import WAMDiT, wam_sample


class WAMDataset(Dataset):
    """Episodes cached once as VAE latents; windows index into them without copies.

    A window ending at e = s + K has history z[s:e], past actions a[s:e-1], current state
    o[e-1]; its targets are frames z[e:e+F], states o[e:e+F] and actions a[e-1:e-1+A]
    (F = frame_chunk, A = action_chunk), padded past the episode end and masked in the loss.
    With start_padding, K-1 extra windows per episode begin before frame 0: missing frames
    repeat the first frame and missing past actions are pad_action. The LIBERO demos have
    their no-op actions removed, so without this a stationary start is out of distribution.
    """
    def __init__(self, vae, files, settings, history_len, frame_chunk, action_chunk, device,
                 start_padding=False, max_windows=None):
        self.history_len, self.frame_chunk, self.action_chunk = history_len, frame_chunk, action_chunk
        self.episodes, self.windows, self.files = [], [], []
        self.pad_action = self.text_table = None  # set by the trainer after normalization
        if max_windows is not None:  # quick tests: roughly enough episodes for max_windows
            files = files[:max(1, max_windows // 100)]
        episodes = []
        with ThreadPoolExecutor(16) as pool:  # files load in parallel (bounded batches); encoding uses one GPU
            for i in range(0, len(files), 32):
                batch = files[i:i + 32]
                for raw, path in zip(pool.map(lambda p: read_episode(p, settings), batch), batch):
                    episodes.append(encode_episode(raw, path, settings, vae, device))
        for path, episode in zip(files, episodes):
            transitions = len(episode['actions'])
            # No episode boundary inside the history; a terminal target is allowed.
            starts = [s for s in range(transitions - history_len + 1) if not episode['ends'][s:s + history_len - 1].any()]
            if not starts:
                continue
            index = len(self.episodes)
            self.episodes.append(episode)
            self.files.append(str(path))
            first = -(history_len - 1) if start_padding else 0
            self.windows += [(index, s) for s in range(first, 0)] + [(index, s) for s in starts]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode_index, start = self.windows[index]
        episode = self.episodes[episode_index]
        end = start + self.history_len
        actions, last = episode['actions'], len(episode['z']) - 1
        chunk = actions[end - 1:end - 1 + self.action_chunk]
        action_mask = torch.zeros(self.action_chunk)
        action_mask[:len(chunk)] = 1
        chunk = torch.cat([chunk, chunk[-1:].expand(self.action_chunk - len(chunk), -1)])
        if start >= 0:
            history, past = episode['z'][start:end], actions[start:end - 1]
        else:
            history = episode['z'][torch.arange(start, end).clamp_min(0)]
            past = actions[torch.arange(start, end - 1).clamp_min(0)].clone()
            past[:-start] = self.pad_action  # the first -start past actions precede the episode
        target = torch.arange(end, end + self.frame_chunk)
        frames, states = episode['z'][target.clamp_max(last)].float(), episode['proprio'][target.clamp_max(last)]
        history = history.float()  # latents are cached in float16
        return {'z': frames.flatten(0, 1), 'next_proprio': states, 'frame_mask': (target <= last).float(),
                'history': history, 'past_actions': past, 'proprio': episode['proprio'][end - 1],
                'actions': chunk, 'action_mask': action_mask, 'text': self.text_table[episode['prompt']]}


def latent_cache_path(path, settings):
    """Where an episode's latents are cached for the configured VAE (or None: no cache)."""
    if not settings.get('latent_cache'):
        return None
    vae_id = hashlib.sha1(str(Path(settings['vae_checkpoint']).resolve()).encode()).hexdigest()[:10]
    relative = Path(path).resolve().relative_to(Path(settings['data_dir']).resolve())
    return Path(settings['latent_cache']) / vae_id / relative.with_suffix('.npy')


def read_episode(path, settings):
    """An episode's arrays; frames only if its latents are not cached yet."""
    cache = latent_cache_path(path, settings)
    with np.load(path, allow_pickle=False) as data:
        frames = None if cache is not None and cache.exists() else data[settings['camera']]
        actions = torch.from_numpy(data['actions'].copy()).float()
        if settings['proprio_source'] == 'state':  # recorded state as is (LeRobot: joints + gripper)
            proprio = data['state']
        else:  # 'eef_pose' (LIBERO): position, axis-angle, gripper opening width
            gripper = np.abs(data['gripper_qpos']).sum(axis=-1, keepdims=True)  # fingers have opposite signs
            proprio = np.concatenate([data['eef_pos'], quat2axisangle(data['eef_quat']), gripper], axis=-1)
        proprio = torch.from_numpy(np.asarray(proprio, dtype=np.float32))
        ends = data['dones'] | data['truncated']
        prompt = str(data['prompt'])
    if len(proprio) != len(actions) + 1 or (frames is not None and len(frames) != len(proprio)):
        raise ValueError(f'{path}: need T actions and T+1 frames/states')
    if settings.get('relative_actions'):
        # Targets relative to the current state: deltas transfer across differently calibrated arms.
        actions = actions - proprio[:-1]
    return {'frames': frames, 'actions': actions, 'proprio': proprio, 'ends': ends, 'prompt': prompt}


@torch.no_grad()
def encode_episode(raw, path, settings, vae, device):
    """Replace an episode's frames by VAE mean latents (float16), reading/writing the cache."""
    cache = latent_cache_path(path, settings)
    frames = raw.pop('frames')
    if frames is None:
        raw['z'] = torch.from_numpy(np.load(cache))
        return raw
    latents = []
    for start in range(0, len(frames), 64):
        images = torch.from_numpy(frames[start:start + 64].copy()).permute(0, 3, 1, 2).float().to(device) / 255
        latents.append(vae.encoder(images)[0].half().cpu())  # the mean: deterministic
    raw['z'] = torch.cat(latents)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, raw['z'].numpy())
    return raw


def augment_history(history, settings):
    """Training-time history corruption: frame dropout, then Gaussian noise of a random level."""
    batch = len(history)
    if settings['history_dropout'] > 0:  # zero (= the mean latent) whole history frames
        dropped = torch.rand(batch, history.shape[1], 1, 1, 1, device=history.device) < settings['history_dropout']
        history = history.masked_fill(dropped, 0.0)
    level = torch.rand(batch, device=history.device) * settings['history_noise_max']
    return history + level.view(-1, 1, 1, 1, 1) * torch.randn_like(history), level


def sample_timesteps(batch, num_timesteps, settings, device, generator=None):
    """Independent observation/action timesteps, with forced world-model and policy cases."""
    t_obs = torch.randint(num_timesteps, (batch,), device=device, generator=generator)
    t_act = torch.randint(num_timesteps, (batch,), device=device, generator=generator)
    u = torch.rand(batch, device=device, generator=generator)
    world = u < settings['p_world_mode']  # clean actions: forward dynamics
    policy = (u >= settings['p_world_mode']) & (u < settings['p_world_mode'] + settings['p_policy_mode'])
    t_act = torch.where(world, torch.zeros_like(t_act), t_act)
    t_obs = torch.where(policy, torch.full_like(t_obs, num_timesteps - 1), t_obs)  # observations unseen: policy
    return t_obs, t_act


def run_epoch(model, loader, alpha_bars, device, settings, seed, optimizer=None, ema=None, ema_decay=0.0):
    """Returns mean (total, frame, action, state) v-prediction losses."""
    training = optimizer is not None
    model.train(training)
    generator = None if training else torch.Generator(device=device).manual_seed(seed)  # fixed val noise
    totals, count = torch.zeros(4), 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            B = len(batch['z'])
            t_obs, t_act = sample_timesteps(B, len(alpha_bars), settings, device, generator)
            noisy, targets = {}, {}
            for key, t in (('z', t_obs), ('next_proprio', t_obs), ('actions', t_act)):
                x0 = batch[key]
                ab = alpha_bars[t].view(-1, *([1] * (x0.dim() - 1)))
                noise = torch.randn(x0.shape, device=device, generator=generator)
                noisy[key] = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
                targets[key] = ab.sqrt() * noise - (1 - ab).sqrt() * x0  # v-prediction
            history, level = batch['history'], torch.zeros(B, device=device)
            if training:
                history, level = augment_history(history, settings)
            v_z, v_a, v_o = model(noisy['z'], noisy['actions'], noisy['next_proprio'], t_obs, t_act,
                                  batch['text'], history, batch['past_actions'], batch['proprio'], level)
            frames = batch['frame_mask']  # [B, F]: 0 past the episode end
            per_frame = lambda v, t: ((v - t) ** 2).reshape(B, frames.shape[1], -1).mean(-1)
            frame_loss = (per_frame(v_z, targets['z']) * frames).sum() / frames.sum()
            state_loss = (per_frame(v_o, targets['next_proprio']) * frames).sum() / frames.sum()
            mask = batch['action_mask'][..., None]
            action_loss = ((v_a - targets['actions']) ** 2 * mask).sum() / (mask.sum() * v_a.shape[-1])
            loss = frame_loss + settings['action_loss_weight'] * action_loss + settings['proprio_loss_weight'] * state_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite WAM loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if ema is not None:
                    with torch.no_grad():
                        for averaged, current in zip(ema.parameters(), model.parameters()):
                            averaged.lerp_(current, 1 - ema_decay)
            totals += torch.tensor([loss.item(), frame_loss.item(), action_loss.item(), state_loss.item()]) * B
            count += B
    return (totals / count).tolist()


@torch.no_grad()
def evaluate_modes(model, vae, data, alpha_bars, settings, stats, seed, writer, epoch, path, device, prefix):
    """Sample all three modes on fixed windows; log errors in raw units and a preview image."""
    indices = torch.linspace(0, len(data) - 1, min(settings['metric_windows'], len(data))).long().tolist()
    batch = {key: torch.stack([data[i][key] for i in indices]).to(device) for key in data[0]}
    frame_shape = batch['history'].shape[:1] + batch['history'].shape[2:]  # one frame [B,C,H,W]
    C = frame_shape[1]
    a_std, o_std = stats['action_std'].to(device), stats['proprio_std'].to(device)
    mask = batch['action_mask'][..., None]
    action_mse = lambda a: (((a - batch['actions']) * a_std) ** 2 * mask).sum().item() / (mask.sum().item() * a.shape[-1])
    state_mse = lambda o: (((o - batch['next_proprio']) * o_std) ** 2).mean().item()
    model.eval()
    results = {}
    for mode in ('world', 'policy', 'joint'):
        z, a, o = wam_sample(model, frame_shape, batch['actions'].shape, batch['proprio'].shape[-1], alpha_bars,
                             settings['sample_steps'], mode, batch['text'], batch['history'], batch['past_actions'],
                             batch['proprio'], actions=batch['actions'],
                             generator=torch.Generator(device=device).manual_seed(seed))
        if a is not None:
            results[f'action_mse_raw/{mode}'] = action_mse(a)
        if o is not None:
            results[f'next_proprio_mse_raw/{mode}'] = state_mse(o)
        if z is not None:
            results[f'latent_mse/{mode}'] = F.mse_loss(z, batch['z']).item()
        if mode == 'world':
            world_frames = z
    # Baselines: repeat the last past action; keep the current state; copy the last frame.
    results['action_mse_raw/repeat_last'] = action_mse(batch['past_actions'][:, -1:].expand_as(batch['actions']))
    results['next_proprio_mse_raw/keep_current'] = state_mse(batch['proprio'][:, None].expand_as(batch['next_proprio']))
    results['latent_mse/copy_last'] = F.mse_loss(batch['history'][:, -1], batch['z'][:, :C]).item()
    for name, value in results.items():
        writer.add_scalar(f'{prefix}/{name}', value, epoch)
    mean, std = [value.to(device) for value in stats['latent']]
    decode = lambda z: vae.decoder(z[:4, :C] * std + mean).clamp(0, 1)
    rows = zip(decode(batch['history'][:, -1]), decode(batch['z']), decode(world_frames))  # last | target | prediction
    grid = torch.cat([torch.cat(row, dim=2) for row in rows], dim=1).cpu()
    writer.add_image(f'{prefix}/last_target_world_prediction', grid, epoch)
    Image.fromarray((grid.permute(1, 2, 0) * 255).round().byte().numpy()).save(path)
    return results


def split_files(settings, seed):
    """Whole test tasks are held out; every other task (folder) is split by episode."""
    tasks = {}
    for path in sorted(Path(settings['data_dir']).rglob('episode_*.npz')):
        tasks.setdefault(path.parent, []).append(path)
    test_tasks = set(settings['test_tasks'] or [])
    unknown = test_tasks - {task.name for task in tasks}
    if unknown:
        raise SystemExit(f'Unknown test_tasks: {sorted(unknown)}')
    train, val, test = [], [], []
    for task, files in sorted(tasks.items()):
        if task.name in test_tasks:
            test += files
        else:
            task_train, task_val = split_episodes(files, settings['val_fraction'], seed)
            train, val = train + task_train, val + task_val
    return train, val, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', help='cpu, cuda, etc.; auto-detected by default')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--max-batches', type=int, help='use at most ~N batches of windows per split (quick test)')
    args = parser.parse_args()
    config = get_config(args.config)['wam']
    settings, model_config, diffusion = config['train'], config['model'], config['diffusion']
    epochs = args.epochs or settings['epochs']
    seed = settings['seed']
    torch.manual_seed(seed)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    vae_checkpoint = torch.load(settings['vae_checkpoint'], map_location='cpu', weights_only=True)
    vae = build_vae(vae_checkpoint['config']['model']).to(device).eval().requires_grad_(False)
    vae.load_state_dict(vae_checkpoint['model_state_dict'])

    train_files, val_files, test_files = split_files(settings, seed)
    instructions = torch.load(settings['instruction_embeddings'], weights_only=False)['embeddings']
    model_config['text_dim'] = next(iter(instructions.values())).shape[0]
    max_windows = args.max_batches * settings['batch_size'] if args.max_batches else None
    shape = (model_config['history_len'], model_config['frame_chunk'], model_config['action_chunk'])
    make = lambda files: WAMDataset(vae, files, settings, *shape, device, settings['start_padding'], max_windows)
    print(f'Encoding episodes on {device} with the frozen VAE...', flush=True)
    train_data, val_data = make(train_files), make(val_files)
    test_data = make(test_files) if test_files else None
    datasets = [data for data in (train_data, val_data, test_data) if data is not None]

    # Normalization from training data only, kept in the checkpoint for sampling/evaluation:
    # one global mean/std for latents; per dimension for actions and states (std floor 0.01
    # so a dimension that barely varies in training cannot blow up unseen data); instruction
    # embeddings centered on the training tasks' mean (raw cosine between tasks is 0.8-0.99).
    # Latent mean/std accumulated in float64 per episode (the float16 cache can be large).
    count = sum(e['z'].numel() for e in train_data.episodes)
    mean = sum(e['z'].double().sum() for e in train_data.episodes) / count
    std = (sum(((e['z'].double() - mean) ** 2).sum() for e in train_data.episodes) / count).sqrt()
    actions = torch.cat([e['actions'] for e in train_data.episodes])
    states = torch.cat([e['proprio'] for e in train_data.episodes])
    train_text = torch.stack([instructions[p] for p in sorted({e['prompt'] for e in train_data.episodes})])
    stats = {'latent': (mean.float(), std.float().clamp_min(1e-6)),
             'action_mean': actions.mean(0), 'action_std': actions.std(0, unbiased=False).clamp_min(1e-2),
             'proprio_mean': states.mean(0), 'proprio_std': states.std(0, unbiased=False).clamp_min(1e-2),
             'text_mean': train_text.mean(0), 'instructions': instructions}
    stats['text_scale'] = (train_text - stats['text_mean']).std().clamp_min(1e-6)
    del actions, states
    init = torch.load(settings['init_checkpoint'], map_location='cpu', weights_only=False) if settings['init_checkpoint'] else None
    if init and settings.get('keep_init_stats'):
        # Fine-tune: normalize as the pretrained model did; only the instruction table is this data's.
        stats = {**init['stats'], 'instructions': instructions}
    text_table = {p: (e - stats['text_mean']) / stats['text_scale'] for p, e in instructions.items()}
    pad_action = (torch.tensor(settings['pad_action'], dtype=torch.float32) - stats['action_mean']) / stats['action_std']
    for data in datasets:
        missing = {e['prompt'] for e in data.episodes} - text_table.keys()
        if missing:
            raise SystemExit(f'No instruction embedding for {sorted(missing)}; run embed_instructions.py')
        data.text_table, data.pad_action = text_table, pad_action
        for e in data.episodes:
            e['z'].sub_(stats['latent'][0]).div_(stats['latent'][1])
            e['actions'].sub_(stats['action_mean']).div_(stats['action_std'])
            e['proprio'].sub_(stats['proprio_mean']).div_(stats['proprio_std'])
    loader = lambda data, shuffle=False: DataLoader(data, batch_size=settings['batch_size'], shuffle=shuffle)
    train_loader, val_loader = loader(train_data, True), loader(val_data)
    test_loader = loader(test_data) if test_data else None
    print(f'Episodes train/val/test: {len(train_data.files)}/{len(val_data.files)}/{len(test_files)} | '
          f'windows: {len(train_data)}/{len(val_data)}/{len(test_data) if test_data else 0}', flush=True)

    model = WAMDiT.from_config(model_config).to(device)
    if init:  # fine-tune: raw weights train, the EMA continues from the checkpoint's sampling weights
        model.load_state_dict(init['raw_model_state_dict'] or init['model_state_dict'])
        print(f"Initialized from {settings['init_checkpoint']} (epoch {init['epoch']})", flush=True)
    ema_decay = settings['ema_decay']
    ema = copy.deepcopy(model).eval().requires_grad_(False) if ema_decay > 0 else None
    if ema is not None and init:
        ema.load_state_dict(init['model_state_dict'])
    eval_model = ema if ema is not None else model
    params = {'wam': count_params(model), 'vae_frozen': count_params(vae)}
    print(f"WAM params: {params['wam']['total']:,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    betas = torch.linspace(diffusion['beta_start'], diffusion['beta_end'], diffusion['num_timesteps'], device=device)
    alpha_bars = torch.cumprod(1 - betas, dim=0)
    output_dir = args.output_dir or Path(settings['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_metric, started = float('inf'), time.time()
    names = ('total', 'frame', 'action', 'proprio')
    with SummaryWriter(str(output_dir / 'tensorboard' / datetime.now().strftime('%Y%m%d-%H%M%S'))) as writer:
        write_run_info(output_dir, args.config, params, writer)
        for epoch in range(1, epochs + 1):
            losses = {'train': run_epoch(model, train_loader, alpha_bars, device, settings, seed, optimizer, ema, ema_decay),
                      'val': run_epoch(eval_model, val_loader, alpha_bars, device, settings, seed)}
            if test_loader:
                losses['test'] = run_epoch(eval_model, test_loader, alpha_bars, device, settings, seed)
            for split, values in losses.items():
                for name, value in zip(names, values):
                    writer.add_scalar(f'v_mse_{name}/{split}', value, epoch)
            message = f'Epoch {epoch}/{epochs} | ' + ' | '.join(
                f'{split} ' + ' '.join(f'{n}={v:.4f}' for n, v in zip(names, values)) for split, values in losses.items())
            results = None
            if epoch % settings['preview_every'] == 0 or epoch == epochs:
                results = evaluate_modes(eval_model, vae, val_data, alpha_bars, settings, stats, seed, writer, epoch,
                                         output_dir / 'predictions_val.png', device, 'eval_val')
                message += f" | val policy action MSE {results['action_mse_raw/policy']:.5f}"
                if test_data:
                    test_results = evaluate_modes(eval_model, vae, test_data, alpha_bars, settings, stats, seed, writer,
                                                  epoch, output_dir / 'predictions_test.png', device, 'eval_test')
                    message += f" | test {test_results['action_mse_raw/policy']:.5f}"
            print(message, flush=True)
            checkpoint = {
                'epoch': epoch, 'config': config, 'model_state_dict': eval_model.state_dict(),
                'raw_model_state_dict': model.state_dict() if ema is not None else None,
                'optimizer_state_dict': optimizer.state_dict(), 'stats': stats, 'betas': betas.cpu(),
                'vae_checkpoint': str(Path(settings['vae_checkpoint']).resolve()),
                'train_files': train_data.files, 'val_files': val_data.files, 'test_files': test_files,
                'test_tasks': sorted(settings['test_tasks'] or []), 'params': params,
            }
            torch.save(checkpoint, output_dir / 'last.pt')
            if settings['save_every'] and epoch % settings['save_every'] == 0:  # small EMA-only snapshot
                torch.save({k: v for k, v in checkpoint.items() if k not in ('optimizer_state_dict', 'raw_model_state_dict')},
                           output_dir / f'epoch_{epoch:03d}.pt')
            # best.pt by sampled policy error: the action v-loss can overfit while samples improve.
            if results and results['action_mse_raw/policy'] < best_metric:
                best_metric = results['action_mse_raw/policy']
                torch.save({**checkpoint, 'best_metric': best_metric}, output_dir / 'best.pt')
            writer.flush()
            if settings['max_hours'] and (time.time() - started) / 3600 >= settings['max_hours']:
                print(f"Stopping after epoch {epoch}: reached the {settings['max_hours']} h budget", flush=True)
                break
    print(f'Saved checkpoints and TensorBoard logs to {output_dir.resolve()}')


if __name__ == '__main__':
    main()
