"""Train the world-action model (wam.py): joint diffusion over the next frame latent, the
next proprioceptive state and a chunk of future actions, conditioned on history frames,
past actions and the current state. Settings come from the `wam` section of the config
(world-model settings, plus the WAM keys) with DiT/diffusion defaults from `dit`."""

import argparse
import copy
from datetime import datetime
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from PIL import Image

from train_wm import WorldModelDataset, augment_history
from utils import get_config, count_params, write_run_info, split_episodes
from vae_model import build_vae
from wam import WAMDiT, wam_sample


class WAMDataset(WorldModelDataset):
    """World-model windows plus WAM targets. For history frames z[s:e] (e = s + K):
    target frame z[e], past actions a[s:e-1], current state o[e-1], next state o[e] and the
    action chunk a[e-1 : e-1+chunk], padded with the last action past the episode end."""
    def __init__(self, *args, action_chunk=8, play=False, start_padding=False, **kwargs):
        super().__init__(*args, **kwargs)
        # Start padding: K-1 extra windows per episode whose history begins before frame 0,
        # filled with copies of the first frame and no-op past actions (pad_action). The
        # demos have their no-op actions filtered out, so without this a stationary start,
        # as every simulator evaluation has, is out of distribution.
        if start_padding:
            for episode_index in range(len(self.episodes)):
                self.windows.extend((episode_index, s) for s in range(-(self.history_len - 1), 0))
        self.pad_action = None  # normalized no-op action, set by the trainer
        self.self_forcing = False  # set by the trainer for the training split
        self.frame_chunk = 1  # frames predicted per step, set by the trainer
        self.action_chunk = action_chunk
        # Play data (random actions) trains only the world-model outputs: its actions are
        # inputs (clean), its action loss is masked, and it gets the neutral instruction.
        self.play = play
        # Each episode's instruction; text_table (prompt -> normalized embedding) is set
        # by the trainer when the model is conditioned on language.
        for episode, path in zip(self.episodes, self.files):
            with np.load(path, allow_pickle=False) as data:
                episode['prompt'] = str(data['prompt'])
        self.text_table = None

    def _window(self, episode, start):
        """Inputs and targets for history frames start..start+K-1 (start may be negative: padded)."""
        end = start + self.history_len
        actions = episode['actions']
        chunk = actions[end - 1:end - 1 + self.action_chunk]
        mask = torch.zeros(self.action_chunk)
        mask[:len(chunk)] = 1
        if len(chunk) < self.action_chunk:
            chunk = torch.cat([chunk, chunk[-1:].expand(self.action_chunk - len(chunk), -1)])
        if start >= 0:
            history, past = episode['z'][start:end], actions[start:end - 1]
        else:
            history = episode['z'][torch.arange(start, end).clamp_min(0)]
            past = actions[torch.arange(start, end - 1).clamp_min(0)].clone()
            past[:-start] = self.pad_action  # the first -start past actions precede the episode
        # Targets: the next F frames and states (F = frame_chunk), padded with the last
        # frame past the episode end and masked out of the loss.
        F, last = self.frame_chunk, len(episode['z']) - 1
        target = torch.arange(end, end + F).clamp_max(last)
        frames, states = episode['z'][target], episode['proprio'][target]
        if F == 1:
            frames, states = frames[0], states[0]
        else:
            frames = frames.flatten(0, 1)  # [F*C, H, W]
        return {'z': frames, 'history': history,
                'past_actions': past, 'proprio': episode['proprio'][end - 1],
                'next_proprio': states, 'actions': chunk, 'action_mask': mask,
                'frame_mask': (torch.arange(end, end + F) <= last).float()}

    def __getitem__(self, index):
        episode_index, start = self.windows[index]
        episode = self.episodes[episode_index]
        item = self._window(episode, start)
        if self.self_forcing:
            # The window one step earlier, from which the trainer regenerates the most recent
            # history frame (and current state) with the model itself.
            ok = start - 1 >= -(self.history_len - 1)
            prev = self._window(episode, start - 1 if ok else start)
            item.update({'prev_history': prev['history'], 'prev_past_actions': prev['past_actions'],
                         'prev_proprio': prev['proprio'], 'prev_actions': prev['actions'],
                         'self_forcing_ok': torch.tensor(float(ok))})
        if self.text_table is not None:
            text = self.text_table[episode['prompt']]
            item['text'] = torch.zeros_like(text) if self.play else text  # 0 = mean instruction
        if self.play:
            item['action_mask'] = torch.zeros_like(mask)
        item['play'] = torch.tensor(float(self.play))
        return item


def task_condition(batch, settings, device):
    """Instruction embeddings when the batch has them, else the configured task ID."""
    if 'text' in batch:
        return batch['text']
    return torch.full((len(batch['z']),), settings['label_id'], dtype=torch.long, device=device)


def sample_timesteps(batch, num_timesteps, settings, device, generator=None, play=None):
    """Independent observation/action timesteps, with forced world-model and policy cases."""
    t_obs = torch.randint(num_timesteps, (batch,), device=device, generator=generator)
    t_act = torch.randint(num_timesteps, (batch,), device=device, generator=generator)
    u = torch.rand(batch, device=device, generator=generator)
    world = u < settings['p_world_mode']  # actions clean: forward dynamics
    policy = (u >= settings['p_world_mode']) & (u < settings['p_world_mode'] + settings['p_policy_mode'])
    if play is not None:
        world = world | (play > 0)  # play windows: always clean actions (world-model mode)
        policy = policy & (play == 0)
    t_act = torch.where(world, torch.zeros_like(t_act), t_act)
    t_obs = torch.where(policy, torch.full_like(t_obs, num_timesteps - 1), t_obs)
    return t_obs, t_act


def run_epoch(model, loader, alpha_bars, device, settings, seed, optimizer=None, ema=None, ema_decay=0.0):
    """Returns mean (total, frame, action, proprio) v-prediction losses."""
    training = optimizer is not None
    model.train(training)
    generator = None if training else torch.Generator(device=device).manual_seed(seed)
    totals, count = torch.zeros(4), 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            B = len(batch['z'])
            t_obs, t_act = sample_timesteps(B, len(alpha_bars), settings, device, generator, batch.get('play'))
            noisy, targets = {}, {}
            for key, t in (('z', t_obs), ('next_proprio', t_obs), ('actions', t_act)):
                x0 = batch[key]
                ab = alpha_bars[t].view(-1, *([1] * (x0.dim() - 1)))
                noise = torch.randn(x0.shape, device=device, generator=generator)
                noisy[key] = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
                targets[key] = ab.sqrt() * noise - (1 - ab).sqrt() * x0  # v-prediction
            history, proprio, level = batch['history'], batch['proprio'], torch.zeros(B, device=device)
            labels = task_condition(batch, settings, device)
            if training and settings.get('self_forcing_prob', 0) > 0:
                # Self-forcing: for some samples the most recent history frame and the current
                # state are the model's own prediction from the window one step earlier, so it
                # learns to continue from its imperfect outputs as it must in a dream.
                rows = ((torch.rand(B, device=device) < settings['self_forcing_prob'])
                        & (batch['self_forcing_ok'] > 0)).nonzero().squeeze(1)
                if len(rows):
                    with torch.no_grad():
                        z_hat, _, o_hat = wam_sample(
                            model, batch['z'][rows].shape, batch['actions'][rows].shape, proprio.shape[-1],
                            alpha_bars, settings['self_forcing_steps'], 'world', labels[rows],
                            batch['prev_history'][rows], batch['prev_past_actions'][rows],
                            batch['prev_proprio'][rows], actions=batch['prev_actions'][rows])
                    history, proprio = history.clone(), proprio.clone()
                    history[rows, -1], proprio[rows] = z_hat, o_hat
            if training:
                history, level = augment_history(history, settings)
            v_z, v_a, v_o = model(noisy['z'], noisy['actions'], noisy['next_proprio'], t_obs, t_act,
                                  labels, history, batch['past_actions'], proprio, level)
            frames = batch['frame_mask']  # [B, F]: 0 for padding past the episode end
            per_frame = lambda v, t: ((v - t) ** 2).reshape(B, frames.shape[1], -1).mean(-1)
            frame_loss = (per_frame(v_z, targets['z']) * frames).sum() / frames.sum()
            mask = batch['action_mask'][..., None]
            action_loss = ((v_a - targets['actions']) ** 2 * mask).sum() / (mask.sum().clamp_min(1) * v_a.shape[-1])
            proprio_loss = (per_frame(v_o, targets['next_proprio']) * frames).sum() / frames.sum()
            loss = (frame_loss + settings['action_loss_weight'] * action_loss
                    + settings['proprio_loss_weight'] * proprio_loss)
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
            totals += torch.tensor([loss.item(), frame_loss.item(), action_loss.item(), proprio_loss.item()]) * B
            count += B
    return (totals / count).tolist()


@torch.no_grad()
def evaluate_modes(model, vae, data, alpha_bars, settings, stats, seed, writer, epoch, path, device, prefix='eval'):
    """Sample all three modes on fixed validation windows; log errors in raw units."""
    indices = torch.linspace(0, len(data) - 1, min(settings['metric_windows'], len(data))).long().tolist()
    batch = {key: torch.stack([data[i][key] for i in indices]).to(device) for key in data[0]}
    B = len(indices)
    common = dict(l=task_condition(batch, settings, device), h=batch['history'], a_past=batch['past_actions'], o=batch['proprio'])
    frame_shape = batch['history'].shape[:1] + batch['history'].shape[2:]  # one frame [B,C,H,W]
    C = frame_shape[1]
    shapes = (frame_shape, batch['actions'].shape, batch['proprio'].shape[-1])
    a_std, o_std = stats['action_std'].to(device), stats['proprio_std'].to(device)
    mask = batch['action_mask'][..., None]
    action_mse = lambda a: (((a - batch['actions']) * a_std) ** 2 * mask).sum().item() / (mask.sum().item() * a.shape[-1])
    proprio_mse = lambda o: (((o - batch['next_proprio']) * o_std) ** 2).mean().item()
    model.eval()
    results = {}
    for mode in ('world', 'policy', 'joint'):
        generator = torch.Generator(device=device).manual_seed(seed)
        z, a, o = wam_sample(model, *shapes, alpha_bars, settings['sample_steps'], mode,
                             actions=batch['actions'], generator=generator, **common)
        if a is not None:
            results[f'action_mse_raw/{mode}'] = action_mse(a)
        if o is not None:
            results[f'next_proprio_mse_raw/{mode}'] = proprio_mse(o)
        if z is not None:
            results[f'latent_mse/{mode}'] = F.mse_loss(z, batch['z']).item()
        if mode == 'world':
            world_frames = z
    # Baselines: repeat the last past action over the chunk; keep the current state.
    results['action_mse_raw/repeat_last'] = action_mse(batch['past_actions'][:, -1:].expand_as(batch['actions']))
    current = batch['proprio'] if batch['next_proprio'].dim() == 2 else batch['proprio'][:, None].expand_as(batch['next_proprio'])
    results['next_proprio_mse_raw/keep_current'] = proprio_mse(current)
    results['latent_mse/copy_last'] = F.mse_loss(batch['history'][:, -1], batch['z'][:, :C]).item()
    for name, value in results.items():
        writer.add_scalar(f'{prefix}/{name}', value, epoch)
    # Image: decoded last history | target | world-mode prediction, for four windows.
    mean, std = [value.to(device) for value in stats['latent']]
    decode = lambda z: vae.decoder(z[:4] * std + mean).clamp(0, 1)
    frames = [decode(batch['history'][:, -1]), decode(batch['z'][:, :C]), decode(world_frames[:, :C])]
    grid = torch.cat([torch.cat(row, dim=2) for row in zip(*frames)], dim=1).cpu()
    writer.add_image(f'{prefix}/last_target_world_prediction', grid, epoch)
    Image.fromarray((grid.permute(1, 2, 0) * 255).round().byte().numpy()).save(path)
    return results


def build_config(full_config):
    """DiT defaults, overridden by the world-model (`wam`) section."""
    base, wm = full_config['dit'], full_config['wam']
    return {
        'model': {**base['model'], 'history_len': wm['model']['history_size'],
                  'no_actions': wm['model']['no_actions'], 'obs_len': wm['model']['proprio_obs_len'],
                  'time_embedding': wm['model'].get('time_embedding', 'sinusoidal'),
                  'history_noise': wm.get('train', {}).get('history_noise_max', 0) > 0,
                  'history_encoder': wm['model'].get('history_encoder', 'conv'),
                  'frame_chunk': wm['model'].get('frame_chunk', 1),
                  'action_chunk': wm['model'].get('action_chunk', 8)},
        'diffusion': {**base['diffusion'], **wm.get('diffusion', {})},
        'train': {**base['train'], 'output_dir': 'runs/wam', **wm.get('train', {}),
                  'proprio_source': wm['model'].get('proprio_source', 'joint_pos')},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', help='cpu, cuda, etc.; auto-detected by default')
    parser.add_argument('--vae-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--max-batches', type=int, help='use at most N batches of windows per split for a quick test')
    args = parser.parse_args()
    config = build_config(get_config(args.config))
    settings, diffusion, model_config = config['train'], config['diffusion'], config['model']
    settings.setdefault('history_dropout', 0.0)  # augment_history reads it; WAM uses noise only
    epochs = args.epochs if args.epochs is not None else settings['epochs']
    if epochs <= 0 or settings['batch_size'] <= 0 or (args.max_batches is not None and args.max_batches <= 0):
        parser.error('epochs, batch_size and max-batches must be positive')
    if diffusion['noise_schedule'] != 'linear' or diffusion['prediction_type'] != 'v':
        parser.error('train_wam.py uses a linear schedule and v-prediction')
    if settings['latent_source'] != 'mean' or not settings['freeze_vae']:
        parser.error('train_wam.py expects frozen-VAE mean latents')
    if not 0 <= settings['p_world_mode'] + settings['p_policy_mode'] <= 1:
        parser.error('p_world_mode + p_policy_mode must be in [0, 1]')
    seed = settings['seed']
    torch.manual_seed(seed)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    vae_path = args.vae_checkpoint or Path(settings['vae_checkpoint'])
    checkpoint = torch.load(vae_path, map_location='cpu', weights_only=True)
    vae_config = checkpoint['config']['model']
    vae = build_vae(vae_config).to(device)
    vae.load_state_dict(checkpoint['model_state_dict'])
    vae.eval().requires_grad_(False)
    del checkpoint

    files = sorted(Path(settings['data_dir']).rglob('episode_*.npz'))
    if len(files) < 2 or not 0 < settings['val_fraction'] < 1:
        parser.error('Need at least two episodes and val_fraction between 0 and 1')
    # Whole test tasks are held out; every other task is split by episode, so validation
    # holds unseen episodes of training tasks (the same split a single-task run makes).
    test_tasks = set(settings.get('test_tasks') or [])
    tasks = {}
    for path in files:
        tasks.setdefault(path.parent, []).append(path)
    if test_tasks - {task.name for task in tasks}:
        parser.error(f'Unknown test_tasks: {sorted(test_tasks - {task.name for task in tasks})}')
    train_files, val_files, test_files = [], [], []
    for task, task_files in sorted(tasks.items()):
        if task.name in test_tasks:
            test_files += task_files
        else:
            task_train, task_val = split_episodes(task_files, settings['val_fraction'], seed)
            train_files += task_train
            val_files += task_val
    instructions = None
    if settings.get('instruction_embeddings'):
        table = torch.load(settings['instruction_embeddings'], weights_only=False)
        instructions = table['embeddings']
        model_config['text_dim'] = next(iter(instructions.values())).shape[0]
    max_windows = None if args.max_batches is None else args.max_batches * settings['batch_size']
    K, chunk = model_config['history_len'], model_config['action_chunk']
    print(f'Encoding episodes on {device} with frozen VAE...', flush=True)
    padding = bool(settings.get('start_padding'))
    train_data = WAMDataset(vae, train_files, settings, K, device, max_windows, action_chunk=chunk, start_padding=padding)
    val_data = WAMDataset(vae, val_files, settings, K, device, max_windows, action_chunk=chunk, start_padding=padding)
    test_data = (WAMDataset(vae, test_files, settings, K, device, max_windows, action_chunk=chunk, start_padding=padding)
                 if test_files else None)
    play_files = sorted(Path(settings['play_data_dir']).rglob('episode_*.npz')) if settings.get('play_data_dir') else []
    play_data = (WAMDataset(vae, play_files, settings, K, device, max_windows, action_chunk=chunk, play=True)
                 if play_files else None)
    datasets = [data for data in (train_data, val_data, test_data, play_data) if data is not None]
    train_data.self_forcing = settings.get('self_forcing_prob', 0) > 0
    if train_data.self_forcing and model_config['frame_chunk'] > 1:
        parser.error('self-forcing is implemented for frame_chunk 1 only')
    for data in datasets:
        data.frame_chunk = model_config['frame_chunk']

    # Normalize latents (one global mean/std) and actions/states (per dimension) with
    # training statistics only; the checkpoint keeps them for sampling and evaluation.
    latents = torch.cat([episode['z'] for episode in train_data.episodes])
    actions = torch.cat([episode['actions'] for episode in train_data.episodes])
    states = torch.cat([episode['proprio'] for episode in train_data.episodes])
    stats = {'latent': (latents.mean(), latents.std(unbiased=False).clamp_min(1e-6)),
             # Floor of 0.01: a dimension that barely varies in training must not blow up
             # unseen data (smallest real std: 0.017 for state, 0.029 for actions on task 10).
             'action_mean': actions.mean(0), 'action_std': actions.std(0, unbiased=False).clamp_min(1e-2),
             'proprio_mean': states.mean(0), 'proprio_std': states.std(0, unbiased=False).clamp_min(1e-2)}
    del latents, actions, states
    if instructions is not None:
        # Mean-pooled LM states share a large common component (cosine 0.8-0.99 between
        # tasks): center on the training tasks' mean and scale to unit variance.
        train_text = torch.stack([instructions[p] for p in sorted({e['prompt'] for e in train_data.episodes})])
        stats['text_mean'] = train_text.mean(0)
        stats['text_scale'] = (train_text - stats['text_mean']).std().clamp_min(1e-6)
        stats['instructions'] = instructions
        table = {prompt: (embedding - stats['text_mean']) / stats['text_scale'] for prompt, embedding in instructions.items()}
        for data in datasets:
            missing = {e['prompt'] for e in data.episodes} - table.keys()
            if missing:
                parser.error(f'No instruction embedding for: {sorted(missing)}')
            data.text_table = table
    # Start-padding action, normalized: by default the LIBERO settle action (no motion,
    # gripper open); for relative actions, zeros (hold still).
    pad_action = (torch.tensor(settings.get('pad_action', [0, 0, 0, 0, 0, 0, -1.0]), dtype=torch.float32)
                  - stats['action_mean']) / stats['action_std']
    for data in datasets:
        data.pad_action = pad_action
    for episode in [episode for data in datasets for episode in data.episodes]:
        episode['z'].sub_(stats['latent'][0]).div_(stats['latent'][1])
        episode['actions'].sub_(stats['action_mean']).div_(stats['action_std'])
        episode['proprio'].sub_(stats['proprio_mean']).div_(stats['proprio_std'])
    channels, height, width = train_data.episodes[0]['z'].shape[1:]
    p = model_config['patch_size']
    if channels != model_config['in_channels_z'] or (height // p) * (width // p) != model_config['seq_len']:
        parser.error('VAE latent grid does not match the DiT settings')
    # Statistics above come from demonstrations only; play windows are mixed into training.
    train_source = ConcatDataset([train_data, play_data]) if play_data is not None else train_data
    train_loader = DataLoader(train_source, batch_size=settings['batch_size'], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=settings['batch_size'])
    test_loader = DataLoader(test_data, batch_size=settings['batch_size']) if test_data is not None else None
    print(f'Episodes: train={len(train_data.files)}, val={len(val_data.files)}, '
          f'test={len(test_data.files) if test_data else 0} ({len(test_tasks)} held-out tasks), '
          f'play={len(play_data.files) if play_data else 0}', flush=True)
    print(f'Windows: train={len(train_data)}, play={len(play_data) if play_data else 0}, val={len(val_data)}, '
          f'test={len(test_data) if test_data else 0}; '
          f'history={K}; action chunk={chunk}; task conditioning: '
          f'{"instruction embeddings" if instructions is not None else "task ID"}', flush=True)

    model = WAMDiT(**model_config).to(device)
    if settings.get('init_checkpoint'):
        # Fine-tune: start from a previous run's weights (raw for training, EMA for the average).
        init = torch.load(settings['init_checkpoint'], map_location=device, weights_only=False)
        model.load_state_dict(init['raw_model_state_dict'] or init['model_state_dict'])
        print(f"Initialized from {settings['init_checkpoint']} (epoch {init['epoch']})", flush=True)
    ema_decay = settings['ema_decay']
    ema = copy.deepcopy(model).eval().requires_grad_(False) if ema_decay > 0 else None
    if ema is not None and settings.get('init_checkpoint'):
        ema.load_state_dict(init['model_state_dict'])
    eval_model = ema if ema is not None else model
    params = {'wam': count_params(model), 'vae_frozen': count_params(vae)}
    print(f"WAM params: {params['wam']}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    betas = torch.linspace(diffusion['beta_start'], diffusion['beta_end'], model_config['num_timesteps'], device=device)
    alpha_bars = torch.cumprod(1 - betas, dim=0)
    output_dir = args.output_dir or Path(settings['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'tensorboard' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    best_metric = float('inf')  # sampled policy action MSE on validation
    names = ('total', 'frame', 'action', 'proprio')
    max_hours = settings.get('max_hours')  # stop after the epoch that crosses this budget
    started = time.time()
    with SummaryWriter(str(log_dir)) as writer:
        write_run_info(output_dir, args.config, params, writer)
        for epoch in range(1, epochs + 1):
            train_losses = run_epoch(model, train_loader, alpha_bars, device, settings, seed, optimizer, ema, ema_decay)
            val_losses = run_epoch(eval_model, val_loader, alpha_bars, device, settings, seed)
            split_losses = [('train', train_losses), ('val', val_losses)]
            if test_loader is not None:
                split_losses.append(('test', run_epoch(eval_model, test_loader, alpha_bars, device, settings, seed)))
            for split, losses in split_losses:
                for name, value in zip(names, losses):
                    writer.add_scalar(f'v_mse_{name}/{split}', value, epoch)
            message = (f'Epoch {epoch}/{epochs} | train ' + ' '.join(f'{n}={v:.4f}' for n, v in zip(names, train_losses))
                       + ' | val ' + ' '.join(f'{n}={v:.4f}' for n, v in zip(names, val_losses)))
            results = None
            if epoch % settings['preview_every'] == 0 or epoch == epochs:
                results = evaluate_modes(eval_model, vae, val_data, alpha_bars, settings, stats, seed, writer,
                                         epoch, output_dir / 'predictions_val.png', device, 'eval_val')
                message += (f" | val policy action MSE {results['action_mse_raw/policy']:.5f}"
                            f" (repeat-last {results['action_mse_raw/repeat_last']:.5f})")
                if test_data is not None:
                    test_results = evaluate_modes(eval_model, vae, test_data, alpha_bars, settings, stats, seed,
                                                  writer, epoch, output_dir / 'predictions_test.png', device, 'eval_test')
                    message += (f" | test policy {test_results['action_mse_raw/policy']:.5f}"
                                f" (repeat-last {test_results['action_mse_raw/repeat_last']:.5f})")
            print(message, flush=True)
            checkpoint = {
                'epoch': epoch, 'config': config, 'model_state_dict': eval_model.state_dict(),
                'raw_model_state_dict': model.state_dict() if ema is not None else None, 'ema_decay': ema_decay,
                'optimizer_state_dict': optimizer.state_dict(), 'val_loss': val_losses[0],
                'vae_checkpoint': str(vae_path.resolve()), 'vae_config': vae_config, 'stats': stats,
                'latent_mean': stats['latent'][0], 'latent_std': stats['latent'][1], 'betas': betas.cpu(),
                'train_files': train_data.files, 'val_files': val_data.files,
                'test_files': test_data.files if test_data else [], 'test_tasks': sorted(test_tasks),
                'play_files': play_data.files if play_data else [], 'params': params,
                'window_alignment': ('history=z[s:e], target=z[e], past_actions=a[s:e-1], proprio=o[e-1], '
                                     'next_proprio=o[e], actions=a[e-1:e-1+chunk] (e=s+K)'),
                'max_batches': args.max_batches,
            }
            torch.save(checkpoint, output_dir / 'last.pt')
            if settings.get('save_every') and epoch % settings['save_every'] == 0:
                # Small periodic snapshot: the sampling (EMA) weights and what evaluation needs.
                snapshot = {key: value for key, value in checkpoint.items()
                            if key not in ('optimizer_state_dict', 'raw_model_state_dict')}
                torch.save(snapshot, output_dir / f'epoch_{epoch:03d}.pt')
            # Select on sampled policy error: in exp012 the action v-loss overfit while
            # sampled actions kept improving, so total val loss picked an early epoch.
            if results is not None and results['action_mse_raw/policy'] < best_metric:
                best_metric = results['action_mse_raw/policy']
                checkpoint['best_metric'] = {'val_policy_action_mse_raw': best_metric}
                torch.save(checkpoint, output_dir / 'best.pt')
            writer.flush()
            hours = (time.time() - started) / 3600
            if max_hours and hours >= max_hours:
                print(f'Stopping after epoch {epoch}: {hours:.2f} h reached the {max_hours} h budget', flush=True)
                break
    print(f'Saved checkpoints and TensorBoard logs to {output_dir.resolve()}')


if __name__ == '__main__':
    main()
