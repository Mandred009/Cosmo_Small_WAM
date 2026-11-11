"""Train single-frame latent diffusion with a frozen spatial VAE."""

import argparse
from datetime import datetime
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from dit_model import LatentDiT
from load_data import PlayDataset
from utils import get_config
from vae_model import Encoder, Decoder, VAE


def encode_frames(vae, files, settings, device, max_batches):
    """Encode once, then keep latents on CPU to make DiT training cheaper."""
    dataset = PlayDataset(camera=settings['camera'], files=files)
    loader = DataLoader(dataset, batch_size=settings['batch_size'])
    latents = []
    with torch.no_grad():
        for index, images in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            _, _, z = vae.encoder(images.to(device))
            latents.append(z.cpu())
    return torch.cat(latents)


def run_epoch(model, loader, alpha_bars, device, label_id, seed, optimizer=None):
    training = optimizer is not None
    model.train(training)
    # Use the same validation noise/timesteps each epoch for comparable losses.
    generator = None if training else torch.Generator(device=device).manual_seed(seed)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for (z0,) in loader:
            z0 = z0.to(device)
            batch = len(z0)
            t = torch.randint(len(alpha_bars), (batch,), device=device, generator=generator)
            noise = torch.randn(z0.shape, device=device, generator=generator)
            alpha_bar = alpha_bars[t].view(batch, 1, 1, 1)
            zt = alpha_bar.sqrt() * z0 + (1 - alpha_bar).sqrt() * noise
            labels = torch.full((batch,), label_id, dtype=torch.long, device=device)
            predicted_noise = model(zt, t, labels)
            loss = F.mse_loss(predicted_noise, noise)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite diffusion loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * batch
            count += batch
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', help='cpu, cuda, etc.; auto-detected by default')
    parser.add_argument('--vae-checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--max-batches', type=int, help='encode only N batches per split for a quick test')
    args = parser.parse_args()
    config = get_config(args.config)['dit']
    settings, diffusion = config['train'], config['diffusion']
    epochs = args.epochs if args.epochs is not None else settings['epochs']
    if epochs <= 0 or settings['batch_size'] <= 0 or (args.max_batches is not None and args.max_batches <= 0):
        parser.error('epochs, batch_size and max-batches must be positive')
    if settings['optimizer'] != 'AdamW' or not settings['freeze_vae']:
        parser.error('This script uses AdamW and a frozen VAE')
    if diffusion['noise_schedule'] != 'linear' or diffusion['prediction_type'] != 'epsilon':
        parser.error('This script supports linear noise schedules and epsilon prediction')
    if not 0 < diffusion['beta_start'] < diffusion['beta_end'] < 1:
        parser.error('Noise schedule must satisfy 0 < beta_start < beta_end < 1')
    if not 0 <= settings['label_id'] < config['model']['num_labels']:
        parser.error('label_id must be within the model label table')
    seed = settings['seed']
    torch.manual_seed(seed)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    vae_path = args.vae_checkpoint or Path(settings['vae_checkpoint'])
    checkpoint = torch.load(vae_path, map_location='cpu', weights_only=True)
    if checkpoint['model_state_dict']['encoder.mean.weight'].ndim != 4:
        parser.error('VAE checkpoint uses the old vector bottleneck. Train a spatial VAE first with train_vae.py.')
    vae_config = checkpoint['config']['model']
    model_args = (vae_config['depth'], vae_config['image_size'],
                  vae_config['latent_dim'], vae_config['activation'])
    vae = VAE(Encoder(*model_args), Decoder(*model_args)).to(device)
    vae.load_state_dict(checkpoint['model_state_dict'])
    vae.eval().requires_grad_(False)
    del checkpoint

    # Split episodes before encoding, matching the VAE training split settings.
    files = sorted(Path(settings['data_dir']).rglob('episode_*.npz'))
    if len(files) < 2 or not 0 < settings['val_fraction'] < 1:
        parser.error('Need at least two episodes and val_fraction between 0 and 1')
    random.Random(seed).shuffle(files)
    val_count = min(len(files) - 1, max(1, int(len(files) * settings['val_fraction'])))
    val_files, train_files = files[:val_count], files[val_count:]
    print(f'Encoding frames on {device} with frozen VAE...', flush=True)
    train_z = encode_frames(vae, train_files, settings, device, args.max_batches)
    val_z = encode_frames(vae, val_files, settings, device, args.max_batches)
    del vae
    channels, height, width = train_z.shape[1:]
    model_config = config['model']
    p = model_config['patch_size']
    if channels != model_config['in_channels_z'] or height % p or width % p:
        parser.error('VAE latent channels/grid do not match DiT settings')
    if train_z.shape[1:] != val_z.shape[1:] or (height // p) * (width // p) != model_config['seq_len']:
        parser.error('Latent patch count must match model.seq_len; both splits need matching image sizes')

    # Fit one global mean/std on training latents only; reuse for validation/sampling.
    latent_mean, latent_std = torch.tensor(0.0), torch.tensor(1.0)
    if settings['normalize_latents']:
        latent_mean = train_z.mean()
        latent_std = train_z.std(unbiased=False).clamp_min(1e-6)
    train_z = (train_z - latent_mean) / latent_std
    val_z = (val_z - latent_mean) / latent_std
    train_loader = DataLoader(TensorDataset(train_z), batch_size=settings['batch_size'], shuffle=True)
    val_loader = DataLoader(TensorDataset(val_z), batch_size=settings['batch_size'])
    print(f'Cached latents: train={len(train_z)}, val={len(val_z)}, shape={tuple(train_z.shape[1:])}', flush=True)

    model = LatentDiT(**model_config).to(device)
    print(f"Total Model Params: {sum(p.numel() for p in model.parameters())}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    betas = torch.linspace(diffusion['beta_start'], diffusion['beta_end'],
                           model_config['num_timesteps'], device=device)
    alpha_bars = torch.cumprod(1 - betas, dim=0)
    output_dir = args.output_dir or Path(settings['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'tensorboard' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    best_loss = float('inf')
    with SummaryWriter(str(log_dir)) as writer:
        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(model, train_loader, alpha_bars, device, settings['label_id'], seed, optimizer)
            val_loss = run_epoch(model, val_loader, alpha_bars, device, settings['label_id'], seed)
            print(f'Epoch {epoch}/{epochs} | train noise MSE={train_loss:.5f} | val noise MSE={val_loss:.5f}', flush=True)
            writer.add_scalar('noise_mse/train', train_loss, epoch)
            writer.add_scalar('noise_mse/val', val_loss, epoch)
            writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)
            checkpoint = {
                'epoch': epoch, 'config': config, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'val_loss': val_loss,
                'vae_checkpoint': str(vae_path.resolve()), 'vae_config': vae_config,
                'latent_mean': latent_mean, 'latent_std': latent_std,
                'latent_source': 'posterior_sample', 'betas': betas.cpu(),
                'train_files': [str(path) for path in train_files],
                'val_files': [str(path) for path in val_files], 'max_batches': args.max_batches,
            }
            torch.save(checkpoint, output_dir / 'last.pt')
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(checkpoint, output_dir / 'best.pt')
            writer.flush()
    print(f'Saved checkpoints and TensorBoard logs to {output_dir.resolve()}')


if __name__ == '__main__':
    main()
