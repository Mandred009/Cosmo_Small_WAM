"""Train the VAE on episode camera frames. Settings: the `vae` section of the config."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import zipfile
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from vae_model import build_vae
from utils import count_params, get_config, load_episode_splits, save_checkpoint, split_episodes, write_run_info


class FrameDataset(Dataset):
    """Every stride-th camera frame of the given episodes, held in RAM as uint8."""
    def __init__(self, files, camera, stride=1, workers=16):
        # Frame counts from the archive headers, then one preallocated array filled in
        # parallel (decompression releases the GIL), so memory never holds two copies.
        def count(path):
            with zipfile.ZipFile(path) as archive, archive.open(f'{camera}.npy') as handle:
                version = np.lib.format.read_magic(handle)
                if version == (1, 0):
                    shape, _, _ = np.lib.format.read_array_header_1_0(handle)
                else:
                    # Versions 2 and 3 share the header layout. Camera array metadata is ASCII.
                    shape, _, _ = np.lib.format.read_array_header_2_0(handle)
            return len(range(0, shape[0], stride)), shape[1:]
        counts = [count(path) for path in files]
        offsets = np.cumsum([0] + [n for n, _ in counts])
        self.frames = torch.empty((offsets[-1], *counts[0][1]), dtype=torch.uint8)
        def load(i):
            with np.load(files[i], allow_pickle=False) as episode:
                self.frames[offsets[i]:offsets[i + 1]] = torch.from_numpy(episode[camera][::stride])
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(load, range(len(files))))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        return self.frames[index].permute(2, 0, 1).float() / 255  # HWC uint8 -> CHW float in [0, 1]


def run_epoch(model, loader, device, beta, optimizer=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(3, device=device)
    count = 0

    with torch.set_grad_enabled(training):
        total = len(loader) if max_batches is None else min(len(loader), max_batches)
        progress = tqdm(loader, total=total, desc='train' if training else 'val', unit='batch', leave=False,
                        disable=not sys.stderr.isatty())
        for batch_index, images in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = images.to(device)
            mean, log_var, reconstructed = model(images)
            if not training:
                # Decode the mean for a repeatable validation reconstruction.
                reconstructed = model.decoder(mean)
            reconstruction = model.reconstruction_loss(images, reconstructed)
            kl = model.kl_loss(mean, log_var)
            loss = reconstruction + beta * kl
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite VAE loss; check the inputs and learning rate')

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_size = len(images)
            totals += torch.stack([loss.detach(), reconstruction.detach(), kl.detach()]) * batch_size
            count += batch_size

    return (totals / count).tolist()


def save_reconstructions(model, images, device, path):
    """Save rows of original (left) and reconstructed (right) images."""
    model.eval()
    with torch.no_grad():
        images = images[:4].to(device)
        mean, _, _ = model.encoder(images)
        reconstructed = model.decoder(mean).clamp(0, 1)
        rows = torch.cat([images, reconstructed], dim=3)
        grid = torch.cat(list(rows), dim=1)
        pixels = (grid.permute(1, 2, 0).cpu() * 255).round().byte().numpy()
    Image.fromarray(pixels).save(path)
    return grid.cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')))
    parser.add_argument('--epochs', type=int, help='override the final epoch number, including completed epochs')
    parser.add_argument('--resume', type=Path, help='continue from a VAE last.pt checkpoint')
    parser.add_argument('--device', help='cpu, cuda, etc.; default: auto-detect')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--max-batches', type=int, help='limit batches per epoch for a quick test')
    args = parser.parse_args()
    config = get_config(args.config)['vae']
    settings = config['train']
    epochs = args.epochs if args.epochs is not None else settings['epochs']
    if epochs <= 0 or (args.max_batches is not None and args.max_batches <= 0):
        parser.error('epochs and max-batches must be positive')
    seed = settings.get('seed', 42)
    torch.manual_seed(seed)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    output_dir = args.output_dir or Path(settings['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Split entire episodes so neighboring frames never leak into validation.
    # Held-out test tasks (whole folders) are excluded, as in train_wam.py.
    held_out = set(settings.get('test_tasks') or [])
    files = sorted(f for f in Path(settings['data_dir']).rglob('episode_*.npz') if f.parent.name not in held_out)
    if len(files) < 2:
        parser.error('Collect at least two episodes for training and validation')
    fraction = settings.get('val_fraction', 0.2)
    if not 0 < fraction < 1:
        parser.error('val_fraction must be between 0 and 1')
    if settings.get('split_manifest'):
        train_files, val_files, _ = load_episode_splits(settings)
    elif settings.get('val_dir'):
        # Validate on val_dir's held-out episodes (the split train_wm.py makes there) and
        # train on every other episode under data_dir, so the VAE never sees them.
        val_files = split_episodes(Path(settings['val_dir']).rglob('episode_*.npz'), fraction, seed)[1]
        held_out = {path.resolve() for path in val_files}
        train_files = [path for path in files if path.resolve() not in held_out]
        if len(train_files) == len(files):
            parser.error('val_dir must be inside data_dir')
    elif settings.get('split_like_wam'):
        # The WAM's split (each folder split by episode, same seed): identical validation episodes.
        from train_wam import split_files
        train_files, val_files, _ = split_files({**settings, 'val_fraction': fraction}, seed)
    else:
        train_files, val_files = split_episodes(files, fraction, seed)
    stride = settings.get('frame_stride', 1)
    if stride < 1:
        parser.error('frame_stride must be positive')
    train_data = FrameDataset(train_files, settings['camera'], stride)
    val_data = FrameDataset(val_files, settings['camera'], stride)
    train_loader = DataLoader(train_data, batch_size=settings['batch_size'], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=settings['batch_size'])

    model_config = config['model']
    expected_shape = (model_config['image_size'], model_config['image_size'], 3)
    if tuple(train_data.frames.shape[1:]) != expected_shape or tuple(val_data.frames.shape[1:]) != expected_shape:
        parser.error('Collected image size must match model.image_size in config.yaml')
    model = build_vae(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3)
    start_epoch, best_loss = 1, float('inf')
    if args.resume:
        previous = torch.load(args.resume, map_location='cpu', weights_only=True)
        if previous['config']['model'] != model_config:
            parser.error('The resume checkpoint must use the configured VAE architecture')
        if 'optimizer_state_dict' not in previous or 'scheduler_state_dict' not in previous:
            parser.error('--resume needs a full checkpoint such as last.pt')
        start_epoch = previous['epoch'] + 1
        if start_epoch > epochs:
            parser.error(f'--epochs must exceed the checkpoint epoch ({start_epoch - 1})')
        model.load_state_dict(previous['model_state_dict'])
        optimizer.load_state_dict(previous['optimizer_state_dict'])
        scheduler.load_state_dict(previous['scheduler_state_dict'])
        if args.resume.resolve().parent == output_dir.resolve() and (output_dir / 'best.pt').exists():
            best_loss = torch.load(output_dir / 'best.pt', map_location='cpu', weights_only=True)['val_loss']
        print(f'Resumed from {args.resume} at epoch {start_epoch - 1} | lr={optimizer.param_groups[0]["lr"]:.2e}',
              flush=True)
        del previous
    beta = settings['beta']
    # Sample fixed preview frames across each split, including different parts of a rollout.
    preview_images, train_preview = (
        torch.stack([data[i] for i in torch.linspace(0, len(data) - 1, 4).long().tolist()])
        for data in (val_data, train_data)
    )
    params = count_params(model)
    print(f'Device: {device}; train: {len(train_files)} episodes, {len(train_data)} frames (stride {stride}); '
          f'validation: {len(val_files)} episodes, {len(val_data)} frames', flush=True)
    print(f"Model params: {params}")
    log_dir = output_dir / 'tensorboard' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    print(f'TensorBoard logs: {log_dir.resolve()}', flush=True)
    # The context manager flushes and closes the writer even if training fails.
    with SummaryWriter(log_dir=str(log_dir)) as writer:
        write_run_info(output_dir, args.config, params, writer)
        for epoch in range(start_epoch, epochs + 1):
            train_loss, train_mse, train_kl = run_epoch(
                model, train_loader, device, beta, optimizer, args.max_batches)
            val_loss, val_mse, val_kl = run_epoch(
                model, val_loader, device, beta, max_batches=args.max_batches)
            scheduler.step(val_loss)
            lr = optimizer.param_groups[0]['lr']
            print(f'Epoch {epoch}/{epochs} | train loss={train_loss:.5f} mse={train_mse:.5f} kl={train_kl:.5f}'
                  f' | val loss={val_loss:.5f} mse={val_mse:.5f} kl={val_kl:.5f}'
                  f' | lr={lr:.2e}', flush=True)

            for split, metrics in [('train', (train_loss, train_mse, train_kl)),
                                   ('val', (val_loss, val_mse, val_kl))]:
                for name, value in zip(('loss', 'mse', 'kl'), metrics):
                    writer.add_scalar(f'{name}/{split}', value, epoch)
            writer.add_scalar('learning_rate', lr, epoch)

            checkpoint = {
                'epoch': epoch, 'config': config, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(), 'val_loss': val_loss,
                'train_files': [str(path) for path in train_files],
                'val_files': [str(path) for path in val_files],
            }
            save_checkpoint(checkpoint, output_dir / 'last.pt')
            if val_loss < best_loss:
                best_loss = val_loss
                best = checkpoint
                if settings.get('compact_best'):
                    best = {key: checkpoint[key] for key in ('epoch', 'config', 'model_state_dict', 'val_loss',
                                                              'train_files', 'val_files')}
                save_checkpoint(best, output_dir / 'best.pt')
            grid = save_reconstructions(model, preview_images, device, output_dir / 'reconstructions.png')
            writer.add_image('validation/original_left_reconstruction_right', grid, epoch)
            grid = save_reconstructions(model, train_preview, device, output_dir / 'reconstructions_train.png')
            writer.add_image('train/original_left_reconstruction_right', grid, epoch)
            writer.flush()
    print(f'Saved checkpoints and reconstruction preview to {output_dir.resolve()}')


if __name__ == '__main__':
    main()
