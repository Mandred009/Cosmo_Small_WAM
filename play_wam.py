"""Play the DoomShift world model with keyboard input. Release the controls to pause the rollout."""

import argparse
from pathlib import Path

import numpy as np
import torch

from eval_wam import load
from wam import wam_sample


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / 'runs/doomshift_arena2_wam_100'
CONTROLS = 'WASD move  |  Left/Right turn  |  Space/click fire  |  Enter reset  |  N next scene  |  Esc quit'


class WAMPlayer:
    def __init__(self, checkpoint, model, vae, steps, device, seed):
        self.model, self.vae, self.stats = model, vae, checkpoint['stats']
        self.device, self.steps, self.seed = device, steps, seed
        self.history_len = checkpoint['config']['model']['history_len']
        self.camera = checkpoint['config']['train']['camera']
        self.alpha_bars = torch.cumprod(1 - checkpoint['betas'].to(device), dim=0)
        self.latent_mean, self.latent_std = self.stats['latent']
        self.generator = torch.Generator(device=device)

    @torch.inference_mode()
    def reset(self, path, start):
        """Seed a history with recorded frames, states and the inputs between them."""
        end = start + self.history_len
        with np.load(path, allow_pickle=False) as episode:
            frames = episode[self.camera][start:end].copy()
            actions = episode['actions'][start:end - 1]
            state = episode['state'][end - 1]
            instruction = self.stats['instructions'][str(episode['prompt'])]
        images = torch.from_numpy(frames).permute(0, 3, 1, 2).float().to(self.device) / 255
        latents = self.vae.encoder(images)[0]
        self.history = ((latents - self.latent_mean) / self.latent_std)[None]
        self.past = self.normalize_action(torch.as_tensor(actions, device=self.device))[None]
        self.state = ((torch.as_tensor(state, device=self.device) - self.stats['proprio_mean'])
                      / self.stats['proprio_std'])[None]
        self.text = ((instruction - self.stats['text_mean']) / self.stats['text_scale'])[None]
        self.generator.manual_seed(self.seed)
        return frames[-1]

    def normalize_action(self, value):
        return (value - self.stats['action_mean']) / self.stats['action_std']

    @torch.inference_mode()
    def step(self, buttons):
        """Advance one tick, then feed the predicted latent and state into the next tick."""
        action = self.normalize_action(torch.tensor(buttons, dtype=torch.float32, device=self.device))[None, None]
        latent, _, state = wam_sample(
            self.model, self.history[:, -1].shape, action.shape, self.state.shape[-1], self.alpha_bars,
            self.steps, 'world', self.text, self.history, self.past, self.state, actions=action,
            generator=self.generator,
        )
        self.history = torch.cat([self.history[:, 1:], latent[:, None]], dim=1)
        self.past = torch.cat([self.past[:, 1:], action], dim=1)
        self.state = state[:, 0]
        pixels = self.vae.decoder(latent * self.latent_std + self.latent_mean).clamp(0, 1)
        return (pixels[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=CONTROLS)
    parser.add_argument('run_dir', type=Path, nargs='?', default=DEFAULT_RUN)
    parser.add_argument('--checkpoint', default='best.pt', help='checkpoint filename under the run’s wam folder')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--sample-steps', type=int, help='DDIM steps per frame (default: the training config)')
    parser.add_argument('--start', type=int, default=32, help='first tick of the recorded seed history')
    parser.add_argument('--seed', type=int, default=0, help='diffusion noise seed')
    args = parser.parse_args()
    if args.start < 0:
        parser.error('--start must be nonnegative')
    checkpoint_path = args.run_dir / 'wam' / args.checkpoint
    if not checkpoint_path.is_file():
        parser.error(f'Checkpoint not found at {checkpoint_path}. Train a DoomShift run or pass its run directory.')

    device = torch.device(args.device)
    checkpoint, model, vae = load(args.run_dir, device, args.checkpoint)
    model_config = checkpoint['config']['model']
    settings = checkpoint['config']['train']
    if (model.frame_chunk, model.action_chunk, model_config['no_actions']) != (1, 1, 19) or settings['camera'] != 'doom_rgb':
        parser.error('Choose a DoomShift checkpoint trained to predict one frame per 19-button input')
    steps = settings['sample_steps'] if args.sample_steps is None else args.sample_steps
    if not 1 <= steps <= len(checkpoint['betas']):
        parser.error(f'--sample-steps must be between 1 and {len(checkpoint["betas"])}')
    player = WAMPlayer(checkpoint, model, vae, steps, device, args.seed)
    scenes = []
    for filename in checkpoint['test_files']:
        path = ROOT / filename
        if not path.is_file():
            parser.error(f'Missing seed recording {path}. Convert the DoomShift data for this checkpoint.')
        with np.load(path, allow_pickle=False) as episode:
            if len(episode['actions']) + 1 >= args.start + player.history_len:
                scenes.append(path)
    if not scenes:
        parser.error('No held-out scene is long enough for this --start')

    import pygame

    # DoomShift orders each pair as forward/back, turn left/right, then strafe left/right.
    movement_keys = ((pygame.K_w, pygame.K_s), (pygame.K_LEFT, pygame.K_RIGHT), (pygame.K_a, pygame.K_d))
    scene = 0
    frame = player.reset(scenes[scene], args.start)
    pygame.display.init()
    pygame.font.init()
    try:
        width, height = 768, 576
        screen = pygame.display.set_mode((width, height + 34))
        font = pygame.font.Font(None, 21)
        footer = font.render(CONTROLS, True, '#f0f0f0')
        clock = pygame.time.Clock()
        title = None
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return
                if event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_n):
                    if event.key == pygame.K_n:
                        scene = (scene + 1) % len(scenes)
                    frame = player.reset(scenes[scene], args.start)

            keys = pygame.key.get_pressed()
            firing = keys[pygame.K_SPACE] or pygame.mouse.get_pressed()[0]
            controls = []
            for first, second in movement_keys:
                controls.extend((keys[first] and not keys[second], keys[second] and not keys[first]))
            controls.append(firing)
            active = any(controls)
            if active:
                # Arnold holds SPEED throughout the training data and leaves CROUCH released.
                frame = player.step(controls + [True, False] + [False] * 10)

            # DoomShift frames were letterboxed from 4:3 into the training square.
            padding = frame.shape[0] // 8
            cropped = frame[padding:frame.shape[0] - padding]
            image = pygame.surfarray.make_surface(cropped.transpose(1, 0, 2))
            screen.blit(pygame.transform.scale(image, (width, height)), (0, 0))
            screen.fill('#151515', (0, height, width, 34))
            screen.blit(footer, (10, height + 8))
            pygame.display.flip()
            status = f'{clock.get_fps():.0f} fps' if active else 'Paused'
            caption = f'Cosmo WAM · scene {scene + 1}/{len(scenes)} · {status}'
            if caption != title:
                pygame.display.set_caption(caption)
                title = caption
            clock.tick(35)
    except KeyboardInterrupt:
        pass
    finally:
        pygame.quit()


if __name__ == '__main__':
    main()
