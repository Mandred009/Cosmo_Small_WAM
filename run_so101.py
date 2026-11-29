"""Run a trained WAM on an SO-100/101 arm with a wrist camera, showing the live wrist view
next to the model's dream of it.

Every --replan steps the last K wrist frames are encoded with the VAE and the model samples
an action chunk together with the frames it expects (joint mode). Policy mode samples the
actions alone and imagines their frames in a second, world-model pass. With 10 DDIM steps
(default) planning takes ~0.1 s on an RTX 3090 at the same action accuracy as 50 steps in
offline replays of held-out episodes. The first --replan actions run at the data rate (15 Hz). Actions are relative joint targets,
as in training: each is added to the joint state measured right before it is sent.
The window shows the live view (left) and the frame the model predicted for the same step
(right). Press q in the window or Ctrl+C in the terminal to stop. Every run is saved as a
side-by-side MP4 in --out.

Needs a LeRobot environment (pip install lerobot; Python >= 3.12) with this repository on
the path. The model is a Hugging Face repo, a folder with wam.pt + vae.pt (export_model.py)
or a train_wam.py run folder.

    python run_so101.py <hub repo or folder> --port /dev/ttyACM0 --camera 0 \\
        --robot-id my_follower --task "Pick up one cube and stack it on top of the other cube"

Safety: start with --dry-run (the arm holds still; checks camera, dreams and timing), keep
a hand on the power switch, and keep --max-relative-target. On exit LeRobot disables
torque, so the arm goes limp unless --keep-torque is given.
"""

import argparse
import math
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from vae_model import build_vae
from wam import WAMDiT, wam_sample

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']  # state/action order


def load_model(source, device):
    """(checkpoint, model, vae) from a run folder, a folder with wam.pt + vae.pt, or a Hub repo id."""
    path = Path(source)
    if (path / 'wam' / 'best.pt').exists():  # a train_wam.py run
        checkpoint = torch.load(path / 'wam' / 'best.pt', map_location=device, weights_only=False)
        vae_path = checkpoint['vae_checkpoint']
    else:
        if (path / 'wam.pt').exists():
            wam_path, vae_path = path / 'wam.pt', path / 'vae.pt'
        else:
            from huggingface_hub import hf_hub_download
            wam_path, vae_path = (hf_hub_download(source, name) for name in ('wam.pt', 'vae.pt'))
        checkpoint = torch.load(wam_path, map_location=device, weights_only=True)
    model = WAMDiT.from_config(checkpoint['config']['model']).to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'])
    vae_checkpoint = torch.load(vae_path, map_location=device, weights_only=True)
    vae = build_vae(vae_checkpoint['config']['model']).to(device).eval()
    vae.load_state_dict(vae_checkpoint['model_state_dict'])
    vae.image_size = vae_checkpoint['config']['model']['image_size']
    return checkpoint, model, vae


def to_frame(image, size):
    """Camera image -> training format: center square crop, resized (as convert_lerobot.py)."""
    image = Image.fromarray(image)
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return np.asarray(image.crop((left, top, left + side, top + side)).resize((size, size), Image.BILINEAR))


def ensemble_actions(chunks, start_step, count, coeff):
    """Average the relative actions predicted for each control step, oldest first."""
    averaged = []
    for step in range(start_step, start_step + count):
        predictions = [actions[step - start] for start, actions in chunks if start <= step < start + len(actions)]
        # Anchor the largest weight at 1 so the normalization is stable for either sign.
        ranks = range(len(predictions))
        if coeff < 0:
            ranks = ranks[::-1]
        weights = [math.exp(-abs(coeff) * rank) for rank in ranks]
        averaged.append(np.average(predictions, axis=0, weights=weights))
    return np.asarray(averaged, dtype=chunks[-1][1].dtype)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', help='Hugging Face repo id, folder with wam.pt + vae.pt, or run folder')
    parser.add_argument('--port', required=True, help='serial port of the follower arm, e.g. /dev/ttyACM0')
    parser.add_argument('--camera', default='0', help='OpenCV index or device path of the wrist camera')
    parser.add_argument('--robot-id', default='my_follower', help='calibration id used with lerobot-calibrate')
    parser.add_argument('--task', help='instruction (default: the first one the model was trained on)')
    parser.add_argument('--mode', choices=['joint', 'policy'], default='joint')
    parser.add_argument('--replan', type=int, default=4, help='actions executed per sampled chunk')
    parser.add_argument('--async', dest='async_planning', action='store_true',
                        help='plan in a background thread while the arm moves (no pauses for planning)')
    parser.add_argument('--temporal-ensemble-coeff', type=float,
                        help='average overlapping actions (0: equal, positive: older, negative: newer)')
    parser.add_argument('--sample-steps', type=int, default=10, help='DDIM steps (training previews use 50)')
    parser.add_argument('--hz', type=float, default=15, help='control rate (the training data rate)')
    parser.add_argument('--max-steps', type=int, help='optional rollout step limit (default: run until stopped)')
    parser.add_argument('--max-relative-target', type=float, default=20.0,
                        help='per-command joint step limit (training targets reach ~19 from the state)')
    parser.add_argument('--dry-run', action='store_true', help='plan and dream, but hold the arm still')
    parser.add_argument('--keep-torque', action='store_true', help='keep torque on after exit')
    parser.add_argument('--no-window', action='store_true', help='record the MP4 only')
    parser.add_argument('--out', type=Path, default=Path('rollouts'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    coeff = args.temporal_ensemble_coeff
    if coeff is not None and not math.isfinite(coeff):
        parser.error('--temporal-ensemble-coeff must be finite')
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    device = torch.device(args.device)
    checkpoint, model, vae = load_model(args.model, device)
    config, stats = checkpoint['config'], checkpoint['stats']
    settings, K, chunk, F = config['train'], config['model']['history_len'], config['model']['action_chunk'], model.frame_chunk
    if settings['proprio_source'] != 'state' or not settings.get('relative_actions'):
        raise SystemExit('Expected a model trained on LeRobot joint states with relative actions')
    if not 1 <= args.replan <= min(chunk, F):
        parser.error(f'--replan must be between 1 and {min(chunk, F)}')
    to_device = lambda value: value.to(device)
    latent_mean, latent_std = map(to_device, stats['latent'])
    a_mean, a_std = to_device(stats['action_mean']), to_device(stats['action_std'])
    o_mean, o_std = to_device(stats['proprio_mean']), to_device(stats['proprio_std'])
    alpha_bars = torch.cumprod(1 - checkpoint['betas'].to(device), dim=0)
    steps = args.sample_steps
    prompt = args.task or next(iter(stats['instructions']))
    if prompt not in stats['instructions']:
        parser.error(f'No embedding for "{prompt}". Trained instructions: ' + ' | '.join(stats['instructions']))
    task_vector = ((stats['instructions'][prompt] - stats['text_mean']) / stats['text_scale']).to(device)[None]
    pad = np.asarray(settings['pad_action'], dtype=np.float32)
    size = vae.image_size
    generator = torch.Generator(device=device).manual_seed(args.seed)

    def plan(frames, past, state):
        """Relative action chunk [A, joints] and the dreamed frames [F, size, size, 3] (uint8)."""
        images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().to(device) / 255
        history = ((vae.encoder(images)[0] - latent_mean) / latent_std)[None]
        past = ((torch.from_numpy(np.stack(past)).to(device) - a_mean) / a_std)[None]
        state = ((torch.from_numpy(state).to(device) - o_mean) / o_std)[None]
        sample = lambda mode, actions=None: wam_sample(
            model, (1,) + tuple(history.shape[2:]), (1, chunk, len(a_mean)), len(o_mean), alpha_bars, steps,
            mode, task_vector, history, past, state, actions=actions, generator=generator)
        z, actions, _ = sample(args.mode)
        if args.mode == 'policy':  # imagine where these actions lead
            z, _, _ = sample('world', actions)
        dream = vae.decoder(z.view(F, -1, *z.shape[2:]) * latent_std + latent_mean).clamp(0, 1)
        return (actions[0] * a_std + a_mean).cpu().numpy(), (dream * 255).byte().permute(0, 2, 3, 1).cpu().numpy()

    camera = int(args.camera) if args.camera.isdigit() else args.camera
    robot = SO101Follower(SO101FollowerConfig(
        port=args.port, id=args.robot_id, max_relative_target=args.max_relative_target, use_degrees=True,
        disable_torque_on_disconnect=not args.keep_torque,
        cameras={'wrist': OpenCVCameraConfig(index_or_path=camera, fps=30, width=640, height=480)}))
    robot.connect()

    def observe():
        observation = robot.get_observation()
        state = np.array([observation[f'{joint}.pos'] for joint in JOINTS], dtype=np.float32)
        return to_frame(observation['wrist'], size), state

    args.out.mkdir(parents=True, exist_ok=True)
    name = f'so101_{datetime.now():%Y%m%d_%H%M%S}'
    video_path = args.out / f'{name}.mp4'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), args.hz, (2 * size, size))
    frame, state = observe()
    # Shared between the control loop and (with --async) the planner thread, guarded by `lock`.
    shared = {'frames': [frame] * K, 'past': [pad] * (K - 1), 'state': state, 'step': 0}  # start padding, as in training
    plans = deque()  # (first step, relative actions [A, joints], dream frames [F], planning seconds)
    lock, new_plan, stop = threading.Lock(), threading.Event(), threading.Event()

    def make_plan():
        """Plan from the latest observation; its actions cover steps first .. first + A - 1."""
        with lock:
            frames, past, state, first = list(shared['frames']), list(shared['past']), shared['state'].copy(), shared['step']
        start = time.perf_counter()
        deltas, dream = plan(frames, past, state)
        with lock:
            plans.append((first, deltas, dream, time.perf_counter() - start))
        new_plan.set()
        return first

    def planner():
        """--async: keep planning while the control loop runs; replan once `--replan` new steps were observed."""
        last = -args.replan
        while not stop.is_set():
            with lock:
                ready = shared['step'] - last >= args.replan
            if ready:
                last = make_plan()
            else:
                time.sleep(0.002)

    mode = 'async' if args.async_planning else 'sync'
    dream_label = 'dream (executed plan)' if coeff is None else 'dream (latest plan)'
    ensemble_description = '' if coeff is None else f' | temporal ensemble coefficient {coeff:g}'
    print(f'"{prompt}" | {args.mode} mode, {steps} DDIM steps, replan every {args.replan}, {mode} planning'
          f'{ensemble_description}{" | DRY RUN: arm holds still" if args.dry_run else ""}'
          ' | press q in the window or Ctrl+C in the terminal to stop', flush=True)
    log = {key: [] for key in ('time', 'period', 'plan_age', 'predictions', 'planning', 'state', 'delta')}
    thread = threading.Thread(target=planner, daemon=True) if args.async_planning else None
    step, period, last_sync_plan = 0, 1 / args.hz, -args.replan
    try:
        if thread:
            thread.start()
            new_plan.wait()  # the first plan, before the arm moves
        tick = time.perf_counter()
        while args.max_steps is None or step < args.max_steps:
            if not thread and step - last_sync_plan >= args.replan:  # sync: the arm waits while planning
                last_sync_plan = make_plan()
            with lock:
                while plans and plans[0][0] + len(plans[0][1]) <= step:
                    plans.popleft()  # expired: no actions for this step or later
                covering = [p for p in plans if p[0] <= step]
                state = shared['state']
            if not covering:  # (async) no plan reaches this step yet: hold still
                delta, newest = np.zeros_like(pad), None
            else:
                newest = covering[-1]
                if coeff is None:
                    delta = newest[1][step - newest[0]]
                else:
                    delta = ensemble_actions([(p[0], p[1]) for p in covering], step, 1, coeff)[0]
            if args.dry_run or newest is None:
                executed = pad if args.dry_run else np.zeros_like(pad)
            else:
                target = state + delta
                target[-1] = np.clip(target[-1], 0, 100)  # gripper range
                sent = robot.send_action({f'{joint}.pos': float(v) for joint, v in zip(JOINTS, target)})
                executed = np.array([sent[f'{joint}.pos'] for joint in JOINTS], dtype=np.float32) - state
            time.sleep(max(0.0, period - (time.perf_counter() - tick)))
            now = time.perf_counter()
            frame, state = observe()
            with lock:
                shared['frames'] = shared['frames'][1:] + [frame]
                shared['past'] = shared['past'][1:] + [executed]
                shared['state'], shared['step'] = state, step + 1
            # Log: real step period, how old the executed plan is, how many plans were averaged.
            log['time'].append(now); log['period'].append(now - tick)
            log['plan_age'].append(step - newest[0] if newest else -1); log['predictions'].append(len(covering))
            log['planning'].append(newest[3] if newest else np.nan); log['state'].append(state); log['delta'].append(executed)
            tick = now
            # Live view next to the frame the executed plan predicted for this moment.
            j = min(step - newest[0], F - 1) if newest else None
            dream = newest[2][j] if newest else np.zeros_like(frame)
            view = cv2.cvtColor(np.concatenate([frame, dream], axis=1), cv2.COLOR_RGB2BGR)
            writer.write(view)
            step += 1
            if not args.no_window:
                view = cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
                for x, text in ((10, 'live'), (2 * size + 10, dream_label)):
                    cv2.putText(view, text, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                cv2.imshow('Cosmo WAM: live | dream', view)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    raise KeyboardInterrupt
            if step % 60 == 0:
                recent = slice(-60, None)
                periods = np.array(log['period'][recent]) * 1000
                print(f'step {step}: step period {periods.mean():.0f} ms (max {periods.max():.0f}; target {period * 1000:.0f}) | '
                      f'planning {np.nanmean(log["planning"][recent]) * 1000:.0f} ms | executed plan age '
                      f'{np.mean(log["plan_age"][recent]):.1f} steps | plans averaged {np.mean(log["predictions"][recent]):.1f}', flush=True)
    except KeyboardInterrupt:
        print('Stopped')
    finally:
        stop.set()
        if thread:
            thread.join(timeout=5)
        writer.release()
        robot.disconnect()
        cv2.destroyAllWindows()
        np.savez(args.out / f'{name}_log.npz', **{key: np.asarray(value) for key, value in log.items()},
                 hz=args.hz, replan=args.replan, async_planning=args.async_planning, sample_steps=steps)
        if log['period']:
            periods = np.array(log['period']) * 1000
            print(f'Step period: mean {periods.mean():.0f} ms, 95th percentile {np.percentile(periods, 95):.0f} ms, '
                  f'max {periods.max():.0f} ms (target {period * 1000:.0f} ms)')
        print(f'Saved {step} steps to {video_path.resolve()} (timing log: {name}_log.npz)')


if __name__ == '__main__':
    main()
