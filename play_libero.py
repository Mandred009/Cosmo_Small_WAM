"""View exploratory LIBERO motion, or replay a recorded demonstration.

    python play_libero.py
    python play_libero.py --demo /path/to/task_demo.hdf5 --episode 0
    python play_libero.py --headless --video videos/libero.mp4 --steps 100
    python play_libero.py --headless --num-demos 10 --steps 500 --out data/random_play

Exploration is smooth random motion, not a trained policy. Demo replay restores
recorded simulator states for faithful playback rather than re-executing actions.
"""

import argparse
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', default='libero_spatial', choices=[
        'libero_spatial', 'libero_object', 'libero_goal', 'libero_90', 'libero_10'])
    parser.add_argument('--task', type=int, default=0)
    parser.add_argument('--demo', type=Path, help='HDF5 demonstration file for the selected suite/task')
    parser.add_argument('--episode', type=int, default=0)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--num-demos', '--episodes', type=int,
                        help='collect N random-play episodes (including unsuccessful episodes)')
    parser.add_argument('--out', type=Path, help='episode output folder; defaults to data/random_play when collecting')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--libero-root', type=Path,
                        default=Path.home() / 'openpi/third_party/libero')
    args = parser.parse_args()
    if min(args.steps, args.size, args.fps) <= 0 or min(args.task, args.episode) < 0:
        parser.error('steps, size and fps must be positive; task and episode must be nonnegative')
    if args.num_demos is not None and args.num_demos <= 0:
        parser.error('num-demos must be positive')
    if args.demo and (args.num_demos is not None or args.out is not None):
        parser.error('Collection options cannot be combined with --demo replay')
    if not args.headless and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        parser.error('No desktop display found. Use --headless --video videos/libero.mp4')

    # These settings must precede MuJoCo/LIBERO imports.
    os.environ.setdefault('MUJOCO_GL', 'egl' if args.headless else 'glfw')
    os.environ.setdefault('NUMBA_CACHE_DIR', str(Path(__file__).resolve().parent / '.cache/numba'))
    if args.libero_root.is_dir():
        sys.path.insert(0, str(args.libero_root.resolve()))

    # Keep LIBERO's path configuration local and avoid its first-import prompt.
    import importlib.util
    import yaml
    spec = importlib.util.find_spec('libero')
    if spec is None:
        parser.error('LIBERO source not found. Set --libero-root to your LIBERO checkout.')
    root = Path(next(iter(spec.submodule_search_locations))) / 'libero'
    config_dir = Path(__file__).resolve().parent / '.libero'
    os.environ.setdefault('LIBERO_CONFIG_PATH', str(config_dir))
    config_dir = Path(os.environ['LIBERO_CONFIG_PATH'])
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / 'config.yaml'
    if not config_file.exists():
        config_file.write_text(yaml.safe_dump({
            'benchmark_root': str(root), 'bddl_files': str(root / 'bddl_files'),
            'init_states': str(root / 'init_files'), 'assets': str(root / 'assets'),
            'datasets': str(Path(__file__).resolve().parent),
        }))

    import cv2
    import h5py
    import imageio.v2 as imageio
    import numpy as np
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    if args.task >= suite.get_num_tasks():
        parser.error(f'task must be below {suite.get_num_tasks()}')
    task = suite.get_task(args.task)
    output_dir = None
    if args.num_demos is not None or args.out is not None:
        output_dir = (args.out or Path('data/random_play')) / args.suite / task.name
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f'Saving episodes to: {output_dir.resolve()}', flush=True)
    print(f'Task: {task.language}', flush=True)
    print('Mode: recorded states' if args.demo else 'Mode: exploratory random motion (not a task-solving policy)')
    states = None
    if args.demo:
        with h5py.File(args.demo, 'r') as dataset:
            # Reject mismatched scenes before restoring simulator states.
            recorded_task = args.demo.stem.removesuffix('_demo')
            if recorded_task != task.name:
                parser.error(f'Demo filename does not match task {task.name}; select its --suite and --task')
            states = dataset[f'data/demo_{args.episode}/states'][:args.steps]
        if not len(states):
            parser.error('Selected demonstration has no states')

    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(args.task),
                             camera_heights=args.size, camera_widths=args.size,
                             control_freq=20, horizon=args.steps + 20)
    writer = None
    try:
        if not args.headless:
            cv2.namedWindow('LIBERO: workspace | wrist (Q to quit)', cv2.WINDOW_NORMAL)
        quit_requested = False
        for episode in range(args.num_demos or 1):
            seed = args.seed + episode
            env.seed(seed)
            obs = env.reset()
            rng = np.random.default_rng(seed)
            action = np.zeros(7)
            trajectory = []
            actions, rewards, dones, successes = [], [], [], []

            def record_observation(observation):
                # Save upright RGB and copy simulator-backed arrays before stepping.
                trajectory.append({
                    'agentview_rgb': observation['agentview_image'][::-1].copy(),
                    'eye_in_hand_rgb': observation['robot0_eye_in_hand_image'][::-1].copy(),
                    'joint_pos': observation['robot0_joint_pos'].copy(),
                    'gripper_qpos': observation['robot0_gripper_qpos'].copy(),
                    'eef_pos': observation['robot0_eef_pos'].copy(),
                    'eef_quat': observation['robot0_eef_quat'].copy(),
                    'states': env.get_sim_state().copy(),
                })

            if output_dir:
                record_observation(obs)
            if args.video:
                video_path = args.video
                if (args.num_demos or 1) > 1:
                    video_path = video_path.with_name(f'{video_path.stem}_{episode:04d}{video_path.suffix}')
                video_path.parent.mkdir(parents=True, exist_ok=True)
                writer = imageio.get_writer(str(video_path), fps=args.fps)
            for step in range(len(states) if states is not None else args.steps):
                started = time.monotonic()
                if states is not None:
                    obs = env.set_init_state(states[step])
                else:
                    if step % 20 == 0:
                        action[:3] = rng.uniform(-0.25, 0.25, 3)
                        action[3:6] = 0  # Keep wrist orientation fixed.
                        action[6] = rng.choice([-1.0, 1.0])
                    obs, reward, done, _ = env.step(action)
                    if output_dir:
                        actions.append(action.copy())
                        rewards.append(reward)
                        dones.append(done)
                        successes.append(env.check_success())
                        record_observation(obs)
                frame = np.ascontiguousarray(np.concatenate([
                    obs['agentview_image'][::-1], obs['robot0_eye_in_hand_image'][::-1]
                ], axis=1))
                if writer:
                    writer.append_data(frame)
                if not args.headless:
                    title = 'LIBERO: workspace | wrist (Q to quit)'
                    cv2.imshow(title, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        quit_requested = True
                        break
                    time.sleep(max(0, 1 / args.fps - (time.monotonic() - started)))
                if states is None and done:
                    break
            if writer:
                writer.close()
                writer = None
            if output_dir:
                data = {key: np.stack([item[key] for item in trajectory]) for key in trajectory[0]}
                truncated = np.zeros(len(actions), dtype=bool)
                truncated[-1] = not dones[-1]
                data.update(actions=np.asarray(actions, dtype=np.float32),
                            rewards=np.asarray(rewards, dtype=np.float32),
                            dones=np.asarray(dones, dtype=bool), truncated=truncated,
                            successes=np.asarray(successes, dtype=bool),
                            timestamps=np.arange(len(trajectory), dtype=np.float64) / 20,
                            seed=seed, control_hz=20, suite=args.suite, task=task.name,
                            prompt=task.language, source='random_play', schema_version=1)
                # Exclusive creation prevents overwriting previously collected episodes.
                index = 0
                while True:
                    path = output_dir / f'episode_{index:05d}.npz'
                    try:
                        file = path.open('xb')
                        break
                    except FileExistsError:
                        index += 1
                with file:
                    np.savez_compressed(file, **data)
                print(f'Saved {path}: {len(actions)} transitions, {len(trajectory)} frames/camera', flush=True)
            print(f'Episode {episode + 1}: seed={seed}, task success={env.check_success()}', flush=True)
            if quit_requested:
                break
    finally:
        if writer:
            writer.close()
        env.close()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
