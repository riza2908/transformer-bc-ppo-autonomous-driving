import argparse
from pathlib import Path

import numpy as np

from high_speed_env import ENV_CONFIG, ExpertEnvironment
from wrapper import MapAwareObservationWrapper


# Five targets at 0.4-second intervals; observations arrive every 0.2 s.
TARGET_INDICES = [2, 4, 6, 8, 10]
TARGET_TIMES = np.array([0.4, 0.8, 1.2, 1.6, 2.0], dtype=np.float32)


def get_pose(car):
    return np.array([car.position[0], car.position[1], car.speed, car.heading])


def make_local_target(current_pose, future_poses):
    x, y, _, heading = current_pose
    delta_x = future_poses[:, 0] - x
    delta_y = future_poses[:, 1] - y
    c, s = np.cos(heading), np.sin(heading)
    local_x = c * delta_x + s * delta_y
    local_y = -s * delta_x + c * delta_y
    speed = future_poses[:, 2]
    return np.column_stack([local_x, local_y, speed]).astype(np.float32)


def make_samples(observations, poses, episode):
    poses = np.asarray(poses)
    samples = []
    for i in range(len(poses) - 10):
        target = make_local_target(poses[i], poses[[i + j for j in TARGET_INDICES]])

        if not np.isfinite(target).all() or np.any(np.diff(np.r_[0, target[:, 0]]) <= 0):
            continue

        sample = {key: observations[i][key] for key in
                  ('ego_history', 'agent_history', 'road_points')}
        sample['target_trajectory'] = target
        sample['episode_id'] = episode

        sample['bucket'] = int(np.max(np.abs(target[:, 1])) > 0.7)
        samples.append(sample)
    return samples


def collect(args):
    config = ENV_CONFIG.copy()
    config['vehicles_count'] = args.vehicles
    config['vehicles_density'] = args.density
    config['expert_behavior'] = args.expert_behavior
    raw = ExpertEnvironment(config=config, render_mode='human' if args.render else None)
    env = MapAwareObservationWrapper(raw)
    samples = []
    discarded = 0
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + episode)
            ego = env.unwrapped.vehicle

            observations = [{key: value.copy() for key, value in obs.items()}]
            poses = [get_pose(ego)]
            crashed = False

            while True:
                # The IDM expert controls the vehicle independently.
                obs, _, terminated, truncated, _ = env.step(np.zeros(2, dtype=np.float32))
                observations.append({key: value.copy() for key, value in obs.items()})
                poses.append(get_pose(ego))
                crashed |= bool(ego.crashed or not ego.on_road)
                if terminated or truncated:
                    break

            if crashed:
                discarded += 1
                print(f'Expert episode {episode + 1}: discarded (crash/off-road)')
                continue

            episode_samples = make_samples(observations, poses, episode)
            samples.extend(episode_samples)
            count = len(episode_samples)
            print(f'Expert episode {episode + 1}/{args.episodes}: {count} samples')
    finally:
        env.close()

    if not samples:
        raise RuntimeError('No valid expert trajectories')

    rng = np.random.default_rng(args.seed)
    rng.shuffle(samples)
    dataset = {
        key: np.stack([sample[key] for sample in samples]).astype(np.float32)
        for key in ('ego_history', 'agent_history', 'road_points', 'target_trajectory')
    }
    dataset['episode_id'] = np.array([s['episode_id'] for s in samples], dtype=np.int32)
    dataset['bucket'] = np.array([s['bucket'] for s in samples], dtype=np.uint8)
    dataset['target_times_s'] = TARGET_TIMES.copy()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **dataset)
    print(f'Saved {len(samples)} samples to {output}; discarded episodes={discarded}')
    print(f'Lateral samples: {dataset["bucket"].mean():.1%} (natural distribution)')


def main():
    parser = argparse.ArgumentParser(description='Collect expert demonstrations')
    parser.add_argument('--episodes', type=int, default=150)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--vehicles', type=int, default=30)
    parser.add_argument('--density', type=float, default=1.0)
    parser.add_argument('--expert-behavior', default='normal',
                        choices=['normal', 'aggressive', 'cautious', 'mixed'])
    parser.add_argument('--output', default='data/expert_dataset.npz')
    parser.add_argument('--render', action='store_true')
    collect(parser.parse_args())


if __name__ == '__main__':
    main()
