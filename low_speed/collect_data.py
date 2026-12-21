import argparse
import math
from pathlib import Path

import numpy as np
from low_speed_env import ENV_CONFIG, ExpertEnvironment
from wrapper import MapAwareObservationWrapper
from settings import POLICY_DT, WAYPOINT_DT, PRED_LEN


TARGET_TIMES = np.arange(1, PRED_LEN + 1, dtype=np.float32) * WAYPOINT_DT
TARGET_INDICES = np.rint(TARGET_TIMES / POLICY_DT).astype(int).tolist()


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


OBS_KEYS = ('ego_history', 'agent_history', 'road_points')


def make_samples(observations, poses, episode, initial_speed, vehicles):
    poses = np.asarray(poses)
    samples = []
    for i in range(len(poses) - TARGET_INDICES[-1]):
        future = poses[[i + j for j in TARGET_INDICES]]
        target = make_local_target(poses[i], future)
        if not np.isfinite(target).all() or np.any(np.diff(np.r_[0, target[:, 0]]) < -0.001):
            continue
        sample = {key: observations[i][key] for key in OBS_KEYS}
        sample['target_trajectory'] = target
        sample['episode_id'] = episode
        sample['initial_speed'] = initial_speed
        sample['traffic_count'] = vehicles
        sample['bucket'] = int(np.max(np.abs(target[:, 1])) > 0.7)
        samples.append(sample)
    return samples


def collect_mixed(args):
    config = ENV_CONFIG.copy()
    config['vehicles_count'] = 0
    config['vehicles_density'] = args.density
    config['expert_behavior'] = args.expert_behavior
    raw = ExpertEnvironment(config=config, render_mode='human' if args.render else None)
    env = MapAwareObservationWrapper(raw)

    n_empty = round(0.30 * args.episodes)
    n_light = round(0.30 * args.episodes)
    traffic = [0] * n_empty + [3] * n_light + [6] * (args.episodes - n_empty - n_light)
    rng_traffic = np.random.default_rng(args.seed + 100000)
    rng_traffic.shuffle(traffic)
    samples = []
    discarded = 0
    try:
        for episode in range(args.episodes):
            vehicles = traffic[episode]
            raw.config['vehicles_count'] = vehicles
            obs, _ = env.reset(seed=args.seed + episode)
            ego = env.unwrapped.vehicle

            observations = [{key: value.copy() for key, value in obs.items()}]
            poses = [get_pose(ego)]
            initial_speed = float(ego.speed)
            crashed = False

            while True:
                obs, _, terminated, truncated, _ = env.step(np.zeros(2, dtype=np.float32))
                observations.append({key: value.copy() for key, value in obs.items()})
                poses.append(get_pose(ego))
                crashed |= bool(ego.crashed or not ego.on_road)
                if terminated or truncated:
                    break

            if crashed:
                discarded += 1
                print(f'Expert episode {episode + 1}: NPC={vehicles}, discarded (crash/off-road)')
                continue

            episode_samples = make_samples(observations, poses, episode, initial_speed, vehicles)
            samples.extend(episode_samples)
            count = len(episode_samples)
            print(f'Expert episode {episode + 1}/{args.episodes}: {count} samples, '
                  f'NPC={vehicles}, initial speed={initial_speed:.2f} m/s')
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
    dataset['initial_speed'] = np.array([s['initial_speed'] for s in samples], dtype=np.float32)
    dataset['target_times_s'] = TARGET_TIMES.copy()
    dataset['traffic_count'] = np.array([s['traffic_count'] for s in samples], dtype=np.int32)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **dataset)
    print(f'Saved {len(samples)} samples to {output}; discarded episodes={discarded}')
    initial = dataset['initial_speed'][np.unique(dataset['episode_id'], return_index=True)[1]]
    print(f'Accepted episodes starting at 0: {np.mean(initial == 0):.1%}')
    print(f'Samples with ego speed <0.1: {np.mean(dataset["ego_history"][:, -1, 0] < 0.1):.1%}')
    print(f'Lateral samples: {dataset["bucket"].mean():.1%} (natural distribution)')
    no_agent = ~np.any(dataset['agent_history'][..., 6] > 0.5, axis=(1, 2))
    slow = dataset['ego_history'][:, -1, 0] < 0.1
    print(f'No-agent history: {no_agent.mean():.1%}')
    print(f'Start/stop without agent: {np.sum(no_agent & slow)} samples')
    for vehicles in (0, 3, 6):
        mask = dataset['traffic_count'] == vehicles
        accepted = len(np.unique(dataset['episode_id'][mask]))
        print(f'NPC={vehicles}: {accepted} accepted episodes, {mask.sum()} samples')


def reset_recovery(env, seed, rng, kind):
    env.reset(seed=seed)
    ego = env.unwrapped.vehicle
    road = env.unwrapped.road
    lane = road.network.get_lane(ego.lane_index)
    s, _ = lane.local_coordinates(ego.position)
    offset = float(rng.choice([-1, 1]) * rng.uniform(0.15, 0.6)) if kind in ('offset', 'both') else 0.0
    angle = float(rng.choice([-1, 1]) * rng.uniform(2.0, 7.0)) if kind in ('heading', 'both') else 0.0
    ego.position = np.asarray(lane.position(s, offset)).copy()
    ego.heading = float(lane.heading_at(s)) + math.radians(angle)

    ego.speed = float(rng.choice([0.0, 2.0, 3.0, 4.0]))
    ego.lane_index = road.network.get_closest_lane_index(ego.position, ego.heading)
    ego.lane = road.network.get_lane(ego.lane_index)
    ego.target_lane_index = ego.lane_index

    ego.enable_lane_change = False
    ego.color = (50, 200, 0)

    return env.reset_history(), ego, lane, offset, angle


def collect_recovery(args):
    with np.load(args.base) as f:
        base = {k: f[k].copy() for k in f.files}
    keys = ('ego_history', 'agent_history', 'road_points', 'target_trajectory',
            'episode_id', 'bucket', 'initial_speed', 'traffic_count')
    if any(k not in base for k in keys) or not np.allclose(base['target_times_s'], TARGET_TIMES):
        raise ValueError('Use the original mixed low-speed dataset with five waypoints.')
    start_id = int(base['episode_id'].max()) + 1
    rng = np.random.default_rng(args.seed)
    config = ENV_CONFIG.copy()
    config.update(lanes_count=args.lanes, vehicles_count=0, duration=6)
    raw = ExpertEnvironment(config=config, render_mode='human' if args.render else None)
    env = MapAwareObservationWrapper(raw)
    rows = []
    accepted = failed = 0
    initial_errors = []
    final_errors = []
    try:
        for i in range(args.episodes):
            vehicles = int(rng.choice([0, 3, 6], p=[0.6, 0.2, 0.2]))
            raw.config['vehicles_count'] = vehicles
            kind = ('offset', 'heading', 'both')[i % 3]
            obs, ego, lane, offset, angle = reset_recovery(env, args.seed + i, rng, kind)
            initial_speed = float(ego.speed)
            observations = [{k: v.copy() for k, v in obs.items()}]
            poses = [get_pose(ego)]
            bad = False
            while True:
                obs, _, terminated, truncated, _ = env.step(np.zeros(2, dtype=np.float32))
                observations.append({k: v.copy() for k, v in obs.items()})
                poses.append(get_pose(ego))
                if ego.crashed or not ego.on_road:
                    bad = True
                    break
                if terminated or truncated:
                    break
            s, y = lane.local_coordinates(ego.position)
            h = math.degrees(float(ego.heading) - float(lane.heading_at(s)))
            h = (h + 180) % 360 - 180

            if bad or abs(y) > 0.20 or abs(h) > 3.0:
                failed += 1
                print(f'{i+1}/{args.episodes} {kind} NPC={vehicles}: discarded, y={y:+.2f}, h={h:+.1f}')
                continue
            episode_samples = make_samples(observations, poses, start_id + i, initial_speed, vehicles)
            rows.extend(episode_samples)
            count = len(episode_samples)
            if count:
                accepted += 1
                initial_errors.append(abs(offset))
                final_errors.append(abs(y))
            print(f'{i+1}/{args.episodes} {kind} NPC={vehicles}: {count} samples, '
                  f'offset={offset:+.2f}, heading={angle:+.1f}, final_y={y:+.2f}, final_h={h:+.1f}')
    finally:
        env.close()
    if not rows:
        raise RuntimeError('No valid expert recovery episodes. Inspect the simulation.')

    n_base = len(base['episode_id'])
    merged = {k: np.concatenate([base[k], np.asarray([r[k] for r in rows], dtype=base[k].dtype)], axis=0)
              for k in keys}
    merged['is_recovery'] = np.r_[np.zeros(n_base, dtype=np.uint8), np.ones(len(rows), dtype=np.uint8)]
    order = rng.permutation(n_base + len(rows))
    merged = {k: v[order] for k, v in merged.items()}
    merged['target_times_s'] = TARGET_TIMES.copy()
    output = Path(args.output)
    if output.resolve() == Path(args.base).resolve():
        raise ValueError('Output must not overwrite the original dataset.')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **merged)
    print(f'Accepted recovery: {accepted}/{args.episodes}; discarded={failed}')
    print(f'Original samples={n_base}, recovery={len(rows)}, total={len(merged["episode_id"])}')
    print(f'Mean abs initial offset={np.mean(initial_errors):.3f}, final={np.mean(final_errors):.3f}')
    print(f'Saved: {output}')


def main():
    parser = argparse.ArgumentParser(description='Collect expert demonstrations')
    modes = parser.add_subparsers(dest='mode', required=True)
    mixed = modes.add_parser('mixed', help='Collect mixed-traffic episodes')
    recovery = modes.add_parser('recovery', help='Add recovery demonstrations')
    for mode in (mixed, recovery):
        mode.add_argument('--render', action='store_true')

    mixed.add_argument('--episodes', type=int, default=150)
    mixed.add_argument('--seed', type=int, default=1000)
    mixed.add_argument('--density', type=float, default=1.0)
    mixed.add_argument('--expert-behavior', default='normal',
                       choices=['normal', 'aggressive', 'cautious', 'mixed'])
    mixed.add_argument('--output', default='data/expert_dataset_low_speed_mixed.npz')
    recovery.add_argument('--base', default='data/expert_dataset_low_speed_mixed.npz')
    recovery.add_argument('--output', default='data/expert_dataset_low_speed_recovery.npz')
    recovery.add_argument('--episodes', type=int, default=200)
    recovery.add_argument('--seed', type=int, default=100000)
    recovery.add_argument('--lanes', type=int, default=3)

    args = parser.parse_args()
    if args.mode == 'mixed':
        collect_mixed(args)
    else:
        collect_recovery(args)


if __name__ == '__main__':
    main()
